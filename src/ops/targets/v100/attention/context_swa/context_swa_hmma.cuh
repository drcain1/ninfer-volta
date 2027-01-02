#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/context_swa/launch.h"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/split_pool_dev.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {

enum class ContextSwaVis : std::uint8_t {
    PagedFullNonCausal = 0,
    PagedFullCausal    = 1,
    CyclicSymmetric    = 2,
    CyclicCausal       = 3,
    CyclicBlockWide    = 4,
};

__device__ __forceinline__ int seq_context_len(const ContextSwaLaunchArgs& a, int b) {
    if (a.valid[b] <= 0) { return 0; }
    if (a.anchor_is_positions) { return a.anchor[static_cast<std::int64_t>(b) * a.tokens]; }
    return a.anchor[b];
}

__device__ __forceinline__ int seq_visible_context_count(const ContextSwaLaunchArgs& a, int b) {
    const int L = seq_context_len(a, b);
    if (a.window > 0U) {
        const int w = static_cast<int>(a.window);
        return L < w ? L : w;
    }
    return L;
}

__device__ __forceinline__ int seq_visible_tile_count(const ContextSwaLaunchArgs& a, int b) {
    const int v = a.valid[b];
    if (v <= 0) { return 0; }
    const int ctx   = seq_visible_context_count(a, b);
    const int kt    = a.split.key_tile;
    const int shift = __ffs(kt) - 1;
    const int ct    = ctx > 0 ? ((ctx + kt - 1) >> shift) : 0;
    const int tt    = (v + kt - 1) >> shift;
    return ct + tt;
}

__device__ __forceinline__ std::int64_t partial_row_index(int slot, int tok, int q_head, int tokens,
                                                          int q_heads, int pool_splits) {
    (void)tokens;
    return (static_cast<std::int64_t>(tok) * q_heads + q_head) * pool_splits + slot;
}

__device__ __forceinline__ common::SequenceSplitSlice resolve_context_swa_worker(
    const ContextSwaLaunchArgs& args, int worker_id, int warp, int lane, int (&s_info)[5]) {
    common::SequenceSplitSlice slice{};
    if (!args.split.uses_partials) {
        if (worker_id < args.batch) {
            slice.batch        = worker_id;
            slice.local_split  = 0;
            slice.num_splits   = 1;
            slice.partial_base = worker_id;
            slice.tile_begin   = 0;
            slice.tile_end     = seq_visible_tile_count(args, worker_id);
        }
        return slice;
    }
    if (args.batch == 1) {
        const int total = seq_visible_tile_count(args, 0);
        if (total <= 0) {
            if (worker_id == 0) {
                slice.batch        = 0;
                slice.local_split  = 0;
                slice.num_splits   = 1;
                slice.partial_base = 0;
            }
            return slice;
        }
        const int by_t = total / max(1, args.split.min_tiles_per_split);
        int cap        = by_t < 1 ? 1 : by_t;
        if (cap > args.split.max_splits_per_seq) { cap = args.split.max_splits_per_seq; }
        const int ns = cap < args.split.pool_splits ? cap : args.split.pool_splits;
        if (worker_id < ns) {
            const int base     = total / ns;
            const int rem      = total - base * ns;
            const int t0       = worker_id * base + (worker_id < rem ? worker_id : rem);
            const int t1       = t0 + base + (worker_id < rem ? 1 : 0);
            slice.batch        = 0;
            slice.local_split  = worker_id;
            slice.num_splits   = ns;
            slice.partial_base = 0;
            slice.tile_begin   = t0;
            slice.tile_end     = t1;
        }
        return slice;
    }
    if (args.batch <= kMaxDynamicPoolBatch) {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, args.batch, [&](int bi) { return seq_visible_tile_count(args, bi); });
            const auto sl = pool.worker(worker_id);
            if (lane == 0) {
                s_info[0] = sl.batch;
                s_info[1] = sl.local_split;
                s_info[2] = sl.num_splits;
                s_info[3] = sl.partial_base;
                s_info[4] = sl.tiles;
            }
        }
        __syncthreads();
        const int b = s_info[0];
        if (b >= 0 && b < args.batch && s_info[2] > 0) {
            const int ns       = s_info[2];
            const int loc      = s_info[1];
            const int total    = s_info[4];
            const int base     = total / ns;
            const int rem      = total - base * ns;
            const int t0       = loc * base + (loc < rem ? loc : rem);
            const int t1       = t0 + base + (loc < rem ? 1 : 0);
            slice.batch        = b;
            slice.local_split  = loc;
            slice.num_splits   = ns;
            slice.partial_base = s_info[3];
            slice.tile_begin   = t0;
            slice.tile_end     = t1;
        }
        return slice;
    }
    const auto sl = args.split_plan->worker(args.batch, worker_id);
    if (sl.batch >= 0) {
        const int base = sl.tiles / sl.num_splits;
        const int rem  = sl.tiles - base * sl.num_splits;
        const int t0   = sl.local_split * base + min(sl.local_split, rem);
        slice          = {sl.batch,
                          sl.local_split,
                          sl.num_splits,
                          sl.partial_base,
                          t0,
                          t0 + base + (sl.local_split < rem)};
    }
    return slice;
}

__device__ __forceinline__ float stage_bf16_raw_hw16_swizzled(
    uint4 raw, bool valid_row, int row, int sub_lane, unsigned hw_mask,
    std::uint32_t smem_base, float empty_inv) {
    constexpr int RowB = 128 * 2;
    const int sw       = (row & 3) | ((row >> 1) & 4);
    const std::uint32_t dst_addr =
        smem_base + static_cast<std::uint32_t>(row * RowB) +
        static_cast<std::uint32_t>(((sub_lane >> 3) << 7) + (((sub_lane & 7) ^ sw) << 4));
    if (!valid_row) {
        sts128(dst_addr, make_uint4(0U, 0U, 0U, 0U));
        return empty_inv;
    }
    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
    float amax      = 0.0F;
    amax            = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    amax            = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax            = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    amax            = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    amax            = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1, 16));
    amax            = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2, 16));
    amax            = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4, 16));
    amax            = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8, 16));
    const Pow2Scale ps = make_pow2_scale(amax);
    const uint4 packed = make_uint4(common::pack_f16x2(f0.x * ps.scale, f0.y * ps.scale),
                                    common::pack_f16x2(f1.x * ps.scale, f1.y * ps.scale),
                                    common::pack_f16x2(f2.x * ps.scale, f2.y * ps.scale),
                                    common::pack_f16x2(f3.x * ps.scale, f3.y * ps.scale));
    sts128(dst_addr, packed);
    return ps.inv;
}

template <bool AssumeAligned16>
__device__ __forceinline__ uint4 load_kv_u4(const void* ptr) {
    if constexpr (AssumeAligned16) { return common::load_vec<uint4>(ptr); }
    if (__builtin_expect((reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U, true)) {
        return common::load_vec<uint4>(ptr);
    }
    unsigned w0, w1, w2, w3;
    asm("{\n\t"
        ".reg .u16 t0, t1;\n\t"
        "ld.global.nc.u16 t0, [%4+0];\n\t"
        "ld.global.nc.u16 t1, [%4+2];\n\t"
        "mov.b32 %0, {t0, t1};\n\t"
        "ld.global.nc.u16 t0, [%4+4];\n\t"
        "ld.global.nc.u16 t1, [%4+6];\n\t"
        "mov.b32 %1, {t0, t1};\n\t"
        "ld.global.nc.u16 t0, [%4+8];\n\t"
        "ld.global.nc.u16 t1, [%4+10];\n\t"
        "mov.b32 %2, {t0, t1};\n\t"
        "ld.global.nc.u16 t0, [%4+12];\n\t"
        "ld.global.nc.u16 t1, [%4+14];\n\t"
        "mov.b32 %3, {t0, t1};\n\t"
        "}\n"
        : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
        : "l"(ptr));
    return make_uint4(w0, w1, w2, w3);
}

template <bool IsPaged, ContextSwaVis Vis, int GroupSize, int WarpsPerCta, bool ValueIsF16>
__launch_bounds__(WarpsPerCta * 32, (WarpsPerCta <= 4 ? 4 : 2)) __global__
    void context_swa_hmma_d128_kernel(ContextSwaLaunchArgs args, PagedKvDeviceDesc paged,
                                      CyclicRingDeviceDesc ring, int q_tiles_per_head) {
    constexpr int D           = 128;
    constexpr int KeyBlock    = 32;
    constexpr int Threads     = WarpsPerCta * 32;
    constexpr int NumHw       = WarpsPerCta * 2;
    constexpr int Br          = WarpsPerCta * 8;
    constexpr int RowB        = D * 2;
    constexpr int kPageWindow = 32;
    constexpr int kKvBatch    = 2;
    constexpr bool NeedPos =
        (Vis == ContextSwaVis::CyclicSymmetric || Vis == ContextSwaVis::CyclicCausal);

    const int y_id      = static_cast<int>(blockIdx.x);
    const int worker_id = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int hw_id     = tid >> 4;
    const int sub_lane  = tid & 15;
    const unsigned hw_mask = (lane & 16) ? 0xffff0000U : 0x0000ffffU;

    __shared__ int s_slice_info[5];
    const auto slice = resolve_context_swa_worker(args, worker_id, warp, lane, s_slice_info);
    if (slice.batch < 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int b         = slice.batch;
    const int valid     = args.valid[b];
    const int tokens    = args.tokens;
    const int q_heads   = args.geom.query_heads;
    const int kv_heads  = args.geom.kv_heads;
    const int row_count = tokens * GroupSize;
    const int row_base  = q_tile * Br;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            const std::int64_t q_batch_off = static_cast<std::int64_t>(b) * tokens * q_heads * D;
            __nv_bfloat16* out_ptr         = args.out + q_batch_off;
            float* lse_ptr =
                args.mod.lse_out != nullptr
                    ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads)
                    : nullptr;
            for (int r = hw_id; r < Br; r += NumHw) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok = gr / GroupSize;
                const int qh  = kv_head * GroupSize + (gr - tok * GroupSize);
                __nv_bfloat16* dst =
                    out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + sub_lane * 8;
                common::store_vec(dst, make_int4(0, 0, 0, 0));
                if (lse_ptr != nullptr && sub_lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    __shared__ int s_epilogue[3];
    if (tid == 0) {
        s_epilogue[0] = b;
        s_epilogue[1] = slice.num_splits;
        s_epilogue[2] = slice.partial_base + slice.local_split;
    }

    const int L                     = seq_context_len(args, b);
    const int ctx_count             = seq_visible_context_count(args, b);
    const int ctx_start             = L - ctx_count;
    const int ctx_tiles_all         = ctx_count > 0 ? ((ctx_count + KeyBlock - 1) / KeyBlock) : 0;
    const int tile_begin            = slice.tile_begin;
    const int total_iters           = slice.tile_end - slice.tile_begin;

    const std::uint8_t* ring_head_base = nullptr;
    if constexpr (!IsPaged) {
        if (ctx_count > 0) {
            const std::int64_t rec_off = ring.src_offsets[b];
            const std::size_t head_b =
                static_cast<std::size_t>(kv_head) * ring.padded_capacity * D * 2U;
            ring_head_base = ring.arena_base + rec_off + head_b;
        }
    }
    const std::size_t kv_head_page_el =
        IsPaged ? (static_cast<std::size_t>(kv_head) * paged.block_tokens * D) : 0U;

    __shared__ __align__(16) __half s_q[Br * D];
    __shared__ __align__(16) __half s_kv[KeyBlock * D];
    __shared__ float s_q_inv[Br];
    __shared__ float s_k_inv[KeyBlock];
    __shared__ float s_v_amax_w[WarpsPerCta];
    __shared__ std::uint64_t s_page_offs[kPageWindow];
    __shared__ int s_k_pos[KeyBlock];
    int page_win_base = -kPageWindow;

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_kv);

    {
        const __nv_bfloat16* q_ptr =
            args.q + static_cast<std::int64_t>(b) * tokens * q_heads * D;
        uint4 q_raw[4];
        bool q_ok[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r     = hw_id + j * NumHw;
            const int gr    = row_base + r;
            const int tok   = gr < row_count ? (gr / GroupSize) : tokens;
            const int qh    = gr < row_count ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
            const bool live = (gr < row_count) && (tok < valid);
            q_ok[j]         = live;
            q_raw[j]        = live ? common::load_vec<uint4>(
                                         q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D +
                                         sub_lane * 8)
                                   : make_uint4(0U, 0U, 0U, 0U);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r       = hw_id + j * NumHw;
            const float q_inv = stage_bf16_raw_hw16_swizzled(
                q_raw[j], q_ok[j], r, sub_lane, hw_mask, qs_base, 0.0F);
            if (sub_lane == 0) { s_q_inv[r] = q_inv; }
        }
    }
    __syncthreads();

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int base_r   = warp * 8 + lane_row;

    const int qr0_row             = warp * 8 + a_row;
    const std::uint32_t qr0_base  = qs_base + static_cast<std::uint32_t>(qr0_row * RowB);
    const std::uint32_t q_swiz_xor =
        static_cast<std::uint32_t>((qr0_row & 3) | ((qr0_row >> 1) & 4)) * 16U;
    const int k_local             = qp * 8 + a_row;
    const std::uint32_t k0_base   = ks_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;

    const int v_sub               = (2 * qp + h) ^ (t & 1);
    const int v_flip              = (t & 2) ? 8 : 0;
    const std::uint32_t v_base_ev = ks_base + static_cast<std::uint32_t>((t * D + (v_sub + v_flip) * 4) * 2);
    const std::uint32_t v_base_od =
        ks_base + static_cast<std::uint32_t>((t * D + (v_sub + (8 - v_flip)) * 4) * 2);

    const float scale_l2 = args.mod.scale * kLog2E;

    const int ra      = base_r;
    const int rb      = base_r + 2;
    const int gra_p   = row_base + ra;
    const int grb_p   = row_base + rb;
    const int tok_a_p = gra_p < row_count ? (gra_p / GroupSize) : tokens;
    const int tok_b_p = grb_p < row_count ? (grb_p / GroupSize) : tokens;
    const unsigned live_mask =
        ((gra_p < row_count && tok_a_p < valid) ? 1U : 0U) |
        ((grb_p < row_count && tok_b_p < valid) ? 2U : 0U) |
        ((Vis == ContextSwaVis::PagedFullCausal && tok_b_p != tok_a_p) ? 4U : 0U);
    int qpos_a = 0;
    int qpos_b = 0;
    if constexpr (NeedPos) {
        const std::int32_t* bp =
            args.anchor_is_positions ? (args.anchor + static_cast<std::int64_t>(b) * tokens)
                                     : nullptr;
        qpos_a = (live_mask & 1U) ? (bp != nullptr ? bp[tok_a_p] : (L + tok_a_p)) : 0;
        qpos_b = (live_mask & 2U) ? (bp != nullptr ? bp[tok_b_p] : (L + tok_b_p)) : 0;
    }
    const int causal_tok_a = (Vis == ContextSwaVis::PagedFullCausal) ? tok_a_p : 0;
    const float q_scale_a  = scale_l2 * s_q_inv[ra];
    const float q_scale_b  = scale_l2 * s_q_inv[rb];

    float m_a = -CUDART_INF_F;
    float m_b = -CUDART_INF_F;
    float l_a = 0.0F;
    float l_b = 0.0F;
    float acc[4][8];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[n][i] = 0.0F; }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    auto ensure_page_window = [&](int lp0, int lp1) {
        if constexpr (IsPaged) {
            if (lp0 < page_win_base || lp1 >= page_win_base + kPageWindow) {
                page_win_base = lp0;
                const int total_pages =
                    (L > 0) ? ((L + static_cast<int>(paged.page_mask)) >> paged.page_shift) : 0;
                const std::int32_t table_row = args.tbl_rows[s_epilogue[0]];
                const int cnt                = min(kPageWindow, total_pages - page_win_base);
                for (int i = tid; i < cnt; i += Threads) {
                    s_page_offs[i] = resolve_local_page_offset<false, false>(
                        paged, table_row, static_cast<std::uint32_t>(page_win_base + i));
                }
                __syncthreads();
            }
        }
    };

    for (int iter = 0; iter < total_iters; ++iter) {
        const int gtile    = tile_begin + iter;
        const bool is_temp = (gtile >= ctx_tiles_all);
        const int key0     = is_temp ? ((gtile - ctx_tiles_all) * KeyBlock)
                                     : (ctx_start + gtile * KeyBlock);
        const int vcnt     = is_temp ? min(KeyBlock, valid - key0) : min(KeyBlock, L - key0);

        int p0 = 0, p1 = 0;
        std::uint64_t off0 = context::kInvalidByteOffset;
        std::uint64_t off1 = context::kInvalidByteOffset;
        if constexpr (IsPaged) {
            if (!is_temp && vcnt > 0) {
                p0 = key0 >> paged.page_shift;
                p1 = (key0 + vcnt - 1) >> paged.page_shift;
                ensure_page_window(p0, p1);
                off0 = s_page_offs[p0 - page_win_base];
                off1 = (p1 == p0) ? off0 : s_page_offs[p1 - page_win_base];
            }
        }

#pragma unroll 1
        for (int base_k = 0; base_k < KeyBlock; base_k += kKvBatch * NumHw) {
            uint4 k_raw[kKvBatch];
            bool k_ok[kKvBatch];
#pragma unroll
            for (int j = 0; j < kKvBatch; ++j) {
                const int kr               = base_k + hw_id + j * NumHw;
                const bool ok              = (kr < KeyBlock) && (kr < vcnt);
                const __nv_bfloat16* k_row = nullptr;
                int kpos_val               = 0;
                if (ok) {
                    if (is_temp) {
                        const int tb   = s_epilogue[0];
                        const int tcol = key0 + kr;
                        k_row          = args.query_k +
                                (static_cast<std::int64_t>(tb) * tokens + tcol) * kv_heads * D +
                                static_cast<std::int64_t>(kv_head) * D;
                        if constexpr (NeedPos) {
                            kpos_val = args.anchor_is_positions
                                           ? args.anchor[static_cast<std::int64_t>(tb) * tokens +
                                                         tcol]
                                           : (L + tcol);
                        }
                    } else {
                        const int kp = key0 + kr;
                        if constexpr (NeedPos) { kpos_val = kp; }
                        if constexpr (IsPaged) {
                            const int lp             = kp >> paged.page_shift;
                            const int tip            = kp & static_cast<int>(paged.page_mask);
                            const std::uint64_t poff = (lp == p0) ? off0 : off1;
                            if (poff != context::kInvalidByteOffset) {
                                k_row = reinterpret_cast<const __nv_bfloat16*>(
                                            paged.arena_base + poff + paged.k_data_off) +
                                        kv_head_page_el + static_cast<std::size_t>(tip) * D;
                            }
                        } else {
                            const std::uint32_t ukp = static_cast<std::uint32_t>(kp);
                            const std::uint32_t slot =
                                ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                            k_row = reinterpret_cast<const __nv_bfloat16*>(ring_head_base +
                                                                           ring.k_field_off) +
                                    static_cast<std::size_t>(slot) * D;
                        }
                    }
                }
                if constexpr (NeedPos) {
                    if (kr < KeyBlock && sub_lane == 0) { s_k_pos[kr] = kpos_val; }
                }
                k_ok[j]  = (k_row != nullptr);
                k_raw[j] = (k_row != nullptr) ? load_kv_u4<IsPaged>(k_row + sub_lane * 8)
                                              : make_uint4(0U, 0U, 0U, 0U);
            }
#pragma unroll
            for (int j = 0; j < kKvBatch; ++j) {
                const int kr = base_k + hw_id + j * NumHw;
                if (kr < KeyBlock) {
                    const float k_inv = stage_bf16_raw_hw16_swizzled(
                        k_raw[j], k_ok[j], kr, sub_lane, hw_mask, ks_base, -1.0F);
                    if (sub_lane == 0) { s_k_inv[kr] = k_inv; }
                }
            }
        }
        __syncthreads();

        float s[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 4
        for (int chunk = 0; chunk < 16; ++chunk) {
            const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
            const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
            const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
            const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
            const uint4 q0            = lds128(qr0_base + q_off);
            const uint4 k0v           = lds128(k0_base + k_off);
            hmma_row_col(s, q0.x, q0.y, k0v.x, k0v.y);
            hmma_row_col(s, q0.z, q0.w, k0v.z, k0v.w);
        }

        const int col0 = qp * 8 + (lane & 2);
        const float k_inv_col[4] = {s_k_inv[col0], s_k_inv[col0 + 1], s_k_inv[col0 + 4],
                                    s_k_inv[col0 + 5]};
        int k_pos_col[4] = {0, 0, 0, 0};
        if constexpr (NeedPos) {
            k_pos_col[0] = s_k_pos[col0];
            k_pos_col[1] = s_k_pos[col0 + 1];
            k_pos_col[2] = s_k_pos[col0 + 4];
            k_pos_col[3] = s_k_pos[col0 + 5];
        }

        __syncthreads();

        float v_rescale_acc    = 1.0F;
        const bool need_v_scan = is_temp || !ValueIsF16 || (v_scale_cur != 1.0F);
        bool v_needs_sync      = true;

        if (!need_v_scan) {
            v_scaled_init = true;
#pragma unroll 1
            for (int base_v = 0; base_v < KeyBlock; base_v += kKvBatch * NumHw) {
                uint4 v_raw[kKvBatch];
#pragma unroll
                for (int j = 0; j < kKvBatch; ++j) {
                    const int vr        = base_v + hw_id + j * NumHw;
                    const __half* v_src = nullptr;
                    if (vr < KeyBlock && vr < vcnt) {
                        const int kp = key0 + vr;
                        if constexpr (IsPaged) {
                            const int lp             = kp >> paged.page_shift;
                            const int tip            = kp & static_cast<int>(paged.page_mask);
                            const std::uint64_t poff = (lp == p0) ? off0 : off1;
                            if (poff != context::kInvalidByteOffset) {
                                v_src = reinterpret_cast<const __half*>(paged.arena_base + poff +
                                                                        paged.v_data_off) +
                                        kv_head_page_el + static_cast<std::size_t>(tip) * D +
                                        sub_lane * 8;
                            }
                        } else {
                            const std::uint32_t ukp = static_cast<std::uint32_t>(kp);
                            const std::uint32_t slot =
                                ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                            v_src = reinterpret_cast<const __half*>(ring_head_base +
                                                                    ring.v_field_off) +
                                    static_cast<std::size_t>(slot) * D + sub_lane * 8;
                        }
                    }
                    v_raw[j] = (v_src != nullptr) ? load_kv_u4<IsPaged>(v_src)
                                                  : make_uint4(0U, 0U, 0U, 0U);
                }
#pragma unroll
                for (int j = 0; j < kKvBatch; ++j) {
                    const int vr = base_v + hw_id + j * NumHw;
                    if (vr < KeyBlock) {
                        const uint4 raw = v_raw[j];
                        const uint4 v_h =
                            (vr & 1) ? make_uint4(raw.z, raw.w, raw.x, raw.y) : raw;
                        const std::uint32_t row_adr = ks_base + static_cast<std::uint32_t>(vr * RowB);
                        const std::uint32_t sw_u4   = (vr & 2) ? 64U : 0U;
                        sts128(row_adr + ((static_cast<std::uint32_t>(sub_lane) * 16U) ^ sw_u4), v_h);
                    }
                }
            }
        } else {
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                float local_v_amax = 0.0F;
#pragma unroll 1
                for (int base_v = 0; base_v < KeyBlock; base_v += kKvBatch * NumHw) {
                    uint4 v_raw[kKvBatch];
                    bool v_ok[kKvBatch];
#pragma unroll
                    for (int j = 0; j < kKvBatch; ++j) {
                        const int vr               = base_v + hw_id + j * NumHw;
                        const std::uint16_t* v_src = nullptr;
                        if (vr < KeyBlock && vr < vcnt) {
                            if (is_temp) {
                                const int tb   = s_epilogue[0];
                                const int tcol = key0 + vr;
                                v_src          = reinterpret_cast<const std::uint16_t*>(
                                            args.query_v +
                                            (static_cast<std::int64_t>(tb) * tokens + tcol) *
                                                kv_heads * D +
                                            static_cast<std::int64_t>(kv_head) * D) +
                                        sub_lane * 8;
                            } else {
                                const int kp = key0 + vr;
                                if constexpr (IsPaged) {
                                    const int lp             = kp >> paged.page_shift;
                                    const int tip            = kp & static_cast<int>(paged.page_mask);
                                    const std::uint64_t poff = (lp == p0) ? off0 : off1;
                                    if (poff != context::kInvalidByteOffset) {
                                        v_src = reinterpret_cast<const std::uint16_t*>(
                                                    paged.arena_base + poff + paged.v_data_off) +
                                                kv_head_page_el + static_cast<std::size_t>(tip) * D +
                                                sub_lane * 8;
                                    }
                                } else {
                                    const std::uint32_t ukp = static_cast<std::uint32_t>(kp);
                                    const std::uint32_t slot =
                                        ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                                    v_src = reinterpret_cast<const std::uint16_t*>(
                                                ring_head_base + ring.v_field_off) +
                                            static_cast<std::size_t>(slot) * D + sub_lane * 8;
                                }
                            }
                        }
                        v_ok[j]  = (v_src != nullptr);
                        v_raw[j] = (v_src != nullptr) ? load_kv_u4<IsPaged>(v_src)
                                                      : make_uint4(0U, 0U, 0U, 0U);
                    }
#pragma unroll
                    for (int j = 0; j < kKvBatch; ++j) {
                        const int vr = base_v + hw_id + j * NumHw;
                        if (vr < KeyBlock) {
                            uint4 v_h = make_uint4(0U, 0U, 0U, 0U);
                            if (v_ok[j]) {
                                const uint4 raw = v_raw[j];
                                float2 f0, f1, f2, f3;
                                if constexpr (ValueIsF16) {
                                    if (!is_temp) {
                                        f0 = __half22float2(common::half2_from_bits(raw.x));
                                        f1 = __half22float2(common::half2_from_bits(raw.y));
                                        f2 = __half22float2(common::half2_from_bits(raw.z));
                                        f3 = __half22float2(common::half2_from_bits(raw.w));
                                    } else {
                                        f0 = common::bf16x2_bits_to_float2(raw.x);
                                        f1 = common::bf16x2_bits_to_float2(raw.y);
                                        f2 = common::bf16x2_bits_to_float2(raw.z);
                                        f3 = common::bf16x2_bits_to_float2(raw.w);
                                    }
                                } else {
                                    f0 = common::bf16x2_bits_to_float2(raw.x);
                                    f1 = common::bf16x2_bits_to_float2(raw.y);
                                    f2 = common::bf16x2_bits_to_float2(raw.z);
                                    f3 = common::bf16x2_bits_to_float2(raw.w);
                                }
                                local_v_amax = fmaxf(local_v_amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                                local_v_amax = fmaxf(local_v_amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                                local_v_amax = fmaxf(local_v_amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                                local_v_amax = fmaxf(local_v_amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
                                const unsigned h0 =
                                    common::pack_f16x2(f0.x * v_scale_cur, f0.y * v_scale_cur);
                                const unsigned h1 =
                                    common::pack_f16x2(f1.x * v_scale_cur, f1.y * v_scale_cur);
                                const unsigned h2 =
                                    common::pack_f16x2(f2.x * v_scale_cur, f2.y * v_scale_cur);
                                const unsigned h3 =
                                    common::pack_f16x2(f3.x * v_scale_cur, f3.y * v_scale_cur);
                                v_h = (vr & 1) ? make_uint4(h2, h3, h0, h1)
                                               : make_uint4(h0, h1, h2, h3);
                            }
                            const std::uint32_t row_adr =
                                ks_base + static_cast<std::uint32_t>(vr * RowB);
                            const std::uint32_t sw_u4 = (vr & 2) ? 64U : 0U;
                            sts128(row_adr + ((static_cast<std::uint32_t>(sub_lane) * 16U) ^ sw_u4),
                                   v_h);
                        }
                    }
                }
                if (pass == 1) { break; }

                local_v_amax = common::warp_max<32>(local_v_amax);
                if (lane == 0) { s_v_amax_w[warp] = local_v_amax; }
                __syncthreads();

                float tile_v_amax = s_v_amax_w[0];
#pragma unroll
                for (int w = 1; w < WarpsPerCta; ++w) {
                    tile_v_amax = fmaxf(tile_v_amax, s_v_amax_w[w]);
                }
                bool need_restage = false;
                if (tile_v_amax > 0.0F) {
                    const bool need_init =
                        (!v_scaled_init) && (tile_v_amax > 32768.0F || tile_v_amax < 1.0e-2F);
                    const bool need_grow = (tile_v_amax * v_scale_cur > 32768.0F);
                    v_scaled_init        = true;
                    if (__builtin_expect(need_init || need_grow, false)) {
                        const Pow2Scale vs = make_pow2_scale(tile_v_amax);
                        v_rescale_acc      = vs.scale * v_inv_cur;
                        v_scale_cur        = vs.scale;
                        v_inv_cur          = vs.inv;
                        need_restage       = true;
                    }
                }
                if (!need_restage) {
                    v_needs_sync = false;
                    break;
                }
            }
        }

        unsigned p_reg[4];
        float bm_a = -CUDART_INF_F;
        float bm_b = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ci     = ((i & 4) >> 1) | (i & 1);
            const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            const bool upper = (i & 2) != 0;
            const bool qlive = ((live_mask >> (upper ? 1 : 0)) & 1U) != 0U;
            bool keep        = qlive && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F);
            if (keep) {
                if constexpr (Vis == ContextSwaVis::PagedFullCausal) {
                    if (is_temp) {
                        const int qtok =
                            upper ? (causal_tok_a + static_cast<int>((live_mask >> 2) & 1U))
                                  : causal_tok_a;
                        keep = (key0 + kcol <= qtok);
                    }
                } else if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                    const int qpos = upper ? qpos_b : qpos_a;
                    const int diff = qpos - k_pos_col[ci];
                    const int w    = static_cast<int>(args.window);
                    keep           = (diff < w && -diff < w);
                } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                    const int qpos = upper ? qpos_b : qpos_a;
                    const int diff = qpos - k_pos_col[ci];
                    keep           = (diff >= 0 && diff < static_cast<int>(args.window));
                }
            }
            const float sc = (upper ? q_scale_b : q_scale_a) * k_inv_col[ci];
            s[i]           = keep ? (s[i] * sc) : -CUDART_INF_F;
            if (upper) {
                bm_b = fmaxf(bm_b, s[i]);
            } else {
                bm_a = fmaxf(bm_a, s[i]);
            }
        }
        bm_a = qp_row_max3(bm_a);
        bm_b = qp_row_max3(bm_b);

        const float nm_a    = fmaxf(m_a, bm_a);
        const float nm_b    = fmaxf(m_b, bm_b);
        const float alpha_a = isfinite(m_a) ? common::exp2_approx(m_a - nm_a) : 0.0F;
        const float alpha_b = isfinite(m_b) ? common::exp2_approx(m_b - nm_b) : 0.0F;
        float bl_a          = 0.0F;
        float bl_b          = 0.0F;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int i      = g * 2;
            const bool upper = (g & 1) != 0;
            const float nm   = upper ? nm_b : nm_a;
            const float p0   = (isfinite(nm) && isfinite(s[i]))
                                   ? common::exp2_approx(s[i] - nm)
                                   : 0.0F;
            const float p1   = (isfinite(nm) && isfinite(s[i + 1]))
                                   ? common::exp2_approx(s[i + 1] - nm)
                                   : 0.0F;
            if (upper) {
                bl_b += p0 + p1;
            } else {
                bl_a += p0 + p1;
            }
            p_reg[g] = common::pack_f16x2(p0, p1);
        }
        bl_a = qp_row_sum3(bl_a);
        bl_b = qp_row_sum3(bl_b);

        l_a = fmaf(l_a, alpha_a, bl_a);
        l_b = fmaf(l_b, alpha_b, bl_b);
        m_a = nm_a;
        m_b = nm_b;

        const float acc_scale_a = alpha_a * v_rescale_acc;
        const float acc_scale_b = alpha_b * v_rescale_acc;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[n][i] *= (i & 2) ? acc_scale_b : acc_scale_a; }
        }

        if (v_needs_sync) { __syncthreads(); }

        // O += P * V via register-shuffled P and HMMA.884 row.row
#pragma unroll 2
        for (int step = 0; step < 8; ++step) {
            const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
            const int src_y  = src_x | 2;
            const int lo_idx = (step & 1) ? 2 : 0;
            const int hi_idx = lo_idx + 1;

            const unsigned xl = __shfl_sync(0xffffffffU, p_reg[lo_idx], src_x);
            const unsigned xh = __shfl_sync(0xffffffffU, p_reg[hi_idx], src_x);
            const unsigned yl = __shfl_sync(0xffffffffU, p_reg[lo_idx], src_y);
            const unsigned yh = __shfl_sync(0xffffffffU, p_reg[hi_idx], src_y);
            const unsigned px = (lane & 2) ? xh : xl;
            const unsigned py = (lane & 2) ? yh : yl;

            const std::uint32_t row_off = static_cast<std::uint32_t>(4 * step * RowB);
            const std::uint32_t ve      = v_base_ev + row_off;
            const std::uint32_t vo      = v_base_od + row_off;

            const uint2 v0 = lds64(ve + 0);
            const uint2 v1 = lds64(vo + 0);
            hmma_row_row(acc[0], px, py, v0.x, v0.y);
            const uint2 v2 = lds64(ve + 128);
            hmma_row_row(acc[1], px, py, v1.x, v1.y);
            const uint2 v3 = lds64(vo + 128);
            hmma_row_row(acc[2], px, py, v2.x, v2.y);
            hmma_row_row(acc[3], px, py, v3.x, v3.y);
        }
        __syncthreads();
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }

    // Epilogue: recompute output indices from SMEM/constants to minimize live loop registers.
    const int eb         = s_epilogue[0];
    const int num_splits = s_epilogue[1];
    const int slot       = s_epilogue[2];
    const int ep_y_id    = static_cast<int>(blockIdx.x);
    const int ep_kv_head = ep_y_id / q_tiles_per_head;
    const int ep_q_tile  = ep_y_id - ep_kv_head * q_tiles_per_head;
    const int ep_rc      = tokens * GroupSize;
    const int gra        = ep_q_tile * Br + base_r;
    const int grb        = gra + 2;
    const int tok_a      = gra < ep_rc ? (gra / GroupSize) : tokens;
    const int tok_b      = grb < ep_rc ? (grb / GroupSize) : tokens;
    const bool live_a    = (live_mask & 1U) != 0U;
    const bool live_b    = (live_mask & 2U) != 0U;

    if (num_splits == 1) {
        const std::int64_t q_batch_off = static_cast<std::int64_t>(eb) * tokens * q_heads * D;
        __nv_bfloat16* out_ptr         = args.out + q_batch_off;
        float* lse_ptr =
            args.mod.lse_out != nullptr
                ? (args.mod.lse_out + static_cast<std::int64_t>(eb) * tokens * q_heads)
                : nullptr;
        const float inv_a = l_a > 0.0F ? (v_inv_cur / l_a) : 0.0F;
        const float inv_b = l_b > 0.0F ? (v_inv_cur / l_b) : 0.0F;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const int gr     = upper ? grb : gra;
                if (gr >= ep_rc) { continue; }
                const int tok = upper ? tok_b : tok_a;
                const bool lv = upper ? live_b : live_a;
                const int qh  = ep_kv_head * GroupSize + (gr - tok * GroupSize);
                const int d   = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                __nv_bfloat16* dst =
                    out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + d;
                if (!lv) {
                    common::store_vec(dst, 0U);
                } else {
                    const float inv = upper ? inv_b : inv_a;
                    common::store_vec(
                        dst, common::pack_bf16x2(acc[n][i] * inv, acc[n][i + 1] * inv));
                }
            }
        }
        if (lse_ptr != nullptr && (lane & 14) == 0) {
            if (gra < ep_rc) {
                const int qha = ep_kv_head * GroupSize + (gra - tok_a * GroupSize);
                lse_ptr[static_cast<std::int64_t>(tok_a) * q_heads + qha] =
                    live_a ? natural_lse_from_log2(m_a, l_a) : -CUDART_INF_F;
            }
            if (grb < ep_rc) {
                const int qhb = ep_kv_head * GroupSize + (grb - tok_b * GroupSize);
                lse_ptr[static_cast<std::int64_t>(tok_b) * q_heads + qhb] =
                    live_b ? natural_lse_from_log2(m_b, l_b) : -CUDART_INF_F;
            }
        }
    } else {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const int gr     = upper ? grb : gra;
                const bool lv    = upper ? live_b : live_a;
                if (gr >= ep_rc || !lv) { continue; }
                const int tok = upper ? tok_b : tok_a;
                const int qh  = ep_kv_head * GroupSize + (gr - tok * GroupSize);
                const int d   = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                const std::int64_t prow =
                    partial_row_index(slot, tok, qh, tokens, q_heads, args.split.pool_splits);
                float* dst = args.partials.acc + prow * D + d;
                common::store_vec(dst, make_float2(acc[n][i] * v_inv_cur, acc[n][i + 1] * v_inv_cur));
            }
        }
        if ((lane & 14) == 0) {
            if (gra < ep_rc && live_a) {
                const int qha = ep_kv_head * GroupSize + (gra - tok_a * GroupSize);
                const std::int64_t prow = partial_row_index(
                    slot, tok_a, qha, tokens, q_heads, args.split.pool_splits);
                args.partials.m[prow] = isfinite(m_a) ? (m_a * kLn2) : -CUDART_INF_F;
                args.partials.l[prow] = l_a;
            }
            if (grb < ep_rc && live_b) {
                const int qhb = ep_kv_head * GroupSize + (grb - tok_b * GroupSize);
                const std::int64_t prow = partial_row_index(
                    slot, tok_b, qhb, tokens, q_heads, args.split.pool_splits);
                args.partials.m[prow] = isfinite(m_b) ? (m_b * kLn2) : -CUDART_INF_F;
                args.partials.l[prow] = l_b;
            }
        }
    }
}

// ============================================================================
// Tier-2 General Persistent Warp Engine (arbitrary D in [16, 256], arbitrary GQA,
// softcap, sinks, output_gate, HostDirect, CP striping, all 5 visibility modes)
// ============================================================================
template <bool IsPaged, ContextSwaVis Vis>
__global__ void context_swa_general_warp_kernel(ContextSwaLaunchArgs args, PagedKvDeviceDesc paged,
                                                CyclicRingDeviceDesc ring, int q_tiles_per_head) {
    constexpr int kWarpsPerBlock = 4;
    const int worker_id          = static_cast<int>(blockIdx.x);
    const int y_id               = static_cast<int>(blockIdx.y);
    const int kv_head            = y_id / q_tiles_per_head;
    const int q_tile             = y_id - kv_head * q_tiles_per_head;
    const int tid                = static_cast<int>(threadIdx.x);
    const int warp               = tid >> 5;
    const int lane               = tid & 31;

    __shared__ int s_slice_info[5];
    const auto slice = resolve_context_swa_worker(args, worker_id, warp, lane, s_slice_info);
    if (slice.batch < 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int b          = slice.batch;
    const int valid      = args.valid[b];
    const int D          = args.geom.head_dim;
    const int q_heads    = args.geom.query_heads;
    const int kv_heads   = args.geom.kv_heads;
    const int group_size = args.geom.query_heads / args.geom.kv_heads;
    const int tokens     = args.tokens;
    const int row_count  = tokens * group_size;
    const int row_base   = q_tile * 16;

    const std::int64_t q_batch_off  = static_cast<std::int64_t>(b) * tokens * q_heads * D;
    const std::int64_t kv_batch_off = static_cast<std::int64_t>(b) * tokens * kv_heads * D;
    const __nv_bfloat16* q_ptr      = args.q + q_batch_off;
    const __nv_bfloat16* qk_ptr     = args.query_k + kv_batch_off;
    const __nv_bfloat16* qv_ptr     = args.query_v + kv_batch_off;
    __nv_bfloat16* out_ptr          = args.out + q_batch_off;
    const __nv_bfloat16* gate_base =
        args.mod.output_gate != nullptr ? (args.mod.output_gate + q_batch_off) : nullptr;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads)
            : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = warp; r < 16; r += kWarpsPerBlock) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok      = gr / group_size;
                const int qh       = kv_head * group_size + (gr - tok * group_size);
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const int L             = seq_context_len(args, b);
    const int ctx_count     = seq_visible_context_count(args, b);
    const int ctx_start     = L - ctx_count;
    const int key_tile      = args.split.key_tile;
    const int ctx_tiles_all = ctx_count > 0 ? ((ctx_count + key_tile - 1) / key_tile) : 0;
    const int t0            = slice.tile_begin;
    const int t1            = min(slice.tile_end, ctx_tiles_all);
    const int k_begin       = ctx_start + t0 * key_tile;
    const int k_end         = (t0 < t1) ? min(L, ctx_start + t1 * key_tile) : k_begin;
    const int temp_t0       = max(slice.tile_begin, ctx_tiles_all) - ctx_tiles_all;
    const int temp_t1       = max(slice.tile_end, ctx_tiles_all) - ctx_tiles_all;
    const int j_begin       = temp_t0 * key_tile;
    const int j_end         = min(valid, temp_t1 * key_tile);

    const std::int32_t table_row     = IsPaged ? args.tbl_rows[b] : 0;
    const __nv_bfloat16* ring_k_head = nullptr;
    const std::uint16_t* ring_v_head = nullptr;
    if constexpr (!IsPaged) {
        if (ctx_count > 0) {
            const std::int64_t rec_off = ring.src_offsets[b];
            const std::size_t head_el  = static_cast<std::size_t>(kv_head) * ring.padded_capacity * D;
            ring_k_head =
                reinterpret_cast<const __nv_bfloat16*>(ring.arena_base + rec_off + ring.k_field_off) +
                head_el;
            ring_v_head =
                reinterpret_cast<const std::uint16_t*>(ring.arena_base + rec_off + ring.v_field_off) +
                head_el;
        }
    }
    const std::int32_t* batch_pos =
        args.anchor_is_positions ? (args.anchor + static_cast<std::int64_t>(b) * tokens) : nullptr;

    for (int r = warp; r < 16; r += kWarpsPerBlock) {
        const int gr = row_base + r;
        if (gr >= row_count) { break; }
        const int tok   = gr / group_size;
        const int qh    = kv_head * group_size + (gr - tok * group_size);
        const bool live = tok < valid;
        if (!live) {
            if (slice.num_splits == 1) {
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
            continue;
        }

        const __nv_bfloat16* q_row = q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
        float q_reg[8], o_reg[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            q_reg[c]    = d < D ? __bfloat162float(q_row[d]) : 0.0F;
            o_reg[c]    = 0.0F;
        }
        float m         = (slice.local_split == 0) ? load_sink_logit(args.mod, qh) : -CUDART_INF_F;
        float l         = isfinite(m) ? 1.0F : 0.0F;
        const int q_pos = batch_pos != nullptr ? batch_pos[tok] : (L + tok);

        auto attend_key = [&](const __nv_bfloat16* k_row, const std::uint16_t* v_row, bool v_f16) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { dot = fmaf(q_reg[c], __bfloat162float(k_row[d]), dot); }
            }
            dot                = common::warp_sum<32>(dot);
            const float s      = apply_softcap_if(dot * args.mod.scale, args.mod.logit_softcap);
            const float next_m = fmaxf(m, s);
            const float alpha  = isfinite(m) ? expf(m - next_m) : 0.0F;
            const float w      = expf(s - next_m);
            l                  = fmaf(l, alpha, w);
            m                  = next_m;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    const float vv = v_f16 ? __half2float(__ushort_as_half(v_row[d]))
                                           : __bfloat162float(__ushort_as_bfloat16(v_row[d]));
                    o_reg[c]       = fmaf(w, vv, o_reg[c] * alpha);
                }
            }
        };

        for (int kp = k_begin; kp < k_end; ++kp) {
            bool ok = true;
            if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                const int diff = q_pos - kp;
                ok             = (diff < static_cast<int>(args.window) &&
                      -diff < static_cast<int>(args.window));
            } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                const int diff = q_pos - kp;
                ok             = (diff >= 0 && diff < static_cast<int>(args.window));
            }
            if (!ok) { continue; }
            if constexpr (IsPaged) {
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> paged.page_shift;
                const std::uint32_t tip  = static_cast<std::uint32_t>(kp) & paged.page_mask;
                const std::uint64_t poff = resolve_logical_page_offset_any(paged, table_row, lp);
                if (poff == context::kInvalidByteOffset) { continue; }
                const std::size_t srow = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
                const auto* k_row      = reinterpret_cast<const __nv_bfloat16*>(
                                        paged.arena_base + poff + paged.k_data_off) +
                                    srow * D;
                const auto* v_row = reinterpret_cast<const std::uint16_t*>(
                                        paged.arena_base + poff + paged.v_data_off) +
                                    srow * D;
                attend_key(k_row, v_row, paged.v_is_f16);
            } else {
                const std::uint32_t ukp  = static_cast<std::uint32_t>(kp);
                const std::uint32_t slot = ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                attend_key(ring_k_head + static_cast<std::size_t>(slot) * D,
                           ring_v_head + static_cast<std::size_t>(slot) * D, ring.v_is_f16);
            }
        }

        for (int j = j_begin; j < j_end; ++j) {
            const int kpos = batch_pos != nullptr ? batch_pos[j] : (L + j);
            bool ok        = true;
            if constexpr (Vis == ContextSwaVis::PagedFullCausal) {
                ok = (j <= tok);
            } else if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                const int diff = q_pos - kpos;
                ok             = (diff < static_cast<int>(args.window) &&
                      -diff < static_cast<int>(args.window));
            } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                const int diff = q_pos - kpos;
                ok             = (diff >= 0 && diff < static_cast<int>(args.window));
            }
            if (!ok) { continue; }
            const std::int64_t tbase = (static_cast<std::int64_t>(j) * kv_heads + kv_head) * D;
            attend_key(qk_ptr + tbase, reinterpret_cast<const std::uint16_t*>(qv_ptr + tbase),
                       false);
        }

        if (slice.num_splits == 1) {
            const float inv_l          = l > 0.0F ? (1.0F / l) : 0.0F;
            const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
            __nv_bfloat16* dst         = out_ptr + row_off * D;
            const __nv_bfloat16* gptr  = gate_base != nullptr ? (gate_base + row_off * D) : nullptr;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    float val = o_reg[c] * inv_l;
                    if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                    dst[d] = __float2bfloat16_rn(val);
                }
            }
            if (lse_ptr != nullptr && lane == 0) { lse_ptr[row_off] = natural_lse(m, l); }
        } else {
            const int slot          = slice.partial_base + slice.local_split;
            const std::int64_t prow = partial_row_index(slot, tok, qh, tokens, q_heads, args.split.pool_splits);
            float* dst              = args.partials.acc + prow * D;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { dst[d] = o_reg[c]; }
            }
            if (lane == 0) {
                args.partials.m[prow] = m;
                args.partials.l[prow] = l;
            }
        }
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

inline bool ptr_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
}

template <bool IsPaged>
inline bool context_swa_hmma_aligned(const ContextSwaLaunchArgs& args,
                                     const PagedKvDeviceDesc& paged,
                                     const CyclicRingDeviceDesc& ring) noexcept {
    if (!ptr_aligned16(args.q) || !ptr_aligned16(args.out) || !ptr_aligned16(args.query_k) ||
        !ptr_aligned16(args.query_v) ||
        (args.split.uses_partials && !ptr_aligned16(args.partials.acc))) {
        return false;
    }
    if constexpr (IsPaged) {
        return ptr_aligned16(paged.arena_base) && ((paged.k_data_off & 15U) == 0U) &&
               ((paged.v_data_off & 15U) == 0U);
    } else {
        return ptr_aligned16(ring.arena_base) && ((ring.k_field_off & 15U) == 0U) &&
               ((ring.v_field_off & 15U) == 0U);
    }
}

template <bool IsPaged, ContextSwaVis Vis>
inline void dispatch_context_swa_split(const ContextSwaLaunchArgs& args,
                                       const PagedKvDeviceDesc& paged,
                                       const CyclicRingDeviceDesc& ring, cudaStream_t stream) {
    const bool simple_math = args.mod.logit_softcap == 0.0F && args.mod.sinks == nullptr &&
                             args.mod.output_gate == nullptr;
    const bool can_mma = simple_math && (!IsPaged || (!paged.host_direct && paged.cp_size <= 1U)) &&
                         v100_has_tier1_context_swa_mma(args.geom) &&
                         context_swa_hmma_aligned<IsPaged>(args, paged, ring);
    const bool v_f16 = IsPaged ? paged.v_is_f16 : ring.v_is_f16;

    if (can_mma) {
        const int g      = args.geom.group_size();
        const int rows   = args.tokens * g;
        const int warps  = rows <= 16 ? 2 : (rows <= 32 ? 4 : (rows <= 48 ? 6 : 8));
        const int br     = warps * 8;
        const int qtiles = common::div_up(rows, br);
        const dim3 grid(static_cast<unsigned>(args.geom.kv_heads * qtiles),
                        static_cast<unsigned>(args.split.pool_splits), 1U);
        const dim3 block(static_cast<unsigned>(warps * 32), 1U, 1U);

        auto launch_gw = [&]<int G, int W, bool F16>() {
            context_swa_hmma_d128_kernel<IsPaged, Vis, G, W, F16>
                <<<grid, block, 0, stream>>>(args, paged, ring, qtiles);
            CUDA_CHECK(cudaGetLastError());
        };
        auto launch_g = [&]<int G>() {
            if (v_f16) {
                if (warps == 2) launch_gw.template operator()<G, 2, true>();
                else if (warps == 4) launch_gw.template operator()<G, 4, true>();
                else if (warps == 6) launch_gw.template operator()<G, 6, true>();
                else launch_gw.template operator()<G, 8, true>();
            } else {
                if (warps == 2) launch_gw.template operator()<G, 2, false>();
                else if (warps == 4) launch_gw.template operator()<G, 4, false>();
                else if (warps == 6) launch_gw.template operator()<G, 6, false>();
                else launch_gw.template operator()<G, 8, false>();
            }
        };
        if (g == 3) launch_g.template operator()<3>();
        else if (g == 4) launch_g.template operator()<4>();
        else launch_g.template operator()<8>();

        if (args.split.uses_partials) {
            launch_context_swa_reduce(args, qtiles, br, /*log2_max=*/false, stream);
        }
        return;
    }

    const int qtiles = common::div_up(args.tokens * args.geom.group_size(), 16);
    const dim3 grid(static_cast<unsigned>(args.split.pool_splits),
                    static_cast<unsigned>(args.geom.kv_heads * qtiles), 1U);
    context_swa_general_warp_kernel<IsPaged, Vis>
        <<<grid, 128, 0, stream>>>(args, paged, ring, qtiles);
    CUDA_CHECK(cudaGetLastError());
    if (args.split.uses_partials) {
        launch_context_swa_reduce(args, qtiles, 16, /*log2_max=*/false, stream);
    }
}

} // namespace ninfer::ops::v100_attn
