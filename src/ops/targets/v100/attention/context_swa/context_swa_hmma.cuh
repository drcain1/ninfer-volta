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

// ============================================================================
// Tier-1 Native Volta HMMA.884 Context-Query & Cyclic-SWA Engine
// (D == 128, GroupSize in {3, 4, 8}, KeyBlock == 32, WarpsPerCta in {1, 2, 3, 4})
//   - Register-only P shuffles + overlayed K/V SMEM (<= 25 KiB total, zero spills)
//   - Per-row Pow2Scale on Q/K + dynamic V tile scaling (exact across full BF16 range)
//   - Contiguous FP32 partials when split; direct BF16 write when unsplit
// ============================================================================
template <bool IsPaged, ContextSwaVis Vis, int GroupSize, int WarpsPerCta, bool ValueIsF16>
__launch_bounds__(WarpsPerCta * 32, 2) __global__
    void context_swa_hmma_d128_kernel(ContextSwaLaunchArgs args, PagedKvDeviceDesc paged,
                                      CyclicRingDeviceDesc ring, int q_tiles_per_head) {
    constexpr int D           = 128;
    constexpr int KeyBlock    = 32;
    constexpr int Threads     = WarpsPerCta * 32;
    constexpr int Br          = WarpsPerCta * 16;
    constexpr int RowB        = D * 2;
    constexpr int kPageWindow = 32;

    const int y_id      = static_cast<int>(blockIdx.x);
    const int worker_id = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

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

    const std::int64_t q_batch_off  = static_cast<std::int64_t>(b) * tokens * q_heads * D;
    const std::int64_t kv_batch_off = static_cast<std::int64_t>(b) * tokens * kv_heads * D;
    const __nv_bfloat16* q_ptr      = args.q + q_batch_off;
    const __nv_bfloat16* qk_ptr     = args.query_k + kv_batch_off;
    const __nv_bfloat16* qv_ptr     = args.query_v + kv_batch_off;
    __nv_bfloat16* out_ptr          = args.out + q_batch_off;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads)
            : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = tid >> 4; r < Br; r += Threads >> 4) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok = gr / GroupSize;
                const int qh  = kv_head * GroupSize + (gr - tok * GroupSize);
                const int sub = tid & 15;
                __nv_bfloat16* dst =
                    out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + sub * 8;
                common::store_vec(dst, make_int4(0, 0, 0, 0));
                if (lse_ptr != nullptr && sub == 0) {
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
    const int ctx_tiles_all = ctx_count > 0 ? ((ctx_count + KeyBlock - 1) / KeyBlock) : 0;
    const int tile_begin    = slice.tile_begin;
    const int total_iters   = slice.tile_end - slice.tile_begin;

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
    const std::int32_t table_row = IsPaged ? args.tbl_rows[b] : 0;
    const int total_pages =
        (IsPaged && L > 0) ? ((L + static_cast<int>(paged.page_mask)) >> paged.page_shift) : 0;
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

    // Stage warp's 16 Q rows into XOR-swizzled FP16 SMEM with exact per-row Pow2Scale.
    for (int i = 0; i < 16; ++i) {
        const int r     = warp * 16 + i;
        const int gr    = row_base + r;
        const int tok   = gr < row_count ? (gr / GroupSize) : tokens;
        const int qh    = gr < row_count ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
        const bool live = (gr < row_count) && (tok < valid);
        const __nv_bfloat16* q_row =
            live ? (q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D) : nullptr;
        float qv[4];
        float amax = 0.0F;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d   = c * 32 + lane;
            const float x = live ? __bfloat162float(q_row[d]) : 0.0F;
            qv[c]         = x;
            amax          = fmaxf(amax, fabsf(x));
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw = (r & 3) | ((r >> 1) & 4);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d     = c * 32 + lane;
            const int blk   = d >> 6;
            const int sub8  = (d >> 3) & 7;
            const int dst_d = (blk << 6) | ((sub8 ^ sw) << 3) | (d & 7);
            s_q[r * D + dst_d] = __float2half_rn(qv[c] * ps.scale);
        }
    }
    __syncthreads();

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int base_r   = warp * 16 + lane_row;

    const std::uint32_t qr0_base    = qs_base + static_cast<std::uint32_t>((warp * 16 + a_row) * RowB);
    const std::uint32_t q_swiz_xor  = static_cast<std::uint32_t>((a_row & 3) | ((a_row >> 1) & 4)) * 16U;
    const std::uint32_t q1_swiz_xor = q_swiz_xor ^ 64U;
    const int k_local              = qp * 8 + a_row;
    const std::uint32_t k0_base    = ks_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;

    const int v_sub               = (2 * qp + h) ^ (t & 1);
    const int v_flip              = (t & 2) ? 8 : 0;
    const std::uint32_t v_base_ev = ks_base + static_cast<std::uint32_t>((t * D + (v_sub + v_flip) * 4) * 2);
    const std::uint32_t v_base_od =
        ks_base + static_cast<std::uint32_t>((t * D + (v_sub + (8 - v_flip)) * 4) * 2);

    const std::int32_t* batch_pos =
        args.anchor_is_positions ? (args.anchor + static_cast<std::int64_t>(b) * tokens) : nullptr;
    const float scale_l2 = args.mod.scale * kLog2E;

    float q_scale_a[2], q_scale_b[2];
    int tok_a[2], tok_b[2], qpos_a[2], qpos_b[2];
    bool live_a[2], live_b[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int ra  = base_r + m * 8;
        const int rb  = ra + 2;
        const int gra = row_base + ra;
        const int grb = row_base + rb;
        tok_a[m]      = gra < row_count ? (gra / GroupSize) : tokens;
        tok_b[m]      = grb < row_count ? (grb / GroupSize) : tokens;
        live_a[m]     = (gra < row_count) && (tok_a[m] < valid);
        live_b[m]     = (grb < row_count) && (tok_b[m] < valid);
        qpos_a[m]     = live_a[m] ? (batch_pos != nullptr ? batch_pos[tok_a[m]] : (L + tok_a[m])) : 0;
        qpos_b[m]     = live_b[m] ? (batch_pos != nullptr ? batch_pos[tok_b[m]] : (L + tok_b[m])) : 0;
        q_scale_a[m]  = scale_l2 * s_q_inv[ra];
        q_scale_b[m]  = scale_l2 * s_q_inv[rb];
    }

    float m_a[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float m_b[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_a[2] = {0.0F, 0.0F};
    float l_b[2] = {0.0F, 0.0F};
    float acc[2][4][8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[m][n][i] = 0.0F; }
        }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    auto ensure_page_window = [&](int lp0, int lp1) {
        if constexpr (IsPaged) {
            if (lp0 < page_win_base || lp1 >= page_win_base + kPageWindow) {
                page_win_base = lp0;
                const int cnt = min(kPageWindow, total_pages - page_win_base);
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

        // Stage K tile into XOR-swizzled FP16 SMEM with exact per-row Pow2Scale.
        for (int kr = warp; kr < KeyBlock; kr += WarpsPerCta) {
            const bool ok = kr < vcnt;
            const __nv_bfloat16* k_row = nullptr;
            int kpos_val = 0;
            if (ok) {
                if (is_temp) {
                    const int tcol = key0 + kr;
                    k_row          = qk_ptr + (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D;
                    kpos_val       = batch_pos != nullptr ? batch_pos[tcol] : (L + tcol);
                } else {
                    const int kp = key0 + kr;
                    kpos_val     = kp;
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
                        const std::uint32_t ukp  = static_cast<std::uint32_t>(kp);
                        const std::uint32_t slot = ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                        k_row = ring_k_head + static_cast<std::size_t>(slot) * D;
                    }
                }
            }
            if (lane == 0) { s_k_pos[kr] = kpos_val; }
            float kv[4];
            float amax = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d   = c * 32 + lane;
                const float x = (k_row != nullptr) ? __bfloat162float(k_row[d]) : 0.0F;
                kv[c]         = x;
                amax          = fmaxf(amax, fabsf(x));
            }
            amax               = common::warp_max<32>(amax);
            const Pow2Scale ps = make_pow2_scale(amax);
            if (lane == 0) { s_k_inv[kr] = (k_row != nullptr) ? ps.inv : -1.0F; }
            const int sw = (kr & 3) | ((kr >> 1) & 4);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d     = c * 32 + lane;
                const int blk   = d >> 6;
                const int sub8  = (d >> 3) & 7;
                const int dst_d = (blk << 6) | ((sub8 ^ sw) << 3) | (d & 7);
                s_kv[kr * D + dst_d] = __float2half_rn(kv[c] * ps.scale);
            }
        }
        __syncthreads();

        // S = Q * K^T via HMMA.884 row.col
        float s[2][8];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { s[m][i] = 0.0F; }
        }
#pragma unroll
        for (int chunk = 0; chunk < 16; ++chunk) {
            const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
            const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
            const std::uint32_t q_off  = blk + (sub ^ q_swiz_xor);
            const std::uint32_t q1_off = blk + (sub ^ q1_swiz_xor);
            const std::uint32_t k_off  = blk + (sub ^ k_swiz_xor);
            const uint4 q0             = lds128(qr0_base + q_off);
            const uint4 q1             = lds128(qr0_base + 8 * RowB + q1_off);
            const uint4 k0v           = lds128(k0_base + k_off);
            hmma_row_col(s[0], q0.x, q0.y, k0v.x, k0v.y);
            hmma_row_col(s[1], q1.x, q1.y, k0v.x, k0v.y);
            hmma_row_col(s[0], q0.z, q0.w, k0v.z, k0v.w);
            hmma_row_col(s[1], q1.z, q1.w, k0v.z, k0v.w);
        }

        const int col0 = qp * 8 + (lane & 2);
        const float k_inv_col[4] = {s_k_inv[col0], s_k_inv[col0 + 1], s_k_inv[col0 + 4],
                                    s_k_inv[col0 + 5]};
        const int k_pos_col[4]   = {s_k_pos[col0], s_k_pos[col0 + 1], s_k_pos[col0 + 4],
                                    s_k_pos[col0 + 5]};

        __syncthreads();

        // Check V tile magnitude (skip scan if context V is already FP16 and scale == 1.0).
        float v_rescale_acc = 1.0F;
        const bool need_v_scan = is_temp || !ValueIsF16 || (v_scale_cur != 1.0F);
        if (need_v_scan) {
            float local_v_amax = 0.0F;
            for (int vr = warp; vr < KeyBlock; vr += WarpsPerCta) {
                if (vr >= vcnt) { continue; }
                const std::uint16_t* v_row = nullptr;
                bool src_f16               = false;
                if (is_temp) {
                    const int tcol = key0 + vr;
                    v_row          = reinterpret_cast<const std::uint16_t*>(
                        qv_ptr + (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D);
                } else {
                    const int kp = key0 + vr;
                    src_f16      = ValueIsF16;
                    if constexpr (IsPaged) {
                        const int lp             = kp >> paged.page_shift;
                        const int tip            = kp & static_cast<int>(paged.page_mask);
                        const std::uint64_t poff = (lp == p0) ? off0 : off1;
                        if (poff != context::kInvalidByteOffset) {
                            v_row = reinterpret_cast<const std::uint16_t*>(
                                        paged.arena_base + poff + paged.v_data_off) +
                                    kv_head_page_el + static_cast<std::size_t>(tip) * D;
                        }
                    } else {
                        const std::uint32_t ukp  = static_cast<std::uint32_t>(kp);
                        const std::uint32_t slot = ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                        v_row = ring_v_head + static_cast<std::size_t>(slot) * D;
                    }
                }
                if (v_row != nullptr) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int d = c * 32 + lane;
                        const float x = src_f16 ? __half2float(__ushort_as_half(v_row[d]))
                                                : __bfloat162float(__ushort_as_bfloat16(v_row[d]));
                        local_v_amax = fmaxf(local_v_amax, fabsf(x));
                    }
                }
            }
            local_v_amax = common::warp_max<32>(local_v_amax);
            if (lane == 0) { s_v_amax_w[warp] = local_v_amax; }
            __syncthreads();

            float tile_v_amax = s_v_amax_w[0];
#pragma unroll
            for (int w = 1; w < WarpsPerCta; ++w) {
                tile_v_amax = fmaxf(tile_v_amax, s_v_amax_w[w]);
            }
            if (tile_v_amax > 0.0F) {
                const bool need_init =
                    (!v_scaled_init) && (tile_v_amax > 32768.0F || tile_v_amax < 1.0e-2F);
                const bool need_grow = (tile_v_amax * v_scale_cur > 32768.0F);
                v_scaled_init        = true;
                if (need_init || need_grow) {
                    const Pow2Scale vs = make_pow2_scale(tile_v_amax);
                    v_rescale_acc      = vs.scale * v_inv_cur;
                    v_scale_cur        = vs.scale;
                    v_inv_cur          = vs.inv;
                }
            }
        } else {
            v_scaled_init = true;
        }

        // Stage V tile (32 x 128) with Volta V swizzle into s_kv.
        for (int chunk = tid; chunk < KeyBlock * (D / 8); chunk += Threads) {
            const int vr   = chunk >> 4;
            const int vc   = chunk & 15;
            const bool ok  = vr < vcnt;
            uint4 v_h      = make_uint4(0U, 0U, 0U, 0U);
            if (ok) {
                if (!is_temp && ValueIsF16 && v_scale_cur == 1.0F) {
                    const int kp = key0 + vr;
                    const __half* v_src = nullptr;
                    if constexpr (IsPaged) {
                        const int lp             = kp >> paged.page_shift;
                        const int tip            = kp & static_cast<int>(paged.page_mask);
                        const std::uint64_t poff = (lp == p0) ? off0 : off1;
                        if (poff != context::kInvalidByteOffset) {
                            v_src = reinterpret_cast<const __half*>(paged.arena_base + poff +
                                                                    paged.v_data_off) +
                                    kv_head_page_el + static_cast<std::size_t>(tip) * D + vc * 8;
                        }
                    } else {
                        const std::uint32_t ukp  = static_cast<std::uint32_t>(kp);
                        const std::uint32_t slot = ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                        v_src = reinterpret_cast<const __half*>(
                                    ring_v_head + static_cast<std::size_t>(slot) * D) +
                                vc * 8;
                    }
                    if (v_src != nullptr) {
                        const uint4 raw = common::load_vec<uint4>(v_src);
                        v_h = (vr & 1) ? make_uint4(raw.z, raw.w, raw.x, raw.y) : raw;
                    }
                } else {
                    const std::uint16_t* v_src = nullptr;
                    bool src_f16               = false;
                    if (is_temp) {
                        const int tcol = key0 + vr;
                        v_src          = reinterpret_cast<const std::uint16_t*>(
                                    qv_ptr + (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D) +
                                vc * 8;
                    } else {
                        const int kp = key0 + vr;
                        src_f16      = ValueIsF16;
                        if constexpr (IsPaged) {
                            const int lp             = kp >> paged.page_shift;
                            const int tip            = kp & static_cast<int>(paged.page_mask);
                            const std::uint64_t poff = (lp == p0) ? off0 : off1;
                            if (poff != context::kInvalidByteOffset) {
                                v_src = reinterpret_cast<const std::uint16_t*>(
                                            paged.arena_base + poff + paged.v_data_off) +
                                        kv_head_page_el + static_cast<std::size_t>(tip) * D + vc * 8;
                            }
                        } else {
                            const std::uint32_t ukp  = static_cast<std::uint32_t>(kp);
                            const std::uint32_t slot = ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                            v_src = ring_v_head + static_cast<std::size_t>(slot) * D + vc * 8;
                        }
                    }
                    if (v_src != nullptr) {
                        auto ld = [&](int j) -> float {
                            return src_f16 ? __half2float(__ushort_as_half(v_src[j]))
                                           : __bfloat162float(__ushort_as_bfloat16(v_src[j]));
                        };
                        const unsigned h0 = common::pack_f16x2(ld(0) * v_scale_cur, ld(1) * v_scale_cur);
                        const unsigned h1 = common::pack_f16x2(ld(2) * v_scale_cur, ld(3) * v_scale_cur);
                        const unsigned h2 = common::pack_f16x2(ld(4) * v_scale_cur, ld(5) * v_scale_cur);
                        const unsigned h3 = common::pack_f16x2(ld(6) * v_scale_cur, ld(7) * v_scale_cur);
                        v_h = (vr & 1) ? make_uint4(h2, h3, h0, h1) : make_uint4(h0, h1, h2, h3);
                    }
                }
            }
            const std::uint32_t row_adr = ks_base + static_cast<std::uint32_t>(vr * RowB);
            const std::uint32_t sw_u4   = (vr & 2) ? 64U : 0U;
            sts128(row_adr + ((static_cast<std::uint32_t>(vc) * 16U) ^ sw_u4), v_h);
        }

        // Apply exact visibility mask + online softmax + pack P in registers.
        unsigned p_reg[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float bm_a = -CUDART_INF_F;
            float bm_b = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ci     = ((i & 4) >> 1) | (i & 1);
                const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool upper = (i & 2) != 0;
                const bool qlive = upper ? live_b[m] : live_a[m];
                bool keep        = qlive && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F);
                if (keep) {
                    if constexpr (Vis == ContextSwaVis::PagedFullCausal) {
                        if (is_temp) {
                            const int qtok = upper ? tok_b[m] : tok_a[m];
                            keep           = (key0 + kcol <= qtok);
                        }
                    } else if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                        const int qpos = upper ? qpos_b[m] : qpos_a[m];
                        const int diff = qpos - k_pos_col[ci];
                        const int w    = static_cast<int>(args.window);
                        keep           = (diff < w && -diff < w);
                    } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                        const int qpos = upper ? qpos_b[m] : qpos_a[m];
                        const int diff = qpos - k_pos_col[ci];
                        keep           = (diff >= 0 && diff < static_cast<int>(args.window));
                    }
                }
                const float sc = (upper ? q_scale_b[m] : q_scale_a[m]) * k_inv_col[ci];
                s[m][i]        = keep ? (s[m][i] * sc) : -CUDART_INF_F;
                if (upper) {
                    bm_b = fmaxf(bm_b, s[m][i]);
                } else {
                    bm_a = fmaxf(bm_a, s[m][i]);
                }
            }
            bm_a = qp_row_max3(bm_a);
            bm_b = qp_row_max3(bm_b);

            const float nm_a    = fmaxf(m_a[m], bm_a);
            const float nm_b    = fmaxf(m_b[m], bm_b);
            const float alpha_a = isfinite(m_a[m]) ? common::exp2_approx(m_a[m] - nm_a) : 0.0F;
            const float alpha_b = isfinite(m_b[m]) ? common::exp2_approx(m_b[m] - nm_b) : 0.0F;
            float bl_a          = 0.0F;
            float bl_b          = 0.0F;

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i      = g * 2;
                const bool upper = (g & 1) != 0;
                const float nm   = upper ? nm_b : nm_a;
                const float p0   = (isfinite(nm) && isfinite(s[m][i]))
                                       ? common::exp2_approx(s[m][i] - nm)
                                       : 0.0F;
                const float p1   = (isfinite(nm) && isfinite(s[m][i + 1]))
                                       ? common::exp2_approx(s[m][i + 1] - nm)
                                       : 0.0F;
                if (upper) {
                    bl_b += p0 + p1;
                } else {
                    bl_a += p0 + p1;
                }
                const __half2 h2 = __floats2half2_rn(p0, p1);
                p_reg[m][g]      = *reinterpret_cast<const unsigned*>(&h2);
            }
            bl_a = qp_row_sum3(bl_a);
            bl_b = qp_row_sum3(bl_b);

            l_a[m] = fmaf(l_a[m], alpha_a, bl_a);
            l_b[m] = fmaf(l_b[m], alpha_b, bl_b);
            m_a[m] = nm_a;
            m_b[m] = nm_b;

            const float acc_scale_a = alpha_a * v_rescale_acc;
            const float acc_scale_b = alpha_b * v_rescale_acc;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[m][n][i] *= (i & 2) ? acc_scale_b : acc_scale_a; }
            }
        }

        __syncthreads();

        // O += P * V via register-shuffled P and HMMA.884 row.row
#pragma unroll 2
        for (int step = 0; step < 8; ++step) {
            const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
            const int src_y  = src_x | 2;
            const int lo_idx = (step & 1) ? 2 : 0;
            const int hi_idx = lo_idx + 1;

            const unsigned x0l = __shfl_sync(0xffffffffU, p_reg[0][lo_idx], src_x);
            const unsigned x0h = __shfl_sync(0xffffffffU, p_reg[0][hi_idx], src_x);
            const unsigned y0l = __shfl_sync(0xffffffffU, p_reg[0][lo_idx], src_y);
            const unsigned y0h = __shfl_sync(0xffffffffU, p_reg[0][hi_idx], src_y);
            const unsigned p0x = (lane & 2) ? x0h : x0l;
            const unsigned p0y = (lane & 2) ? y0h : y0l;

            const unsigned x1l = __shfl_sync(0xffffffffU, p_reg[1][lo_idx], src_x);
            const unsigned x1h = __shfl_sync(0xffffffffU, p_reg[1][hi_idx], src_x);
            const unsigned y1l = __shfl_sync(0xffffffffU, p_reg[1][lo_idx], src_y);
            const unsigned y1h = __shfl_sync(0xffffffffU, p_reg[1][hi_idx], src_y);
            const unsigned p1x = (lane & 2) ? x1h : x1l;
            const unsigned p1y = (lane & 2) ? y1h : y1l;

            const std::uint32_t row_off = static_cast<std::uint32_t>(4 * step * RowB);
            const std::uint32_t ve      = v_base_ev + row_off;
            const std::uint32_t vo      = v_base_od + row_off;

            const uint2 v0 = lds64(ve + 0);
            hmma_row_row(acc[0][0], p0x, p0y, v0.x, v0.y);
            hmma_row_row(acc[1][0], p1x, p1y, v0.x, v0.y);
            const uint2 v1 = lds64(vo + 0);
            hmma_row_row(acc[0][1], p0x, p0y, v1.x, v1.y);
            hmma_row_row(acc[1][1], p1x, p1y, v1.x, v1.y);
            const uint2 v2 = lds64(ve + 128);
            hmma_row_row(acc[0][2], p0x, p0y, v2.x, v2.y);
            hmma_row_row(acc[1][2], p1x, p1y, v2.x, v2.y);
            const uint2 v3 = lds64(vo + 128);
            hmma_row_row(acc[0][3], p0x, p0y, v3.x, v3.y);
            hmma_row_row(acc[1][3], p1x, p1y, v3.x, v3.y);
        }
        __syncthreads();
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }

    // Epilogue: direct BF16 write (num_splits == 1) or contiguous FP32 partial write (num_splits > 1)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int gra = row_base + base_r + m * 8;
        const int grb = gra + 2;

        if (slice.num_splits == 1) {
            const float inv_a = l_a[m] > 0.0F ? (v_inv_cur / l_a[m]) : 0.0F;
            const float inv_b = l_b[m] > 0.0F ? (v_inv_cur / l_b[m]) : 0.0F;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper = (i & 2) != 0;
                    const int gr     = upper ? grb : gra;
                    if (gr >= row_count) { continue; }
                    const int tok  = upper ? tok_b[m] : tok_a[m];
                    const bool lv  = upper ? live_b[m] : live_a[m];
                    const int qh   = kv_head * GroupSize + (gr - tok * GroupSize);
                    const int d    = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                    __nv_bfloat16* dst =
                        out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + d;
                    if (!lv) {
                        common::store_vec(dst, 0U);
                    } else {
                        const float inv = upper ? inv_b : inv_a;
                        common::store_vec(
                            dst, common::pack_bf16x2(acc[m][n][i] * inv, acc[m][n][i + 1] * inv));
                    }
                }
            }
            if (lse_ptr != nullptr && (lane & 14) == 0) {
                if (gra < row_count) {
                    const int qha = kv_head * GroupSize + (gra - tok_a[m] * GroupSize);
                    lse_ptr[static_cast<std::int64_t>(tok_a[m]) * q_heads + qha] =
                        live_a[m] ? natural_lse_from_log2(m_a[m], l_a[m]) : -CUDART_INF_F;
                }
                if (grb < row_count) {
                    const int qhb = kv_head * GroupSize + (grb - tok_b[m] * GroupSize);
                    lse_ptr[static_cast<std::int64_t>(tok_b[m]) * q_heads + qhb] =
                        live_b[m] ? natural_lse_from_log2(m_b[m], l_b[m]) : -CUDART_INF_F;
                }
            }
        } else {
            const int slot = slice.partial_base + slice.local_split;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper = (i & 2) != 0;
                    const int gr     = upper ? grb : gra;
                    const bool lv    = upper ? live_b[m] : live_a[m];
                    if (gr >= row_count || !lv) { continue; }
                    const int tok = upper ? tok_b[m] : tok_a[m];
                    const int qh  = kv_head * GroupSize + (gr - tok * GroupSize);
                    const int d   = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                    const std::int64_t prow =
                        partial_row_index(slot, tok, qh, tokens, q_heads, args.split.pool_splits);
                    float* dst = args.partials.acc + prow * D + d;
                    dst[0]     = acc[m][n][i] * v_inv_cur;
                    dst[1]     = acc[m][n][i + 1] * v_inv_cur;
                }
            }
            if ((lane & 14) == 0) {
                if (gra < row_count && live_a[m]) {
                    const int qha = kv_head * GroupSize + (gra - tok_a[m] * GroupSize);
                    const std::int64_t prow = partial_row_index(
                        slot, tok_a[m], qha, tokens, q_heads, args.split.pool_splits);
                    args.partials.m[prow] = isfinite(m_a[m]) ? (m_a[m] * kLn2) : -CUDART_INF_F;
                    args.partials.l[prow] = l_a[m];
                }
                if (grb < row_count && live_b[m]) {
                    const int qhb = kv_head * GroupSize + (grb - tok_b[m] * GroupSize);
                    const std::int64_t prow = partial_row_index(
                        slot, tok_b[m], qhb, tokens, q_heads, args.split.pool_splits);
                    args.partials.m[prow] = isfinite(m_b[m]) ? (m_b[m] * kLn2) : -CUDART_INF_F;
                    args.partials.l[prow] = l_b[m];
                }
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

template <bool IsPaged, ContextSwaVis Vis>
inline void dispatch_context_swa_split(const ContextSwaLaunchArgs& args,
                                       const PagedKvDeviceDesc& paged,
                                       const CyclicRingDeviceDesc& ring, cudaStream_t stream) {
    const bool simple_math = args.mod.logit_softcap == 0.0F && args.mod.sinks == nullptr &&
                             args.mod.output_gate == nullptr;
    const bool can_mma = simple_math && (!IsPaged || (!paged.host_direct && paged.cp_size <= 1U)) &&
                         v100_has_tier1_context_swa_mma(args.geom);
    const bool v_f16 = IsPaged ? paged.v_is_f16 : ring.v_is_f16;

    if (can_mma) {
        const int g      = args.geom.group_size();
        const int rows   = args.tokens * g;
        const int warps  = rows <= 16 ? 1 : (rows <= 32 ? 2 : (rows <= 48 ? 3 : 4));
        const int br     = warps * 16;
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
                if (warps == 1) launch_gw.template operator()<G, 1, true>();
                else if (warps == 2) launch_gw.template operator()<G, 2, true>();
                else if (warps == 3) launch_gw.template operator()<G, 3, true>();
                else launch_gw.template operator()<G, 4, true>();
            } else {
                if (warps == 1) launch_gw.template operator()<G, 1, false>();
                else if (warps == 2) launch_gw.template operator()<G, 2, false>();
                else if (warps == 3) launch_gw.template operator()<G, 3, false>();
                else launch_gw.template operator()<G, 4, false>();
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
