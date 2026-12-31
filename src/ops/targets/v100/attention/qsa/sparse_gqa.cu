#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/causal/common_dev.cuh"
#include "targets/v100/attention/core/hadamard.cuh"
#include "targets/v100/attention/core/kv_codec.cuh"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/split_pool_dev.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/qsa/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::v100_attn {
namespace {

constexpr float kQsaScale     = 0.0625F; // 1 / sqrt(256)
constexpr float kQsaScaleLog2 = kQsaScale * kLog2E;

__device__ __forceinline__ int qsa_locate_seg(const QsaSparseGqaLaunchArgs& a, int q) {
    if (!a.is_ragged) { return q / a.tokens; }
    int lo = 0, hi = a.num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (a.cu_seqlens[mid] <= q) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

__device__ __forceinline__ bool qsa_query_live(const QsaSparseGqaLaunchArgs& a, int q) {
    if (!a.is_ragged && a.valid_cols != nullptr) {
        const int b = q / a.tokens;
        const int t = q - b * a.tokens;
        if (t >= a.valid_cols[b]) { return false; }
    }
    return a.positions[q] >= 0;
}

__device__ __forceinline__ int qsa_query_work_blocks(const QsaSparseGqaLaunchArgs& a, int q) {
    if (!qsa_query_live(a, q)) { return 0; }
    const int pos = a.positions[q];
    const int cnt = max(0, min(a.top_k, a.block_counts[q]));
    const int tail = (pos + 1) & 3;
    if (cnt == 0 && tail == 0) { return 0; }
    return max(1, cnt);
}

// ============================================================================
// 1. Zero-Workspace General Fallback (arbitrary GQA ratio or top_k > 512)
// ============================================================================
__global__ void qsa_sparse_gqa_general_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    const int q    = static_cast<int>(blockIdx.x);
    const int qh   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int Q    = a.is_ragged ? a.tokens : (a.tokens * a.batch);
    if (q >= Q || qh >= a.geom.query_heads) { return; }

    const std::int64_t row_off = static_cast<std::int64_t>(q) * a.geom.query_heads + qh;
    auto* dst                  = static_cast<__nv_bfloat16*>(a.out) + row_off * 256;

    if (!qsa_query_live(a, q)) {
        common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
        return;
    }

    const int pos    = a.positions[q];
    const int cnt    = max(0, min(a.top_k, a.block_counts[q]));
    const int tail_n = (pos + 1) & 3;
    if (cnt == 0 && tail_n == 0) {
        common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
        return;
    }

    const int seg     = qsa_locate_seg(a, q);
    const int tbl_row = a.table_rows[seg];
    const int kv_head = qh / (a.geom.query_heads / a.geom.kv_heads);
    const auto* q_row = static_cast<const __nv_bfloat16*>(a.query) + row_off * 256;

    __shared__ float s_buf[256];
    float q_reg[8], o_reg[8];
    if (a.hadamard_k) {
        float tmp[8];
        const uint4 raw = common::load_vec<uint4>(q_row + lane * 8);
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
        tmp[0] = f0.x; tmp[1] = f0.y; tmp[2] = f1.x; tmp[3] = f1.y;
        tmp[4] = f2.x; tmp[5] = f2.y; tmp[6] = f3.x; tmp[7] = f3.y;
        hadamard_d256_warp_contiguous(tmp, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s_buf[lane * 8 + i] = tmp[i]; }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[c] = s_buf[c * 32 + lane];
            o_reg[c] = 0.0F;
        }
        __syncwarp();
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[c] = __bfloat162float(q_row[c * 32 + lane]);
            o_reg[c] = 0.0F;
        }
    }

    float m = -CUDART_INF_F;
    float l = 0.0F;

    auto attend_token = [&](int kp) {
        const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
        const std::uint32_t tip  = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
        const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_row, lp);
        if (poff == context::kInvalidByteOffset) { return; }
        const std::uint8_t* page_ptr = a.main_desc.arena_base + poff;
        float k_reg[8], v_reg[8];
        kv_load_decoded_warp(page_ptr, a.main_desc.k_data_off, a.main_desc.k_scale_off, a.k_quant,
                             false, 256, kv_head, tip, a.main_desc.block_tokens, lane, k_reg);
        kv_load_decoded_warp(page_ptr, a.main_desc.v_data_off, a.main_desc.v_scale_off, a.v_quant,
                             a.main_desc.v_is_f16, 256, kv_head, tip, a.main_desc.block_tokens,
                             lane, v_reg);
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < 8; ++c) { dot = fmaf(q_reg[c], k_reg[c], dot); }
        dot                = common::warp_sum<32>(dot) * kQsaScale;
        const float next_m = fmaxf(m, dot);
        const float alpha  = isfinite(m) ? __expf(m - next_m) : 0.0F;
        const float w      = __expf(dot - next_m);
        l                  = fmaf(l, alpha, w);
        m                  = next_m;
#pragma unroll
        for (int c = 0; c < 8; ++c) { o_reg[c] = fmaf(w, v_reg[c], o_reg[c] * alpha); }
    };

    const std::int32_t* bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;
    for (int i = 0; i < cnt; ++i) {
        const int bbase = bids[i] * 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) { attend_token(bbase + s); }
    }
    const int tail_base = (pos + 1) - tail_n;
    for (int s = 0; s < tail_n; ++s) { attend_token(tail_base + s); }

    const float inv_l   = l > 0.0F ? (1.0F / l) : 0.0F;
    const auto* gptr    = static_cast<const __nv_bfloat16*>(a.output_gate) + row_off * 256;
    if (a.hadamard_v) {
#pragma unroll
        for (int c = 0; c < 8; ++c) { s_buf[c * 32 + lane] = o_reg[c] * inv_l; }
        __syncwarp();
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = s_buf[lane * 8 + i]; }
        __syncwarp();
        hadamard_d256_warp_contiguous(vals, lane);
        const uint4 graw = common::load_vec<uint4>(gptr + lane * 8);
        const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
        const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
        const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
        const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
        vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
        vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
        vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
        vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
        common::store_vec(dst + lane * 8,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            const float val =
                (o_reg[c] * inv_l) * common::sigmoid(__bfloat162float(gptr[d]));
            dst[d] = __float2bfloat16_rn(val);
        }
    }
}

// ============================================================================
// 2. Native Volta HMMA.884 Split-K Decode / Verify Engine (G in {4,6,8,12}, all 6 codecs)
//    - 1 warp for G<=8 (SingleM: 64 acc regs, 20 KiB SMEM -> 4+ CTAs/SM!)
//    - 1 warp for G==12 (2 M-parts, 24 KiB SMEM -> 2+ CTAs/SM!)
//    - Dynamic split pool via compute_warp_split_pool (Q<=128) or precomputed rows/workers (Q>128)
// ============================================================================
__global__ void qsa_build_large_decode_plan_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a,
                                                   int Q) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ unsigned long long s_total;
    __shared__ int s_active;
    __shared__ int s_shortest;
    __shared__ int s_any_split;
    if (tid == 0) {
        s_total     = 0ULL;
        s_active    = 0;
        s_shortest  = 0x7fffffff;
        s_any_split = 0;
    }
    __syncthreads();

    for (int q = tid; q < Q; q += static_cast<int>(blockDim.x)) {
        const int b = qsa_query_work_blocks(a, q);
        a.rows[q].blocks = b;
        if (b > 0) {
            atomicAdd(&s_total, static_cast<unsigned long long>(b));
            atomicAdd(&s_active, 1);
            atomicMin(&s_shortest, b);
        }
    }
    __syncthreads();

    const common::PersistentSplitConfig cfg{a.pool_splits, common::kQsaPoolSplitCap,
                                            common::kQsaMinSplitBlocks, 1, true};
    if (tid == 0) {
        int off = 0;
        for (int q = 0; q < Q; ++q) {
            const int b = a.rows[q].blocks;
            const int c = common::large_pool_count(cfg, b, s_active, s_shortest, s_total);
            a.rows[q].offset = off;
            a.rows[q].count  = c;
            if (c > 1) { s_any_split = 1; }
            for (int s = 0; s < c && (off + s) < a.pool_splits; ++s) { a.workers[off + s] = q; }
            off += c;
        }
        for (int w = off; w < a.pool_splits; ++w) { a.workers[w] = -1; }
        a.hdr->workers   = off;
        a.hdr->any_split = s_any_split;
    }
}

template <int G, common::KvCodecKind Codec>
__launch_bounds__(32, (G <= 8 ? 4 : 2)) __global__
    void qsa_volta_hmma_decode_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int Q) {
    static_assert(G == 4 || G == 6 || G == 8 || G == 12);
    constexpr int D          = 256;
    constexpr int KeySub     = 32; // 8 QSA blocks of 4 tokens!
    constexpr bool SingleM   = (G <= 8);
    constexpr int Br         = SingleM ? 8 : 16;
    constexpr int MParts     = SingleM ? 1 : 2;
    constexpr int RowB       = D * 2;
    constexpr bool NeedVScan = (Codec == common::KvCodecKind::Bf16Bf16 ||
                                Codec == common::KvCodecKind::Int8G64 ||
                                Codec == common::KvCodecKind::Fp8G128);

    const int slot    = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int lane    = static_cast<int>(threadIdx.x);

    int q = -1, local_split = 0, num_splits = 0, partial_base = 0;
    if (Q == 1) {
        const int wb = qsa_query_work_blocks(a, 0);
        if (wb <= 0) {
            if (slot == 0) {
                for (int h = 0; h < G; ++h) {
                    const int qh = kv_head * G + h;
                    common::store_vec(static_cast<__nv_bfloat16*>(a.out) +
                                          static_cast<std::int64_t>(qh) * D + lane * 8,
                                      make_uint4(0U, 0U, 0U, 0U));
                }
            }
            ninfer::pdl::trigger_dependents();
            return;
        }
        const int by_b = wb / common::kQsaMinSplitBlocks;
        int cap        = by_b < 1 ? 1 : by_b;
        if (cap > common::kQsaPoolSplitCap) { cap = common::kQsaPoolSplitCap; }
        num_splits   = min(a.pool_splits, cap);
        if (slot >= num_splits) {
            ninfer::pdl::trigger_dependents();
            return;
        }
        q            = 0;
        local_split  = slot;
        partial_base = 0;
    } else if (Q <= common::kQsaWarpPoolLimit) {
        const common::PersistentSplitConfig cfg{a.pool_splits, common::kQsaPoolSplitCap,
                                                common::kQsaMinSplitBlocks, 1, true};
        const auto pool = compute_warp_split_pool(cfg, Q, [&](int qi) {
            return qsa_query_work_blocks(a, qi);
        });
        const auto sl = pool.worker(slot);
        if (sl.batch < 0 || sl.num_splits <= 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
        q            = sl.batch;
        local_split  = sl.local_split;
        num_splits   = sl.num_splits;
        partial_base = sl.partial_base;
    } else {
        q = a.workers[slot];
        if (q < 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
        const auto r = a.rows[q];
        local_split  = slot - r.offset;
        num_splits   = r.count;
        partial_base = r.offset;
    }

    const int pos    = a.positions[q];
    const int cnt    = max(0, min(a.top_k, a.block_counts[q]));
    const int tail_n = (pos + 1) & 3;
    const int seg    = qsa_locate_seg(a, q);
    const int tbl_r  = a.table_rows[seg];

    const int base_b = cnt / num_splits;
    const int rem_b  = cnt - base_b * num_splits;
    const int b0     = local_split * base_b + min(local_split, rem_b);
    const int b1     = b0 + base_b + (local_split < rem_b ? 1 : 0);
    const int my_tail = (local_split == 0) ? tail_n : 0;

    __shared__ __align__(16) __half s_q[Br * D];
    __shared__ __align__(16) __half s_kv[KeySub * D];
    __shared__ float s_q_inv[Br];
    __shared__ float s_k_inv[KeySub];

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_kv);

    const auto* q_base_ptr = static_cast<const __nv_bfloat16*>(a.query) +
                             static_cast<std::int64_t>(q) * a.geom.query_heads * D;

    // Stage G query heads into XOR-swizzled FP16 SMEM with inline Hadamard + Pow2Scale
    for (int r = 0; r < Br; ++r) {
        const bool live = (r < G);
        float qv[8];
        float amax = 0.0F;
        if (live) {
            const auto* q_row = q_base_ptr + static_cast<std::int64_t>(kv_head * G + r) * D;
            const uint4 raw   = common::load_vec<uint4>(q_row + lane * 8);
            const float2 f0   = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1   = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2   = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3   = common::bf16x2_bits_to_float2(raw.w);
            qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
            qv[4] = f2.x; qv[5] = f2.y; qv[6] = f3.x; qv[7] = f3.y;
            if (a.hadamard_k) { hadamard_d256_warp_contiguous(qv, lane); }
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(qv[j])); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { qv[j] = 0.0F; }
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw      = (r & 3) | ((r >> 1) & 4);
        const int blk     = lane >> 3;
        const int sub8    = lane & 7;
        const int dst8    = (blk << 6) | ((sub8 ^ sw) << 3);
        const unsigned h0 = common::pack_f16x2(qv[0] * ps.scale, qv[1] * ps.scale);
        const unsigned h1 = common::pack_f16x2(qv[2] * ps.scale, qv[3] * ps.scale);
        const unsigned h2 = common::pack_f16x2(qv[4] * ps.scale, qv[5] * ps.scale);
        const unsigned h3 = common::pack_f16x2(qv[6] * ps.scale, qv[7] * ps.scale);
        common::store_vec(s_q + r * D + dst8, make_uint4(h0, h1, h2, h3));
    }
    __syncwarp();

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;

    const std::uint32_t qr0_base    = qs_base + static_cast<std::uint32_t>(a_row * RowB);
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

    float q_scale_a[MParts], q_scale_b[MParts];
    float m_a[MParts], m_b[MParts], l_a[MParts], l_b[MParts];
    float acc[MParts][8][8];
#pragma unroll
    for (int m = 0; m < MParts; ++m) {
        q_scale_a[m] = kQsaScaleLog2 * s_q_inv[lane_row + m * 8];
        q_scale_b[m] = kQsaScaleLog2 * s_q_inv[lane_row + m * 8 + 2];
        m_a[m]       = -CUDART_INF_F;
        m_b[m]       = -CUDART_INF_F;
        l_a[m]       = 0.0F;
        l_b[m]       = 0.0F;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[m][n][i] = 0.0F; }
        }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    const std::int32_t* bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;
    const int total_toks     = (b1 - b0) * 4 + my_tail;
    const int tail_base      = (pos + 1) - tail_n;

    auto resolve_tok_pos = [&](int local_t) -> int {
        const int blk_toks = (b1 - b0) * 4;
        if (local_t < blk_toks) {
            return bids[b0 + (local_t >> 2)] * 4 + (local_t & 3);
        }
        return tail_base + (local_t - blk_toks);
    };

    for (int t0 = 0; t0 < total_toks; t0 += KeySub) {
        const int vcnt = min(KeySub, total_toks - t0);

        // Stage K (up to 32 tokens)
        for (int kr = 0; kr < KeySub; ++kr) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0;
            if (kr < vcnt) {
                const int kp             = resolve_tok_pos(t0 + kr);
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = a.main_desc.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                }
            }
            stage_causal_k_row_warp<256, Codec>(p_ptr, a.main_desc, kv_head, tip, kr, lane,
                                                s_kv + kr * D, s_k_inv + kr);
        }
        __syncwarp();

        // S = Q * K^T via HMMA.884 row.col
        float s[MParts][8];
#pragma unroll
        for (int m = 0; m < MParts; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { s[m][i] = 0.0F; }
        }
#pragma unroll 4
        for (int chunk = 0; chunk < 32; ++chunk) {
            const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
            const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
            const std::uint32_t q_off  = blk + (sub ^ q_swiz_xor);
            const std::uint32_t q1_off = blk + (sub ^ q1_swiz_xor);
            const std::uint32_t k_off  = blk + (sub ^ k_swiz_xor);
            const uint4 q0             = lds128(qr0_base + q_off);
            const uint4 k0v            = lds128(k0_base + k_off);
            hmma_row_col(s[0], q0.x, q0.y, k0v.x, k0v.y);
            hmma_row_col(s[0], q0.z, q0.w, k0v.z, k0v.w);
            if constexpr (!SingleM) {
                const uint4 q1 = lds128(qr0_base + 8 * RowB + q1_off);
                hmma_row_col(s[1], q1.x, q1.y, k0v.x, k0v.y);
                hmma_row_col(s[1], q1.z, q1.w, k0v.z, k0v.w);
            }
        }

        const int col0           = qp * 8 + (lane & 2);
        const float k_inv_col[4] = {s_k_inv[col0], s_k_inv[col0 + 1], s_k_inv[col0 + 4],
                                    s_k_inv[col0 + 5]};
        __syncwarp();

        // Optional V range scan + Stage V
        float v_rescale_acc = 1.0F;
        if constexpr (NeedVScan) {
            float local_amax = 0.0F;
            for (int vr = 0; vr < vcnt; ++vr) {
                const int kp             = resolve_tok_pos(t0 + vr);
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                const std::uint8_t* p_ptr =
                    (poff != context::kInvalidByteOffset) ? (a.main_desc.arena_base + poff) : nullptr;
                const std::uint32_t tip = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                local_amax              = fmaxf(
                    local_amax,
                    measure_causal_v_row_amax_warp<256, Codec>(p_ptr, a.main_desc, kv_head, tip, lane));
            }
            const float tile_amax = common::warp_max<32>(local_amax);
            if (tile_amax > 0.0F) {
                const bool need_init =
                    (!v_scaled_init) && (tile_amax > 32768.0F || tile_amax < 1.0e-2F);
                const bool need_grow = (tile_amax * v_scale_cur > 32768.0F);
                v_scaled_init        = true;
                if (need_init || need_grow) {
                    const Pow2Scale vs = make_pow2_scale(tile_amax);
                    v_rescale_acc      = vs.scale * v_inv_cur;
                    v_scale_cur        = vs.scale;
                    v_inv_cur          = vs.inv;
                }
            }
        }

        for (int vr = 0; vr < KeySub; ++vr) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0;
            if (vr < vcnt) {
                const int kp             = resolve_tok_pos(t0 + vr);
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = a.main_desc.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                }
            }
            stage_causal_v_row_warp<256, Codec>(p_ptr, a.main_desc, kv_head, tip, vr, lane,
                                                v_scale_cur,
                                                ks_base + static_cast<std::uint32_t>(vr * RowB));
        }

        // Softmax + P pack
        unsigned p_reg[MParts][4];
#pragma unroll
        for (int m = 0; m < MParts; ++m) {
            const int ra = lane_row + m * 8;
            const int rb = ra + 2;
            float bm_a   = -CUDART_INF_F;
            float bm_b   = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ci     = ((i & 4) >> 1) | (i & 1);
                const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool upper = (i & 2) != 0;
                const bool rlive = (upper ? rb : ra) < G;
                const bool keep  = rlive && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F);
                const float sc   = (upper ? q_scale_b[m] : q_scale_a[m]) * k_inv_col[ci];
                s[m][i]          = keep ? (s[m][i] * sc) : -CUDART_INF_F;
                if (upper) { bm_b = fmaxf(bm_b, s[m][i]); }
                else { bm_a = fmaxf(bm_a, s[m][i]); }
            }
            bm_a = qp_row_max3(bm_a);
            bm_b = qp_row_max3(bm_b);

            const float nm_a    = fmaxf(m_a[m], bm_a);
            const float nm_b    = fmaxf(m_b[m], bm_b);
            const float alpha_a = isfinite(m_a[m]) ? common::exp2_approx(m_a[m] - nm_a) : 0.0F;
            const float alpha_b = isfinite(m_b[m]) ? common::exp2_approx(m_b[m] - nm_b) : 0.0F;
            float bl_a = 0.0F, bl_b = 0.0F;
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
                if (upper) { bl_b += p0 + p1; }
                else { bl_a += p0 + p1; }
                const __half2 h2 = __floats2half2_rn(p0, p1);
                p_reg[m][g]      = *reinterpret_cast<const unsigned*>(&h2);
            }
            bl_a = qp_row_sum3(bl_a);
            bl_b = qp_row_sum3(bl_b);

            l_a[m] = fmaf(l_a[m], alpha_a, bl_a);
            l_b[m] = fmaf(l_b[m], alpha_b, bl_b);
            m_a[m] = nm_a;
            m_b[m] = nm_b;

            const float acc_sa = alpha_a * v_rescale_acc;
            const float acc_sb = alpha_b * v_rescale_acc;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[m][n][i] *= (i & 2) ? acc_sb : acc_sa; }
            }
        }
        __syncwarp();

        // O += P * V
#pragma unroll 2
        for (int step = 0; step < 8; ++step) {
            const int src_x    = (lane & 0x11) | ((step >> 1) << 2);
            const int src_y    = src_x | 2;
            const int lo_idx   = (step & 1) ? 2 : 0;
            const int hi_idx   = lo_idx + 1;
            const unsigned x0l = __shfl_sync(0xffffffffU, p_reg[0][lo_idx], src_x);
            const unsigned x0h = __shfl_sync(0xffffffffU, p_reg[0][hi_idx], src_x);
            const unsigned y0l = __shfl_sync(0xffffffffU, p_reg[0][lo_idx], src_y);
            const unsigned y0h = __shfl_sync(0xffffffffU, p_reg[0][hi_idx], src_y);
            const unsigned p0x = (lane & 2) ? x0h : x0l;
            const unsigned p0y = (lane & 2) ? y0h : y0l;

            unsigned p1x = 0U, p1y = 0U;
            if constexpr (!SingleM) {
                const unsigned x1l = __shfl_sync(0xffffffffU, p_reg[1][lo_idx], src_x);
                const unsigned x1h = __shfl_sync(0xffffffffU, p_reg[1][hi_idx], src_x);
                const unsigned y1l = __shfl_sync(0xffffffffU, p_reg[1][lo_idx], src_y);
                const unsigned y1h = __shfl_sync(0xffffffffU, p_reg[1][hi_idx], src_y);
                p1x                = (lane & 2) ? x1h : x1l;
                p1y                = (lane & 2) ? y1h : y1l;
            }

            const std::uint32_t row_off = static_cast<std::uint32_t>(4 * step * RowB);
            const std::uint32_t ve      = v_base_ev + row_off;
            const std::uint32_t vo      = v_base_od + row_off;
#pragma unroll
            for (int n2 = 0; n2 < 8; n2 += 2) {
                const std::uint32_t off = static_cast<std::uint32_t>((n2 >> 1) * 128);
                const uint2 va          = lds64(ve + off);
                hmma_row_row(acc[0][n2], p0x, p0y, va.x, va.y);
                if constexpr (!SingleM) { hmma_row_row(acc[1][n2], p1x, p1y, va.x, va.y); }
                const uint2 vb = lds64(vo + off);
                hmma_row_row(acc[0][n2 + 1], p0x, p0y, vb.x, vb.y);
                if constexpr (!SingleM) { hmma_row_row(acc[1][n2 + 1], p1x, p1y, vb.x, vb.y); }
            }
        }
        __syncwarp();
    }

    ninfer::pdl::trigger_dependents();

    const int q_heads = a.geom.query_heads;
    if (num_splits == 1) {
        // Direct write to out (with Hadamard-V if needed + sigmoid(output_gate))
        float* w_buf = reinterpret_cast<float*>(s_kv);
#pragma unroll
        for (int m = 0; m < MParts; ++m) {
            const float inv_a = l_a[m] > 0.0F ? (v_inv_cur / l_a[m]) : 0.0F;
            const float inv_b = l_b[m] > 0.0F ? (v_inv_cur / l_b[m]) : 0.0F;
            for (int r_sub = 0; r_sub < 8; ++r_sub) {
                const int lh = m * 8 + r_sub;
                if (lh >= G) { break; }
                const int qh            = kv_head * G + lh;
                const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
                const int target_half   = (r_sub & 2) ? 1 : 0;
                const bool my_row       = (lane_row == (r_sub & ~2));
                if (my_row) {
                    const float inv = target_half ? inv_b : inv_a;
                    const int i0    = target_half ? 2 : 0;
                    const int i4    = i0 + 4;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int d0  = 32 * n + 8 * qp + (lane & 2);
                        w_buf[d0]     = acc[m][n][i0] * inv;
                        w_buf[d0 + 1] = acc[m][n][i0 + 1] * inv;
                        w_buf[d0 + 4] = acc[m][n][i4] * inv;
                        w_buf[d0 + 5] = acc[m][n][i4 + 1] * inv;
                    }
                }
                __syncwarp();
                float vals[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) { vals[j] = w_buf[lane * 8 + j]; }
                __syncwarp();
                if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
                const auto* gptr =
                    static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
                const uint4 graw = common::load_vec<uint4>(gptr);
                const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
                vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
                vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
                vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
                common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + lane * 8,
                                  make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                             common::pack_bf16x2(vals[2], vals[3]),
                                             common::pack_bf16x2(vals[4], vals[5]),
                                             common::pack_bf16x2(vals[6], vals[7])));
            }
        }
    } else {
        const int pslot = partial_base + local_split;
#pragma unroll
        for (int m = 0; m < MParts; ++m) {
            const int ra = lane_row + m * 8;
            const int rb = ra + 2;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper = (i & 2) != 0;
                    const int lh     = upper ? rb : ra;
                    if (lh >= G) { continue; }
                    const int qh            = kv_head * G + lh;
                    const int d             = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                    const std::int64_t prow = static_cast<std::int64_t>(pslot) * q_heads + qh;
                    float* dst              = a.ws_acc + prow * 256 + d;
                    dst[0]                  = acc[m][n][i] * v_inv_cur;
                    dst[1]                  = acc[m][n][i + 1] * v_inv_cur;
                }
            }
            if ((lane & 14) == 0) {
                if (ra < G) {
                    const std::int64_t prow =
                        static_cast<std::int64_t>(pslot) * q_heads + (kv_head * G + ra);
                    a.ws_ml[prow * 2]     = m_a[m];
                    a.ws_ml[prow * 2 + 1] = l_a[m];
                }
                if (rb < G) {
                    const std::int64_t prow =
                        static_cast<std::int64_t>(pslot) * q_heads + (kv_head * G + rb);
                    a.ws_ml[prow * 2]     = m_b[m];
                    a.ws_ml[prow * 2 + 1] = l_b[m];
                }
            }
        }
    }
}

// Merge kernel for QSA Decode Split-K AND zeroing inert/empty queries!
__launch_bounds__(256) __global__
    void qsa_decode_merge_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int Q) {
    const int q       = static_cast<int>(blockIdx.x);
    const int q_heads = a.geom.query_heads;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    if (q >= Q) { return; }

    __shared__ int s_info[2]; // {num_splits, partial_base}
    if (Q == 1) {
        if (tid == 0) {
            const int wb = qsa_query_work_blocks(a, 0);
            if (wb <= 0) {
                s_info[0] = 0;
                s_info[1] = 0;
            } else {
                const int by_b = wb / common::kQsaMinSplitBlocks;
                int cap        = by_b < 1 ? 1 : by_b;
                if (cap > common::kQsaPoolSplitCap) { cap = common::kQsaPoolSplitCap; }
                s_info[0] = min(a.pool_splits, cap);
                s_info[1] = 0;
            }
        }
    } else if (Q <= common::kQsaWarpPoolLimit) {
        if (warp == 0) {
            const common::PersistentSplitConfig cfg{a.pool_splits, common::kQsaPoolSplitCap,
                                                    common::kQsaMinSplitBlocks, 1, true};
            const auto pool = compute_warp_split_pool(cfg, Q, [&](int qi) {
                return qsa_query_work_blocks(a, qi);
            });
            const auto r = pool.row(q);
            if (lane == 0) {
                s_info[0] = r.count;
                s_info[1] = r.offset;
            }
        }
    } else {
        if (tid == 0) {
            const auto r = a.rows[q];
            s_info[0]    = r.count;
            s_info[1]    = r.offset;
        }
    }
    __syncthreads();
    const int num_splits   = s_info[0];
    const int partial_base = s_info[1];

    if (num_splits == 0) {
        // Inert or empty domain: write exact BF16 0 across all q_heads!
        for (int qh = warp; qh < q_heads; qh += 8) {
            const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
            common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + lane * 8,
                              make_uint4(0U, 0U, 0U, 0U));
        }
        return;
    }
    if (num_splits <= 1) { return; }

    ninfer::pdl::wait_for_dependencies();

    for (int qh = warp; qh < q_heads; qh += 8) {
        float ms = -CUDART_INF_F;
        float ls = 0.0F;
        if (lane < num_splits) {
            const std::int64_t prow =
                static_cast<std::int64_t>(partial_base + lane) * q_heads + qh;
            ms = a.ws_ml[prow * 2];
            ls = a.ws_ml[prow * 2 + 1];
        }
        const float mg = common::warp_max<32>(ms);
        const float w  = (lane < num_splits && ls > 0.0F && isfinite(ms))
                             ? common::exp2_approx(ms - mg)
                             : 0.0F;
        const float lg    = common::warp_sum<32>(ls * w);
        const float inv_l = lg > 0.0F ? __frcp_rn(lg) : 0.0F;

        float vals[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int s = 0; s < num_splits; ++s) {
            const float ws = __shfl_sync(0xffffffffU, w, s);
            if (ws != 0.0F) {
                const std::int64_t prow =
                    static_cast<std::int64_t>(partial_base + s) * q_heads + qh;
                const float* sp = a.ws_acc + prow * 256 + lane * 8;
                const float4 lo = common::load_vec<float4>(sp);
                const float4 hi = common::load_vec<float4>(sp + 4);
                vals[0]         = __fmaf_rn(lo.x, ws, vals[0]);
                vals[1]         = __fmaf_rn(lo.y, ws, vals[1]);
                vals[2]         = __fmaf_rn(lo.z, ws, vals[2]);
                vals[3]         = __fmaf_rn(lo.w, ws, vals[3]);
                vals[4]         = __fmaf_rn(hi.x, ws, vals[4]);
                vals[5]         = __fmaf_rn(hi.y, ws, vals[5]);
                vals[6]         = __fmaf_rn(hi.z, ws, vals[6]);
                vals[7]         = __fmaf_rn(hi.w, ws, vals[7]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
        if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }

        const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
        const auto* gptr =
            static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
        const uint4 graw = common::load_vec<uint4>(gptr);
        const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
        const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
        const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
        const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
        vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
        vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
        vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
        vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
        common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + lane * 8,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
    }
}

// ============================================================================
// 3. Native Volta HMMA.884 8-Query BlockUnion Engine (Prefill: max_tiles > 0, top_k <= 512)
//    - Deduplicates up to 4096 blocks across 8 queries into 20,528 B <= kQsaUnionTileMaxBytes (24 KiB)!
//    - Sorts union block IDs ascending -> sequential physical page L2 hits!
//    - Up to 8x KV HBM2 bandwidth reduction on Qwen4-35B-A3B & Qwen3.8-27B prefill!
// ============================================================================
struct alignas(16) QsaUnionTile {
    std::int32_t q_ids[8];
    std::int32_t num_q;
    std::int32_t tbl_row;
    std::int32_t num_blocks;
    std::int32_t pad;
    std::int32_t block_ids[4096];
    std::uint8_t qmasks[4096];
};
static_assert(sizeof(QsaUnionTile) <= common::kQsaUnionTileMaxBytes);

__global__ void qsa_build_union_tiles_plan_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    if (threadIdx.x != 0) { return; }
    auto* tiles = static_cast<QsaUnionTile*>(a.ws_union_tiles);
    int nt      = 0;
    if (!a.is_ragged) {
        for (int b = 0; b < a.batch; ++b) {
            const int tr = a.table_rows[b];
            for (int t0 = 0; t0 < a.tokens; t0 += 8) {
                auto& tile = tiles[nt++];
                const int nq = min(8, a.tokens - t0);
                tile.num_q   = nq;
                tile.tbl_row = tr;
                for (int i = 0; i < nq; ++i) { tile.q_ids[i] = b * a.tokens + t0 + i; }
            }
        }
    } else {
        for (int s = 0; s < a.num_seqs; ++s) {
            const int beg = a.cu_seqlens[s];
            const int end = a.cu_seqlens[s + 1];
            const int tr  = a.table_rows[s];
            for (int q0 = beg; q0 < end; q0 += 8) {
                auto& tile   = tiles[nt++];
                const int nq = min(8, end - q0);
                tile.num_q   = nq;
                tile.tbl_row = tr;
                for (int i = 0; i < nq; ++i) { tile.q_ids[i] = q0 + i; }
            }
        }
    }
    a.hdr->num_tiles = nt;
}

__launch_bounds__(256) __global__
    void qsa_dedup_union_tiles_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    const int ti = static_cast<int>(blockIdx.x);
    if (ti >= a.hdr->num_tiles) { return; }
    auto& tile = static_cast<QsaUnionTile*>(a.ws_union_tiles)[ti];

    // 8192-slot open-addressing hash table in SMEM (32 KiB keys + 8 KiB packed 8-bit masks = 40 KiB <= 48 KiB)
    constexpr int kHashMask = 8191;
    __shared__ std::int32_t s_ht_key[8192];
    __shared__ std::uint32_t s_ht_mask[2048];
    __shared__ int s_count;

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < 8192; i += 256) { s_ht_key[i] = -1; }
    for (int i = tid; i < 2048; i += 256) { s_ht_mask[i] = 0U; }
    if (tid == 0) { s_count = 0; }
    __syncthreads();

    const int nq = tile.num_q;
    for (int lq = 0; lq < nq; ++lq) {
        const int q = tile.q_ids[lq];
        if (!qsa_query_live(a, q)) { continue; }
        const int cnt            = max(0, min(a.top_k, a.block_counts[q]));
        const std::int32_t* bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;
        const std::uint32_t qbit = 1U << lq;
        for (int i = tid; i < cnt; i += 256) {
            const std::int32_t bid = bids[i];
            if (bid < 0) { continue; }
            int slot = (static_cast<unsigned>(bid) * 2654435761U) & kHashMask;
            while (true) {
                const std::int32_t cur = atomicCAS(&s_ht_key[slot], -1, bid);
                if (cur == -1 || cur == bid) {
                    atomicOr(&s_ht_mask[slot >> 2], qbit << ((slot & 3) * 8));
                    break;
                }
                slot = (slot + 1) & kHashMask;
            }
        }
    }
    __syncthreads();

    // Compact into tile.block_ids / tile.qmasks
    for (int i = tid; i < 8192; i += 256) {
        const std::int32_t k = s_ht_key[i];
        if (k >= 0) {
            const int dst       = atomicAdd(&s_count, 1);
            tile.block_ids[dst] = k;
            tile.qmasks[dst] =
                static_cast<std::uint8_t>((s_ht_mask[i >> 2] >> ((i & 3) * 8)) & 0xffU);
        }
    }
    __syncthreads();

    const int nb = s_count;
    if (tid == 0) { tile.num_blocks = nb; }

    // Fast in-SMEM bitonic sort ascending by block_id (uses s_ht_key[0..4095] & s_ht_key[4096..8191])
    if (nb > 1) {
        int size = 1;
        while (size < nb) { size <<= 1; }
        std::int32_t* sort_k = s_ht_key;
        std::int32_t* sort_m = s_ht_key + 4096;
        for (int i = tid; i < size; i += 256) {
            sort_k[i] = (i < nb) ? tile.block_ids[i] : 0x7fffffff;
            sort_m[i] = (i < nb) ? static_cast<std::int32_t>(tile.qmasks[i]) : 0;
        }
        __syncthreads();
        for (int k = 2; k <= size; k <<= 1) {
            for (int d = k >> 1; d > 0; d >>= 1) {
                for (int i = tid; i < (size >> 1); i += 256) {
                    const int l           = ((i * 2) & -(2 * d)) + (i & (d - 1));
                    const int r           = l + d;
                    const bool asc        = ((l & k) == 0);
                    const std::int32_t kl = sort_k[l], kr = sort_k[r];
                    if (asc ? (kl > kr) : (kl < kr)) {
                        sort_k[l]     = kr;
                        sort_k[r]     = kl;
                        const auto ml = sort_m[l];
                        sort_m[l]     = sort_m[r];
                        sort_m[r]     = ml;
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < nb; i += 256) {
            tile.block_ids[i] = sort_k[i];
            tile.qmasks[i]    = static_cast<std::uint8_t>(sort_m[i]);
        }
    }
}

template <int G, common::KvCodecKind Codec>
__launch_bounds__(128, 1) __global__
    void qsa_volta_hmma_union_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int q_pass) {
    static_assert(G == 4 || G == 6 || G == 8 || G == 12);
    constexpr int D          = 256;
    constexpr int Warps      = 4;
    constexpr int Br         = 64;
    constexpr int KeySub     = 32; // 8 union blocks of 4 tokens!
    constexpr int RowB       = D * 2;
    constexpr bool NeedVScan = (Codec == common::KvCodecKind::Bf16Bf16 ||
                                Codec == common::KvCodecKind::Int8G64 ||
                                Codec == common::KvCodecKind::Fp8G128);

    const int ti      = static_cast<int>(blockIdx.x) / a.union_splits;
    const int sp      = static_cast<int>(blockIdx.x) - ti * a.union_splits;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    if (ti >= a.hdr->num_tiles) {
        if (a.union_splits > 1) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const auto& tile = static_cast<const QsaUnionTile*>(a.ws_union_tiles)[ti];
    const int nq     = tile.num_q;
    const int total_r = nq * G;
    const int r_base  = q_pass * Br;
    if (r_base >= total_r) {
        if (a.union_splits > 1) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const int r_end = min(total_r, r_base + Br);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* s_q      = reinterpret_cast<__half*>(smem_raw);
    __half* s_kv     = s_q + Br * D;
    float* s_q_inv   = reinterpret_cast<float*>(s_kv + KeySub * D);
    float* s_k_inv   = s_q_inv + Br;
    float* s_v_amax  = s_k_inv + KeySub;
    std::uint32_t* s_qmask = reinterpret_cast<std::uint32_t*>(s_v_amax + Warps);

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_kv);
    const int q_heads           = a.geom.query_heads;

    // Stage warp's 16 grouped Q rows (lq = (r_base+r)/G, lh = (r_base+r)%G)
    for (int i = 0; i < 16; ++i) {
        const int r     = warp * 16 + i;
        const int gr    = r_base + r;
        const int lq    = gr < r_end ? (gr / G) : 0;
        const int lh    = gr < r_end ? (gr - lq * G) : 0;
        const int q     = gr < r_end ? tile.q_ids[lq] : 0;
        const bool live = (gr < r_end) && qsa_query_live(a, q);
        float qv[8];
        float amax = 0.0F;
        if (live) {
            const auto* q_row = static_cast<const __nv_bfloat16*>(a.query) +
                                (static_cast<std::int64_t>(q) * q_heads + kv_head * G + lh) * D;
            const uint4 raw = common::load_vec<uint4>(q_row + lane * 8);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
            qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
            qv[4] = f2.x; qv[5] = f2.y; qv[6] = f3.x; qv[7] = f3.y;
            if (a.hadamard_k) { hadamard_d256_warp_contiguous(qv, lane); }
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(qv[j])); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { qv[j] = 0.0F; }
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw      = (r & 3) | ((r >> 1) & 4);
        const int blk     = lane >> 3;
        const int sub8    = lane & 7;
        const int dst8    = (blk << 6) | ((sub8 ^ sw) << 3);
        const unsigned h0 = common::pack_f16x2(qv[0] * ps.scale, qv[1] * ps.scale);
        const unsigned h1 = common::pack_f16x2(qv[2] * ps.scale, qv[3] * ps.scale);
        const unsigned h2 = common::pack_f16x2(qv[4] * ps.scale, qv[5] * ps.scale);
        const unsigned h3 = common::pack_f16x2(qv[6] * ps.scale, qv[7] * ps.scale);
        common::store_vec(s_q + r * D + dst8, make_uint4(h0, h1, h2, h3));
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

    float q_scale_a[2], q_scale_b[2];
    int lq_a[2], lq_b[2];
    bool live_a[2], live_b[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int ra  = base_r + m * 8;
        const int rb  = ra + 2;
        const int gra = r_base + ra;
        const int grb = r_base + rb;
        lq_a[m]       = gra < r_end ? (gra / G) : 0;
        lq_b[m]       = grb < r_end ? (grb / G) : 0;
        live_a[m]     = (gra < r_end) && qsa_query_live(a, tile.q_ids[lq_a[m]]);
        live_b[m]     = (grb < r_end) && qsa_query_live(a, tile.q_ids[lq_b[m]]);
        q_scale_a[m]  = kQsaScaleLog2 * s_q_inv[ra];
        q_scale_b[m]  = kQsaScaleLog2 * s_q_inv[rb];
    }

    float m_a[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float m_b[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_a[2] = {0.0F, 0.0F};
    float l_b[2] = {0.0F, 0.0F};
    float acc[2][8][8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[m][n][i] = 0.0F; }
        }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    const int nb     = tile.num_blocks;
    const int base_b = nb / a.union_splits;
    const int rem_b  = nb - base_b * a.union_splits;
    const int ub0    = sp * base_b + min(sp, rem_b);
    const int ub1    = ub0 + base_b + (sp < rem_b ? 1 : 0);

    // Collect distinct tail tokens across the <= 8 queries (only on sp == 0, at most 24 tokens <= 32!)
    __shared__ int s_tail_pos[32];
    __shared__ std::uint32_t s_tail_mask[32];
    __shared__ int s_ntail;
    if (tid == 0) {
        int nt = 0;
        if (sp == 0) {
            for (int lq = 0; lq < nq; ++lq) {
                const int q = tile.q_ids[lq];
                if (!qsa_query_live(a, q)) { continue; }
                const int pos = a.positions[q];
                const int tn  = (pos + 1) & 3;
                const int tb  = (pos + 1) - tn;
                for (int j = 0; j < tn; ++j) {
                    const int p = tb + j;
                    int found   = -1;
                    for (int u = 0; u < nt; ++u) {
                        if (s_tail_pos[u] == p) {
                            found = u;
                            break;
                        }
                    }
                    if (found >= 0) {
                        s_tail_mask[found] |= (1U << lq);
                    } else if (nt < 32) {
                        s_tail_pos[nt]  = p;
                        s_tail_mask[nt] = (1U << lq);
                        ++nt;
                    }
                }
            }
        }
        s_ntail = nt;
    }
    __syncthreads();

    const int union_toks = (ub1 - ub0) * 4;
    const int total_toks = union_toks + s_ntail;
    const int tbl_r      = tile.tbl_row;

    for (int t0 = 0; t0 < total_toks; t0 += KeySub) {
        const int vcnt = min(KeySub, total_toks - t0);

        for (int kr = warp; kr < KeySub; kr += Warps) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0;
            std::uint32_t qm          = 0U;
            if (kr < vcnt) {
                const int lt = t0 + kr;
                int kp       = 0;
                if (lt < union_toks) {
                    const int u_idx = ub0 + (lt >> 2);
                    kp              = tile.block_ids[u_idx] * 4 + (lt & 3);
                    qm              = static_cast<std::uint32_t>(tile.qmasks[u_idx]);
                } else {
                    kp = s_tail_pos[lt - union_toks];
                    qm = s_tail_mask[lt - union_toks];
                }
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = a.main_desc.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                }
            }
            if (lane == 0) { s_qmask[kr] = qm; }
            stage_causal_k_row_warp<256, Codec>(p_ptr, a.main_desc, kv_head, tip, kr, lane,
                                                s_kv + kr * D, s_k_inv + kr);
        }
        __syncthreads();

        float s[2][8];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { s[m][i] = 0.0F; }
        }
#pragma unroll 4
        for (int chunk = 0; chunk < 32; ++chunk) {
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

        const int col0               = qp * 8 + (lane & 2);
        const float k_inv_col[4]     = {s_k_inv[col0], s_k_inv[col0 + 1], s_k_inv[col0 + 4],
                                        s_k_inv[col0 + 5]};
        const std::uint32_t qm_col[4] = {s_qmask[col0], s_qmask[col0 + 1], s_qmask[col0 + 4],
                                         s_qmask[col0 + 5]};
        __syncthreads();

        float v_rescale_acc = 1.0F;
        if constexpr (NeedVScan) {
            float local_amax = 0.0F;
            for (int vr = warp; vr < vcnt; vr += Warps) {
                const int lt = t0 + vr;
                const int kp = (lt < union_toks) ? (tile.block_ids[ub0 + (lt >> 2)] * 4 + (lt & 3))
                                                 : s_tail_pos[lt - union_toks];
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                const std::uint8_t* p_ptr =
                    (poff != context::kInvalidByteOffset) ? (a.main_desc.arena_base + poff) : nullptr;
                const std::uint32_t tip = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                local_amax              = fmaxf(
                    local_amax,
                    measure_causal_v_row_amax_warp<256, Codec>(p_ptr, a.main_desc, kv_head, tip, lane));
            }
            local_amax = common::warp_max<32>(local_amax);
            if (lane == 0) { s_v_amax[warp] = local_amax; }
            __syncthreads();
            float tile_amax = s_v_amax[0];
#pragma unroll
            for (int w = 1; w < Warps; ++w) { tile_amax = fmaxf(tile_amax, s_v_amax[w]); }
            if (tile_amax > 0.0F) {
                const bool need_init =
                    (!v_scaled_init) && (tile_amax > 32768.0F || tile_amax < 1.0e-2F);
                const bool need_grow = (tile_amax * v_scale_cur > 32768.0F);
                v_scaled_init        = true;
                if (need_init || need_grow) {
                    const Pow2Scale vs = make_pow2_scale(tile_amax);
                    v_rescale_acc      = vs.scale * v_inv_cur;
                    v_scale_cur        = vs.scale;
                    v_inv_cur          = vs.inv;
                }
            }
        }

        for (int vr = warp; vr < KeySub; vr += Warps) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0;
            if (vr < vcnt) {
                const int lt = t0 + vr;
                const int kp = (lt < union_toks) ? (tile.block_ids[ub0 + (lt >> 2)] * 4 + (lt & 3))
                                                 : s_tail_pos[lt - union_toks];
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = a.main_desc.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                }
            }
            stage_causal_v_row_warp<256, Codec>(p_ptr, a.main_desc, kv_head, tip, vr, lane,
                                                v_scale_cur,
                                                ks_base + static_cast<std::uint32_t>(vr * RowB));
        }

        unsigned p_reg[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const std::uint32_t bit_a = 1U << lq_a[m];
            const std::uint32_t bit_b = 1U << lq_b[m];
            float bm_a = -CUDART_INF_F, bm_b = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ci     = ((i & 4) >> 1) | (i & 1);
                const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool upper = (i & 2) != 0;
                const bool qlive = upper ? live_b[m] : live_a[m];
                const bool match = (qm_col[ci] & (upper ? bit_b : bit_a)) != 0U;
                const bool keep  = qlive && match && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F);
                const float sc   = (upper ? q_scale_b[m] : q_scale_a[m]) * k_inv_col[ci];
                s[m][i]          = keep ? (s[m][i] * sc) : -CUDART_INF_F;
                if (upper) { bm_b = fmaxf(bm_b, s[m][i]); }
                else { bm_a = fmaxf(bm_a, s[m][i]); }
            }
            bm_a = qp_row_max3(bm_a);
            bm_b = qp_row_max3(bm_b);

            const float nm_a    = fmaxf(m_a[m], bm_a);
            const float nm_b    = fmaxf(m_b[m], bm_b);
            const float alpha_a = isfinite(m_a[m]) ? common::exp2_approx(m_a[m] - nm_a) : 0.0F;
            const float alpha_b = isfinite(m_b[m]) ? common::exp2_approx(m_b[m] - nm_b) : 0.0F;
            float bl_a = 0.0F, bl_b = 0.0F;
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
                if (upper) { bl_b += p0 + p1; }
                else { bl_a += p0 + p1; }
                const __half2 h2 = __floats2half2_rn(p0, p1);
                p_reg[m][g]      = *reinterpret_cast<const unsigned*>(&h2);
            }
            bl_a = qp_row_sum3(bl_a);
            bl_b = qp_row_sum3(bl_b);

            l_a[m] = fmaf(l_a[m], alpha_a, bl_a);
            l_b[m] = fmaf(l_b[m], alpha_b, bl_b);
            m_a[m] = nm_a;
            m_b[m] = nm_b;

            const float acc_sa = alpha_a * v_rescale_acc;
            const float acc_sb = alpha_b * v_rescale_acc;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[m][n][i] *= (i & 2) ? acc_sb : acc_sa; }
            }
        }
        __syncthreads();

#pragma unroll 2
        for (int step = 0; step < 8; ++step) {
            const int src_x    = (lane & 0x11) | ((step >> 1) << 2);
            const int src_y    = src_x | 2;
            const int lo_idx   = (step & 1) ? 2 : 0;
            const int hi_idx   = lo_idx + 1;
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
#pragma unroll
            for (int n2 = 0; n2 < 8; n2 += 2) {
                const std::uint32_t off = static_cast<std::uint32_t>((n2 >> 1) * 128);
                const uint2 va          = lds64(ve + off);
                hmma_row_row(acc[0][n2], p0x, p0y, va.x, va.y);
                hmma_row_row(acc[1][n2], p1x, p1y, va.x, va.y);
                const uint2 vb = lds64(vo + off);
                hmma_row_row(acc[0][n2 + 1], p0x, p0y, vb.x, vb.y);
                hmma_row_row(acc[1][n2 + 1], p1x, p1y, vb.x, vb.y);
            }
        }
        __syncthreads();
    }

    if (a.union_splits > 1) { ninfer::pdl::trigger_dependents(); }

    if (a.union_splits == 1) {
        float* w_buf = reinterpret_cast<float*>(s_kv) + warp * 256;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float inv_a = l_a[m] > 0.0F ? (v_inv_cur / l_a[m]) : 0.0F;
            const float inv_b = l_b[m] > 0.0F ? (v_inv_cur / l_b[m]) : 0.0F;
            for (int r_sub = 0; r_sub < 8; ++r_sub) {
                const int gr = r_base + warp * 16 + m * 8 + r_sub;
                if (gr >= r_end) { break; }
                const int lq            = gr / G;
                const int lh            = gr - lq * G;
                const int q             = tile.q_ids[lq];
                const int qh            = kv_head * G + lh;
                const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
                auto* dst               = static_cast<__nv_bfloat16*>(a.out) + roff * 256;
                if (!qsa_query_live(a, q)) {
                    common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
                    continue;
                }
                const int target_half = (r_sub & 2) ? 1 : 0;
                const bool my_row     = (lane_row == (r_sub & ~2));
                if (my_row) {
                    const float inv = target_half ? inv_b : inv_a;
                    const int i0    = target_half ? 2 : 0;
                    const int i4    = i0 + 4;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int d0  = 32 * n + 8 * qp + (lane & 2);
                        w_buf[d0]     = acc[m][n][i0] * inv;
                        w_buf[d0 + 1] = acc[m][n][i0 + 1] * inv;
                        w_buf[d0 + 4] = acc[m][n][i4] * inv;
                        w_buf[d0 + 5] = acc[m][n][i4 + 1] * inv;
                    }
                }
                __syncwarp();
                float vals[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) { vals[j] = w_buf[lane * 8 + j]; }
                __syncwarp();
                if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
                const auto* gptr =
                    static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
                const uint4 graw = common::load_vec<uint4>(gptr);
                const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
                vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
                vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
                vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
                common::store_vec(dst + lane * 8,
                                  make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                             common::pack_bf16x2(vals[2], vals[3]),
                                             common::pack_bf16x2(vals[4], vals[5]),
                                             common::pack_bf16x2(vals[6], vals[7])));
            }
        }
    } else {
        // Store partial into ws_acc[(q * union_splits + sp) * q_heads + qh]
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int gra = r_base + base_r + m * 8;
            const int grb = gra + 2;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper = (i & 2) != 0;
                    const int gr     = upper ? grb : gra;
                    if (gr >= r_end) { continue; }
                    const int lq            = gr / G;
                    const int lh            = gr - lq * G;
                    const int q             = tile.q_ids[lq];
                    const int qh            = kv_head * G + lh;
                    const int pslot         = q * a.union_splits + sp;
                    const std::int64_t prow = static_cast<std::int64_t>(pslot) * q_heads + qh;
                    const int d             = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                    float* dst              = a.ws_acc + prow * 256 + d;
                    dst[0]                  = acc[m][n][i] * v_inv_cur;
                    dst[1]                  = acc[m][n][i + 1] * v_inv_cur;
                }
            }
            if ((lane & 14) == 0) {
                if (gra < r_end) {
                    const int lq            = gra / G;
                    const int q             = tile.q_ids[lq];
                    const int qh            = kv_head * G + (gra - lq * G);
                    const std::int64_t prow =
                        static_cast<std::int64_t>(q * a.union_splits + sp) * q_heads + qh;
                    a.ws_ml[prow * 2]     = m_a[m];
                    a.ws_ml[prow * 2 + 1] = l_a[m];
                }
                if (grb < r_end) {
                    const int lq            = grb / G;
                    const int q             = tile.q_ids[lq];
                    const int qh            = kv_head * G + (grb - lq * G);
                    const std::int64_t prow =
                        static_cast<std::int64_t>(q * a.union_splits + sp) * q_heads + qh;
                    a.ws_ml[prow * 2]     = m_b[m];
                    a.ws_ml[prow * 2 + 1] = l_b[m];
                }
            }
        }
    }
}

__launch_bounds__(256) __global__
    void qsa_union_merge_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int Q) {
    const int q       = static_cast<int>(blockIdx.x);
    const int q_heads = a.geom.query_heads;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    if (q >= Q) { return; }

    ninfer::pdl::wait_for_dependencies();

    const bool live = qsa_query_live(a, q);
    const int ns    = a.union_splits;
    for (int qh = warp; qh < q_heads; qh += 8) {
        const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
        auto* dst               = static_cast<__nv_bfloat16*>(a.out) + roff * 256;
        if (!live) {
            common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
            continue;
        }
        float ms = -CUDART_INF_F;
        float ls = 0.0F;
        if (lane < ns) {
            const std::int64_t prow = static_cast<std::int64_t>(q * ns + lane) * q_heads + qh;
            ms                      = a.ws_ml[prow * 2];
            ls                      = a.ws_ml[prow * 2 + 1];
        }
        const float mg = common::warp_max<32>(ms);
        const float w  = (lane < ns && ls > 0.0F && isfinite(ms)) ? common::exp2_approx(ms - mg) : 0.0F;
        const float lg    = common::warp_sum<32>(ls * w);
        const float inv_l = lg > 0.0F ? __frcp_rn(lg) : 0.0F;

        float vals[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int s = 0; s < ns; ++s) {
            const float ws = __shfl_sync(0xffffffffU, w, s);
            if (ws != 0.0F) {
                const std::int64_t prow = static_cast<std::int64_t>(q * ns + s) * q_heads + qh;
                const float* sp         = a.ws_acc + prow * 256 + lane * 8;
                const float4 lo         = common::load_vec<float4>(sp);
                const float4 hi         = common::load_vec<float4>(sp + 4);
                vals[0]                 = __fmaf_rn(lo.x, ws, vals[0]);
                vals[1]                 = __fmaf_rn(lo.y, ws, vals[1]);
                vals[2]                 = __fmaf_rn(lo.z, ws, vals[2]);
                vals[3]                 = __fmaf_rn(lo.w, ws, vals[3]);
                vals[4]                 = __fmaf_rn(hi.x, ws, vals[4]);
                vals[5]                 = __fmaf_rn(hi.y, ws, vals[5]);
                vals[6]                 = __fmaf_rn(hi.z, ws, vals[6]);
                vals[7]                 = __fmaf_rn(hi.w, ws, vals[7]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
        if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
        const auto* gptr =
            static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
        const uint4 graw = common::load_vec<uint4>(gptr);
        const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
        const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
        const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
        const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
        vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
        vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
        vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
        vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
        common::store_vec(dst + lane * 8,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
    }
}

template <int G, common::KvCodecKind Codec>
void launch_qsa_tier1(const QsaSparseGqaLaunchArgs& args, int Q, int dev, cudaStream_t stream) {
    if (args.max_tiles > 0 && args.top_k <= 512) {
        qsa_build_union_tiles_plan_kernel<<<1, 1, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        qsa_dedup_union_tiles_kernel<<<static_cast<unsigned>(args.max_tiles), 256, 0, stream>>>(
            args);
        CUDA_CHECK(cudaGetLastError());

        constexpr int kUnionSmem = (64 * 256 + 32 * 256) * 2 + 1024;
        const int dyn_smem =
            common::prepare_shared<kUnionSmem, qsa_volta_hmma_union_kernel<G, Codec>, true, true>(
                dev);
        const int passes = common::div_up(8 * G, 64);
        const dim3 grid(static_cast<unsigned>(args.max_tiles * args.union_splits),
                        static_cast<unsigned>(args.geom.kv_heads), 1U);
        for (int p = 0; p < passes; ++p) {
            qsa_volta_hmma_union_kernel<G, Codec><<<grid, 128, dyn_smem, stream>>>(args, p);
            CUDA_CHECK(cudaGetLastError());
        }
        if (args.union_splits > 1) {
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                {dim3(static_cast<unsigned>(Q)), dim3(256), 0, stream}, qsa_union_merge_kernel,
                args, Q));
        }
        return;
    }

    if (Q > common::kQsaWarpPoolLimit) {
        qsa_build_large_decode_plan_kernel<<<1, 256, 0, stream>>>(args, Q);
        CUDA_CHECK(cudaGetLastError());
    }
    const dim3 grid(static_cast<unsigned>(args.pool_splits),
                    static_cast<unsigned>(args.geom.kv_heads), 1U);
    qsa_volta_hmma_decode_kernel<G, Codec><<<grid, 32, 0, stream>>>(args, Q);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(ninfer::pdl::launch_dependent(
        {dim3(static_cast<unsigned>(Q)), dim3(256), 0, stream}, qsa_decode_merge_kernel, args, Q));
}

template <int G>
void dispatch_qsa_codec(const QsaSparseGqaLaunchArgs& args, int Q, int dev, cudaStream_t stream) {
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:
        launch_qsa_tier1<G, common::KvCodecKind::Bf16F16>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Bf16Bf16:
        launch_qsa_tier1<G, common::KvCodecKind::Bf16Bf16>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Int8G64:
        launch_qsa_tier1<G, common::KvCodecKind::Int8G64>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Fp8G128:
        launch_qsa_tier1<G, common::KvCodecKind::Fp8G128>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Nvfp4G16:
        launch_qsa_tier1<G, common::KvCodecKind::Nvfp4G16>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::K8V4:
        launch_qsa_tier1<G, common::KvCodecKind::K8V4>(args, Q, dev, stream);
        return;
    }
}

} // namespace

void launch_qsa_sparse_gqa(const QsaSparseGqaLaunchArgs& args,
                           const common::ChipHardwareProfile&, int dev, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }

    const int G           = args.geom.group_size();
    const bool tier1_g    = (G == 4 || G == 6 || G == 8 || G == 12);
    const bool use_union  = (args.max_tiles > 0 && args.top_k <= 512);
    const bool use_decode = (args.max_tiles == 0 && args.pool_splits > 0);
    if (tier1_g && (use_union || use_decode)) {
        if (G == 4) dispatch_qsa_codec<4>(args, Q, dev, stream);
        else if (G == 6) dispatch_qsa_codec<6>(args, Q, dev, stream);
        else if (G == 8) dispatch_qsa_codec<8>(args, Q, dev, stream);
        else dispatch_qsa_codec<12>(args, Q, dev, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(Q), static_cast<unsigned>(args.geom.query_heads), 1U);
    qsa_sparse_gqa_general_kernel<<<grid, 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100_attn
