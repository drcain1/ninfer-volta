#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/packed/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {
namespace {

// Fast singleton (segment_length == 1) kernel for D=64 vision attention:
// self-attention of a single token yields out = V and optional lse = dot(Q, K) * scale.
__global__ void packed_singleton_d64_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, std::int32_t tokens, std::int32_t q_heads,
    std::int32_t group_size, std::int64_t q_stride, std::int64_t k_stride, std::int64_t v_stride,
    float scale, float* __restrict__ lse_out, __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps = 4;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int tok        = static_cast<int>(blockIdx.x) * kWarps + warp;
    if (tok >= tokens) { return; }
    const int head    = static_cast<int>(blockIdx.y);
    const int kv_head = head / group_size;

    const __nv_bfloat16* v_row = v + static_cast<std::int64_t>(tok) * v_stride +
                                 static_cast<std::int64_t>(kv_head) * 64;
    const std::int64_t row_idx = static_cast<std::int64_t>(tok) * q_heads + head;
    __nv_bfloat16* o_row       = out + row_idx * 64;

    o_row[lane]      = v_row[lane];
    o_row[lane + 32] = v_row[lane + 32];

    if (lse_out != nullptr) {
        const __nv_bfloat16* q_row = q + static_cast<std::int64_t>(tok) * q_stride +
                                     static_cast<std::int64_t>(head) * 64;
        const __nv_bfloat16* k_row = k + static_cast<std::int64_t>(tok) * k_stride +
                                     static_cast<std::int64_t>(kv_head) * 64;
        float dot = __bfloat162float(q_row[lane]) * __bfloat162float(k_row[lane]) +
                    __bfloat162float(q_row[lane + 32]) * __bfloat162float(k_row[lane + 32]);
        dot = common::warp_sum<32>(dot);
        if (lane == 0) { lse_out[row_idx] = dot * scale; }
    }
}

// Native Volta HMMA.884 FlashAttention for dense & packed (varlen / uniform) attention.
// Supports D in {64, 72, 128}, Br in {16, 32, 64}, Bc in {32, 64}, GQA, causal/non-causal,
// lse_out, and exact per-row Pow2Scale range protection on Q/K plus dynamic V tile scaling.
// P stays 100% in registers via Volta quadpair shuffles; K and V overlay in shared memory.
template <int Br, int Bc, int D, int StrideD, bool Causal>
__launch_bounds__((Br / 16) * 32, 2) __global__ void packed_volta_hmma_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const PackedAttentionTile* __restrict__ tiles,
    std::int32_t tokens, std::int32_t uniform_seg, std::int32_t q_heads, std::int32_t group_size,
    std::int64_t q_stride, std::int64_t k_stride, std::int64_t v_stride, float scale,
    float* __restrict__ lse_out, __nv_bfloat16* __restrict__ out) {
    static_assert(Br == 16 || Br == 32 || Br == 64);
    static_assert(Bc == 32 || Bc == 64);
    static_assert(D == 64 || D == 72 || D == 128);
    static_assert(StrideD == 64 || StrideD == 128);
    static_assert(StrideD >= D);

    constexpr int Warps   = Br / 16;
    constexpr int Threads = Warps * 32;
    constexpr int BcParts = Bc / 32;          // 1 or 2
    constexpr int PvN     = (D + 31) / 32;    // 2 (D=64), 3 (D=72), 4 (D=128)
    constexpr int QkChunks = (D + 7) / 8;     // 8 (D=64), 9 (D=72), 16 (D=128)
    constexpr int KvVecs  = (D + 7) / 8;
    constexpr int RowB    = StrideD * 2;

    PackedAttentionTile tile;
    if (tiles != nullptr) {
        tile = tiles[blockIdx.x];
    } else if (uniform_seg > 0) {
        const int tps    = (uniform_seg + Br - 1) / Br;
        const int seg    = static_cast<int>(blockIdx.x) / tps;
        const int in_seg = static_cast<int>(blockIdx.x) - seg * tps;
        const int begin  = seg * uniform_seg;
        tile             = {begin + in_seg * Br, begin, begin + uniform_seg, 0};
    } else {
        tile = {static_cast<std::int32_t>(blockIdx.x) * Br, 0, tokens, 0};
    }
    if (tile.q0 < 0 || tile.q0 >= tile.end) { return; }

    const int head    = static_cast<int>(blockIdx.y);
    const int kv_head = head / group_size;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ __align__(16) __half s_q[Br * StrideD];
    __shared__ __align__(16) __half s_kv[Bc * StrideD];
    __shared__ float s_q_inv[Br];
    __shared__ float s_k_inv[Bc];
    __shared__ float s_v_amax_w[Warps];

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_kv);

    // Stage warp's 16 Q rows into XOR-swizzled FP16 SMEM with exact per-row Pow2Scale.
    for (int i = 0; i < 16; ++i) {
        const int r      = warp * 16 + i;
        const int q_tok  = tile.q0 + r;
        const bool live  = q_tok < tile.end;
        const __nv_bfloat16* q_row =
            live ? (q + static_cast<std::int64_t>(q_tok) * q_stride +
                    static_cast<std::int64_t>(head) * D)
                 : nullptr;
        float qv[4];
        float amax = 0.0F;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = c * 32 + lane;
            const float x = (live && d < D) ? __bfloat162float(q_row[d]) : 0.0F;
            qv[c]         = x;
            amax          = fmaxf(amax, fabsf(x));
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw = (r & 3) | ((r >> 1) & 4);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = c * 32 + lane;
            if (d < StrideD) {
                const int blk  = d >> 6;
                const int sub8 = (d >> 3) & 7;
                const int dst_d = (blk << 6) | ((sub8 ^ sw) << 3) | (d & 7);
                s_q[r * StrideD + dst_d] =
                    (d < D) ? __float2half_rn(qv[c] * ps.scale) : __ushort_as_half(0);
            }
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
    const std::uint32_t v_base_ev = ks_base + static_cast<std::uint32_t>((t * StrideD + (v_sub + v_flip) * 4) * 2);
    const std::uint32_t v_base_od =
        ks_base + static_cast<std::uint32_t>((t * StrideD + (v_sub + (8 - v_flip)) * 4) * 2);

    const float scale_l2 = scale * kLog2E;
    float q_scale_a[2], q_scale_b[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        q_scale_a[m] = scale_l2 * s_q_inv[base_r + m * 8];
        q_scale_b[m] = scale_l2 * s_q_inv[base_r + m * 8 + 2];
    }

    float m_a[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float m_b[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_a[2] = {0.0F, 0.0F};
    float l_b[2] = {0.0F, 0.0F};
    float acc[2][PvN][8];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < PvN; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[m][n][i] = 0.0F; }
        }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    const int kv_limit = Causal ? min(tile.end, tile.q0 + Br) : tile.end;

    for (int k0 = tile.begin; k0 < kv_limit; k0 += Bc) {
        // Stage K tile (Bc rows) into XOR-swizzled FP16 SMEM with exact per-row Pow2Scale.
        for (int kr = warp; kr < Bc; kr += Warps) {
            const int kt    = k0 + kr;
            const bool live = kt < kv_limit;
            const __nv_bfloat16* k_row =
                live ? (k + static_cast<std::int64_t>(kt) * k_stride +
                        static_cast<std::int64_t>(kv_head) * D)
                     : nullptr;
            float kv[4];
            float amax = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d   = c * 32 + lane;
                const float x = (live && d < D) ? __bfloat162float(k_row[d]) : 0.0F;
                kv[c]         = x;
                amax          = fmaxf(amax, fabsf(x));
            }
            amax               = common::warp_max<32>(amax);
            const Pow2Scale ps = make_pow2_scale(amax);
            if (lane == 0) { s_k_inv[kr] = ps.inv; }
            const int sw = (kr & 3) | ((kr >> 1) & 4);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = c * 32 + lane;
                if (d < StrideD) {
                    const int blk   = d >> 6;
                    const int sub8  = (d >> 3) & 7;
                    const int dst_d = (blk << 6) | ((sub8 ^ sw) << 3) | (d & 7);
                    s_kv[kr * StrideD + dst_d] =
                        (d < D) ? __float2half_rn(kv[c] * ps.scale) : __ushort_as_half(0);
                }
            }
        }
        __syncthreads();

        // S = Q * K^T via HMMA.884 row.col
        float s[2][BcParts][8];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int pi = 0; pi < BcParts; ++pi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { s[m][pi][i] = 0.0F; }
            }
        }

#pragma unroll
        for (int chunk = 0; chunk < QkChunks; ++chunk) {
            const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
            const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
            const std::uint32_t q_off  = blk + (sub ^ q_swiz_xor);
            const std::uint32_t q1_off = blk + (sub ^ q1_swiz_xor);
            const std::uint32_t k_off  = blk + (sub ^ k_swiz_xor);
            const uint4 q0             = lds128(qr0_base + q_off);
            const uint4 q1             = lds128(qr0_base + 8 * RowB + q1_off);
            const uint4 k0v           = lds128(k0_base + k_off);
            hmma_row_col(s[0][0], q0.x, q0.y, k0v.x, k0v.y);
            hmma_row_col(s[1][0], q1.x, q1.y, k0v.x, k0v.y);
            hmma_row_col(s[0][0], q0.z, q0.w, k0v.z, k0v.w);
            hmma_row_col(s[1][0], q1.z, q1.w, k0v.z, k0v.w);
            if constexpr (BcParts == 2) {
                const uint4 k1v = lds128(k0_base + 32 * RowB + k_off);
                hmma_row_col(s[0][1], q0.x, q0.y, k1v.x, k1v.y);
                hmma_row_col(s[1][1], q1.x, q1.y, k1v.x, k1v.y);
                hmma_row_col(s[0][1], q0.z, q0.w, k1v.z, k1v.w);
                hmma_row_col(s[1][1], q1.z, q1.w, k1v.z, k1v.w);
            }
        }

        // Load per-K-column inverse Pow2Scale for the 4 columns owned by this lane per part.
        float k_inv_col[BcParts][4];
#pragma unroll
        for (int pi = 0; pi < BcParts; ++pi) {
            const int c0    = pi * 32 + qp * 8 + (lane & 2);
            k_inv_col[pi][0] = s_k_inv[c0];
            k_inv_col[pi][1] = s_k_inv[c0 + 1];
            k_inv_col[pi][2] = s_k_inv[c0 + 4];
            k_inv_col[pi][3] = s_k_inv[c0 + 5];
        }

        __syncthreads();

        // Measure V tile amax while staging V into registers/SMEM so V never overflows/underflows FP16.
        float local_v_amax = 0.0F;
        for (int chunk = tid; chunk < Bc * KvVecs; chunk += Threads) {
            const int vr    = chunk / KvVecs;
            const int vc    = chunk - vr * KvVecs;
            const int kt    = k0 + vr;
            if (kt < kv_limit) {
                const __nv_bfloat16* v_row = v + static_cast<std::int64_t>(kt) * v_stride +
                                             static_cast<std::int64_t>(kv_head) * D + vc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    local_v_amax = fmaxf(local_v_amax, fabsf(__bfloat162float(v_row[j])));
                }
            }
        }
        local_v_amax = common::warp_max<32>(local_v_amax);
        if (lane == 0) { s_v_amax_w[warp] = local_v_amax; }
        __syncthreads();

        float tile_v_amax = s_v_amax_w[0];
#pragma unroll
        for (int w = 1; w < Warps; ++w) { tile_v_amax = fmaxf(tile_v_amax, s_v_amax_w[w]); }

        float v_rescale_acc = 1.0F;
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

        // Stage V tile (Bc x StrideD) with Volta zero-bank-conflict V swizzle.
        for (int chunk = tid; chunk < Bc * (StrideD / 8); chunk += Threads) {
            const int vr       = chunk / (StrideD / 8);
            const int vc       = chunk - vr * (StrideD / 8);
            const int kt       = k0 + vr;
            const bool live    = (kt < kv_limit) && (vc < KvVecs);
            uint4 v_h          = make_uint4(0U, 0U, 0U, 0U);
            if (live) {
                const __nv_bfloat16* v_row = v + static_cast<std::int64_t>(kt) * v_stride +
                                             static_cast<std::int64_t>(kv_head) * D + vc * 8;
                const unsigned h0 = common::pack_f16x2(__bfloat162float(v_row[0]) * v_scale_cur,
                                                       __bfloat162float(v_row[1]) * v_scale_cur);
                const unsigned h1 = common::pack_f16x2(__bfloat162float(v_row[2]) * v_scale_cur,
                                                       __bfloat162float(v_row[3]) * v_scale_cur);
                const unsigned h2 = common::pack_f16x2(__bfloat162float(v_row[4]) * v_scale_cur,
                                                       __bfloat162float(v_row[5]) * v_scale_cur);
                const unsigned h3 = common::pack_f16x2(__bfloat162float(v_row[6]) * v_scale_cur,
                                                       __bfloat162float(v_row[7]) * v_scale_cur);
                v_h = (vr & 1) ? make_uint4(h2, h3, h0, h1) : make_uint4(h0, h1, h2, h3);
            }
            const std::uint32_t row_adr = ks_base + static_cast<std::uint32_t>(vr * RowB);
            const std::uint32_t sw_u4   = (vr & 2) ? 64U : 0U;
            sts128(row_adr + ((static_cast<std::uint32_t>(vc) * 16U) ^ sw_u4), v_h);
        }

        // Online softmax + pack P into registers while V stores complete.
        unsigned p_reg[2][BcParts][4];
        const bool all_valid = (!Causal && (k0 + Bc <= tile.end) && (tile.q0 + Br <= tile.end)) ||
                               (Causal && (k0 + Bc - 1 <= tile.q0) && (k0 + Bc <= tile.end) &&
                                (tile.q0 + Br <= tile.end));

#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int qa = tile.q0 + base_r + m * 8;
            const int qb = qa + 2;
            const float sa_l2 = q_scale_a[m];
            const float sb_l2 = q_scale_b[m];
            float bm_a        = -CUDART_INF_F;
            float bm_b        = -CUDART_INF_F;

#pragma unroll
            for (int pi = 0; pi < BcParts; ++pi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int ci     = ((i & 4) >> 1) | (i & 1);
                    const bool upper = (i & 2) != 0;
                    const float sc   = (upper ? sb_l2 : sa_l2) * k_inv_col[pi][ci];
                    if (all_valid) {
                        s[m][pi][i] *= sc;
                    } else {
                        const int kt    = k0 + pi * 32 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const int qtok  = upper ? qb : qa;
                        const bool keep = (qtok < tile.end) && (kt < kv_limit) &&
                                          (!Causal || kt <= qtok);
                        s[m][pi][i] = keep ? (s[m][pi][i] * sc) : -CUDART_INF_F;
                    }
                    if (upper) {
                        bm_b = fmaxf(bm_b, s[m][pi][i]);
                    } else {
                        bm_a = fmaxf(bm_a, s[m][pi][i]);
                    }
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
            for (int pi = 0; pi < BcParts; ++pi) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int i      = g * 2;
                    const bool upper = (g & 1) != 0;
                    const float nm   = upper ? nm_b : nm_a;
                    const float p0   = (isfinite(nm) && isfinite(s[m][pi][i]))
                                           ? common::exp2_approx(s[m][pi][i] - nm)
                                           : 0.0F;
                    const float p1   = (isfinite(nm) && isfinite(s[m][pi][i + 1]))
                                           ? common::exp2_approx(s[m][pi][i + 1] - nm)
                                           : 0.0F;
                    if (upper) {
                        bl_b += p0 + p1;
                    } else {
                        bl_a += p0 + p1;
                    }
                    const __half2 h2 = __floats2half2_rn(p0, p1);
                    p_reg[m][pi][g]  = *reinterpret_cast<const unsigned*>(&h2);
                }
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
            for (int n = 0; n < PvN; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[m][n][i] *= (i & 2) ? acc_scale_b : acc_scale_a; }
            }
        }

        __syncthreads();

        // O += P * V via register-shuffled P and HMMA.884 row.row
#pragma unroll
        for (int pi = 0; pi < BcParts; ++pi) {
#pragma unroll 2
            for (int step = 0; step < 8; ++step) {
                const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
                const int src_y  = src_x | 2;
                const int lo_idx = (step & 1) ? 2 : 0;
                const int hi_idx = lo_idx + 1;

                const unsigned x0l = __shfl_sync(0xffffffffU, p_reg[0][pi][lo_idx], src_x);
                const unsigned x0h = __shfl_sync(0xffffffffU, p_reg[0][pi][hi_idx], src_x);
                const unsigned y0l = __shfl_sync(0xffffffffU, p_reg[0][pi][lo_idx], src_y);
                const unsigned y0h = __shfl_sync(0xffffffffU, p_reg[0][pi][hi_idx], src_y);
                const unsigned p0x = (lane & 2) ? x0h : x0l;
                const unsigned p0y = (lane & 2) ? y0h : y0l;

                const unsigned x1l = __shfl_sync(0xffffffffU, p_reg[1][pi][lo_idx], src_x);
                const unsigned x1h = __shfl_sync(0xffffffffU, p_reg[1][pi][hi_idx], src_x);
                const unsigned y1l = __shfl_sync(0xffffffffU, p_reg[1][pi][lo_idx], src_y);
                const unsigned y1h = __shfl_sync(0xffffffffU, p_reg[1][pi][hi_idx], src_y);
                const unsigned p1x = (lane & 2) ? x1h : x1l;
                const unsigned p1y = (lane & 2) ? y1h : y1l;

                const std::uint32_t row_off = static_cast<std::uint32_t>((pi * 32 + 4 * step) * RowB);
                const std::uint32_t ve      = v_base_ev + row_off;
                const std::uint32_t vo      = v_base_od + row_off;

                const uint2 v0 = lds64(ve + 0);
                hmma_row_row(acc[0][0], p0x, p0y, v0.x, v0.y);
                hmma_row_row(acc[1][0], p1x, p1y, v0.x, v0.y);
                const uint2 v1 = lds64(vo + 0);
                hmma_row_row(acc[0][1], p0x, p0y, v1.x, v1.y);
                hmma_row_row(acc[1][1], p1x, p1y, v1.x, v1.y);
                if constexpr (PvN >= 3) {
                    const uint2 v2 = lds64(ve + 128);
                    hmma_row_row(acc[0][2], p0x, p0y, v2.x, v2.y);
                    hmma_row_row(acc[1][2], p1x, p1y, v2.x, v2.y);
                }
                if constexpr (PvN >= 4) {
                    const uint2 v3 = lds64(vo + 128);
                    hmma_row_row(acc[0][3], p0x, p0y, v3.x, v3.y);
                    hmma_row_row(acc[1][3], p1x, p1y, v3.x, v3.y);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l, restore v_inv_cur, store BF16 out & optional FP32 lse_out.
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const float inv_a = l_a[m] > 0.0F ? (v_inv_cur / l_a[m]) : 0.0F;
        const float inv_b = l_b[m] > 0.0F ? (v_inv_cur / l_b[m]) : 0.0F;
        const int qa      = tile.q0 + base_r + m * 8;
        const int qb      = qa + 2;

#pragma unroll
        for (int n = 0; n < PvN; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const int qtok   = upper ? qb : qa;
                if (qtok >= tile.end) { continue; }
                const int d = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                if (d >= D) { continue; }
                const float inv          = upper ? inv_b : inv_a;
                const std::int64_t r_idx = static_cast<std::int64_t>(qtok) * q_heads + head;
                __nv_bfloat16* dst       = out + r_idx * D + d;
                dst[0]                   = __float2bfloat16_rn(acc[m][n][i] * inv);
                dst[1]                   = __float2bfloat16_rn(acc[m][n][i + 1] * inv);
            }
        }
        if (lse_out != nullptr && (lane & 14) == 0) {
            if (qa < tile.end) {
                lse_out[static_cast<std::int64_t>(qa) * q_heads + head] =
                    natural_lse_from_log2(m_a[m], l_a[m]);
            }
            if (qb < tile.end) {
                lse_out[static_cast<std::int64_t>(qb) * q_heads + head] =
                    natural_lse_from_log2(m_b[m], l_b[m]);
            }
        }
    }
}

template <int Br, int Bc, int D, int StrideD>
void dispatch_causal_flag(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                          const PackedAttentionTile* tiles, std::int32_t query_tiles,
                          std::int32_t uniform_seg, bool causal, float* lse_out, Tensor& out,
                          cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(query_tiles), static_cast<unsigned>(g.query_heads), 1U);
    const dim3 block(static_cast<unsigned>((Br / 16) * 32), 1U, 1U);
    if (causal) {
        packed_volta_hmma_kernel<Br, Bc, D, StrideD, true><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data), tiles, desc.tokens, uniform_seg,
            g.query_heads, g.group_size(), desc.q_stride, desc.k_stride, desc.v_stride, desc.scale,
            lse_out, static_cast<__nv_bfloat16*>(out.data));
    } else {
        packed_volta_hmma_kernel<Br, Bc, D, StrideD, false><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data), tiles, desc.tokens, uniform_seg,
            g.query_heads, g.group_size(), desc.q_stride, desc.k_stride, desc.v_stride, desc.scale,
            lse_out, static_cast<__nv_bfloat16*>(out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_noncausal_d64(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                          const PackedAttentionTile* tiles, std::int32_t query_tiles,
                          std::int32_t uniform_seg, std::int32_t tile_size, bool causal,
                          float* lse_out, Tensor& out, cudaStream_t stream) {
    if (tile_size == 1 && tiles == nullptr && uniform_seg == 1) {
        const dim3 grid(static_cast<unsigned>(common::div_up(desc.tokens, 4)),
                        static_cast<unsigned>(g.query_heads), 1U);
        packed_singleton_d64_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data), desc.tokens, g.query_heads, g.group_size(),
            desc.q_stride, desc.k_stride, desc.v_stride, desc.scale, lse_out,
            static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (tile_size == 16) {
        dispatch_causal_flag<16, 32, 64, 64>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                             causal, lse_out, out, stream);
    } else if (tile_size == 32) {
        dispatch_causal_flag<32, 32, 64, 64>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                             causal, lse_out, out, stream);
    } else {
        dispatch_causal_flag<64, 64, 64, 64>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                             causal, lse_out, out, stream);
    }
}

void launch_noncausal_d72(const Tensor& q, const Tensor& k, const Tensor& v,
                          const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                          const PackedAttentionTile* tiles, std::int32_t query_tiles,
                          std::int32_t uniform_seg, std::int32_t tile_size, bool causal,
                          float* lse_out, Tensor& out, cudaStream_t stream) {
    if (tile_size == 16) {
        dispatch_causal_flag<16, 32, 72, 128>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                              causal, lse_out, out, stream);
    } else if (tile_size == 32) {
        dispatch_causal_flag<32, 32, 72, 128>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                              causal, lse_out, out, stream);
    } else {
        dispatch_causal_flag<64, 32, 72, 128>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                              causal, lse_out, out, stream);
    }
}

void launch_noncausal_d128(const Tensor& q, const Tensor& k, const Tensor& v,
                           const common::ValidatedDenseOperands& desc, AttentionHeadGeometry g,
                           const PackedAttentionTile* tiles, std::int32_t query_tiles,
                           std::int32_t uniform_seg, std::int32_t tile_size, bool causal,
                           float* lse_out, Tensor& out, cudaStream_t stream) {
    if (tile_size == 16) {
        dispatch_causal_flag<16, 32, 128, 128>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                               causal, lse_out, out, stream);
    } else if (tile_size == 32) {
        dispatch_causal_flag<32, 32, 128, 128>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                               causal, lse_out, out, stream);
    } else {
        dispatch_causal_flag<64, 32, 128, 128>(q, k, v, desc, g, tiles, query_tiles, uniform_seg,
                                               causal, lse_out, out, stream);
    }
}

} // namespace ninfer::ops::v100_attn
