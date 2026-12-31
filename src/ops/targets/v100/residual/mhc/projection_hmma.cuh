#pragma once

#include "targets/v100/primitives/volta_hmma.cuh"
#include "targets/v100/residual/mhc/coefficients.cuh"
#include "targets/v100/residual/mhc/residual.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::v100::residual::mhc {

struct alignas(16) MhcHmmaShared {
    static constexpr int kTokens = 8;
    static constexpr int kBK     = 64;
    static constexpr int kStride = kBK + 8; // 72 halves: 16B-aligned, conflict-free LDS.128

    union alignas(16) {
        struct {
            half x_h[4][kTokens][kStride]; // 4,608 B
            half w_h[kRows][kStride];      // 3,456 B
        } stage;
        float red[4][kTokens][kRows];      // 3,072 B
    } buf;
    float coeff[kTokens][20];
    float sq[kTokens];
    unsigned smax[2][4];
    float pre[kTokens][4];
    float warp_sums[4];
};

__device__ __forceinline__ uint4 bf16_u4_to_half_u4_track_max(uint4 raw, unsigned& max_u) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffU;
        const unsigned hi = (words[j] >> 16) & 0x7fffU;
        max_u             = max(max_u, max(lo, hi));
        const float2 f    = common::bf16x2_bits_to_float2(words[j]);
        h[j]              = __floats2half2_rn(f.x, f.y);
    }
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ float bf16_u4_sum_sq(uint4 raw) {
    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
    float s         = fmaf(f0.x, f0.x, f0.y * f0.y);
    s               = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, s));
    s               = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, s));
    return fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, s));
}

// Process one 64-feature slice across all 4 streams for up to 8 tokens using 4 warps (128 threads).
// Accumulates into Volta HMMA.884 fragment `c[8]` (or exact FP32 fallback on extreme exponents)
// and updates `sh.sq[0..live_n-1]`.
template <int D, Form F, bool Tap, bool HasAux>
__device__ __forceinline__ void mhc_hmma_step_k64(const Operands& o, MhcHmmaShared& sh,
                                                  std::int64_t m0, int live_n, int d_cur,
                                                  float (&c)[8]) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    // 1. Stage X (and compute PostPre/ExpandPre updates + exact FP32 square sum).
    unsigned local_x_max = 0U;
    if (tid < 64) {
        const int lt  = tid >> 3;      // 0..7
        const int v   = tid & 7;       // 0..7
        const int col = v * 8;         // 0, 8, ..., 56
        float local_sq = 0.0F;
        if (lt < live_n) {
            const std::int64_t m = m0 + lt;
            if constexpr (F == Form::Pre) {
                const auto* x_base = static_cast<const __nv_bfloat16*>(o.residual) + m * (4 * D);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint4 raw =
                        common::load_ldg<uint4>(x_base + s * D + d_cur + col);
                    local_sq += bf16_u4_sum_sq(raw);
                    *reinterpret_cast<uint4*>(sh.buf.stage.x_h[s][lt] + col) =
                        bf16_u4_to_half_u4_track_max(raw, local_x_max);
                }
            } else if constexpr (F == Form::ExpandPre) {
                const auto* emb = static_cast<const __nv_bfloat16*>(o.residual) + m * D + d_cur + col;
                const uint4 raw = common::load_ldg<uint4>(emb);
                auto* upd_base  = static_cast<__nv_bfloat16*>(o.updated) + m * (4 * D) + d_cur + col;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    common::store_vec(upd_base + s * D, raw);
                }
                local_sq = 4.0F * bf16_u4_sum_sq(raw);
                *reinterpret_cast<uint4*>(sh.buf.stage.x_h[0][lt] + col) =
                    bf16_u4_to_half_u4_track_max(raw, local_x_max);
            } else { // Form::PostPre
                common::Bf16Vector<8> vals[4];
                mixed_vectors<D, HasAux>(o, m, d_cur + col, sh.coeff[lt], sh.coeff[lt] + 4, vals);
                if constexpr (Tap) { store_mean_tap(o, m, d_cur + col, vals); }
                auto* upd_base = static_cast<__nv_bfloat16*>(o.updated) + m * (4 * D) + d_cur + col;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    vals[s].store(upd_base + s * D);
                    const uint4 raw = common::load_vec<uint4>(&vals[s]);
                    local_sq += bf16_u4_sum_sq(raw);
                    *reinterpret_cast<uint4*>(sh.buf.stage.x_h[s][lt] + col) =
                        bf16_u4_to_half_u4_track_max(raw, local_x_max);
                }
            }
        } else {
            const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
            if constexpr (F == Form::ExpandPre) {
                *reinterpret_cast<uint4*>(sh.buf.stage.x_h[0][lt] + col) = zero4;
            } else {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    *reinterpret_cast<uint4*>(sh.buf.stage.x_h[s][lt] + col) = zero4;
                }
            }
        }
        const float sq_chunk = common::warp_sum<8>(local_sq);
        if (v == 0 && lt < live_n) { sh.sq[lt] += sq_chunk; }
    }
    local_x_max = common::warp_reduce_max_u32(local_x_max);
    if (lane == 0) { sh.smax[0][warp] = local_x_max; }

    // 2. Contract each stream s = 0..3 with native Volta HMMA.884 (or exact FP32 fallback).
    const auto* w_base = static_cast<const __nv_bfloat16*>(o.projection);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        unsigned local_w_max = 0U;
        for (int i = tid; i < kRows * 8; i += 128) {
            const int wr    = i >> 3;
            const int col   = (i & 7) * 8;
            const uint4 raw = common::load_ldg<uint4>(
                w_base + static_cast<std::int64_t>(wr) * (4 * D) + s * D + d_cur + col);
            *reinterpret_cast<uint4*>(sh.buf.stage.w_h[wr] + col) =
                bf16_u4_to_half_u4_track_max(raw, local_w_max);
        }
        local_w_max = common::warp_reduce_max_u32(local_w_max);
        if (lane == 0) { sh.smax[1][warp] = local_w_max; }
        __syncthreads();

        const unsigned x_max = max(sh.smax[0][0], sh.smax[0][1]);
        const unsigned w_max =
            max(max(sh.smax[1][0], sh.smax[1][1]), max(sh.smax[1][2], sh.smax[1][3]));
        const bool need_fp32 = (x_max >= 0x4700U) || (w_max >= 0x4700U) ||
                               (x_max != 0U && x_max < 0x3900U) ||
                               (w_max != 0U && w_max < 0x3900U);

        if (__builtin_expect(!need_fp32, true)) {
            const int xs       = (F == Form::ExpandPre) ? 0 : s;
            const half* x_lane = sh.buf.stage.x_h[xs][r] + warp * 16;
            const uint4 a0     = *reinterpret_cast<const uint4*>(x_lane);
            const uint4 a1     = *reinterpret_cast<const uint4*>(x_lane + 8);
            uint4 b0           = make_uint4(0U, 0U, 0U, 0U);
            uint4 b1           = make_uint4(0U, 0U, 0U, 0U);
            if (qp < 3) {
                const half* w_lane = sh.buf.stage.w_h[qp * 8 + r] + warp * 16;
                b0                 = *reinterpret_cast<const uint4*>(w_lane);
                b1                 = *reinterpret_cast<const uint4*>(w_lane + 8);
            }
            volta_qpn_mma(c, a0.x, a0.y, b0.x, b0.y);
            volta_qpn_mma(c, a0.z, a0.w, b0.z, b0.w);
            volta_qpn_mma(c, a1.x, a1.y, b1.x, b1.y);
            volta_qpn_mma(c, a1.z, a1.w, b1.z, b1.w);
        } else if (qp < 3) {
            const int k_off = d_cur + warp * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lt         = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int row        = qp * 8 + col;
                const std::int64_t m = m0 + lt;
                if (lt < live_n) {
                    const auto* wp = w_base + static_cast<std::int64_t>(row) * (4 * D) + s * D + k_off;
                    const __nv_bfloat16* xp = nullptr;
                    if constexpr (F == Form::Pre) {
                        xp = static_cast<const __nv_bfloat16*>(o.residual) + m * (4 * D) + s * D + k_off;
                    } else if constexpr (F == Form::ExpandPre) {
                        xp = static_cast<const __nv_bfloat16*>(o.residual) + m * D + k_off;
                    } else {
                        xp = static_cast<const __nv_bfloat16*>(o.updated) + m * (4 * D) + s * D + k_off;
                    }
                    float acc = c[i];
#pragma unroll
                    for (int kk = 0; kk < 16; ++kk) {
                        acc = fmaf(__bfloat162float(wp[kk]), __bfloat162float(xp[kk]), acc);
                    }
                    c[i] = acc;
                }
            }
        }
        __syncthreads();
    }
}

// Partitioned Volta HMMA.884 projection kernel for moderate M (writes partials to scratch).
template <int D, Form F, int Hidden, bool Tap = false, bool HasAux = false>
__global__ __launch_bounds__(128, 4) void projection_partition_v100_kernel(
    Operands o, float* partial, std::int64_t tile_offset) {
    constexpr int kParts  = D / Hidden;
    constexpr int kTokens = MhcHmmaShared::kTokens;
    static_assert(Hidden % 64 == 0 && D % Hidden == 0);

    __shared__ MhcHmmaShared sh;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const auto tile      = tile_offset + static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t m0 = (tile / kParts) * kTokens;
    const int part       = static_cast<int>(tile % kParts);
    const int d0         = part * Hidden;
    const int live_n =
        (o.columns - m0 < kTokens) ? static_cast<int>(o.columns - m0) : kTokens;
    if (live_n <= 0) { return; }

    if (tid < kTokens) { sh.sq[tid] = 0.0F; }
    if constexpr (F == Form::PostPre) {
        for (int i = tid; i < kTokens * 20; i += 128) {
            const int lt         = i / 20;
            const int ci         = i % 20;
            const std::int64_t m = m0 + lt;
            sh.coeff[lt][ci]     = (lt < live_n) ? (ci < 4 ? o.post[m * 4 + ci]
                                                           : o.mix[m * 16 + ci - 4])
                                                 : 0.0F;
        }
    }
    __syncthreads();

    float c[8]{};
    for (int d_off = 0; d_off < Hidden; d_off += 64) {
        mhc_hmma_step_k64<D, F, Tap, HasAux>(o, sh, m0, live_n, d0 + d_off, c);
    }

    if (qp < 3) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lt  = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            sh.buf.red[warp][lt][qp * 8 + col] = c[i];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < live_n * 25; idx += 128) {
        const int lt         = idx / 25;
        const int slot       = idx % 25;
        const std::int64_t m = m0 + lt;
        float val            = 0.0F;
        if (slot < kRows) {
            val = (sh.buf.red[0][lt][slot] + sh.buf.red[1][lt][slot]) +
                  (sh.buf.red[2][lt][slot] + sh.buf.red[3][lt][slot]);
        } else {
            val = sh.sq[lt];
        }
        partial[(m * kParts + part) * 32 + slot] = val;
    }
}

// Zero-scratch single-CTA-per-8-tokens Volta HMMA.884 kernel for large M (replaces SM90 cluster).
template <int D, class Gamma, Form F, bool Extended, bool Tap = false, bool HasAux = false>
__global__ __launch_bounds__(128, 4) void pre_single_pass_v100_kernel(Operands o,
                                                                      std::int64_t tile_offset) {
    constexpr int kTokens = MhcHmmaShared::kTokens;
    constexpr int kIters  = D / (128 * 8);
    static_assert(D % (128 * 8) == 0);

    __shared__ MhcHmmaShared sh;
    __shared__ float inv_s;

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int qp          = (lane >> 2) & 3;
    const std::int64_t m0 = (tile_offset + static_cast<std::int64_t>(blockIdx.x)) * kTokens;
    const int live_n =
        (o.columns - m0 < kTokens) ? static_cast<int>(o.columns - m0) : kTokens;
    if (live_n <= 0) { return; }

    if (tid < kTokens) { sh.sq[tid] = 0.0F; }
    if constexpr (F == Form::PostPre) {
        for (int i = tid; i < kTokens * 20; i += 128) {
            const int lt         = i / 20;
            const int ci         = i % 20;
            const std::int64_t m = m0 + lt;
            sh.coeff[lt][ci]     = (lt < live_n) ? (ci < 4 ? o.post[m * 4 + ci]
                                                           : o.mix[m * 16 + ci - 4])
                                                 : 0.0F;
        }
    }
    if constexpr (Extended) {
        if (o.external_pre_mix != nullptr && tid < live_n * 4) {
            const int lt       = tid >> 2;
            const int s        = tid & 3;
            sh.pre[lt][s]      = o.external_pre_mix[(m0 + lt) * 4 + s];
        }
    }
    __syncthreads();

    // Pass 1: full projection over D in 64-feature slices (and update residual / mean_tap).
    float c[8]{};
    for (int d_cur = 0; d_cur < D; d_cur += 64) {
        mhc_hmma_step_k64<D, F, Tap, HasAux>(o, sh, m0, live_n, d_cur, c);
    }

    if (qp < 3) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lt  = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            sh.buf.red[warp][lt][qp * 8 + col] = c[i];
        }
    }
    __syncthreads();

    // Activate coefficients & run Sinkhorn (each of the 4 warps handles 2 tokens).
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int lt = pass * 4 + warp;
        if (lt < live_n) {
            const std::int64_t m = m0 + lt;
            float val            = 0.0F;
            if (lane < kRows) {
                val = (sh.buf.red[0][lt][lane] + sh.buf.red[1][lt][lane]) +
                      (sh.buf.red[2][lt][lane] + sh.buf.red[3][lt][lane]);
            } else if (lane == 24) {
                val = sh.sq[lt];
            }
            const float logit = activate_coefficients<D, Extended>(o, val, m, sh.pre[lt], true);
            if (o.parameters.sinkhorn_iters == 20) {
                sinkhorn<20>(o, logit, m);
            } else {
                sinkhorn(o, logit, m);
            }
        }
    }
    __syncthreads();

    // Pass 2: stream collapse + branch RMSNorm -> o.output.
    for (int lt = 0; lt < live_n; ++lt) {
        const std::int64_t m = m0 + lt;
        const float p0       = sh.pre[lt][0];
        const float p1       = sh.pre[lt][1];
        const float p2       = sh.pre[lt][2];
        const float p3       = sh.pre[lt][3];

        if constexpr (F == Form::ExpandPre && !Extended) {
            const float gate = (p0 + p1) + (p2 + p3);
            const float gain = gate * rsqrtf(gate * gate * (sh.sq[lt] / static_cast<float>(4 * D)) +
                                             o.parameters.branch_epsilon);
            const auto* emb_base = static_cast<const __nv_bfloat16*>(o.residual) + m * D;
            auto* out_base       = static_cast<__nv_bfloat16*>(o.output) + m * D;
#pragma unroll
            for (int it = 0; it < kIters; ++it) {
                const int d      = (it * 128 + tid) * 8;
                const auto emb   = common::Bf16Vector<8>::load(emb_base + d);
                const auto gamma = GammaVector<Gamma, 8>::load(static_cast<const Gamma*>(o.gamma) + d);
                common::Bf16Vector<8> out;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    out.word[v] = __float2bfloat16_rn(scalar_to_f32(gamma.word[v]) *
                                                      __bfloat162float(emb.word[v]) * gain);
                }
                out.store(out_base + d);
            }
        } else {
            float vals[kIters][8];
            float ss = 0.0F;
            if constexpr (F == Form::ExpandPre) {
                const float gate     = (p0 + p1) + (p2 + p3);
                const auto* emb_base = static_cast<const __nv_bfloat16*>(o.residual) + m * D;
#pragma unroll
                for (int it = 0; it < kIters; ++it) {
                    const int d    = (it * 128 + tid) * 8;
                    const auto emb = common::Bf16Vector<8>::load(emb_base + d);
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const float val = gate * __bfloat162float(emb.word[v]);
                        vals[it][v]     = val;
                        ss              = fmaf(val, val, ss);
                    }
                }
            } else {
                const auto* x_base =
                    static_cast<const __nv_bfloat16*>(F == Form::PostPre ? o.updated : o.residual) +
                    m * (4 * D);
#pragma unroll
                for (int it = 0; it < kIters; ++it) {
                    const int d = (it * 128 + tid) * 8;
                    const uint4 w0 = common::load_ldg<uint4>(x_base + 0 * D + d);
                    const uint4 w1 = common::load_ldg<uint4>(x_base + 1 * D + d);
                    const uint4 w2 = common::load_ldg<uint4>(x_base + 2 * D + d);
                    const uint4 w3 = common::load_ldg<uint4>(x_base + 3 * D + d);
                    const unsigned r0[4]{w0.x, w0.y, w0.z, w0.w};
                    const unsigned r1[4]{w1.x, w1.y, w1.z, w1.w};
                    const unsigned r2[4]{w2.x, w2.y, w2.z, w2.w};
                    const unsigned r3[4]{w3.x, w3.y, w3.z, w3.w};
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f0 = common::bf16x2_bits_to_float2(r0[p]);
                        const float2 f1 = common::bf16x2_bits_to_float2(r1[p]);
                        const float2 f2 = common::bf16x2_bits_to_float2(r2[p]);
                        const float2 f3 = common::bf16x2_bits_to_float2(r3[p]);
                        const float vx  = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
                        const float vy  = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
                        vals[it][2 * p]     = vx;
                        vals[it][2 * p + 1] = vy;
                        ss                  = fmaf(vx, vx, fmaf(vy, vy, ss));
                    }
                }
            }
            ss = common::block_reduce_sum<128>(ss, sh.warp_sums);
            if (tid == 0) { inv_s = rsqrtf(ss / static_cast<float>(D) + o.parameters.branch_epsilon); }
            __syncthreads();
            const float inv = inv_s;
            auto* out_base  = static_cast<__nv_bfloat16*>(o.output) + m * D;
#pragma unroll
            for (int it = 0; it < kIters; ++it) {
                const int d      = (it * 128 + tid) * 8;
                const auto gamma = GammaVector<Gamma, 8>::load(static_cast<const Gamma*>(o.gamma) + d);
                common::Bf16Vector<8> out;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    out.word[v] =
                        __float2bfloat16_rn(scalar_to_f32(gamma.word[v]) * vals[it][v] * inv);
                }
                out.store(out_base + d);
            }
            __syncthreads();
        }
    }
}

} // namespace ninfer::ops::v100::residual::mhc
