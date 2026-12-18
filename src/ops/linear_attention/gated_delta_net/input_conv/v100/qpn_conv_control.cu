#include "ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.h"

#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::gdn_v100 {
namespace {

constexpr int kInputRows     = 2048;
constexpr int kValueRows     = 4096;
constexpr int kChannels      = 8192;
constexpr int kProjectedRows = 12288;
constexpr int kHeads         = 32;
constexpr int kFp8Blocks     = kProjectedRows / 32; // 384
constexpr int kWarps         = 4;                   // 128 threads/CTA -> 5 CTAs/SM
constexpr int kCtrlBlocks    = (2 * kHeads) / kWarps; // 16 -> 384 + 16 = 400 = 80 * 5 CTAs

struct ControlOperands {
    const __nv_bfloat16* a_weights;
    const __nv_bfloat16* b_weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

template <int Tokens, class Publish>
__device__ __forceinline__ void gdn_check_conv_batch(
    const GdnConvEpilogue<Publish>& conv, int b_row, int row, const float* partial_val,
    const float* partial_eb, int lb_tok0, unsigned& fb_tok_mask, bool& need_conv_f64) {
    const int lane     = threadIdx.x & 31;
    std::int32_t valid = conv.valid_columns == nullptr ? Tokens : conv.valid_columns[b_row];
    valid              = valid < 0 ? 0 : (valid > Tokens ? Tokens : valid);
    fb_tok_mask        = 0u;
    need_conv_f64      = false;
    if (valid <= 0) return;

    const std::int64_t sbase = conv.source_offsets[b_row] / 2;
    float s0                 = __bfloat162float(conv.state_read[sbase + row]);
    float s1                 = __bfloat162float(conv.state_read[sbase + kChannels + row]);
    float s2                 = __bfloat162float(conv.state_read[sbase + 2LL * kChannels + row]);
    const float w0           = __bfloat162float(conv.conv_weight[row]);
    const float w1           = __bfloat162float(conv.conv_weight[kChannels + row]);
    const float w2           = __bfloat162float(conv.conv_weight[2LL * kChannels + row]);
    const float w3           = __bfloat162float(conv.conv_weight[3LL * kChannels + row]);
    float es0 = 0.0f, es1 = 0.0f, es2 = 0.0f;

    for (int t = 0; t < valid; ++t) {
        const int idx   = (lb_tok0 + t) * 32 + lane;
        const float pt  = partial_val[idx];
        const float et  = partial_eb[idx];
        const float t0  = w0 * s0;
        const float t1  = w1 * s1;
        const float t2  = w2 * s2;
        const float t3  = w3 * pt;
        const float cv  = ((t0 + t1) + t2) + t3;
        const float yt  = common::silu(cv);
        const float ecv = (fabsf(w0) * es0 + fabsf(w1) * es1 + fabsf(w2) * es2 + fabsf(w3) * et) +
                          (8.0f * 5.9604645e-8f) * (fabsf(t0) + fabsf(t1) + fabsf(t2) + fabsf(t3));
        float ey;
        if (!isfinite(cv) || !isfinite(yt) || !isfinite(ecv)) {
            ey = __uint_as_float(0x7f800000u);
        } else {
            ey = 1.102f * ecv + (4.0f * 1.1920929e-7f) * fabsf(yt);
            if (cv < 0.0f && ecv > 0.0f) {
                const float pad_c = fmaf(1.001f, ecv, (2.0f * 1.1920929e-7f) * fabsf(cv));
                const float c_lo  = cv - pad_c;
                const float c_hi  = cv + pad_c;
                if (isfinite(c_lo) && isfinite(c_hi)) {
                    if (c_hi <= -100.0f && yt == 0.0f) {
                        ey = 0.0f;
                    } else {
                        const float s_lo = common::silu(c_lo);
                        const float s_hi = common::silu(c_hi);
                        if (isfinite(s_lo) && isfinite(s_hi)) {
                            float lo_s = fminf(s_lo, s_hi);
                            float hi_s = fmaxf(s_lo, s_hi);
                            if (c_lo <= -1.270f && c_hi >= -1.285f) lo_s = fminf(lo_s, -0.27846455f);
                            const float s_mag = fmaxf(fabsf(yt), fmaxf(fabsf(lo_s), fabsf(hi_s)));
                            const float int_ey = fmaxf(0.0f, fmaxf(yt - lo_s, hi_s - yt)) +
                                                 (6.0f * 1.1920929e-7f) * s_mag + 2.0e-38f;
                            ey = fminf(ey, int_ey);
                        }
                    }
                }
            }
        }
        if (volta_warp_needs_fb<32>(true, yt, ey)) {
            need_conv_f64 = true;
            const int k0  = t >= 3 ? (t - 3) : 0;
            for (int k = k0; k <= t; ++k) fb_tok_mask |= (1u << k);
        }
        const bool pt_bad = volta_warp_needs_fb<32>(t >= valid - 3, pt, et);
        if (pt_bad) {
            fb_tok_mask |= (1u << t);
        }
        s0  = s1;
        s1  = s2;
        s2  = pt;
        es0 = es1;
        es1 = es2;
        es2 = et;
    }
}

template <int Tokens, class Publish>
__device__ __forceinline__ void gdn_store_conv_f64(VoltaPackedFp8 p_loc,
                                                   const GdnConvEpilogue<Publish>& conv, int b_row,
                                                   int fb_row, int lb_tok0, double* s_scratch) {
    const int lane     = threadIdx.x & 31;
    std::int32_t valid = conv.valid_columns == nullptr ? Tokens : conv.valid_columns[b_row];
    valid              = valid < 0 ? 0 : (valid > Tokens ? Tokens : valid);
    const CausalConvOutputColumn<__nv_bfloat16> destination =
        fb_row < conv.query_rows
            ? CausalConvOutputColumn<__nv_bfloat16>{conv.query + fb_row, conv.query_rows}
        : fb_row < conv.query_rows + conv.key_rows
            ? CausalConvOutputColumn<__nv_bfloat16>{conv.key + fb_row - conv.query_rows,
                                                    conv.key_rows}
            : CausalConvOutputColumn<__nv_bfloat16>{
                  conv.value + fb_row - conv.query_rows - conv.key_rows, conv.value_rows};
    const std::int64_t first = static_cast<std::int64_t>(b_row) * conv.width;
    if (valid <= 0) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) *destination.at(first + t) = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    // s_scratch[0..5] = (s0_hi, s0_lo, s1_hi, s1_lo, s2_hi, s2_lo); s_scratch[6..13] = 8 conv terms.
    // Staging FP64 state in dead SMEM keeps the hot kernel at STACK:0 LOCAL:0.
    if (lane == 0) {
        const std::int64_t sbase = conv.source_offsets[b_row] / 2;
        s_scratch[0] = static_cast<double>(__bfloat162float(conv.state_read[sbase + fb_row]));
        s_scratch[1] = 0.0;
        s_scratch[2] =
            static_cast<double>(__bfloat162float(conv.state_read[sbase + kChannels + fb_row]));
        s_scratch[3] = 0.0;
        s_scratch[4] = static_cast<double>(
            __bfloat162float(conv.state_read[sbase + 2LL * kChannels + fb_row]));
        s_scratch[5] = 0.0;
    }

#pragma unroll 1
    for (int t = 0; t < Tokens; ++t) {
        if (t >= valid) {
            if (lane == 0) *destination.at(first + t) = __float2bfloat16_rn(0.0f);
            continue;
        }
        double p_hi = 0.0, p_lo = 0.0;
        volta_fallback_dot_dd_f64(p_loc, fb_row, lb_tok0 + t, 0.0, p_hi, p_lo);
        if (lane == 0) {
            const double w0 = static_cast<double>(__bfloat162float(conv.conv_weight[fb_row]));
            const double w1 =
                static_cast<double>(__bfloat162float(conv.conv_weight[kChannels + fb_row]));
            const double w2 =
                static_cast<double>(__bfloat162float(conv.conv_weight[2LL * kChannels + fb_row]));
            const double w3 =
                static_cast<double>(__bfloat162float(conv.conv_weight[3LL * kChannels + fb_row]));
            s_scratch[6]  = w0 * s_scratch[0];
            s_scratch[7]  = w0 * s_scratch[1];
            s_scratch[8]  = w1 * s_scratch[2];
            s_scratch[9]  = w1 * s_scratch[3];
            s_scratch[10] = w2 * s_scratch[4];
            s_scratch[11] = w2 * s_scratch[5];
            s_scratch[12] = w3 * p_hi;
            s_scratch[13] = w3 * p_lo;

            double chi   = 0.0;
            double clo   = 0.0;
            unsigned rem = 0xffu;
#pragma unroll 1
            while (rem != 0u) {
                int best    = -1;
                double bmag = -1.0;
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    if ((rem & (1u << k)) == 0u) continue;
                    const double v = s_scratch[6 + k];
                    const double m = fabs(v);
                    if (!isfinite(v) || m > bmag) {
                        best = k;
                        bmag = m;
                        if (!isfinite(v)) break;
                    }
                }
                rem &= ~(1u << best);
                const double v = s_scratch[6 + best];
                if (!isfinite(chi) || !isfinite(v)) {
                    chi += v;
                    clo = 0.0;
                } else if (v != 0.0) {
                    volta_dd_add(chi, clo, v);
                }
            }
            const double cv = chi + clo;
            double silu_d;
            if (!isfinite(cv)) {
                silu_d = isnan(cv) ? cv : (cv > 0.0 ? cv : 0.0);
            } else if (cv >= 0.0) {
                silu_d = cv / (1.0 + exp(-cv));
            } else {
                const double e = exp(cv);
                silu_d         = (cv * e) / (1.0 + e);
            }
            *destination.at(first + t) = common::bf16_rn(static_cast<float>(silu_d));
            conv.publish.publish(t, b_row, fb_row, static_cast<float>(s_scratch[2] + s_scratch[3]),
                                 static_cast<float>(s_scratch[4] + s_scratch[5]),
                                 static_cast<float>(p_hi + p_lo));
            s_scratch[0] = s_scratch[2];
            s_scratch[1] = s_scratch[3];
            s_scratch[2] = s_scratch[4];
            s_scratch[3] = s_scratch[5];
            s_scratch[4] = p_hi;
            s_scratch[5] = p_lo;
        }
    }
}

template <int Tokens, class Publish>
__global__ __launch_bounds__(kWarps * 32, (Tokens <= 4) ? 5 : 4) void
volta_gdn_qpn_conv_control_kernel(VoltaPackedFp8 p, ControlOperands ctrl,
                                  GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    constexpr int kThreads = kWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int batch_row    = int(blockIdx.y);
    const auto* x          = p.x + std::int64_t(batch_row) * Tokens * kInputRows;

    // Extra tail-wave CTAs compute the 64 BF16 GDN control rows concurrently with the FP8
    // input projection, keeping the 384 FP8 CTAs at zero extra register overhead.
    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        float acc[Tokens]{};
        for (int vec = lane; vec < kInputRows / 8; vec += 32) {
            const uint4 wv     = __ldcs(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const float2 wf[4] = {
                common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 xv =
                    __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * kInputRows + vec * 8));
                const float2 xf[4] = {
                    common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                    common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[t] = fmaf(wf[j].x, xf[j].x, acc[t]);
                    acc[t] = fmaf(wf[j].y, xf[j].y, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float sum = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const std::int64_t out_idx =
                    (std::int64_t(batch_row) * Tokens + t) * kHeads + head;
                if (is_b)
                    ctrl.beta[out_idx] = common::sigmoid(sum);
                else
                    ctrl.g[out_idx] =
                        -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
            }
        }
        return;
    }

    __shared__ alignas(8) float partial[kWarps][8 * 32];
    __shared__ float s_xsq[kWarps][8];
    __shared__ float s_wsq[kWarps][32];
    __shared__ std::uint16_t s_max[kWarps][8];
    __shared__ std::uint8_t s_bad[kWarps][8];
    __shared__ std::uint8_t s_tok_under[8];
    __shared__ unsigned s_row_fb_mask[8];
    __shared__ unsigned s_conv_f64_mask;
    __shared__ unsigned s_res_count;
    __shared__ int s_res_idx[32];
    __shared__ float s_res_val[32];
    if (tid < Tokens) {
        s_row_fb_mask[tid] = 0u;
        s_tok_under[tid]   = 0u;
    }
    if (tid == 0) s_conv_f64_mask = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) partial[warp][i * 32 + lane] = 0.0f;

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    constexpr int kChunks        = kInputRows / 16; // 128
    constexpr int kChunksPerWarp = kChunks / kWarps; // 32
    // 2-level FP32 accumulation (flush every 2 chunks = 32 elems, 16 blocks/warp, 4 warps):
    // Higham Lemma 3.3 sequential depth = 32 + 15 + 3 = 50 -> 1.02 * gamma_50 = 3.04e-6 < 3.05e-6.
    constexpr float kErrCoeff = 3.05e-6f;

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[8]{};
        float tok_xsq_64 = 0.0f;
        float w_sq       = 0.0f;
        unsigned tok_bad = 0u;
        unsigned tok_max = 0u;

        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 wf = __half22float2(b[i]);
                    w_sq            = fmaf(wf.x, wf.x, fmaf(wf.y, wf.y, w_sq));
                }
                const auto* bv = reinterpret_cast<const unsigned*>(b);
                uint4 raw[2]{};
                if (r < Tokens) {
                    const auto* source = x + std::int64_t(r) * kInputRows + (cb + u) * 16;
                    raw[0]             = volta_bf16_u4_to_fp16_u4_scaled64_l2(
                        __ldg(reinterpret_cast<const uint4*>(source)), tok_bad, tok_max,
                        tok_xsq_64);
                    raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_l2(
                        __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_bad, tok_max,
                        tok_xsq_64);
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
                }
                if ((u & 1) == 1) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                        const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                        partial[warp][token * 32 + volta_qpn_partial_col(token, qp * 8 + col)] +=
                            c[i];
                        c[i] = 0.0f;
                    }
                }
            }
            cp += kBatch * 32;
        }
        if (__builtin_expect(__any_sync(0xffffffffu, weight_nan != 0u), false)) {
            volta_qpn_propagate_fp8_nan_1(weight_nan, lane, qp, c);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                partial[warp][token * 32 + volta_qpn_partial_col(token, qp * 8 + col)] += c[i];
            }
        }

        s_wsq[warp][qp * 8 + r] = w_sq;
        if (qp == 0) {
            s_bad[warp][r] = (tok_bad & 0x80008000u) != 0u ? 1u : 0u;
            s_max[warp][r] = static_cast<std::uint16_t>(tok_max);
            s_xsq[warp][r] = tok_xsq_64;
        }
        __syncthreads();

        const bool is_qkv = int(blockIdx.x) * 32 < kChannels;
        for (int e = tid; e < Tokens * 32; e += kThreads) {
            const int ltok = e >> 5;
            const int lrow = e & 31;
            const int pe   = ltok * 32 + volta_qpn_partial_col(ltok, lrow);
            float value    = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += partial[w][pe];
            __syncwarp();
            const float x_sq_tot =
                (s_xsq[0][ltok] + s_xsq[1][ltok]) + (s_xsq[2][ltok] + s_xsq[3][ltok]);
            const float w_sq_tot =
                (s_wsq[0][lrow] + s_wsq[1][lrow]) + (s_wsq[2][lrow] + s_wsq[3][lrow]);
            const unsigned any_under =
                s_bad[0][ltok] | s_bad[1][ltok] | s_bad[2][ltok] | s_bad[3][ltok];
            const unsigned mx =
                max(max(unsigned(s_max[0][ltok]), unsigned(s_max[1][ltok])),
                    max(unsigned(s_max[2][ltok]), unsigned(s_max[3][ltok])));
            const int row      = int(blockIdx.x) * 32 + lrow;
            const float wf     = volta_weight_factor(p, row);
            const float val    = volta_apply_scales_safe(value, 4.0f, wf);
            const float wf_abs = fabsf(wf);
            const bool ok_mx   = mx < 0x4480u;
            const float xw_l2  = sqrtf(x_sq_tot) * sqrtf(w_sq_tot);
            const bool l2_bad  = !isfinite(xw_l2) ||
                                 (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
            const float eb_exact =
                (!ok_mx || l2_bad)
                    ? __uint_as_float(0x7f800000u)
                    : (kErrCoeff * (4.0f * xw_l2 * wf_abs) + (2.0f * 5.9604645e-8f) * fabsf(val));
            if (__builtin_expect(lrow == 0 && ok_mx && any_under != 0u, false)) {
                s_tok_under[ltok] = 1u;
                thread_fb         = true;
            }
            if (!ok_mx) {
                atomicOr(&s_row_fb_mask[ltok], 1u << lrow);
                thread_fb = true;
            } else if (!is_qkv) {
                const bool bad = volta_warp_needs_fb<32>(true, val, eb_exact);
                if (__builtin_expect(bad, false)) {
                    atomicOr(&s_row_fb_mask[ltok], 1u << lrow);
                    thread_fb = true;
                }
            }
            partial[0][e] = val;
            partial[1][e] = eb_exact;
        }
        if (is_qkv) {
            __syncthreads();
            if (warp == 0) {
                unsigned fb_tok_mask = 0u;
                bool need_cf64       = false;
                gdn_check_conv_batch<Tokens>(conv, batch_row, int(blockIdx.x) * 32 + lane,
                                             partial[0], partial[1], 0, fb_tok_mask, need_cf64);
                if (__builtin_expect(need_cf64, false)) {
                    atomicOr(&s_conv_f64_mask, 1u << lane);
                    thread_fb = true;
                }
                if (__builtin_expect(fb_tok_mask != 0u, false)) {
                    for (int t = 0; t < Tokens; ++t) {
                        if ((fb_tok_mask & (1u << t)) != 0u)
                            atomicOr(&s_row_fb_mask[t], 1u << lane);
                    }
                    thread_fb = true;
                }
            }
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        const bool is_qkv  = int(blockIdx.x) * 32 < kChannels;
        unsigned any_under = 0u;
        for (int ltok = 0; ltok < Tokens; ++ltok) {
            if (s_tok_under[ltok] == 0u) continue;
            any_under = 1u;
            if (tid == 0) s_res_count = 0u;
            __syncthreads();
            const auto* xt = x + std::int64_t(ltok) * kInputRows;
            for (int k = tid; k < kInputRows; k += kThreads) {
                const float orig = __bfloat162float(xt[k]);
                const float repr = __half2float(__float2half_rn(orig * 64.0f)) * (1.0f / 64.0f);
                const float corr = orig - repr;
                if (corr != 0.0f) {
                    const unsigned slot = atomicAdd(&s_res_count, 1u);
                    if (slot < 32u) {
                        s_res_idx[slot] = k;
                        s_res_val[slot] = corr;
                    }
                }
            }
            __syncthreads();
            const unsigned rc = s_res_count;
            if (rc > 32u) {
                if (tid < 32) {
                    s_row_fb_mask[ltok]          = 0xffffffffu;
                    partial[1][ltok * 32 + tid]  = __uint_as_float(0x7f800000u);
                }
            } else if (rc > 0u && tid < 32) {
                if ((s_row_fb_mask[ltok] & (1u << tid)) == 0u) {
                    const int row    = int(blockIdx.x) * 32 + tid;
                    double delta     = 0.0;
                    double abs_delta = 0.0;
                    for (unsigned ri = 0; ri < rc; ++ri) {
                        const double prod = static_cast<double>(s_res_val[ri]) *
                                            static_cast<double>(volta_weight(p, row, s_res_idx[ri]));
                        delta += prod;
                        abs_delta += fabs(prod);
                    }
                    const double wf   = static_cast<double>(volta_weight_factor(p, row));
                    const float old_v = partial[0][ltok * 32 + tid];
                    const float nv    = static_cast<float>(static_cast<double>(old_v) + delta * wf);
                    if (!isfinite(nv) || !isfinite(abs_delta) || !isfinite(wf)) {
                        atomicOr(&s_row_fb_mask[ltok], 1u << tid);
                        partial[1][ltok * 32 + tid] = __uint_as_float(0x7f800000u);
                    } else {
                        partial[0][ltok * 32 + tid] = nv;
                        partial[1][ltok * 32 + tid] +=
                            static_cast<float>(1.0e-12 * abs_delta * fabs(wf)) +
                            (2.0f * 5.9604645e-8f) * (fabsf(old_v) + fabsf(nv));
                    }
                }
            }
            __syncthreads();
        }
        if (any_under != 0u) {
            if (is_qkv) {
                if (warp == 0) {
                    unsigned fb_tok_mask = 0u;
                    bool need_cf64       = false;
                    gdn_check_conv_batch<Tokens>(conv, batch_row, int(blockIdx.x) * 32 + lane,
                                                 partial[0], partial[1], 0, fb_tok_mask, need_cf64);
                    if (need_cf64) atomicOr(&s_conv_f64_mask, 1u << lane);
                    if (fb_tok_mask != 0u) {
                        for (int t = 0; t < Tokens; ++t) {
                            if ((fb_tok_mask & (1u << t)) != 0u)
                                atomicOr(&s_row_fb_mask[t], 1u << lane);
                        }
                    }
                }
            } else {
                for (int ltok = warp; ltok < Tokens; ltok += kWarps) {
                    if (s_tok_under[ltok] == 0u) continue;
                    const bool already = (s_row_fb_mask[ltok] & (1u << lane)) != 0u;
                    if (volta_warp_needs_fb<32>(!already, partial[0][ltok * 32 + lane],
                                                partial[1][ltok * 32 + lane])) {
                        atomicOr(&s_row_fb_mask[ltok], 1u << lane);
                    }
                }
            }
            __syncthreads();
        }
        VoltaPackedFp8 p_loc = p;
        p_loc.x              = x;
        for (int e = warp; e < Tokens * 32; e += kWarps) {
            const int ltok = e >> 5;
            const int lrow = e & 31;
            if ((s_row_fb_mask[ltok] & (1u << lrow)) == 0u) continue;
            if (is_qkv && (s_conv_f64_mask & (1u << lrow)) != 0u) continue;
            const int row     = int(blockIdx.x) * 32 + lrow;
            const float exact = volta_fallback_dot_f64(p_loc, row, ltok);
            if (lane == 0) partial[0][e] = exact;
        }
        __syncthreads();
    }

    if (warp == 0) {
        const int row = int(blockIdx.x) * 32 + lane;
        if (row < kChannels) {
            const unsigned cf64 = s_conv_f64_mask;
            if ((cf64 & (1u << lane)) == 0u) {
                float vals[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][t * 32 + lane];
                conv.batch_row = batch_row;
                conv.store<Tokens>(row, vals);
            }
            if (__builtin_expect(cf64 != 0u, false)) {
                VoltaPackedFp8 p_loc = p;
                p_loc.x              = x;
                double* s_scratch    = reinterpret_cast<double*>(partial[2]);
                unsigned m           = cf64;
                while (m != 0u) {
                    const int fb_lane = __ffs(m) - 1;
                    m &= m - 1u;
                    gdn_store_conv_f64<Tokens>(p_loc, conv, batch_row,
                                               int(blockIdx.x) * 32 + fb_lane, 0, s_scratch);
                }
            }
        } else {
            const int z_row = row - kChannels;
            auto* z_dst     = z_base + std::int64_t(batch_row) * Tokens * kValueRows + z_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                z_dst[std::int64_t(t) * kValueRows] =
                    __float2bfloat16_rn(partial[0][t * 32 + lane]);
        }
    }
}

template <int Tokens, int Tiles, class Publish>
__global__ __launch_bounds__(kWarps * 32, (Tiles == 1 && Tokens == 1) ? 5 : 4) void
volta_gdn_qpn_conv_control_batched_kernel(VoltaPackedFp8 p, ControlOperands ctrl,
                                          GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base,
                                          int batch_rows) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    static_assert(Tiles == 1 || Tiles == 2 || Tiles == 4);
    constexpr int kThreads    = kWarps * 32;
    constexpr int kSlotTokens = Tiles * 8;
    constexpr int kBatchChunk = kSlotTokens / Tokens;
    static_assert(kBatchChunk >= 2);

    const int tid           = int(threadIdx.x);
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int b0            = int(blockIdx.y) * kBatchChunk;
    const int local_batches = min(kBatchChunk, batch_rows - b0);
    if (local_batches <= 0) return;
    const int local_tokens = local_batches * Tokens;
    const auto* x_base     = p.x + std::int64_t(b0) * Tokens * kInputRows;

    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        for (int lb = 0; lb < local_batches; ++lb) {
            const int b_row = b0 + lb;
            const auto* xb  = x_base + std::int64_t(lb) * Tokens * kInputRows;
            float acc[Tokens]{};
            for (int vec = lane; vec < kInputRows / 8; vec += 32) {
                const uint4 wv     = __ldg(reinterpret_cast<const uint4*>(wrow + vec * 8));
                const float2 wf[4] = {
                    common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                    common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const uint4 xv = __ldg(
                        reinterpret_cast<const uint4*>(xb + std::int64_t(t) * kInputRows + vec * 8));
                    const float2 xf[4] = {
                        common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                        common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[t] = fmaf(wf[j].x, xf[j].x, acc[t]);
                        acc[t] = fmaf(wf[j].y, xf[j].y, acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float sum = common::warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    const std::int64_t out_idx =
                        (std::int64_t(b_row) * Tokens + t) * kHeads + head;
                    if (is_b)
                        ctrl.beta[out_idx] = common::sigmoid(sum);
                    else
                        ctrl.g[out_idx] =
                            -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
                }
            }
        }
        return;
    }

    __shared__ alignas(8) float partial[kWarps][kSlotTokens * 32];
    __shared__ float s_xsq[kWarps][kSlotTokens];
    __shared__ float s_wsq[kWarps][32];
    __shared__ std::uint16_t s_max[kWarps][kSlotTokens];
    __shared__ std::uint8_t s_bad[kWarps][kSlotTokens];
    __shared__ std::uint8_t s_tok_under[kSlotTokens];
    __shared__ unsigned s_row_fb_mask[kSlotTokens];
    __shared__ unsigned s_conv_f64_mask[kBatchChunk];
    __shared__ unsigned s_res_count;
    __shared__ int s_res_idx[32];
    __shared__ float s_res_val[32];
    if (tid < local_tokens) {
        s_row_fb_mask[tid] = 0u;
        s_tok_under[tid]   = 0u;
    }
    if (tid < local_batches) s_conv_f64_mask[tid] = 0u;
#pragma unroll
    for (int i = 0; i < kSlotTokens; ++i) partial[warp][i * 32 + lane] = 0.0f;

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    constexpr int kChunks        = kInputRows / 16; // 128
    constexpr int kChunksPerWarp = kChunks / kWarps; // 32
    constexpr float kErrCoeff    = 3.05e-6f;

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[Tiles][8]{};
        float tok_xsq_64[Tiles]{};
        float w_sq = 0.0f;
        unsigned tok_bad[Tiles]{};
        unsigned tok_max[Tiles]{};

        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = (Tiles == 4) ? 2 : 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 wf = __half22float2(b[i]);
                    w_sq            = fmaf(wf.x, wf.x, fmaf(wf.y, wf.y, w_sq));
                }
                const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti) {
                    const int ltok = ti * 8 + r;
                    uint4 raw[2]{};
                    if (ltok < local_tokens) {
                        const auto* source = x_base + std::int64_t(ltok) * kInputRows + (cb + u) * 16;
                        raw[0]             = volta_bf16_u4_to_fp16_u4_scaled64_l2(
                            __ldg(reinterpret_cast<const uint4*>(source)), tok_bad[ti],
                            tok_max[ti], tok_xsq_64[ti]);
                        raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_l2(
                            __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_bad[ti],
                            tok_max[ti], tok_xsq_64[ti]);
                    }
                    const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        volta_qpn_mma(c[ti], av[j], av[j + 1], bv[j], bv[j + 1]);
                    }
                }
                if ((u & 1) == 1) {
#pragma unroll
                    for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                            const int ltok  = ti * 8 + token;
                            partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] +=
                                c[ti][i];
                            c[ti][i] = 0.0f;
                        }
                    }
                }
            }
            cp += kBatch * 32;
        }
        if (__builtin_expect(__any_sync(0xffffffffu, weight_nan != 0u), false)) {
            volta_qpn_propagate_fp8_nan<Tiles>(weight_nan, lane, qp, c);
#pragma unroll
            for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int ltok  = ti * 8 + token;
                    partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] +=
                        c[ti][i];
                }
            }
        }

        s_wsq[warp][qp * 8 + r] = w_sq;
#pragma unroll
        for (int ti = 0; ti < Tiles; ++ti) {
            if (qp == 0) {
                s_bad[warp][ti * 8 + r] = (tok_bad[ti] & 0x80008000u) != 0u ? 1u : 0u;
                s_max[warp][ti * 8 + r] = static_cast<std::uint16_t>(tok_max[ti]);
                s_xsq[warp][ti * 8 + r] = tok_xsq_64[ti];
            }
        }
        __syncthreads();

        const bool is_qkv = int(blockIdx.x) * 32 < kChannels;
        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            const int ltok = e >> 5;
            const int lrow = e & 31;
            const int pe   = ltok * 32 + volta_qpn_partial_col(ltok, lrow);
            float value    = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += partial[w][pe];
            __syncwarp();
            const float x_sq_tot =
                (s_xsq[0][ltok] + s_xsq[1][ltok]) + (s_xsq[2][ltok] + s_xsq[3][ltok]);
            const float w_sq_tot =
                (s_wsq[0][lrow] + s_wsq[1][lrow]) + (s_wsq[2][lrow] + s_wsq[3][lrow]);
            const unsigned any_under =
                s_bad[0][ltok] | s_bad[1][ltok] | s_bad[2][ltok] | s_bad[3][ltok];
            const unsigned mx =
                max(max(unsigned(s_max[0][ltok]), unsigned(s_max[1][ltok])),
                    max(unsigned(s_max[2][ltok]), unsigned(s_max[3][ltok])));
            const int row      = int(blockIdx.x) * 32 + lrow;
            const float wf     = volta_weight_factor(p, row);
            const float val    = volta_apply_scales_safe(value, 4.0f, wf);
            const float wf_abs = fabsf(wf);
            const bool ok_mx   = mx < 0x4480u;
            const float xw_l2  = sqrtf(x_sq_tot) * sqrtf(w_sq_tot);
            const bool l2_bad  = !isfinite(xw_l2) ||
                                 (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
            const float eb_exact =
                (!ok_mx || l2_bad)
                    ? __uint_as_float(0x7f800000u)
                    : (kErrCoeff * (4.0f * xw_l2 * wf_abs) + (2.0f * 5.9604645e-8f) * fabsf(val));
            if (__builtin_expect(lrow == 0 && ok_mx && any_under != 0u, false)) {
                s_tok_under[ltok] = 1u;
                thread_fb         = true;
            }
            if (!ok_mx) {
                atomicOr(&s_row_fb_mask[ltok], 1u << lrow);
                thread_fb = true;
            } else if (!is_qkv) {
                const bool bad = volta_warp_needs_fb<32>(true, val, eb_exact);
                if (__builtin_expect(bad, false)) {
                    atomicOr(&s_row_fb_mask[ltok], 1u << lrow);
                    thread_fb = true;
                }
            }
            partial[0][e] = val;
            partial[1][e] = eb_exact;
        }
        if (is_qkv) {
            __syncthreads();
            for (int lb = warp; lb < local_batches; lb += kWarps) {
                unsigned fb_tok_mask = 0u;
                bool need_cf64       = false;
                gdn_check_conv_batch<Tokens>(conv, b0 + lb, int(blockIdx.x) * 32 + lane,
                                             partial[0], partial[1], lb * Tokens, fb_tok_mask,
                                             need_cf64);
                if (__builtin_expect(need_cf64, false)) {
                    atomicOr(&s_conv_f64_mask[lb], 1u << lane);
                    thread_fb = true;
                }
                if (__builtin_expect(fb_tok_mask != 0u, false)) {
                    for (int t = 0; t < Tokens; ++t) {
                        if ((fb_tok_mask & (1u << t)) != 0u)
                            atomicOr(&s_row_fb_mask[lb * Tokens + t], 1u << lane);
                    }
                    thread_fb = true;
                }
            }
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        const bool is_qkv  = int(blockIdx.x) * 32 < kChannels;
        unsigned any_under = 0u;
        for (int ltok = 0; ltok < local_tokens; ++ltok) {
            if (s_tok_under[ltok] == 0u) continue;
            any_under = 1u;
            if (tid == 0) s_res_count = 0u;
            __syncthreads();
            const auto* xt = x_base + std::int64_t(ltok) * kInputRows;
            for (int k = tid; k < kInputRows; k += kThreads) {
                const float orig = __bfloat162float(xt[k]);
                const float repr = __half2float(__float2half_rn(orig * 64.0f)) * (1.0f / 64.0f);
                const float corr = orig - repr;
                if (corr != 0.0f) {
                    const unsigned slot = atomicAdd(&s_res_count, 1u);
                    if (slot < 32u) {
                        s_res_idx[slot] = k;
                        s_res_val[slot] = corr;
                    }
                }
            }
            __syncthreads();
            const unsigned rc = s_res_count;
            if (rc > 32u) {
                if (tid < 32) {
                    s_row_fb_mask[ltok]         = 0xffffffffu;
                    partial[1][ltok * 32 + tid] = __uint_as_float(0x7f800000u);
                }
            } else if (rc > 0u && tid < 32) {
                if ((s_row_fb_mask[ltok] & (1u << tid)) == 0u) {
                    const int row    = int(blockIdx.x) * 32 + tid;
                    double delta     = 0.0;
                    double abs_delta = 0.0;
                    for (unsigned ri = 0; ri < rc; ++ri) {
                        const double prod = static_cast<double>(s_res_val[ri]) *
                                            static_cast<double>(volta_weight(p, row, s_res_idx[ri]));
                        delta += prod;
                        abs_delta += fabs(prod);
                    }
                    const double wf   = static_cast<double>(volta_weight_factor(p, row));
                    const float old_v = partial[0][ltok * 32 + tid];
                    const float nv    = static_cast<float>(static_cast<double>(old_v) + delta * wf);
                    if (!isfinite(nv) || !isfinite(abs_delta) || !isfinite(wf)) {
                        atomicOr(&s_row_fb_mask[ltok], 1u << tid);
                        partial[1][ltok * 32 + tid] = __uint_as_float(0x7f800000u);
                    } else {
                        partial[0][ltok * 32 + tid] = nv;
                        partial[1][ltok * 32 + tid] +=
                            static_cast<float>(1.0e-12 * abs_delta * fabs(wf)) +
                            (2.0f * 5.9604645e-8f) * (fabsf(old_v) + fabsf(nv));
                    }
                }
            }
            __syncthreads();
        }
        if (any_under != 0u) {
            if (is_qkv) {
                for (int lb = warp; lb < local_batches; lb += kWarps) {
                    unsigned any_b = 0u;
                    for (int t = 0; t < Tokens; ++t) any_b |= s_tok_under[lb * Tokens + t];
                    if (any_b == 0u) continue;
                    unsigned fb_tok_mask = 0u;
                    bool need_cf64       = false;
                    gdn_check_conv_batch<Tokens>(conv, b0 + lb, int(blockIdx.x) * 32 + lane,
                                                 partial[0], partial[1], lb * Tokens, fb_tok_mask,
                                                 need_cf64);
                    if (need_cf64) atomicOr(&s_conv_f64_mask[lb], 1u << lane);
                    if (fb_tok_mask != 0u) {
                        for (int t = 0; t < Tokens; ++t) {
                            if ((fb_tok_mask & (1u << t)) != 0u)
                                atomicOr(&s_row_fb_mask[lb * Tokens + t], 1u << lane);
                        }
                    }
                }
            } else {
                for (int ltok = warp; ltok < local_tokens; ltok += kWarps) {
                    if (s_tok_under[ltok] == 0u) continue;
                    const bool already = (s_row_fb_mask[ltok] & (1u << lane)) != 0u;
                    if (volta_warp_needs_fb<32>(!already, partial[0][ltok * 32 + lane],
                                                partial[1][ltok * 32 + lane])) {
                        atomicOr(&s_row_fb_mask[ltok], 1u << lane);
                    }
                }
            }
            __syncthreads();
        }
        VoltaPackedFp8 p_loc = p;
        p_loc.x              = x_base;
        for (int e = warp; e < local_tokens * 32; e += kWarps) {
            const int ltok = e >> 5;
            const int lrow = e & 31;
            if ((s_row_fb_mask[ltok] & (1u << lrow)) == 0u) continue;
            if (is_qkv && (s_conv_f64_mask[ltok / Tokens] & (1u << lrow)) != 0u) continue;
            const int row     = int(blockIdx.x) * 32 + lrow;
            const float exact = volta_fallback_dot_f64(p_loc, row, ltok);
            if (lane == 0) partial[0][e] = exact;
        }
        __syncthreads();
    }

    unsigned any_cf64 = 0u;
    for (int lb = warp; lb < local_batches; lb += kWarps) {
        const int b_row = b0 + lb;
        const int row   = int(blockIdx.x) * 32 + lane;
        if (row < kChannels) {
            const unsigned cf64 = s_conv_f64_mask[lb];
            any_cf64 |= cf64;
            if ((cf64 & (1u << lane)) == 0u) {
                float vals[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][(lb * Tokens + t) * 32 + lane];
                auto c_ep      = conv;
                c_ep.batch_row = b_row;
                c_ep.store<Tokens>(row, vals);
            }
        } else {
            const int z_row = row - kChannels;
            auto* z_dst     = z_base + std::int64_t(b_row) * Tokens * kValueRows + z_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                z_dst[std::int64_t(t) * kValueRows] =
                    __float2bfloat16_rn(partial[0][(lb * Tokens + t) * 32 + lane]);
        }
    }
    if (__builtin_expect(any_cf64 != 0u, false)) {
        VoltaPackedFp8 p_loc = p;
        p_loc.x              = x_base;
        double* s_scratch    = reinterpret_cast<double*>(partial[2]) + warp * 16;
        for (int lb = warp; lb < local_batches; lb += kWarps) {
            unsigned m = s_conv_f64_mask[lb];
            while (m != 0u) {
                const int fb_lane = __ffs(m) - 1;
                m &= m - 1u;
                gdn_store_conv_f64<Tokens>(p_loc, conv, b0 + lb, int(blockIdx.x) * 32 + fb_lane,
                                           lb * Tokens, s_scratch);
            }
        }
    }
}

template <int Tokens, int Tiles, class Publish>
void ensure_batched_smem_carveout(cudaStream_t stream) {
    if constexpr (Tiles < 4) {
        (void)stream;
        return;
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
        static std::atomic<std::uint64_t> configured_mask{0u};
        const std::uint64_t bit = std::uint64_t(1) << dev;
        if ((configured_mask.load(std::memory_order_acquire) & bit) != 0u) return;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
            status != cudaStreamCaptureStatusNone) {
            return;
        }
        if (cudaFuncSetAttribute(volta_gdn_qpn_conv_control_batched_kernel<Tokens, Tiles, Publish>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
            configured_mask.fetch_or(bit, std::memory_order_release);
        }
    }
}

template <int Tokens, class Publish>
void launch_typed(const Tensor& x, const Weight& input_weight, const Tensor& conv_weight,
                  ConstStateFieldView source, const Tensor& valid, GdnConvOutputs out,
                  const ControlOperands& ctrl, Publish publish, int batch_rows,
                  cudaStream_t stream) {
    VoltaPackedFp8 p{fp8_a16_operands(x.view({kInputRows, Tokens * batch_rows}), input_weight)};
    auto conv_out = make_gdn_conv_output<GdnConvGeometry<kValueRows>, Tokens>(
        conv_weight, source, valid, out.query, out.key, out.value, out.z, publish);
    if (batch_rows == 1) {
        const dim3 grid(kFp8Blocks + kCtrlBlocks, 1u);
        volta_gdn_qpn_conv_control_kernel<Tokens, Publish>
            <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv_out.conv, conv_out.z);
    } else {
        const int total_tokens = batch_rows * Tokens;
        const auto launch_batched = [&]<int Tiles>() {
            constexpr int kBatchChunk = (Tiles * 8) / Tokens;
            ensure_batched_smem_carveout<Tokens, Tiles, Publish>(stream);
            const dim3 grid(kFp8Blocks + kCtrlBlocks,
                            static_cast<unsigned>((batch_rows + kBatchChunk - 1) / kBatchChunk));
            volta_gdn_qpn_conv_control_batched_kernel<Tokens, Tiles, Publish>
                <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv_out.conv, conv_out.z, batch_rows);
        };
        if constexpr (Tokens <= 4) {
            if (total_tokens <= 8) {
                launch_batched.template operator()<1>();
            } else if (total_tokens <= 16) {
                launch_batched.template operator()<2>();
            } else {
                launch_batched.template operator()<4>();
            }
        } else {
            if (total_tokens <= 16) {
                launch_batched.template operator()<2>();
            } else {
                launch_batched.template operator()<4>();
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_qpn_conv_control(const Tensor& x, const Weight& input_weight, const Tensor& conv,
                             ConstStateFieldView source, GdnConvDestination destination,
                             const Tensor& valid, GdnConvOutputs out,
                             const gdn_control::Weights& control_weights, GdnConvControl control,
                             gdn_input::Batch batch, cudaStream_t stream) {
    const auto* a_w = static_cast<const __nv_bfloat16*>(control_weights.first->qdata);
    const auto* b_w = control_weights.second
                          ? static_cast<const __nv_bfloat16*>(control_weights.second->qdata)
                          : (a_w + std::int64_t(kHeads) * kInputRows);
    const ControlOperands ctrl{a_w,
                               b_w,
                               static_cast<const float*>(control.a_log.data),
                               static_cast<const float*>(control.dt_bias.data),
                               static_cast<float*>(control.out.g.data),
                               static_cast<float*>(control.out.beta.data)};

    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const gdn_input::HistoryDestination dst{
            state->records.storage.data,
            static_cast<const std::int64_t*>(state->records.byte_offsets.data), nullptr,
            state->field.tensor.region.offset, 0};
        launch_typed<1>(x, input_weight, conv, source, valid, out, ctrl,
                        make_snapshot_history_publish(dst, kChannels), batch.rows, stream);
        return;
    }

    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, batch.tokens};
    const auto dispatch = [&]<int T>() {
        launch_typed<T>(x, input_weight, conv, source, valid, out, ctrl, publish, batch.rows,
                        stream);
    };
    switch (batch.tokens) {
    case 2:
        return dispatch.template operator()<2>();
    case 3:
        return dispatch.template operator()<3>();
    case 4:
        return dispatch.template operator()<4>();
    case 5:
        return dispatch.template operator()<5>();
    case 6:
        return dispatch.template operator()<6>();
    case 7:
        return dispatch.template operator()<7>();
    case 8:
        return dispatch.template operator()<8>();
    default:
        throw std::logic_error("volta_gdn_qpn_conv_control: unsupported token count");
    }
}

} // namespace ninfer::ops::detail::gdn_v100
