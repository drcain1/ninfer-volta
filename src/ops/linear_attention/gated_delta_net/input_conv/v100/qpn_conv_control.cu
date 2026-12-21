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
__device__ __forceinline__ bool gdn_check_conv_batch(
    const GdnConvEpilogue<Publish>& conv, int b_row, int row, const float* partial_val,
    float* partial_eb, int lb_tok0, unsigned& fb_tok_mask, bool& need_conv_f64) {
    const int lane     = threadIdx.x & 31;
    std::int32_t valid = conv.valid_columns == nullptr ? Tokens : conv.valid_columns[b_row];
    valid              = valid < 0 ? 0 : (valid > Tokens ? Tokens : valid);
    fb_tok_mask        = 0u;
    need_conv_f64      = false;
    const CausalConvOutputColumn<__nv_bfloat16> destination =
        row < conv.query_rows
            ? CausalConvOutputColumn<__nv_bfloat16>{conv.query + row, conv.query_rows}
        : row < conv.query_rows + conv.key_rows
            ? CausalConvOutputColumn<__nv_bfloat16>{conv.key + row - conv.query_rows, conv.key_rows}
            : CausalConvOutputColumn<__nv_bfloat16>{
                  conv.value + row - conv.query_rows - conv.key_rows, conv.value_rows};
    const std::int64_t first = static_cast<std::int64_t>(b_row) * conv.width;
    if (valid <= 0) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) *destination.at(first + t) = __float2bfloat16_rn(0.0f);
        return true;
    }

    const std::int64_t sbase = conv.source_offsets[b_row] / 2;
    float s0                 = __bfloat162float(conv.state_read[sbase + row]);
    float s1                 = __bfloat162float(conv.state_read[sbase + kChannels + row]);
    float s2                 = __bfloat162float(conv.state_read[sbase + 2LL * kChannels + row]);
    const float init_s1      = s1;
    const float init_s2      = s2;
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
        // partial_eb[idx] is dead once et is read; stash yt in place for zero-reload fast store.
        partial_eb[idx] = yt;
        const float ecv = (fabsf(w0) * es0 + fabsf(w1) * es1 + fabsf(w2) * es2 + fabsf(w3) * et) +
                          (8.0f * 5.9604645e-8f) * (fabsf(t0) + fabsf(t1) + fabsf(t2) + fabsf(t3));
        float ey;
        if (!isfinite(cv) || !isfinite(yt) || !isfinite(ecv)) {
            ey = __uint_as_float(0x7f800000u);
        } else if (__builtin_expect(cv <= -87.0f || (cv < 0.0f && (cv - 1.002f * ecv) <= -87.0f),
                                    false)) {
            const float pad_c = fmaf(1.001f, ecv, (2.0f * 1.1920929e-7f) * fabsf(cv));
            const float c_hi  = cv + pad_c;
            ey = (yt == 0.0f && isfinite(c_hi) && c_hi <= -100.0f) ? 0.0f
                                                                   : __uint_as_float(0x7f800000u);
        } else {
            ey = 1.102f * ecv + (4.0f * 1.1920929e-7f) * fabsf(yt);
            // Skip redundant 2x silu() interval tightening when ey is already <= 0.01% of |yt|
            // (provably far below both the 0.0026 gross and 0.0039 BF16-ulp thresholds).
            if (__builtin_expect(cv < 0.0f && ecv > 0.0f && ey > 1.0e-4f * fabsf(yt), false)) {
                const float pad_c = fmaf(1.001f, ecv, (2.0f * 1.1920929e-7f) * fabsf(cv));
                const float c_lo  = cv - pad_c;
                const float c_hi  = cv + pad_c;
                if (isfinite(c_lo) && isfinite(c_hi)) {
                    const float s_lo = common::silu(c_lo);
                    const float s_hi = common::silu(c_hi);
                    if (isfinite(s_lo) && isfinite(s_hi)) {
                        float lo_s = fminf(s_lo, s_hi);
                        float hi_s = fmaxf(s_lo, s_hi);
                        if (c_lo <= -1.270f && c_hi >= -1.285f) lo_s = fminf(lo_s, -0.27846455f);
                        const float s_mag  = fmaxf(fabsf(yt), fmaxf(fabsf(lo_s), fabsf(hi_s)));
                        const float int_ey = fmaxf(0.0f, fmaxf(yt - lo_s, hi_s - yt)) +
                                             (6.0f * 1.1920929e-7f) * s_mag + 2.0e-38f;
                        ey = fminf(ey, int_ey);
                    }
                }
            }
        }
        if (volta_warp_needs_fb<32>(true, yt, ey)) {
            need_conv_f64 = true;
            const int k0  = t >= 3 ? (t - 3) : 0;
            for (int k = k0; k <= t; ++k) fb_tok_mask |= (1u << k);
        }
        bool check_pt = false;
        if constexpr (std::is_same_v<Publish, RecordColumnPublish>) {
            check_pt = true;
        } else if constexpr (std::is_same_v<Publish, SnapshotHistoryPublish>) {
            check_pt = (conv.publish.byte_offsets == nullptr) || (t >= valid - 3);
        }
        const bool pt_bad = volta_warp_needs_fb<32>(check_pt, pt, et);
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

    if (__builtin_expect(!need_conv_f64 && fb_tok_mask == 0u, true)) {
        float ps1 = init_s1;
        float ps2 = init_s2;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            if (t >= valid) {
                *destination.at(first + t) = __float2bfloat16_rn(0.0f);
                continue;
            }
            const int idx              = (lb_tok0 + t) * 32 + lane;
            const float pt             = partial_val[idx];
            *destination.at(first + t) = common::bf16_rn(partial_eb[idx]);
            conv.publish.publish(t, b_row, row, ps1, ps2, pt);
            ps1 = ps2;
            ps2 = pt;
        }
        return true;
    }
    return false;
}

__device__ __forceinline__ int gdn_conv_bin26(double p) {
    const int exp_u =
        int((static_cast<unsigned long long>(__double_as_longlong(p)) >> 52) & 0x7ffULL) - 1023;
    const int bin = (exp_u + 416) / 26;
    return bin < 0 ? 0 : (bin > 31 ? 31 : bin);
}

__device__ __forceinline__ void gdn_warp_dd_sum(double& hi, double& lo) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int h_lo = __shfl_xor_sync(0xffffffffu, __double2loint(hi), d);
        const int h_hi = __shfl_xor_sync(0xffffffffu, __double2hiint(hi), d);
        const int l_lo = __shfl_xor_sync(0xffffffffu, __double2loint(lo), d);
        const int l_hi = __shfl_xor_sync(0xffffffffu, __double2hiint(lo), d);
        volta_dd_add(hi, lo, __hiloint2double(h_hi, h_lo));
        volta_dd_add(hi, lo, __hiloint2double(l_hi, l_lo));
    }
}

// Cold-path exact 32-bin double-double BF16*BF16 + extra_add (+ optional extra_add2) dot over
// kInputRows=2048 for GDN control (supports folding both dt_bias and a_log into unified bins).
__device__ __forceinline__ double gdn_exact_bf16_dot_f64(const __nv_bfloat16* __restrict__ wrow,
                                                         const __nv_bfloat16* __restrict__ xt,
                                                         double extra_add,
                                                         double extra_add2 = 0.0) {
    const int lane     = threadIdx.x & 31;
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
    if (lane == 0) {
        if (!isfinite(extra_add))
            nf_flags |= isnan(extra_add) ? 1u : (extra_add > 0.0 ? 2u : 4u);
        else if (extra_add != 0.0)
            lane_bins |= (1u << volta_exp_bin_f64(extra_add));
        if (!isfinite(extra_add2))
            nf_flags |= isnan(extra_add2) ? 1u : (extra_add2 > 0.0 ? 2u : 4u);
        else if (extra_add2 != 0.0)
            lane_bins |= (1u << volta_exp_bin_f64(extra_add2));
    }
#pragma unroll 1
    for (int vec = lane; vec < kInputRows / 8; vec += 32) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + vec * 8));
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xt + vec * 8));
        const unsigned ww[4]{wv.x, wv.y, wv.z, wv.w};
        const unsigned xx[4]{xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = common::bf16x2_bits_to_float2(ww[j]);
            const float2 xf = common::bf16x2_bits_to_float2(xx[j]);
            const double p0 = static_cast<double>(wf.x) * static_cast<double>(xf.x);
            const double p1 = static_cast<double>(wf.y) * static_cast<double>(xf.y);
            if (!isfinite(p0))
                nf_flags |= isnan(p0) ? 1u : (p0 > 0.0 ? 2u : 4u);
            else if (p0 != 0.0)
                lane_bins |= (1u << volta_exp_bin_f64(p0));
            if (!isfinite(p1))
                nf_flags |= isnan(p1) ? 1u : (p1 > 0.0 ? 2u : 4u);
            else if (p1 != 0.0)
                lane_bins |= (1u << volta_exp_bin_f64(p1));
        }
    }
    nf_flags = volta_warp_or_u32(nf_flags);
    if (nf_flags != 0u) {
        if ((nf_flags & 1u) != 0u || nf_flags == 6u)
            return __longlong_as_double(0x7ff8000000000000ULL);
        return (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                     : __longlong_as_double(0xfff0000000000000ULL);
    }
    unsigned used_bins = volta_warp_or_u32(lane_bins);
    if (used_bins == 0u) return 0.0;
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bhi = 0.0, blo = 0.0;
        if (lane == 0) {
            if (extra_add != 0.0 && volta_exp_bin_f64(extra_add) == b)
                volta_dd_add(bhi, blo, extra_add);
            if (extra_add2 != 0.0 && volta_exp_bin_f64(extra_add2) == b)
                volta_dd_add(bhi, blo, extra_add2);
        }
#pragma unroll 1
        for (int vec = lane; vec < kInputRows / 8; vec += 32) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xt + vec * 8));
            const unsigned ww[4]{wv.x, wv.y, wv.z, wv.w};
            const unsigned xx[4]{xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = common::bf16x2_bits_to_float2(ww[j]);
                const float2 xf = common::bf16x2_bits_to_float2(xx[j]);
                const double p0 = static_cast<double>(wf.x) * static_cast<double>(xf.x);
                const double p1 = static_cast<double>(wf.y) * static_cast<double>(xf.y);
                if (p0 != 0.0 && volta_exp_bin_f64(p0) == b) volta_dd_add(bhi, blo, p0);
                if (p1 != 0.0 && volta_exp_bin_f64(p1) == b) volta_dd_add(bhi, blo, p1);
            }
        }
        gdn_warp_dd_sum(bhi, blo);
        if (bhi != 0.0) volta_dd_add(hi, lo, bhi);
        if (blo != 0.0) volta_dd_add(hi, lo, blo);
    }
    return hi + lo;
}

// Warp-uniform exact control-dot + stable beta / g evaluation using a SINGLE inlined
// gdn_exact_bf16_dot_f64 call site (keeps REG <= 128, STACK:0, LOCAL:0 across all Tokens=1..8).
__device__ __forceinline__ float gdn_eval_ctrl_warp_f64(const __nv_bfloat16* __restrict__ wrow,
                                                        const __nv_bfloat16* __restrict__ xt,
                                                        double bias, double a_log, double c_v,
                                                        double c_a, bool is_b) {
    double val         = c_v + bias;
    const double tot_a = c_a + fabs(bias);
    bool folded_alog   = false;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const double tol = 1.0e-8 * (val > 1.0 ? val : 1.0);
        bool need_exact =
            (pass == 0) &&
            (!isfinite(val) || !isfinite(tot_a) || (tot_a > 0.0 && 1.0e-12 * tot_a > tol));
        bool want_fold = false;
        if (!is_b && !need_exact && !folded_alog && val < -40.0 && isfinite(val) && isfinite(a_log)) {
            const double exp_arg = a_log + val;
            const double abs_tot = tot_a + fabs(a_log);
            if (!isfinite(exp_arg) || !isfinite(abs_tot) ||
                (abs_tot > 0.0 && 1.0e-12 * abs_tot > 1.0e-8 * fmax(1.0, fabs(exp_arg)))) {
                need_exact = true;
                want_fold  = true;
            }
        }
        if (__builtin_expect(!need_exact, true)) break;
        val         = gdn_exact_bf16_dot_f64(wrow, xt, bias, want_fold ? a_log : 0.0);
        folded_alog = want_fold;
        if (folded_alog) break;
    }
    if (is_b) {
        const double s =
            val >= 0.0 ? (1.0 / (1.0 + exp(-val))) : (exp(val) / (1.0 + exp(val)));
        return static_cast<float>(s);
    }
    if (isnan(a_log) || isnan(val)) return __uint_as_float(0x7fc00000u);
    if (folded_alog) return static_cast<float>(-exp(val));
    if (val < -40.0) {
        if (!isfinite(val)) return isfinite(a_log) ? -0.0f : static_cast<float>(-exp(a_log) * 0.0);
        if (!isfinite(a_log)) return a_log > 0.0 ? -__uint_as_float(0x7f800000u) : -0.0f;
        return static_cast<float>(-exp(a_log + val));
    }
    const double sp = val > 35.0 ? val : log1p(exp(val));
    if (__builtin_expect(fabs(a_log) > 700.0 && sp > 0.0 && isfinite(sp) && isfinite(a_log),
                         false)) {
        return static_cast<float>(-exp(a_log + log(sp)));
    }
    return static_cast<float>(-exp(a_log) * sp);
}

// Cold-path exact 32-bin (26-bit/bin covering [-416, +415]) full 4-tap convolution accumulator.
// Folds all <=3 history products w_tap*h_tap and all active projection products
// (a[src_t,k]*fp8[row,k])*(w_tap*256*row_scale) (exact <=28-bit FP64 terms, never overflowing or
// underflowing FP64) in unified exponent bins so arbitrary >106-bit cross-tap cancellation stays exact.
template <class Publish>
__device__ __forceinline__ void gdn_exact_conv_binned_dd_f64(VoltaPackedFp8 p_loc,
                                                             const GdnConvEpilogue<Publish>& conv,
                                                             int b_row, int fb_row, int lb_tok0,
                                                             int t, double& out_hi,
                                                             double& out_lo) {
    const int lane           = threadIdx.x & 31;
    const int groups         = p_loc.k >> 4;
    const double wf256       = static_cast<double>(volta_weight_factor(p_loc, fb_row)) * 256.0;
    const std::int64_t sbase = conv.source_offsets[b_row] / 2;

    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
#pragma unroll 1
    for (int tap = 0; tap < 4; ++tap) {
        const double w_tap = static_cast<double>(
            __bfloat162float(conv.conv_weight[std::int64_t(tap) * kChannels + fb_row]));
        const int src_t = t - 3 + tap;
        if (src_t < 0) {
            if (lane == 0) {
                const int h_idx = 3 + src_t; // 0, 1, or 2
                const double h_val = static_cast<double>(
                    __bfloat162float(conv.state_read[sbase + std::int64_t(h_idx) * kChannels + fb_row]));
                const double pr = w_tap * h_val;
                if (!isfinite(pr))
                    nf_flags |= isnan(pr) ? 1u : (pr > 0.0 ? 2u : 4u);
                else if (pr != 0.0)
                    lane_bins |= (1u << gdn_conv_bin26(pr));
            }
        } else {
            const double w_sc        = w_tap * wf256;
            const std::int64_t tbase = std::int64_t(lb_tok0 + src_t) * p_loc.k;
#pragma unroll 1
            for (int g = lane; g < groups; g += 32) {
                const auto* cptr = reinterpret_cast<const unsigned*>(
                    p_loc.codes + volta_qpn_fragment(fb_row, g, p_loc.k) * 16);
                const auto* xptr = reinterpret_cast<const uint2*>(p_loc.x + tbase + g * 16);
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const unsigned cword = __ldg(cptr + i);
                    const uint2 xpair    = __ldg(xptr + i);
                    const half2 h0 = volta_fp8_unscaled(cword & 255u, (cword >> 8) & 255u);
                    const half2 h1 =
                        volta_fp8_unscaled((cword >> 16) & 255u, (cword >> 24) & 255u);
                    const float2 w0 = __half22float2(h0);
                    const float2 w1 = __half22float2(h1);
                    const float2 a0 = common::bf16x2_bits_to_float2(xpair.x);
                    const float2 a1 = common::bf16x2_bits_to_float2(xpair.y);
                    const double pr[4]{(double(a0.x) * double(w0.x)) * w_sc,
                                       (double(a0.y) * double(w0.y)) * w_sc,
                                       (double(a1.x) * double(w1.x)) * w_sc,
                                       (double(a1.y) * double(w1.y)) * w_sc};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (!isfinite(pr[j]))
                            nf_flags |= isnan(pr[j]) ? 1u : (pr[j] > 0.0 ? 2u : 4u);
                        else if (pr[j] != 0.0)
                            lane_bins |= (1u << gdn_conv_bin26(pr[j]));
                    }
                }
            }
        }
    }
    nf_flags = volta_warp_or_u32(nf_flags);
    if (nf_flags != 0u) {
        out_lo = 0.0;
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) {
            out_hi = __longlong_as_double(0x7ff8000000000000ULL);
            return;
        }
        out_hi = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                       : __longlong_as_double(0xfff0000000000000ULL);
        return;
    }
    unsigned used_bins = volta_warp_or_u32(lane_bins);
    if (used_bins == 0u) {
        out_hi = 0.0;
        out_lo = 0.0;
        return;
    }
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bhi = 0.0, blo = 0.0;
#pragma unroll 1
        for (int tap = 0; tap < 4; ++tap) {
            const double w_tap = static_cast<double>(
                __bfloat162float(conv.conv_weight[std::int64_t(tap) * kChannels + fb_row]));
            const int src_t = t - 3 + tap;
            if (src_t < 0) {
                if (lane == 0) {
                    const int h_idx = 3 + src_t;
                    const double h_val = static_cast<double>(__bfloat162float(
                        conv.state_read[sbase + std::int64_t(h_idx) * kChannels + fb_row]));
                    const double pr = w_tap * h_val;
                    if (pr != 0.0 && gdn_conv_bin26(pr) == b) volta_dd_add(bhi, blo, pr);
                }
            } else {
                const double w_sc = w_tap * wf256;
                if (w_sc == 0.0) continue;
                const std::int64_t tbase = std::int64_t(lb_tok0 + src_t) * p_loc.k;
#pragma unroll 1
                for (int g = lane; g < groups; g += 32) {
                    const auto* cptr = reinterpret_cast<const unsigned*>(
                        p_loc.codes + volta_qpn_fragment(fb_row, g, p_loc.k) * 16);
                    const auto* xptr = reinterpret_cast<const uint2*>(p_loc.x + tbase + g * 16);
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const unsigned cword = __ldg(cptr + i);
                        const uint2 xpair    = __ldg(xptr + i);
                        const half2 h0 = volta_fp8_unscaled(cword & 255u, (cword >> 8) & 255u);
                        const half2 h1 =
                            volta_fp8_unscaled((cword >> 16) & 255u, (cword >> 24) & 255u);
                        const float2 w0 = __half22float2(h0);
                        const float2 w1 = __half22float2(h1);
                        const float2 a0 = common::bf16x2_bits_to_float2(xpair.x);
                        const float2 a1 = common::bf16x2_bits_to_float2(xpair.y);
                        const double pr[4]{(double(a0.x) * double(w0.x)) * w_sc,
                                           (double(a0.y) * double(w0.y)) * w_sc,
                                           (double(a1.x) * double(w1.x)) * w_sc,
                                           (double(a1.y) * double(w1.y)) * w_sc};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (pr[j] != 0.0 && gdn_conv_bin26(pr[j]) == b)
                                volta_dd_add(bhi, blo, pr[j]);
                        }
                    }
                }
            }
        }
        gdn_warp_dd_sum(bhi, blo);
        if (bhi != 0.0) volta_dd_add(hi, lo, bhi);
        if (blo != 0.0) volta_dd_add(hi, lo, blo);
    }
    out_hi = hi;
    out_lo = lo;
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

    // s_scratch[0..5] = (s0_hi, s0_lo, s1_hi, s1_lo, s2_hi, s2_lo); s_scratch[6..13] = 8 conv terms;
    // s_scratch[14..16] = (err_s0, err_s1, err_s2). Staged in dead SMEM to stay STACK:0 LOCAL:0.
    const std::int64_t sbase = conv.source_offsets[b_row] / 2;
    if (lane == 0) {
        s_scratch[0]  = static_cast<double>(__bfloat162float(conv.state_read[sbase + fb_row]));
        s_scratch[1]  = 0.0;
        s_scratch[2]  = static_cast<double>(
            __bfloat162float(conv.state_read[sbase + kChannels + fb_row]));
        s_scratch[3]  = 0.0;
        s_scratch[4]  = static_cast<double>(
            __bfloat162float(conv.state_read[sbase + 2LL * kChannels + fb_row]));
        s_scratch[5]  = 0.0;
        s_scratch[14] = 0.0;
        s_scratch[15] = 0.0;
        s_scratch[16] = 0.0;
    }

#pragma unroll 1
    for (int t = 0; t < Tokens; ++t) {
        if (t >= valid) {
            if (lane == 0) *destination.at(first + t) = __float2bfloat16_rn(0.0f);
            continue;
        }
        // Pass 0 evaluates tap 3 in fast FP64+DD; pass 1 only runs on catastrophic cross-tap
        // cancellation: computes tap 3 with force_binned=true for publication and accumulates the
        // entire 4-tap convolution directly in 26-bit exponent bins (exact across >500-bit spans).
        // s_scratch[17..20] hold (p_hi, p_lo, p_err, cv) in dead SMEM to keep REG low and STACK:0.
        {
            double th = 0.0, tl = 0.0, te = 0.0;
            volta_fallback_dot_dd_f64(p_loc, fb_row, lb_tok0 + t, 0.0, th, tl, &te, false);
            int done = 1;
            if (lane == 0) {
                s_scratch[17]      = th;
                s_scratch[18]      = tl;
                s_scratch[19]      = te;
                const double p_hi  = th;
                const double p_lo  = tl;
                const double p_err = te;
                double abs_m       = 0.0;
                double conv_err    = 0.0;
#pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                    const double wk = static_cast<double>(
                        __bfloat162float(conv.conv_weight[std::int64_t(k) * kChannels + fb_row]));
                    const double xh      = (k < 3) ? s_scratch[2 * k] : p_hi;
                    const double xl      = (k < 3) ? s_scratch[2 * k + 1] : p_lo;
                    const double xe      = (k < 3) ? s_scratch[14 + k] : p_err;
                    const double mk      = wk * xh;
                    s_scratch[6 + 2 * k] = mk;
                    s_scratch[7 + 2 * k] = isfinite(mk) ? (fma(wk, xh, -mk) + wk * xl) : 0.0;
                    abs_m += fabs(mk);
                    conv_err += fabs(wk) * xe;
                }
                conv_err += 1.0e-14 * abs_m;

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
                s_scratch[20]   = chi;
                s_scratch[21]   = clo;

                constexpr double kBf16OvfMid = 0x1.ffp+127; // exact 2^128 - 2^119 (0x7f7f8000)
                const bool conv_crosses_ovf =
                    (conv_err > 0.0) &&
                    (fabs(cv) + 2.0 * conv_err >= kBf16OvfMid &&
                     fabs(cv) - 2.0 * conv_err <= kBf16OvfMid);
                const bool proj_crosses_ovf =
                    (p_err > 0.0) &&
                    (fabs(p_hi) + 2.0 * p_err >= kBf16OvfMid &&
                     fabs(p_hi) - 2.0 * p_err <= kBf16OvfMid);
                bool exact_ok = (conv_err == 0.0 && p_err == 0.0);
                if (!exact_ok && !conv_crosses_ovf && !proj_crosses_ovf && isfinite(cv) &&
                    isfinite(conv_err) && isfinite(p_hi) && isfinite(p_err)) {
                    const double c_lo = cv - 1.01 * conv_err;
                    const double c_hi = cv + 1.01 * conv_err;
                    const double s_lo = volta_silu_f64(c_lo);
                    const double s_hi = volta_silu_f64(c_hi);
                    const unsigned b_lo =
                        __bfloat16_as_ushort(common::bf16_rn(volta_f64_to_f32_ro(s_lo)));
                    const unsigned b_hi =
                        __bfloat16_as_ushort(common::bf16_rn(volta_f64_to_f32_ro(s_hi)));
                    const bool min_ok =
                        !(c_lo <= -1.270 && c_hi >= -1.285) ||
                        b_lo == __bfloat16_as_ushort(common::bf16_rn(-0.27846455f));
                    const unsigned p_lo_b = __bfloat16_as_ushort(
                        common::bf16_rn(volta_f64_to_f32_ro(p_hi - 1.01 * p_err)));
                    const unsigned p_hi_b = __bfloat16_as_ushort(
                        common::bf16_rn(volta_f64_to_f32_ro(p_hi + 1.01 * p_err)));
                    exact_ok = isfinite(s_lo) && isfinite(s_hi) && (b_lo == b_hi) && min_ok &&
                               (p_lo_b == p_hi_b);
                }
                done = exact_ok ? 1 : 0;
            }
            if (__builtin_expect(__shfl_sync(0xffffffffu, done, 0) == 0, false)) {
                double bh = 0.0, bl = 0.0, be = 0.0;
                volta_fallback_dot_dd_f64(p_loc, fb_row, lb_tok0 + t, 0.0, bh, bl, &be, true);
                double cv_hi = 0.0, cv_lo = 0.0;
                gdn_exact_conv_binned_dd_f64(p_loc, conv, b_row, fb_row, lb_tok0, t, cv_hi, cv_lo);
                if (lane == 0) {
                    s_scratch[17] = bh;
                    s_scratch[18] = bl;
                    s_scratch[19] = 0.0;
                    s_scratch[20] = cv_hi;
                    s_scratch[21] = cv_lo;
                }
            }
        }
        if (lane == 0) {
            const double p_hi  = s_scratch[17];
            const double p_lo  = s_scratch[18];
            const double p_err = s_scratch[19];
            double s_hi = 0.0, s_lo = 0.0;
            volta_silu_dd(s_scratch[20], s_scratch[21], s_hi, s_lo);
            *destination.at(first + t) = common::bf16_rn(volta_dd_to_f32_ro(s_hi, s_lo));
            conv.publish.publish(t, b_row, fb_row, volta_dd_to_f32_ro(s_scratch[2], s_scratch[3]),
                                 volta_dd_to_f32_ro(s_scratch[4], s_scratch[5]),
                                 volta_dd_to_f32_ro(p_hi, p_lo));
            if constexpr (Tokens > 1) {
                s_scratch[0]  = s_scratch[2];
                s_scratch[1]  = s_scratch[3];
                s_scratch[2]  = s_scratch[4];
                s_scratch[3]  = s_scratch[5];
                s_scratch[4]  = p_hi;
                s_scratch[5]  = p_lo;
                s_scratch[14] = s_scratch[15];
                s_scratch[15] = s_scratch[16];
                s_scratch[16] = p_err;
            }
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

    __shared__ alignas(8) float partial[kWarps][8 * 32];
    __shared__ float s_wsq[kWarps][32];
    __shared__ unsigned s_max[8];
    __shared__ float s_xsq[8];
    __shared__ float s_xerr_l1[8];
    __shared__ unsigned s_row_fb_mask[8];
    __shared__ unsigned s_conv_f64_mask;
    __shared__ unsigned s_fast_done_mask;

    // Extra tail-wave CTAs compute the 64 BF16 GDN control rows concurrently with the FP8
    // input projection, keeping the 384 FP8 CTAs at zero extra register overhead.
    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        double acc[Tokens]{};
        float abs_acc[Tokens]{};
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
                    acc[t] = fma(static_cast<double>(wf[j].x), static_cast<double>(xf[j].x),
                                 fma(static_cast<double>(wf[j].y), static_cast<double>(xf[j].y),
                                     acc[t]));
                    abs_acc[t] = fmaf(fabsf(wf[j].x), fabsf(xf[j].x),
                                      fmaf(fabsf(wf[j].y), fabsf(xf[j].y), abs_acc[t]));
                }
            }
        }
        double* c_val = reinterpret_cast<double*>(partial[warp]);
        float* c_abs  = reinterpret_cast<float*>(c_val + 8);
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const double v = volta_warp_reduce_sum_f64(acc[t]);
            const float a  = common::warp_reduce_sum(abs_acc[t]);
            if (lane == 0) {
                c_val[t] = v;
                c_abs[t] = a;
            }
        }
        __syncwarp();
        const double bias  = is_b ? 0.0 : static_cast<double>(ctrl.dt_bias[head]);
        const double a_log = is_b ? 0.0 : static_cast<double>(ctrl.a_log[head]);
#pragma unroll 1
        for (int t = 0; t < Tokens; ++t) {
            const float out_v = gdn_eval_ctrl_warp_f64(
                wrow, x + std::int64_t(t) * kInputRows, bias, a_log, c_val[t],
                static_cast<double>(c_abs[t]), is_b);
            if (lane == 0) {
                const std::int64_t out_idx =
                    (std::int64_t(batch_row) * Tokens + t) * kHeads + head;
                if (is_b)
                    ctrl.beta[out_idx] = out_v;
                else
                    ctrl.g[out_idx] = out_v;
            }
        }
        return;
    }

    if (tid < Tokens) s_row_fb_mask[tid] = 0u;
    if (tid == 0) {
        s_conv_f64_mask  = 0u;
        s_fast_done_mask = 0u;
    }

    volta_scan_scaled64_slice_block<kThreads>(x, kInputRows, 0, kInputRows, Tokens, s_max, s_xsq,
                                              s_xerr_l1);

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    constexpr int kChunks        = kInputRows / 16;   // 128
    constexpr int kChunksPerWarp = kChunks / kWarps;  // 32
    // Alignment-aware 3-level Volta HMMA.884 bound: each k=8 half-chunk (2 HMMA.884 steps from 0
    // -> <= 14u alignment+RZ) folds into 4-chunk block c (8 halves -> <= 7u), then 8 blocks fold
    // into partial[warp] (<= 7u) + 4-warp tree sum (<= 2u) + 2u safety = 32u * 6.02e-8 = 1.9264e-6.
    constexpr float kL2ErrCoeff =
        static_cast<float>(volta_hmma_chain_err_coeff(2, 16, 2));

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[8]{};
        float w_sq = 0.0f;

        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;
        unsigned w_or       = 0u;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
            half2 w_sq_a = __float2half2_rn(0.0f);
            half2 w_sq_b = __float2half2_rn(0.0f);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                w_or |= cw[u].x | cw[u].y | cw[u].z | cw[u].w;
                half2 b[8];
                volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                    w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
                }
                const auto* bv = reinterpret_cast<const unsigned*>(b);
                uint4 raw[2]{};
                if (r < Tokens) {
                    const auto* source = x + std::int64_t(r) * kInputRows + (cb + u) * 16;
                    raw[0] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                        __ldg(reinterpret_cast<const uint4*>(source)));
                    raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                        __ldg(reinterpret_cast<const uint4*>(source + 8)));
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float in[8]{};
                    volta_qpn_mma(in, av[h * 4 + 0], av[h * 4 + 1], bv[h * 4 + 0], bv[h * 4 + 1]);
                    volta_qpn_mma(in, av[h * 4 + 2], av[h * 4 + 3], bv[h * 4 + 2], bv[h * 4 + 3]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) c[i] += in[i];
                }
            }
            if (cb == begin) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial[warp][i * 32 + lane] = c[i];
                    c[i]                         = 0.0f;
                }
            } else if (cb + kBatch < end) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial[warp][i * 32 + lane] += c[i];
                    c[i] = 0.0f;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) c[i] += partial[warp][i * 32 + lane];
            }
            const float2 wa = __half22float2(w_sq_a);
            const float2 wb = __half22float2(w_sq_b);
            w_sq += (wa.x + wa.y) + (wb.x + wb.y);
            cp += kBatch * 32;
        }
        __syncwarp();
        const unsigned w_nz = w_or & 0x7f7f7f7fu;
        w_sq = 1.009f * w_sq + (w_nz != 0u ? (float(kChunksPerWarp) * 4.85e-7f) : 0.0f);
        if (__builtin_expect(__any_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u), false)) {
            volta_qpn_propagate_fp8_nan_1(weight_nan, lane, qp, c);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][token * 32 + volta_qpn_partial_col(token, qp * 8 + col)] = c[i];
        }
        s_wsq[warp][qp * 8 + r] = w_sq;
        __syncthreads();

        const bool is_qkv = int(blockIdx.x) * 32 < kChannels;
        for (int e = tid; e < Tokens * 32; e += kThreads) {
            const int ltok    = e >> 5;
            const int lrow    = e & 31;
            const int pe      = ltok * 32 + volta_qpn_partial_col(ltok, lrow);
            const float value = (partial[0][pe] + partial[1][pe]) +
                                (partial[2][pe] + partial[3][pe]);
            __syncwarp();
            const float w_sq_tot =
                (s_wsq[0][lrow] + s_wsq[1][lrow]) + (s_wsq[2][lrow] + s_wsq[3][lrow]);
            const unsigned mx    = s_max[ltok];
            const float x_sq_tot = s_xsq[ltok];
            const float err_l1   = s_xerr_l1[ltok];
            const int row        = int(blockIdx.x) * 32 + lrow;
            const float wf       = volta_weight_factor(p, row);
            const float val      = volta_apply_scales_safe(value, 4.0f, wf);
            const float wf_abs   = fabsf(wf);
            const bool ok_mx     = mx < 0x4480u;
            const float w_l2     = sqrtf(w_sq_tot);
            const float xw_l2    = sqrtf(x_sq_tot) * w_l2;
            const bool l2_bad    = !isfinite(xw_l2) || !isfinite(w_l2) ||
                                   (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
            const float under_eb = volta_scaled64_under_eb(err_l1, w_l2, wf_abs, 448.0f);
            const float raw_eb =
                (!ok_mx || l2_bad)
                    ? __uint_as_float(0x7f800000u)
                    : (kL2ErrCoeff * (4.0f * xw_l2 * wf_abs) + under_eb +
                       (2.0f * 5.9604645e-8f) * fabsf(val));
            const bool nz_sup =
                (x_sq_tot > 0.0f && w_sq_tot > 0.0f) || (err_l1 > 0.0f && w_sq_tot > 0.0f);
            const float eb_exact = volta_guard_proj_underflow(val, value, wf, nz_sup, raw_eb);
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
                const bool fast_ok =
                    gdn_check_conv_batch<Tokens>(conv, batch_row, int(blockIdx.x) * 32 + lane,
                                                 partial[0], partial[1], 0, fb_tok_mask, need_cf64);
                const unsigned fast_mask = __ballot_sync(0xffffffffu, fast_ok);
                if (lane == 0) s_fast_done_mask = fast_mask;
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
        const bool is_qkv    = int(blockIdx.x) * 32 < kChannels;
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

    const bool is_qkv_out = int(blockIdx.x) * 32 < kChannels;
    if (warp == 0) {
        const int row = int(blockIdx.x) * 32 + lane;
        if (is_qkv_out) {
            const unsigned skip_mask = s_fast_done_mask | s_conv_f64_mask;
            if (__builtin_expect((skip_mask & (1u << lane)) == 0u, false)) {
                float vals[Tokens];
#pragma unroll
                for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][t * 32 + lane];
                conv.batch_row = batch_row;
                conv.store<Tokens>(row, vals);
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
    if (is_qkv_out && __builtin_expect(s_conv_f64_mask != 0u, false)) {
        // After warp 0 consumes partial[0], all 4096 B of partial are dead; distribute cf64
        // channels across all 4 warps in parallel (4 * 24 doubles = 768 B <= 4096 B).
        __syncthreads();
        VoltaPackedFp8 p_loc = p;
        p_loc.x              = x;
        double* s_scratch    = reinterpret_cast<double*>(partial) + warp * 24;
        unsigned m           = s_conv_f64_mask;
        int idx              = 0;
        while (m != 0u) {
            const int fb_lane = __ffs(m) - 1;
            m &= m - 1u;
            if ((idx++ & (kWarps - 1)) == warp) {
                gdn_store_conv_f64<Tokens>(p_loc, conv, batch_row,
                                           int(blockIdx.x) * 32 + fb_lane, 0, s_scratch);
            }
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

    __shared__ alignas(8) float partial[kWarps][kSlotTokens * 32];
    __shared__ float s_wsq[kWarps][32];
    __shared__ unsigned s_max[kSlotTokens];
    __shared__ float s_xsq[kSlotTokens];
    __shared__ float s_xerr_l1[kSlotTokens];
    __shared__ unsigned s_row_fb_mask[kSlotTokens];
    __shared__ unsigned s_conv_f64_mask[kBatchChunk];
    __shared__ unsigned s_fast_done_mask[kBatchChunk];

    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        double* c_val      = reinterpret_cast<double*>(partial[warp]);
        float* c_abs       = reinterpret_cast<float*>(c_val + 8);
        const double bias  = is_b ? 0.0 : static_cast<double>(ctrl.dt_bias[head]);
        const double a_log = is_b ? 0.0 : static_cast<double>(ctrl.a_log[head]);
        for (int lb = 0; lb < local_batches; ++lb) {
            const int b_row = b0 + lb;
            const auto* xb  = x_base + std::int64_t(lb) * Tokens * kInputRows;
            double acc[Tokens]{};
            float abs_acc[Tokens]{};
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
                        acc[t] = fma(static_cast<double>(wf[j].x), static_cast<double>(xf[j].x),
                                     fma(static_cast<double>(wf[j].y), static_cast<double>(xf[j].y),
                                         acc[t]));
                        abs_acc[t] = fmaf(fabsf(wf[j].x), fabsf(xf[j].x),
                                          fmaf(fabsf(wf[j].y), fabsf(xf[j].y), abs_acc[t]));
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const double v = volta_warp_reduce_sum_f64(acc[t]);
                const float a  = common::warp_reduce_sum(abs_acc[t]);
                if (lane == 0) {
                    c_val[t] = v;
                    c_abs[t] = a;
                }
            }
            __syncwarp();
#pragma unroll 1
            for (int t = 0; t < Tokens; ++t) {
                const float out_v = gdn_eval_ctrl_warp_f64(
                    wrow, xb + std::int64_t(t) * kInputRows, bias, a_log, c_val[t],
                    static_cast<double>(c_abs[t]), is_b);
                if (lane == 0) {
                    const std::int64_t out_idx =
                        (std::int64_t(b_row) * Tokens + t) * kHeads + head;
                    if (is_b)
                        ctrl.beta[out_idx] = out_v;
                    else
                        ctrl.g[out_idx] = out_v;
                }
            }
            __syncwarp();
        }
        return;
    }

    if (tid < local_tokens) s_row_fb_mask[tid] = 0u;
    if (tid < local_batches) {
        s_conv_f64_mask[tid]  = 0u;
        s_fast_done_mask[tid] = 0u;
    }

    volta_scan_scaled64_slice_block<kThreads>(x_base, kInputRows, 0, kInputRows, local_tokens,
                                              s_max, s_xsq, s_xerr_l1);

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    constexpr int kChunks        = kInputRows / 16;   // 128
    constexpr int kChunksPerWarp = kChunks / kWarps;  // 32
    constexpr float kL2ErrCoeff =
        static_cast<float>(volta_hmma_chain_err_coeff(2, 16, 2));

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[Tiles][8]{};
        float w_sq = 0.0f;

        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = (Tiles == 4) ? 2 : 4;
        constexpr int kPairs = kBatch / 2;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;
        unsigned w_or       = 0u;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
            half2 w_sq_a = __float2half2_rn(0.0f);
            half2 w_sq_b = __float2half2_rn(0.0f);
#pragma unroll
            for (int pair = 0; pair < kPairs; ++pair) {
                const int u0 = pair * 2;
                const int u1 = u0 + 1;
                w_or |= cw[u0].x | cw[u0].y | cw[u0].z | cw[u0].w | cw[u1].x | cw[u1].y | cw[u1].z |
                        cw[u1].w;
                half2 b0[8], b1[8];
                volta_decode_fp8_u4_track_nan(cw[u0], b0, weight_nan);
                volta_decode_fp8_u4_track_nan(cw[u1], b1, weight_nan);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w_sq_a = __hfma2(b0[2 * i], b0[2 * i], w_sq_a);
                    w_sq_b = __hfma2(b0[2 * i + 1], b0[2 * i + 1], w_sq_b);
                    w_sq_a = __hfma2(b1[2 * i], b1[2 * i], w_sq_a);
                    w_sq_b = __hfma2(b1[2 * i + 1], b1[2 * i + 1], w_sq_b);
                }
                const auto* bv0 = reinterpret_cast<const unsigned*>(b0);
                const auto* bv1 = reinterpret_cast<const unsigned*>(b1);
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti) {
                    const int ltok = ti * 8 + r;
                    uint4 raw0[2]{};
                    uint4 raw1[2]{};
                    if (ltok < local_tokens) {
                        const auto* src0 = x_base + std::int64_t(ltok) * kInputRows + (cb + u0) * 16;
                        raw0[0] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                            __ldg(reinterpret_cast<const uint4*>(src0)));
                        raw0[1] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                            __ldg(reinterpret_cast<const uint4*>(src0 + 8)));
                        raw1[0] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                            __ldg(reinterpret_cast<const uint4*>(src0 + 16)));
                        raw1[1] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                            __ldg(reinterpret_cast<const uint4*>(src0 + 24)));
                    }
                    const auto* av0 = reinterpret_cast<const unsigned*>(raw0);
                    const auto* av1 = reinterpret_cast<const unsigned*>(raw1);
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float in[8]{};
                        volta_qpn_mma(in, av0[h * 4 + 0], av0[h * 4 + 1], bv0[h * 4 + 0],
                                      bv0[h * 4 + 1]);
                        volta_qpn_mma(in, av0[h * 4 + 2], av0[h * 4 + 3], bv0[h * 4 + 2],
                                      bv0[h * 4 + 3]);
#pragma unroll
                        for (int i = 0; i < 8; ++i) c[ti][i] += in[i];
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float in[8]{};
                        volta_qpn_mma(in, av1[h * 4 + 0], av1[h * 4 + 1], bv1[h * 4 + 0],
                                      bv1[h * 4 + 1]);
                        volta_qpn_mma(in, av1[h * 4 + 2], av1[h * 4 + 3], bv1[h * 4 + 2],
                                      bv1[h * 4 + 3]);
#pragma unroll
                        for (int i = 0; i < 8; ++i) c[ti][i] += in[i];
                    }
                }
            }
            if (((cb + kBatch - begin) & 3) == 0) {
                if (cb + kBatch == begin + 4) {
#pragma unroll
                    for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            partial[warp][(ti * 8 + i) * 32 + lane] = c[ti][i];
                            c[ti][i]                                = 0.0f;
                        }
                    }
                } else if (cb + kBatch < end) {
#pragma unroll
                    for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            partial[warp][(ti * 8 + i) * 32 + lane] += c[ti][i];
                            c[ti][i] = 0.0f;
                        }
                    }
                } else {
#pragma unroll
                    for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            c[ti][i] += partial[warp][(ti * 8 + i) * 32 + lane];
                    }
                }
            }
            const float2 wa = __half22float2(w_sq_a);
            const float2 wb = __half22float2(w_sq_b);
            w_sq += (wa.x + wa.y) + (wb.x + wb.y);
            cp += kBatch * 32;
        }
        __syncwarp();
        const unsigned w_nz = w_or & 0x7f7f7f7fu;
        w_sq = 1.009f * w_sq + (w_nz != 0u ? (float(kChunksPerWarp) * 4.85e-7f) : 0.0f);
        if (__builtin_expect(__any_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u), false)) {
            volta_qpn_propagate_fp8_nan<Tiles>(weight_nan, lane, qp, c);
        }
#pragma unroll
        for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ltok  = ti * 8 + token;
                partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] = c[ti][i];
            }
        }

        s_wsq[warp][qp * 8 + r] = w_sq;
        __syncthreads();

        const bool is_qkv = int(blockIdx.x) * 32 < kChannels;
        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            const int ltok    = e >> 5;
            const int lrow    = e & 31;
            const int pe      = ltok * 32 + volta_qpn_partial_col(ltok, lrow);
            const float value = (partial[0][pe] + partial[1][pe]) +
                                (partial[2][pe] + partial[3][pe]);
            __syncwarp();
            const float w_sq_tot =
                (s_wsq[0][lrow] + s_wsq[1][lrow]) + (s_wsq[2][lrow] + s_wsq[3][lrow]);
            const unsigned mx    = s_max[ltok];
            const float x_sq_tot = s_xsq[ltok];
            const float err_l1   = s_xerr_l1[ltok];
            const int row        = int(blockIdx.x) * 32 + lrow;
            const float wf       = volta_weight_factor(p, row);
            const float val      = volta_apply_scales_safe(value, 4.0f, wf);
            const float wf_abs   = fabsf(wf);
            const bool ok_mx     = mx < 0x4480u;
            const float w_l2     = sqrtf(w_sq_tot);
            const float xw_l2    = sqrtf(x_sq_tot) * w_l2;
            const bool l2_bad    = !isfinite(xw_l2) || !isfinite(w_l2) ||
                                   (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
            const float under_eb = volta_scaled64_under_eb(err_l1, w_l2, wf_abs, 448.0f);
            const float raw_eb =
                (!ok_mx || l2_bad)
                    ? __uint_as_float(0x7f800000u)
                    : (kL2ErrCoeff * (4.0f * xw_l2 * wf_abs) + under_eb +
                       (2.0f * 5.9604645e-8f) * fabsf(val));
            const bool nz_sup =
                (x_sq_tot > 0.0f && w_sq_tot > 0.0f) || (err_l1 > 0.0f && w_sq_tot > 0.0f);
            const float eb_exact = volta_guard_proj_underflow(val, value, wf, nz_sup, raw_eb);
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
                const bool fast_ok =
                    gdn_check_conv_batch<Tokens>(conv, b0 + lb, int(blockIdx.x) * 32 + lane,
                                                 partial[0], partial[1], lb * Tokens, fb_tok_mask,
                                                 need_cf64);
                const unsigned fast_mask = __ballot_sync(0xffffffffu, fast_ok);
                if (lane == 0) s_fast_done_mask[lb] = fast_mask;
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
        const bool is_qkv    = int(blockIdx.x) * 32 < kChannels;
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
            const unsigned cf64      = s_conv_f64_mask[lb];
            const unsigned skip_mask = s_fast_done_mask[lb] | cf64;
            any_cf64 |= cf64;
            if (__builtin_expect((skip_mask & (1u << lane)) == 0u, false)) {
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
        static_assert(kWarps * 24 * sizeof(double) <= 2 * kSlotTokens * 32 * sizeof(float));
        VoltaPackedFp8 p_loc = p;
        p_loc.x              = x_base;
        double* s_scratch    = reinterpret_cast<double*>(partial[2]) + warp * 24;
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
