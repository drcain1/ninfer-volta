#pragma once
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/volta/packed.cuh"
#include "ops/linear/swiglu/paired_output.cuh"

#include <type_traits>

namespace ninfer::ops::detail {
// Prepared once per token tile in caller-owned workspace. The exceptional
// correction list preserves the original BF16 input range without host reads.
// x_l1_bf16 fits in the existing padding after fallback, and residuals.nonfinite's
// upper 16 bits store x_l2_bf16 so sizeof(VoltaActivationTile) stays 528 bytes.
struct VoltaActivationTile {
    float scale;
    bool fallback;
    std::uint16_t x_l1_bf16;
    VoltaActivationResiduals residuals;
};

struct VoltaPreparedActivation {
    half* values               = nullptr;
    VoltaActivationTile* tiles = nullptr;
};

__device__ __forceinline__ std::uint16_t volta_f32_to_bf16_ru(float v) {
    if (!isfinite(v)) return 0x7f80u;
    if (v <= 0.0f) return 0u;
    const unsigned bits = __float_as_uint(v);
    const unsigned hi   = (bits + 0xffffu) >> 16;
    return static_cast<std::uint16_t>(hi >= 0x7f80u ? 0x7f80u : hi);
}

__device__ __forceinline__ float volta_tile_x_l1(const VoltaActivationTile& t) {
    return __uint_as_float(unsigned(t.x_l1_bf16) << 16);
}

__device__ __forceinline__ float volta_tile_x_l2(const VoltaActivationTile& t) {
    return __uint_as_float((t.residuals.nonfinite >> 16) << 16);
}

__device__ __forceinline__ double volta_warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), d);
        const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), d);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__device__ __forceinline__ unsigned volta_warp_or_u32(unsigned v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ int volta_exp_bin_f64(double p) {
    const int exp_u =
        int((static_cast<unsigned long long>(__double_as_longlong(p)) >> 52) & 0x7ffULL) - 1023;
    const int bin = (exp_u + 288) / 18;
    return bin < 0 ? 0 : (bin > 31 ? 31 : bin);
}

__device__ __forceinline__ void volta_dd_add(double& hi, double& lo, double b) {
    const double s  = hi + b;
    const double v  = s - hi;
    const double e  = (hi - (s - v)) + (b - v);
    const double t  = lo + e;
    const double nh = s + t;
    lo              = t - (nh - s);
    hi              = nh;
}

// Monotonic BF16 enclosure check without FP32 rounding-mode switches: returns true iff every
// real value in [y - eb, y + eb] rounds to the exact same BF16 word as y (0 excess error).
__device__ __forceinline__ bool volta_bf16_exact_bin(float y, float eb) {
    if (!isfinite(y) || !isfinite(eb)) return false;
    if (eb <= 0.0f) return true;
    const float pad  = fmaf(1.001f, eb, (4.0f * 1.1920929e-7f) * fabsf(y) + 2.0e-38f);
    const float y_lo = y - pad;
    const float y_hi = y + pad;
    return isfinite(y_lo) && isfinite(y_hi) &&
           __bfloat16_as_ushort(common::bf16_rn(y_lo)) ==
               __bfloat16_as_ushort(common::bf16_rn(y_hi));
}

// Exact FP64 guard against the BF16 overflow midpoint (2^128 - 2^119 = 0x7f7f8000 = 0x1.ffp+127).
// Fast FP32 magnitude screen avoids FP64 instructions on normal activations while unconditionally
// rejecting any element whose [|y| - eb, |y| + eb] interval reaches/crosses the overflow midpoint.
__device__ __forceinline__ bool volta_bf16_near_ovf_mid(float y, float eb) {
    if (__builtin_expect(fabsf(y) < 3.0e38f && eb < 3.0e37f, true)) return false;
    constexpr double kBf16OvfMid = 0x1.ffp+127;
    const double ay              = fabs(static_cast<double>(y));
    const double e               = 1.001 * fabs(static_cast<double>(eb));
    return !isfinite(ay) || !isfinite(e) || (ay + e >= kBf16OvfMid);
}

// Scale-invariant warp-collective post-BF16 L2 & gross acceptance check (NO absolute 1.0 floor).
// Anchors normalization only on well-conditioned lanes (eb <= 0.125*|y|, proving max_ref >=
// 0.875*max_y and y_s <= 1 for every lane passing Pass 1, so gross error <= (0.00391 + 0.0026) /
// 0.875 = 0.00744 < 2/256 * max_ref). Pass 2 checks sum_i (|b_i - r_i|^2 - (1/256)^2 * r_i^2) <= 0:
// normal exact_bin lanes (|b_f| >= 1.185e-38 > 2^-126) satisfy |b_i - r_i| <= (1/257)*|r_i| <
// (1/256)*|r_i| identically, so their excess is <= 0 (never triggering fallback) and only
// positive-excess !exact_bin lanes ever fall back when total excess > 0.
template <int LaneSpan = 32>
__device__ __forceinline__ bool volta_warp_needs_fb(bool active, float y, float eb) {
    constexpr float kTau2 = (1.0f / 256.0f) * (1.0f / 256.0f);
    const bool finite_ok  = !active || (isfinite(y) && isfinite(eb));
    const bool ovf_near   = active && finite_ok && volta_bf16_near_ovf_mid(y, eb);
    const bool lane_elig  = active && finite_ok && !ovf_near;
    const bool well       = lane_elig && (eb <= 0.125f * fabsf(y));
    float max_y           = well ? fabsf(y) : 0.0f;
#pragma unroll
    for (int d = LaneSpan >> 1; d > 0; d >>= 1)
        max_y = fmaxf(max_y, __shfl_xor_sync(0xffffffffu, max_y, d));
    const bool valid_scale = (max_y > 0.0f);
    const float inv_max    = valid_scale ? (1.0f / max_y) : 0.0f;
    const bool scale_ok    = valid_scale && isfinite(inv_max) && (inv_max > 0.0f);
    const float y_s        = (lane_elig && scale_ok) ? (fabsf(y) * inv_max) : 0.0f;
    const float eb_s       = (lane_elig && scale_ok) ? (eb * inv_max) : 0.0f;
    float sum_y2           = (well && scale_ok) ? (y_s * y_s) : 0.0f;
#pragma unroll
    for (int d = LaneSpan >> 1; d > 0; d >>= 1)
        sum_y2 += __shfl_xor_sync(0xffffffffu, sum_y2, d);
    const float rms_s = sqrtf(sum_y2 * (1.0f / float(LaneSpan)));

    bool lane_fb = active && (!finite_ok || ovf_near);
    bool gross   = false;
    float raw_ex = 0.0f;
    float b_f    = 0.0f;
    if (lane_elig) {
        if (__builtin_expect(!scale_ok, false)) {
            lane_fb = !volta_bf16_exact_bin(y, eb);
        } else if (__builtin_expect((fabsf(y) > max_y) || !isfinite(y_s) || !isfinite(eb_s),
                                    false)) {
            lane_fb = true;
        } else {
            b_f                = __bfloat162float(common::bf16_rn(y));
            const float e_s    = (1.0002f * (fabsf(b_f - y) + eb)) * inv_max;
            const float y_lo_s = fmaxf(0.0f, y_s - eb_s);
            const float ex_tmp = e_s * e_s - kTau2 * (y_lo_s * y_lo_s);
            if (__builtin_expect(!isfinite(e_s) || !isfinite(ex_tmp), false)) {
                lane_fb = true;
            } else {
                raw_ex = ex_tmp;
                gross  = (y == 0.0f && eb > 0.0f) || (eb_s > 0.0026f * fmaxf(y_s, rms_s));
            }
        }
    }
    float raw_tot_ex   = gross ? 0.0f : raw_ex;
    unsigned any_gross = gross ? 1u : 0u;
#pragma unroll
    for (int d = LaneSpan >> 1; d > 0; d >>= 1) {
        raw_tot_ex += __shfl_xor_sync(0xffffffffu, raw_tot_ex, d);
        any_gross |= __shfl_xor_sync(0xffffffffu, any_gross, d);
    }
    const bool need_exact = scale_ok && (any_gross != 0u || raw_tot_ex > 0.0f);
    if (__builtin_expect(__any_sync(0xffffffffu, need_exact), false)) {
        bool pos_ex = false;
        float ex    = (lane_elig && !lane_fb) ? raw_ex : 0.0f;
        if (need_exact && lane_elig && !lane_fb && (gross || raw_ex > 0.0f)) {
            const bool exact_bin = volta_bf16_exact_bin(y, eb);
            if (gross && !exact_bin) {
                lane_fb = true;
                ex      = 0.0f;
            } else {
                const bool ex_norm = exact_bin && (fabsf(b_f) >= 1.185e-38f);
                ex                 = ex_norm ? fminf(0.0f, raw_ex) : raw_ex;
                pos_ex             = !exact_bin && (ex > 0.0f);
            }
        }
        float tot_ex = ex;
#pragma unroll
        for (int d = LaneSpan >> 1; d > 0; d >>= 1)
            tot_ex += __shfl_xor_sync(0xffffffffu, tot_ex, d);
        if (need_exact && tot_ex > 0.0f && pos_ex) lane_fb = true;
    }
    return lane_fb;
}

template <class Epilogue>
inline constexpr bool volta_epilogue_has_addend_v =
    std::is_same_v<Epilogue, LinearResidualAddEpilogue> ||
    std::is_same_v<Epilogue, LinearBiasEpilogue>;

template <class Epilogue>
__device__ __forceinline__ float volta_epilogue_addend(const Epilogue& epilogue, int row,
                                                       int token) {
    if constexpr (std::is_same_v<Epilogue, LinearResidualAddEpilogue>)
        return epilogue.residual.load(row, token);
    else if constexpr (std::is_same_v<Epilogue, LinearBiasEpilogue>)
        return __bfloat162float(epilogue.bias[row]);
    else
        return 0.0f;
}

// IEEE-754 FP64 -> FP32 round-to-odd (Boldo-Melquiond): guarantees common::bf16_rn(f) is
// bit-for-bit identical to direct FP64 -> BF16 round-to-nearest-even for all 2^64 doubles
// (preventing double rounding at the BF16 overflow midpoint 2^128 - 2^119 and all interior ties),
// while remaining within <= 1 FP32 ULP for FP32 outputs.
__device__ __forceinline__ float volta_f64_to_f32_ro(double v) {
    if (!isfinite(v) || v == 0.0) return static_cast<float>(v);
    const unsigned long long u      = static_cast<unsigned long long>(__double_as_longlong(v));
    const unsigned sign             = static_cast<unsigned>((u >> 32) & 0x80000000ULL);
    const int exp_d                 = int((u >> 52) & 0x7ffULL) - 1023;
    const unsigned long long mant_d = u & 0x000fffffffffffffULL;
    if (exp_d >= 128) return __uint_as_float(sign | 0x7f800000u);
    if (exp_d >= -126) {
        const unsigned m23    = static_cast<unsigned>(mant_d >> 29);
        const unsigned sticky = (mant_d & ((1ULL << 29) - 1ULL)) != 0ULL ? 1u : 0u;
        return __uint_as_float(sign | (static_cast<unsigned>(exp_d + 127) << 23) | (m23 | sticky));
    }
    if (exp_d >= -149) {
        const unsigned long long sig = (1ULL << 52) | mant_d;
        const int sh                 = 29 + (-126 - exp_d);
        const unsigned m23           = static_cast<unsigned>(sig >> sh);
        const unsigned sticky        = (sig & ((1ULL << sh) - 1ULL)) != 0ULL ? 1u : 0u;
        return __uint_as_float(sign | (m23 | sticky));
    }
    return __uint_as_float(sign | 1u);
}

// IEEE-754 Double-Double (hi + lo) -> FP32 round-to-odd: preserves the signed non-overlapping
// tail `lo` whenever `hi` is an exact even FP32 value (including the BF16 overflow midpoint
// 2^128 - 2^119 = 0x7f7f8000) so `common::bf16_rn(f)` matches exact real rounding even when
// |lo| << 0.5 ulp_f64(hi) (e.g. 2^128 - 2^119 - 2^70 or -2^-100 -> 0x7f7f).
__device__ __forceinline__ float volta_dd_to_f32_ro(double hi, double lo) {
    if (isfinite(hi) && isfinite(lo)) {
        const double s = hi + lo;
        if (isfinite(s)) {
            lo = lo - (s - hi);
            hi = s;
        }
    }
    if (!isfinite(hi) || hi == 0.0) return static_cast<float>(hi);
    float f = volta_f64_to_f32_ro(hi);
    if (lo != 0.0 && isfinite(f) && static_cast<double>(f) == hi && f != 0.0f) {
        const unsigned bits = __float_as_uint(f);
        if ((bits & 1u) == 0u) {
            const bool same_sign = ((f > 0.0f) == (lo > 0.0));
            if (same_sign) {
                if ((bits & 0x7fffffffu) < 0x7f7fffffu) f = __uint_as_float(bits + 1u);
            } else if ((bits & 0x7fffffffu) > 1u) {
                f = __uint_as_float(bits - 1u);
            }
        }
    }
    return f;
}

__device__ __forceinline__ double volta_silu_f64(double x) {
    if (!isfinite(x)) return isnan(x) ? x : (x > 0.0 ? x : 0.0);
    if (x >= 0.0) return x / (1.0 + exp(-x));
    const double e = exp(x);
    return (x * e) / (1.0 + e);
}

__device__ __forceinline__ void volta_silu_dd(double x_hi, double x_lo, double& u_hi,
                                              double& u_lo) {
    if (isfinite(x_hi) && isfinite(x_lo)) {
        const double s = x_hi + x_lo;
        if (isfinite(s)) {
            x_lo = x_lo - (s - x_hi);
            x_hi = s;
        }
    }
    if (!isfinite(x_hi)) {
        u_hi = isnan(x_hi) ? x_hi : (x_hi > 0.0 ? x_hi : 0.0);
        u_lo = 0.0;
        return;
    }
    if (x_hi > 40.0) {
        u_hi = x_hi;
        u_lo = x_lo;
        if (x_hi < 745.0) {
            const double e    = exp(-x_hi);
            const double corr = -x_hi * (e / (1.0 + e));
            if (corr != 0.0) volta_dd_add(u_hi, u_lo, corr);
        }
        return;
    }
    if (x_hi < -40.0) {
        if (x_hi > -745.0) {
            const double e = exp(x_hi);
            u_hi           = (x_hi * e) / (1.0 + e);
            u_lo           = (u_hi != 0.0 && x_lo != 0.0) ? (u_hi * (1.0 + 1.0 / x_hi) * x_lo) : 0.0;
        } else {
            u_hi = 0.0;
            u_lo = 0.0;
        }
        return;
    }
    const double sg = (x_hi >= 0.0) ? (1.0 / (1.0 + exp(-x_hi))) : (exp(x_hi) / (1.0 + exp(x_hi)));
    const double qg = (x_hi >= 0.0) ? (exp(-x_hi) / (1.0 + exp(-x_hi))) : (1.0 / (1.0 + exp(x_hi)));
    const double p0 = x_hi * sg;
    const double p1 = fma(x_hi, sg, -p0) + (sg * (1.0 + x_hi * qg)) * x_lo;
    const double s  = p0 + p1;
    u_hi            = s;
    u_lo            = isfinite(s) ? (p1 - (s - p0)) : 0.0;
}

__device__ __forceinline__ float volta_swiglu_dd_to_f32(double g_hi, double g_lo, double u_hi,
                                                        double u_lo) {
    double sg_hi = 0.0, sg_lo = 0.0;
    volta_silu_dd(g_hi, g_lo, sg_hi, sg_lo);
    if (!isfinite(sg_hi) || !isfinite(u_hi)) return volta_f64_to_f32_ro(sg_hi * u_hi);
    const double p0 = sg_hi * u_hi;
    if (!isfinite(p0)) return static_cast<float>(p0);
    const double p1 = fma(sg_hi, u_hi, -p0) + sg_hi * u_lo + sg_lo * u_hi;
    return volta_dd_to_f32_ro(p0, p1);
}

__device__ __forceinline__ float volta_swiglu_f64_to_f32(double g, double u) {
    return volta_swiglu_dd_to_f32(g, 0.0, u, 0.0);
}

template <class Output, class Epilogue>
__device__ __forceinline__ void volta_apply_pair_f64(const Epilogue& epilogue, Output output,
                                                     int row, int token, double gate, double up) {
    if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
        output.store(row, token, volta_swiglu_f64_to_f32(gate, up));
    } else {
        epilogue.apply_pair(output, row, token, volta_f64_to_f32_ro(gate),
                            volta_f64_to_f32_ro(up));
    }
}

__device__ __forceinline__ void volta_swiglu_eval_err_fast(float g, float eb_g, float u, float eb_u,
                                                           float& out_val, float& out_eb) {
    const float p  = common::sigmoid(g);
    const float sg = g * p;
    out_val        = sg * u;
    if (__builtin_expect(!isfinite(g) || !isfinite(u) || !isfinite(eb_g) || !isfinite(eb_u) ||
                             !isfinite(out_val),
                         false)) {
        out_eb = __uint_as_float(0x7f800000u);
        return;
    }
    if (__builtin_expect(g <= -87.0f || (g < 0.0f && (g - 1.002f * eb_g) <= -87.0f), false)) {
        const float pad_g = fmaf(1.001f, eb_g, (2.0f * 1.1920929e-7f) * fabsf(g));
        const float g_hi  = g + pad_g;
        if (sg == 0.0f && isfinite(g_hi) && g_hi <= -115.0f && (fabsf(u) + eb_u) < 1.0e4f) {
            out_eb = 0.0f;
            return;
        }
        out_eb = __uint_as_float(0x7f800000u);
        return;
    }
    // Analytical derivative upper bound on [g - eb_g, g + eb_g] without extra expf calls:
    // max_x |SiLU''(x)| = 0.5 at x=0 -> |SiLU'(x)| <= |SiLU'(g)| + 0.52*eb_g (tight near -1.28),
    // and for x < 0, |SiLU'(x)| <= sigmoid(g)*exp(eb_g)*(1+|g|+eb_g) (tight for g << -2).
    float dsg = 1.102f * eb_g + (4.0f * 1.1920929e-7f) * fabsf(sg);
    if (g < 0.0f && eb_g > 0.0f && eb_g <= 0.1f) {
        const float d_local = fabsf(p * fmaf(g, 1.0f - p, 1.0f)) + 0.52f * eb_g;
        const float d_tail  = p * fmaf(1.12f, eb_g, 1.002f) * (1.0f + fabsf(g) + eb_g);
        const float deriv   = fminf(1.102f, fminf(d_local, d_tail));
        const float tightened =
            fmaf(deriv, eb_g, (6.0f * 1.1920929e-7f) * fabsf(sg) + 2.0e-38f);
        dsg = fminf(dsg, tightened);
    }
    out_eb = dsg * fabsf(u) + (fabsf(sg) + dsg) * eb_u + (2.0f * 1.1920929e-7f) * fabsf(out_val);
}

__device__ __forceinline__ void volta_swiglu_eval_err(float g, float eb_g, float u, float eb_u,
                                                      float& out_val, float& out_eb) {
    const float sg = common::silu(g);
    out_val        = sg * u;
    if (!isfinite(g) || !isfinite(u) || !isfinite(eb_g) || !isfinite(eb_u) || !isfinite(out_val)) {
        out_eb = __uint_as_float(0x7f800000u);
        return;
    }
    // common::silu(x) = x / (1 + expf(-x)) overflows expf(-x) to +Inf (-> -0.0f) for x <= -88.72.
    // Check the cold negative-overflow regime in FP64 so representable products (e.g. silu(-104)
    // * 2^127 or silu(-89) * 1.0) trigger exact FP64 SwiGLU fallback instead of collapsing to 0.
    if (__builtin_expect(g <= -87.0f || (g < 0.0f && (g - 1.002f * eb_g) <= -87.0f), false)) {
        const float pad_g = fmaf(1.001f, eb_g, (2.0f * 1.1920929e-7f) * fabsf(g));
        const float g_hi  = g + pad_g;
        if (sg == 0.0f && isfinite(g_hi) && g_hi <= -87.0f) {
            const double s_max = fabs(volta_silu_f64(static_cast<double>(g_hi)));
            const double u_max = fabs(static_cast<double>(u)) + fabs(static_cast<double>(eb_u));
            const double prod  = 1.01 * s_max * u_max;
            if (isfinite(prod) && prod < 2.0e-41) {
                out_eb = 0.0f;
                return;
            }
        }
        out_eb = __uint_as_float(0x7f800000u);
        return;
    }
    float dsg = 1.102f * eb_g + (4.0f * 1.1920929e-7f) * fabsf(sg);
    if (g < 0.0f && eb_g > 0.0f) {
        const float pad_g = fmaf(1.001f, eb_g, (2.0f * 1.1920929e-7f) * fabsf(g));
        const float g_lo  = g - pad_g;
        const float g_hi  = g + pad_g;
        if (isfinite(g_lo) && isfinite(g_hi)) {
            const float s_lo = common::silu(g_lo);
            const float s_hi = common::silu(g_hi);
            if (isfinite(s_lo) && isfinite(s_hi)) {
                float lo_s = fminf(s_lo, s_hi);
                float hi_s = fmaxf(s_lo, s_hi);
                if (g_lo <= -1.270f && g_hi >= -1.285f) lo_s = fminf(lo_s, -0.27846455f);
                const float s_mag   = fmaxf(fabsf(sg), fmaxf(fabsf(lo_s), fabsf(hi_s)));
                const float int_dsg = fmaxf(0.0f, fmaxf(sg - lo_s, hi_s - sg)) +
                                      (6.0f * 1.1920929e-7f) * s_mag + 2.0e-38f;
                dsg = fminf(dsg, int_dsg);
            }
        }
    }
    out_eb =
        dsg * fabsf(u) + (fabsf(sg) + dsg) * eb_u + (2.0f * 1.1920929e-7f) * fabsf(out_val);
}

// Per-token subgroup L2 check for HMMA m8n8k4 fragment layout (lanes sharing (lane & 17) hold
// 8 rows of the same token for !Paired, or 4 SwiGLU pairs on qp < 2 for Paired).
template <bool Paired>
__device__ __forceinline__ bool volta_frag_tok_needs_fb(bool active, float y, float eb) {
    constexpr float kTau2 = (1.0f / 256.0f) * (1.0f / 256.0f);
    const bool finite_ok  = !active || (isfinite(y) && isfinite(eb));
    const bool ovf_near   = active && finite_ok && volta_bf16_near_ovf_mid(y, eb);
    const bool lane_elig  = active && finite_ok && !ovf_near;
    const bool exact_bin  = !active || (lane_elig && volta_bf16_exact_bin(y, eb));
    const bool well       = lane_elig && (eb <= 0.125f * fabsf(y));
    float max_y           = well ? fabsf(y) : 0.0f;
    max_y                 = fmaxf(max_y, __shfl_xor_sync(0xffffffffu, max_y, 2));
    max_y                 = fmaxf(max_y, __shfl_xor_sync(0xffffffffu, max_y, 4));
    if constexpr (!Paired) max_y = fmaxf(max_y, __shfl_xor_sync(0xffffffffu, max_y, 8));
    const bool valid_scale = (max_y > 0.0f);
    const float inv_max    = valid_scale ? (1.0f / max_y) : 0.0f;
    const bool scale_ok    = valid_scale && isfinite(inv_max) && (inv_max > 0.0f);
    const float y_s        = (lane_elig && scale_ok) ? (fabsf(y) * inv_max) : 0.0f;
    const float eb_s       = (lane_elig && scale_ok) ? (eb * inv_max) : 0.0f;
    float sum_y2           = (well && scale_ok) ? (y_s * y_s) : 0.0f;
    sum_y2 += __shfl_xor_sync(0xffffffffu, sum_y2, 2);
    sum_y2 += __shfl_xor_sync(0xffffffffu, sum_y2, 4);
    if constexpr (!Paired) sum_y2 += __shfl_xor_sync(0xffffffffu, sum_y2, 8);
    constexpr float kInvCount = Paired ? (1.0f / 4.0f) : (1.0f / 8.0f);
    const float rms_s         = sqrtf(sum_y2 * kInvCount);
    const bool scale_ovf =
        lane_elig && scale_ok && ((fabsf(y) > max_y) || !isfinite(y_s) || !isfinite(eb_s));
    bool lane_fb =
        active &&
        (!finite_ok || ovf_near || scale_ovf ||
         (!scale_ok ? !exact_bin
                    : (!exact_bin &&
                       ((y == 0.0f && eb > 0.0f) || (eb_s > 0.0026f * fmaxf(y_s, rms_s))))));

    const bool kept = lane_elig && scale_ok && !lane_fb;
    float ex        = 0.0f;
    if (kept) {
        const float b_f    = __bfloat162float(common::bf16_rn(y));
        const float e_s    = (1.0002f * (fabsf(b_f - y) + eb)) * inv_max;
        const float y_lo_s = fmaxf(0.0f, y_s - eb_s);
        const float raw_ex = e_s * e_s - kTau2 * (y_lo_s * y_lo_s);
        if (__builtin_expect(!isfinite(e_s) || !isfinite(raw_ex), false)) {
            lane_fb = true;
        } else {
            const bool ex_norm = exact_bin && (fabsf(b_f) >= 1.185e-38f);
            ex                 = ex_norm ? fminf(0.0f, raw_ex) : raw_ex;
        }
    }
    float tot_ex = ex;
    tot_ex += __shfl_xor_sync(0xffffffffu, tot_ex, 2);
    tot_ex += __shfl_xor_sync(0xffffffffu, tot_ex, 4);
    if constexpr (!Paired) tot_ex += __shfl_xor_sync(0xffffffffu, tot_ex, 8);
    if (__builtin_expect(scale_ok && tot_ex > 0.0f, false)) {
        if (lane_elig && !exact_bin && ex > 0.0f) lane_fb = true;
    }
    return lane_fb;
}

// Scale-invariant warp-collective post-BF16 L2 check for vec8 finishers (32 lanes x 8 rows = 256 rows).
// Rounds each y[j] to BF16 once into out_packed (uint4 of 4 bf16x2 words), runs an exact single-pass
// unnormalized fast-accept on normal FP32 warps (zero div/sqrt/FP64/second-pass), and falls back to
// the full scale-invariant 2-pass exact-bin check on extreme exponents or borderline warps.
__device__ __forceinline__ unsigned volta_warp_vec8_bad_bits(bool in_bounds, const float (&y)[8],
                                                             const float (&eb)[8],
                                                             uint4& out_packed) {
    constexpr float kTau2  = (1.0f / 256.0f) * (1.0f / 256.0f);
    constexpr float kGross = 0.0026f;
    out_packed             = uint4{};
    float bfv[8]{};
    bool fast_ok   = true;
    float well_y2  = 0.0f;
    float need_eb  = 0.0f;
    float raw_ex_u = 0.0f;
    if (in_bounds) {
        const __nv_bfloat162 p0 = common::bf16x2_rn(y[0], y[1]);
        const __nv_bfloat162 p1 = common::bf16x2_rn(y[2], y[3]);
        const __nv_bfloat162 p2 = common::bf16x2_rn(y[4], y[5]);
        const __nv_bfloat162 p3 = common::bf16x2_rn(y[6], y[7]);
        out_packed.x            = *reinterpret_cast<const unsigned*>(&p0);
        out_packed.y            = *reinterpret_cast<const unsigned*>(&p1);
        out_packed.z            = *reinterpret_cast<const unsigned*>(&p2);
        out_packed.w            = *reinterpret_cast<const unsigned*>(&p3);
        const float2 bf0        = common::bf16x2_bits_to_float2(out_packed.x);
        const float2 bf1        = common::bf16x2_bits_to_float2(out_packed.y);
        const float2 bf2        = common::bf16x2_bits_to_float2(out_packed.z);
        const float2 bf3        = common::bf16x2_bits_to_float2(out_packed.w);
        bfv[0] = bf0.x; bfv[1] = bf0.y; bfv[2] = bf1.x; bfv[3] = bf1.y;
        bfv[4] = bf2.x; bfv[5] = bf2.y; bfv[6] = bf3.x; bfv[7] = bf3.y;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ay = fabsf(y[j]);
            const float ej = eb[j];
            if (!(ay <= 1.0e12f && ej >= 0.0f && ej <= 1.0e12f) || (ay == 0.0f && ej > 0.0f)) {
                fast_ok = false;
            }
            if (ej <= 0.125f * ay) well_y2 = fmaf(ay, ay, well_y2);
            if (ej > kGross * ay) need_eb = fmaxf(need_eb, ej);
            const float e_j  = 1.0002f * (fabsf(bfv[j] - y[j]) + ej);
            const float e_sq = (e_j > 0.0f) ? fmaxf(e_j * e_j, 1.0e-36f) : 0.0f;
            const float y_lo = fmaxf(0.0f, ay - ej);
            raw_ex_u += fmaf(-kTau2, y_lo * y_lo, e_sq);
        }
    }
    const bool all_fast_ok = __all_sync(0xffffffffu, fast_ok);
    if (__builtin_expect(all_fast_ok, true)) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            well_y2 += __shfl_xor_sync(0xffffffffu, well_y2, d);
            need_eb = fmaxf(need_eb, __shfl_xor_sync(0xffffffffu, need_eb, d));
            raw_ex_u += __shfl_xor_sync(0xffffffffu, raw_ex_u, d);
        }
        // Soundness: need_eb^2 <= 0.998*(kGross^2/256)*well_y2 proves need_eb < kGross*rms_well
        // (and for every !well element, |y| < 8*eb < 0.021*rms_well < max_well_y); raw_ex_u <=
        // -5e-4*kTau2*well_y2 exceeds worst-case 256-term FP32 sum rounding (<= 3.4e-10*well_y2) by >20x.
        if (__builtin_expect(
                well_y2 >= 1.0e-12f && isfinite(well_y2) &&
                    (need_eb * need_eb <= (0.998f * kGross * kGross * (1.0f / 256.0f)) * well_y2) &&
                    (raw_ex_u <= -(5.0e-4f * kTau2) * well_y2),
                true)) {
            return 0u;
        }
    }

    unsigned elig_mask = 0u;
    unsigned well_mask = 0u;
    float max_y        = 0.0f;
    if (in_bounds) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (isfinite(y[j]) && isfinite(eb[j]) && !volta_bf16_near_ovf_mid(y[j], eb[j])) {
                elig_mask |= (1u << j);
                const float ay = fabsf(y[j]);
                if (eb[j] <= 0.125f * ay) {
                    well_mask |= (1u << j);
                    max_y = fmaxf(max_y, ay);
                }
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) max_y = fmaxf(max_y, __shfl_xor_sync(0xffffffffu, max_y, d));
    const float inv_max = (max_y > 0.0f) ? (1.0f / max_y) : 0.0f;
    if (__builtin_expect(max_y == 0.0f || !isfinite(inv_max) || inv_max == 0.0f, false)) {
        if (!in_bounds) return 0u;
        unsigned bad = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((elig_mask & (1u << j)) == 0u || !volta_bf16_exact_bin(y[j], eb[j]))
                bad |= (1u << j);
        }
        return bad;
    }
    float sum_y2 = 0.0f;
    if (in_bounds) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((well_mask & (1u << j)) != 0u) {
                const float y_s = fabsf(y[j]) * inv_max;
                sum_y2 += y_s * y_s;
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum_y2 += __shfl_xor_sync(0xffffffffu, sum_y2, d);
    const float rms_s = sqrtf(sum_y2 * (1.0f / 256.0f));

    unsigned bad_bits   = 0u;
    unsigned gross_bits = 0u;
    float raw_tot_ex    = 0.0f;
    float raw_ex_v[8]{};
    if (in_bounds) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((elig_mask & (1u << j)) == 0u) {
                bad_bits |= (1u << j);
                continue;
            }
            const float y_s  = fabsf(y[j]) * inv_max;
            const float eb_s = eb[j] * inv_max;
            if (__builtin_expect((fabsf(y[j]) > max_y) || !isfinite(y_s) || !isfinite(eb_s),
                                 false)) {
                bad_bits |= (1u << j);
                continue;
            }
            const float e_s    = (1.0002f * (fabsf(bfv[j] - y[j]) + eb[j])) * inv_max;
            const float y_lo_s = fmaxf(0.0f, y_s - eb_s);
            const float ex_tmp = e_s * e_s - kTau2 * (y_lo_s * y_lo_s);
            if (__builtin_expect(!isfinite(e_s) || !isfinite(ex_tmp), false)) {
                bad_bits |= (1u << j);
                continue;
            }
            raw_ex_v[j] = ex_tmp;
            if ((y[j] == 0.0f && eb[j] > 0.0f) || (eb_s > kGross * fmaxf(y_s, rms_s))) {
                gross_bits |= (1u << j);
            } else {
                raw_tot_ex += ex_tmp;
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        raw_tot_ex += __shfl_xor_sync(0xffffffffu, raw_tot_ex, d);
    const bool need_exact = __any_sync(0xffffffffu, gross_bits != 0u) || (raw_tot_ex > 0.0f);
    if (__builtin_expect(!need_exact, true)) return in_bounds ? bad_bits : 0u;

    unsigned pos_ex_bits = 0u;
    float tot_ex         = 0.0f;
    if (in_bounds) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((bad_bits & (1u << j)) != 0u) continue;
            const bool is_gross = (gross_bits & (1u << j)) != 0u;
            const float raw_ex  = raw_ex_v[j];
            if (is_gross || raw_ex > 0.0f) {
                const bool exb = volta_bf16_exact_bin(y[j], eb[j]);
                if (is_gross && !exb) {
                    bad_bits |= (1u << j);
                    continue;
                }
                const bool ex_norm = exb && (fabsf(bfv[j]) >= 1.185e-38f);
                const float ex     = ex_norm ? fminf(0.0f, raw_ex) : raw_ex;
                tot_ex += ex;
                if (!exb && ex > 0.0f) pos_ex_bits |= (1u << j);
            } else {
                tot_ex += raw_ex;
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) tot_ex += __shfl_xor_sync(0xffffffffu, tot_ex, d);
    if (__builtin_expect(tot_ex > 0.0f, false)) {
        bad_bits |= pos_ex_bits;
    }
    return in_bounds ? bad_bits : 0u;
}

// Convert 8 BF16s scaled by 64 (2^6) to FP16 via SWAR exponent addition (+0x0300 per lane).
// Exact for every BF16 in {±0} U [2^-23, 1020] ([0x3400, 0x447f]). Tracks max magnitude bits
// (mx >= 0x4480u flags overflow/Inf/NaN), SWAR underflow bits (bit 15/31 set iff 0 < |x| < 2^-23),
// and scaled L1 norm (unscaled ||x||_1 = sum_l1_64 * (1/64)).
__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64(uint4 raw, unsigned& under_acc,
                                                                   unsigned& max_bits,
                                                                   float& sum_l1_64) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        sum_l1_64 += fabsf(fv.x) + fabsf(fv.y);
        dst[j] = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_l2(uint4 raw,
                                                                       unsigned& under_acc,
                                                                       unsigned& max_bits,
                                                                       float& sum_sq_64) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
    float s0  = 0.0f;
    float s1  = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        s0                = fmaf(fv.x, fv.x, s0);
        s1                = fmaf(fv.y, fv.y, s1);
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    sum_sq_64 += s0 + s1;
    return out;
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_nol1(uint4 raw,
                                                                        unsigned& under_acc,
                                                                        unsigned& max_bits) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

// Convert 8 BF16s scaled by 64 (2^6) to FP16 while tracking max magnitude bits, scaled L1 norm,
// and exact unscaled conversion error L1 (only evaluated on the cold underflow branch).
__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_stats(uint4 raw,
                                                                         unsigned& max_bits,
                                                                         float& sum_l1_64,
                                                                         float& err_l1) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        sum_l1_64 += fabsf(fv.x) + fabsf(fv.y);
        const half2 h     = __floats2half2_rn(fv.x, fv.y);
        dst[j]            = h;
        if (__builtin_expect((((m + 0x7fff7fffu) & ~(m + 0x4c004c00u)) & 0x80008000u) != 0u,
                             false)) {
            const float2 orig = common::bf16x2_bits_to_float2(w);
            const float2 rep  = __half22float2(h);
            err_l1 += fabsf(orig.x - rep.x * (1.0f / 64.0f)) +
                      fabsf(orig.y - rep.y * (1.0f / 64.0f));
        }
    }
    return out;
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_notrack(uint4 raw) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned ws = words[j] + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

// Cold-path warp-cooperative coalesced scan for scaled64 BF16->FP16 tokens (mx < 0x4480u):
// computes exact ||x||_1 and ||x - fl_fp16(64*x)/64||_1 (rounded up conservatively by 1.001x)
// so benign tiny channels (~1e-8) or isolated outlier channels do not trigger false FP64 fallbacks.
__device__ __forceinline__ void volta_scan_scaled64_stats(const __nv_bfloat16* x_tok, int k,
                                                          float& x_l1_out, float& err_l1_out) {
    const int lane    = threadIdx.x & 31;
    const int vecs    = k >> 3;
    const auto* x_u4  = reinterpret_cast<const uint4*>(x_tok);
    float l1          = 0.0f;
    float err_l1      = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 raw         = __ldg(x_u4 + v);
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w = words[j];
            const float2 f   = common::bf16x2_bits_to_float2(w);
            l1 += fabsf(f.x) + fabsf(f.y);
            const unsigned m = w & 0x7fff7fffu;
            if (__builtin_expect((((m + 0x7fff7fffu) & ~(m + 0x4c004c00u)) & 0x80008000u) != 0u,
                                 false)) {
                const half2 h    = __floats2half2_rn(f.x * 64.0f, f.y * 64.0f);
                const float2 rep = __half22float2(h);
                err_l1 += fabsf(f.x - rep.x * (1.0f / 64.0f)) +
                          fabsf(f.y - rep.y * (1.0f / 64.0f));
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        l1 += __shfl_xor_sync(0xffffffffu, l1, d);
        err_l1 += __shfl_xor_sync(0xffffffffu, err_l1, d);
    }
    x_l1_out   = l1 * 1.001f;
    err_l1_out = err_l1 * 1.001f;
}

// Cooperative CTA-wide prologue scan of BF16 activation slice [k_begin, k_end) for `tokens` tokens.
// Computes max magnitude bits, scaled64 ||64*x||_2^2, and exact underflow-proof ||x - x_hat||_1
// so inner HMMA loops run pure scaled64_notrack (0 per-chunk norm/max/underflow instructions)
// and avoid pessimistic sqrt(K)*2^-23 underflow inflation on benign tiny channels.
template <int Threads>
__device__ __forceinline__ void volta_scan_scaled64_slice_block(
    const __nv_bfloat16* __restrict__ x, int k_stride, int k_begin, int k_end, int tokens,
    unsigned* __restrict__ s_max, float* __restrict__ s_xsq, float* __restrict__ s_xerr_l1) {
    static_assert(Threads >= 32 && (Threads & 31) == 0);
    constexpr int kWarps = Threads / 32;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int v0         = k_begin >> 3;
    const int v1         = k_end >> 3;

    if (tokens >= kWarps) {
        // 1 warp per token (e.g., M=4 on 4-warp CTAs): zero inter-warp sync and zero branches in
        // the hot scan loop; exact underflow ||x - x_hat||_1 only rescans when under_acc != 0.
        for (int t = warp; t < tokens; t += kWarps) {
            const auto* x_u4   = reinterpret_cast<const uint4*>(x + std::int64_t(t) * k_stride);
            unsigned mx        = 0u;
            unsigned under_acc = 0u;
            float sq0          = 0.0f;
            float sq1          = 0.0f;
            for (int v = v0 + lane; v < v1; v += 32) {
                const uint4 raw         = __ldg(x_u4 + v);
                const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned w  = words[j];
                    const unsigned m  = w & 0x7fff7fffu;
                    mx                = max(mx, max(m & 0xffffu, m >> 16));
                    under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
                    const unsigned ws = w + 0x03000300u;
                    const float2 fv   = common::bf16x2_bits_to_float2(ws);
                    sq0               = fmaf(fv.x, fv.x, sq0);
                    sq1               = fmaf(fv.y, fv.y, sq1);
                }
            }
            float err_l1 = 0.0f;
            if (__builtin_expect(__any_sync(0xffffffffu, (under_acc & 0x80008000u) != 0u), false)) {
                for (int v = v0 + lane; v < v1; v += 32) {
                    const uint4 raw         = __ldg(x_u4 + v);
                    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned w = words[j];
                        const unsigned m = w & 0x7fff7fffu;
                        if ((((m + 0x7fff7fffu) & ~(m + 0x4c004c00u)) & 0x80008000u) != 0u) {
                            const float2 orig = common::bf16x2_bits_to_float2(w);
                            const half2 h     = __floats2half2_rn(orig.x * 64.0f, orig.y * 64.0f);
                            const float2 rep  = __half22float2(h);
                            err_l1 += fabsf(orig.x - rep.x * (1.0f / 64.0f)) +
                                      fabsf(orig.y - rep.y * (1.0f / 64.0f));
                        }
                    }
                }
            }
            float sq = (sq0 + sq1) * 1.002f;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                mx = max(mx, __shfl_down_sync(0xffffffffu, mx, d));
                sq += __shfl_down_sync(0xffffffffu, sq, d);
                err_l1 += __shfl_down_sync(0xffffffffu, err_l1, d);
            }
            if (lane == 0) {
                s_max[t]     = mx;
                s_xsq[t]     = sq;
                s_xerr_l1[t] = err_l1 * 1.002f;
            }
        }
        return;
    }

    __shared__ unsigned w_max[kWarps];
    __shared__ float w_xsq[kWarps];
    __shared__ float w_err[kWarps];
    for (int t = 0; t < tokens; ++t) {
        const auto* x_u4   = reinterpret_cast<const uint4*>(x + std::int64_t(t) * k_stride);
        unsigned mx        = 0u;
        unsigned under_acc = 0u;
        float sq0          = 0.0f;
        float sq1          = 0.0f;
        for (int v = v0 + tid; v < v1; v += Threads) {
            const uint4 raw         = __ldg(x_u4 + v);
            const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned w  = words[j];
                const unsigned m  = w & 0x7fff7fffu;
                mx                = max(mx, max(m & 0xffffu, m >> 16));
                under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
                const unsigned ws = w + 0x03000300u;
                const float2 fv   = common::bf16x2_bits_to_float2(ws);
                sq0               = fmaf(fv.x, fv.x, sq0);
                sq1               = fmaf(fv.y, fv.y, sq1);
            }
        }
        float err_l1 = 0.0f;
        if (__builtin_expect(__any_sync(0xffffffffu, (under_acc & 0x80008000u) != 0u), false)) {
            for (int v = v0 + tid; v < v1; v += Threads) {
                const uint4 raw         = __ldg(x_u4 + v);
                const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned w = words[j];
                    const unsigned m = w & 0x7fff7fffu;
                    if ((((m + 0x7fff7fffu) & ~(m + 0x4c004c00u)) & 0x80008000u) != 0u) {
                        const float2 orig = common::bf16x2_bits_to_float2(w);
                        const half2 h     = __floats2half2_rn(orig.x * 64.0f, orig.y * 64.0f);
                        const float2 rep  = __half22float2(h);
                        err_l1 += fabsf(orig.x - rep.x * (1.0f / 64.0f)) +
                                  fabsf(orig.y - rep.y * (1.0f / 64.0f));
                    }
                }
            }
        }
        float sq = (sq0 + sq1) * 1.002f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            mx = max(mx, __shfl_down_sync(0xffffffffu, mx, d));
            sq += __shfl_down_sync(0xffffffffu, sq, d);
            err_l1 += __shfl_down_sync(0xffffffffu, err_l1, d);
        }
        if (lane == 0) {
            w_max[warp] = mx;
            w_xsq[warp] = sq;
            w_err[warp] = err_l1;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned b_mx = 0u;
            float b_sq    = 0.0f;
            float b_err   = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                b_mx = max(b_mx, w_max[w]);
                b_sq += w_xsq[w];
                b_err += w_err[w];
            }
            s_max[t]     = b_mx;
            s_xsq[t]     = b_sq;
            s_xerr_l1[t] = b_err * 1.002f;
        }
        if (t + 1 < tokens) __syncthreads();
    }
}

// Exact overflow/underflow-safe conversion error bound |(x - x_hat) . w_real| using both L1*Linf
// and L2*L2 (||dx||_2 <= ||dx||_1): min(kWMax, 256 * ||w_fp16||_2) * |wf| * ||dx||_1.
__device__ __forceinline__ float volta_scaled64_under_eb(float err_l1, float w_l2, float wf_abs,
                                                         float w_max) {
    if (__builtin_expect(err_l1 <= 0.0f || w_l2 <= 0.0f || wf_abs <= 0.0f, true)) return 0.0f;
    const double d = static_cast<double>(err_l1) *
                     fmin(static_cast<double>(w_max), 256.0 * static_cast<double>(w_l2)) *
                     static_cast<double>(wf_abs);
    if (!isfinite(d) || d > 3.0e38) return __uint_as_float(0x7f800000u);
    return fmaxf(static_cast<float>(d), 2.0e-38f);
}

// Exponent-safe scale composition: fast FP32 path when intermediate stays in normal FP32 range,
// FP64 fallback on intermediate overflow or subnormal/zero underflow before applying row_scale.
__device__ __forceinline__ float volta_apply_scales_safe(float acc, float factor, float wf) {
    const float mid   = acc * factor;
    const unsigned mb = __float_as_uint(mid) & 0x7f800000u;
    if (__builtin_expect((mb != 0u && mb != 0x7f800000u) || acc == 0.0f, true)) {
        return mid * wf;
    }
    return static_cast<float>((static_cast<double>(acc) * static_cast<double>(factor)) *
                              static_cast<double>(wf));
}

__device__ __forceinline__ float volta_apply_scales_safe_256(float acc, float inv_scale, float wf) {
    const float s1     = acc * 256.0f;
    const float mid    = s1 * inv_scale;
    const unsigned s1b = __float_as_uint(s1) & 0x7f800000u;
    const unsigned mb  = __float_as_uint(mid) & 0x7f800000u;
    if (__builtin_expect((s1b != 0u && s1b != 0x7f800000u && mb != 0u && mb != 0x7f800000u) ||
                             acc == 0.0f,
                         true)) {
        return mid * wf;
    }
    return static_cast<float>(
        ((static_cast<double>(acc) * 256.0) * static_cast<double>(inv_scale)) *
        static_cast<double>(wf));
}

// Guard against final FP32 projection underflow (zero or subnormal when raw_acc*wf != 0) or
// FP32 error-bound underflow to 0 when nonzero operands exist, preventing silent zero acceptance
// before multiplicative or nonlinear fused epilogues (SwiGLU, GDN causal conv).
__device__ __forceinline__ float volta_guard_proj_underflow(float val, float raw_acc, float wf,
                                                            bool nonzero_support, float eb) {
    if (__builtin_expect(!isfinite(val) || !isfinite(eb), false))
        return __uint_as_float(0x7f800000u);
    if (__builtin_expect(
            wf != 0.0f &&
                ((raw_acc != 0.0f && fabsf(val) < 1.18e-38f) || (nonzero_support && eb <= 0.0f)),
            false)) {
        return __uint_as_float(0x7f800000u);
    }
    return eb;
}

template <class Operands>
__device__ __forceinline__ double volta_correct_f64(Operands p, int row, int token, double value,
                                                    const VoltaActivationResiduals& residuals) {
    const int begin = token * p.k;
    for (unsigned i = 0; i < residuals.count; ++i) {
        const int k = residuals.index[i] - begin;
        if (k >= 0 && k < p.k) {
            value = fma(static_cast<double>(residuals.value[i]),
                        static_cast<double>(volta_weight(p, row, k)), value);
        }
    }
    return value;
}

__device__ __forceinline__ double volta_correct_predecoded_f64(
    const half* __restrict__ weights, int k_dim, int row, int token, double value,
    const VoltaActivationResiduals& residuals) {
    const int begin       = token * k_dim;
    const auto* w_row     = weights + std::int64_t(row) * k_dim;
    for (unsigned i = 0; i < residuals.count; ++i) {
        const int k = residuals.index[i] - begin;
        if (k >= 0 && k < k_dim) {
            value = fma(static_cast<double>(residuals.value[i]),
                        static_cast<double>(__half2float(__ldg(w_row + k))), value);
        }
    }
    return value;
}

// Warp-cooperative exact exponent-binned FP64 fallback dot product (0 SMEM, 0 LOCAL, 0 STACK).
// Computes exact (dot * wf + extra_add) with 32-bin Knuth TwoSum double-double accumulation
// covering the full finite BF16*FP8/NVFP4*BF16 exponent range [2^-276, 2^266], folding extra_add
// in its exponent bin so residual/history cancellation never loses low-order bits.
template <class Operands>
__device__ __forceinline__ void volta_fallback_dot_dd_f64(Operands p, int row, int token,
                                                          double extra_add, double& out_hi,
                                                          double& out_lo,
                                                          double* out_err = nullptr,
                                                          bool force_binned = false) {
    const int lane           = threadIdx.x & 31;
    const std::int64_t tbase = std::int64_t(token) * p.k;
    const bool fp8_vec16     = (!volta_nvfp4_v<Operands>) && ((p.k & 15) == 0);
    if constexpr (!volta_nvfp4_v<Operands>) {
        if (fp8_vec16) {
            const int groups = p.k >> 4;
            const double wf  = static_cast<double>(volta_weight_factor(p, row)) * 256.0;
            if (!force_binned) {
                double sum     = 0.0;
                double abs_sum = 0.0;
#pragma unroll 1
                for (int g = lane; g < groups; g += 32) {
                    const unsigned* cptr;
                    if constexpr (volta_packed_v<Operands>) {
                        cptr = reinterpret_cast<const unsigned*>(
                            p.codes + volta_qpn_fragment(row, g, p.k) * 16);
                    } else {
                        cptr = reinterpret_cast<const unsigned*>(
                            p.codes + std::int64_t(row) * p.k + g * 16);
                    }
                    const auto* xptr = reinterpret_cast<const uint2*>(p.x + tbase + g * 16);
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
                        const double p0 = double(a0.x) * double(w0.x);
                        const double p1 = double(a0.y) * double(w0.y);
                        const double p2 = double(a1.x) * double(w1.x);
                        const double p3 = double(a1.y) * double(w1.y);
                        sum += (p0 + p1) + (p2 + p3);
                        abs_sum += (fabs(p0) + fabs(p1)) + (fabs(p2) + fabs(p3));
                    }
                }
                const double tot_sum  = volta_warp_reduce_sum_f64(sum);
                const double tot_abs  = volta_warp_reduce_sum_f64(abs_sum);
                const double scaled_s = tot_sum * wf;
                const double scaled_a = tot_abs * fabs(wf);
                const double final_s  = scaled_s + extra_add;
                const double final_a  = scaled_a + fabs(extra_add);
                constexpr double kBf16OvfMid = 0x1.ffp+127; // exact 2^128 - 2^119 (0x7f7f8000)
                const double f_err           = final_a * (static_cast<double>(p.k + 2) * 1.15e-16);
                const bool crosses_ovf =
                    (fabs(final_s) + 2.0 * f_err >= kBf16OvfMid) &&
                    (fabs(final_s) - 2.0 * f_err <= kBf16OvfMid);
                if (__builtin_expect(
                        isfinite(scaled_s) && isfinite(scaled_a) && isfinite(final_s) &&
                            isfinite(final_a) && !crosses_ovf &&
                            (final_a == 0.0 ||
                             final_a * (static_cast<double>(p.k + 2) * 1.12e-11) <= fabs(final_s)),
                        true)) {
                    out_hi = final_s;
                    out_lo = 0.0;
                    if (out_err) *out_err = f_err;
                    return;
                }
            }
            unsigned lane_bins = 0u;
            unsigned nf_flags  = 0u;
#pragma unroll 1
            for (int g = lane; g < groups; g += 32) {
                const unsigned* cptr;
                if constexpr (volta_packed_v<Operands>) {
                    cptr = reinterpret_cast<const unsigned*>(
                        p.codes + volta_qpn_fragment(row, g, p.k) * 16);
                } else {
                    cptr = reinterpret_cast<const unsigned*>(
                        p.codes + std::int64_t(row) * p.k + g * 16);
                }
                const auto* xptr = reinterpret_cast<const uint2*>(p.x + tbase + g * 16);
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const unsigned cword = __ldg(cptr + i);
                    const uint2 xpair    = __ldg(xptr + i);
                    const half2 h0  = volta_fp8_unscaled(cword & 255u, (cword >> 8) & 255u);
                    const half2 h1  = volta_fp8_unscaled((cword >> 16) & 255u, (cword >> 24) & 255u);
                    const float2 w0 = __half22float2(h0);
                    const float2 w1 = __half22float2(h1);
                    const float2 a0 = common::bf16x2_bits_to_float2(xpair.x);
                    const float2 a1 = common::bf16x2_bits_to_float2(xpair.y);
                    const double pr[4]{double(a0.x) * double(w0.x), double(a0.y) * double(w0.y),
                                       double(a1.x) * double(w1.x), double(a1.y) * double(w1.y)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (!isfinite(pr[j]))
                            nf_flags |= isnan(pr[j]) ? 1u : (pr[j] > 0.0 ? 2u : 4u);
                        else if (pr[j] != 0.0)
                            lane_bins |= (1u << volta_exp_bin_f64(pr[j]));
                    }
                }
            }
            nf_flags = volta_warp_or_u32(nf_flags);
            if (nf_flags != 0u) {
                if ((nf_flags & 1u) != 0u || nf_flags == 6u) {
                    out_hi = static_cast<double>(__int_as_float(0x7fc00000));
                    out_lo = 0.0;
                    if (out_err) *out_err = 0.0;
                    return;
                }
                const double inf_v = (nf_flags & 2u) != 0u
                                         ? __longlong_as_double(0x7ff0000000000000ULL)
                                         : __longlong_as_double(0xfff0000000000000ULL);
                out_hi             = inf_v * wf + extra_add;
                out_lo             = 0.0;
                if (out_err) *out_err = 0.0;
                return;
            }
            unsigned used_bins = volta_warp_or_u32(lane_bins);
            if (used_bins == 0u) {
                out_hi = 0.0 * wf + extra_add;
                out_lo = 0.0;
                if (out_err) *out_err = 0.0;
                return;
            }
            const bool scale_in_loop = isfinite(wf) && wf != 0.0 && isfinite(extra_add);
            bool extra_folded        = !scale_in_loop || (extra_add == 0.0);
            const int extra_bin      = extra_folded ? -1 : volta_exp_bin_f64(extra_add);
            double hi = 0.0, lo = 0.0;
#pragma unroll 1
            while (used_bins != 0u) {
                const int b = 31 - __clz(used_bins);
                used_bins &= ~(1u << b);
                double bsum = 0.0;
#pragma unroll 1
                for (int g = lane; g < groups; g += 32) {
                    const unsigned* cptr;
                    if constexpr (volta_packed_v<Operands>) {
                        cptr = reinterpret_cast<const unsigned*>(
                            p.codes + volta_qpn_fragment(row, g, p.k) * 16);
                    } else {
                        cptr = reinterpret_cast<const unsigned*>(
                            p.codes + std::int64_t(row) * p.k + g * 16);
                    }
                    const auto* xptr = reinterpret_cast<const uint2*>(p.x + tbase + g * 16);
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
                        const double pr[4]{double(a0.x) * double(w0.x), double(a0.y) * double(w0.y),
                                           double(a1.x) * double(w1.x), double(a1.y) * double(w1.y)};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (pr[j] != 0.0 && volta_exp_bin_f64(pr[j]) == b) bsum += pr[j];
                        }
                    }
                }
                bsum = volta_warp_reduce_sum_f64(bsum);
                if (bsum != 0.0) {
                    if (scale_in_loop) {
                        const double sb     = bsum * wf;
                        const double sb_err = isfinite(sb) ? fma(bsum, wf, -sb) : 0.0;
                        const int sbin      = volta_exp_bin_f64(sb);
                        if (!extra_folded && extra_bin > sbin) {
                            volta_dd_add(hi, lo, extra_add);
                            extra_folded = true;
                        }
                        volta_dd_add(hi, lo, sb);
                        if (sb_err != 0.0) volta_dd_add(hi, lo, sb_err);
                        if (!extra_folded && extra_bin == sbin) {
                            volta_dd_add(hi, lo, extra_add);
                            extra_folded = true;
                        }
                    } else {
                        volta_dd_add(hi, lo, bsum);
                    }
                }
            }
            if (scale_in_loop) {
                if (!extra_folded) volta_dd_add(hi, lo, extra_add);
                out_hi = hi;
                out_lo = lo;
            } else {
                out_hi = (hi + lo) * wf + extra_add;
                out_lo = 0.0;
            }
            if (out_err) *out_err = 0.0;
            return;
        }
    }
    const double wf = static_cast<double>(volta_weight_factor(p, row));
    if (!force_binned) {
        double sum     = 0.0;
        double abs_sum = 0.0;
#pragma unroll 1
        for (int k = lane; k < p.k; k += 32) {
            const double prod = static_cast<double>(__bfloat162float(p.x[tbase + k])) *
                                static_cast<double>(volta_weight(p, row, k));
            sum += prod;
            abs_sum += fabs(prod);
        }
        const double tot_sum  = volta_warp_reduce_sum_f64(sum);
        const double tot_abs  = volta_warp_reduce_sum_f64(abs_sum);
        const double scaled_s = tot_sum * wf;
        const double scaled_a = tot_abs * fabs(wf);
        const double final_s  = scaled_s + extra_add;
        const double final_a  = scaled_a + fabs(extra_add);
        constexpr double kBf16OvfMid = 0x1.ffp+127; // exact 2^128 - 2^119 (0x7f7f8000)
        const double f_err           = final_a * (static_cast<double>(p.k + 2) * 1.15e-16);
        const bool crosses_ovf =
            (fabs(final_s) + 2.0 * f_err >= kBf16OvfMid) &&
            (fabs(final_s) - 2.0 * f_err <= kBf16OvfMid);
        if (__builtin_expect(
                isfinite(scaled_s) && isfinite(scaled_a) && isfinite(final_s) &&
                    isfinite(final_a) && !crosses_ovf &&
                    (final_a == 0.0 ||
                     final_a * (static_cast<double>(p.k + 2) * 1.12e-11) <= fabs(final_s)),
                true)) {
            out_hi = final_s;
            out_lo = 0.0;
            if (out_err) *out_err = f_err;
            return;
        }
    }
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
#pragma unroll 1
    for (int k = lane; k < p.k; k += 32) {
        const double prod = static_cast<double>(__bfloat162float(p.x[tbase + k])) *
                            static_cast<double>(volta_weight(p, row, k));
        if (!isfinite(prod))
            nf_flags |= isnan(prod) ? 1u : (prod > 0.0 ? 2u : 4u);
        else if (prod != 0.0)
            lane_bins |= (1u << volta_exp_bin_f64(prod));
    }
    nf_flags = volta_warp_or_u32(nf_flags);
    if (nf_flags != 0u) {
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) {
            out_hi = static_cast<double>(__int_as_float(0x7fc00000));
            out_lo = 0.0;
            if (out_err) *out_err = 0.0;
            return;
        }
        const double inf_v = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                                   : __longlong_as_double(0xfff0000000000000ULL);
        out_hi             = inf_v * wf + extra_add;
        out_lo             = 0.0;
        if (out_err) *out_err = 0.0;
        return;
    }
    unsigned used_bins = volta_warp_or_u32(lane_bins);
    if (used_bins == 0u) {
        out_hi = 0.0 * wf + extra_add;
        out_lo = 0.0;
        if (out_err) *out_err = 0.0;
        return;
    }
    const bool scale_in_loop = isfinite(wf) && wf != 0.0 && isfinite(extra_add);
    bool extra_folded        = !scale_in_loop || (extra_add == 0.0);
    const int extra_bin      = extra_folded ? -1 : volta_exp_bin_f64(extra_add);
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bsum = 0.0;
#pragma unroll 1
        for (int k = lane; k < p.k; k += 32) {
            const double prod = static_cast<double>(__bfloat162float(p.x[tbase + k])) *
                                static_cast<double>(volta_weight(p, row, k));
            if (prod != 0.0 && volta_exp_bin_f64(prod) == b) bsum += prod;
        }
        bsum = volta_warp_reduce_sum_f64(bsum);
        if (bsum != 0.0) {
            if (scale_in_loop) {
                const double sb     = bsum * wf;
                const double sb_err = isfinite(sb) ? fma(bsum, wf, -sb) : 0.0;
                const int sbin      = volta_exp_bin_f64(sb);
                if (!extra_folded && extra_bin > sbin) {
                    volta_dd_add(hi, lo, extra_add);
                    extra_folded = true;
                }
                volta_dd_add(hi, lo, sb);
                if (sb_err != 0.0) volta_dd_add(hi, lo, sb_err);
                if (!extra_folded && extra_bin == sbin) {
                    volta_dd_add(hi, lo, extra_add);
                    extra_folded = true;
                }
            } else {
                volta_dd_add(hi, lo, bsum);
            }
        }
    }
    if (scale_in_loop) {
        if (!extra_folded) volta_dd_add(hi, lo, extra_add);
        out_hi = hi;
        out_lo = lo;
    } else {
        out_hi = (hi + lo) * wf + extra_add;
        out_lo = 0.0;
    }
    if (out_err) *out_err = 0.0;
}

template <class Operands>
__device__ __forceinline__ double volta_fallback_dot_f64_raw(Operands p, int row, int token,
                                                             double extra_add = 0.0) {
    double hi = 0.0, lo = 0.0;
    volta_fallback_dot_dd_f64(p, row, token, extra_add, hi, lo);
    return hi + lo;
}

template <class Operands>
__device__ __forceinline__ float volta_fallback_dot_f64(Operands p, int row, int token,
                                                        double extra_add = 0.0) {
    double hi = 0.0, lo = 0.0;
    volta_fallback_dot_dd_f64(p, row, token, extra_add, hi, lo);
    return volta_dd_to_f32_ro(hi, lo);
}

template <class Operands>
__device__ __forceinline__ float volta_fallback_swiglu_f64(Operands p, int g_row, int u_row,
                                                           int token) {
    double g_hi = 0.0, g_lo = 0.0, g_err = 0.0;
    double u_hi = 0.0, u_lo = 0.0, u_err = 0.0;
    volta_fallback_dot_dd_f64(p, g_row, token, 0.0, g_hi, g_lo, &g_err, false);
    volta_fallback_dot_dd_f64(p, u_row, token, 0.0, u_hi, u_lo, &u_err, false);
    constexpr double kBf16OvfMid = 0x1.ffp+127; // exact 2^128 - 2^119 (0x7f7f8000)
    const double sg              = volta_silu_f64(g_hi);
    const double y_est           = sg * u_hi;
    const double p_err =
        2.0 * g_err * fabs(u_hi) + fabs(sg) * u_err + 2.0 * g_err * u_err + 1.0e-12 * fabs(y_est);
    const bool crosses_ovf =
        (g_err > 0.0 || u_err > 0.0) &&
        (!isfinite(y_est) || !isfinite(p_err) ||
         (fabs(y_est) + 2.0 * p_err >= kBf16OvfMid && fabs(y_est) - 2.0 * p_err <= kBf16OvfMid));
    if (__builtin_expect(crosses_ovf, false)) {
        if (g_err > 0.0) volta_fallback_dot_dd_f64(p, g_row, token, 0.0, g_hi, g_lo, nullptr, true);
        if (u_err > 0.0) volta_fallback_dot_dd_f64(p, u_row, token, 0.0, u_hi, u_lo, nullptr, true);
    }
    return volta_swiglu_dd_to_f32(g_hi, g_lo, u_hi, u_lo);
}

// Coalesced warp-cooperative exact FP64 double-double fallback reading predecoded row-major FP16
// weights (exact bit-for-bit representation of all FP8 E4M3 and NVFP4 E2M1*E4M3 weights, including
// NaNs). Pass 1 is 100% branchless pure FP64; exact non-finite & 32-bin Knuth TwoSum runs on
// extreme cancellation, BF16 overflow-midpoint boundary crossing, or non-finite products.
template <class Operands>
__device__ __forceinline__ void volta_fallback_dot_predecoded_dd_f64(
    Operands p, const half* __restrict__ weights, int row, int token, double extra_add,
    double& out_hi, double& out_lo, double* out_err = nullptr, bool force_binned = false) {
    const int lane           = threadIdx.x & 31;
    const std::int64_t tbase = std::int64_t(token) * p.k;
    const std::int64_t wbase = std::int64_t(row) * p.k;
    const int vecs           = p.k >> 3;
    const auto* x_u4         = reinterpret_cast<const uint4*>(p.x + tbase);
    const auto* w_u4         = reinterpret_cast<const uint4*>(weights + wbase);
    const double wf          = static_cast<double>(volta_weight_factor(p, row));
    if (!force_binned) {
        double sum     = 0.0;
        double abs_sum = 0.0;
#pragma unroll 1
        for (int v = lane; v < vecs; v += 32) {
            const uint4 xv = __ldg(x_u4 + v);
            const uint4 wv = __ldg(w_u4 + v);
            const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
            const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a  = common::bf16x2_bits_to_float2(xw[i]);
                const float2 w  = __half22float2(wh[i]);
                const double p0 = double(a.x) * double(w.x);
                const double p1 = double(a.y) * double(w.y);
                sum += p0 + p1;
                abs_sum += fabs(p0) + fabs(p1);
            }
        }
        const double tot_sum         = volta_warp_reduce_sum_f64(sum);
        const double tot_abs         = volta_warp_reduce_sum_f64(abs_sum);
        const double scaled_s        = tot_sum * wf;
        const double scaled_a        = tot_abs * fabs(wf);
        const double final_s         = scaled_s + extra_add;
        const double final_a         = scaled_a + fabs(extra_add);
        constexpr double kBf16OvfMid = 0x1.ffp+127; // exact 2^128 - 2^119 (0x7f7f8000)
        const double f_err           = final_a * (static_cast<double>(p.k + 2) * 1.15e-16);
        const bool crosses_ovf =
            (fabs(final_s) + 2.0 * f_err >= kBf16OvfMid) &&
            (fabs(final_s) - 2.0 * f_err <= kBf16OvfMid);
        if (__builtin_expect(
                isfinite(scaled_s) && isfinite(scaled_a) && isfinite(final_s) &&
                    isfinite(final_a) && !crosses_ovf &&
                    (final_a == 0.0 ||
                     final_a * (static_cast<double>(p.k + 2) * 1.12e-11) <= fabs(final_s)),
                true)) {
            out_hi = final_s;
            out_lo = 0.0;
            if (out_err) *out_err = f_err;
            return;
        }
    }
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
#pragma unroll 1
    for (int v = lane; v < vecs; v += 32) {
        const uint4 xv = __ldg(x_u4 + v);
        const uint4 wv = __ldg(w_u4 + v);
        const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
        const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a  = common::bf16x2_bits_to_float2(xw[i]);
            const float2 w  = __half22float2(wh[i]);
            const double p0 = double(a.x) * double(w.x);
            const double p1 = double(a.y) * double(w.y);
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
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) {
            out_hi = __longlong_as_double(0x7ff8000000000000ULL);
            out_lo = 0.0;
            return;
        }
        const double inf_v = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                                   : __longlong_as_double(0xfff0000000000000ULL);
        out_hi             = inf_v * wf + extra_add;
        out_lo             = 0.0;
        return;
    }
    unsigned used_bins = volta_warp_or_u32(lane_bins);
    if (used_bins == 0u) {
        out_hi = 0.0 * wf + extra_add;
        out_lo = 0.0;
        return;
    }
    const bool scale_in_loop = isfinite(wf) && wf != 0.0 && isfinite(extra_add);
    bool extra_folded        = !scale_in_loop || (extra_add == 0.0);
    const int extra_bin      = extra_folded ? -1 : volta_exp_bin_f64(extra_add);
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bsum = 0.0;
#pragma unroll 1
        for (int v = lane; v < vecs; v += 32) {
            const uint4 xv = __ldg(x_u4 + v);
            const uint4 wv = __ldg(w_u4 + v);
            const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
            const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a  = common::bf16x2_bits_to_float2(xw[i]);
                const float2 w  = __half22float2(wh[i]);
                const double p0 = double(a.x) * double(w.x);
                const double p1 = double(a.y) * double(w.y);
                if (p0 != 0.0 && volta_exp_bin_f64(p0) == b) bsum += p0;
                if (p1 != 0.0 && volta_exp_bin_f64(p1) == b) bsum += p1;
            }
        }
        bsum = volta_warp_reduce_sum_f64(bsum);
        if (bsum != 0.0) {
            if (scale_in_loop) {
                const double sb     = bsum * wf;
                const double sb_err = isfinite(sb) ? fma(bsum, wf, -sb) : 0.0;
                const int sbin      = volta_exp_bin_f64(sb);
                if (!extra_folded && extra_bin > sbin) {
                    volta_dd_add(hi, lo, extra_add);
                    extra_folded = true;
                }
                volta_dd_add(hi, lo, sb);
                if (sb_err != 0.0) volta_dd_add(hi, lo, sb_err);
                if (!extra_folded && extra_bin == sbin) {
                    volta_dd_add(hi, lo, extra_add);
                    extra_folded = true;
                }
            } else {
                volta_dd_add(hi, lo, bsum);
            }
        }
    }
    if (scale_in_loop) {
        if (!extra_folded) volta_dd_add(hi, lo, extra_add);
        out_hi = hi;
        out_lo = lo;
        if (out_err) *out_err = 0.0;
        return;
    }
    out_hi = (hi + lo) * wf + extra_add;
    out_lo = 0.0;
    if (out_err) *out_err = 0.0;
}

template <class Operands>
__device__ __forceinline__ float volta_fallback_swiglu_predecoded_f64(
    Operands p, const half* __restrict__ weights, int g_row, int u_row, int token) {
    double g_hi = 0.0, g_lo = 0.0, g_err = 0.0;
    double u_hi = 0.0, u_lo = 0.0, u_err = 0.0;
    volta_fallback_dot_predecoded_dd_f64(p, weights, g_row, token, 0.0, g_hi, g_lo, &g_err, false);
    volta_fallback_dot_predecoded_dd_f64(p, weights, u_row, token, 0.0, u_hi, u_lo, &u_err, false);
    constexpr double kBf16OvfMid = 0x1.ffp+127; // exact 2^128 - 2^119 (0x7f7f8000)
    const double sg              = volta_silu_f64(g_hi);
    const double y_est           = sg * u_hi;
    const double p_err =
        2.0 * g_err * fabs(u_hi) + fabs(sg) * u_err + 2.0 * g_err * u_err + 1.0e-12 * fabs(y_est);
    const bool crosses_ovf =
        (g_err > 0.0 || u_err > 0.0) &&
        (!isfinite(y_est) || !isfinite(p_err) ||
         (fabs(y_est) + 2.0 * p_err >= kBf16OvfMid && fabs(y_est) - 2.0 * p_err <= kBf16OvfMid));
    if (__builtin_expect(crosses_ovf, false)) {
        if (g_err > 0.0)
            volta_fallback_dot_predecoded_dd_f64(p, weights, g_row, token, 0.0, g_hi, g_lo,
                                                 nullptr, true);
        if (u_err > 0.0)
            volta_fallback_dot_predecoded_dd_f64(p, weights, u_row, token, 0.0, u_hi, u_lo,
                                                 nullptr, true);
    }
    return volta_swiglu_dd_to_f32(g_hi, g_lo, u_hi, u_lo);
}

template <class Operands>
__device__ __forceinline__ double volta_fallback_dot_predecoded_f64_raw(
    Operands p, const half* __restrict__ weights, int row, int token, double extra_add = 0.0) {
    double hi = 0.0, lo = 0.0;
    volta_fallback_dot_predecoded_dd_f64(p, weights, row, token, extra_add, hi, lo);
    return hi + lo;
}

template <class Operands>
__device__ __forceinline__ float volta_fallback_dot_predecoded_f64(
    Operands p, const half* __restrict__ weights, int row, int token, double extra_add = 0.0) {
    double hi = 0.0, lo = 0.0;
    volta_fallback_dot_predecoded_dd_f64(p, weights, row, token, extra_add, hi, lo);
    return volta_dd_to_f32_ro(hi, lo);
}

// Single-pass register-cached activation prep for K <= Vecs * 1024 (K divisible by 8).
// Reads BF16 input from HBM once on the exact fast path (zero second pass, vectorized half2).
template <int Vecs>
__global__ __launch_bounds__(128, 4) void volta_prepare_activation_fast(
    const __nv_bfloat16* __restrict__ x, int k, VoltaPreparedActivation prepared) {
    __shared__ unsigned extrema[8];
    __shared__ float s_norms[8];
    __shared__ VoltaActivationResiduals residuals;
    const int tid       = int(threadIdx.x);
    const int k8        = k >> 3;
    const std::int64_t begin = std::int64_t(blockIdx.x) * k;
    const auto* x_row   = reinterpret_cast<const uint4*>(x + begin);
    auto* dst_row       = reinterpret_cast<uint4*>(prepared.values + begin);

    uint4 raw[Vecs];
    unsigned largest = 0u, smallest = 0x7fffu;
#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int idx = tid + v * 128;
        if (idx < k8) {
            raw[v] = __ldg(x_row + idx);
            const unsigned words[4]{raw[v].x, raw[v].y, raw[v].z, raw[v].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
                largest  = max(largest, max(lo, hi));
                smallest = min(smallest, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
            }
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        largest  = max(largest, __shfl_down_sync(0xffffffffu, largest, delta));
        smallest = min(smallest, __shfl_down_sync(0xffffffffu, smallest, delta));
    }
    if ((tid & 31) == 0) {
        extrema[tid >> 5]       = largest;
        extrema[4 + (tid >> 5)] = smallest;
    }
    __syncthreads();
    largest  = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    smallest = min(min(extrema[4], extrema[5]), min(extrema[6], extrema[7]));

    const int exponent = min(120, max(-120, 15 - (int(largest >> 7) - 127)));
    const bool exact =
        largest < 0x7f80u && smallest >= 128u && int(smallest >> 7) + exponent >= 110;
    const float scale = __uint_as_float(unsigned(exponent + 127) << 23);

    auto& tile             = prepared.tiles[blockIdx.x];
    bool fallback          = false;
    bool dense_res         = false;
    unsigned res_nonfinite = 0u;
    if (!__builtin_expect(exact, true)) {
        fallback      = volta_activation_residuals(x + begin, k, scale, residuals, false);
        res_nonfinite = residuals.nonfinite;
        if (fallback && res_nonfinite == 0u && largest < 0x7f80u) {
            // Finite wide-dynamic-range token (>64 tiny subnormal underflows): keep Tensor-Core
            // GEMM and bound ||x - x_hat||_2 / ||x - x_hat||_1 exactly via Cauchy-Schwarz.
            fallback  = false;
            dense_res = true;
        } else if (!fallback && tid < int(residuals.count)) {
            tile.residuals.index[tid] = residuals.index[tid];
            tile.residuals.value[tid] = residuals.value[tid];
        }
    }

    const float inv_f = volta_inverse_scale(scale);
    float sum_l1_s    = 0.0f;
    float sum_l2_sq_s = 0.0f;
    double res_l2_sq  = 0.0;
    double res_l1     = 0.0;
#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int idx = tid + v * 128;
        if (idx < k8) {
            const unsigned words[4]{raw[v].x, raw[v].y, raw[v].z, raw[v].w};
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = common::bf16x2_bits_to_float2(words[j]);
                const float sx = f.x * scale;
                const float sy = f.y * scale;
                sum_l1_s += fabsf(sx) + fabsf(sy);
                sum_l2_sq_s = fmaf(sx, sx, fmaf(sy, sy, sum_l2_sq_s));
                h[j]        = __floats2half2_rn(sx, sy);
                if (__builtin_expect(dense_res, false)) {
                    const float2 rep = __half22float2(h[j]);
                    const double dx  = static_cast<double>(f.x) -
                                       static_cast<double>(rep.x) * static_cast<double>(inv_f);
                    const double dy  = static_cast<double>(f.y) -
                                       static_cast<double>(rep.y) * static_cast<double>(inv_f);
                    res_l2_sq += dx * dx + dy * dy;
                    res_l1 += fabs(dx) + fabs(dy);
                }
            }
            dst_row[idx] = *reinterpret_cast<const uint4*>(h);
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        sum_l1_s += __shfl_down_sync(0xffffffffu, sum_l1_s, delta);
        sum_l2_sq_s += __shfl_down_sync(0xffffffffu, sum_l2_sq_s, delta);
    }
    if ((tid & 31) == 0) {
        s_norms[tid >> 5]       = sum_l1_s;
        s_norms[4 + (tid >> 5)] = sum_l2_sq_s;
    }
    __shared__ double s_res_d[8];
    if (__builtin_expect(dense_res, false)) {
        res_l2_sq = volta_warp_reduce_sum_f64(res_l2_sq);
        res_l1    = volta_warp_reduce_sum_f64(res_l1);
        if ((tid & 31) == 0) {
            s_res_d[tid >> 5]       = res_l2_sq;
            s_res_d[4 + (tid >> 5)] = res_l1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const double inv = static_cast<double>(inv_f);
        const double l1  = (static_cast<double>(s_norms[0]) + static_cast<double>(s_norms[1]) +
                           static_cast<double>(s_norms[2]) + static_cast<double>(s_norms[3])) *
                          inv;
        const double l2_sq = static_cast<double>(s_norms[4]) + static_cast<double>(s_norms[5]) +
                             static_cast<double>(s_norms[6]) + static_cast<double>(s_norms[7]);
        const float x_l1 = (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(l1);
        const float x_l2 =
            (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(sqrt(l2_sq) * inv);
        const std::uint16_t l1_bf16 = volta_f32_to_bf16_ru(x_l1);
        const std::uint16_t l2_bf16 = volta_f32_to_bf16_ru(x_l2);
        tile.scale                  = scale;
        tile.fallback               = fallback;
        tile.x_l1_bf16              = l1_bf16;
        if (dense_res) {
            const double tot_r2 = (s_res_d[0] + s_res_d[1]) + (s_res_d[2] + s_res_d[3]);
            const double tot_r1 = (s_res_d[4] + s_res_d[5]) + (s_res_d[6] + s_res_d[7]);
            const double rl2_d  = sqrt(tot_r2) * 1.001;
            const double rl1_d  = tot_r1 * 1.001;
            tile.residuals.count    = 0xffffffffu;
            tile.residuals.value[0] = (!isfinite(rl2_d) || rl2_d > 3.0e38)
                                          ? __int_as_float(0x7f800000)
                                          : (rl2_d > 0.0 ? fmaxf(static_cast<float>(rl2_d), 1.0e-38f)
                                                         : 0.0f);
            tile.residuals.value[1] = (!isfinite(rl1_d) || rl1_d > 3.0e38)
                                          ? __int_as_float(0x7f800000)
                                          : (rl1_d > 0.0 ? fmaxf(static_cast<float>(rl1_d), 1.0e-38f)
                                                         : 0.0f);
        } else {
            tile.residuals.count = exact ? 0u : residuals.count;
        }
        tile.residuals.nonfinite = (unsigned(l2_bf16) << 16) | (res_nonfinite & 1u);
    }
}

template <int Tokens>
__global__ void volta_prepare_activation(const __nv_bfloat16* x, int k, int tokens,
                                         VoltaPreparedActivation prepared) {
    __shared__ unsigned extrema[8];
    __shared__ float s_norms[8];
    __shared__ double s_res_d[8];
    __shared__ VoltaActivationResiduals residuals;
    const int tid   = int(threadIdx.x);
    const int begin = int(blockIdx.x) * Tokens * k;
    const int count = min(Tokens, tokens - int(blockIdx.x) * Tokens) * k;
    bool exact;
    const float scale = volta_activation_scale(x + begin, count, extrema, exact);
    const unsigned largest =
        max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    bool fallback = volta_activation_residuals(x + begin, count, scale, residuals, exact);
    bool dense_res = false;
    auto& tile     = prepared.tiles[blockIdx.x];
    if (fallback && residuals.nonfinite == 0u && largest < 0x7f80u) {
        fallback  = false;
        dense_res = true;
    } else if (!fallback && tid < int(residuals.count)) {
        tile.residuals.index[tid] = residuals.index[tid];
        tile.residuals.value[tid] = residuals.value[tid];
    }
    const float inv_f = volta_inverse_scale(scale);
    float sum_l1_s    = 0.0f;
    float sum_l2_sq_s = 0.0f;
    double res_l2_sq  = 0.0;
    double res_l1     = 0.0;
    for (int i = tid * 8; i < count; i += 128 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + begin + i));
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = common::bf16x2_bits_to_float2(words[j]);
            const float sx = f.x * scale;
            const float sy = f.y * scale;
            sum_l1_s += fabsf(sx) + fabsf(sy);
            sum_l2_sq_s = fmaf(sx, sx, fmaf(sy, sy, sum_l2_sq_s));
            h[j]        = __floats2half2_rn(sx, sy);
            if (__builtin_expect(dense_res, false)) {
                const float2 rep = __half22float2(h[j]);
                const double dx  = static_cast<double>(f.x) -
                                   static_cast<double>(rep.x) * static_cast<double>(inv_f);
                const double dy  = static_cast<double>(f.y) -
                                   static_cast<double>(rep.y) * static_cast<double>(inv_f);
                res_l2_sq += dx * dx + dy * dy;
                res_l1 += fabs(dx) + fabs(dy);
            }
        }
        *reinterpret_cast<uint4*>(prepared.values + begin + i) =
            *reinterpret_cast<const uint4*>(h);
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        sum_l1_s += __shfl_down_sync(0xffffffffu, sum_l1_s, delta);
        sum_l2_sq_s += __shfl_down_sync(0xffffffffu, sum_l2_sq_s, delta);
    }
    if ((tid & 31) == 0) {
        s_norms[tid >> 5]       = sum_l1_s;
        s_norms[4 + (tid >> 5)] = sum_l2_sq_s;
    }
    if (__builtin_expect(dense_res, false)) {
        res_l2_sq = volta_warp_reduce_sum_f64(res_l2_sq);
        res_l1    = volta_warp_reduce_sum_f64(res_l1);
        if ((tid & 31) == 0) {
            s_res_d[tid >> 5]       = res_l2_sq;
            s_res_d[4 + (tid >> 5)] = res_l1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const double inv = static_cast<double>(inv_f);
        const double l1  = (static_cast<double>(s_norms[0]) + static_cast<double>(s_norms[1]) +
                           static_cast<double>(s_norms[2]) + static_cast<double>(s_norms[3])) *
                          inv;
        const double l2_sq = static_cast<double>(s_norms[4]) + static_cast<double>(s_norms[5]) +
                             static_cast<double>(s_norms[6]) + static_cast<double>(s_norms[7]);
        const float x_l1 = (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(l1);
        const float x_l2 =
            (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(sqrt(l2_sq) * inv);
        const std::uint16_t l1_bf16 = volta_f32_to_bf16_ru(x_l1);
        const std::uint16_t l2_bf16 = volta_f32_to_bf16_ru(x_l2);
        tile.scale                  = scale;
        tile.fallback               = fallback;
        tile.x_l1_bf16              = l1_bf16;
        if (dense_res) {
            const double tot_r2 = (s_res_d[0] + s_res_d[1]) + (s_res_d[2] + s_res_d[3]);
            const double tot_r1 = (s_res_d[4] + s_res_d[5]) + (s_res_d[6] + s_res_d[7]);
            const double rl2_d  = sqrt(tot_r2) * 1.001;
            const double rl1_d  = tot_r1 * 1.001;
            tile.residuals.count    = 0xffffffffu;
            tile.residuals.value[0] = (!isfinite(rl2_d) || rl2_d > 3.0e38)
                                          ? __int_as_float(0x7f800000)
                                          : (rl2_d > 0.0 ? fmaxf(static_cast<float>(rl2_d), 1.0e-38f)
                                                         : 0.0f);
            tile.residuals.value[1] = (!isfinite(rl1_d) || rl1_d > 3.0e38)
                                          ? __int_as_float(0x7f800000)
                                          : (rl1_d > 0.0 ? fmaxf(static_cast<float>(rl1_d), 1.0e-38f)
                                                         : 0.0f);
        } else {
            tile.residuals.count = residuals.count;
        }
        tile.residuals.nonfinite = (unsigned(l2_bf16) << 16) | (residuals.nonfinite & 1u);
    }
}

inline void launch_volta_prepare_activation(const __nv_bfloat16* x, int k, int tokens,
                                            VoltaPreparedActivation prepared, cudaStream_t stream) {
    if ((k & 7) == 0 && k <= 1024) {
        volta_prepare_activation_fast<1><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else if ((k & 7) == 0 && k <= 2048) {
        volta_prepare_activation_fast<2><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else if ((k & 7) == 0 && k <= 4096) {
        volta_prepare_activation_fast<4><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else {
        volta_prepare_activation<1><<<tokens, 128, 0, stream>>>(x, k, tokens, prepared);
    }
}

} // namespace ninfer::ops::detail
