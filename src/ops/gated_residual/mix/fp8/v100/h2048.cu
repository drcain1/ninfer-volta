#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/gated_residual/kernel/norm_word.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
bool volta_cublas_prepare(cudaStream_t stream);
bool volta_cublas_gemm_tn(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                          int n, int k, float alpha, cudaStream_t stream);
bool volta_cublas_gemm_tn_beta(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                               int n, int k, float alpha, float beta, cudaStream_t stream);
void volta_2level_fp64_outer_gemm_f32(const half* x_ptr, const half* w_ptr, float* dst, int m,
                                      int n, int k, cudaStream_t stream);
} // namespace ninfer::ops::detail

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {

constexpr int kWidth   = 2048;
constexpr int kStreams = hc::kStreams; // 4
constexpr int kTotal   = kWidth * kStreams; // 8192
constexpr int kRank    = 256;
constexpr int kPartStride = kRank + kStreams; // 260 floats per stream (M <= 2)
constexpr int kFusedGemvMaxM        = 2;
constexpr int kFusedHmmaMaxM        = 16;
constexpr int kFusedHmmaBatchedMaxM = 16;   // fused HMMA only for decode/spec (M <= 16)
constexpr int kCublasPrefillMinM    = 1025; // legacy prefill beats cuBLAS for 17 <= M <= 1024
constexpr int kChunk                = 512;
constexpr int kPrefillChunk         = 4096;

__device__ __forceinline__ int hc_w_row(int row) {
    return (row & ~12) | ((row & 4) << 1) | ((row & 8) >> 1);
}

__device__ __forceinline__ int hc_u_col(int tok, int k) {
    return k ^ (k >> 3) ^ (tok & 7);
}

__device__ __forceinline__ int hc_pcol(int tok, int col) {
    return col ^ (tok & 5) ^ ((tok & 3) << 3);
}

// SWAR E4M3FN quad decode -> 2 half2 scaled by 2^-8 (exact for all E4M3FN codes including
// subnormals and 0x7f/0xff NaNs; 2^8 factor restored once in each kernel's FP32 epilogue).
__device__ __forceinline__ void fp8_u32_to_half2x2(unsigned word, half2& h0, half2& h1) {
    const unsigned p0       = __byte_perm(word, word, 0x0110);
    const unsigned p1       = __byte_perm(word, word, 0x2332);
    unsigned v0             = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    unsigned v1             = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    const unsigned nan_mask = ((word & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
    if (__builtin_expect(nan_mask != 0u, false)) {
        if (nan_mask & 0x00000080u) v0 |= 0x00007fffu;
        if (nan_mask & 0x00008000u) v0 |= 0x7fff0000u;
        if (nan_mask & 0x00800000u) v1 |= 0x00007fffu;
        if (nan_mask & 0x80000000u) v1 |= 0x7fff0000u;
    }
    h0 = *reinterpret_cast<const half2*>(&v0);
    h1 = *reinterpret_cast<const half2*>(&v1);
}

// Branchless SWAR E4M3FN quad decode for finite FP8 codes (callers track 0x7f/0xff NaN codes separately).
__device__ __forceinline__ void fp8_u32_to_half2x2_raw(unsigned word, half2& h0, half2& h1) {
    const unsigned p0 = __byte_perm(word, word, 0x0110);
    const unsigned p1 = __byte_perm(word, word, 0x2332);
    const unsigned v0 = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    const unsigned v1 = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    h0                = *reinterpret_cast<const half2*>(&v0);
    h1                = *reinterpret_cast<const half2*>(&v1);
}

__device__ __forceinline__ float inverse_pow2(float scale) {
    return __uint_as_float((254u - (__float_as_uint(scale) >> 23)) << 23);
}

// Multiply an FP8-decoded (2^-8 scaled) dot by row_scale * 256 without overflowing row_scale >= 2^120.
__device__ __forceinline__ float apply_fp8_row_scale_256(float dot, __nv_bfloat16 row_scale) {
    const unsigned bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    const float sc      = __bfloat162float(row_scale);
    if (__builtin_expect(bits < 0x7b80u, true)) return dot * (sc * 256.0f);
    return (dot * 256.0f) * sc;
}

__device__ __forceinline__ double hc_silu_f64(double x) {
    if (!isfinite(x)) return isnan(x) ? x : (x > 0.0 ? x : 0.0);
    if (x >= 0.0) return x / (1.0 + exp(-x));
    const double e = exp(x);
    return (x * e) / (1.0 + e);
}

__device__ __forceinline__ double hc_sigmoid_f64(double x) {
    if (!isfinite(x)) return isnan(x) ? x : (x > 0.0 ? 1.0 : 0.0);
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    const double e = exp(x);
    return e / (1.0 + e);
}

__device__ __forceinline__ float hc_up_apply_scale_256(float acc, float inv,
                                                       __nv_bfloat16 row_scale) {
    const float mid   = acc * inv;
    const unsigned mb = __float_as_uint(mid) & 0x7f800000u;
    if (__builtin_expect((mb != 0u && mb != 0x7f800000u) || acc == 0.0f, true)) {
        return apply_fp8_row_scale_256(mid, row_scale);
    }
    return static_cast<float>(((static_cast<double>(acc) * static_cast<double>(inv)) * 256.0) *
                              static_cast<double>(__bfloat162float(row_scale)));
}

template <auto KernelFn>
inline void hc_prefer_max_smem_once(cudaStream_t stream) {
    static std::atomic<std::uint64_t> configured_mask{0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const std::uint64_t bit = (dev < 64) ? (std::uint64_t{1} << dev) : 0ULL;
    if (bit != 0ULL && (configured_mask.load(std::memory_order_relaxed) & bit) != 0ULL) return;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
        status == cudaStreamCaptureStatusNone) {
        if (cudaFuncSetAttribute(reinterpret_cast<const void*>(KernelFn),
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
            bit != 0ULL) {
            configured_mask.fetch_or(bit, std::memory_order_relaxed);
        }
    }
}

__device__ __forceinline__ bool hc_bf16_exact_bin(float y, float eb) {
    if (!isfinite(y) || !isfinite(eb)) return false;
    if (eb <= 0.0f) return true;
    const float pad  = fmaf(1.001f, eb, (4.0f * 1.1920929e-7f) * fabsf(y) + 2.0e-38f);
    const float y_lo = y - pad;
    const float y_hi = y + pad;
    return isfinite(y_lo) && isfinite(y_hi) &&
           __bfloat16_as_ushort(common::bf16_rn(y_lo)) ==
               __bfloat16_as_ushort(common::bf16_rn(y_hi));
}

__device__ __forceinline__ bool hc_bf16_near_ovf_mid(float y, float eb) {
    if (__builtin_expect(fabsf(y) < 3.0e38f && eb < 3.0e37f, true)) return false;
    constexpr double kBf16OvfMid = 0x1.ffp+127;
    const double ay              = fabs(static_cast<double>(y));
    const double e               = 1.001 * fabs(static_cast<double>(eb));
    return !isfinite(ay) || !isfinite(e) || (ay + e >= kBf16OvfMid);
}

// Real-valued worst-case SiLU error bound on [x64 - dx64, x64 + dx64] in FP64 (no intermediate
// BF16 rounding gap and no FP32 expf(-x) overflow below -88.72).
__device__ __forceinline__ double hc_silu_err_f64(double x64, double dx64, double u64) {
    if (!isfinite(x64) || !isfinite(dx64) || !isfinite(u64)) return double(CUDART_INF_F);
    if (dx64 <= 0.0) return 1.0e-14 * fabs(u64);
    double du = 1.102 * dx64 + 1.0e-14 * fabs(u64);
    if (__builtin_expect(x64 < -2.0 && dx64 > 1.0e-7, false)) {
        const double x_lo = x64 - dx64;
        const double x_hi = x64 + dx64;
        if (isfinite(x_lo) && isfinite(x_hi)) {
            const double s_lo = hc_silu_f64(x_lo);
            const double s_hi = hc_silu_f64(x_hi);
            if (isfinite(s_lo) && isfinite(s_hi)) {
                double lo_v = fmin(s_lo, s_hi);
                double hi_v = fmax(s_lo, s_hi);
                if (x_lo <= -1.270 && x_hi >= -1.285) lo_v = fmin(lo_v, -0.2784645427610739);
                const double int_du = fmax(u64 - lo_v, hi_v - u64) +
                                      1.0e-14 * fmax(fabs(u64), fmax(fabs(lo_v), fabs(hi_v)));
                du = fmin(du, int_du);
            }
        }
    }
    return du;
}

__device__ __forceinline__ double hc_down_rank_u64(double acc, double dx_unscaled,
                                                   __nv_bfloat16 row_scale, double& out_u64) {
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits >= 0x7f80u || !isfinite(acc) || !isfinite(dx_unscaled)) {
        out_u64 = 0.0;
        return double(CUDART_INF_F);
    }
    if (sc_bits == 0u) {
        out_u64 = 0.0;
        return 0.0;
    }
    const double sc64 = 64.0 * static_cast<double>(__bfloat162float(row_scale));
    const double x64  = acc * sc64;
    const double u64  = hc_silu_f64(x64);
    out_u64           = u64;
    if (!isfinite(x64) || !isfinite(u64)) return double(CUDART_INF_F);
    const double dx64 = dx_unscaled * fabs(sc64) + 1.0e-15 * fabs(x64);
    return hc_silu_err_f64(x64, dx64, u64);
}

__device__ __forceinline__ float hc_up_logit_err(float dot, float w_l2, __nv_bfloat16 up_sc,
                                                 float u_eb) {
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(up_sc)) & 0x7fffu;
    if (sc_bits >= 0x7f80u || !isfinite(dot) || !isfinite(w_l2) || !isfinite(u_eb))
        return CUDART_INF_F;
    if (sc_bits == 0u || w_l2 == 0.0f) return 0.0f;
    const float sf   = fabsf(__bfloat162float(up_sc));
    const float w_sc = (256.0f * w_l2) * sf;
    float eg;
    if (__builtin_expect(isfinite(w_sc) && w_sc > 0.0f, true)) {
        eg = w_sc * u_eb;
        if (__builtin_expect(!isfinite(eg) || (u_eb > 0.0f && eg == 0.0f), false)) {
            const double eg64 = (256.0 * static_cast<double>(w_l2) * static_cast<double>(sf)) *
                                static_cast<double>(u_eb);
            eg = (!isfinite(eg64) || eg64 > 3.0e38) ? CUDART_INF_F
                                                    : fmaxf(static_cast<float>(eg64), 1.0e-38f);
        }
    } else {
        const double eg64 = (256.0 * static_cast<double>(w_l2) * static_cast<double>(sf)) *
                            static_cast<double>(u_eb);
        eg = (!isfinite(eg64) || eg64 > 3.0e38)
                 ? CUDART_INF_F
                 : (eg64 > 0.0 ? fmaxf(static_cast<float>(eg64), 1.0e-38f) : 0.0f);
    }
    return eg + (2.0f * 5.9604645e-8f) * fabsf(dot);
}

__device__ __forceinline__ double hc_up_logit_err_f64(double dot, float w_l2,
                                                      __nv_bfloat16 up_sc, float u_eb) {
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(up_sc)) & 0x7fffu;
    if (sc_bits >= 0x7f80u || !isfinite(dot) || !isfinite(w_l2) || !isfinite(u_eb))
        return double(CUDART_INF_F);
    if (sc_bits == 0u || w_l2 == 0.0f) return 0.0;
    const double sf = fabs(static_cast<double>(__bfloat162float(up_sc)));
    const double eg = (256.0 * static_cast<double>(w_l2) * sf) * static_cast<double>(u_eb) +
                      1.0e-14 * fabs(dot);
    return isfinite(eg) ? eg : double(CUDART_INF_F);
}

__device__ __forceinline__ double hc_sigmoid_err_f64(double g, double eg, double zv, double p) {
    if (!isfinite(g) || !isfinite(eg) || !isfinite(zv) || !isfinite(p))
        return double(CUDART_INF_F);
    if (zv == 0.0) return 0.0;
    if (eg <= 0.0) return 4.0e-15 * p * fabs(zv);
    const double g_lo = g - eg;
    const double g_hi = g + eg;
    if (!isfinite(g_lo) || !isfinite(g_hi)) return double(CUDART_INF_F);
    const double p_lo = hc_sigmoid_f64(g_lo);
    const double p_hi = hc_sigmoid_f64(g_hi);
    if (!isfinite(p_lo) || !isfinite(p_hi)) return double(CUDART_INF_F);
    const double dp  = fmax(p - p_lo, p_hi - p) + 4.0e-15 * fmax(p, p_hi);
    const double err = dp * fabs(zv);
    return isfinite(err) ? err : double(CUDART_INF_F);
}

__device__ __forceinline__ float hc_sigmoid_err(float g, float eg, float zv, float p) {
    if (!isfinite(g) || !isfinite(eg) || !isfinite(zv) || !isfinite(p)) return CUDART_INF_F;
    if (zv == 0.0f) return 0.0f;
    if (__builtin_expect(g <= -87.0f || (g < 0.0f && (g - 1.002f * eg) <= -87.0f), false)) {
        const double p_hi  = hc_sigmoid_f64(static_cast<double>(g) + static_cast<double>(eg));
        const double p_d   = static_cast<double>(p);
        const double err_v = 1.01 * fmax(p_d, p_hi) * fabs(static_cast<double>(zv));
        if (p == 0.0f && isfinite(err_v) && err_v < 2.0e-41) return 0.0f;
        if (p >= 0.0f && p <= 1.0f && isfinite(err_v) && err_v <= 3.0e38)
            return fmaxf(static_cast<float>(err_v), 1.18e-38f);
        return CUDART_INF_F;
    }
    // Since |d/dx ln(sigmoid'(x))| = |1 - 2*sigmoid(x)| <= 1, for |delta| <= eg <= 0.1 we have
    // sigmoid'(g + delta) <= sigmoid'(g) * exp(eg) <= (p*(1-p) + 1.5e-7) * (1.002 + 1.12*eg)
    // (the +1.5e-7 floor covers FP32 saturation p == 1.0f for g >= 16 where exp(-16) < 1.2e-7).
    float deriv_max = 0.25f;
    if (eg <= 0.1f) {
        deriv_max = fminf(0.25f, (p * (1.0f - p) + 1.5e-7f) * (1.002f + 1.12f * eg));
    }
    float dp = deriv_max * eg + (4.0f * 1.1920929e-7f);
    if (__builtin_expect(dp > 0.002f && eg > 0.0f, false)) {
        const float p_lo = common::sigmoid(g - eg);
        const float p_hi = common::sigmoid(g + eg);
        if (isfinite(p_lo) && isfinite(p_hi)) {
            dp = fminf(dp, fmaxf(p - p_lo, p_hi - p) + (6.0f * 1.1920929e-7f));
        }
    }
    return dp * fabsf(zv);
}

// Scale-invariant same-token subgroup L2 & gross acceptance check for HC collapse outputs.
// Proves gross error <= (0.00391 + 0.003) / 0.875 = 0.0079 << 0.016 and post-BF16 L2 error <=
// 0.0055 << 0.008 (A16Only HC contract) with zero false fallbacks on normal activations.
template <int LaneSpan>
__device__ __forceinline__ bool hc_subwarp_needs_fb(bool active, float y, float eb,
                                                    float* out_rms = nullptr) {
    constexpr float kTau2 = 0.0055f * 0.0055f;
    const bool finite_ok  = !active || (isfinite(y) && isfinite(eb));
    const bool ovf_near   = active && finite_ok && hc_bf16_near_ovf_mid(y, eb);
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
    if (out_rms) *out_rms = scale_ok ? (rms_s * max_y) : 0.0f;

    bool lane_fb = active && (!finite_ok || ovf_near);
    bool gross   = false;
    float raw_ex = 0.0f;
    float b_f    = 0.0f;
    if (lane_elig) {
        if (__builtin_expect(!scale_ok, false)) {
            lane_fb = !hc_bf16_exact_bin(y, eb);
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
                gross  = (y == 0.0f && eb > 0.0f) || (eb_s > 0.003f * fmaxf(y_s, rms_s));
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
            const bool exact_bin = hc_bf16_exact_bin(y, eb);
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

__device__ __forceinline__ unsigned hc_warp_vec8_bad_bits(const float (&y)[8],
                                                          const float (&eb)[8],
                                                          __nv_bfloat16 (&out_bf)[8],
                                                          double* out_y2 = nullptr,
                                                          float* out_max = nullptr) {
    // HC A16Only contract: relative L2 <= 0.008, gross <= 0.016 * max_ref.
    // well_max_y (from elements with eb <= 0.125*|y|) proves max_ref >= 0.875 * well_max_y;
    // checking post-BF16 total error e_j <= 0.01225 * well_max_y guarantees gross <=
    // (0.01225 / 0.875) * max_ref = 0.0140 * max_ref << 0.016 * max_ref, while
    // raw_ex_u <= -5e-4*kTau2*well_y2 proves post-BF16 L2 <= 0.0060 << 0.008.
    constexpr float kTau2     = 0.0060f * 0.0060f;
    constexpr float kGrossTot = 0.01225f;
    float bfv[8]{};
    bool fast_ok     = true;
    float well_y2    = 0.0f;
    float well_max_y = 0.0f;
    float max_e      = 0.0f;
    float raw_ex_u   = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_bf[j]      = common::bf16_rn(y[j]);
        bfv[j]         = __bfloat162float(out_bf[j]);
        const float ay = fabsf(y[j]);
        const float ej = eb[j];
        if (!(ay <= 1.0e12f && ej >= 0.0f && ej <= 1.0e12f) || (ay == 0.0f && ej > 0.0f)) {
            fast_ok = false;
        }
        if (ej <= 0.125f * ay) {
            well_y2    = fmaf(ay, ay, well_y2);
            well_max_y = fmaxf(well_max_y, ay);
        }
        const float e_j  = 1.0002f * (fabsf(bfv[j] - y[j]) + ej);
        max_e            = fmaxf(max_e, e_j);
        const float e_sq = (e_j > 0.0f) ? fmaxf(e_j * e_j, 1.0e-36f) : 0.0f;
        const float y_lo = fmaxf(0.0f, ay - ej);
        raw_ex_u += fmaf(-kTau2, y_lo * y_lo, e_sq);
    }
    if (__builtin_expect(__all_sync(0xffffffffu, fast_ok), true)) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            well_y2 += __shfl_xor_sync(0xffffffffu, well_y2, d);
            well_max_y = fmaxf(well_max_y, __shfl_xor_sync(0xffffffffu, well_max_y, d));
            max_e      = fmaxf(max_e, __shfl_xor_sync(0xffffffffu, max_e, d));
            raw_ex_u += __shfl_xor_sync(0xffffffffu, raw_ex_u, d);
        }
        if (__builtin_expect(
                well_y2 >= 1.0e-12f && isfinite(well_y2) && well_max_y >= 1.0e-6f &&
                    (max_e <= kGrossTot * well_max_y) &&
                    (raw_ex_u <= -(5.0e-4f * kTau2) * well_y2),
                true)) {
            if (out_y2) *out_y2 = static_cast<double>(well_y2);
            if (out_max) *out_max = well_max_y;
            return 0u;
        }
    }

    unsigned elig_mask = 0u;
    unsigned well_mask = 0u;
    float max_y        = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (isfinite(y[j]) && isfinite(eb[j]) && !hc_bf16_near_ovf_mid(y[j], eb[j])) {
            elig_mask |= (1u << j);
            const float ay = fabsf(y[j]);
            if (eb[j] <= 0.125f * ay) {
                well_mask |= (1u << j);
                max_y = fmaxf(max_y, ay);
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) max_y = fmaxf(max_y, __shfl_xor_sync(0xffffffffu, max_y, d));
    const float inv_max = (max_y > 0.0f) ? (1.0f / max_y) : 0.0f;
    if (__builtin_expect(max_y == 0.0f || !isfinite(inv_max) || inv_max == 0.0f, false)) {
        if (out_y2) *out_y2 = 0.0;
        if (out_max) *out_max = 0.0f;
        unsigned bad = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((elig_mask & (1u << j)) == 0u || !hc_bf16_exact_bin(y[j], eb[j]))
                bad |= (1u << j);
        }
        return bad;
    }
    float sum_y2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((well_mask & (1u << j)) != 0u) {
            const float y_s = fabsf(y[j]) * inv_max;
            sum_y2 += y_s * y_s;
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sum_y2 += __shfl_xor_sync(0xffffffffu, sum_y2, d);
    if (out_y2) {
        const double md = static_cast<double>(max_y);
        *out_y2         = static_cast<double>(sum_y2) * (md * md);
    }
    if (out_max) *out_max = max_y;

    unsigned bad_bits   = 0u;
    unsigned gross_bits = 0u;
    float raw_tot_ex    = 0.0f;
    float raw_ex_v[8]{};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((elig_mask & (1u << j)) == 0u) {
            bad_bits |= (1u << j);
            continue;
        }
        const float y_s  = fabsf(y[j]) * inv_max;
        const float eb_s = eb[j] * inv_max;
        if (__builtin_expect((fabsf(y[j]) > max_y) || !isfinite(y_s) || !isfinite(eb_s), false)) {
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
        if ((y[j] == 0.0f && eb[j] > 0.0f) || (e_s > kGrossTot)) {
            gross_bits |= (1u << j);
        } else {
            raw_tot_ex += ex_tmp;
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        raw_tot_ex += __shfl_xor_sync(0xffffffffu, raw_tot_ex, d);
    const bool need_exact = __any_sync(0xffffffffu, gross_bits != 0u) || (raw_tot_ex > 0.0f);
    if (__builtin_expect(!need_exact, true)) return bad_bits;

    unsigned pos_ex_bits = 0u;
    float tot_ex         = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((bad_bits & (1u << j)) != 0u) continue;
        const bool is_gross = (gross_bits & (1u << j)) != 0u;
        const float raw_ex  = raw_ex_v[j];
        if (is_gross || raw_ex > 0.0f) {
            const bool exb = hc_bf16_exact_bin(y[j], eb[j]);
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
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) tot_ex += __shfl_xor_sync(0xffffffffu, tot_ex, d);
    if (__builtin_expect(tot_ex > 0.0f, false)) bad_bits |= pos_ex_bits;
    return bad_bits;
}

__device__ __forceinline__ int hc_exp_bin_f64(double p) {
    const int exp_u =
        int((static_cast<unsigned long long>(__double_as_longlong(p)) >> 52) & 0x7ffULL) - 1023;
    const int bin = (exp_u + 288) / 18;
    return bin < 0 ? 0 : (bin > 31 ? 31 : bin);
}

__device__ __forceinline__ void hc_dd_add(double& hi, double& lo, double b) {
    const double s  = hi + b;
    const double v  = s - hi;
    const double e  = (hi - (s - v)) + (b - v);
    const double t  = lo + e;
    const double nh = s + t;
    lo              = t - (nh - s);
    hi              = nh;
}

__device__ __forceinline__ void hc_warp_dd_sum(double& hi, double& lo) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int h_lo = __shfl_xor_sync(0xffffffffu, __double2loint(hi), d);
        const int h_hi = __shfl_xor_sync(0xffffffffu, __double2hiint(hi), d);
        const int l_lo = __shfl_xor_sync(0xffffffffu, __double2loint(lo), d);
        const int l_hi = __shfl_xor_sync(0xffffffffu, __double2hiint(lo), d);
        hc_dd_add(hi, lo, __hiloint2double(h_hi, h_lo));
        hc_dd_add(hi, lo, __hiloint2double(l_hi, l_lo));
    }
}

__device__ __forceinline__ float hc_f64_to_f32_ro(double v) {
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

// IEEE-754 Double-Double (hi + lo) -> FP32 round-to-odd: preserves signed tail `lo` whenever
// `hi` is an exact even FP32 value (including BF16 overflow midpoint 2^128 - 2^119 = 0x7f7f8000).
__device__ __forceinline__ float hc_dd_to_f32_ro(double hi, double lo) {
    if (isfinite(hi) && isfinite(lo)) {
        const double s = hi + lo;
        if (isfinite(s)) {
            lo = lo - (s - hi);
            hi = s;
        }
    }
    if (!isfinite(hi) || hi == 0.0) return static_cast<float>(hi);
    float f = hc_f64_to_f32_ro(hi);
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

__device__ __forceinline__ void hc_dd_mul(double a_hi, double a_lo, double b, double& o_hi,
                                          double& o_lo) {
    const double p_hi = a_hi * b;
    if (!isfinite(p_hi)) {
        o_hi = p_hi;
        o_lo = 0.0;
        return;
    }
    const double p_lo = fma(a_hi, b, -p_hi) + a_lo * b;
    const double s    = p_hi + p_lo;
    o_hi              = s;
    o_lo              = isfinite(s) ? (p_lo - (s - p_hi)) : 0.0;
}

// Exact 106-bit double-double SiLU: preserves linear (x_hi, x_lo) difference for large positive
// ranks (e.g. 2^60 + 1 vs 2^60, or 2^120 + 1 vs 2^120) and exact 1st-order x_lo derivative inside
// |x| <= 40 so downstream up-projection rank cancellation retains full precision.
__device__ __forceinline__ void hc_silu_dd(double x_hi, double x_lo, double& u_hi, double& u_lo) {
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
            const double corr = -x_hi * hc_sigmoid_f64(-x_hi);
            if (corr != 0.0) hc_dd_add(u_hi, u_lo, corr);
        }
        return;
    }
    if (x_hi < -40.0) {
        u_hi = (x_hi > -745.0) ? (x_hi * hc_sigmoid_f64(x_hi)) : 0.0;
        u_lo = (u_hi != 0.0 && x_lo != 0.0) ? (u_hi * (1.0 + 1.0 / x_hi) * x_lo) : 0.0;
        return;
    }
    if (fabs(x_hi) <= 0.5) {
        // Exact decomposition SiLU(x) = x/2 + (x/2)*tanh(x/2) preserves the quadratic term
        // near zero (e.g. SiLU(2^-60) + SiLU(-2^-60) = 2^-121) without scalar sigmoid loss.
        const double hx = 0.5 * x_hi;
        const double th =
            (fabs(hx) < 1.0e-7) ? (hx * (1.0 - (1.0 / 3.0) * hx * hx)) : tanh(hx);
        u_hi            = hx;
        u_lo            = 0.5 * x_lo;
        const double q0 = hx * th;
        const double q1 = fma(hx, th, -q0);
        if (q0 != 0.0) hc_dd_add(u_hi, u_lo, q0);
        if (q1 != 0.0) hc_dd_add(u_hi, u_lo, q1);
        if (x_lo != 0.0) {
            const double d_corr = (0.5 * th + 0.5 * hx * (1.0 - th * th)) * x_lo;
            if (d_corr != 0.0) hc_dd_add(u_hi, u_lo, d_corr);
        }
        return;
    }
    const double sg = hc_sigmoid_f64(x_hi);
    const double qg = hc_sigmoid_f64(-x_hi);
    const double p0 = x_hi * sg;
    const double p1 = fma(x_hi, sg, -p0) + (sg * (1.0 + x_hi * qg)) * x_lo;
    const double s  = p0 + p1;
    u_hi            = s;
    u_lo            = isfinite(s) ? (p1 - (s - p0)) : 0.0;
}

// 64 x 32-bit exponent bin covering the entire IEEE-754 FP64 exponent range [-1024, +1023].
__device__ __forceinline__ int hc_bin64_f64(double v) {
    const int exp_u =
        int((static_cast<unsigned long long>(__double_as_longlong(v)) >> 52) & 0x7ffULL) - 1023;
    const int b = (exp_u + 1024) >> 5;
    return b < 0 ? 0 : (b > 63 ? 63 : b);
}

__device__ __forceinline__ void hc_dd_add2(double ah, double al, double bh, double bl,
                                           double& oh, double& ol) {
    const double sh = ah + bh;
    const double vs = sh - ah;
    const double sl = (ah - (sh - vs)) + (bh - vs);
    const double th = al + bl;
    const double vt = th - al;
    const double tl = (al - (th - vt)) + (bl - vt);
    const double c  = sl + th;
    const double vh = sh + c;
    const double vl = c - (vh - sh);
    const double w  = tl + vl;
    oh              = vh + w;
    ol              = w - (oh - vh);
}

__device__ __forceinline__ void hc_dd_mul(double ah, double al, double bh, double bl, double& oh,
                                          double& ol) {
    const double ph = ah * bh;
    const double pl = fma(ah, bh, -ph) + (ah * bl + al * bh);
    oh              = ph + pl;
    ol              = pl - (oh - ph);
}

__device__ __forceinline__ void hc_dd_div(double ah, double al, double bh, double bl, double& oh,
                                          double& ol) {
    const double q1 = ah / bh;
    double ph = 0.0, pl = 0.0;
    hc_dd_mul(q1, 0.0, bh, bl, ph, pl);
    double rh = 0.0, rl = 0.0;
    hc_dd_add2(ah, al, -ph, -pl, rh, rl);
    const double q2 = (rh + rl) / bh;
    oh              = q1 + q2;
    ol              = q2 - (oh - q1);
}

// Table-free 106-bit DD expm1(x) (want_m1=true, 0<=x<=2) or exp(x) (want_m1=false, -745<=x<-2).
// Cody-Waite 106-bit range reduction r = x - k*ln(2) (|r| <= 0.347), quarter-angle forward Taylor
// sum_{n=1..17} (r/4)^n / n! (|r/4|^18/18! < 2^-114), and two exact expm1(2t) = 2e + e^2 doublings.
__device__ __forceinline__ void hc_dd_exp_reduce(double xh, double xl, bool want_m1, double& oh,
                                                 double& ol) {
    constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
    constexpr double kLn2Lo = 0x1.abc9e3b39803fp-56;
    const int k             = static_cast<int>(rint(xh / kLn2Hi));
    double rh = xh, rl = xl;
    if (k != 0) {
        const double kd = static_cast<double>(k);
        const double p1 = kd * kLn2Hi;
        const double e1 = fma(kd, kLn2Hi, -p1);
        const double p2 = kd * kLn2Lo;
        const double e2 = fma(kd, kLn2Lo, -p2);
        double kh = 0.0, kl = 0.0;
        hc_dd_add2(p1, e1, p2, e2, kh, kl);
        hc_dd_add2(xh, xl, -kh, -kl, rh, rl);
    }
    const double qh = 0.25 * rh;
    const double ql = 0.25 * rl;
    double sh = qh, sl = ql;
    double th = qh, tl = ql;
#pragma unroll 1
    for (int n = 2; n <= 17; ++n) {
        hc_dd_mul(th, tl, qh, ql, th, tl);
        hc_dd_div(th, tl, static_cast<double>(n), 0.0, th, tl);
        if (th == 0.0 && tl == 0.0) break;
        hc_dd_add2(sh, sl, th, tl, sh, sl);
    }
#pragma unroll 1
    for (int d = 0; d < 2; ++d) {
        double e2h = 0.0, e2l = 0.0;
        hc_dd_mul(sh, sl, sh, sl, e2h, e2l);
        hc_dd_add2(2.0 * sh, 2.0 * sl, e2h, e2l, sh, sl);
    }
    if (want_m1 && k == 0) {
        oh = sh;
        ol = sl;
        return;
    }
    double eh = 0.0, el = 0.0;
    hc_dd_add2(1.0, 0.0, sh, sl, eh, el);
    if (k < -1022) {
        eh = ldexp(ldexp(eh, k + 512), -512);
        el = ldexp(ldexp(el, k + 512), -512);
    } else {
        eh = ldexp(eh, k);
        el = ldexp(el, k);
    }
    if (want_m1) {
        hc_dd_add2(eh, el, -1.0, 0.0, oh, ol);
    } else {
        oh = eh;
        ol = el;
    }
}

// Exact 4-stream collapse (1/4) * sum_{s=0..3} sigmoid(g_hi[s] + g_lo[s]) * z[s] -> FP32 (round-to-odd).
// Evaluates each finite stream independently in 106-bit double-double via symmetric identities:
//   - |g| <= 2:        sigma(sgn*|g|) = 0.5 + sgn * 0.5 * expm1(|g|) / (2 + expm1(|g|))
//   - 2 < |g| <= 745:  sigma(sgn*|g|) = (sgn>0 ? 1 : 0) - sgn * exp(-|g|) / (1 + exp(-|g|))
//   - |g| > 745:       sigma(sgn*|g|) = (sgn>0 ? 1 : 0)
// Zero cross-stream anchoring, zero piecewise seams, exact complementary symmetry sigma(-x)=1-sigma(x),
// and 64 x 32-bit exponent-binned DD accumulation across [-1024, +1023].
__device__ __forceinline__ float hc_collapse4_exact_dd(
    double gh0, double gh1, double gh2, double gh3, double gl0, double gl1, double gl2, double gl3,
    double z0, double z1, double z2, double z3) {
    auto sel = [](int s, double v0, double v1, double v2, double v3) {
        return (s == 0) ? v0 : ((s == 1) ? v1 : ((s == 2) ? v2 : v3));
    };
    unsigned nf = 0u;
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const double a  = sel(s, gh0, gh1, gh2, gh3);
        const double d  = sel(s, gl0, gl1, gl2, gl3);
        const double zs = sel(s, z0, z1, z2, z3);
        if (!isfinite(a) || !isfinite(d) || !isfinite(zs)) {
            const double v = hc_sigmoid_f64(a) * zs;
            if (!isfinite(v)) nf |= isnan(v) ? 1u : (v > 0.0 ? 2u : 4u);
        }
    }
    if (__builtin_expect(nf != 0u, false)) {
        if ((nf & 1u) != 0u || nf == 6u) return __uint_as_float(0x7fc00000u);
        return (nf & 2u) != 0u ? __uint_as_float(0x7f800000u) : __uint_as_float(0xff800000u);
    }

    auto visit_terms = [&](auto&& fn) {
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const double zs = sel(s, z0, z1, z2, z3);
            if (zs == 0.0) continue;
            double a = sel(s, gh0, gh1, gh2, gh3);
            double d = sel(s, gl0, gl1, gl2, gl3);
            if (!isfinite(a) || !isfinite(d)) {
                const double v = hc_sigmoid_f64(a) * zs;
                if (v != 0.0) fn(v);
                continue;
            }
            const double sm = a + d;
            if (isfinite(sm)) {
                d = d - (sm - a);
                a = sm;
            }
            const double sgn = (a > 0.0 || (a == 0.0 && d >= 0.0)) ? 1.0 : -1.0;
            const double ah  = (sgn > 0.0) ? a : -a;
            const double al  = (sgn > 0.0) ? d : -d;
            double p0 = 0.0, qh = 0.0, ql = 0.0;
            if (ah > 745.0) {
                p0 = (sgn > 0.0) ? 1.0 : 0.0;
            } else if (ah <= 2.0) {
                p0 = 0.5;
                if (ah != 0.0 || al != 0.0) {
                    double eh = 0.0, el = 0.0, dh = 0.0, dl = 0.0;
                    hc_dd_exp_reduce(ah, al, true, eh, el);
                    hc_dd_add2(2.0, 0.0, eh, el, dh, dl);
                    hc_dd_div(eh, el, dh, dl, qh, ql);
                    qh *= 0.5 * sgn;
                    ql *= 0.5 * sgn;
                }
            } else {
                p0 = (sgn > 0.0) ? 1.0 : 0.0;
                double eh = 0.0, el = 0.0, dh = 0.0, dl = 0.0;
                hc_dd_exp_reduce(-ah, -al, false, eh, el);
                hc_dd_add2(1.0, 0.0, eh, el, dh, dl);
                hc_dd_div(eh, el, dh, dl, qh, ql);
                if (sgn > 0.0) {
                    qh = -qh;
                    ql = -ql;
                }
            }
            if (p0 != 0.0) fn(p0 * zs);
            if (qh != 0.0) {
                const double m0 = qh * zs;
                const double m1 = fma(qh, zs, -m0);
                if (m0 != 0.0) fn(m0);
                if (m1 != 0.0) fn(m1);
            }
            if (ql != 0.0) {
                const double m2 = ql * zs;
                const double m3 = fma(ql, zs, -m2);
                if (m2 != 0.0) fn(m2);
                if (m3 != 0.0) fn(m3);
            }
        }
    };

    unsigned long long used_bins = 0ULL;
    visit_terms([&](double v) {
        if (v != 0.0) used_bins |= (1ULL << hc_bin64_f64(v));
    });
    if (used_bins == 0ULL) return 0.0f;

    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0ULL) {
        const int b = 63 - __clzll(used_bins);
        used_bins &= ~(1ULL << b);
        double bhi = 0.0, blo = 0.0;
        visit_terms([&](double v) {
            if (v != 0.0 && hc_bin64_f64(v) == b) hc_dd_add(bhi, blo, v);
        });
        if (bhi != 0.0) hc_dd_add(hi, lo, bhi);
        if (blo != 0.0) hc_dd_add(hi, lo, blo);
    }
    return hc_dd_to_f32_ro(hi * 0.25, lo * 0.25);
}

template <int GroupWidth>
__device__ __forceinline__ double hc_group_xor_sum_f64(unsigned mask, double v) {
#pragma unroll
    for (int d = GroupWidth / 2; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(mask, __double2loint(v), d, GroupWidth);
        const int hi = __shfl_xor_sync(mask, __double2hiint(v), d, GroupWidth);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

template <int GroupWidth>
__device__ __forceinline__ unsigned hc_group_xor_or_u32(unsigned mask, unsigned v) {
#pragma unroll
    for (int d = GroupWidth / 2; d > 0; d >>= 1) v |= __shfl_xor_sync(mask, v, d, GroupWidth);
    return v;
}

// Cold-path exact 32-bin double-double BF16*BF16 dot over kTotal=8192 for HC injection weights.
template <class LoadZ>
__device__ __forceinline__ double hc_exact_bf16_inj_dot_f64(int lane,
                                                            const __nv_bfloat16* __restrict__ w_row,
                                                            LoadZ&& load_z_u4) {
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
#pragma unroll 1
    for (int vec = lane; vec < kTotal / 8; vec += 32) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row) + vec);
        const uint4 xv = load_z_u4(vec);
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
                lane_bins |= (1u << hc_exp_bin_f64(p0));
            if (!isfinite(p1))
                nf_flags |= isnan(p1) ? 1u : (p1 > 0.0 ? 2u : 4u);
            else if (p1 != 0.0)
                lane_bins |= (1u << hc_exp_bin_f64(p1));
        }
    }
    nf_flags = hc_group_xor_or_u32<32>(0xffffffffu, nf_flags);
    if (nf_flags != 0u) {
        if ((nf_flags & 1u) != 0u || nf_flags == 6u)
            return __longlong_as_double(0x7ff8000000000000ULL);
        return (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                     : __longlong_as_double(0xfff0000000000000ULL);
    }
    unsigned used_bins = hc_group_xor_or_u32<32>(0xffffffffu, lane_bins);
    if (used_bins == 0u) return 0.0;
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bhi = 0.0, blo = 0.0;
#pragma unroll 1
        for (int vec = lane; vec < kTotal / 8; vec += 32) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row) + vec);
            const uint4 xv = load_z_u4(vec);
            const unsigned ww[4]{wv.x, wv.y, wv.z, wv.w};
            const unsigned xx[4]{xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = common::bf16x2_bits_to_float2(ww[j]);
                const float2 xf = common::bf16x2_bits_to_float2(xx[j]);
                const double p0 = static_cast<double>(wf.x) * static_cast<double>(xf.x);
                const double p1 = static_cast<double>(wf.y) * static_cast<double>(xf.y);
                if (p0 != 0.0 && hc_exp_bin_f64(p0) == b) hc_dd_add(bhi, blo, p0);
                if (p1 != 0.0 && hc_exp_bin_f64(p1) == b) hc_dd_add(bhi, blo, p1);
            }
        }
        hc_warp_dd_sum(bhi, blo);
        if (bhi != 0.0) hc_dd_add(hi, lo, bhi);
        if (blo != 0.0) hc_dd_add(hi, lo, blo);
    }
    return hi + lo;
}

// Cooperative exact exponent-binned FP64 double-double dot over kTotal=8192 (0 SMEM, 0 LOCAL, 0 STACK).
// Always runs unconditional 32-bin 106-bit double-double reduction and outputs (out_hi, out_lo) so
// surviving rank differences (e.g. 2^60 + 1 vs 2^60) are preserved through SiLU and up-dot cancellation.
template <int GroupWidth, class LoadX>
__device__ __forceinline__ void hc_exact_dot_fp8_k8192_dd_f64(unsigned mask, int glane,
                                                              const std::uint8_t* wr,
                                                              LoadX&& load_x, double& out_hi,
                                                              double& out_lo) {
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
    double fast_hi     = 0.0;
    double fast_lo     = 0.0;
    double fast_abs    = 0.0;
#pragma unroll 1
    for (int k = glane * 16; k < kTotal; k += GroupWidth * 16) {
        const uint4 codes = __ldg(reinterpret_cast<const uint4*>(wr + k));
        uint4 x0, x1;
        load_x(k, x0, x1);
        const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
        const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            half2 h0, h1;
            fp8_u32_to_half2x2(cw[i], h0, h1);
            const float2 w0 = __half22float2(h0);
            const float2 w1 = __half22float2(h1);
            const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
            const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
            const double p[4]{double(a0.x) * double(w0.x), double(a0.y) * double(w0.y),
                              double(a1.x) * double(w1.x), double(a1.y) * double(w1.y)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!isfinite(p[j])) {
                    nf_flags |= isnan(p[j]) ? 1u : (p[j] > 0.0 ? 2u : 4u);
                } else if (p[j] != 0.0) {
                    lane_bins |= (1u << hc_exp_bin_f64(p[j]));
                    if constexpr (GroupWidth == 32) {
                        hc_dd_add(fast_hi, fast_lo, p[j]);
                        fast_abs += fabs(p[j]);
                    }
                }
            }
        }
    }
    nf_flags = hc_group_xor_or_u32<GroupWidth>(mask, nf_flags);
    if (__builtin_expect(nf_flags != 0u, false)) {
        out_lo = 0.0;
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) {
            out_hi = __longlong_as_double(0x7ff8000000000000ULL);
            return;
        }
        out_hi = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                       : __longlong_as_double(0xfff0000000000000ULL);
        return;
    }
    unsigned used_bins = hc_group_xor_or_u32<GroupWidth>(mask, lane_bins);
    if (used_bins == 0u) {
        out_hi = 0.0;
        out_lo = 0.0;
        return;
    }
    // Single-pass 106-bit DD fast path: when all nonzero products lie within <= 3 adjacent 18-bit
    // bins (<= 54 bits span) OR <= 4 bins (<= 72 bits span) with |sum| >= 1e-12 * sum|p|, 106-bit
    // DD preserves >= 52-66 exact bits past cancellation without multi-bin re-reads.
    if constexpr (GroupWidth == 32) {
        const int span = (31 - __clz(used_bins)) - (__ffs(used_bins) - 1);
        if (__builtin_expect(span <= 3, true)) {
            hc_warp_dd_sum(fast_hi, fast_lo);
            fast_abs = hc_group_xor_sum_f64<32>(0xffffffffu, fast_abs);
            if (__builtin_expect(
                    isfinite(fast_hi) && isfinite(fast_lo) && isfinite(fast_abs) &&
                        (span <= 2 || fabs(fast_hi) >= 1.0e-12 * fast_abs),
                    true)) {
                out_hi = fast_hi;
                out_lo = fast_lo;
                return;
            }
        }
    }
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bhi = 0.0, blo = 0.0;
#pragma unroll 1
        for (int k = glane * 16; k < kTotal; k += GroupWidth * 16) {
            const uint4 codes = __ldg(reinterpret_cast<const uint4*>(wr + k));
            uint4 x0, x1;
            load_x(k, x0, x1);
            const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
            const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 h0, h1;
                fp8_u32_to_half2x2(cw[i], h0, h1);
                const float2 w0 = __half22float2(h0);
                const float2 w1 = __half22float2(h1);
                const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
                const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
                const double p[4]{double(a0.x) * double(w0.x), double(a0.y) * double(w0.y),
                                  double(a1.x) * double(w1.x), double(a1.y) * double(w1.y)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (p[j] != 0.0 && hc_exp_bin_f64(p[j]) == b) hc_dd_add(bhi, blo, p[j]);
                }
            }
        }
        if constexpr (GroupWidth == 32) {
            hc_warp_dd_sum(bhi, blo);
        } else {
            bhi = hc_group_xor_sum_f64<GroupWidth>(mask, bhi);
            blo = hc_group_xor_sum_f64<GroupWidth>(mask, blo);
        }
        if (bhi != 0.0) hc_dd_add(hi, lo, bhi);
        if (blo != 0.0) hc_dd_add(hi, lo, blo);
    }
    out_hi = hi;
    out_lo = lo;
}

template <int GroupWidth, class LoadX>
__device__ __forceinline__ double hc_exact_dot_fp8_k8192_f64(unsigned mask, int glane,
                                                             const std::uint8_t* wr,
                                                             LoadX&& load_x) {
    double hi = 0.0, lo = 0.0;
    hc_exact_dot_fp8_k8192_dd_f64<GroupWidth>(mask, glane, wr, load_x, hi, lo);
    return hi + lo;
}

template <int GroupWidth>
__device__ __forceinline__ void hc_exact_dot_fp8_bf16_dd_f64(unsigned mask, int glane,
                                                             const std::uint8_t* wr,
                                                             const __nv_bfloat16* zx,
                                                             double& out_hi, double& out_lo) {
    hc_exact_dot_fp8_k8192_dd_f64<GroupWidth>(mask, glane, wr,
                                              [zx](int k, uint4& x0, uint4& x1) {
                                                  x0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                                                  x1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                                              },
                                              out_hi, out_lo);
}

template <int GroupWidth>
__device__ __forceinline__ double hc_exact_dot_fp8_bf16_f64(unsigned mask, int glane,
                                                            const std::uint8_t* wr,
                                                            const __nv_bfloat16* zx) {
    double hi = 0.0, lo = 0.0;
    hc_exact_dot_fp8_bf16_dd_f64<GroupWidth>(mask, glane, wr, zx, hi, lo);
    return hi + lo;
}

// Warp-cooperative exact 64 x 32-bit exponent-binned DD up-projection dot over kRank=256
// from per-lane register slices (u_hi[0..7], u_lo[0..7]). Outputs exact 106-bit (out_hi, out_lo)
// so both rank cancellation and tiny cross-stream logit differences (e.g. 1 + 2^-60 vs 1) survive.
__device__ __forceinline__ void hc_exact_up_dot_dd_warp_reg(int lane,
                                                            const std::uint8_t* __restrict__ wr,
                                                            const double (&u_hi)[8],
                                                            const double (&u_lo)[8],
                                                            __nv_bfloat16 up_scale, double& out_hi,
                                                            double& out_lo) {
    const double sc64            = 256.0 * static_cast<double>(__bfloat162float(up_scale));
    unsigned long long lane_bins = 0ULL;
    unsigned nf_flags            = 0u;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx      = step * 32 + lane;
        const unsigned w32 = __ldg(reinterpret_cast<const unsigned*>(wr) + idx);
        half2 h0, h1;
        fp8_u32_to_half2x2(w32, h0, h1);
        const float2 w0 = __half22float2(h0);
        const float2 w1 = __half22float2(h1);
        const int u0    = step * 4;
        const double wv[4]{double(w0.x), double(w0.y), double(w1.x), double(w1.y)};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const double ph = u_hi[u0 + j] * wv[j];
            if (!isfinite(ph)) {
                nf_flags |= isnan(ph) ? 1u : (ph > 0.0 ? 2u : 4u);
            } else if (ph != 0.0) {
                lane_bins |= (1ULL << hc_bin64_f64(ph));
            }
            const double pl = u_lo[u0 + j] * wv[j];
            if (!isfinite(pl)) {
                nf_flags |= isnan(pl) ? 1u : (pl > 0.0 ? 2u : 4u);
            } else if (pl != 0.0) {
                lane_bins |= (1ULL << hc_bin64_f64(pl));
            }
        }
    }
    nf_flags = hc_group_xor_or_u32<32>(0xffffffffu, nf_flags);
    if (__builtin_expect(nf_flags != 0u, false)) {
        out_lo = 0.0;
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) {
            out_hi = __longlong_as_double(0x7ff8000000000000ULL);
            return;
        }
        const double inf_v = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                                   : __longlong_as_double(0xfff0000000000000ULL);
        out_hi             = inf_v * sc64;
        return;
    }
    const unsigned b_lo =
        hc_group_xor_or_u32<32>(0xffffffffu, static_cast<unsigned>(lane_bins & 0xffffffffULL));
    const unsigned b_hi =
        hc_group_xor_or_u32<32>(0xffffffffu, static_cast<unsigned>(lane_bins >> 32));
    unsigned long long used_bins =
        (static_cast<unsigned long long>(b_hi) << 32) | static_cast<unsigned long long>(b_lo);
    if (used_bins == 0ULL) {
        out_hi = 0.0 * sc64;
        out_lo = 0.0;
        return;
    }
    double hi = 0.0, lo = 0.0;
#pragma unroll 1
    while (used_bins != 0ULL) {
        const int b = 63 - __clzll(used_bins);
        used_bins &= ~(1ULL << b);
        double bhi = 0.0, blo = 0.0;
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int idx      = step * 32 + lane;
            const unsigned w32 = __ldg(reinterpret_cast<const unsigned*>(wr) + idx);
            half2 h0, h1;
            fp8_u32_to_half2x2(w32, h0, h1);
            const float2 w0 = __half22float2(h0);
            const float2 w1 = __half22float2(h1);
            const int u0    = step * 4;
            const double wv[4]{double(w0.x), double(w0.y), double(w1.x), double(w1.y)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const double wj = wv[j];
                const double uh = u_hi[u0 + j];
                const double ph = uh * wj;
                if (ph != 0.0 && hc_bin64_f64(ph) == b) {
                    const double phe = fma(uh, wj, -ph);
                    hc_dd_add(bhi, blo, ph);
                    if (phe != 0.0) hc_dd_add(bhi, blo, phe);
                }
                const double ul = u_lo[u0 + j];
                if (ul != 0.0) {
                    const double pl = ul * wj;
                    if (pl != 0.0 && hc_bin64_f64(pl) == b) {
                        const double ple = fma(ul, wj, -pl);
                        hc_dd_add(bhi, blo, pl);
                        if (ple != 0.0) hc_dd_add(bhi, blo, ple);
                    }
                }
            }
        }
        hc_warp_dd_sum(bhi, blo);
        if (bhi != 0.0) hc_dd_add(hi, lo, bhi);
        if (blo != 0.0) hc_dd_add(hi, lo, blo);
    }
    hc_dd_mul(hi, lo, sc64, out_hi, out_lo);
}

__device__ __forceinline__ void hc_exact_up_dot_dd_warp(int lane,
                                                        const std::uint8_t* __restrict__ wr,
                                                        const double* u_hi_ptr,
                                                        const double* u_lo_ptr,
                                                        __nv_bfloat16 up_scale, double& out_hi,
                                                        double& out_lo) {
    double u_hi[8];
    double u_lo[8];
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int k0     = (step * 32 + lane) * 4;
        const double2 h0 = *reinterpret_cast<const double2*>(u_hi_ptr + k0);
        const double2 h1 = *reinterpret_cast<const double2*>(u_hi_ptr + k0 + 2);
        u_hi[step * 4 + 0] = h0.x;
        u_hi[step * 4 + 1] = h0.y;
        u_hi[step * 4 + 2] = h1.x;
        u_hi[step * 4 + 3] = h1.y;
        if (u_lo_ptr) {
            const double2 l0 = *reinterpret_cast<const double2*>(u_lo_ptr + k0);
            const double2 l1 = *reinterpret_cast<const double2*>(u_lo_ptr + k0 + 2);
            u_lo[step * 4 + 0] = l0.x;
            u_lo[step * 4 + 1] = l0.y;
            u_lo[step * 4 + 2] = l1.x;
            u_lo[step * 4 + 3] = l1.y;
        } else {
            u_lo[step * 4 + 0] = 0.0;
            u_lo[step * 4 + 1] = 0.0;
            u_lo[step * 4 + 2] = 0.0;
            u_lo[step * 4 + 3] = 0.0;
        }
    }
    hc_exact_up_dot_dd_warp_reg(lane, wr, u_hi, u_lo, up_scale, out_hi, out_lo);
}

// Compute all 4 BF16 injection dots in a single pass over z[8192, M].
__global__ __launch_bounds__(256) void hc_inject_v100_kernel(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ out_j, int count) {
    const int tok = int(blockIdx.x);
    if (tok >= count) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* zx = z + std::int64_t(tok) * kTotal;

    double dots[kStreams]{};
    float abs_dots[kStreams]{};
    for (int i = tid * 8; i < kTotal; i += 256 * 8) {
        const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(zx + i));
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(w_inj + s * kTotal + i));
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            dots[s] = fma(double(x0.x), double(w0.x), fma(double(x0.y), double(w0.y), dots[s]));
            dots[s] = fma(double(x1.x), double(w1.x), fma(double(x1.y), double(w1.y), dots[s]));
            dots[s] = fma(double(x2.x), double(w2.x), fma(double(x2.y), double(w2.y), dots[s]));
            dots[s] = fma(double(x3.x), double(w3.x), fma(double(x3.y), double(w3.y), dots[s]));
            abs_dots[s] = fmaf(fabsf(x0.x), fabsf(w0.x), fmaf(fabsf(x0.y), fabsf(w0.y), abs_dots[s]));
            abs_dots[s] = fmaf(fabsf(x1.x), fabsf(w1.x), fmaf(fabsf(x1.y), fabsf(w1.y), abs_dots[s]));
            abs_dots[s] = fmaf(fabsf(x2.x), fabsf(w2.x), fmaf(fabsf(x2.y), fabsf(w2.y), abs_dots[s]));
            abs_dots[s] = fmaf(fabsf(x3.x), fabsf(w3.x), fmaf(fabsf(x3.y), fabsf(w3.y), abs_dots[s]));
        }
    }
    __shared__ double sums[kStreams][8];
    __shared__ float abs_sums[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const double v = hc_group_xor_sum_f64<32>(0xffffffffu, dots[s]);
        const float va = common::warp_reduce_sum(abs_dots[s]);
        if (lane == 0) {
            sums[s][warp]     = v;
            abs_sums[s][warp] = va;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const auto* zx_u4 = reinterpret_cast<const uint4*>(zx);
#pragma unroll 1
        for (int s = 0; s < kStreams; ++s) {
            double total = 0.0;
            double atot  = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                total += sums[s][w];
                atot += static_cast<double>(abs_sums[s][w]);
            }
            if (__builtin_expect(!isfinite(total) || !isfinite(atot) ||
                                     (atot > 0.0 && 1.0e-12 * atot > 1.0e-6 * fmax(1.0, fabs(total))),
                                 false)) {
                total = hc_exact_bf16_inj_dot_f64(
                    lane, w_inj + s * kTotal, [zx_u4](int vec) { return __ldg(zx_u4 + vec); });
            }
            if (lane == 0)
                out_j[std::int64_t(tok) * kStreams + s] =
                    static_cast<float>(2.0 * hc_sigmoid_f64(total * 0.25));
        }
    }
}

// ---------- Combine-Norm + Inject (3 <= M <= 16): 4*M CTAs x 256 threads ----------
// In-place residual update, L2-resident BF16 z_norm (no z_fp16 buffer -> 44% below baseline WS),
// down_sum + down_abs_sum zeroing (zero cudaMemsetAsync), and inline FP64 w_inj partial dots.
template <bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_combine_norm_inject_v100_kernel(
    hc::Operands o, __nv_bfloat16* __restrict__ z_norm_dst, double* __restrict__ down_sum,
    float* __restrict__ down_abs_sum, const __nv_bfloat16* __restrict__ w_inj,
    double* __restrict__ inj_partials, float* __restrict__ inj_abs_partials) {
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    const int s             = int(blockIdx.x); // 0..3
    const int tok           = int(blockIdx.y); // 0..m-1
    const int tid           = int(threadIdx.x); // 0..255
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const std::int64_t row  = std::int64_t(tok) * kStreams + s;
    const int elem          = tid * 8;

    if (s == 0) {
        const std::int64_t d_idx = std::int64_t(tok) * kRank + tid;
        down_sum[d_idx]          = 0.0;
        down_abs_sum[d_idx]      = 0.0f;
    }

    const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth + elem));
    // Ordinary vector load for o.input since it may alias o.residual in place.
    const uint4 h_bits = *reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(o.input) + row * kWidth + elem);
    const uint4 y_bits = __ldg(reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(tok) * kWidth + elem));

    // Prefetch first two injection weight vectors before the RMS reduction barrier.
    uint4 inj_w0{}, inj_w1{};
    if constexpr (HasInject) {
        inj_w0 = __ldg(reinterpret_cast<const uint4*>(w_inj + 0 * kTotal + s * kWidth + elem));
        inj_w1 = __ldg(reinterpret_cast<const uint4*>(w_inj + 1 * kTotal + s * kWidth + elem));
    }

    const auto gain = common::load_vec<common::Bf16x8Pack>(&gain_bits);
    auto h          = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto y    = common::load_vec<common::Bf16x8Pack>(&y_bits);
    const float j   = Unit ? 1.0f : o.injection[row];

    double sum_d = 0.0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
        const auto f = __bfloat1622float2(h.pair[p]);
        sum_d        = fma(double(f.x), double(f.x), fma(double(f.y), double(f.y), sum_d));
    }
    __shared__ double warp_sums_d[8];
    __shared__ double inv_s;
    sum_d = hc_group_xor_sum_f64<32>(0xffffffffu, sum_d);
    if (lane == 0) warp_sums_d[warp] = sum_d;
    __syncthreads();
    if (tid == 0) {
        double tot_d = 0.0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot_d += warp_sums_d[w];
        inv_s = rsqrt(tot_d * (1.0 / double(kWidth)) + double(o.epsilon));
    }
    __syncthreads();
    const double inv = inv_s;

    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
    const uint4 norm_u4 = common::load_vec<uint4>(&norm);

    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(o.residual) + row * kWidth + elem) =
        common::load_vec<uint4>(&h);
    *reinterpret_cast<uint4*>(z_norm_dst + row * kWidth + elem) = norm_u4;

    if constexpr (HasInject) {
        __shared__ double warp_inj[kStreams][8];
        __shared__ float warp_inj_abs[kStreams][8];
        const uint4 inj_w2 =
            __ldg(reinterpret_cast<const uint4*>(w_inj + 2 * kTotal + s * kWidth + elem));
        const uint4 inj_w3 =
            __ldg(reinterpret_cast<const uint4*>(w_inj + 3 * kTotal + s * kWidth + elem));
        const uint4 inj_wv[kStreams]{inj_w0, inj_w1, inj_w2, inj_w3};
        const float2 xf[4]{common::bf16x2_bits_to_float2(norm_u4.x),
                           common::bf16x2_bits_to_float2(norm_u4.y),
                           common::bf16x2_bits_to_float2(norm_u4.z),
                           common::bf16x2_bits_to_float2(norm_u4.w)};
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            const uint4 wv  = inj_wv[r];
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            double dot = fma(double(xf[0].x), double(w0.x), double(xf[0].y) * double(w0.y));
            dot        = fma(double(xf[1].x), double(w1.x), fma(double(xf[1].y), double(w1.y), dot));
            dot        = fma(double(xf[2].x), double(w2.x), fma(double(xf[2].y), double(w2.y), dot));
            dot        = fma(double(xf[3].x), double(w3.x), fma(double(xf[3].y), double(w3.y), dot));
            float adot = fmaf(fabsf(xf[0].x), fabsf(w0.x), fabsf(xf[0].y) * fabsf(w0.y));
            adot       = fmaf(fabsf(xf[1].x), fabsf(w1.x), fmaf(fabsf(xf[1].y), fabsf(w1.y), adot));
            adot       = fmaf(fabsf(xf[2].x), fabsf(w2.x), fmaf(fabsf(xf[2].y), fabsf(w2.y), adot));
            adot       = fmaf(fabsf(xf[3].x), fabsf(w3.x), fmaf(fabsf(xf[3].y), fabsf(w3.y), adot));
            dot        = hc_group_xor_sum_f64<32>(0xffffffffu, dot);
            adot       = common::warp_reduce_sum(adot);
            if (lane == 0) {
                warp_inj[r][warp]     = dot;
                warp_inj_abs[r][warp] = adot;
            }
        }
        __syncthreads();
        if (tid < kStreams) {
            double acc = 0.0;
            float aacc = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                acc += warp_inj[tid][w];
                aacc += warp_inj_abs[tid][w];
            }
            inj_partials[row * kStreams + tid]     = acc;
            inj_abs_partials[row * kStreams + tid] = aacc;
        }
    }
}

// ---------- Down M >= 3: 2D 4x4 Register-Tiled Native Volta FP64 Split-K FMA ----------
// Each warp computes 4 down rows x 4 tokens (16 double accumulators, 0 SMEM barriers in K loop),
// amortizing FP32->FP64 conversions 4x and z loads 4x. Only warp 0 tracks z_l1/z_nf (broadcast via
// 16 B SMEM once after the K loop), and CacheW=true keeps the 2 MiB W_down hot in 6 MiB L2 for M>4.
// PreFp16=false reads BF16 z_ptr; PreFp16=true reads power-of-2 scaled FP16 z_ptr.
template <bool PreFp16 = false, bool CacheW = false>
__global__ __launch_bounds__(128, 4) void hc_down_fp64_2d_v100_kernel(
    const void* __restrict__ z_ptr, const std::uint8_t* __restrict__ codes,
    double* __restrict__ down_sum, float* __restrict__ down_abs_sum, int count, int num_splits) {
    const int tid         = int(threadIdx.x);
    const int warp        = tid >> 5; // 0..3 (4 warps x 4 rows = 16 rows/CTA)
    const int lane        = tid & 31;
    const int row0        = (int(blockIdx.x) * 4 + warp) * 4;
    const int split       = int(blockIdx.y);
    const int tok0        = int(blockIdx.z) * 4;
    const int local_count = min(4, count - tok0);
    if (local_count <= 0) return;

    __shared__ float s_zabs[4];

    const int block_k = kTotal / num_splits;
    const int k_begin = split * block_k;
    const int k_end   = k_begin + block_k;
    const auto* z_u4  = static_cast<const uint4*>(z_ptr);

    double acc[4][4]{};
    float z_l1[4]{};
    unsigned w_nan_acc[4]{};
    unsigned z_nf_acc[4]{};

    for (int k = k_begin + lane * 8; k < k_end; k += 256) {
        uint2 cw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const auto* wp =
                reinterpret_cast<const uint2*>(codes + std::int64_t(row0 + r) * kTotal + k);
            cw[r] = CacheW ? __ldg(wp) : __ldcs(wp);
        }
        const int kv = k >> 3;
        uint4 zv[4]{};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < local_count) {
                zv[t] = __ldg(z_u4 + std::int64_t(tok0 + t) * (kTotal / 8) + kv);
            }
        }
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float2 wf_lo[4], wf_hi[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned word = (sub == 0) ? cw[r].x : cw[r].y;
                w_nan_acc[r] |= (word & 0x7f7f7f7fu) + 0x01010101u;
                half2 h0, h1;
                fp8_u32_to_half2x2_raw(word, h0, h1);
                wf_lo[r] = __half22float2(h0);
                wf_hi[r] = __half22float2(h1);
            }
            float2 af_lo[4], af_hi[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned w0 = (sub == 0) ? zv[t].x : zv[t].z;
                const unsigned w1 = (sub == 0) ? zv[t].y : zv[t].w;
                if constexpr (PreFp16) {
                    if (warp == 0) {
                        z_nf_acc[t] |= ((w0 & 0x7fff7fffu) + 0x04000400u) |
                                       ((w1 & 0x7fff7fffu) + 0x04000400u);
                    }
                    af_lo[t] = __half22float2(*reinterpret_cast<const half2*>(&w0));
                    af_hi[t] = __half22float2(*reinterpret_cast<const half2*>(&w1));
                } else {
                    if (warp == 0) {
                        z_nf_acc[t] |= ((w0 & 0x7fff7fffu) + 0x00800080u) |
                                       ((w1 & 0x7fff7fffu) + 0x00800080u);
                    }
                    af_lo[t] = common::bf16x2_bits_to_float2(w0);
                    af_hi[t] = common::bf16x2_bits_to_float2(w1);
                }
                if (warp == 0) {
                    z_l1[t] += (fabsf(af_lo[t].x) + fabsf(af_lo[t].y)) +
                               (fabsf(af_hi[t].x) + fabsf(af_hi[t].y));
                }
            }
            auto step_4x4 = [&](const double (&da)[4], const double (&dw)[4]) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        acc[r][t] = fma(da[t], dw[r], acc[r][t]);
                    }
                }
            };
            {
                const double da[4]{static_cast<double>(af_lo[0].x),
                                   static_cast<double>(af_lo[1].x),
                                   static_cast<double>(af_lo[2].x),
                                   static_cast<double>(af_lo[3].x)};
                const double dw[4]{static_cast<double>(wf_lo[0].x),
                                   static_cast<double>(wf_lo[1].x),
                                   static_cast<double>(wf_lo[2].x),
                                   static_cast<double>(wf_lo[3].x)};
                step_4x4(da, dw);
            }
            {
                const double da[4]{static_cast<double>(af_lo[0].y),
                                   static_cast<double>(af_lo[1].y),
                                   static_cast<double>(af_lo[2].y),
                                   static_cast<double>(af_lo[3].y)};
                const double dw[4]{static_cast<double>(wf_lo[0].y),
                                   static_cast<double>(wf_lo[1].y),
                                   static_cast<double>(wf_lo[2].y),
                                   static_cast<double>(wf_lo[3].y)};
                step_4x4(da, dw);
            }
            {
                const double da[4]{static_cast<double>(af_hi[0].x),
                                   static_cast<double>(af_hi[1].x),
                                   static_cast<double>(af_hi[2].x),
                                   static_cast<double>(af_hi[3].x)};
                const double dw[4]{static_cast<double>(wf_hi[0].x),
                                   static_cast<double>(wf_hi[1].x),
                                   static_cast<double>(wf_hi[2].x),
                                   static_cast<double>(wf_hi[3].x)};
                step_4x4(da, dw);
            }
            {
                const double da[4]{static_cast<double>(af_hi[0].y),
                                   static_cast<double>(af_hi[1].y),
                                   static_cast<double>(af_hi[2].y),
                                   static_cast<double>(af_hi[3].y)};
                const double dw[4]{static_cast<double>(wf_hi[0].y),
                                   static_cast<double>(wf_hi[1].y),
                                   static_cast<double>(wf_hi[2].y),
                                   static_cast<double>(wf_hi[3].y)};
                step_4x4(da, dw);
            }
        }
    }

    if (warp == 0) {
        unsigned z_nf = 0u;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if ((z_nf_acc[t] & 0x80008000u) != 0u) z_nf |= (1u << t);
        }
        z_nf = hc_group_xor_or_u32<32>(0xffffffffu, z_nf);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float l1_tot = z_l1[t];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) l1_tot += __shfl_xor_sync(0xffffffffu, l1_tot, d);
            if (lane == 0) {
                const bool tok_nf = ((z_nf & (1u << t)) != 0u) || !isfinite(l1_tot);
                s_zabs[t]         = tok_nf ? CUDART_INF_F : (1.7501f * l1_tot);
            }
        }
    }
    __syncthreads();

    unsigned w_nan_bits = 0u;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if ((w_nan_acc[r] & 0x80808080u) != 0u) w_nan_bits |= (1u << r);
    }
    w_nan_bits = hc_group_xor_or_u32<32>(0xffffffffu, w_nan_bits);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < local_count) {
            const float base_abs = s_zabs[t];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const double sum_d = hc_group_xor_sum_f64<32>(0xffffffffu, acc[r][t]);
                const float abs_f  = ((w_nan_bits & (1u << r)) != 0u) ? CUDART_INF_F : base_abs;
                if (lane == 0) {
                    const std::int64_t idx = std::int64_t(tok0 + t) * kRank + (row0 + r);
                    if (num_splits == 1) {
                        down_sum[idx]     = sum_d;
                        down_abs_sum[idx] = abs_f;
                    } else {
                        atomicAdd(down_sum + idx, sum_d);
                        atomicAdd(down_abs_sum + idx, abs_f);
                    }
                }
            }
        }
    }
}

inline int hc_down_fp64_2d_splits(int m) {
    if (m <= 4) return 16;
    if (m <= 8) return 8;
    if (m <= 16) return 4;
    if (m <= 32) return 2;
    return 1;
}

__global__ __launch_bounds__(256, 2) void hc_down_reduce_v100_kernel(
    double* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const __nv_bfloat16* __restrict__ z_bf16, float* __restrict__ scales_out,
    std::uint8_t* __restrict__ fb_out, float* __restrict__ u_eb_out,
    float* __restrict__ u_dn_eb_out, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, half* __restrict__ out_u_fp16,
    half* __restrict__ out_u_lo_fp16, int count, double down_err_mult = 1.0e-12,
    const double* __restrict__ inj_partials = nullptr,
    const float* __restrict__ inj_abs_partials = nullptr,
    const __nv_bfloat16* __restrict__ w_inj = nullptr, float* __restrict__ j_out = nullptr) {
    const int tok = int(blockIdx.x);
    const int row = int(threadIdx.x); // 0..255
    if (tok >= count) return;

    const double acc          = down_sum[std::int64_t(tok) * kRank + row];
    const float abs_sum       = down_abs_sum[std::int64_t(tok) * kRank + row];
    const __nv_bfloat16 dn_sc = scales[row];

    double u64      = 0.0;
    double du_dn    = hc_down_rank_u64(acc, down_err_mult * static_cast<double>(abs_sum), dn_sc, u64);
    const bool nf_r = !isfinite(du_dn) || !isfinite(u64);

    __shared__ double s_post_dsq[8];
    __shared__ unsigned s_nf[8];
    __shared__ double s_post_dsq2[8];
    __shared__ unsigned s_nf2[8];
    __shared__ unsigned wmax[8];
    __shared__ unsigned s_ufb[8];
    __shared__ float s_eusq[8];
    __shared__ float s_ursq[8];

    auto reduce_u_scale = [&](double u_val, double du_val, bool& out_u_fb, float& out_scale,
                              float& out_inv) {
        const double au     = fabs(u_val);
        const bool lane_bad = !isfinite(u_val) || !isfinite(du_val) || (au > 4.056481920730334e31);
        const float u_f     = (lane_bad || au < 1.17549435e-38) ? 0.0f : static_cast<float>(u_val);
        unsigned largest    = __float_as_uint(fabsf(u_f));
        unsigned ufb_w      = (lane_bad ? 1u : 0u) | (au > 0.0 ? 2u : 0u);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
            ufb_w |= __shfl_down_sync(0xffffffffu, ufb_w, d);
        }
        if ((row & 31) == 0) {
            wmax[row >> 5]  = largest;
            s_ufb[row >> 5] = ufb_w;
        }
        __syncthreads();
        unsigned bmax    = 0u;
        unsigned any_ufb = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            bmax = max(bmax, wmax[w]);
            any_ufb |= s_ufb[w];
        }
        out_scale = 1.0f;
        out_inv   = 1.0f;
        out_u_fb  = ((any_ufb & 1u) != 0u) || (bmax >= 0x7f800000u) ||
                    (bmax == 0u && (any_ufb & 2u) != 0u);
        if (!out_u_fb && bmax != 0u) {
            const int exp_max = int(bmax >> 23) - 127;
            const int shift   = min(120, max(-120, 14 - exp_max));
            out_scale         = __uint_as_float(unsigned(shift + 127) << 23);
            out_inv           = inverse_pow2(out_scale);
            if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
                out_u_fb = true;
            }
        }
    };

    double du_sq_w = nf_r ? 0.0 : (du_dn * du_dn);
    unsigned nf_w  = (nf_r || !isfinite(du_sq_w)) ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        du_sq_w += __shfl_down_sync(0xffffffffu, du_sq_w, d);
        nf_w |= __shfl_down_sync(0xffffffffu, nf_w, d);
    }
    if ((row & 31) == 0) {
        s_post_dsq[row >> 5] = du_sq_w;
        s_nf[row >> 5]       = nf_w;
    }
    float u_scale = 1.0f;
    float u_inv   = 1.0f;
    bool u_fb     = false;
    reduce_u_scale(u64, du_dn, u_fb, u_scale, u_inv);
    double tot_du_sq = 0.0;
    unsigned any_nf  = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_du_sq += s_post_dsq[w];
        any_nf |= s_nf[w];
    }
    const double du_dn_l2 = sqrt(tot_du_sq);

    // Refine down-stage in exact 32-bin FP64 ONCE here (8 warps in parallel, ~40 us) whenever
    // non-finite, large L2 down error (||du_dn||_2 > 2e-3), or u_fb occurs.
    const bool tok_bad =
        (any_nf != 0u) || !isfinite(du_dn_l2) || (du_dn_l2 > 2.0e-3) || u_fb;
    const bool need_fb = nf_r || (tok_bad && du_dn > 0.0);
    if (__builtin_expect(tok_bad, false)) {
        const int lane   = row & 31;
        unsigned fb_mask = __ballot_sync(0xffffffffu, need_fb);
        double fb_acc    = 0.0;
        if (fb_mask != 0u) {
            const auto* zx = z_bf16 + std::int64_t(tok) * kTotal;
            while (fb_mask != 0u) {
                const int fb_lane = __ffs(fb_mask) - 1;
                fb_mask &= fb_mask - 1u;
                const int fb_row = (row & ~31) + fb_lane;
                const auto* wr   = codes + std::int64_t(fb_row) * kTotal;
                const double sum = hc_exact_dot_fp8_bf16_f64<32>(0xffffffffu, lane, wr, zx);
                if (lane == fb_lane) fb_acc = sum;
            }
        }
        if (need_fb) {
            const double x64 = (fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc));
            u64              = hc_silu_f64(x64);
            du_dn            = isfinite(u64) ? (1.0e-14 * fabs(u64)) : double(CUDART_INF_F);
        }
        __syncthreads();
        reduce_u_scale(u64, du_dn, u_fb, u_scale, u_inv);
    }

    // Always preserve scalar-FP64 representation error floor (1e-14 * |u64|) in u_dn_eb so Stage 2
    // full 106-bit DD down+up refinement triggers whenever scalar FP64 truncation loses rank diffs.
    const double du_rep = isfinite(u64) ? fmax(du_dn, 1.0e-14 * fabs(u64)) : double(CUDART_INF_F);
    double post_dsq_w   = (du_rep == 0.0) ? 0.0 : (du_rep * du_rep);
    unsigned post_nf_w  = (!isfinite(du_rep) || !isfinite(u64) || !isfinite(post_dsq_w)) ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        post_dsq_w += __shfl_down_sync(0xffffffffu, post_dsq_w, d);
        post_nf_w |= __shfl_down_sync(0xffffffffu, post_nf_w, d);
    }
    // Overwrite down_sum in place with exact 53-bit FP64 u for up-projection fallback (0 extra WS).
    down_sum[std::int64_t(tok) * kRank + row] = u64;

    float eu_sq_s = 0.0f;
    float ur_sq_s = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[std::int64_t(tok) * kRank + row]    = __float2half_rn(0.0f);
        out_u_lo_fp16[std::int64_t(tok) * kRank + row] = __float2half_rn(0.0f);
    } else {
        const double sc_d = static_cast<double>(u_scale);
        const double u_s  = u64 * sc_d;
        const half uh     = __float2half_rn(static_cast<float>(u_s));
        const double uh_d = static_cast<double>(__half2float(uh));
        const half ul     = __float2half_rn(static_cast<float>((u_s - uh_d) * 2048.0));
        const double ul_d = static_cast<double>(__half2float(ul));
        out_u_fp16[std::int64_t(tok) * kRank + row]    = uh;
        out_u_lo_fp16[std::int64_t(tok) * kRank + row] = ul;
        const double eu_s = fabs(uh_d + ul_d * (1.0 / 2048.0) - u_s) + du_dn * sc_d;
        eu_sq_s = (eu_s > 0.0 && eu_s < 1.0e-18) ? 1.0e-36f : static_cast<float>(eu_s * eu_s);
        const float ur_f =
            fabsf(static_cast<float>(uh_d)) + fabsf(static_cast<float>(ul_d)) * (1.0f / 2048.0f);
        ur_sq_s = ur_f * ur_f;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        eu_sq_s += __shfl_down_sync(0xffffffffu, eu_sq_s, d);
        ur_sq_s += __shfl_down_sync(0xffffffffu, ur_sq_s, d);
    }
    if ((row & 31) == 0) {
        s_post_dsq2[row >> 5] = post_dsq_w;
        s_nf2[row >> 5]       = post_nf_w;
        s_eusq[row >> 5]      = eu_sq_s;
        s_ursq[row >> 5]      = ur_sq_s;
    }
    __syncthreads();
    if (row == 0) {
        double tot_eu      = 0.0;
        double tot_ur      = 0.0;
        double tot_post_dq = 0.0;
        unsigned post_nf   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_eu += static_cast<double>(s_eusq[w]);
            tot_ur += static_cast<double>(s_ursq[w]);
            tot_post_dq += s_post_dsq2[w];
            post_nf |= s_nf2[w];
        }
        // Exact 2-level Volta HMMA.884 RZ step bound (<= 2u/step, 8 steps/chunk = 16u) directly on
        // ur_f = |u_hi| + |u_lo|/2048 (no sqrt(2) needed):
        // hc_up_hmma_small (M<=16): (16u + 4u + 2u + 2u) = 24u * 6.02e-8 < 1.50e-6;
        // hc_up_prefill (M>16):     (16u + 12u + 2u)     = 30u * 6.02e-8 < 1.85e-6.
        const double gamma_up = (count <= kFusedHmmaMaxM) ? 1.50e-6 : 1.85e-6;
        const double eb =
            1.002 * (sqrt(tot_eu) + gamma_up * sqrt(tot_ur)) * static_cast<double>(u_inv);
        const double dn_eb_d = (post_nf != 0u) ? double(CUDART_INF_F) : (1.002 * sqrt(tot_post_dq));
        if (!isfinite(eb) || (eb > 0.0 && eb < 1.0e-35)) u_fb = true;
        scales_out[tok]  = u_scale;
        fb_out[tok]      = u_fb ? 1u : 0u;
        u_eb_out[tok]    = u_fb ? 0.0f : static_cast<float>(eb);
        u_dn_eb_out[tok] = (!isfinite(dn_eb_d) || dn_eb_d > 3.0e38)
                               ? CUDART_INF_F
                               : (dn_eb_d > 0.0 ? fmaxf(static_cast<float>(dn_eb_d), 1.0e-38f) : 0.0f);
    } else if (inj_partials && j_out && row >= 32 && row < 64) {
        const int lane    = row & 31;
        const auto* pt    = inj_partials + std::int64_t(tok) * kStreams * kStreams;
        const auto* pa    = inj_abs_partials + std::int64_t(tok) * kStreams * kStreams;
        const auto* zx_u4 = reinterpret_cast<const uint4*>(z_bf16 + std::int64_t(tok) * kTotal);
#pragma unroll 1
        for (int s = 0; s < kStreams; ++s) {
            double v = (pt[0 * kStreams + s] + pt[1 * kStreams + s]) +
                       (pt[2 * kStreams + s] + pt[3 * kStreams + s]);
            const double va = (static_cast<double>(pa[0 * kStreams + s]) +
                               static_cast<double>(pa[1 * kStreams + s])) +
                              (static_cast<double>(pa[2 * kStreams + s]) +
                               static_cast<double>(pa[3 * kStreams + s]));
            if (__builtin_expect(
                    w_inj && (!isfinite(v) || !isfinite(va) ||
                              (va > 0.0 && 1.0e-12 * va > 1.0e-6 * fmax(1.0, fabs(v)))),
                    false)) {
                v = hc_exact_bf16_inj_dot_f64(
                    lane, w_inj + s * kTotal, [zx_u4](int vec) { return __ldg(zx_u4 + vec); });
            }
            if (lane == 0)
                j_out[std::int64_t(tok) * kStreams + s] =
                    static_cast<float>(2.0 * hc_sigmoid_f64(v * 0.25));
        }
    }
}

// ---------- Up + Mix 3 <= M <= 16: Coalesced 64B Native Volta HMMA.884 (256 CTAs x 128 threads) ----------
template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 4 : 3) void hc_up_hmma_small_v100_kernel(
    const double* __restrict__ u_f64, const half* __restrict__ u_fp16,
    const half* __restrict__ u_lo_fp16, const float* __restrict__ u_scale,
    const std::uint8_t* __restrict__ u_fb, const float* __restrict__ u_eb,
    const float* __restrict__ u_dn_eb, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2
    // Each CTA computes 8 output features x 4 streams = 32 rows.
    // Quadpair qp = 0..3 is the stream index; r = 0..7 is the feature offset!
    __shared__ uint4 u_hi[kTileN][kRank / 8]; // 4KB (Tiles=1) or 8KB (Tiles=2)
    __shared__ uint4 u_lo[kTileN][kRank / 8]; // 4KB (Tiles=1) or 8KB (Tiles=2)
    union alignas(16) {
        half w_s[32 * kStride];      // 8,704 B
        float sm[4][kTileN * 32];    // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_eb[kTileN];
    __shared__ float s_dn_eb[kTileN];
    __shared__ float s_w_l2[32];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0    = int(blockIdx.x) * 8;
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31: stream = load_row >> 3, feat = load_row & 7
    const int load_col = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    if (tid < kTileN) {
        if (tid < count) {
            s_inv[tid]   = inverse_pow2(u_scale[tid]);
            s_u_eb[tid]  = u_eb[tid];
            s_dn_eb[tid] = u_dn_eb ? u_dn_eb[tid] : 0.0f;
            s_fb[tid]    = u_fb[tid];
        } else {
            s_inv[tid]   = 0.0f;
            s_u_eb[tid]  = 0.0f;
            s_dn_eb[tid] = 0.0f;
            s_fb[tid]    = 0u;
        }
    }
    const auto* u_h2  = reinterpret_cast<const uint4*>(u_fp16);
    const auto* ul_h2 = reinterpret_cast<const uint4*>(u_lo_fp16);
    for (int i = tid; i < kTileN * (kRank / 8); i += 128) {
        const int t  = i / (kRank / 8);
        const int k  = i % (kRank / 8);
        const int sc = hc_u_col(t, k);
        u_hi[t][sc]  = t < count ? __ldg(u_h2 + std::int64_t(t) * (kRank / 8) + k) : uint4{};
        u_lo[t][sc]  = t < count ? __ldg(ul_h2 + std::int64_t(t) * (kRank / 8) + k) : uint4{};
    }

    const int g_load_row    = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row       = codes + std::int64_t(g_load_row) * kRank;
    const int wr            = qp * 8 + r;
    const int phys_load_row = hc_w_row(load_row);
    const int phys_wr       = hc_w_row(wr);

    float w_sq         = 0.0f;
    unsigned w_nz      = 0u;
    auto decode_fp8_16 = [&](half* dst, uint4 cw, half2& sq_a, half2& sq_b) {
        w_nz |= (cw.x | cw.y | cw.z | cw.w) & 0x7f7f7f7fu;
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sq_a = __hfma2(h0[i], h0[i], sq_a);
            sq_b = __hfma2(h1[i], h1[i], sq_b);
        }
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    uint4 cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    float c_acc[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        half2 sq_a = __float2half2_rn(0.0f);
        half2 sq_b = __float2half2_rn(0.0f);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + load_col * 16, cw0, sq_a, sq_b);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + 64 + load_col * 16, cw1, sq_a, sq_b);
        const float2 sa = __half22float2(sq_a);
        const float2 sb = __half22float2(sq_b);
        w_sq += (sa.x + sa.y) + (sb.x + sb.y);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int u_vec0 = (kt * kBK + k_base) >> 3;
        float t_acc[Tiles][8]{};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok     = t * 8 + r;
                const int col     = hc_u_col(tok, u_vec0 + s);
                const uint4 av_hi = u_hi[tok][col];
                volta_qpn_mma(t_acc[t], av_hi.x, av_hi.y, bv.x, bv.y);
                volta_qpn_mma(t_acc[t], av_hi.z, av_hi.w, bv.z, bv.w);
            }
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                c_acc[t][i] += t_acc[t][i];
                t_acc[t][i] = 0.0f;
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok     = t * 8 + r;
                const int col     = hc_u_col(tok, u_vec0 + s);
                const uint4 av_lo = u_lo[tok][col];
                volta_qpn_mma(t_acc[t], av_lo.x, av_lo.y, bv.x, bv.y);
                volta_qpn_mma(t_acc[t], av_lo.z, av_lo.w, bv.z, bv.w);
            }
        }
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                c_acc[t][i] = fmaf(t_acc[t][i], 1.0f / 2048.0f, c_acc[t][i]);
        }
        __syncthreads();
    }

    w_sq = 1.008f * w_sq + (w_nz != 0u ? (4.0f * 4.85e-7f) : 0.0f);
    w_sq += __shfl_xor_sync(0xffffffffu, w_sq, 1);
    w_sq += __shfl_xor_sync(0xffffffffu, w_sq, 2);
    if (load_col == 0) s_w_l2[load_row] = isfinite(w_sq) ? (sqrtf(w_sq) * 1.001f) : CUDART_INF_F;

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok    = t * 8 + tok_idx;
            smem.sm[warp][ltok * 32 + hc_pcol(ltok, qp * 8 + col_idx)] = c_acc[t][i];
        }
    }
    __syncthreads();

    const int e_end = (count * 8 + 31) & ~31;
    for (int e = tid; e < e_end; e += 128) {
        const bool active = e < count * 8;
        const int tok     = active ? (e >> 3) : 0;
        const int ff      = e & 7;
        const int d       = feat0 + ff;
        const bool tok_fb = active && (s_fb[tok] != 0u);
        float out_v       = 0.0f;
        float out_eb      = 0.0f;
        if (active && !tok_fb) {
            const float u_eb_t = s_u_eb[tok];
            float sum          = 0.0f;
            float e_sum        = 0.0f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const int w_r             = s * kWidth + d;
                const int idx             = tok * 32 + hc_pcol(tok, s * 8 + ff);
                const float acc           = (smem.sm[0][idx] + smem.sm[1][idx]) +
                                            (smem.sm[2][idx] + smem.sm[3][idx]);
                const __nv_bfloat16 sc_bf = scales[w_r];
                const float dot           = hc_up_apply_scale_256(acc, s_inv[tok], sc_bf);
                const float zv            = __bfloat162float(z[std::int64_t(tok) * kTotal + w_r]);
                const float pv            = common::sigmoid(dot);
                sum                       = fmaf(pv, zv, sum);
                const float eg            = hc_up_logit_err(dot, s_w_l2[s * 8 + ff], sc_bf, u_eb_t);
                e_sum += hc_sigmoid_err(dot, eg, zv, pv) + (8.0f * 5.9604645e-8f) * fabsf(zv);
            }
            out_v  = sum * 0.25f;
            out_eb = e_sum * 0.25f;
        }
        float warp_rms    = 0.0f;
        const bool sw_bad = hc_subwarp_needs_fb<8>(active && !tok_fb, out_v, out_eb, &warp_rms);
        const bool bad    = active && (tok_fb || sw_bad);
        unsigned fb_mask  = __ballot_sync(0xffffffffu, bad);
        if (__builtin_expect(fb_mask != 0u, false)) {
            int cached_tok    = -1;
            bool cached_exact = false;
            double u_reg[8];
            double u_reg_lo[8];
            auto load_exact_down_reg = [&](int gt) {
                const auto* zx = z + std::int64_t(gt) * kTotal;
                for (int l = 0; l < 32; ++l) {
#pragma unroll
                    for (int step = 0; step < 2; ++step) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int r_idx = step * 128 + l * 4 + j;
                            double s_hi = 0.0, s_lo = 0.0;
                            hc_exact_dot_fp8_bf16_dd_f64<32>(
                                0xffffffffu, lane, dn_codes + std::int64_t(r_idx) * kTotal, zx,
                                s_hi, s_lo);
                            if (lane == l) {
                                const double sc =
                                    64.0 * static_cast<double>(__bfloat162float(dn_scales[r_idx]));
                                double x_hi = 0.0, x_lo = 0.0;
                                hc_dd_mul(s_hi, s_lo, sc, x_hi, x_lo);
                                hc_silu_dd(x_hi, x_lo, u_reg[step * 4 + j], u_reg_lo[step * 4 + j]);
                            }
                        }
                    }
                }
                cached_exact = true;
            };
            while (fb_mask != 0u) {
                const int fb_lane = __ffs(fb_mask) - 1;
                fb_mask &= fb_mask - 1u;
                const int fb_tok  = __shfl_sync(0xffffffffu, tok, fb_lane);
                const int fb_d    = __shfl_sync(0xffffffffu, d, fb_lane);
                const int fb_ff   = __shfl_sync(0xffffffffu, ff, fb_lane);
                const float f_rms = __shfl_sync(0xffffffffu, warp_rms, fb_lane);
                const float dn_eb = s_dn_eb[fb_tok];
                if (fb_tok != cached_tok) {
                    cached_tok = fb_tok;
                    if (!isfinite(dn_eb) && dn_codes && dn_scales) {
                        load_exact_down_reg(fb_tok);
                    } else {
                        cached_exact     = false;
                        const double* uf = u_f64 + std::int64_t(fb_tok) * kRank;
#pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            const int k0     = (step * 32 + lane) * 4;
                            const double2 u0 = *reinterpret_cast<const double2*>(uf + k0);
                            const double2 u1 = *reinterpret_cast<const double2*>(uf + k0 + 2);
                            u_reg[step * 4 + 0]    = u0.x;
                            u_reg[step * 4 + 1]    = u0.y;
                            u_reg[step * 4 + 2]    = u1.x;
                            u_reg[step * 4 + 3]    = u1.y;
                            u_reg_lo[step * 4 + 0] = 0.0;
                            u_reg_lo[step * 4 + 1] = 0.0;
                            u_reg_lo[step * 4 + 2] = 0.0;
                            u_reg_lo[step * 4 + 3] = 0.0;
                        }
                    }
                }
                double gh0 = 0.0, gh1 = 0.0, gh2 = 0.0, gh3 = 0.0;
                double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0, gl3 = 0.0;
                double zv0 = 0.0, zv1 = 0.0, zv2 = 0.0, zv3 = 0.0;
                double dn_err = 0.0;
                for (int s = 0; s < kStreams; ++s) {
                    const int w_r = s * kWidth + fb_d;
                    double dh = 0.0, dl = 0.0;
                    hc_exact_up_dot_dd_warp_reg(lane, codes + std::int64_t(w_r) * kRank, u_reg,
                                                u_reg_lo, scales[w_r], dh, dl);
                    if (lane == fb_lane) {
                        const double zv_d = static_cast<double>(
                            __bfloat162float(z[std::int64_t(fb_tok) * kTotal + w_r]));
                        if (s == 0) {
                            gh0 = dh; gl0 = dl; zv0 = zv_d;
                        } else if (s == 1) {
                            gh1 = dh; gl1 = dl; zv1 = zv_d;
                        } else if (s == 2) {
                            gh2 = dh; gl2 = dl; zv2 = zv_d;
                        } else {
                            gh3 = dh; gl3 = dl; zv3 = zv_d;
                        }
                        if (!cached_exact && dn_eb > 0.0f) {
                            const double eg = hc_up_logit_err_f64(
                                dh, s_w_l2[s * 8 + fb_ff], scales[w_r], dn_eb);
                            dn_err += hc_sigmoid_err_f64(dh, eg, zv_d, hc_sigmoid_f64(dh));
                        }
                    }
                }
                int need_stage2 = 0;
                if (lane == fb_lane) {
                    out_v = hc_collapse4_exact_dd(gh0, gh1, gh2, gh3, gl0, gl1, gl2, gl3, zv0, zv1,
                                                  zv2, zv3);
                    dn_err *= 0.25;
                    const double dn_thresh =
                        0.0015 * fmax(fabs(static_cast<double>(out_v)), static_cast<double>(f_rms));
                    const float dn_err_f =
                        (!isfinite(dn_err) || dn_err > 3.0e38)
                            ? CUDART_INF_F
                            : (dn_err > 0.0 ? fmaxf(static_cast<float>(dn_err), 1.18e-38f) : 0.0f);
                    if (!cached_exact && dn_eb > 0.0f && dn_codes && dn_scales &&
                        (!isfinite(out_v) || !isfinite(dn_err) ||
                         hc_bf16_near_ovf_mid(out_v, dn_err_f) ||
                         (!hc_bf16_exact_bin(out_v, dn_err_f) && dn_err > dn_thresh))) {
                        need_stage2 = 1;
                    }
                }
                need_stage2 = __shfl_sync(0xffffffffu, need_stage2, fb_lane);
                if (__builtin_expect(need_stage2 != 0, false)) {
                    load_exact_down_reg(fb_tok);
                    double qgh0 = 0.0, qgh1 = 0.0, qgh2 = 0.0, qgh3 = 0.0;
                    double qgl0 = 0.0, qgl1 = 0.0, qgl2 = 0.0, qgl3 = 0.0;
                    double qzv0 = 0.0, qzv1 = 0.0, qzv2 = 0.0, qzv3 = 0.0;
                    for (int s = 0; s < kStreams; ++s) {
                        const int w_r = s * kWidth + fb_d;
                        double dh = 0.0, dl = 0.0;
                        hc_exact_up_dot_dd_warp_reg(lane, codes + std::int64_t(w_r) * kRank, u_reg,
                                                    u_reg_lo, scales[w_r], dh, dl);
                        if (lane == fb_lane) {
                            const double zv_d = static_cast<double>(
                                __bfloat162float(z[std::int64_t(fb_tok) * kTotal + w_r]));
                            if (s == 0) {
                                qgh0 = dh; qgl0 = dl; qzv0 = zv_d;
                            } else if (s == 1) {
                                qgh1 = dh; qgl1 = dl; qzv1 = zv_d;
                            } else if (s == 2) {
                                qgh2 = dh; qgl2 = dl; qzv2 = zv_d;
                            } else {
                                qgh3 = dh; qgl3 = dl; qzv3 = zv_d;
                            }
                        }
                    }
                    if (lane == fb_lane)
                        out_v = hc_collapse4_exact_dd(qgh0, qgh1, qgh2, qgh3, qgl0, qgl1, qgl2,
                                                      qgl3, qzv0, qzv1, qzv2, qzv3);
                }
            }
        }
        if (active) out_x[std::int64_t(tok) * kWidth + d] = common::bf16_rn(out_v);
    }
}

// ---------- Up + Mix M > 16: 2D SMEM-Staged Volta HMMA.884 (BM=128 = 4x32, BN=64, BK=64) ----------
__global__ __launch_bounds__(256, 2) void hc_up_prefill_v100_kernel(
    const double* __restrict__ u_f64, const half* __restrict__ u_fp16,
    const half* __restrict__ u_lo_fp16, const float* __restrict__ u_scale,
    const std::uint8_t* __restrict__ u_fb, const float* __restrict__ u_eb,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out_x, int count,
    const float* __restrict__ u_dn_eb            = nullptr,
    const std::uint8_t* __restrict__ dn_codes    = nullptr,
    const __nv_bfloat16* __restrict__ dn_scales  = nullptr) {
    constexpr int kF      = 32; // 32 output features per CTA x 4 streams = 128 rows
    constexpr int kBM     = kF * kStreams; // 128
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8; // 72 halves
    constexpr int kTiles  = kRank / kBK; // 4

    union alignas(16) {
        struct {
            half w_s[kBM * kStride];    // 18,432 B
            half x_s[kBN * kStride];    //  9,216 B
            half x_lo_s[kBN * kStride]; //  9,216 B (total 36,864 B -> 2 CTAs/SM = 76 KB <= 96 KB)
        } stage;
        float out_s[kBN * kBM]; // 32,768 B
    } __shared__ smem;
    __shared__ float s_inv_scale[kBN];
    __shared__ float s_u_eb[kBN];
    __shared__ float s_w_l2[kBM];
    __shared__ std::uint8_t s_fb[kBN];

    const int feat0  = int(blockIdx.x) * kF; // 0..2016
    const int tok0   = int(blockIdx.y) * kBN;
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 0: streams 0..1 (rows 0..63), 1: streams 2..3 (rows 64..127)
    const int warp_n = warp >> 1;

    if (tid < kBN) {
        if (tid < live_n) {
            s_inv_scale[tid] = inverse_pow2(u_scale[tok0 + tid]);
            s_u_eb[tid]      = u_eb[tok0 + tid];
            s_fb[tid]        = u_fb[tok0 + tid];
        } else {
            s_inv_scale[tid] = 0.0f;
            s_u_eb[tid]      = 0.0f;
            s_fb[tid]        = 0u;
        }
    }

    // 256 threads load 128 rows x 64 FP8 bytes = 512 uint4 (2 uint4 per thread).
    const int w_r0  = tid >> 2;        // 0..63
    const int w_r1  = (tid >> 2) + 64; // 64..127
    const int w_c16 = tid & 3;         // 0..3
    const int gw0   = (w_r0 / kF) * kWidth + feat0 + (w_r0 % kF);
    const int gw1   = (w_r1 / kF) * kWidth + feat0 + (w_r1 % kF);
    const auto* wp0 = codes + std::int64_t(gw0) * kRank;
    const auto* wp1 = codes + std::int64_t(gw1) * kRank;

    const int x_t0         = tid >> 3;
    const int x_k8         = tid & 7;
    const int x_t1         = (tid + 256) >> 3;
    const auto* u_h2       = reinterpret_cast<const uint4*>(u_fp16);
    const auto* ul_h2      = reinterpret_cast<const uint4*>(u_lo_fp16);
    const std::int64_t xo0 = std::int64_t(tok0 + x_t0) * (kRank / 8) + x_k8;
    const std::int64_t xo1 = std::int64_t(tok0 + x_t1) * (kRank / 8) + x_k8;

    uint4 rw0 = __ldg(reinterpret_cast<const uint4*>(wp0 + w_c16 * 16));
    uint4 rw1 = __ldg(reinterpret_cast<const uint4*>(wp1 + w_c16 * 16));

    const auto decode_row_to_smem = [&](int sr, uint4 rw, float& w_sq, unsigned& w_nz) {
        w_nz |= (rw.x | rw.y | rw.z | rw.w) & 0x7f7f7f7fu;
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        half2 sq_a = __float2half2_rn(0.0f);
        half2 sq_b = __float2half2_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sq_a = __hfma2(h0[i], h0[i], sq_a);
            sq_b = __hfma2(h1[i], h1[i], sq_b);
        }
        const float2 sa = __half22float2(sq_a);
        const float2 sb = __half22float2(sq_b);
        w_sq += (sa.x + sa.y) + (sb.x + sb.y);
        *reinterpret_cast<uint4*>(smem.stage.w_s + sr * kStride + w_c16 * 16) =
            *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(smem.stage.w_s + sr * kStride + w_c16 * 16 + 8) =
            *reinterpret_cast<const uint4*>(h1);
    };

    const int phys_w_r0 = hc_w_row(w_r0);
    const int phys_w_r1 = hc_w_row(w_r1);
    const int phys_wr0  = hc_w_row(warp_m * 64 + qp * 8 + r);
    const int phys_wr1  = hc_w_row(warp_m * 64 + 32 + qp * 8 + r);

    float w_sq0    = 0.0f;
    float w_sq1    = 0.0f;
    unsigned w_nz0 = 0u;
    unsigned w_nz1 = 0u;
    float c_acc[2][2][8]{};
#pragma unroll 1
    for (int kt = 0; kt < kTiles; ++kt) {
        const int kv = kt * 8;
        decode_row_to_smem(phys_w_r0, rw0, w_sq0, w_nz0);
        decode_row_to_smem(phys_w_r1, rw1, w_sq1, w_nz1);
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) =
            x_t0 < live_n ? __ldg(u_h2 + xo0 + kv) : uint4{};
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) =
            x_t1 < live_n ? __ldg(u_h2 + xo1 + kv) : uint4{};
        *reinterpret_cast<uint4*>(smem.stage.x_lo_s + x_t0 * kStride + x_k8 * 8) =
            x_t0 < live_n ? __ldg(ul_h2 + xo0 + kv) : uint4{};
        *reinterpret_cast<uint4*>(smem.stage.x_lo_s + x_t1 * kStride + x_k8 * 8) =
            x_t1 < live_n ? __ldg(ul_h2 + xo1 + kv) : uint4{};
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nkb = (kt + 1) * kBK;
            rw0           = __ldg(reinterpret_cast<const uint4*>(wp0 + nkb + w_c16 * 16));
            rw1           = __ldg(reinterpret_cast<const uint4*>(wp1 + nkb + w_c16 * 16));
        }

        // Reuse a single t_acc[2][2][8] tile accumulator (same 64 accum regs -> REG<=127, STACK:0):
        // two 32-element hi halves (<= 16u each) + one 64-element lo tile (<= 0.02u) -> gamma_up=1.85e-6.
        float t_acc[2][2][8]{};
#pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const int kb = half_k * 32;
#pragma unroll 1
            for (int k8 = 0; k8 < 32; k8 += 8) {
                uint4 bv[2];
                bv[0] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr0 * kStride + kb + k8);
                bv[1] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr1 * kStride + kb + k8);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    const uint4 ahi =
                        *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + kb + k8);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        volta_qpn_mma(t_acc[mi][ni], ahi.x, ahi.y, bv[mi].x, bv[mi].y);
                        volta_qpn_mma(t_acc[mi][ni], ahi.z, ahi.w, bv[mi].z, bv[mi].w);
                    }
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        c_acc[mi][ni][i] += t_acc[mi][ni][i];
                        t_acc[mi][ni][i] = 0.0f;
                    }
                }
            }
        }
#pragma unroll 1
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            uint4 bv[2];
            bv[0] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr0 * kStride + k8);
            bv[1] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr1 * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                const uint4 alo =
                    *reinterpret_cast<const uint4*>(smem.stage.x_lo_s + xr * kStride + k8);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    volta_qpn_mma(t_acc[mi][ni], alo.x, alo.y, bv[mi].x, bv[mi].y);
                    volta_qpn_mma(t_acc[mi][ni], alo.z, alo.w, bv[mi].z, bv[mi].w);
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    c_acc[mi][ni][i] = fmaf(t_acc[mi][ni][i], 1.0f / 2048.0f, c_acc[mi][ni][i]);
            }
        }
        __syncthreads();
    }

    // 4 terms/half-lane per tile -> exact FP16 upper bound 1.004 * sum + 4 * 4.85e-7.
    w_sq0 = 1.004f * w_sq0 + (w_nz0 != 0u ? (4.0f * 4.85e-7f) : 0.0f);
    w_sq1 = 1.004f * w_sq1 + (w_nz1 != 0u ? (4.0f * 4.85e-7f) : 0.0f);
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 1);
    w_sq0 += __shfl_xor_sync(0xffffffffu, w_sq0, 2);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 1);
    w_sq1 += __shfl_xor_sync(0xffffffffu, w_sq1, 2);
    if (w_c16 == 0) {
        s_w_l2[w_r0] = isfinite(w_sq0) ? (sqrtf(w_sq0) * 1.001f) : CUDART_INF_F;
        s_w_l2[w_r1] = isfinite(w_sq1) ? (sqrtf(w_sq1) * 1.001f) : CUDART_INF_F;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c_acc[mi][ni][i];
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < live_n * kF; e += 256) {
        const int col     = e >> 5;
        const int ff      = e & 31;
        const int d       = feat0 + ff;
        const int g_tok   = tok0 + col;
        const bool tok_fb = s_fb[col] != 0u;
        float out_v       = 0.0f;
        float out_eb      = 0.0f;
        if (!tok_fb) {
            const float u_eb_t = s_u_eb[col];
            float sum          = 0.0f;
            float e_sum        = 0.0f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const int w_r             = s * kWidth + d;
                const __nv_bfloat16 sc_bf = scales[w_r];
                const float dot           = hc_up_apply_scale_256(
                    smem.out_s[col * kBM + s * kF + ff], s_inv_scale[col], sc_bf);
                const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
                const float pv = common::sigmoid(dot);
                sum            = fmaf(pv, zv, sum);
                const float eg = hc_up_logit_err(dot, s_w_l2[s * kF + ff], sc_bf, u_eb_t);
                e_sum += hc_sigmoid_err(dot, eg, zv, pv) + (8.0f * 5.9604645e-8f) * fabsf(zv);
            }
            out_v  = sum * 0.25f;
            out_eb = e_sum * 0.25f;
        }
        float warp_rms    = 0.0f;
        const bool sw_bad = hc_subwarp_needs_fb<32>(!tok_fb, out_v, out_eb, &warp_rms);
        const bool bad    = tok_fb || sw_bad;
        unsigned fb_mask  = __ballot_sync(0xffffffffu, bad);
        if (__builtin_expect(fb_mask != 0u, false)) {
            const float dn_eb_t = u_dn_eb ? u_dn_eb[g_tok] : 0.0f;
            double u_reg[8];
            double u_reg_lo[8];
            const double* uf = u_f64 + std::int64_t(g_tok) * kRank;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int k0     = (step * 32 + lane) * 4;
                const double2 u0 = *reinterpret_cast<const double2*>(uf + k0);
                const double2 u1 = *reinterpret_cast<const double2*>(uf + k0 + 2);
                u_reg[step * 4 + 0]    = u0.x;
                u_reg[step * 4 + 1]    = u0.y;
                u_reg[step * 4 + 2]    = u1.x;
                u_reg[step * 4 + 3]    = u1.y;
                u_reg_lo[step * 4 + 0] = 0.0;
                u_reg_lo[step * 4 + 1] = 0.0;
                u_reg_lo[step * 4 + 2] = 0.0;
                u_reg_lo[step * 4 + 3] = 0.0;
            }
            unsigned rem_mask = fb_mask;
            bool lane_dn_bad  = false;
            while (rem_mask != 0u) {
                const int fb_lane = __ffs(rem_mask) - 1;
                rem_mask &= rem_mask - 1u;
                const int fb_d  = __shfl_sync(0xffffffffu, d, fb_lane);
                const int fb_ff = __shfl_sync(0xffffffffu, ff, fb_lane);
                double gh0 = 0.0, gh1 = 0.0, gh2 = 0.0, gh3 = 0.0;
                double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0, gl3 = 0.0;
                double zv0 = 0.0, zv1 = 0.0, zv2 = 0.0, zv3 = 0.0;
                double dn_err = 0.0;
                for (int s = 0; s < kStreams; ++s) {
                    const int w_r = s * kWidth + fb_d;
                    double dh = 0.0, dl = 0.0;
                    hc_exact_up_dot_dd_warp_reg(lane, codes + std::int64_t(w_r) * kRank, u_reg,
                                                u_reg_lo, scales[w_r], dh, dl);
                    if (lane == fb_lane) {
                        const double zv_d = static_cast<double>(
                            __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]));
                        if (s == 0) {
                            gh0 = dh; gl0 = dl; zv0 = zv_d;
                        } else if (s == 1) {
                            gh1 = dh; gl1 = dl; zv1 = zv_d;
                        } else if (s == 2) {
                            gh2 = dh; gl2 = dl; zv2 = zv_d;
                        } else {
                            gh3 = dh; gl3 = dl; zv3 = zv_d;
                        }
                        if (dn_eb_t > 0.0f) {
                            const double eg = hc_up_logit_err_f64(
                                dh, s_w_l2[s * kF + fb_ff], scales[w_r], dn_eb_t);
                            dn_err += hc_sigmoid_err_f64(dh, eg, zv_d, hc_sigmoid_f64(dh));
                        }
                    }
                }
                if (lane == fb_lane) {
                    out_v = hc_collapse4_exact_dd(gh0, gh1, gh2, gh3, gl0, gl1, gl2, gl3, zv0, zv1,
                                                  zv2, zv3);
                    dn_err *= 0.25;
                    const double dn_thresh = 0.0015 * fmax(fabs(static_cast<double>(out_v)),
                                                           static_cast<double>(warp_rms));
                    const float dn_err_f =
                        (!isfinite(dn_err) || dn_err > 3.0e38)
                            ? CUDART_INF_F
                            : (dn_err > 0.0 ? fmaxf(static_cast<float>(dn_err), 1.18e-38f) : 0.0f);
                    if (dn_eb_t > 0.0f &&
                        (!isfinite(out_v) || !isfinite(dn_err) ||
                         hc_bf16_near_ovf_mid(out_v, dn_err_f) ||
                         (!hc_bf16_exact_bin(out_v, dn_err_f) && dn_err > dn_thresh))) {
                        lane_dn_bad = true;
                    }
                }
            }
            unsigned dn_mask = __ballot_sync(0xffffffffu, lane_dn_bad);
            if (__builtin_expect(dn_mask != 0u && dn_codes && dn_scales, false)) {
                const auto* zx = z + std::int64_t(g_tok) * kTotal;
                for (int l = 0; l < 32; ++l) {
#pragma unroll
                    for (int step = 0; step < 2; ++step) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int r_idx = step * 128 + l * 4 + j;
                            double s_hi = 0.0, s_lo = 0.0;
                            hc_exact_dot_fp8_bf16_dd_f64<32>(
                                0xffffffffu, lane, dn_codes + std::int64_t(r_idx) * kTotal, zx,
                                s_hi, s_lo);
                            if (lane == l) {
                                const double sc =
                                    64.0 * static_cast<double>(__bfloat162float(dn_scales[r_idx]));
                                double x_hi = 0.0, x_lo = 0.0;
                                hc_dd_mul(s_hi, s_lo, sc, x_hi, x_lo);
                                hc_silu_dd(x_hi, x_lo, u_reg[step * 4 + j], u_reg_lo[step * 4 + j]);
                            }
                        }
                    }
                }
                while (dn_mask != 0u) {
                    const int fb_lane = __ffs(dn_mask) - 1;
                    dn_mask &= dn_mask - 1u;
                    const int fb_d = __shfl_sync(0xffffffffu, d, fb_lane);
                    double qgh0 = 0.0, qgh1 = 0.0, qgh2 = 0.0, qgh3 = 0.0;
                    double qgl0 = 0.0, qgl1 = 0.0, qgl2 = 0.0, qgl3 = 0.0;
                    double qzv0 = 0.0, qzv1 = 0.0, qzv2 = 0.0, qzv3 = 0.0;
                    for (int s = 0; s < kStreams; ++s) {
                        const int w_r = s * kWidth + fb_d;
                        double dh = 0.0, dl = 0.0;
                        hc_exact_up_dot_dd_warp_reg(lane, codes + std::int64_t(w_r) * kRank, u_reg,
                                                    u_reg_lo, scales[w_r], dh, dl);
                        if (lane == fb_lane) {
                            const double zv_d = static_cast<double>(
                                __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]));
                            if (s == 0) {
                                qgh0 = dh; qgl0 = dl; qzv0 = zv_d;
                            } else if (s == 1) {
                                qgh1 = dh; qgl1 = dl; qzv1 = zv_d;
                            } else if (s == 2) {
                                qgh2 = dh; qgl2 = dl; qzv2 = zv_d;
                            } else {
                                qgh3 = dh; qgl3 = dl; qzv3 = zv_d;
                            }
                        }
                    }
                    if (lane == fb_lane)
                        out_v = hc_collapse4_exact_dd(qgh0, qgh1, qgh2, qgh3, qgl0, qgl1, qgl2,
                                                      qgl3, qzv0, qzv1, qzv2, qzv3);
                }
            }
        }
        out_x[std::int64_t(g_tok) * kWidth + d] = common::bf16_rn(out_v);
    }
}

// ---------- Fused Small-M (M <= 2) Fast Single-Kernel FP64-Down HC Path ----------
// Zero cudaMemsetAsync (switchable CUDA-graph legal), zero atomicAdd, and bit-identical 4,160*M B
// workspace to baseline. Kernel 1 (grid=(33,4), 256 threads/CTA, 4 KB z_s SMEM) runs exact FP64
// RMSNorm + 1-stream FP64 down/inject dots (uint4 16B FP8 loads), writing float stream partials
// with sound NaN sentinels whenever stream error could exceed 1e-8*|pf_s| AND 1e-8/sc64.
// Kernel 2 prefetches up_codes before a 1-barrier Phase 1 and runs FP32 up-GEMV + cold DD fallback.
template <int MaxTok, bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_fused_combine_down_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ residual_dst, __nv_bfloat16* __restrict__ z_norm_dst,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    const __nv_bfloat16* __restrict__ w_inj, float* __restrict__ partials, int total_m) {
    static_assert(MaxTok >= 1 && MaxTok <= 2);
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;

    const int row_block   = int(blockIdx.x); // 0..31 down (8 rows/CTA), 32 inject (4 rows)
    const int s           = int(blockIdx.y); // 0..3 stream
    const int tok0        = int(blockIdx.z) * MaxTok;
    const int local_count = min(MaxTok, total_m - tok0);
    if (local_count <= 0) return;

    const int tid  = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int elem = tid * 8;

    __shared__ __align__(16) __nv_bfloat16 z_s[MaxTok][kWidth]; // 4 KB (M=1) or 8 KB (M=2)
    __shared__ double warp_sums_d[8];
    __shared__ float warp_l1[8];
    __shared__ unsigned warp_nf[8];
    __shared__ float s_z_abs[MaxTok];

    if constexpr (Combine) {
        const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth + elem));
        const auto gain      = common::load_vec<common::Bf16x8Pack>(&gain_bits);
        const auto* in_base  = static_cast<const __nv_bfloat16*>(o.input);
        const auto* blk_base = static_cast<const __nv_bfloat16*>(o.block);

        for (int t = 0; t < local_count; ++t) {
            const int g_tok        = tok0 + t;
            const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
            // Read-only during this kernel: when o.input == o.residual, residual_dst is staged.
            const uint4 h_bits = __ldg(reinterpret_cast<const uint4*>(in_base + row * kWidth + elem));
            const uint4 y_bits =
                __ldg(reinterpret_cast<const uint4*>(blk_base + std::int64_t(g_tok) * kWidth + elem));
            auto h        = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const auto y  = common::load_vec<common::Bf16x8Pack>(&y_bits);
            const float j = Unit ? 1.0f : o.injection[row];

            double sum_d = 0.0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sum_d        = fma(double(f.x), double(f.x), fma(double(f.y), double(f.y), sum_d));
            }
            sum_d = hc_group_xor_sum_f64<32>(0xffffffffu, sum_d);
            if (lane == 0) warp_sums_d[warp] = sum_d;
            __syncthreads();

            double inv_lane = 0.0;
            if (lane == 0) {
                double tot_d = 0.0;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot_d += warp_sums_d[w];
                inv_lane = rsqrt(tot_d * (1.0 / double(kWidth)) + double(o.epsilon));
            }
            const double inv = __hiloint2double(
                __shfl_sync(0xffffffffu, __double2hiint(inv_lane), 0),
                __shfl_sync(0xffffffffu, __double2loint(inv_lane), 0));

            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
            const uint4 norm_u4                 = common::load_vec<uint4>(&norm);
            *reinterpret_cast<uint4*>(&z_s[t][elem]) = norm_u4;
            if (row_block == 0) {
                *reinterpret_cast<uint4*>(residual_dst + row * kWidth + elem) =
                    common::load_vec<uint4>(&h);
                *reinterpret_cast<uint4*>(z_norm_dst + row * kWidth + elem) = norm_u4;
            }
            const unsigned nf_bits =
                (((norm_u4.x & 0x7fff7fffu) + 0x00800080u) |
                 ((norm_u4.y & 0x7fff7fffu) + 0x00800080u) |
                 ((norm_u4.z & 0x7fff7fffu) + 0x00800080u) |
                 ((norm_u4.w & 0x7fff7fffu) + 0x00800080u)) &
                0x80008000u;
            const float2 f0 = common::bf16x2_bits_to_float2(norm_u4.x);
            const float2 f1 = common::bf16x2_bits_to_float2(norm_u4.y);
            const float2 f2 = common::bf16x2_bits_to_float2(norm_u4.z);
            const float2 f3 = common::bf16x2_bits_to_float2(norm_u4.w);
            float l1        = (fabsf(f0.x) + fabsf(f0.y)) + (fabsf(f1.x) + fabsf(f1.y)) +
                              (fabsf(f2.x) + fabsf(f2.y)) + (fabsf(f3.x) + fabsf(f3.y));
            l1                  = common::warp_reduce_sum(l1);
            const unsigned nf_w = hc_group_xor_or_u32<32>(0xffffffffu, nf_bits != 0u ? 1u : 0u);
            if (lane == 0) {
                warp_l1[warp] = l1;
                warp_nf[warp] = nf_w;
            }
            __syncthreads();
            if (tid == 0) {
                const float l1_tot =
                    ((warp_l1[0] + warp_l1[1]) + (warp_l1[2] + warp_l1[3])) +
                    ((warp_l1[4] + warp_l1[5]) + (warp_l1[6] + warp_l1[7]));
                const unsigned any_nf = warp_nf[0] | warp_nf[1] | warp_nf[2] | warp_nf[3] |
                                        warp_nf[4] | warp_nf[5] | warp_nf[6] | warp_nf[7];
                s_z_abs[t] = (any_nf != 0u || !isfinite(l1_tot)) ? CUDART_INF_F : (1.7501f * l1_tot);
            }
            if (t == 0 && local_count > 1) __syncthreads();
        }
    } else {
        for (int t = 0; t < local_count; ++t) {
            const std::int64_t row = std::int64_t(tok0 + t) * kStreams + s;
            const uint4 zv         = __ldg(reinterpret_cast<const uint4*>(z_in + row * kWidth + elem));
            *reinterpret_cast<uint4*>(&z_s[t][elem]) = zv;
            const unsigned nf_bits =
                (((zv.x & 0x7fff7fffu) + 0x00800080u) | ((zv.y & 0x7fff7fffu) + 0x00800080u) |
                 ((zv.z & 0x7fff7fffu) + 0x00800080u) | ((zv.w & 0x7fff7fffu) + 0x00800080u)) &
                0x80008000u;
            const float2 f0 = common::bf16x2_bits_to_float2(zv.x);
            const float2 f1 = common::bf16x2_bits_to_float2(zv.y);
            const float2 f2 = common::bf16x2_bits_to_float2(zv.z);
            const float2 f3 = common::bf16x2_bits_to_float2(zv.w);
            float l1        = (fabsf(f0.x) + fabsf(f0.y)) + (fabsf(f1.x) + fabsf(f1.y)) +
                              (fabsf(f2.x) + fabsf(f2.y)) + (fabsf(f3.x) + fabsf(f3.y));
            l1                  = common::warp_reduce_sum(l1);
            const unsigned nf_w = hc_group_xor_or_u32<32>(0xffffffffu, nf_bits != 0u ? 1u : 0u);
            if (lane == 0) {
                warp_l1[warp] = l1;
                warp_nf[warp] = nf_w;
            }
            __syncthreads();
            if (tid == 0) {
                const float l1_tot =
                    ((warp_l1[0] + warp_l1[1]) + (warp_l1[2] + warp_l1[3])) +
                    ((warp_l1[4] + warp_l1[5]) + (warp_l1[6] + warp_l1[7]));
                const unsigned any_nf = warp_nf[0] | warp_nf[1] | warp_nf[2] | warp_nf[3] |
                                        warp_nf[4] | warp_nf[5] | warp_nf[6] | warp_nf[7];
                s_z_abs[t] = (any_nf != 0u || !isfinite(l1_tot)) ? CUDART_INF_F : (1.7501f * l1_tot);
            }
            if (t == 0 && local_count > 1) __syncthreads();
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (row_block == kRank / 8) {
            if (warp >= kStreams) return;
            const int inj_row = warp;
            const auto* w_row = w_inj + std::int64_t(inj_row) * kTotal + s * kWidth;
            double acc[MaxTok]{};
            double abs_acc[MaxTok]{};
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int k   = (it * 32 + lane) * 8;
                const uint4 w = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
                const float2 wf[4]{common::bf16x2_bits_to_float2(w.x),
                                   common::bf16x2_bits_to_float2(w.y),
                                   common::bf16x2_bits_to_float2(w.z),
                                   common::bf16x2_bits_to_float2(w.w)};
#pragma unroll
                for (int t = 0; t < MaxTok; ++t) {
                    if (t < local_count) {
                        const uint4 zv = *reinterpret_cast<const uint4*>(&z_s[t][k]);
                        const float2 xf[4]{common::bf16x2_bits_to_float2(zv.x),
                                           common::bf16x2_bits_to_float2(zv.y),
                                           common::bf16x2_bits_to_float2(zv.z),
                                           common::bf16x2_bits_to_float2(zv.w)};
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            acc[t] = fma(double(xf[p].x), double(wf[p].x),
                                         fma(double(xf[p].y), double(wf[p].y), acc[t]));
                            abs_acc[t] = fma(fabs(double(xf[p].x)), fabs(double(wf[p].x)),
                                             fma(fabs(double(xf[p].y)), fabs(double(wf[p].y)),
                                                 abs_acc[t]));
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const double dot  = hc_group_xor_sum_f64<32>(0xffffffffu, acc[t]);
                    const double atot = hc_group_xor_sum_f64<32>(0xffffffffu, abs_acc[t]);
                    if (lane == 0) {
                        const double adot = fabs(dot);
                        const bool bad = !isfinite(dot) || !isfinite(atot) || (adot > 3.0e38) ||
                                         (dot != 0.0 && adot < 1.0e-35) ||
                                         (3.0e-13 * atot > 1.0e-8 * fmax(1.0, adot));
                        const std::int64_t idx =
                            (std::int64_t(tok0 + t) * kStreams + s) * kPartStride + kRank + inj_row;
                        partials[idx] = bad ? CUDART_NAN_F : static_cast<float>(dot);
                    }
                }
            }
            return;
        }
    }

    const int down_row = row_block * 8 + warp;
    const auto* w_row  = dn_codes + std::int64_t(down_row) * kTotal + s * kWidth;
    double acc0[MaxTok]{};
    double acc1[MaxTok]{};
    unsigned w_nan_acc = 0u;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int k    = (it * 32 + lane) * 16;
        const uint4 cw = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
        w_nan_acc |= ((cw.x & 0x7f7f7f7fu) + 0x01010101u) | ((cw.y & 0x7f7f7f7fu) + 0x01010101u) |
                     ((cw.z & 0x7f7f7f7fu) + 0x01010101u) | ((cw.w & 0x7f7f7f7fu) + 0x01010101u);
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            half2 h0, h1, h2, h3;
            fp8_u32_to_half2x2_raw(words[sub * 2 + 0], h0, h1);
            fp8_u32_to_half2x2_raw(words[sub * 2 + 1], h2, h3);
            const float2 wf[4]{__half22float2(h0), __half22float2(h1), __half22float2(h2),
                               __half22float2(h3)};
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const uint4 zv = *reinterpret_cast<const uint4*>(&z_s[t][k + sub * 8]);
                    const float2 xf[4]{common::bf16x2_bits_to_float2(zv.x),
                                       common::bf16x2_bits_to_float2(zv.y),
                                       common::bf16x2_bits_to_float2(zv.z),
                                       common::bf16x2_bits_to_float2(zv.w)};
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        acc0[t] =
                            fma(static_cast<double>(xf[p].x), static_cast<double>(wf[p].x), acc0[t]);
                        acc1[t] =
                            fma(static_cast<double>(xf[p].y), static_cast<double>(wf[p].y), acc1[t]);
                    }
                }
            }
        }
    }
    const unsigned w_nan =
        hc_group_xor_or_u32<32>(0xffffffffu, (w_nan_acc & 0x80808080u) != 0u ? 1u : 0u);
    const __nv_bfloat16 sc_bf = dn_scales[down_row];
    const unsigned sc_bits    = unsigned(__bfloat16_as_ushort(sc_bf)) & 0x7fffu;
    const double sc64         = 64.0 * fabs(static_cast<double>(__bfloat162float(sc_bf)));
#pragma unroll
    for (int t = 0; t < MaxTok; ++t) {
        if (t < local_count) {
            const double dot = hc_group_xor_sum_f64<32>(0xffffffffu, acc0[t] + acc1[t]);
            if (lane == 0) {
                const float z_abs_s    = s_z_abs[t];
                const std::int64_t idx = (std::int64_t(tok0 + t) * kStreams + s) * kPartStride + down_row;
                if (w_nan != 0u || sc_bits >= 0x7f80u || !isfinite(z_abs_s) || !isfinite(dot)) {
                    partials[idx] = CUDART_NAN_F;
                } else if (sc_bits == 0u) {
                    partials[idx] = 0.0f;
                } else {
                    const double adot  = fabs(dot);
                    // 2048-term FP64 dot (64/lane + 32-lane tree = 71*u_f64 = 7.9e-15 < 1.0e-14).
                    const double err_s = 1.0e-14 * static_cast<double>(z_abs_s);
                    const bool bad = (adot > 3.0e38) || (dot != 0.0 && adot < 1.0e-35) ||
                                     ((err_s > 1.0e-8 * adot) && (err_s * sc64 > 1.0e-8));
                    partials[idx] = bad ? CUDART_NAN_F : static_cast<float>(dot);
                }
            }
        }
    }
}

// Kernel 2 (M <= 2): Prefetches up_codes before a 1-barrier Phase 1 (4-stream partial reduce ->
// 24-bit FP32 SiLU), runs fast FP32 up GEMV, and executes Phase 3 check + j_out + staged copy in
// parallel across warps 0, 1, 2 with cold 32-bin/64-bin DD Stage-1/2 fallback.
template <int Tokens>
__global__ __launch_bounds__(128, 4) void hc_fused_reduce_up_gemv_v100_kernel(
    const float* __restrict__ partials, const std::uint8_t* __restrict__ dn_codes,
    const __nv_bfloat16* __restrict__ dn_scales, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    __nv_bfloat16* __restrict__ out_x, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ j_out, const __nv_bfloat16* __restrict__ staged,
    __nv_bfloat16* __restrict__ residual_out) {
    __shared__ __align__(16) float u_f32[Tokens][kRank]; // 1,024 B or 2,048 B
    __shared__ __align__(16) double s_u_fb[kRank];       // 2,048 B (cold Phase 3 warp 0 only)
    __shared__ __align__(16) double s_u_fb_lo[kRank];    // 2,048 B (106-bit DD low half)
    __shared__ double s_usq[4];
    __shared__ double s_u2[4];
    __shared__ float s_usq_f[4];
    __shared__ float s_u2_f[4];
    __shared__ unsigned s_unf[4];
    __shared__ float s_out_v[Tokens][8];
    __shared__ float s_out_eb[Tokens][8];
    __shared__ float s_w_l2[8 * kStreams];

    const int tid     = int(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int feat0   = int(blockIdx.x) * 8;
    const int feat_in = tid >> 4; // 0..7
    const int sub     = tid & 15; // 0..15
    const int feat    = feat0 + feat_in;
    const int k       = sub * 16;

    // Issue first two up_codes streams immediately so Phase 1 hides under HBM2 latency.
    uint4 w_s0 = __ldcs(reinterpret_cast<const uint4*>(
        up_codes + std::int64_t(0 * kWidth + feat) * kRank + k));
    uint4 w_s1 = __ldcs(reinterpret_cast<const uint4*>(
        up_codes + std::int64_t(1 * kWidth + feat) * kRank + k));

    // Phase 1: 1-barrier FP32 stream reduce + SiLU + u_eb on ordinary tokens; cold FP64 path if any
    // rank hits NaN sentinel / subnormal / overflow / extreme negative tail.
    const __nv_bfloat16 sc0_bf = dn_scales[tid];
    const __nv_bfloat16 sc1_bf = dn_scales[tid + 128];
    auto eval_rank_fast = [](float f0, float f1, float f2, float f3, __nv_bfloat16 sc_bf,
                             float& u_out, float& du_out) -> bool {
        const double p_tot_d   = (double(f0) + double(f1)) + (double(f2) + double(f3));
        const float p_tot      = static_cast<float>(p_tot_d);
        const float p_abs      = (fabsf(f0) + fabsf(f1)) + (fabsf(f2) + fabsf(f3));
        const unsigned sc_bits = unsigned(__bfloat16_as_ushort(sc_bf)) & 0x7fffu;
        if (sc_bits == 0u && isfinite(p_tot) && isfinite(p_abs)) {
            u_out  = 0.0f;
            du_out = 0.0f;
            return true;
        }
        if (sc_bits < 0x0400u || sc_bits >= 0x7b80u || !isfinite(p_tot) || !isfinite(p_abs) ||
            p_abs >= 1.0e30f)
            return false;
        const float sc_f = 64.0f * __bfloat162float(sc_bf);
        const float x_f  = p_tot * sc_f;
        if (!isfinite(x_f) || x_f <= -80.0f || (p_tot != 0.0f && fabsf(x_f) < 1.0e-18f) ||
            fabsf(x_f) >= 1.0e17f)
            return false;
        const float u_f  = common::silu(x_f);
        const float dx_f = fmaf(7.05e-8f * p_abs, fabsf(sc_f), fmaf(1.25e-7f, fabsf(x_f), 4.01e-8f));
        const float du_f = fmaf(1.102f, dx_f, 7.5e-7f * fabsf(u_f)) + 2.0e-38f;
        if (!isfinite(u_f) || !isfinite(du_f) || du_f > 1.0e17f || fabsf(u_f) > 1.0e17f)
            return false;
        u_out  = u_f;
        du_out = du_f;
        return true;
    };
    auto eval_rank_f64 = [](float f0, float f1, float f2, float f3, __nv_bfloat16 sc_bf,
                            float& u_out, double& du_out) -> bool {
        const double p_tot = (double(f0) + double(f1)) + (double(f2) + double(f3));
        const double p_abs =
            (fabs(double(f0)) + fabs(double(f1))) + (fabs(double(f2)) + fabs(double(f3)));
        const unsigned sc_bits = unsigned(__bfloat16_as_ushort(sc_bf)) & 0x7fffu;
        if (sc_bits == 0u && isfinite(p_tot) && isfinite(p_abs)) {
            u_out  = 0.0f;
            du_out = 0.0;
            return true;
        }
        if (sc_bits >= 0x7f80u || !isfinite(p_tot) || !isfinite(p_abs)) {
            u_out  = 0.0f;
            du_out = double(CUDART_INF_F);
            return false;
        }
        const double sc_d = 64.0 * static_cast<double>(__bfloat162float(sc_bf));
        const double x_d  = p_tot * sc_d;
        if (!isfinite(x_d)) {
            u_out  = 0.0f;
            du_out = double(CUDART_INF_F);
            return false;
        }
        const double dx_d = 7.0e-8 * p_abs * fabs(sc_d) + 4.0e-8 + 1.0e-7 * fabs(x_d);
        const float x_f   = static_cast<float>(x_d);
        if (__builtin_expect(!isfinite(x_f) || x_f <= -80.0f ||
                                 (p_tot != 0.0 && fabs(x_d) < 1.0e-35),
                             false)) {
            if (!isfinite(x_f)) {
                u_out  = 0.0f;
                du_out = double(CUDART_INF_F);
                return false;
            }
            const double u64  = hc_silu_f64(x_d);
            const double du64 = hc_silu_err_f64(x_d, dx_d, u64);
            double du_tot     = fabs(u64) + du64;
            if (du_tot > 0.0 && du_tot < 1.0e-150) du_tot = 1.0e-150;
            if (!isfinite(u64) || !isfinite(du_tot) || du_tot > 3.0e38) {
                u_out  = 0.0f;
                du_out = double(CUDART_INF_F);
                return false;
            }
            u_out  = 0.0f;
            du_out = du_tot;
            return true;
        }
        const float u_f = common::silu(x_f);
        if (!isfinite(u_f)) {
            u_out  = 0.0f;
            du_out = double(CUDART_INF_F);
            return false;
        }
        const double du_d = 1.102 * dx_d + 7.5e-7 * fabs(static_cast<double>(u_f)) + 2.0e-38;
        if (!isfinite(du_d) || du_d > 3.0e38) {
            u_out  = 0.0f;
            du_out = double(CUDART_INF_F);
            return false;
        }
        u_out  = u_f;
        du_out = du_d;
        return true;
    };

    float u_eb_reg[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float* pt = partials + std::int64_t(t) * kStreams * kPartStride;
        const float a0 = pt[0 * kPartStride + tid];
        const float a1 = pt[1 * kPartStride + tid];
        const float a2 = pt[2 * kPartStride + tid];
        const float a3 = pt[3 * kPartStride + tid];
        const float b0 = pt[0 * kPartStride + tid + 128];
        const float b1 = pt[1 * kPartStride + tid + 128];
        const float b2 = pt[2 * kPartStride + tid + 128];
        const float b3 = pt[3 * kPartStride + tid + 128];

        float u0 = 0.0f, u1 = 0.0f;
        float du0_f = 0.0f, du1_f = 0.0f;
        const bool fast0     = eval_rank_fast(a0, a1, a2, a3, sc0_bf, u0, du0_f);
        const bool fast1     = eval_rank_fast(b0, b1, b2, b3, sc1_bf, u1, du1_f);
        u_f32[t][tid]        = u0;
        u_f32[t][tid + 128]  = u1;
        const float usq_f    = common::warp_reduce_sum(fmaf(du0_f, du0_f, du1_f * du1_f));
        const float u2_f     = common::warp_reduce_sum(fmaf(u0, u0, u1 * u1));
        const unsigned w_bad = hc_group_xor_or_u32<32>(0xffffffffu, (!fast0 || !fast1) ? 1u : 0u);
        if (lane == 0) {
            s_usq_f[warp] = usq_f;
            s_u2_f[warp]  = u2_f;
            s_unf[warp]   = w_bad;
        }
        __syncthreads();

        if (__builtin_expect((s_unf[0] | s_unf[1] | s_unf[2] | s_unf[3]) == 0u, true)) {
            const float tot_usq = (s_usq_f[0] + s_usq_f[1]) + (s_usq_f[2] + s_usq_f[3]);
            const float tot_u2  = (s_u2_f[0] + s_u2_f[1]) + (s_u2_f[2] + s_u2_f[3]);
            const float ueb_f   = 1.003f * (sqrtf(tot_usq) + 2.0e-6f * sqrtf(tot_u2));
            u_eb_reg[t] = (!isfinite(ueb_f) || (ueb_f > 0.0f && ueb_f < 1.0e-35f)) ? CUDART_INF_F
                                                                                   : ueb_f;
        } else {
            double du0 = 0.0, du1 = 0.0;
            const bool ok0      = eval_rank_f64(a0, a1, a2, a3, sc0_bf, u0, du0);
            const bool ok1      = eval_rank_f64(b0, b1, b2, b3, sc1_bf, u1, du1);
            u_f32[t][tid]       = u0;
            u_f32[t][tid + 128] = u1;
            double usq          = (ok0 ? du0 * du0 : 0.0) + (ok1 ? du1 * du1 : 0.0);
            double u2           = double(u0) * double(u0) + double(u1) * double(u1);
            unsigned unf        = (!ok0 || !ok1 || !isfinite(usq) || !isfinite(u2)) ? 1u : 0u;
            usq                 = hc_group_xor_sum_f64<32>(0xffffffffu, usq);
            u2                  = hc_group_xor_sum_f64<32>(0xffffffffu, u2);
            unf                 = hc_group_xor_or_u32<32>(0xffffffffu, unf);
            __syncthreads();
            if (lane == 0) {
                s_usq[warp] = usq;
                s_u2[warp]  = u2;
                s_unf[warp] = unf;
            }
            __syncthreads();
            const double tot_usq = (s_usq[0] + s_usq[1]) + (s_usq[2] + s_usq[3]);
            const double tot_u2  = (s_u2[0] + s_u2[1]) + (s_u2[2] + s_u2[3]);
            const unsigned u_any = s_unf[0] | s_unf[1] | s_unf[2] | s_unf[3];
            const double ueb_d =
                (u_any != 0u || !isfinite(tot_usq) || !isfinite(tot_u2))
                    ? double(CUDART_INF_F)
                    : (1.002 * (sqrt(tot_usq) + 2.0e-6 * sqrt(tot_u2)));
            u_eb_reg[t] = (!isfinite(ueb_d) || ueb_d > 3.0e38 || (ueb_d > 0.0 && ueb_d < 1.0e-35))
                              ? CUDART_INF_F
                              : static_cast<float>(ueb_d);
        }
        if constexpr (Tokens > 1) {
            if (t == 0) __syncthreads();
        }
    }

    // Phase 2: Fast FP32 Up-GEMV over 24-bit u_f32 (gamma_20 already folded into u_eb_reg).
    const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    float out_v[Tokens]{};
    float out_eb[Tokens]{};
    float4 u_reg[4];
    if constexpr (Tokens == 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            u_reg[j] = *reinterpret_cast<const float4*>(&u_f32[0][k + j * 4]);
    }
    uint4 w_s2 = __ldcs(reinterpret_cast<const uint4*>(
        up_codes + std::int64_t(2 * kWidth + feat) * kRank + k));
    uint4 w_s3 = __ldcs(reinterpret_cast<const uint4*>(
        up_codes + std::int64_t(3 * kWidth + feat) * kRank + k));
    const uint4 w_all[kStreams]{w_s0, w_s1, w_s2, w_s3};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int w_row = s * kWidth + feat;
        const uint4 w   = w_all[s];
        const unsigned words[4]{w.x, w.y, w.z, w.w};
        unsigned w_nan_acc = 0u;
        unsigned w_or      = 0u;
        half2 w_sq_a       = __float2half2_rn(0.0f);
        half2 w_sq_b       = __float2half2_rn(0.0f);
        float d_acc[Tokens]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_or |= words[j];
            w_nan_acc |= (words[j] & 0x7f7f7f7fu) + 0x01010101u;
            half2 h0, h1;
            fp8_u32_to_half2x2_raw(words[j], h0, h1);
            w_sq_a           = __hfma2(h0, h0, w_sq_a);
            w_sq_b           = __hfma2(h1, h1, w_sq_b);
            const float2 wf0 = __half22float2(h0);
            const float2 wf1 = __half22float2(h1);
            if constexpr (Tokens == 1) {
                const float4 uv = u_reg[j];
                d_acc[0] = fmaf(wf0.x, uv.x,
                                fmaf(wf0.y, uv.y, fmaf(wf1.x, uv.z, fmaf(wf1.y, uv.w, d_acc[0]))));
            } else {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const float4 uv = *reinterpret_cast<const float4*>(&u_f32[t][k + j * 4]);
                    d_acc[t]        = fmaf(
                        wf0.x, uv.x,
                        fmaf(wf0.y, uv.y, fmaf(wf1.x, uv.z, fmaf(wf1.y, uv.w, d_acc[t]))));
                }
            }
        }
        const float2 sa = __half22float2(w_sq_a);
        const float2 sb = __half22float2(w_sq_b);
        float w_sq      = 1.005f * ((sa.x + sa.y) + (sb.x + sb.y)) +
                          ((w_or & 0x7f7f7f7fu) != 0u ? 4.85e-7f : 0.0f);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            w_sq += __shfl_xor_sync(hmask, w_sq, off, 16);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                d_acc[t] += __shfl_xor_sync(hmask, d_acc[t], off, 16);
            }
        }
        const unsigned w_nan =
            hc_group_xor_or_u32<16>(hmask, (w_nan_acc & 0x80808080u) != 0u ? 1u : 0u);
        if (sub == 0) {
            const float w_l2 = (w_nan != 0u || !isfinite(w_sq)) ? CUDART_INF_F : (sqrtf(w_sq) * 1.001f);
            s_w_l2[feat_in * kStreams + s] = w_l2;
            const __nv_bfloat16 sc_bf      = up_scales[w_row];
            const bool sc_nf = (unsigned(__bfloat16_as_ushort(sc_bf)) & 0x7fffu) >= 0x7f80u;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float dot = (w_nan != 0u || sc_nf)
                                      ? CUDART_NAN_F
                                      : hc_up_apply_scale_256(d_acc[t], 1.0f, sc_bf);
                const float zv = __bfloat162float(z[std::int64_t(t) * kTotal + w_row]);
                const float pv = common::sigmoid(dot);
                out_v[t]       = fmaf(pv, zv, out_v[t]);
                const float eg = (w_nan != 0u || sc_nf)
                                     ? CUDART_INF_F
                                     : hc_up_logit_err(dot, w_l2, sc_bf, u_eb_reg[t]);
                out_eb[t] += hc_sigmoid_err(dot, eg, zv, pv) +
                             (8.0f * 5.9604645e-8f) * fabsf(zv);
            }
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            s_out_v[t][feat_in]  = out_v[t] * 0.25f;
            s_out_eb[t][feat_in] = out_eb[t] * 0.25f;
        }
    }
    __syncthreads();

    // Phase 3: Warp 0 runs acceptance check + cold exact DD fallback; Warp 1 (CTA 0) finalizes j_out;
    // Warp 2 copies staged -> residual_out in parallel with zero extra barriers.
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const bool act   = lane < 8;
            float yv         = act ? s_out_v[t][lane] : 0.0f;
            const float eb   = act ? s_out_eb[t][lane] : 0.0f;
            float f_rms      = 0.0f;
            const bool bad   = hc_subwarp_needs_fb<8>(act, yv, eb, &f_rms);
            unsigned fb_mask = __ballot_sync(0xffffffffu, act && bad);
            if (__builtin_expect(fb_mask != 0u, false)) {
                // Lazily build exact FP64 s_u_fb[0..255] from 4-stream partials only on fallback.
                const float* pt = partials + std::int64_t(t) * kStreams * kPartStride;
                double dsq_t    = 0.0;
                unsigned nf_t   = 0u;
                for (int r = lane; r < kRank; r += 32) {
                    const double p0        = static_cast<double>(pt[0 * kPartStride + r]);
                    const double p1        = static_cast<double>(pt[1 * kPartStride + r]);
                    const double p2        = static_cast<double>(pt[2 * kPartStride + r]);
                    const double p3        = static_cast<double>(pt[3 * kPartStride + r]);
                    const double sd        = (p0 + p1) + (p2 + p3);
                    const double pa        = (fabs(p0) + fabs(p1)) + (fabs(p2) + fabs(p3));
                    const __nv_bfloat16 sc = dn_scales[r];
                    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(sc)) & 0x7fffu;
                    double u64             = 0.0;
                    double du              = double(CUDART_INF_F);
                    if (sc_bits == 0u && isfinite(sd) && isfinite(pa)) {
                        u64 = 0.0;
                        du  = 0.0;
                    } else if (sc_bits < 0x7f80u && isfinite(sd) && isfinite(pa)) {
                        const double sc64 = 64.0 * static_cast<double>(__bfloat162float(sc));
                        const double x64  = sd * sc64;
                        u64               = hc_silu_f64(x64);
                        if (isfinite(x64) && isfinite(u64)) {
                            const double dx64 =
                                7.0e-8 * pa * fabs(sc64) + 4.0e-8 + 1.0e-15 * fabs(x64);
                            du = hc_silu_err_f64(x64, dx64, u64);
                        }
                    }
                    s_u_fb[r]           = u64;
                    s_u_fb_lo[r]        = 0.0;
                    const double du_rep = isfinite(u64) ? fmax(du, 1.0e-14 * fabs(u64))
                                                        : double(CUDART_INF_F);
                    if (!isfinite(du_rep) || !isfinite(u64))
                        nf_t = 1u;
                    else
                        dsq_t += du_rep * du_rep;
                }
                dsq_t = hc_group_xor_sum_f64<32>(0xffffffffu, dsq_t);
                nf_t  = hc_group_xor_or_u32<32>(0xffffffffu, nf_t);
                __syncwarp();
                const double dn_eb_d = (nf_t != 0u) ? double(CUDART_INF_F) : (1.002 * sqrt(dsq_t));
                float dn_eb_t        = (!isfinite(dn_eb_d) || dn_eb_d > 3.0e38)
                                           ? CUDART_INF_F
                                           : (dn_eb_d > 0.0 ? fmaxf(static_cast<float>(dn_eb_d), 1.0e-38f)
                                                            : 0.0f);
                if (!isfinite(dn_eb_t) || dn_eb_t > 2.0e-3f) {
                    const auto* zx = z + std::int64_t(t) * kTotal;
                    for (int r_idx = 0; r_idx < kRank; ++r_idx) {
                        double s_hi = 0.0, s_lo = 0.0;
                        hc_exact_dot_fp8_bf16_dd_f64<32>(
                            0xffffffffu, lane, dn_codes + std::int64_t(r_idx) * kTotal, zx, s_hi,
                            s_lo);
                        if (lane == 0) {
                            const double sc =
                                64.0 * static_cast<double>(__bfloat162float(dn_scales[r_idx]));
                            double x_hi = 0.0, x_lo = 0.0;
                            hc_dd_mul(s_hi, s_lo, sc, x_hi, x_lo);
                            hc_silu_dd(x_hi, x_lo, s_u_fb[r_idx], s_u_fb_lo[r_idx]);
                        }
                    }
                    __syncwarp();
                    dn_eb_t = 0.0f;
                }
                unsigned rem_mask = fb_mask;
                bool lane_dn_bad  = false;
                while (rem_mask != 0u) {
                    const int fl = __ffs(rem_mask) - 1;
                    rem_mask &= rem_mask - 1u;
                    const int fd = feat0 + fl;
                    double gh0 = 0.0, gh1 = 0.0, gh2 = 0.0, gh3 = 0.0;
                    double gl0 = 0.0, gl1 = 0.0, gl2 = 0.0, gl3 = 0.0;
                    double zv0 = 0.0, zv1 = 0.0, zv2 = 0.0, zv3 = 0.0;
                    double dn_err = 0.0;
                    for (int s = 0; s < kStreams; ++s) {
                        const int w_r = s * kWidth + fd;
                        double dh = 0.0, dl = 0.0;
                        hc_exact_up_dot_dd_warp(lane, up_codes + std::int64_t(w_r) * kRank, s_u_fb,
                                                s_u_fb_lo, up_scales[w_r], dh, dl);
                        if (lane == fl) {
                            const double zv_d = static_cast<double>(
                                __bfloat162float(z[std::int64_t(t) * kTotal + w_r]));
                            if (s == 0) {
                                gh0 = dh; gl0 = dl; zv0 = zv_d;
                            } else if (s == 1) {
                                gh1 = dh; gl1 = dl; zv1 = zv_d;
                            } else if (s == 2) {
                                gh2 = dh; gl2 = dl; zv2 = zv_d;
                            } else {
                                gh3 = dh; gl3 = dl; zv3 = zv_d;
                            }
                            if (dn_eb_t > 0.0f) {
                                const double eg = hc_up_logit_err_f64(
                                    dh, s_w_l2[fl * kStreams + s], up_scales[w_r], dn_eb_t);
                                dn_err += hc_sigmoid_err_f64(dh, eg, zv_d, hc_sigmoid_f64(dh));
                            }
                        }
                    }
                    if (lane == fl) {
                        yv = hc_collapse4_exact_dd(gh0, gh1, gh2, gh3, gl0, gl1, gl2, gl3, zv0, zv1,
                                                   zv2, zv3);
                        dn_err *= 0.25;
                        const double dn_thresh = 0.0015 * fmax(fabs(static_cast<double>(yv)),
                                                               static_cast<double>(f_rms));
                        const float dn_err_f =
                            (!isfinite(dn_err) || dn_err > 3.0e38)
                                ? CUDART_INF_F
                                : (dn_err > 0.0 ? fmaxf(static_cast<float>(dn_err), 1.18e-38f)
                                                : 0.0f);
                        if (dn_eb_t > 0.0f &&
                            (!isfinite(yv) || !isfinite(dn_err) ||
                             hc_bf16_near_ovf_mid(yv, dn_err_f) ||
                             (!hc_bf16_exact_bin(yv, dn_err_f) && dn_err > dn_thresh))) {
                            lane_dn_bad = true;
                        }
                    }
                }
                unsigned dn_mask = __ballot_sync(0xffffffffu, lane_dn_bad);
                if (__builtin_expect(dn_mask != 0u, false)) {
                    __syncwarp();
                    const auto* zx = z + std::int64_t(t) * kTotal;
                    for (int r_idx = 0; r_idx < kRank; ++r_idx) {
                        double s_hi = 0.0, s_lo = 0.0;
                        hc_exact_dot_fp8_bf16_dd_f64<32>(
                            0xffffffffu, lane, dn_codes + std::int64_t(r_idx) * kTotal, zx, s_hi,
                            s_lo);
                        if (lane == 0) {
                            const double sc =
                                64.0 * static_cast<double>(__bfloat162float(dn_scales[r_idx]));
                            double x_hi = 0.0, x_lo = 0.0;
                            hc_dd_mul(s_hi, s_lo, sc, x_hi, x_lo);
                            hc_silu_dd(x_hi, x_lo, s_u_fb[r_idx], s_u_fb_lo[r_idx]);
                        }
                    }
                    __syncwarp();
                    while (dn_mask != 0u) {
                        const int fl = __ffs(dn_mask) - 1;
                        dn_mask &= dn_mask - 1u;
                        const int fd = feat0 + fl;
                        double qgh0 = 0.0, qgh1 = 0.0, qgh2 = 0.0, qgh3 = 0.0;
                        double qgl0 = 0.0, qgl1 = 0.0, qgl2 = 0.0, qgl3 = 0.0;
                        double qzv0 = 0.0, qzv1 = 0.0, qzv2 = 0.0, qzv3 = 0.0;
                        for (int s = 0; s < kStreams; ++s) {
                            const int w_r = s * kWidth + fd;
                            double dh = 0.0, dl = 0.0;
                            hc_exact_up_dot_dd_warp(lane, up_codes + std::int64_t(w_r) * kRank,
                                                    s_u_fb, s_u_fb_lo, up_scales[w_r], dh, dl);
                            if (lane == fl) {
                                const double zv_d = static_cast<double>(
                                    __bfloat162float(z[std::int64_t(t) * kTotal + w_r]));
                                if (s == 0) {
                                    qgh0 = dh; qgl0 = dl; qzv0 = zv_d;
                                } else if (s == 1) {
                                    qgh1 = dh; qgl1 = dl; qzv1 = zv_d;
                                } else if (s == 2) {
                                    qgh2 = dh; qgl2 = dl; qzv2 = zv_d;
                                } else {
                                    qgh3 = dh; qgl3 = dl; qzv3 = zv_d;
                                }
                            }
                        }
                        if (lane == fl)
                            yv = hc_collapse4_exact_dd(qgh0, qgh1, qgh2, qgh3, qgl0, qgl1, qgl2,
                                                       qgl3, qzv0, qzv1, qzv2, qzv3);
                    }
                }
                if constexpr (Tokens > 1) {
                    if (t == 0) __syncwarp();
                }
            }
            if (act) out_x[std::int64_t(t) * kWidth + feat0 + lane] = common::bf16_rn(yv);
        }
    } else if (warp == 1 && blockIdx.x == 0 && j_out) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto* zx_u4 = reinterpret_cast<const uint4*>(z + std::int64_t(t) * kTotal);
            const float* pt   = partials + std::int64_t(t) * kStreams * kPartStride + kRank;
#pragma unroll 1
            for (int s = 0; s < kStreams; ++s) {
                const double p0 = static_cast<double>(pt[0 * kPartStride + s]);
                const double p1 = static_cast<double>(pt[1 * kPartStride + s]);
                const double p2 = static_cast<double>(pt[2 * kPartStride + s]);
                const double p3 = static_cast<double>(pt[3 * kPartStride + s]);
                double v        = (p0 + p1) + (p2 + p3);
                const double pa = (fabs(p0) + fabs(p1)) + (fabs(p2) + fabs(p3));
                const double p  = hc_sigmoid_f64(v * 0.25);
                const double dv = 7.0e-8 * pa + 4.0e-8;
                const double dj = 0.5 * fmin(0.25, p * (1.0 - p) + 0.125 * dv) * dv;
                if (__builtin_expect(
                        w_inj && (!isfinite(v) || !isfinite(pa) || !isfinite(dj) ||
                                  dj > (1.5e-6 + 1.5e-5 * (2.0 * p))),
                        false)) {
                    v = hc_exact_bf16_inj_dot_f64(
                        lane, w_inj + s * kTotal, [zx_u4](int vec) { return __ldg(zx_u4 + vec); });
                }
                if (lane == 0)
                    j_out[std::int64_t(t) * kStreams + s] =
                        static_cast<float>(2.0 * hc_sigmoid_f64(v * 0.25));
            }
        }
    } else if (warp == 2 && staged && lane < Tokens * kStreams) {
        const int t             = lane >> 2;
        const int s             = lane & 3;
        const std::int64_t base = (std::int64_t(t) * kStreams + s) * kWidth + feat0;
        *reinterpret_cast<uint4*>(residual_out + base) =
            *reinterpret_cast<const uint4*>(staged + base);
    }
}

template <bool Combine, bool Unit, bool HasInject>
void launch_fused_gemv_down_typed(hc::Operands o, const __nv_bfloat16* z_in,
                                  __nv_bfloat16* residual_dst, __nv_bfloat16* z_norm_dst,
                                  const std::uint8_t* dn_codes, const __nv_bfloat16* dn_scales,
                                  const __nv_bfloat16* w_inj, float* partials, int m,
                                  cudaStream_t stream) {
    const int row_blocks = kRank / 8 + (HasInject ? 1 : 0);
    const dim3 grid(row_blocks, kStreams, 1);
    if (m == 1) {
        hc_fused_combine_down_v100_kernel<1, Combine, Unit, HasInject>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, dn_scales,
                                       w_inj, partials, m);
    } else {
        hc_fused_combine_down_v100_kernel<2, Combine, Unit, HasInject>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, dn_scales,
                                       w_inj, partials, m);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_fused_gemv_up(const float* partials, const std::uint8_t* dn_codes,
                          const __nv_bfloat16* dn_sc, const __nv_bfloat16* z,
                          const std::uint8_t* up_codes, const __nv_bfloat16* up_sc,
                          __nv_bfloat16* x_out, const __nv_bfloat16* w_inj, float* j_out,
                          const __nv_bfloat16* staged, __nv_bfloat16* residual_out, int m,
                          cudaStream_t stream) {
    if (m == 1) {
        hc_fused_reduce_up_gemv_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_codes, dn_sc, z, up_codes, up_sc, x_out, w_inj, j_out, staged,
            residual_out);
    } else {
        hc_fused_reduce_up_gemv_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_codes, dn_sc, z, up_codes, up_sc, x_out, w_inj, j_out, staged,
            residual_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------- Prefill M > 32: Fused Prep + One-Shot FP8 Weight Decode + cuBLAS Tensor-Op ----------

inline bool hc_cublas_can_launch(cudaStream_t stream) {
    return ninfer::ops::detail::volta_cublas_prepare(stream);
}

inline void hc_cublas_gemm_tn(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                              int n, int k, float alpha, cudaStream_t stream, float beta = 0.0f) {
    if (!ninfer::ops::detail::volta_cublas_gemm_tn_beta(a, b, c, c_type, m, n, k, alpha, beta,
                                                        stream)) {
        throw std::runtime_error("HC cuBLAS GEMM failed to launch");
    }
}

// Decode W_up [8192, 256] from FP8 E4M3 -> 2^-8 scaled FP16 (when WriteFp16=true),
// compute per-row L2 norm ||W_up_fp16[d, :]||_2 (when WriteFp16=true), and global scalar max
// max_d ||W_up_real[d, :]||_2 for sound Cauchy-Schwarz gate & up-projection bounds.
template <bool WriteFp16 = true>
__global__ __launch_bounds__(256, 4) void hc_decode_fp8_up_weights_v100_kernel(
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    half* __restrict__ w_up_fp16, float* __restrict__ max_w_up_l2,
    float* __restrict__ w_up_l2 = nullptr) {
    const int tid        = int(threadIdx.x); // 0..255
    const int tr         = tid >> 4;         // 0..15 (row within 16-row strip)
    const int cg         = tid & 15;         // 0..15 (16-column group)
    const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    float lane_max_l2    = 0.0f;

    for (int step = 0; step < 8; ++step) {
        const int r            = int(blockIdx.x) * 128 + step * 16 + tr;
        const int idx          = r * 16 + cg;
        const uint4 cw         = __ldg(reinterpret_cast<const uint4*>(up_codes) + idx);
        const __nv_bfloat16 sc = __ldg(up_scales + r);
        const bool sc_nf       = (unsigned(__bfloat16_as_ushort(sc)) & 0x7fffu) >= 0x7f80u;
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(cw.x, h0[0], h0[1]);
        fp8_u32_to_half2x2(cw.y, h0[2], h0[3]);
        fp8_u32_to_half2x2(cw.z, h1[0], h1[1]);
        fp8_u32_to_half2x2(cw.w, h1[2], h1[3]);
        if constexpr (WriteFp16) {
            // Fused 1-pass two-FP16 up-projection layout [8192, 512]:
            // cols 0..255 store raw_fp8 * 2^6  (= h * 2^14, exact normal FP16 in [2^-3, 28672])
            // cols 256..511 store raw_fp8 * 2^-5 (= h * 2^3, exact normal FP16 in [2^-14, 14])
            // Exact 2048:1 ratio so a single K=512 GEMM computes W*(u_hi + u_lo/2048) with 1 HBM write.
            const half2 s_hi = __float2half2_rn(16384.0f);
            const half2 s_lo = __float2half2_rn(8.0f);
            __align__(16) half2 hi0[4], hi1[4], lo0[4], lo1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hi0[i] = __hmul2(h0[i], s_hi);
                hi1[i] = __hmul2(h1[i], s_hi);
                lo0[i] = __hmul2(h0[i], s_lo);
                lo1[i] = __hmul2(h1[i], s_lo);
            }
            auto* out_hi = reinterpret_cast<uint4*>(w_up_fp16) + (r * 32 + cg) * 2;
            out_hi[0]    = *reinterpret_cast<const uint4*>(hi0);
            out_hi[1]    = *reinterpret_cast<const uint4*>(hi1);
            auto* out_lo = reinterpret_cast<uint4*>(w_up_fp16) + (r * 32 + 16 + cg) * 2;
            out_lo[0]    = *reinterpret_cast<const uint4*>(lo0);
            out_lo[1]    = *reinterpret_cast<const uint4*>(lo1);
        }

        float rsq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __half22float2(h0[i]);
            const float2 f1 = __half22float2(h1[i]);
            rsq             = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, rsq));
            rsq             = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, rsq));
        }
#pragma unroll
        for (int d = 8; d > 0; d >>= 1) rsq += __shfl_xor_sync(hmask, rsq, d, 16);
        if (cg == 0) {
            const float unscaled_l2 = isfinite(rsq) ? (sqrtf(rsq) * 1.001f) : CUDART_INF_F;
            if constexpr (WriteFp16) {
                if (w_up_l2) w_up_l2[r] = unscaled_l2;
            }
            float real_l2 = 0.0f;
            if (sc_nf || !isfinite(unscaled_l2)) {
                real_l2 = CUDART_INF_F;
            } else if (unscaled_l2 > 0.0f) {
                const double rl = 256.0 * static_cast<double>(unscaled_l2) *
                                  fabs(static_cast<double>(__bfloat162float(sc)));
                real_l2 = (!isfinite(rl) || rl > 3.0e38)
                              ? CUDART_INF_F
                              : (rl > 0.0 ? fmaxf(static_cast<float>(rl), 1.0e-38f) : 0.0f);
            }
            lane_max_l2 = fmaxf(lane_max_l2, real_l2);
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        lane_max_l2 = fmaxf(lane_max_l2, __shfl_down_sync(0xffffffffu, lane_max_l2, d));
    __shared__ float s_wmax[8];
    if ((tid & 31) == 0) s_wmax[tid >> 5] = lane_max_l2;
    __syncthreads();
    if (tid == 0) {
        float cta_max = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) cta_max = fmaxf(cta_max, s_wmax[w]);
        const unsigned bits = isfinite(cta_max)
                                  ? (cta_max > 0.0f ? __float_as_uint(cta_max) : 0u)
                                  : 0x7f800000u;
        if (bits != 0u) atomicMax(reinterpret_cast<unsigned*>(max_w_up_l2), bits);
    }
}

// Decode W_dn [256, 8192] from FP8 E4M3 -> 2^-8 scaled FP16 and compute per-row L2 norm
// ||W_dn_fp16[r, :]||_2 for exact 2-level TwoSum HMMA Cauchy-Schwarz bounds (1 CTA/rank x 256 thr).
__global__ __launch_bounds__(256, 4) void hc_decode_fp8_down_weights_v100_kernel(
    const std::uint8_t* __restrict__ dn_codes, half* __restrict__ w_dn_fp16,
    float* __restrict__ w_dn_l2) {
    const int r    = int(blockIdx.x); // 0..255
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float rsq      = 0.0f;

#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx = r * 512 + step * 256 + tid;
        const uint4 cw = __ldg(reinterpret_cast<const uint4*>(dn_codes) + idx);
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(cw.x, h0[0], h0[1]);
        fp8_u32_to_half2x2(cw.y, h0[2], h0[3]);
        fp8_u32_to_half2x2(cw.z, h1[0], h1[1]);
        fp8_u32_to_half2x2(cw.w, h1[2], h1[3]);
        auto* out = reinterpret_cast<uint4*>(w_dn_fp16) + idx * 2;
        out[0]    = *reinterpret_cast<const uint4*>(h0);
        out[1]    = *reinterpret_cast<const uint4*>(h1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __half22float2(h0[i]);
            const float2 f1 = __half22float2(h1[i]);
            rsq             = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, rsq));
            rsq             = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, rsq));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) rsq += __shfl_down_sync(0xffffffffu, rsq, d);
    __shared__ float s_rsq[8];
    if (lane == 0) s_rsq[warp] = rsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_rsq[w];
        w_dn_l2[r] = isfinite(tot) ? (sqrtf(tot) * 1.001f) : CUDART_INF_F;
    }
}

// 1 CTA/token x 256 threads: optional Combine/Add + RMSNorm -> residual, inline w_inj dots -> j_out,
// and exact per-token power-of-2 scaled z_fp16 for TwoSum HMMA down + collapse.
template <bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, HasInject ? 2 : 4) void hc_prefill_prep_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ w_inj, half* __restrict__ z_fp16,
    float* __restrict__ z_inv_out, std::uint8_t* __restrict__ z_fb_out,
    float* __restrict__ z_err_l1_out, float* __restrict__ z_err_max_out,
    float* __restrict__ z_l2_out, double* __restrict__ stream_inv_out, float* __restrict__ j_out,
    int tok_offset) {
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    const int tok           = int(blockIdx.x);
    const int g_tok         = tok_offset + tok;
    const int tid           = int(threadIdx.x); // 0..255
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int elem          = tid * 8;

    __shared__ uint4 s_z[kStreams][256];
    __shared__ double smem_inj[8][kStreams];
    __shared__ float smem_inj_abs[8][kStreams];
    __shared__ double s_inv[kStreams];
    __shared__ unsigned s_wmax[8];
    __shared__ float s_el1[8];
    __shared__ float s_emax[8];
    __shared__ float s_zl2[8];

    if constexpr (Combine) {
        const uint4 y_bits = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(g_tok) * kWidth + elem));
        const auto y       = common::load_vec<common::Bf16x8Pack>(&y_bits);
#pragma unroll 1
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
            // Ordinary load: o.input may alias o.residual in place.
            const uint4 h_bits = *reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(o.input) + row * kWidth + elem);
            auto h        = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const float j = Unit ? 1.0f : o.injection[row];
            double sq_d   = 0.0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sq_d         = fma(double(f.x), double(f.x), fma(double(f.y), double(f.y), sq_d));
            }
            const uint4 h_u4 = common::load_vec<uint4>(&h);
            s_z[s][tid]      = h_u4;
            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(o.residual) + row * kWidth +
                                      elem) = h_u4;
            sq_d = hc_group_xor_sum_f64<32>(0xffffffffu, sq_d);
            if (lane == 0) smem_inj[warp][s] = sq_d;
        }
        __syncthreads();
        if (tid < kStreams) {
            double tot_d = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot_d += smem_inj[w][tid];
            const double inv = rsqrt(tot_d * (1.0 / double(kWidth)) + double(o.epsilon));
            s_inv[tid]       = inv;
            stream_inv_out[std::int64_t(tok) * kStreams + tid] = inv;
        }
        __syncthreads();
    }

    unsigned local_max    = 0u;
    unsigned local_min_nz = 0x7fffu;
    double dots[kStreams]{};
    float abs_dots[kStreams]{};
#pragma unroll 1
    for (int s = 0; s < kStreams; ++s) {
        uint4 cur;
        if constexpr (Combine) {
            const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth + elem));
            const auto gain  = common::load_vec<common::Bf16x8Pack>(&gain_bits);
            const uint4 h_u4 = s_z[s][tid];
            const auto h     = common::load_vec<common::Bf16x8Pack>(&h_u4);
            const double inv = s_inv[s];
            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
            cur = common::load_vec<uint4>(&norm);
        } else {
            const auto* zx = z_bf16 + std::int64_t(g_tok) * kTotal;
            cur            = __ldg(reinterpret_cast<const uint4*>(zx + s * kWidth + elem));
        }
        s_z[s][tid] = cur;

        const unsigned words[4]{cur.x, cur.y, cur.z, cur.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned w  = words[i];
            const unsigned lo = w & 0x7fffu;
            const unsigned hi = (w >> 16) & 0x7fffu;
            local_max         = max(local_max, max(lo, hi));
            local_min_nz      = min(local_min_nz, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
        }
        if constexpr (HasInject) {
            const float2 x0 = common::bf16x2_bits_to_float2(words[0]);
            const float2 x1 = common::bf16x2_bits_to_float2(words[1]);
            const float2 x2 = common::bf16x2_bits_to_float2(words[2]);
            const float2 x3 = common::bf16x2_bits_to_float2(words[3]);
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(
                    w_inj + r * kTotal + s * kWidth + elem));
                const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                dots[r] = fma(double(x0.x), double(w0.x), fma(double(x0.y), double(w0.y), dots[r]));
                dots[r] = fma(double(x1.x), double(w1.x), fma(double(x1.y), double(w1.y), dots[r]));
                dots[r] = fma(double(x2.x), double(w2.x), fma(double(x2.y), double(w2.y), dots[r]));
                dots[r] = fma(double(x3.x), double(w3.x), fma(double(x3.y), double(w3.y), dots[r]));
                float as = fmaf(fabsf(x0.x), fabsf(w0.x), fabsf(x0.y) * fabsf(w0.y));
                as       = fmaf(fabsf(x1.x), fabsf(w1.x), fmaf(fabsf(x1.y), fabsf(w1.y), as));
                as       = fmaf(fabsf(x2.x), fabsf(w2.x), fmaf(fabsf(x2.y), fabsf(w2.y), as));
                as       = fmaf(fabsf(x3.x), fabsf(w3.x), fmaf(fabsf(x3.y), fabsf(w3.y), as));
                abs_dots[r] += as;
            }
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, d));
    }
    if (lane == 0) s_wmax[warp] = local_max;

    if constexpr (HasInject) {
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            const double v = hc_group_xor_sum_f64<32>(0xffffffffu, dots[r]);
            const float va = common::warp_reduce_sum(abs_dots[r]);
            if (lane == 0) {
                smem_inj[warp][r]     = v;
                smem_inj_abs[warp][r] = va;
            }
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (warp == 0) {
#pragma unroll 1
            for (int r = 0; r < kStreams; ++r) {
                double total = 0.0;
                double atot  = 0.0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    total += smem_inj[w][r];
                    atot += static_cast<double>(smem_inj_abs[w][r]);
                }
                // Preserves kMixInjection{2e-6, 2e-5} pointwise contract with zero false fallbacks.
                if (__builtin_expect(!isfinite(total) || !isfinite(atot) ||
                                         (atot > 0.0 &&
                                          1.0e-12 * atot > 1.0e-6 * fmax(1.0, fabs(total))),
                                     false)) {
                    total = hc_exact_bf16_inj_dot_f64(
                        lane, w_inj + r * kTotal, [&](int vec) { return s_z[vec >> 8][vec & 255]; });
                }
                if (lane == 0)
                    j_out[std::int64_t(g_tok) * kStreams + r] =
                        static_cast<float>(2.0 * hc_sigmoid_f64(total * 0.25));
            }
        }
    }

    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, s_wmax[w]);

    float z_scale        = 1.0f;
    float z_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool z_fb            = false;
    if (bmax >= 0x7f80u) {
        z_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        z_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        z_inv             = inverse_pow2(z_scale);
        if (exp_max + shift > 15 || exp_max + shift < -10) {
            z_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float err_l1         = 0.0f;
    float err_max        = 0.0f;
    float z_sq_scaled    = 0.0f;
    auto* z_dst          = z_fp16 + std::int64_t(tok) * kTotal;
    const bool check_err = (!z_fb) && (local_min_nz < min_exact_u);
#pragma unroll 1
    for (int s = 0; s < kStreams; ++s) {
        uint4 out{};
        if (!z_fb) {
            const uint4 cur = s_z[s][tid];
            const unsigned words[4]{cur.x, cur.y, cur.z, cur.w};
            auto* h = reinterpret_cast<half2*>(&out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = common::bf16x2_bits_to_float2(words[i]);
                const float sx = f.x * z_scale;
                const float sy = f.y * z_scale;
                z_sq_scaled    = fmaf(sx, sx, fmaf(sy, sy, z_sq_scaled));
                h[i]           = __floats2half2_rn(sx, sy);
            }
            if (__builtin_expect(check_err, false)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned lo = words[i] & 0x7fffu;
                    const unsigned hi = (words[i] >> 16) & 0x7fffu;
                    if ((lo != 0u && lo < min_exact_u) || (hi != 0u && hi < min_exact_u)) {
                        const float2 f  = common::bf16x2_bits_to_float2(words[i]);
                        const float2 hf = __half22float2(h[i]);
                        const float ex  = fabsf(f.x - hf.x * z_inv);
                        const float ey  = fabsf(f.y - hf.y * z_inv);
                        err_l1 += ex + ey;
                        err_max = fmaxf(err_max, fmaxf(ex, ey));
                    }
                }
            }
        }
        *reinterpret_cast<uint4*>(z_dst + s * kWidth + elem) = out;
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        err_l1 += __shfl_down_sync(0xffffffffu, err_l1, d);
        err_max = fmaxf(err_max, __shfl_down_sync(0xffffffffu, err_max, d));
        z_sq_scaled += __shfl_down_sync(0xffffffffu, z_sq_scaled, d);
    }
    if (lane == 0) {
        s_el1[warp]  = err_l1;
        s_emax[warp] = err_max;
        s_zl2[warp]  = z_sq_scaled;
    }
    __syncthreads();

    if (tid == 0) {
        float total_l1  = 0.0f;
        float total_max = 0.0f;
        float total_zsq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_l1 += s_el1[w];
            total_max = fmaxf(total_max, s_emax[w]);
            total_zsq += s_zl2[w];
        }
        const float z_l2   = sqrtf(total_zsq) * z_inv * 1.001f;
        z_inv_out[tok]     = z_fb ? 0.0f : z_inv;
        z_fb_out[tok]      = z_fb ? 1u : 0u;
        z_err_l1_out[tok]  = z_fb ? 0.0f : total_l1;
        z_err_max_out[tok] = z_fb ? 0.0f : total_max;
        z_l2_out[tok]      = z_fb ? 0.0f : (isfinite(z_l2) ? z_l2 : CUDART_INF_F);
    }
}

__device__ __forceinline__ uint4 reconstruct_z_norm_u4(const __nv_bfloat16* residual,
                                                       const __nv_bfloat16* norm_weight,
                                                       double inv, int g_tok, int s, int elem) {
    const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
    const uint4 h_bits     = __ldg(reinterpret_cast<const uint4*>(residual + row * kWidth + elem));
    const uint4 g_bits     = __ldg(reinterpret_cast<const uint4*>(norm_weight + s * kWidth + elem));
    const auto h           = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto g           = common::load_vec<common::Bf16x8Pack>(&g_bits);
    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], g.pair[p], inv);
    return common::load_vec<uint4>(&norm);
}

// 1 CTA/token x 256 threads: scale k=16 FP64-outer HMMA down_f32 -> FP64 SiLU -> power-of-2 scaled
// packed Two-FP16 u_2x_fp16 + u_f64 + sound Cauchy-Schwarz u_eb / u_dn_eb.
template <bool FusedFallback>
__global__ __launch_bounds__(256, 4) void hc_gates_prefill_v100_kernel(
    const float* __restrict__ down_f32, const float* __restrict__ w_dn_l2,
    const float* __restrict__ z_l2, const float* __restrict__ max_w_up_l2,
    const float* __restrict__ z_inv, const std::uint8_t* __restrict__ z_fb,
    const float* __restrict__ z_err_l1, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ norm_weight,
    const double* __restrict__ stream_inv, const std::uint8_t* __restrict__ dn_codes,
    const __nv_bfloat16* __restrict__ dn_scales, double* __restrict__ out_u_f64,
    half* __restrict__ out_u_2x_fp16, float* __restrict__ u_inv_out,
    std::uint8_t* __restrict__ u_fb_out, float* __restrict__ u_eb_out,
    float* __restrict__ u_dn_eb_out, int tok_offset) {
    const int tok   = int(blockIdx.x);
    const int g_tok = tok_offset + tok;
    const int row   = int(threadIdx.x); // 0..255

    constexpr double kErrDn   = 8.2 * 6.02e-8; // k=16 (4 HMMA.884 RZ steps) + FP64 outer sum (4.9364e-7)
    const __nv_bfloat16 dn_sc = dn_scales[row];
    const double zinv_d       = static_cast<double>(z_inv[tok]);
    const double acc_d        = static_cast<double>(down_f32[std::int64_t(tok) * kRank + row]) * zinv_d;
    const double zl2_d        = static_cast<double>(z_l2[tok]);
    const double wdl2_d       = static_cast<double>(w_dn_l2[row]);
    const float z_el1         = z_err_l1[tok];
    const double z_err_bound =
        (!isfinite(acc_d) || !isfinite(zl2_d) || !isfinite(wdl2_d) || !isfinite(z_el1))
            ? double(CUDART_INF_F)
            : (kErrDn * zl2_d * wdl2_d + fmin(1.76, wdl2_d) * static_cast<double>(z_el1) +
               6.5e-8 * fabs(acc_d));
    const bool zfb_tok = z_fb[tok] != 0u;
    double u64         = 0.0;
    // w_dn_fp16 is 2^-8 scaled and HC down includes the 1/4 stream mean -> scale_mult = 64.0.
    double du_dn = zfb_tok ? double(CUDART_INF_F)
                           : hc_down_rank_u64(acc_d, z_err_bound, dn_sc, u64);
    const bool nf_r    = !isfinite(du_dn) || !isfinite(u64);
    double du_sq_w     = nf_r ? 0.0 : (du_dn * du_dn);
    unsigned nf_w      = (nf_r || !isfinite(du_sq_w)) ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        du_sq_w += __shfl_down_sync(0xffffffffu, du_sq_w, d);
        nf_w |= __shfl_down_sync(0xffffffffu, nf_w, d);
    }
    __shared__ double s_dsq[8];
    __shared__ unsigned s_nf[8];
    if ((row & 31) == 0) {
        s_dsq[row >> 5] = du_sq_w;
        s_nf[row >> 5]  = nf_w;
    }
    __syncthreads();
    double tot_dsq  = 0.0;
    unsigned any_nf = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_dsq += s_dsq[w];
        any_nf |= s_nf[w];
    }
    const float max_wl2     = *max_w_up_l2;
    const double du_dn_l2   = sqrt(tot_dsq);
    const bool any_bad_meta = (any_nf != 0u) || zfb_tok || !isfinite(max_wl2) || !isfinite(du_dn_l2);
    const double max_dp     = any_bad_meta ? double(CUDART_INF_F)
                                           : (0.25 * static_cast<double>(max_wl2) * du_dn_l2);
    const bool tok_bad      = any_bad_meta || (max_dp > 0.008);
    const double rank_thresh =
        (any_bad_meta || max_wl2 <= 0.0f)
            ? 0.0
            : ((0.008 / (0.25 * static_cast<double>(max_wl2))) * (0.99 / 16.0));
    const bool row_fb = nf_r || zfb_tok || (tok_bad && du_dn > rank_thresh);
    const int lane    = row & 31;
    unsigned fb_mask  = __ballot_sync(0xffffffffu, row_fb);
    double fb_acc     = 0.0;
    if (__builtin_expect(fb_mask != 0u, false)) {
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row = (row & ~31) + fb_lane;
            const auto* wr   = dn_codes + std::int64_t(fb_row) * kTotal;
            double sum       = 0.0;
            if constexpr (FusedFallback) {
                sum = hc_exact_dot_fp8_k8192_f64<32>(
                    0xffffffffu, lane, wr,
                    [residual, norm_weight, stream_inv, tok, g_tok](int k, uint4& a0, uint4& a1) {
                        const int s     = k / kWidth;
                        const int d     = k - s * kWidth;
                        const double inv = stream_inv[std::int64_t(tok) * kStreams + s];
                        a0 = reconstruct_z_norm_u4(residual, norm_weight, inv, g_tok, s, d);
                        a1 = reconstruct_z_norm_u4(residual, norm_weight, inv, g_tok, s, d + 8);
                    });
            } else {
                const auto* zx = z_bf16 + std::int64_t(g_tok) * kTotal;
                sum            = hc_exact_dot_fp8_bf16_f64<32>(0xffffffffu, lane, wr, zx);
            }
            if (lane == fb_lane) fb_acc = sum;
        }
    }
    if (row_fb) {
        const double x64 = (fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc));
        u64              = hc_silu_f64(x64);
        du_dn            = isfinite(u64) ? (1.0e-14 * fabs(u64)) : double(CUDART_INF_F);
    }
    const double du_rep = isfinite(u64) ? fmax(du_dn, 1.0e-14 * fabs(u64)) : double(CUDART_INF_F);
    double post_dsq_w   = (du_rep == 0.0) ? 0.0 : (du_rep * du_rep);
    unsigned post_nf_w  = (!isfinite(du_rep) || !isfinite(u64) || !isfinite(post_dsq_w)) ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        post_dsq_w += __shfl_down_sync(0xffffffffu, post_dsq_w, d);
        post_nf_w |= __shfl_down_sync(0xffffffffu, post_nf_w, d);
    }
    __syncthreads();
    if ((row & 31) == 0) {
        s_dsq[row >> 5] = post_dsq_w;
        s_nf[row >> 5]  = post_nf_w;
    }
    out_u_f64[std::int64_t(tok) * kRank + row] = u64;

    const double au     = fabs(u64);
    const bool lane_bad = !isfinite(u64) || !isfinite(du_dn) || (au > 4.056481920730334e31);
    const float u_f     = (lane_bad || au < 1.17549435e-38) ? 0.0f : static_cast<float>(u64);
    unsigned largest    = __float_as_uint(fabsf(u_f));
    unsigned ufb_w      = (lane_bad ? 1u : 0u) | (au > 0.0 ? 2u : 0u);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
        ufb_w |= __shfl_down_sync(0xffffffffu, ufb_w, d);
    }
    __shared__ unsigned wmax[8];
    __shared__ unsigned s_ufb[8];
    __shared__ float s_eusq[8];
    __shared__ float s_ursq[8];
    if ((row & 31) == 0) {
        wmax[row >> 5]  = largest;
        s_ufb[row >> 5] = ufb_w;
    }
    __syncthreads();
    unsigned bmax    = 0u;
    unsigned any_ufb = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        bmax = max(bmax, wmax[w]);
        any_ufb |= s_ufb[w];
    }

    float u_scale = 1.0f;
    float u_inv   = 1.0f;
    bool u_fb     = ((any_ufb & 1u) != 0u) || (bmax >= 0x7f800000u) ||
                    (bmax == 0u && (any_ufb & 2u) != 0u);
    if (!u_fb && bmax != 0u) {
        const int exp_max = int(bmax >> 23) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        }
    }

    float eu_sq_s = 0.0f;
    float ur_sq_s = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_2x_fp16[std::int64_t(tok) * (2 * kRank) + row]         = __float2half_rn(0.0f);
        out_u_2x_fp16[std::int64_t(tok) * (2 * kRank) + kRank + row] = __float2half_rn(0.0f);
    } else {
        const double sc_d = static_cast<double>(u_scale);
        const double u_s  = u64 * sc_d;
        const half uh     = __float2half_rn(static_cast<float>(u_s));
        const double uh_d = static_cast<double>(__half2float(uh));
        const half ul     = __float2half_rn(static_cast<float>((u_s - uh_d) * 2048.0));
        const double ul_d = static_cast<double>(__half2float(ul));
        out_u_2x_fp16[std::int64_t(tok) * (2 * kRank) + row]         = uh;
        out_u_2x_fp16[std::int64_t(tok) * (2 * kRank) + kRank + row] = ul;
        const double eu_s = fabs(uh_d + ul_d * (1.0 / 2048.0) - u_s) + du_dn * sc_d;
        eu_sq_s = (eu_s > 0.0 && eu_s < 1.0e-18) ? 1.0e-36f : static_cast<float>(eu_s * eu_s);
        const float ur_f =
            fabsf(static_cast<float>(uh_d)) + fabsf(static_cast<float>(ul_d)) * (1.0f / 2048.0f);
        ur_sq_s = ur_f * ur_f;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        eu_sq_s += __shfl_down_sync(0xffffffffu, eu_sq_s, d);
        ur_sq_s += __shfl_down_sync(0xffffffffu, ur_sq_s, d);
    }
    if ((row & 31) == 0) {
        s_eusq[row >> 5] = eu_sq_s;
        s_ursq[row >> 5] = ur_sq_s;
    }
    __syncthreads();
    if (row == 0) {
        double tot_eu      = 0.0;
        double tot_ur      = 0.0;
        double tot_post_dq = 0.0;
        unsigned post_nf   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_eu += static_cast<double>(s_eusq[w]);
            tot_ur += static_cast<double>(s_ursq[w]);
            tot_post_dq += s_dsq[w];
            post_nf |= s_nf[w];
        }
        // Single fused K=512 (128 HMMA.884 RZ steps) GEMM: <= (2*128 + 2)*6.02e-8 = 1.553e-5 -> 1.56e-5.
        const double eb =
            1.002 * (sqrt(tot_eu) + 1.56e-5 * sqrt(tot_ur)) * static_cast<double>(u_inv);
        const double dn_eb_d = (post_nf != 0u) ? double(CUDART_INF_F) : (1.002 * sqrt(tot_post_dq));
        if (!isfinite(eb) || (eb > 0.0 && eb < 1.0e-35)) u_fb = true;
        u_inv_out[tok]   = u_fb ? 0.0f : u_inv;
        u_fb_out[tok]    = u_fb ? 1u : 0u;
        u_eb_out[tok]    = u_fb ? 0.0f : static_cast<float>(eb);
        u_dn_eb_out[tok] = (!isfinite(dn_eb_d) || dn_eb_d > 3.0e38)
                               ? CUDART_INF_F
                               : (dn_eb_d > 0.0 ? fmaxf(static_cast<float>(dn_eb_d), 1.0e-38f) : 0.0f);
    }
}

// 2 tokens/CTA x 256 threads (8 contiguous features/thread = full 2048 width coalesced):
// reads cuBLAS FP32-out up_f32 + z_fp16 + w_up_l2 -> writes coalesced BF16 out_x with unified
// 2-stage exact 106-bit DD fallback. Compact non-unrolled stream loop keeps hot fast-path SASS
// inside Volta's 12 KiB L1 I-cache and avoids duplicate inlining of exact_feature_warp/refine_u.
template <bool FusedFallback>
__global__ __launch_bounds__(256, 2) void hc_collapse_prefill_v100_kernel(
    const float* __restrict__ up_f32, const half* __restrict__ z_fp16,
    const float* __restrict__ w_up_l2, const float* __restrict__ u_inv,
    const std::uint8_t* __restrict__ u_fb, const float* __restrict__ u_eb,
    const float* __restrict__ u_dn_eb, const float* __restrict__ z_inv,
    const std::uint8_t* __restrict__ z_fb, const float* __restrict__ z_err_max,
    const double* __restrict__ u_f64, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ norm_weight,
    const double* __restrict__ stream_inv, const std::uint8_t* __restrict__ dn_codes,
    const __nv_bfloat16* __restrict__ dn_scales, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, __nv_bfloat16* __restrict__ out_x, int n,
    int tok_offset) {
    __shared__ double s_u_f64[kRank];
    __shared__ double s_u_f64_lo[kRank];
    __shared__ double s_fb_gh[8][kStreams];
    __shared__ double s_fb_gl[8][kStreams];
    __shared__ double s_fb_zv[8][kStreams];
    __shared__ double s_warp_y2[8];
    __shared__ double s_warp_ex[8];
    __shared__ float s_warp_max[8];
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int f    = tid * 8; // 0..2040
    const int t0   = int(blockIdx.y) * 2;

#pragma unroll 1
    for (int dt = 0; dt < 2; ++dt) {
        const int tok = t0 + dt;
        if (tok >= n) break;
        const int g_tok    = tok_offset + tok;
        const bool full_fb = (u_fb[tok] != 0u) || (z_fb[tok] != 0u);
        unsigned bad_bits  = 0u;
        if (__builtin_expect(!full_fb, true)) {
            const float umul  = u_inv[tok];
            const float zmul  = z_inv[tok];
            const float u_ebt = u_eb[tok];
            const float z_em  = z_err_max[tok];
            float out_y[8]{};
            float out_eb[8]{};
            // Pure-FP32 compact fast element step (cold scale/exp/overflow edge cases set
            // out_eb = +Inf -> exact 106-bit DD fallback below, keeping hot SASS < 4 KiB).
            const auto step_elem = [&](int idx, unsigned short sw_bits, float uv, float wl,
                                       float z_raw) {
                const float zv        = z_raw * zmul;
                const unsigned sc_mag = unsigned(sw_bits) & 0x7fffu;
                const float sf_signed = __bfloat162float(__ushort_as_bfloat16(sw_bits));
                const float sf        = fabsf(sf_signed);
                const float mid       = uv * umul;
                const unsigned mb     = __float_as_uint(mid) & 0x7f800000u;
                const bool scale_ok   = (sc_mag < 0x7b80u) &&
                                        ((mb != 0u && mb != 0x7f800000u) || uv == 0.0f);
                const float gx = mid * (sf_signed * 256.0f);
                const float px = common::sigmoid(gx);
                out_y[idx]     = fmaf(px, zv, out_y[idx]);

                const float w_sc = (256.0f * wl) * sf;
                const float eg   = fmaf(w_sc, u_ebt, (2.0f * 5.9604645e-8f) * fabsf(gx));
                const bool eg_ok = scale_ok && isfinite(gx) && isfinite(w_sc) && isfinite(eg) &&
                                   isfinite(zv) &&
                                   !(u_ebt > 0.0f && wl > 0.0f && sc_mag != 0u &&
                                     (w_sc <= 0.0f || eg < 1.18e-38f));
                float serr = CUDART_INF_F;
                if (__builtin_expect(eg_ok, true)) {
                    if (zv == 0.0f) {
                        serr = 0.0f;
                    } else if (__builtin_expect(gx > -87.0f &&
                                                    (gx >= 0.0f || (gx - 1.002f * eg) > -87.0f),
                                                true)) {
                        const float dmax =
                            (eg <= 0.1f)
                                ? fminf(0.25f,
                                        fmaf(px, 1.0f - px, 1.5e-7f) * fmaf(1.12f, eg, 1.002f))
                                : 0.25f;
                        const float dp = fmaf(dmax, eg, 4.0f * 1.1920929e-7f);
                        serr           = dp * fabsf(zv);
                    } else if (px == 0.0f && (gx + 1.001f * eg) <= -110.0f && fabsf(zv) < 1.0e5f) {
                        serr = 0.0f;
                    }
                }
                out_eb[idx] += serr + z_em + (8.0f * 5.9604645e-8f) * fabsf(zv);
            };

#pragma unroll 1
            for (int s = 0; s < kStreams; ++s) {
                const int sbase        = s * kWidth + f;
                const uint4 sc_u4      = __ldg(reinterpret_cast<const uint4*>(up_scales + sbase));
                const float4 wl0       = __ldg(reinterpret_cast<const float4*>(w_up_l2 + sbase));
                const float4 wl1       = __ldg(reinterpret_cast<const float4*>(w_up_l2 + sbase + 4));
                const std::int64_t off = std::int64_t(tok) * kTotal + sbase;
                const float4 u0        = __ldg(reinterpret_cast<const float4*>(up_f32 + off));
                const float4 u1        = __ldg(reinterpret_cast<const float4*>(up_f32 + off + 4));
                const uint4 zr         = __ldg(reinterpret_cast<const uint4*>(z_fp16 + off));

                const float2 z0 = __half22float2(*reinterpret_cast<const half2*>(&zr.x));
                const float2 z1 = __half22float2(*reinterpret_cast<const half2*>(&zr.y));
                const float2 z2 = __half22float2(*reinterpret_cast<const half2*>(&zr.z));
                const float2 z3 = __half22float2(*reinterpret_cast<const half2*>(&zr.w));
                step_elem(0, static_cast<unsigned short>(sc_u4.x), u0.x, wl0.x, z0.x);
                step_elem(1, static_cast<unsigned short>(sc_u4.x >> 16), u0.y, wl0.y, z0.y);
                step_elem(2, static_cast<unsigned short>(sc_u4.y), u0.z, wl0.z, z1.x);
                step_elem(3, static_cast<unsigned short>(sc_u4.y >> 16), u0.w, wl0.w, z1.y);
                step_elem(4, static_cast<unsigned short>(sc_u4.z), u1.x, wl1.x, z2.x);
                step_elem(5, static_cast<unsigned short>(sc_u4.z >> 16), u1.y, wl1.y, z2.y);
                step_elem(6, static_cast<unsigned short>(sc_u4.w), u1.z, wl1.z, z3.x);
                step_elem(7, static_cast<unsigned short>(sc_u4.w >> 16), u1.w, wl1.w, z3.y);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_y[j] *= 0.25f;
                out_eb[j] *= 0.25f;
            }

            __align__(16) __nv_bfloat16 out_bf[8];
            double w_y2 = 0.0;
            float w_max = 0.0f;
            bad_bits    = hc_warp_vec8_bad_bits(out_y, out_eb, out_bf, &w_y2, &w_max);
            if (lane == 0) {
                s_warp_y2[warp]  = w_y2;
                s_warp_max[warp] = w_max;
            }
            if (__builtin_expect(bad_bits == 0u, true)) {
                *reinterpret_cast<uint4*>(out_x + std::int64_t(g_tok) * kWidth + f) =
                    *reinterpret_cast<const uint4*>(out_bf);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((bad_bits & (1u << j)) == 0u)
                        out_x[std::int64_t(g_tok) * kWidth + f + j] = out_bf[j];
                }
            }
        }

        // Single unified CTA fallback block: only one inlined copy each of exact_feature_warp
        // and refine_u_f64_cta across full-token fallback, Stage-1, and Stage-2 refinement.
        if (__builtin_expect(__syncthreads_or(full_fb || bad_bits != 0u) != 0, false)) {
            float cta_max_y = 0.0f;
            if (!full_fb && lane == 0) {
#pragma unroll
                for (int w = 0; w < 8; ++w) cta_max_y = fmaxf(cta_max_y, s_warp_max[w]);
            }
            const float u_dn_ebt     = u_dn_eb[tok];
            const double* uf         = u_f64 + std::int64_t(tok) * kRank;
            const bool start_refined = full_fb && (u_dn_ebt > 0.0f);
            bool do_refine           = start_refined;
            const unsigned orig_mask =
                full_fb ? 0xffffffffu : __ballot_sync(0xffffffffu, bad_bits != 0u);
            const unsigned lane_bits = full_fb ? 0xffu : bad_bits;
            bool warp_active         = (orig_mask != 0u);

#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                if (pass == 0 && start_refined) continue;
                if (pass == 1) {
                    if (!__syncthreads_or(do_refine)) break;
                    __syncthreads();
                    const int w_r0 = tid & ~31;
                    for (int r_off = 0; r_off < 32; ++r_off) {
                        const int rr   = w_r0 + r_off;
                        const auto* wr = dn_codes + std::int64_t(rr) * kTotal;
                        double s_hi = 0.0, s_lo = 0.0;
                        if constexpr (FusedFallback) {
                            hc_exact_dot_fp8_k8192_dd_f64<32>(
                                0xffffffffu, lane, wr,
                                [residual, norm_weight, stream_inv, tok, g_tok](int k, uint4& a0,
                                                                                uint4& a1) {
                                    const int s = k / kWidth;
                                    const int d = k - s * kWidth;
                                    const double inv =
                                        stream_inv[std::int64_t(tok) * kStreams + s];
                                    a0 = reconstruct_z_norm_u4(residual, norm_weight, inv, g_tok, s,
                                                               d);
                                    a1 = reconstruct_z_norm_u4(residual, norm_weight, inv, g_tok, s,
                                                               d + 8);
                                },
                                s_hi, s_lo);
                        } else {
                            const auto* zx = z_bf16 + std::int64_t(g_tok) * kTotal;
                            hc_exact_dot_fp8_bf16_dd_f64<32>(0xffffffffu, lane, wr, zx, s_hi, s_lo);
                        }
                        if (lane == 0) {
                            const double sc =
                                64.0 * static_cast<double>(__bfloat162float(dn_scales[rr]));
                            double x_hi = 0.0, x_lo = 0.0;
                            hc_dd_mul(s_hi, s_lo, sc, x_hi, x_lo);
                            hc_silu_dd(x_hi, x_lo, s_u_f64[rr], s_u_f64_lo[rr]);
                        }
                    }
                    __syncthreads();
                    if (!full_fb) {
                        warp_active = (__shfl_sync(0xffffffffu, do_refine ? 1 : 0, 0) != 0);
                    }
                }
                const double* uf_hi_use = (pass == 1) ? s_u_f64 : uf;
                const double* uf_lo_use = (pass == 1) ? s_u_f64_lo : nullptr;
                const float dn_eb_use   = (pass == 0 && !full_fb) ? u_dn_ebt : 0.0f;
                // Sound token-wide L2 headroom between fast-path kTau=0.0060 and Stage-1 kTau1=0.0072:
                // proves gross <= (0.00391+0.0075)/0.875 = 0.01304 << 0.016 and token L2 <= 0.0072 << 0.008.
                constexpr double kTau0Sq  = 0.0060 * 0.0060;
                constexpr double kTau1Sq  = 0.0072 * 0.0072;
                constexpr double kDeltaSq = kTau1Sq - kTau0Sq;
                double stage1_l2_ex       = 0.0;
                if (warp_active) {
                    unsigned cur_mask = orig_mask;
                    while (cur_mask != 0u) {
                        const int src_lane = __ffs(cur_mask) - 1;
                        cur_mask &= cur_mask - 1u;
                        const int src_f = __shfl_sync(0xffffffffu, f, src_lane);
                        unsigned bits   = __shfl_sync(0xffffffffu, lane_bits, src_lane);
                        while (bits != 0u) {
                            const int bi   = __ffs(bits) - 1;
                            bits &= bits - 1u;
                            const int fd   = src_f + bi;
                            double err_sum = 0.0;
                            for (int s = 0; s < kStreams; ++s) {
                                const int w_r = s * kWidth + fd;
                                double dh = 0.0, dl = 0.0;
                                hc_exact_up_dot_dd_warp(lane, up_codes + std::int64_t(w_r) * kRank,
                                                        uf_hi_use, uf_lo_use, up_scales[w_r], dh,
                                                        dl);
                                if (lane == 0) {
                                    float zv_f;
                                    if constexpr (FusedFallback) {
                                        const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
                                        const double inv =
                                            stream_inv[std::int64_t(tok) * kStreams + s];
                                        zv_f = __bfloat162float(hc::normalize_scalar(
                                            residual[row * kWidth + fd], norm_weight[w_r], inv));
                                    } else {
                                        zv_f = __bfloat162float(
                                            z_bf16[std::int64_t(g_tok) * kTotal + w_r]);
                                    }
                                    const double zv_d = static_cast<double>(zv_f);
                                    s_fb_gh[warp][s]  = dh;
                                    s_fb_gl[warp][s]  = dl;
                                    s_fb_zv[warp][s]  = zv_d;
                                    if (dn_eb_use > 0.0f) {
                                        const double eg = hc_up_logit_err_f64(
                                            dh, w_up_l2[w_r], up_scales[w_r], dn_eb_use);
                                        err_sum += hc_sigmoid_err_f64(dh, eg, zv_d,
                                                                      hc_sigmoid_f64(dh));
                                    }
                                }
                            }
                            if (lane == 0) {
                                const float vf = hc_collapse4_exact_dd(
                                    s_fb_gh[warp][0], s_fb_gh[warp][1], s_fb_gh[warp][2],
                                    s_fb_gh[warp][3], s_fb_gl[warp][0], s_fb_gl[warp][1],
                                    s_fb_gl[warp][2], s_fb_gl[warp][3], s_fb_zv[warp][0],
                                    s_fb_zv[warp][1], s_fb_zv[warp][2], s_fb_zv[warp][3]);
                                const __nv_bfloat16 bvf_w = common::bf16_rn(vf);
                                out_x[std::int64_t(g_tok) * kWidth + fd] = bvf_w;
                                if (dn_eb_use > 0.0f) {
                                    const double dn_err = err_sum * 0.25;
                                    const double avf    = fabs(static_cast<double>(vf));
                                    const float dn_err_f =
                                        (!isfinite(dn_err) || dn_err > 3.0e38)
                                            ? CUDART_INF_F
                                            : (dn_err > 0.0
                                                   ? fmaxf(static_cast<float>(dn_err), 1.18e-38f)
                                                   : 0.0f);
                                    if (!isfinite(vf) || !isfinite(dn_err) ||
                                        hc_bf16_near_ovf_mid(vf, dn_err_f)) {
                                        do_refine = true;
                                    } else {
                                        const bool ex_bin = hc_bf16_exact_bin(vf, dn_err_f);
                                        const float bvf_f = __bfloat162float(bvf_w);
                                        const double e_tot =
                                            1.0002 * (fabs(static_cast<double>(bvf_f) -
                                                           static_cast<double>(vf)) +
                                                      dn_err);
                                        const double v_lo = fmax(0.0, avf - dn_err);
                                        const double ref_max_lb =
                                            fmax(0.875 * static_cast<double>(cta_max_y), v_lo);
                                        if (!ex_bin &&
                                            (!isfinite(e_tot) || e_tot > 0.014 * ref_max_lb)) {
                                            do_refine = true;
                                        } else if (!(ex_bin && fabsf(bvf_f) >= 1.185e-38f)) {
                                            const double v_hi = avf + dn_err;
                                            const double ex_fd =
                                                e_tot * e_tot - kTau1Sq * (v_lo * v_lo) +
                                                kDeltaSq * (v_hi * v_hi);
                                            if (!isfinite(ex_fd)) {
                                                do_refine = true;
                                            } else if (ex_fd > 0.0) {
                                                stage1_l2_ex += ex_fd;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (pass == 0 && !full_fb && u_dn_ebt > 0.0f) {
                    if (lane == 0) s_warp_ex[warp] = stage1_l2_ex;
                    __syncthreads();
                    if (lane == 0 && warp_active) {
                        double cta_ex = 0.0;
                        double cta_y2 = 0.0;
#pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            cta_ex += s_warp_ex[w];
                            cta_y2 += s_warp_y2[w];
                        }
                        const double budget = (kDeltaSq * (0.875 * 0.875 * 0.999)) * cta_y2;
                        if (!isfinite(cta_ex) || !isfinite(cta_y2) || cta_ex > budget) {
                            do_refine = true;
                        }
                    }
                }
            }
        }
    }
}

struct V100Scratch {
    half* u_fp16;
    half* u_lo_fp16;
    float* scales;
    std::uint8_t* fb;
    float* u_eb;
    float* u_dn_eb;
    float* partials;
    double* down_sum;
    float* down_abs_sum;
    std::size_t zero_bytes;
};

template <class Arena>
V100Scratch allocate_v100(Arena& arena, int tokens) {
    const int n = std::min(tokens, kChunk);
    V100Scratch s{};
    if (n <= kFusedGemvMaxM) {
        s.partials = static_cast<float*>(
            arena.alloc_bytes(std::size_t(n) * kStreams * kPartStride * sizeof(float), 256).data);
        return s;
    }
    s.u_fp16    = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
    s.u_lo_fp16 = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
    s.scales    = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    s.fb        = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    s.u_eb      = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    s.u_dn_eb   = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    // 3 <= M <= kChunk: contiguous FP64 down_sum (reused in place as u_f64) + FP32 down_abs_sum.
    s.zero_bytes = std::size_t(kRank) * std::size_t(n) * (sizeof(double) + sizeof(float));
    void* block  = arena.alloc_bytes(s.zero_bytes, 256).data;
    s.down_sum   = static_cast<double*>(block);
    s.down_abs_sum =
        block ? reinterpret_cast<float*>(s.down_sum + std::size_t(kRank) * n) : nullptr;
    return s;
}

struct V100PrefillWeights {
    half* w_dn_fp16;
    half* w_up_fp16;
    float* w_dn_l2;
    float* max_w_up_l2;
    float* w_up_l2;
};

struct V100PrefillChunk {
    half* z_fp16;
    float* z_inv;
    std::uint8_t* z_fb;
    float* z_err_l1;
    float* z_err_max;
    float* z_l2;
    double* stream_inv;
    double* u_f64;
    half* u_2x_fp16;
    float* u_inv;
    std::uint8_t* u_fb;
    float* u_eb;
    float* u_dn_eb;
    float* down_f32;
    float* up_f32;
};

template <class Arena>
V100PrefillWeights allocate_prefill_weights(Arena& arena) {
    V100PrefillWeights w{};
    w.w_dn_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(kRank) * kTotal * sizeof(half), 256).data);
    w.w_up_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(kTotal) * (2 * kRank) * sizeof(half), 256).data);
    void* meta =
        arena.alloc_bytes((std::size_t(kTotal) + std::size_t(kRank) + 4u) * sizeof(float), 256)
            .data;
    w.w_up_l2     = static_cast<float*>(meta);
    w.w_dn_l2     = meta ? (w.w_up_l2 + kTotal) : nullptr;
    w.max_w_up_l2 = meta ? (w.w_dn_l2 + kRank) : nullptr;
    return w;
}

template <class Arena>
V100PrefillChunk allocate_prefill_chunk(Arena& arena, int n, bool fused) {
    V100PrefillChunk c{};
    c.z_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(n) * kTotal * sizeof(half), 256).data);
    c.z_inv     = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.z_fb      = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    c.z_err_l1  = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.z_err_max = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.z_l2      = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    if (fused) {
        c.stream_inv = static_cast<double*>(
            arena.alloc_bytes(std::size_t(n) * kStreams * sizeof(double), 256).data);
    }
    c.u_f64 =
        static_cast<double*>(arena.alloc_bytes(std::size_t(n) * kRank * sizeof(double), 256).data);
    c.u_2x_fp16 = static_cast<half*>(arena.alloc(DType::FP16, {2 * kRank, n}, 256).data);
    c.u_inv     = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.u_fb    = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    c.u_eb    = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.u_dn_eb = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    // down_f32 (1024*n B) << up_f32 (32768*n B), so both alias tail cleanly.
    const std::size_t up_bytes = std::size_t(n) * kTotal * sizeof(float);
    void* tail                 = arena.alloc_bytes(up_bytes, 256).data;
    c.down_f32                 = static_cast<float*>(tail);
    c.up_f32                   = static_cast<float*>(tail);
    return c;
}

std::size_t legacy_capacity_v100(int first, int last) {
    const auto bytes = [](int m) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_v100(layout, m);
        return layout.peak_bytes(1);
    };
    std::size_t peak = bytes(std::min(last, kChunk));
    for (int edge : {kFusedGemvMaxM, kFusedHmmaMaxM, 64, 128, 256}) {
        if (first <= edge && edge < last) peak = std::max(peak, bytes(edge));
    }
    if (last > kChunk) peak = std::max(peak, bytes(kChunk));
    return peak;
}

std::size_t prefill_capacity_v100(int tokens, bool fused) {
    const int n = std::min(tokens, kPrefillChunk);
    WorkspaceLayoutBuilder layout;
    (void)allocate_prefill_weights(layout);
    (void)allocate_prefill_chunk(layout, n, fused);
    return layout.peak_bytes(1);
}

std::size_t capacity_v100_h2048(LinearPolicy, LinearPolicy, bool, int first, int last) {
    std::size_t peak = legacy_capacity_v100(first, last);
    if (last >= kCublasPrefillMinM) {
        peak = std::max(peak, prefill_capacity_v100(last, false));
    }
    return peak;
}

// Kernel-only zero initializer (zero cudaMemsetAsync -> legal inside switchable DecodeGraphSection).
__global__ __launch_bounds__(256) void hc_zero_u32_v100_kernel(unsigned* __restrict__ dst,
                                                               std::size_t count) {
    const std::size_t idx = std::size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < count) dst[idx] = 0u;
}

template <bool Combine>
void launch_prefill_cublas_v100(Weights w, hc::Operands o, const __nv_bfloat16* z_base,
                                __nv_bfloat16* x_base, float* j_base, int total_m,
                                MemoryArena& local, cudaStream_t stream) {
    const auto* w_inj    = w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
    const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
    const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
    const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
    const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);
    const auto* res_ptr  = Combine ? static_cast<const __nv_bfloat16*>(o.residual) : nullptr;
    const auto* wt_ptr   = Combine ? static_cast<const __nv_bfloat16*>(o.weight) : nullptr;
    const bool unit      = Combine && (o.injection == nullptr);

    const auto pw = allocate_prefill_weights(local);
    hc_zero_u32_v100_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<unsigned*>(pw.max_w_up_l2), 1);
    CUDA_CHECK(cudaGetLastError());
    hc_decode_fp8_down_weights_v100_kernel<<<kRank, 256, 0, stream>>>(dn_codes, pw.w_dn_fp16,
                                                                      pw.w_dn_l2);
    CUDA_CHECK(cudaGetLastError());
    hc_decode_fp8_up_weights_v100_kernel<true><<<64, 256, 0, stream>>>(
        up_codes, up_sc, pw.w_up_fp16, pw.max_w_up_l2, pw.w_up_l2);
    CUDA_CHECK(cudaGetLastError());

    for (int offset = 0; offset < total_m; offset += kPrefillChunk) {
        const int n      = std::min(kPrefillChunk, total_m - offset);
        auto chunk_scope = local.scope();
        const auto c     = allocate_prefill_chunk(local, n, Combine);

        if constexpr (Combine) {
            if (unit) {
                if (j_base) {
                    hc_prefer_max_smem_once<hc_prefill_prep_v100_kernel<true, true, true>>(stream);
                    hc_prefill_prep_v100_kernel<true, true, true><<<n, 256, 0, stream>>>(
                        o, nullptr, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, j_base, offset);
                } else {
                    hc_prefer_max_smem_once<hc_prefill_prep_v100_kernel<true, true, false>>(stream);
                    hc_prefill_prep_v100_kernel<true, true, false><<<n, 256, 0, stream>>>(
                        o, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, nullptr, offset);
                }
            } else {
                if (j_base) {
                    hc_prefer_max_smem_once<hc_prefill_prep_v100_kernel<true, false, true>>(stream);
                    hc_prefill_prep_v100_kernel<true, false, true><<<n, 256, 0, stream>>>(
                        o, nullptr, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, j_base, offset);
                } else {
                    hc_prefer_max_smem_once<hc_prefill_prep_v100_kernel<true, false, false>>(stream);
                    hc_prefill_prep_v100_kernel<true, false, false><<<n, 256, 0, stream>>>(
                        o, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, nullptr, offset);
                }
            }
        } else {
            if (j_base) {
                hc_prefer_max_smem_once<hc_prefill_prep_v100_kernel<false, false, true>>(stream);
                hc_prefill_prep_v100_kernel<false, false, true><<<n, 256, 0, stream>>>(
                    o, z_base, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max, c.z_l2,
                    nullptr, j_base, offset);
            } else {
                hc_prefer_max_smem_once<hc_prefill_prep_v100_kernel<false, false, false>>(stream);
                hc_prefill_prep_v100_kernel<false, false, false><<<n, 256, 0, stream>>>(
                    o, z_base, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max, c.z_l2,
                    nullptr, nullptr, offset);
            }
        }
        CUDA_CHECK(cudaGetLastError());

        ninfer::ops::detail::volta_2level_fp64_outer_gemm_f32(c.z_fp16, pw.w_dn_fp16, c.down_f32, n,
                                                              kRank, kTotal, stream);

        hc_gates_prefill_v100_kernel<Combine><<<n, 256, 0, stream>>>(
            c.down_f32, pw.w_dn_l2, c.z_l2, pw.max_w_up_l2, c.z_inv, c.z_fb, c.z_err_l1, z_base,
            res_ptr, wt_ptr, c.stream_inv, dn_codes, dn_sc, c.u_f64, c.u_2x_fp16, c.u_inv, c.u_fb,
            c.u_eb, c.u_dn_eb, offset);
        CUDA_CHECK(cudaGetLastError());

        // Single fused K=512 GEMM: (1/16384) * (W_hi * u_hi + W_lo * u_lo) = W_fp16 * (u_hi + u_lo/2048).
        hc_cublas_gemm_tn(pw.w_up_fp16, c.u_2x_fp16, c.up_f32, CUDA_R_32F, kTotal, n, kRank * 2,
                          1.0f / 16384.0f, stream, 0.0f);

        const dim3 col_grid(1u, static_cast<unsigned>(common::div_up(n, 2)));
        hc_collapse_prefill_v100_kernel<Combine><<<col_grid, 256, 0, stream>>>(
            c.up_f32, c.z_fp16, pw.w_up_l2, c.u_inv, c.u_fb, c.u_eb, c.u_dn_eb, c.z_inv, c.z_fb,
            c.z_err_max, c.u_f64, z_base, res_ptr, wt_ptr, c.stream_inv, dn_codes, dn_sc, up_codes,
            up_sc, x_base, n, offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_v100_h2048_legacy(Weights w, const __nv_bfloat16* z_base, __nv_bfloat16* x_base,
                              float* j_base, int total_m, MemoryArena& local, cudaStream_t stream) {
    const auto* w_inj    = w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
    const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
    const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
    const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
    const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);

    if (total_m <= kFusedGemvMaxM) {
        const auto s = allocate_v100(local, total_m);
        hc::Operands empty_o{};
        if (j_base)
            launch_fused_gemv_down_typed<false, false, true>(empty_o, z_base, nullptr, nullptr,
                                                             dn_codes, dn_sc, w_inj, s.partials,
                                                             total_m, stream);
        else
            launch_fused_gemv_down_typed<false, false, false>(empty_o, z_base, nullptr, nullptr,
                                                              dn_codes, dn_sc, nullptr, s.partials,
                                                              total_m, stream);
        launch_fused_gemv_up(s.partials, dn_codes, dn_sc, z_base, up_codes, up_sc, x_base, w_inj,
                             j_base, nullptr, nullptr, total_m, stream);
        return;
    }

    for (int offset = 0; offset < total_m; offset += kChunk) {
        const int m      = std::min(kChunk, total_m - offset);
        auto chunk_scope = local.scope();
        const auto s     = allocate_v100(local, m);
        const auto* z_in = z_base + std::int64_t(offset) * kTotal;
        auto* x_out      = x_base + std::int64_t(offset) * kWidth;
        float* j_out     = j_base ? (j_base + std::int64_t(offset) * kStreams) : nullptr;

        if (m <= kFusedGemvMaxM) {
            hc::Operands empty_o{};
            if (j_out)
                launch_fused_gemv_down_typed<false, false, true>(empty_o, z_in, nullptr, nullptr,
                                                                 dn_codes, dn_sc, w_inj, s.partials,
                                                                 m, stream);
            else
                launch_fused_gemv_down_typed<false, false, false>(empty_o, z_in, nullptr, nullptr,
                                                                  dn_codes, dn_sc, nullptr,
                                                                  s.partials, m, stream);
            launch_fused_gemv_up(s.partials, dn_codes, dn_sc, z_in, up_codes, up_sc, x_out, w_inj,
                                 j_out, nullptr, nullptr, m, stream);
            continue;
        }

        if (j_out) {
            hc_inject_v100_kernel<<<m, 256, 0, stream>>>(z_in, w_inj, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        }

        const int splits = hc_down_fp64_2d_splits(m);
        if (splits > 1) {
            const std::size_t n_u32 = s.zero_bytes / sizeof(unsigned);
            hc_zero_u32_v100_kernel<<<common::div_up(int(n_u32), 256), 256, 0, stream>>>(
                reinterpret_cast<unsigned*>(s.down_sum), n_u32);
            CUDA_CHECK(cudaGetLastError());
        }

        const dim3 down_grid(kRank / 16, splits, common::div_up(m, 4));
        if (m <= kFusedHmmaMaxM) {
            hc_down_fp64_2d_v100_kernel<false, false><<<down_grid, 128, 0, stream>>>(
                z_in, dn_codes, s.down_sum, s.down_abs_sum, m, splits);
        } else {
            hc_down_fp64_2d_v100_kernel<false, true><<<down_grid, 128, 0, stream>>>(
                z_in, dn_codes, s.down_sum, s.down_abs_sum, m, splits);
        }
        CUDA_CHECK(cudaGetLastError());

        hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
            s.down_sum, s.down_abs_sum, z_in, s.scales, s.fb, s.u_eb, s.u_dn_eb, dn_codes, dn_sc,
            s.u_fp16, s.u_lo_fp16, m, 1.0e-12);
        CUDA_CHECK(cudaGetLastError());

        if (m <= 8) {
            hc_prefer_max_smem_once<hc_up_hmma_small_v100_kernel<1>>(stream);
            hc_up_hmma_small_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
                s.down_sum, s.u_fp16, s.u_lo_fp16, s.scales, s.fb, s.u_eb, s.u_dn_eb, z_in,
                dn_codes, dn_sc, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else if (m <= kFusedHmmaMaxM) {
            hc_prefer_max_smem_once<hc_up_hmma_small_v100_kernel<2>>(stream);
            hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                s.down_sum, s.u_fp16, s.u_lo_fp16, s.scales, s.fb, s.u_eb, s.u_dn_eb, z_in,
                dn_codes, dn_sc, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            hc_prefer_max_smem_once<hc_up_prefill_v100_kernel>(stream);
            hc_up_prefill_v100_kernel<<<dim3(kWidth / 32, common::div_up(m, 64)), 256, 0, stream>>>(
                s.down_sum, s.u_fp16, s.u_lo_fp16, s.scales, s.fb, s.u_eb, z_in, up_codes, up_sc,
                x_out, m, s.u_dn_eb, dn_codes, dn_sc);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void launch_v100_h2048(Weights w, const Tensor& z, Tensor& out, Tensor* j, Workspace workspace,
                       CudaExecutionView e) {
    const auto stream  = e.stream();
    const int total_m  = z.ne[2];
    const auto* z_base = static_cast<const __nv_bfloat16*>(z.data);
    auto* x_base       = static_cast<__nv_bfloat16*>(out.data);
    float* j_base      = j ? static_cast<float*>(j->data) : nullptr;

    if (total_m >= kCublasPrefillMinM && hc_cublas_can_launch(stream)) {
        const auto mem = workspace.reserve(prefill_capacity_v100(total_m, false));
        MemoryArena local(mem);
        hc::Operands empty_o{};
        launch_prefill_cublas_v100<false>(w, empty_o, z_base, x_base, j_base, total_m, local,
                                          stream);
        return;
    }

    const auto mem = workspace.reserve(legacy_capacity_v100(total_m, total_m));
    MemoryArena local(mem);
    launch_v100_h2048_legacy(w, z_base, x_base, j_base, total_m, local, stream);
}

struct FusedHmmaScratch {
    __nv_bfloat16* z_norm;
    double* down_sum;
    float* down_abs_sum;
    half* u_fp16;
    half* u_lo_fp16;
    float* scales;
    float* u_eb;
    float* u_dn_eb;
    std::uint8_t* fb;
    double* inj_partials;
    float* inj_abs_partials;
};

template <class Arena>
FusedHmmaScratch allocate_fused_hmma(Arena& arena, int m, bool inject) {
    FusedHmmaScratch s{};
    s.z_norm = static_cast<__nv_bfloat16*>(
        arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data);
    s.down_sum = static_cast<double*>(
        arena.alloc_bytes(std::size_t(kRank) * std::size_t(m) * sizeof(double), 256).data);
    s.down_abs_sum = static_cast<float*>(
        arena.alloc_bytes(std::size_t(kRank) * std::size_t(m) * sizeof(float), 256).data);
    s.u_fp16    = static_cast<half*>(arena.alloc(DType::FP16, {kRank, m}, 256).data);
    s.u_lo_fp16 = static_cast<half*>(arena.alloc(DType::FP16, {kRank, m}, 256).data);
    const std::size_t m_sz = std::size_t(m);
    void* meta =
        arena.alloc_bytes(m_sz * (3 * sizeof(float) + sizeof(std::uint8_t)), 256).data;
    if (meta) {
        s.scales  = static_cast<float*>(meta);
        s.u_eb    = s.scales + m_sz;
        s.u_dn_eb = s.u_eb + m_sz;
        s.fb      = reinterpret_cast<std::uint8_t*>(s.u_dn_eb + m_sz);
    }
    if (inject) {
        const std::size_t n_inj = m_sz * kStreams * kStreams;
        void* inj_mem = arena.alloc_bytes(n_inj * (sizeof(double) + sizeof(float)), 256).data;
        if (inj_mem) {
            s.inj_partials     = static_cast<double*>(inj_mem);
            s.inj_abs_partials = reinterpret_cast<float*>(s.inj_partials + n_inj);
        }
    }
    return s;
}

std::size_t fused_capacity_v100_h2048(LinearPolicy down, LinearPolicy up, bool inject, int first,
                                      int last) {
    std::size_t cap = 0;
    if (first <= kFusedGemvMaxM) {
        const int m = std::min(last, kFusedGemvMaxM);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256); // z_norm
        (void)layout.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256); // staged
        (void)layout.alloc_bytes(std::size_t(m) * kStreams * kPartStride * sizeof(float), 256);
        cap = std::max(cap, layout.peak_bytes(1));
    }
    if (last > kFusedGemvMaxM && first <= kFusedHmmaBatchedMaxM) {
        const int m = std::min(last, kFusedHmmaBatchedMaxM);
        WorkspaceLayoutBuilder layout;
        (void)allocate_fused_hmma(layout, m, inject);
        cap = std::max(cap, layout.peak_bytes(1));
    }
    if (last > kFusedHmmaBatchedMaxM) {
        if (last >= kCublasPrefillMinM) {
            cap = std::max(cap, prefill_capacity_v100(last, true));
        }
        const int leg_hi = std::min(last, kCublasPrefillMinM - 1);
        const int leg_lo = std::min(std::max(first, kFusedHmmaBatchedMaxM + 1), leg_hi);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {kWidth, kStreams, leg_hi});
        (void)layout.alloc_bytes(legacy_capacity_v100(leg_lo, leg_hi), 256);
        cap = std::max(cap, layout.peak_bytes(1));
    }
    return cap;
}

void fused_launch_v100_h2048(Weights w, hc::Operands o, Tensor& x, Tensor* j, MemorySpan storage,
                             CudaExecutionView e) {
    MemoryArena arena(storage);
    const int m       = o.columns;
    const auto stream = e.stream();
    if (m <= kFusedGemvMaxM) {
        auto* z_norm = static_cast<__nv_bfloat16*>(
            arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data);
        __nv_bfloat16* staged =
            o.input == o.residual
                ? static_cast<__nv_bfloat16*>(
                      arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data)
                : nullptr;
        auto* partials = static_cast<float*>(
            arena.alloc_bytes(std::size_t(m) * kStreams * kPartStride * sizeof(float), 256).data);

        auto* residual_out   = static_cast<__nv_bfloat16*>(o.residual);
        auto* residual_dst   = staged ? staged : residual_out;
        const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
        const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
        const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
        const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);
        const auto* w_inj =
            w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
        float* j_out = j ? static_cast<float*>(j->data) : nullptr;

        const bool unit = (o.injection == nullptr);
        if (unit) {
            if (j_out)
                launch_fused_gemv_down_typed<true, true, true>(o, nullptr, residual_dst, z_norm,
                                                               dn_codes, dn_sc, w_inj, partials, m,
                                                               stream);
            else
                launch_fused_gemv_down_typed<true, true, false>(o, nullptr, residual_dst, z_norm,
                                                                dn_codes, dn_sc, nullptr, partials,
                                                                m, stream);
        } else {
            if (j_out)
                launch_fused_gemv_down_typed<true, false, true>(o, nullptr, residual_dst, z_norm,
                                                                dn_codes, dn_sc, w_inj, partials, m,
                                                                stream);
            else
                launch_fused_gemv_down_typed<true, false, false>(o, nullptr, residual_dst, z_norm,
                                                                 dn_codes, dn_sc, nullptr, partials,
                                                                 m, stream);
        }
        launch_fused_gemv_up(partials, dn_codes, dn_sc, z_norm, up_codes, up_sc,
                             static_cast<__nv_bfloat16*>(x.data), w_inj, j_out, staged,
                             residual_out, m, stream);
        return;
    }

    if (m <= kFusedHmmaBatchedMaxM) {
        float* j_out         = j ? static_cast<float*>(j->data) : nullptr;
        const auto s         = allocate_fused_hmma(arena, m, j_out != nullptr);
        const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
        const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
        const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
        const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);
        const auto* w_inj =
            w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
        auto* x_out     = static_cast<__nv_bfloat16*>(x.data);
        const bool unit = (o.injection == nullptr);

        const dim3 norm_grid(kStreams, static_cast<unsigned>(m));
        if (unit) {
            if (j_out)
                hc_combine_norm_inject_v100_kernel<true, true><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, w_inj, s.inj_partials,
                    s.inj_abs_partials);
            else
                hc_combine_norm_inject_v100_kernel<true, false><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, nullptr, nullptr, nullptr);
        } else {
            if (j_out)
                hc_combine_norm_inject_v100_kernel<false, true><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, w_inj, s.inj_partials,
                    s.inj_abs_partials);
            else
                hc_combine_norm_inject_v100_kernel<false, false><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, nullptr, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const int splits = hc_down_fp64_2d_splits(m);
        const dim3 down_grid(kRank / 16, splits, common::div_up(m, 4));
        hc_down_fp64_2d_v100_kernel<false, false><<<down_grid, 128, 0, stream>>>(
            s.z_norm, dn_codes, s.down_sum, s.down_abs_sum, m, splits);
        CUDA_CHECK(cudaGetLastError());
        hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
            s.down_sum, s.down_abs_sum, s.z_norm, s.scales, s.fb, s.u_eb, s.u_dn_eb, dn_codes,
            dn_sc, s.u_fp16, s.u_lo_fp16, m, 1.0e-12, s.inj_partials, s.inj_abs_partials, w_inj,
            j_out);
        CUDA_CHECK(cudaGetLastError());
        if (m <= 8) {
            hc_prefer_max_smem_once<hc_up_hmma_small_v100_kernel<1>>(stream);
            hc_up_hmma_small_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
                s.down_sum, s.u_fp16, s.u_lo_fp16, s.scales, s.fb, s.u_eb, s.u_dn_eb, s.z_norm,
                dn_codes, dn_sc, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            hc_prefer_max_smem_once<hc_up_hmma_small_v100_kernel<2>>(stream);
            hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                s.down_sum, s.u_fp16, s.u_lo_fp16, s.scales, s.fb, s.u_eb, s.u_dn_eb, s.z_norm,
                dn_codes, dn_sc, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    if (m >= kCublasPrefillMinM && hc_cublas_can_launch(stream)) {
        launch_prefill_cublas_v100<true>(w, o, nullptr, static_cast<__nv_bfloat16*>(x.data),
                                         j ? static_cast<float*>(j->data) : nullptr, m, arena,
                                         stream);
        return;
    }

    constexpr int kMaxLegacy = kCublasPrefillMinM - 1;
    auto* x_dst              = static_cast<__nv_bfloat16*>(x.data);
    auto* j_dst              = j ? static_cast<float*>(j->data) : nullptr;
    for (int off = 0; off < m; off += kMaxLegacy) {
        const int n        = std::min(kMaxLegacy, m - off);
        auto slice_scope   = arena.scope();
        auto z             = arena.alloc(DType::BF16, {kWidth, kStreams, n});
        hc::Operands sub   = o;
        sub.input          = static_cast<const __nv_bfloat16*>(o.input) + std::int64_t(off) * kTotal;
        sub.block          = static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(off) * kWidth;
        if (sub.injection)
            sub.injection  = static_cast<const float*>(o.injection) + std::int64_t(off) * kStreams;
        sub.residual       = static_cast<__nv_bfloat16*>(o.residual) + std::int64_t(off) * kTotal;
        sub.normalized     = z.data;
        sub.columns        = n;
        hc::launch_norm_combine(o.injection ? hc::Form::CombineNorm : hc::Form::AddNorm, sub, e);
        const auto legacy_mem = arena.alloc_bytes(legacy_capacity_v100(n, n), 256);
        MemoryArena local(legacy_mem);
        launch_v100_h2048_legacy(w, static_cast<const __nv_bfloat16*>(z.data),
                                 x_dst + std::int64_t(off) * kWidth,
                                 j_dst ? j_dst + std::int64_t(off) * kStreams : nullptr, n, local,
                                 stream);
    }
}

constexpr FusedImplementation kV100FusedH2048{fused_capacity_v100_h2048, fused_launch_v100_h2048};

constexpr Implementation kV100Implementations[] = {
    {kWidth, kRank, capacity_v100_h2048, launch_v100_h2048, &kV100FusedH2048},
};

} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    for (const auto& entry : kV100Implementations) {
        const int total = entry.width * hc::kStreams;
        if (down.n == entry.rank && down.k == total && up.n == total && up.k == entry.rank)
            return entry;
    }
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry");
}

} // namespace ninfer::ops::detail::hc::mix::fp8
