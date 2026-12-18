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
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
bool volta_cublas_prepare(cudaStream_t stream);
bool volta_cublas_gemm_tn(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                          int n, int k, float alpha, cudaStream_t stream);
} // namespace ninfer::ops::detail

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {

constexpr int kWidth   = 2048;
constexpr int kStreams = hc::kStreams; // 4
constexpr int kTotal   = kWidth * kStreams; // 8192
constexpr int kRank    = 256;
constexpr int kPartStride    = kRank + kStreams; // 260 (256 down + 4 inject rows)
constexpr int kFusedGemvMaxM        = 2;
constexpr int kFusedHmmaMaxM        = 16;
constexpr int kFusedHmmaBatchedMaxM = 16;   // fused HMMA only for decode/spec (M <= 16)
constexpr int kDownFp64MaxM         = 256;  // 2D 4x4 FP64 down beats HMMA+fallback for 3..256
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

__device__ __forceinline__ float apply_fp8_row_scale_64(float dot, __nv_bfloat16 row_scale) {
    const unsigned bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    const float sc      = __bfloat162float(row_scale);
    if (__builtin_expect(bits < 0x7c80u, true)) return dot * (sc * 64.0f);
    return (dot * 64.0f) * sc;
}

__device__ __forceinline__ float apply_fp8_scale_bits_256(float dot, unsigned bf16_bits) {
    const float sc = __uint_as_float(bf16_bits << 16);
    if (__builtin_expect((bf16_bits & 0x7fffu) < 0x7b80u, true)) return dot * (sc * 256.0f);
    return (dot * 256.0f) * sc;
}

// Compute max |up_scales[0..kTotal-1]| across a 256-thread CTA (16 KB L2-cached read, <1 us).
// Returns +Inf if any up_scale is non-finite (Inf or NaN) via unsigned magnitude bit max.
__device__ __forceinline__ float hc_block_max_up_scale(const __nv_bfloat16* __restrict__ up_scales,
                                                       int tid) {
    __shared__ unsigned s_max[8];
    const auto* sc_u4 = reinterpret_cast<const uint4*>(up_scales);
    unsigned lmax     = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 v      = __ldg(sc_u4 + i * 256 + tid);
        const unsigned w[4]{v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lmax = max(lmax, max(w[j] & 0x7fffu, (w[j] >> 16) & 0x7fffu));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) lmax = max(lmax, __shfl_down_sync(0xffffffffu, lmax, d));
    if ((tid & 31) == 0) s_max[tid >> 5] = lmax;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, s_max[w]);
    return bmax >= 0x7f80u ? CUDART_INF_F : __uint_as_float(bmax << 16);
}

__device__ __forceinline__ double hc_silu_f64(double x) {
    if (!isfinite(x)) return isnan(x) ? x : (x > 0.0 ? x : 0.0);
    if (x >= 0.0) return x / (1.0 + exp(-x));
    const double e = exp(x);
    return (x * e) / (1.0 + e);
}

// Compute exact worst-case BF16 output jump |bf16(silu(x_hi)) - bf16(silu(x_lo))| for a single
// down-projection rank given approximate unscaled accumulator `acc` and unscaled error bound
// `total_err`. Returns 0.0f iff every real value in [x_hat - dx, x_hat + dx] rounds to the exact
// same BF16 word (exact BF16-bin shortcut -> 0 downstream perturbation regardless of up_scale),
// or +Inf on non-finite / underflow-ambiguous inputs.
__device__ __forceinline__ float hc_down_rank_du(float acc, float total_err,
                                                 __nv_bfloat16 row_scale,
                                                 __nv_bfloat16& out_u_bf) {
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits >= 0x7f80u || !isfinite(acc) || !isfinite(total_err)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    if (sc_bits == 0u) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return 0.0f;
    }
    const float x_hat = apply_fp8_row_scale_64(acc, row_scale);
    if (!isfinite(x_hat)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    const float y_hat = common::silu(x_hat);
    if (!isfinite(y_hat)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    out_u_bf = common::bf16_rn(y_hat);
    if (total_err <= 0.0f) return 0.0f;

    const float dx_raw = fabsf(apply_fp8_row_scale_64(total_err, row_scale));
    if (!isfinite(dx_raw) || dx_raw == 0.0f) return CUDART_INF_F;
    const float dx   = fmaf(1.001f, dx_raw, (5.0f * 1.1920929e-7f) * fabsf(x_hat));
    const float dy   = fmaf(1.102f, dx, (6.0f * 1.1920929e-7f) * fabsf(y_hat) + 2.0e-38f);
    const float y_lo = y_hat - dy;
    const float y_hi = y_hat + dy;
    if (!isfinite(y_lo) || !isfinite(y_hi)) return CUDART_INF_F;
    __nv_bfloat16 ub_lo = common::bf16_rn(y_lo);
    __nv_bfloat16 ub_hi = common::bf16_rn(y_hi);
    if (__bfloat16_as_ushort(ub_lo) == __bfloat16_as_ushort(ub_hi)) return 0.0f;

    if (x_hat < 0.0f) {
        const float x_lo = x_hat - dx;
        const float x_hi = x_hat + dx;
        if (!isfinite(x_lo) || !isfinite(x_hi)) return CUDART_INF_F;
        const float s_lo = common::silu(x_lo);
        const float s_hi = common::silu(x_hi);
        if (!isfinite(s_lo) || !isfinite(s_hi)) return CUDART_INF_F;
        const float pad =
            (6.0f * 1.1920929e-7f) * fmaxf(fabsf(s_lo), fabsf(s_hi)) + 2.0e-38f;
        float lo_v = fminf(s_lo, s_hi);
        float hi_v = fmaxf(s_lo, s_hi);
        if (x_lo <= -1.270f && x_hi >= -1.285f) lo_v = fminf(lo_v, -0.27846455f);
        ub_lo = common::bf16_rn(lo_v - pad);
        ub_hi = common::bf16_rn(hi_v + pad);
        if (__bfloat16_as_ushort(ub_lo) == __bfloat16_as_ushort(ub_hi)) return 0.0f;
    }
    return fabsf(__bfloat162float(ub_hi) - __bfloat162float(ub_lo));
}

// Exact worst-case BF16 output jump |bf16(silu(x_hi)) - bf16(silu(x_lo))| for an FP64-accumulated
// down-projection rank (|acc - z.w| <= 1e-12 * abs_sum). Fast path checks FP32 silu; if that lands
// near a BF16 rounding midpoint, refines in FP64 via hc_silu_f64 (zero HBM reads!) so only truly
// ambiguous (~6e-6 rate) or adversarial cancelling ranks ever invoke 32-bin FP64 dot fallback.
__device__ __forceinline__ float hc_down_rank_du_f64(double acc, float abs_sum,
                                                     __nv_bfloat16 row_scale,
                                                     __nv_bfloat16& out_u_bf) {
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits >= 0x7f80u || !isfinite(acc) || !isfinite(abs_sum)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    if (sc_bits == 0u) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return 0.0f;
    }
    const double sc64 = 64.0 * static_cast<double>(__bfloat162float(row_scale));
    const double x64  = acc * sc64;
    if (!isfinite(x64)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    const double dx64 =
        1.0e-12 * static_cast<double>(abs_sum) * fabs(sc64) + 1.0e-15 * fabs(x64);
    if (!isfinite(dx64)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    const float x_f = static_cast<float>(x64);
    const float y_f = common::silu(x_f);
    if (isfinite(x_f) && isfinite(y_f)) {
        out_u_bf = common::bf16_rn(y_f);
        if (abs_sum <= 0.0f) return 0.0f;
        const float dx_f =
            1.001f * static_cast<float>(dx64) + (2.0f * 5.9604645e-8f) * fabsf(x_f);
        if (dx_f > 0.0f && isfinite(dx_f)) {
            const float dy_f =
                fmaf(1.102f, dx_f, (6.0f * 1.1920929e-7f) * fabsf(y_f) + 2.0e-38f);
            const float y_lo = y_f - dy_f;
            const float y_hi = y_f + dy_f;
            if (isfinite(y_lo) && isfinite(y_hi) &&
                __bfloat16_as_ushort(common::bf16_rn(y_lo)) ==
                    __bfloat16_as_ushort(common::bf16_rn(y_hi))) {
                return 0.0f;
            }
        }
    }
    const double y64 = hc_silu_f64(x64);
    if (!isfinite(y64)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    const float y64_f = static_cast<float>(y64);
    if (!isfinite(y64_f)) {
        out_u_bf = __float2bfloat16_rn(0.0f);
        return CUDART_INF_F;
    }
    out_u_bf = common::bf16_rn(y64_f);
    if (abs_sum <= 0.0f) return 0.0f;
    const double x_lo = x64 - dx64;
    const double x_hi = x64 + dx64;
    if (!isfinite(x_lo) || !isfinite(x_hi)) return CUDART_INF_F;
    const double s_lo = hc_silu_f64(x_lo);
    const double s_hi = hc_silu_f64(x_hi);
    if (!isfinite(s_lo) || !isfinite(s_hi)) return CUDART_INF_F;
    double lo_v = fmin(s_lo, s_hi);
    double hi_v = fmax(s_lo, s_hi);
    if (x_lo <= -1.270 && x_hi >= -1.285) lo_v = fmin(lo_v, -0.2784645427610739);
    const double pad = 1.0e-14 * fmax(fabs(s_lo), fabs(s_hi)) + 1.0e-300;
    const float lo_f = static_cast<float>(lo_v - pad);
    const float hi_f = static_cast<float>(hi_v + pad);
    if (!isfinite(lo_f) || !isfinite(hi_f)) return CUDART_INF_F;
    const __nv_bfloat16 ub_lo = common::bf16_rn(lo_f);
    const __nv_bfloat16 ub_hi = common::bf16_rn(hi_f);
    if (__bfloat16_as_ushort(ub_lo) == __bfloat16_as_ushort(ub_hi)) return 0.0f;
    return fabsf(__bfloat162float(ub_hi) - __bfloat162float(ub_lo));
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

// Cooperative exact exponent-binned FP64 dot product over kTotal=8192 (0 SMEM, 0 LOCAL, 0 STACK).
// Returns unscaled (2^-8 FP8 weight scaled) sum, preserving low-order terms across arbitrary
// exponent spans via 16-bit exponent bins + Knuth TwoSum double-double accumulation.
template <int GroupWidth, class LoadX>
__device__ __forceinline__ double hc_exact_dot_fp8_k8192_f64(unsigned mask, int glane,
                                                             const std::uint8_t* wr,
                                                             LoadX&& load_x) {
    double sum         = 0.0;
    double abs_sum     = 0.0;
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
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
                    sum += p[j];
                    abs_sum += fabs(p[j]);
                }
            }
        }
    }
    nf_flags = hc_group_xor_or_u32<GroupWidth>(mask, nf_flags);
    if (__builtin_expect(nf_flags != 0u, false)) {
        if ((nf_flags & 1u) != 0u || nf_flags == 6u)
            return __longlong_as_double(0x7ff8000000000000ULL);
        return (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                     : __longlong_as_double(0xfff0000000000000ULL);
    }
    unsigned used_bins = hc_group_xor_or_u32<GroupWidth>(mask, lane_bins);
    if (used_bins == 0u) return 0.0;
    const double tot_sum = hc_group_xor_sum_f64<GroupWidth>(mask, sum);
    const double tot_abs = hc_group_xor_sum_f64<GroupWidth>(mask, abs_sum);
    const int lo_bin     = __ffs(used_bins) - 1;
    const int hi_bin     = 31 - __clz(used_bins);
    if (__builtin_expect(hi_bin == lo_bin || (tot_abs * 1.0e-7 <= fabs(tot_sum)), true)) {
        return tot_sum;
    }
    double hi = 0.0, lo = 0.0;
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bsum = 0.0;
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
                    if (p[j] != 0.0 && hc_exp_bin_f64(p[j]) == b) bsum += p[j];
                }
            }
        }
        bsum = hc_group_xor_sum_f64<GroupWidth>(mask, bsum);
        if (bsum != 0.0) hc_dd_add(hi, lo, bsum);
    }
    return hi + lo;
}

template <int GroupWidth>
__device__ __forceinline__ double hc_exact_dot_fp8_bf16_f64(unsigned mask, int glane,
                                                            const std::uint8_t* wr,
                                                            const __nv_bfloat16* zx) {
    return hc_exact_dot_fp8_k8192_f64<GroupWidth>(mask, glane, wr,
                                                  [zx](int k, uint4& x0, uint4& x1) {
                                                      x0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                                                      x1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                                                  });
}

__device__ __forceinline__ float dot_fp8_bf16_k16(float sum, uint4 codes, uint4 x0, uint4 x1) {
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
        sum             = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, sum));
        sum             = fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sum));
    }
    return sum;
}

// Convert 8 BF16s scaled by 64 (2^6) to FP16 while accumulating exact unscaled L1 conversion error
// (+Inf on overflow/nonfinite) and unscaled ||z||_2^2 (for Cauchy-Schwarz HMMA error bound).
// BF16 magnitudes in [2^-23, 1020] ([0x3400, 0x447f]) convert to FP16 bit-exactly with zero loss.
__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_err_scaled64(uint4 raw, float& err_l1,
                                                                  float& z_sq) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst    = reinterpret_cast<half2*>(&out);
    bool any_bad = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned lo = w & 0x7fffu;
        const unsigned hi = (w >> 16) & 0x7fffu;
        const float2 fv   = common::bf16x2_bits_to_float2(w);
        z_sq              = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, z_sq));
        dst[j]            = __floats2half2_rn(fv.x * 64.0f, fv.y * 64.0f);
        any_bad |= (lo != 0u && (lo - 0x3400u) >= 0x1080u) |
                   (hi != 0u && (hi - 0x3400u) >= 0x1080u);
    }
    if (__builtin_expect(any_bad, false)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w  = words[j];
            const unsigned lo = w & 0x7fffu;
            const unsigned hi = (w >> 16) & 0x7fffu;
            if (lo >= 0x4480u || hi >= 0x4480u) {
                err_l1 = CUDART_INF_F;
            } else if ((lo != 0u && lo < 0x3400u) || (hi != 0u && hi < 0x3400u)) {
                const float2 fv = common::bf16x2_bits_to_float2(w);
                const float2 hf = __half22float2(dst[j]);
                err_l1 += fabsf(fv.x - hf.x * (1.0f / 64.0f)) +
                          fabsf(fv.y - hf.y * (1.0f / 64.0f));
            }
        }
    }
    return out;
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

    float dots[kStreams]{};
    for (int i = tid * 8; i < kTotal; i += 256 * 8) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(zx + i));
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
            dots[s] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[s]));
            dots[s] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[s]));
            dots[s] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[s]));
            dots[s] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[s]));
        }
    }
    __shared__ float sums[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float v = common::warp_reduce_sum(dots[s]);
        if (lane == 0) sums[s][warp] = v;
    }
    __syncthreads();
    if (tid < kStreams) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[tid][w];
        out_j[std::int64_t(tok) * kStreams + tid] = 2.0f * common::sigmoid(total * 0.25f);
    }
}

// ---------- Combine-Norm + Inject (3 <= M <= 16): 4*M CTAs x 256 threads ----------
// In-place residual update, L2-resident BF16 z_norm, down scratch zeroing, and optional w_inj
// partial dots while normalized values are live in registers (no z_fp16 buffer needed).
template <bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_combine_norm_inject_v100_kernel(
    hc::Operands o, __nv_bfloat16* __restrict__ z_norm_dst, double* __restrict__ down_sum,
    float* __restrict__ down_abs_sum, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ inj_partials) {
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    const int s             = int(blockIdx.x); // 0..3
    const int tok           = int(blockIdx.y); // 0..m-1
    const int tid           = int(threadIdx.x); // 0..255
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const std::int64_t row  = std::int64_t(tok) * kStreams + s;
    const int elem          = tid * 8;

    if (s == 0) {
        down_sum[std::int64_t(tok) * kRank + tid]     = 0.0;
        down_abs_sum[std::int64_t(tok) * kRank + tid] = 0.0f;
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

    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
        const auto f = __bfloat1622float2(h.pair[p]);
        sum          = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
    }
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const float total = common::block_reduce_sum<256>(sum, warp_sums);
    if (tid == 0) inv_s = rsqrtf(total * (1.0f / float(kWidth)) + o.epsilon);
    __syncthreads();
    const float inv = inv_s;

    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
    const uint4 norm_u4 = common::load_vec<uint4>(&norm);

    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(o.residual) + row * kWidth + elem) =
        common::load_vec<uint4>(&h);
    *reinterpret_cast<uint4*>(z_norm_dst + row * kWidth + elem) = norm_u4;

    if constexpr (HasInject) {
        __shared__ float warp_inj[kStreams][8];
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
            float dot       = fmaf(xf[0].x, w0.x, xf[0].y * w0.y);
            dot             = fmaf(xf[1].x, w1.x, fmaf(xf[1].y, w1.y, dot));
            dot             = fmaf(xf[2].x, w2.x, fmaf(xf[2].y, w2.y, dot));
            dot             = fmaf(xf[3].x, w3.x, fmaf(xf[3].y, w3.y, dot));
            dot             = common::warp_reduce_sum(dot);
            if (lane == 0) warp_inj[r][warp] = dot;
        }
        __syncthreads();
        if (tid < kStreams) {
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) acc += warp_inj[tid][w];
            inj_partials[row * kStreams + tid] = acc;
        }
    }
}

// ---------- Down 3 <= M <= 256: 2D 4x4 Register-Tiled Native Volta FP64 Split-K FMA ----------
// Each warp computes 4 down rows x 4 tokens (16 double accumulators), amortizing FP32->FP64
// conversions 4x (0.5 F2F/DFMA vs 2.0 F2F/DFMA) and z loads 4x, using the exact FP8 bound
// |w_k/256| <= 1.75 so |acc - z.w| <= 1e-12 * (1.7501 * ||z||_1).
__global__ __launch_bounds__(128, 4) void hc_down_fp64_2d_v100_kernel(
    const __nv_bfloat16* __restrict__ z_ptr, const std::uint8_t* __restrict__ codes,
    double* __restrict__ down_sum, float* __restrict__ down_abs_sum, int count, int num_splits) {
    const int tid         = int(threadIdx.x);
    const int warp        = tid >> 5; // 0..3 (4 warps x 4 rows = 16 rows/CTA)
    const int lane        = tid & 31;
    const int row0        = (int(blockIdx.x) * 4 + warp) * 4;
    const int split       = int(blockIdx.y);
    const int tok0        = int(blockIdx.z) * 4;
    const int local_count = min(4, count - tok0);
    if (local_count <= 0) return;

    const int block_k = kTotal / num_splits;
    const int k_begin = split * block_k;
    const int k_end   = k_begin + block_k;
    const auto* z_u4  = reinterpret_cast<const uint4*>(z_ptr);

    double acc[4][4]{};
    float z_l1[4]{};
    unsigned w_nan_bits = 0u;
    unsigned z_nf       = 0u;

    for (int k = k_begin + lane * 8; k < k_end; k += 256) {
        uint2 cw[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            cw[r] = __ldcs(
                reinterpret_cast<const uint2*>(codes + std::int64_t(row0 + r) * kTotal + k));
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
                if (__builtin_expect((((word & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u) != 0u,
                                     false)) {
                    w_nan_bits |= (1u << r);
                }
                half2 h0, h1;
                fp8_u32_to_half2x2(word, h0, h1);
                wf_lo[r] = __half22float2(h0);
                wf_hi[r] = __half22float2(h1);
            }
            float2 af_lo[4], af_hi[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned w0 = (sub == 0) ? zv[t].x : zv[t].z;
                const unsigned w1 = (sub == 0) ? zv[t].y : zv[t].w;
                const unsigned nf_bits =
                    (((w0 & 0x7fff7fffu) + 0x00800080u) | ((w1 & 0x7fff7fffu) + 0x00800080u)) &
                    0x80008000u;
                if (__builtin_expect(nf_bits != 0u, false)) z_nf |= (1u << t);
                af_lo[t] = common::bf16x2_bits_to_float2(w0);
                af_hi[t] = common::bf16x2_bits_to_float2(w1);
                z_l1[t] += fabsf(af_lo[t].x) + fabsf(af_lo[t].y) + fabsf(af_hi[t].x) +
                           fabsf(af_hi[t].y);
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

    z_nf       = hc_group_xor_or_u32<32>(0xffffffffu, z_nf);
    w_nan_bits = hc_group_xor_or_u32<32>(0xffffffffu, w_nan_bits);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < local_count) {
            float l1_tot = z_l1[t];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) l1_tot += __shfl_xor_sync(0xffffffffu, l1_tot, d);
            const bool tok_nf    = ((z_nf & (1u << t)) != 0u) || !isfinite(l1_tot);
            const float base_abs = tok_nf ? CUDART_INF_F : (1.7501f * l1_tot);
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

__global__ __launch_bounds__(256) void hc_down_reduce_v100_kernel(
    const double* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const __nv_bfloat16* __restrict__ z_bf16, float* __restrict__ scales_out,
    std::uint8_t* __restrict__ fb_out, float* __restrict__ u_err_l1_out,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ up_scales, __nv_bfloat16* __restrict__ out_u,
    half* __restrict__ out_u_fp16, int count, const float* __restrict__ inj_partials = nullptr,
    float* __restrict__ j_out = nullptr) {
    const int tok = int(blockIdx.x);
    const int row = int(threadIdx.x); // 0..255
    if (tok >= count) return;
    if (inj_partials && j_out && row < kStreams) {
        const auto* pt = inj_partials + std::int64_t(tok) * kStreams * kStreams + row;
        const float v  = pt[0] + pt[kStreams] + pt[2 * kStreams] + pt[3 * kStreams];
        j_out[std::int64_t(tok) * kStreams + row] = 2.0f * common::sigmoid(v * 0.25f);
    }
    const float max_up_sc = hc_block_max_up_scale(up_scales, row);

    const double acc          = down_sum[std::int64_t(tok) * kRank + row];
    const float abs_sum       = down_abs_sum[std::int64_t(tok) * kRank + row];
    const __nv_bfloat16 dn_sc = scales[row];

    __nv_bfloat16 u_bf = __float2bfloat16_rn(0.0f);
    const float du_r   = hc_down_rank_du_f64(acc, abs_sum, dn_sc, u_bf);
    const bool nf_r    = !isfinite(du_r);
    float du_w         = nf_r ? 0.0f : du_r;
    unsigned nf_w      = nf_r ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        du_w += __shfl_down_sync(0xffffffffu, du_w, d);
        nf_w |= __shfl_down_sync(0xffffffffu, nf_w, d);
    }
    __shared__ float s_du[8];
    __shared__ unsigned s_nf[8];
    if ((row & 31) == 0) {
        s_du[row >> 5] = du_w;
        s_nf[row >> 5] = nf_w;
    }
    __syncthreads();
    float tot_du    = 0.0f;
    unsigned any_nf = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_du += s_du[w];
        any_nf |= s_nf[w];
    }
    // Aggregate 256-rank downstream bound: |delta sigmoid| <= 0.25 * 448 * max_up_sc * sum_r du_r.
    const bool tok_bad =
        (any_nf != 0u) ||
        (tot_du > 0.0f &&
         (!isfinite(max_up_sc) || !isfinite(tot_du) || (112.0f * max_up_sc) * tot_du > 0.001f));
    const bool need_fb = nf_r || (tok_bad && du_r > 0.0f);
    const int lane     = row & 31;
    unsigned fb_mask   = __ballot_sync(0xffffffffu, need_fb);
    double fb_acc      = 0.0;
    if (__builtin_expect(fb_mask != 0u, false)) {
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
        u_bf             = common::bf16_rn(static_cast<float>(hc_silu_f64(x64)));
    }
    out_u[std::int64_t(tok) * kRank + row] = u_bf;

    // Fused prepare_bf16_to_fp16 for u[256] with exact per-token L1 error tracking.
    const unsigned u_bits = unsigned(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) wmax[row >> 5] = largest;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, wmax[w]);

    float u_scale        = 1.0f;
    float u_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float u_el1 = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[std::int64_t(tok) * kRank + row] = __float2half_rn(0.0f);
    } else {
        const float uf = __bfloat162float(u_bf);
        const half uh  = __float2half_rn(uf * u_scale);
        out_u_fp16[std::int64_t(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d);
    if ((row & 31) == 0) s_ul1[row >> 5] = u_el1;
    __syncthreads();
    float total_u_l1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_u_l1 += s_ul1[w];

    if (row == 0) {
        scales_out[tok]   = u_scale;
        fb_out[tok]       = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0f : total_u_l1;
    }
}

// Reduction kernel for 17 <= M <= 1024 (k=4 HMMA -> FP64 down_sum + w_dn_l2 + col_max_up).
__global__ __launch_bounds__(256) void hc_down_reduce_prefill_v100_kernel(
    const double* __restrict__ down_sum, const float* __restrict__ w_dn_l2,
    const float* __restrict__ col_max_up, const float* __restrict__ z_err_l1,
    const float* __restrict__ z_sq, const __nv_bfloat16* __restrict__ z_bf16,
    float* __restrict__ scales_out, std::uint8_t* __restrict__ fb_out,
    float* __restrict__ u_err_l1_out, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out_u,
    half* __restrict__ out_u_fp16, int count) {
    const int tok = int(blockIdx.x);
    const int row = int(threadIdx.x); // 0..255
    if (tok >= count) return;

    const double acc_d        = down_sum[std::int64_t(tok) * kRank + row];
    const float acc           = static_cast<float>(acc_d);
    const float z_el1         = z_err_l1[tok];
    const float z_sq_v        = z_sq[tok];
    const float z_l2v         = sqrtf(z_sq_v) * 1.001f + z_el1;
    const float w_l2v         = w_dn_l2[row];
    const float zw_l2         = z_l2v * w_l2v;
    const float z_err_bound =
        (!isfinite(acc_d) || !isfinite(z_el1) || !isfinite(z_sq_v) || !isfinite(zw_l2) ||
         (z_l2v > 0.0f && w_l2v > 0.0f && zw_l2 == 0.0f))
            ? CUDART_INF_F
            : (1.76f * z_el1 + (3.01f * 5.9604645e-8f) * zw_l2 +
               (1.01f * 5.9604645e-8f) * fabsf(acc));
    const __nv_bfloat16 dn_sc = scales[row];
    __nv_bfloat16 u_bf        = __float2bfloat16_rn(0.0f);
    const float du_r          = hc_down_rank_du(acc, z_err_bound, dn_sc, u_bf);
    const float col_up        = col_max_up[row];
    const float wdu_r         = (du_r == 0.0f) ? 0.0f : ((0.25f * col_up) * du_r);
    const bool nf_r           = !isfinite(du_r) || !isfinite(wdu_r);
    float du_w                = nf_r ? 0.0f : wdu_r;
    unsigned nf_w             = nf_r ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        du_w += __shfl_down_sync(0xffffffffu, du_w, d);
        nf_w |= __shfl_down_sync(0xffffffffu, nf_w, d);
    }
    __shared__ float s_du[8];
    __shared__ unsigned s_nf[8];
    if ((row & 31) == 0) {
        s_du[row >> 5] = du_w;
        s_nf[row >> 5] = nf_w;
    }
    __syncthreads();
    float tot_wdu   = 0.0f;
    unsigned any_nf = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_wdu += s_du[w];
        any_nf |= s_nf[w];
    }
    const bool tok_bad = (any_nf != 0u) || !isfinite(tot_wdu) || (tot_wdu > 0.001f);
    const bool need_fb = nf_r || (tok_bad && wdu_r > 0.0f);
    const int lane     = row & 31;
    unsigned fb_mask   = __ballot_sync(0xffffffffu, need_fb);
    double fb_acc      = 0.0;
    __shared__ uint4 s_z[kTotal / 8]; // 16 KB (4 CTAs/SM in 96 KB SMEM)
    if (__builtin_expect(__syncthreads_or(need_fb) != 0, false)) {
        const auto* zx_u4 =
            reinterpret_cast<const uint4*>(z_bf16 + std::int64_t(tok) * kTotal);
#pragma unroll
        for (int i = 0; i < (kTotal / 8) / 256; ++i) s_z[i * 256 + row] = __ldg(zx_u4 + i * 256 + row);
        __syncthreads();
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row = (row & ~31) + fb_lane;
            const auto* wr   = codes + std::int64_t(fb_row) * kTotal;
            const double sum = hc_exact_dot_fp8_k8192_f64<32>(
                0xffffffffu, lane, wr, [&](int k, uint4& x0, uint4& x1) {
                    const int v = k >> 3;
                    x0          = s_z[v];
                    x1          = s_z[v + 1];
                });
            if (lane == fb_lane) fb_acc = sum;
        }
    }
    if (need_fb) {
        const double x64 = (fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc));
        u_bf             = common::bf16_rn(static_cast<float>(hc_silu_f64(x64)));
    }
    out_u[std::int64_t(tok) * kRank + row] = u_bf;

    const unsigned u_bits = unsigned(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) wmax[row >> 5] = largest;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, wmax[w]);

    float u_scale        = 1.0f;
    float u_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float u_el1 = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[std::int64_t(tok) * kRank + row] = __float2half_rn(0.0f);
    } else {
        const float uf = __bfloat162float(u_bf);
        const half uh  = __float2half_rn(uf * u_scale);
        out_u_fp16[std::int64_t(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d);
    if ((row & 31) == 0) s_ul1[row >> 5] = u_el1;
    __syncthreads();
    float total_u_l1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_u_l1 += s_ul1[w];

    if (row == 0) {
        scales_out[tok]   = u_scale;
        fb_out[tok]       = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0f : total_u_l1;
    }
}

// ---------- Down M > 16: 2D SMEM-Staged Volta HMMA.884 with k=4 -> FP64 Accum (BM=64, BN=64, BK=64) ----------
// PreFp16=false: reads BF16 z_ptr, scales by 64 inline, FP64 atomicAdds down_sum + z_err/z_sq.
// PreFp16=true:  reads pre-scaled FP16 z_ptr with num_splits=1, writes float down_f32 directly.
template <bool PreFp16 = false>
__global__ __launch_bounds__(256, 2) void hc_down_prefill_v100_kernel(
    const void* __restrict__ z_ptr, const std::uint8_t* __restrict__ codes,
    void* __restrict__ down_out, float* __restrict__ z_err_out, float* __restrict__ z_sq_out,
    int count, int num_splits) {
    constexpr int kBM         = 64;
    constexpr int kBN         = 64;
    constexpr int kBK         = 64;
    constexpr int kStride     = kBK + 8; // 72 halves (16B aligned)
    constexpr int kTotalTiles = kTotal / kBK; // 128

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 9,216 B
            half x_s[kBN * kStride]; // 9,216 B
        } stage;
        float out_s[kBN * kBM];  // 16,384 B (PreFp16=true)
        double out_d[32 * kBM];  // 16,384 B (PreFp16=false, 2 half-passes)
    } __shared__ smem;

    const int row0   = int(blockIdx.x) * kBM; // 0..192
    const int tok0   = int(blockIdx.y) * kBN;
    const int split  = PreFp16 ? 0 : int(blockIdx.z);
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 2 row warps (32 rows each)
    const int warp_n = warp >> 1; // 4 token warps (16 tokens each)

    const int w_r   = tid >> 2; // 0..63
    const int w_c16 = tid & 3;  // 0..3 (16 FP8 bytes each -> 64 elements/row)
    const int x_t0  = tid >> 3; // 0..31
    const int x_k8  = tid & 7;  // 0..7 (8 elements each -> 64 elements/tok)
    const int x_t1  = (tid + 256) >> 3; // 32..63

    const int tiles_per_split = PreFp16 ? kTotalTiles : (kTotalTiles / num_splits);
    const int kt_begin        = split * tiles_per_split;
    const int kt_end          = kt_begin + tiles_per_split;

    const auto* w_row_ptr = codes + std::int64_t(row0 + w_r) * kTotal;
    const auto* x_b8      = static_cast<const uint4*>(z_ptr);
    const auto* x_ptr0    = x_t0 < live_n ? (x_b8 + std::int64_t(tok0 + x_t0) * (kTotal / 8)) : nullptr;
    const auto* x_ptr1    = x_t1 < live_n ? (x_b8 + std::int64_t(tok0 + x_t1) * (kTotal / 8)) : nullptr;

    uint4 rw  = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + kt_begin * kBK + w_c16 * 16));
    uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + kt_begin * 8 + x_k8) : uint4{};
    uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + kt_begin * 8 + x_k8) : uint4{};

    const int phys_w_r = hc_w_row(w_r);
    const int phys_wr  = hc_w_row(warp_m * 32 + qp * 8 + r);

    float err0 = 0.0f, err1 = 0.0f;
    float sq0  = 0.0f, sq1  = 0.0f;
    // Exact k=4 HMMA.884 -> FP64 accumulation: each m8n8k4 starts from 0 (exact products +
    // <= 3u intra-4-term error) and accumulates in FP64 across all steps, yielding
    // |acc - z.w| <= 3.01u * ||z||_2 * ||w_row||_2 with zero sequential c_abs drift.
    double acc[2][8]{};
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(smem.stage.w_s + phys_w_r * kStride + w_c16 * 16) =
            *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(smem.stage.w_s + phys_w_r * kStride + w_c16 * 16 + 8) =
            *reinterpret_cast<const uint4*>(h1);
        if constexpr (PreFp16) {
            *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) = rx0;
            *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) = rx1;
        } else {
            *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) =
                x_ptr0 ? bf16_u4_to_fp16_u4_err_scaled64(rx0, err0, sq0) : uint4{};
            *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) =
                x_ptr1 ? bf16_u4_to_fp16_u4_err_scaled64(rx1, err1, sq1) : uint4{};
        }
        __syncthreads();

        if (kt + 1 < kt_end) {
            const int nkb = (kt + 1) * kBK;
            const int nkv = (kt + 1) * 8;
            rw            = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + nkb + w_c16 * 16));
            rx0           = x_ptr0 ? __ldg(x_ptr0 + nkv + x_k8) : uint4{};
            rx1           = x_ptr1 ? __ldg(x_ptr1 + nkv + x_k8) : uint4{};
        }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            const uint4 b =
                *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                const uint4 a =
                    *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                float t[8]{};
                volta_qpn_mma(t, a.x, a.y, b.x, b.y);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) acc[ni][ii] += static_cast<double>(t[ii]);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) t[ii] = 0.0f;
                volta_qpn_mma(t, a.z, a.w, b.z, b.w);
#pragma unroll
                for (int ii = 0; ii < 8; ++ii) acc[ni][ii] += static_cast<double>(t[ii]);
            }
        }
        __syncthreads();
    }

    if constexpr (PreFp16) {
        auto* down_f = static_cast<float*>(down_out);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = static_cast<float>(acc[ni][i]);
            }
        }
        __syncthreads();
        for (int e = tid; e < live_n * kBM; e += 256) {
            const int col   = e >> 6;
            const int rr    = e & 63;
            const int g_row = row0 + rr;
            const int g_tok = tok0 + col;
            down_f[std::int64_t(g_tok) * kRank + g_row] = smem.out_s[e];
        }
        return;
    }

    if (blockIdx.x == 0) {
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            err0 += __shfl_xor_sync(0xffffffffu, err0, d);
            err1 += __shfl_xor_sync(0xffffffffu, err1, d);
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, d);
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, d);
        }
        if (x_k8 == 0) {
            if (x_t0 < live_n) {
                atomicAdd(z_err_out + tok0 + x_t0, err0);
                atomicAdd(z_sq_out + tok0 + x_t0, sq0);
            }
            if (x_t1 < live_n) {
                atomicAdd(z_err_out + tok0 + x_t1, err1);
                atomicAdd(z_sq_out + tok0 + x_t1, sq1);
            }
        }
    }

    auto* down_d = static_cast<double*>(down_out);
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int slot    = warp_n * 8 + tok_idx;
            const int local_r = warp_m * 32 + qp * 8 + col_idx;
            smem.out_d[slot * kBM + local_r] = acc[ni][i] * (1.0 / 64.0);
        }
        __syncthreads();
        for (int e = tid; e < 32 * kBM; e += 256) {
            const int slot    = e >> 6;
            const int rr      = e & 63;
            const int local_t = ((slot >> 3) * 16) + ni * 8 + (slot & 7);
            if (local_t < live_n) {
                atomicAdd(down_d + std::int64_t(tok0 + local_t) * kRank + row0 + rr, smem.out_d[e]);
            }
        }
        if (ni == 0) __syncthreads();
    }
}

// ---------- Up + Mix 3 <= M <= 16: Coalesced 64B Native Volta HMMA.884 (256 CTAs x 128 threads) ----------
template <int Tiles>
__global__ __launch_bounds__(128, 4) void hc_up_hmma_small_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2
    // Each CTA computes 8 output features x 4 streams = 32 rows.
    // Quadpair qp = 0..3 is the stream index; r = 0..7 is the feature offset!
    __shared__ uint4 u_s[kTileN][kRank / 8]; // 4KB (Tiles=1) or 8KB (Tiles=2)
    union alignas(16) {
        half w_s[32 * kStride];      // 8,704 B
        float sm[4][kTileN * 32];    // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_err[kTileN];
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
            s_u_err[tid] = 3.5f * u_err_l1[tid];
            s_fb[tid]    = u_fb[tid];
        } else {
            s_inv[tid]   = 0.0f;
            s_u_err[tid] = 0.0f;
            s_fb[tid]    = 0u;
        }
    }
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    for (int i = tid; i < kTileN * (kRank / 8); i += 128) {
        const int t               = i / (kRank / 8);
        const int k               = i % (kRank / 8);
        u_s[t][hc_u_col(t, k)]    = t < count ? __ldg(u_h2 + std::int64_t(t) * (kRank / 8) + k) : uint4{};
    }

    const int g_load_row    = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row       = codes + std::int64_t(g_load_row) * kRank;
    const int wr            = qp * 8 + r;
    const int phys_load_row = hc_w_row(load_row);
    const int phys_wr       = hc_w_row(wr);

    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    uint4 cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    float c[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + phys_load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int u_vec0 = (kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok  = t * 8 + r;
                const uint4 av = u_s[tok][hc_u_col(tok, u_vec0 + s)];
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok    = t * 8 + tok_idx;
            smem.sm[warp][ltok * 32 + hc_pcol(ltok, qp * 8 + col_idx)] = c[t][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < count * 8; e += 128) {
        const int tok         = e >> 3;
        const int ff          = e & 7;
        const int d           = feat0 + ff;
        const bool tok_fb     = s_fb[tok] != 0u;
        const float u_err_256 = s_u_err[tok] * 256.0f;
        float sum             = 0.0f;
        float u_out_err       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(tok_fb, false)) {
                const auto* ub   = u_bf16 + std::int64_t(tok) * kRank;
                const auto* wr_p = codes + std::int64_t(w_r) * kRank;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, scales[w_r]);
            } else {
                const int idx = tok * 32 + hc_pcol(tok, s * 8 + ff);
                const float raw =
                    (smem.sm[0][idx] + smem.sm[1][idx] + smem.sm[2][idx] + smem.sm[3][idx]) *
                    s_inv[tok];
                dot = apply_fp8_row_scale_256(raw, scales[w_r]);
            }
            const float zv = __bfloat162float(z[std::int64_t(tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0f, false)) {
                u_out_err += 0.25f * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0f &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5f * fabsf(sum)),
                             false)) {
            sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* ub   = u_bf16 + std::int64_t(tok) * kRank;
                const auto* wr_p = codes + std::int64_t(w_r) * kRank;
                float dot        = 0.0f;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, scales[w_r]);
                const float zv = __bfloat162float(z[std::int64_t(tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[std::int64_t(tok) * kWidth + d] = common::bf16_rn(sum * 0.25f);
    }
}

// ---------- Up + Mix M > 16: 2D SMEM-Staged Volta HMMA.884 (BM=128 = 4x32, BN=64, BK=64) ----------
__global__ __launch_bounds__(256, 2) void hc_up_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kF      = 32; // 32 output features per CTA x 4 streams = 128 rows
    constexpr int kBM     = kF * kStreams; // 128
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8; // 72 halves
    constexpr int kTiles  = kRank / kBK; // 4

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B
    } __shared__ smem;
    __shared__ float s_inv_scale[kBN];
    __shared__ float s_u_err[kBN];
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
            s_u_err[tid]     = 3.5f * u_err_l1[tok0 + tid];
            s_fb[tid]        = u_fb[tok0 + tid];
        } else {
            s_inv_scale[tid] = 0.0f;
            s_u_err[tid]     = 0.0f;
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

    const int x_t0   = tid >> 3;
    const int x_k8   = tid & 7;
    const int x_t1   = (tid + 256) >> 3;
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    const auto* xp0  = x_t0 < live_n ? (u_h2 + std::int64_t(tok0 + x_t0) * (kRank / 8)) : nullptr;
    const auto* xp1  = x_t1 < live_n ? (u_h2 + std::int64_t(tok0 + x_t1) * (kRank / 8)) : nullptr;

    uint4 rw0 = __ldg(reinterpret_cast<const uint4*>(wp0 + w_c16 * 16));
    uint4 rw1 = __ldg(reinterpret_cast<const uint4*>(wp1 + w_c16 * 16));
    uint4 rx0 = xp0 ? __ldg(xp0 + x_k8) : uint4{};
    uint4 rx1 = xp1 ? __ldg(xp1 + x_k8) : uint4{};

    const auto decode_row_to_smem = [&](int sr, uint4 rw) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(smem.stage.w_s + sr * kStride + w_c16 * 16) =
            *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(smem.stage.w_s + sr * kStride + w_c16 * 16 + 8) =
            *reinterpret_cast<const uint4*>(h1);
    };

    const int phys_w_r0 = hc_w_row(w_r0);
    const int phys_w_r1 = hc_w_row(w_r1);
    const int phys_wr0  = hc_w_row(warp_m * 64 + qp * 8 + r);
    const int phys_wr1  = hc_w_row(warp_m * 64 + 32 + qp * 8 + r);

    float c[2][2][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_row_to_smem(phys_w_r0, rw0);
        decode_row_to_smem(phys_w_r1, rw1);
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) = rx0;
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) = rx1;
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nkb = (kt + 1) * kBK;
            const int nkv = (kt + 1) * 8;
            rw0           = __ldg(reinterpret_cast<const uint4*>(wp0 + nkb + w_c16 * 16));
            rw1           = __ldg(reinterpret_cast<const uint4*>(wp1 + nkb + w_c16 * 16));
            rx0           = xp0 ? __ldg(xp0 + nkv + x_k8) : uint4{};
            rx1           = xp1 ? __ldg(xp1 + nkv + x_k8) : uint4{};
        }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            uint4 bv[2], av[2];
            bv[0] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr0 * kStride + k8);
            bv[1] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr1 * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                av[ni]       = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                    volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                }
            }
        }
        __syncthreads();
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
                smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < live_n * kF; e += 256) {
        const int col         = e >> 5;
        const int ff          = e & 31;
        const int d           = feat0 + ff;
        const int g_tok       = tok0 + col;
        const bool tok_fb     = s_fb[col] != 0u;
        const float u_err_256 = s_u_err[col] * 256.0f;
        float sum             = 0.0f;
        float u_out_err       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(tok_fb, false)) {
                const auto* ub = u_bf16 + std::int64_t(g_tok) * kRank;
                const auto* wr = codes + std::int64_t(w_r) * kRank;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, scales[w_r]);
            } else {
                dot = apply_fp8_row_scale_256(
                    smem.out_s[col * kBM + s * kF + ff] * s_inv_scale[col], scales[w_r]);
            }
            const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0f, false)) {
                u_out_err += 0.25f * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0f &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5f * fabsf(sum)),
                             false)) {
            sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r  = s * kWidth + d;
                const auto* ub = u_bf16 + std::int64_t(g_tok) * kRank;
                const auto* wr = codes + std::int64_t(w_r) * kRank;
                float dot      = 0.0f;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, scales[w_r]);
                const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[std::int64_t(g_tok) * kWidth + d] = common::bf16_rn(sum * 0.25f);
    }
}

// ---------- Fused Small-M (M <= 16) 2-Kernel HC Path (combine_norm+down+inject -> reduce+up) ----------
// Kernel 1: Each CTA owns 1 stream (width 2048), up to MaxTok tokens, and 8 down rows (or 4 inject rows).
// Eliminates norm_kernel + hc_inject launches and avoids HBM round-trips of z for down/inject.
template <int MaxTok, bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 2) void hc_fused_combine_down_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ residual_dst, __nv_bfloat16* __restrict__ z_norm_dst,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ partials, int total_m) {
    static_assert(MaxTok >= 1 && MaxTok <= 8);
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;

    const int row_block   = int(blockIdx.x); // 0..31 down, 32 inject
    const int s           = int(blockIdx.y); // 0..3 stream
    const int tok0        = int(blockIdx.z) * MaxTok;
    const int local_count = min(MaxTok, total_m - tok0);
    if (local_count <= 0) return;

    const int tid  = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 z_s[MaxTok][kWidth]; // <= 32,768 B (2 CTAs/SM in 96 KB)
    __shared__ float warp_sums[8];
    __shared__ float inv_s;

    if constexpr (Combine) {
        const auto gain_bits =
            __ldg(reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(o.weight) +
                                                 s * kWidth + tid * 8));
        const auto gain = common::load_vec<common::Bf16x8Pack>(&gain_bits);
        const auto* in_base  = static_cast<const __nv_bfloat16*>(o.input);
        const auto* blk_base = static_cast<const __nv_bfloat16*>(o.block);

        for (int t = 0; t < local_count; ++t) {
            const int g_tok        = tok0 + t;
            const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
            const uint4 h_bits =
                __ldg(reinterpret_cast<const uint4*>(in_base + row * kWidth + tid * 8));
            const uint4 y_bits = __ldg(
                reinterpret_cast<const uint4*>(blk_base + std::int64_t(g_tok) * kWidth + tid * 8));
            auto h       = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const auto y = common::load_vec<common::Bf16x8Pack>(&y_bits);
            const float j = Unit ? 1.0f : o.injection[row];
            float sum     = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sum          = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
            }
            const float total = common::block_reduce_sum<256>(sum, warp_sums);
            if (tid == 0) inv_s = rsqrtf(total * (1.0f / float(kWidth)) + o.epsilon);
            __syncthreads();
            const float inv = inv_s;
            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
            const uint4 norm_u4 = common::load_vec<uint4>(&norm);
            *reinterpret_cast<uint4*>(&z_s[t][tid * 8]) = norm_u4;
            if (row_block == 0) {
                *reinterpret_cast<uint4*>(residual_dst + row * kWidth + tid * 8) =
                    common::load_vec<uint4>(&h);
                *reinterpret_cast<uint4*>(z_norm_dst + row * kWidth + tid * 8) = norm_u4;
            }
            __syncthreads();
        }
    } else {
        for (int t = 0; t < local_count; ++t) {
            const std::int64_t row = std::int64_t(tok0 + t) * kStreams + s;
            *reinterpret_cast<uint4*>(&z_s[t][tid * 8]) =
                __ldg(reinterpret_cast<const uint4*>(z_in + row * kWidth + tid * 8));
        }
        __syncthreads();
    }

    if constexpr (HasInject) {
        if (row_block == kRank / 8) {
            if (warp >= kStreams) return;
            const auto* w_row = w_inj + std::int64_t(warp) * kTotal + s * kWidth;
            float acc[MaxTok]{};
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
                            acc[t] = fmaf(xf[p].x, wf[p].x, fmaf(xf[p].y, wf[p].y, acc[t]));
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const float total = common::warp_reduce_sum(acc[t]);
                    if (lane == 0) {
                        partials[(std::int64_t(tok0 + t) * kStreams + s) * kPartStride + kRank +
                                 warp] = total;
                    }
                }
            }
            return;
        }
    }

    const int row     = row_block * 8 + warp;
    const auto* w_row = dn_codes + std::int64_t(row) * kTotal + s * kWidth;
    float acc[MaxTok]{};
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int k    = (it * 32 + lane) * 8;
        const uint2 cw = __ldcs(reinterpret_cast<const uint2*>(w_row + k));
        half2 h0, h1, h2, h3;
        fp8_u32_to_half2x2(cw.x, h0, h1);
        fp8_u32_to_half2x2(cw.y, h2, h3);
        const float2 wf[4]{__half22float2(h0), __half22float2(h1), __half22float2(h2),
                           __half22float2(h3)};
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
                    acc[t] = fmaf(xf[p].x, wf[p].x, fmaf(xf[p].y, wf[p].y, acc[t]));
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MaxTok; ++t) {
        if (t < local_count) {
            const float total = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                partials[(std::int64_t(tok0 + t) * kStreams + s) * kPartStride + row] = total;
            }
        }
    }
}

// Kernel 2 (M <= 2): Fused reduce + inject_reduce + 256B __ldcs up GEMV + optional staged residual commit.
template <int Tokens>
__global__ __launch_bounds__(128, 4) void hc_fused_reduce_up_gemv_v100_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ dn_scales,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, __nv_bfloat16* __restrict__ out_x,
    float* __restrict__ j_out, const __nv_bfloat16* __restrict__ staged,
    __nv_bfloat16* __restrict__ residual_out) {
    __shared__ __align__(16) __nv_bfloat16 u_bf[Tokens][kRank]; // 512 B or 1,024 B
    const int tid   = int(threadIdx.x);
    const int feat0 = int(blockIdx.x) * 8;

    // Reduce 4 stream partials -> SiLU -> BF16 u in SMEM (2 rows per thread).
    const __nv_bfloat16 sc0_bf = dn_scales[tid];
    const __nv_bfloat16 sc1_bf = dn_scales[tid + 128];
    {
        const float s0 = partials[0 * kPartStride + tid] + partials[1 * kPartStride + tid] +
                         partials[2 * kPartStride + tid] + partials[3 * kPartStride + tid];
        const float s1 =
            partials[0 * kPartStride + tid + 128] + partials[1 * kPartStride + tid + 128] +
            partials[2 * kPartStride + tid + 128] + partials[3 * kPartStride + tid + 128];
        u_bf[0][tid]       = common::bf16_rn(common::silu(apply_fp8_row_scale_64(s0, sc0_bf)));
        u_bf[0][tid + 128] = common::bf16_rn(common::silu(apply_fp8_row_scale_64(s1, sc1_bf)));
    }
    if constexpr (Tokens > 1) {
        const auto* p1 = partials + 4 * kPartStride;
        const float s0 = p1[0 * kPartStride + tid] + p1[1 * kPartStride + tid] +
                         p1[2 * kPartStride + tid] + p1[3 * kPartStride + tid];
        const float s1 = p1[0 * kPartStride + tid + 128] + p1[1 * kPartStride + tid + 128] +
                         p1[2 * kPartStride + tid + 128] + p1[3 * kPartStride + tid + 128];
        u_bf[1][tid]       = common::bf16_rn(common::silu(apply_fp8_row_scale_64(s0, sc0_bf)));
        u_bf[1][tid + 128] = common::bf16_rn(common::silu(apply_fp8_row_scale_64(s1, sc1_bf)));
    }
    if (blockIdx.x == 0 && j_out && tid < Tokens * kStreams) {
        const int t    = tid >> 2;
        const int s    = tid & 3;
        const auto* pt = partials + t * 4 * kPartStride + kRank + s;
        const float v  = pt[0] + pt[kPartStride] + pt[2 * kPartStride] + pt[3 * kPartStride];
        j_out[tid]     = 2.0f * common::sigmoid(v * 0.25f);
    }
    __syncthreads();

    const int feat_in = tid >> 4; // 0..7
    const int sub     = tid & 15; // 0..15
    const int feat    = feat0 + feat_in;
    const int k       = sub * 16;
    const uint4 a0    = *reinterpret_cast<const uint4*>(&u_bf[0][k]);
    const uint4 a1    = *reinterpret_cast<const uint4*>(&u_bf[0][k + 8]);
    uint4 b0{}, b1{};
    if constexpr (Tokens > 1) {
        b0 = *reinterpret_cast<const uint4*>(&u_bf[1][k]);
        b1 = *reinterpret_cast<const uint4*>(&u_bf[1][k + 8]);
    }

    float out0 = 0.0f, out1 = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int w_row = s * kWidth + feat;
        const uint4 w =
            __ldcs(reinterpret_cast<const uint4*>(up_codes + std::int64_t(w_row) * kRank + k));
        float d0 = dot_fp8_bf16_k16(0.0f, w, a0, a1);
        float d1 = 0.0f;
        if constexpr (Tokens > 1) d1 = dot_fp8_bf16_k16(0.0f, w, b0, b1);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off, 16);
            if constexpr (Tokens > 1) d1 += __shfl_xor_sync(0xffffffffu, d1, off, 16);
        }
        if (sub == 0) {
            const __nv_bfloat16 sc_bf = up_scales[w_row];
            out0 = fmaf(common::sigmoid(apply_fp8_row_scale_256(d0, sc_bf)),
                        __bfloat162float(z[w_row]), out0);
            if constexpr (Tokens > 1)
                out1 = fmaf(common::sigmoid(apply_fp8_row_scale_256(d1, sc_bf)),
                            __bfloat162float(z[kTotal + w_row]), out1);
        }
    }
    if (sub == 0) {
        out_x[feat] = common::bf16_rn(out0 * 0.25f);
        if constexpr (Tokens > 1) out_x[kWidth + feat] = common::bf16_rn(out1 * 0.25f);
    }
    if (staged && tid < Tokens * kStreams) {
        const int t             = tid >> 2;
        const int s             = tid & 3;
        const std::int64_t base = (std::int64_t(t) * kStreams + s) * kWidth + feat0;
        *reinterpret_cast<uint4*>(residual_out + base) =
            *reinterpret_cast<const uint4*>(staged + base);
    }
}

template <bool Combine, bool Unit, bool HasInject>
void launch_fused_gemv_down_typed(hc::Operands o, const __nv_bfloat16* z_in,
                                  __nv_bfloat16* residual_dst, __nv_bfloat16* z_norm_dst,
                                  const std::uint8_t* dn_codes, const __nv_bfloat16* w_inj,
                                  float* partials, int m, cudaStream_t stream) {
    const int row_blocks = kRank / 8 + (HasInject ? 1 : 0);
    const dim3 grid(row_blocks, kStreams, 1);
    if (m == 1) {
        hc_fused_combine_down_v100_kernel<1, Combine, Unit, HasInject>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj,
                                       partials, m);
    } else {
        hc_fused_combine_down_v100_kernel<2, Combine, Unit, HasInject>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj,
                                       partials, m);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_fused_gemv_up(const float* partials, const __nv_bfloat16* dn_sc, const __nv_bfloat16* z,
                          const std::uint8_t* up_codes, const __nv_bfloat16* up_sc,
                          __nv_bfloat16* x_out, float* j_out, const __nv_bfloat16* staged,
                          __nv_bfloat16* residual_out, int m, cudaStream_t stream) {
    if (m == 1) {
        hc_fused_reduce_up_gemv_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_sc, z, up_codes, up_sc, x_out, j_out, staged, residual_out);
    } else {
        hc_fused_reduce_up_gemv_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_sc, z, up_codes, up_sc, x_out, j_out, staged, residual_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------- Prefill M > 32: Fused Prep + One-Shot FP8 Weight Decode + cuBLAS Tensor-Op ----------

inline bool hc_cublas_can_launch(cudaStream_t stream) {
    return ninfer::ops::detail::volta_cublas_prepare(stream);
}

inline void hc_cublas_gemm_tn(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                              int n, int k, float alpha, cudaStream_t stream) {
    if (!ninfer::ops::detail::volta_cublas_gemm_tn(a, b, c, c_type, m, n, k, alpha, stream)) {
        throw std::runtime_error("HC cuBLAS GEMM failed to launch");
    }
}

// Decode W_up [8192, 256] from FP8 E4M3 -> 2^-8 scaled FP16 (when WriteFp16=true) and
// compute exact per-rank column max |W_up[d, r]| * 256 * |up_scales[d]| for sound gate bounds.
template <bool WriteFp16 = true>
__global__ __launch_bounds__(256, 4) void hc_decode_fp8_up_weights_v100_kernel(
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    half* __restrict__ w_up_fp16, float* __restrict__ col_max_up) {
    const int tid = int(threadIdx.x); // 0..255
    const int tr  = tid >> 4;         // 0..15 (row within 16-row strip)
    const int cg  = tid & 15;         // 0..15 (16-column group)
    float cmax[16]{};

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
            auto* out = reinterpret_cast<uint4*>(w_up_fp16) + idx * 2;
            out[0]    = *reinterpret_cast<const uint4*>(h0);
            out[1]    = *reinterpret_cast<const uint4*>(h1);
        }

        auto upd = [&](int j, half2 p) {
            const float2 f = __half22float2(p);
            const float vx = (!isfinite(f.x) || sc_nf)
                                 ? CUDART_INF_F
                                 : fabsf(apply_fp8_row_scale_256(fabsf(f.x), sc));
            const float vy = (!isfinite(f.y) || sc_nf)
                                 ? CUDART_INF_F
                                 : fabsf(apply_fp8_row_scale_256(fabsf(f.y), sc));
            cmax[j]        = fmaxf(cmax[j], isfinite(vx) ? vx : CUDART_INF_F);
            cmax[j + 1]    = fmaxf(cmax[j + 1], isfinite(vy) ? vy : CUDART_INF_F);
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) upd(2 * i, h0[i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) upd(8 + 2 * i, h1[i]);
    }

    __shared__ float s_cmax[8][kRank];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        cmax[j] = fmaxf(cmax[j], __shfl_xor_sync(0xffffffffu, cmax[j], 16));
    }
    if ((tid & 16) == 0) {
        const int w  = tid >> 5;
        const int c0 = cg * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) s_cmax[w][c0 + j] = cmax[j];
    }
    __syncthreads();
    float col_v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) col_v = fmaxf(col_v, s_cmax[w][tid]);
    const unsigned bits = isfinite(col_v) ? (col_v > 0.0f ? __float_as_uint(col_v) : 0u)
                                          : 0x7f800000u;
    if (bits != 0u) atomicMax(reinterpret_cast<unsigned*>(col_max_up + tid), bits);
}

// Compute per-row L2 norm ||W_dn_fp16[r, :]||_2 (2^-8 units, +Inf on any FP8 NaN) once per prefill.
__global__ __launch_bounds__(256, 4) void hc_compute_dn_l2_v100_kernel(
    const std::uint8_t* __restrict__ dn_codes, float* __restrict__ w_dn_l2) {
    const int row  = int(blockIdx.x); // 0..255
    const int tid  = int(threadIdx.x);
    const auto* wr = reinterpret_cast<const uint4*>(dn_codes + std::int64_t(row) * kTotal);
    float sq       = 0.0f;
    unsigned nf    = 0u;
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const uint4 cw = __ldg(wr + step * 256 + tid);
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((((words[i] & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u) != 0u) nf = 1u;
            half2 h0, h1;
            fp8_u32_to_half2x2(words[i], h0, h1);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq));
            sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, d);
        nf |= __shfl_down_sync(0xffffffffu, nf, d);
    }
    __shared__ float s_sq[8];
    __shared__ unsigned s_nf[8];
    if ((tid & 31) == 0) {
        s_sq[tid >> 5] = sq;
        s_nf[tid >> 5] = nf;
    }
    __syncthreads();
    if (tid == 0) {
        float tot      = 0.0f;
        unsigned any_n = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_sq[w];
            any_n |= s_nf[w];
        }
        w_dn_l2[row] = (any_n != 0u || !isfinite(tot)) ? CUDART_INF_F : (sqrtf(tot) * 1.001f);
    }
}

// 1 CTA/token x 256 threads: optional Combine/Add + RMSNorm -> residual, inline w_inj dots -> j_out,
// and exact per-token power-of-2 scaled z_fp16 for cuBLAS down + collapse.
template <bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_prefill_prep_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ w_inj, half* __restrict__ z_fp16,
    float* __restrict__ z_inv_out, std::uint8_t* __restrict__ z_fb_out,
    float* __restrict__ z_err_l1_out, float* __restrict__ z_err_max_out,
    float* __restrict__ z_l2_out, float* __restrict__ stream_inv_out, float* __restrict__ j_out,
    int tok_offset) {
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    const int tok           = int(blockIdx.x);
    const int g_tok         = tok_offset + tok;
    const int tid           = int(threadIdx.x); // 0..255
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int elem          = tid * 8;

    __shared__ uint4 s_z[kStreams][256];
    __shared__ float smem[8][kStreams];
    __shared__ float s_inv[kStreams];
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
            float sq_s    = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sq_s         = fmaf(f.x, f.x, fmaf(f.y, f.y, sq_s));
            }
            const uint4 h_u4 = common::load_vec<uint4>(&h);
            s_z[s][tid]      = h_u4;
            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(o.residual) + row * kWidth +
                                      elem) = h_u4;
            const float v                   = common::warp_reduce_sum(sq_s);
            if (lane == 0) smem[warp][s] = v;
        }
        __syncthreads();
        if (tid < kStreams) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) total += smem[w][tid];
            const float inv = rsqrtf(total * (1.0f / float(kWidth)) + o.epsilon);
            s_inv[tid]      = inv;
            stream_inv_out[std::int64_t(tok) * kStreams + tid] = inv;
        }
        __syncthreads();
    }

    unsigned local_max    = 0u;
    unsigned local_min_nz = 0x7fffu;
    float dots[kStreams]{};
#pragma unroll 1
    for (int s = 0; s < kStreams; ++s) {
        uint4 cur;
        if constexpr (Combine) {
            const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth + elem));
            const auto gain = common::load_vec<common::Bf16x8Pack>(&gain_bits);
            const uint4 h_u4 = s_z[s][tid];
            const auto h    = common::load_vec<common::Bf16x8Pack>(&h_u4);
            const float inv = s_inv[s];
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
                dots[r] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[r]));
                dots[r] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[r]));
                dots[r] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[r]));
                dots[r] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[r]));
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
            const float v = common::warp_reduce_sum(dots[r]);
            if (lane == 0) smem[warp][r] = v;
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (tid < kStreams) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) total += smem[w][tid];
            j_out[std::int64_t(g_tok) * kStreams + tid] = 2.0f * common::sigmoid(total * 0.25f);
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
                                                       float inv, int g_tok, int s, int elem) {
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

// 1 CTA/token x 256 threads: scale down_f32 -> SiLU -> BF16 -> per-token power-of-2 scaled u_fp16.
template <bool FusedFallback>
__global__ __launch_bounds__(256, 4) void hc_gates_prefill_v100_kernel(
    const float* __restrict__ down_f32, const float* __restrict__ w_dn_l2,
    const float* __restrict__ col_max_up, const float* __restrict__ z_inv,
    const std::uint8_t* __restrict__ z_fb, const float* __restrict__ z_err_l1,
    const float* __restrict__ z_l2, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ stream_inv, const std::uint8_t* __restrict__ dn_codes,
    const __nv_bfloat16* __restrict__ dn_scales, __nv_bfloat16* __restrict__ out_u_bf16,
    half* __restrict__ out_u_fp16, float* __restrict__ u_inv_out, std::uint8_t* __restrict__ u_fb_out,
    float* __restrict__ u_err_l1_out, int tok_offset) {
    const int tok   = int(blockIdx.x);
    const int g_tok = tok_offset + tok;
    const int row   = int(threadIdx.x); // 0..255

    const __nv_bfloat16 dn_sc = dn_scales[row];
    const float zinv          = z_inv[tok];
    const float acc           = down_f32[std::int64_t(tok) * kRank + row] * zinv;
    const float z_el1         = z_err_l1[tok];
    const float z_l2v         = z_l2[tok] + z_el1;
    const float w_l2v         = w_dn_l2[row];
    const float zw_l2         = z_l2v * w_l2v;
    const float z_err_bound =
        ((z_l2v > 0.0f && w_l2v > 0.0f && zw_l2 == 0.0f) || !isfinite(zw_l2))
            ? CUDART_INF_F
            : (1.76f * z_el1 + (3.01f * 5.9604645e-8f) * zw_l2 +
               (1.01f * 5.9604645e-8f) * fabsf(acc));
    __nv_bfloat16 u_bf = __float2bfloat16_rn(0.0f);
    const float du_r   = (z_fb[tok] != 0u) ? CUDART_INF_F
                                           : hc_down_rank_du(acc, z_err_bound, dn_sc, u_bf);
    const float col_up = col_max_up[row];
    const float wdu_r  = (du_r == 0.0f) ? 0.0f : ((0.25f * col_up) * du_r);
    const bool nf_r    = !isfinite(du_r) || !isfinite(wdu_r);
    float du_w         = nf_r ? 0.0f : wdu_r;
    unsigned nf_w      = nf_r ? 1u : 0u;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        du_w += __shfl_down_sync(0xffffffffu, du_w, d);
        nf_w |= __shfl_down_sync(0xffffffffu, nf_w, d);
    }
    __shared__ float s_du[8];
    __shared__ unsigned s_nf[8];
    if ((row & 31) == 0) {
        s_du[row >> 5] = du_w;
        s_nf[row >> 5] = nf_w;
    }
    __syncthreads();
    float tot_wdu   = 0.0f;
    unsigned any_nf = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_wdu += s_du[w];
        any_nf |= s_nf[w];
    }
    // Exact aggregate 256-rank bound: |delta sigmoid(g_d)| <= sum_r 0.25 * col_max_up[r] * du_r.
    const bool tok_bad = (any_nf != 0u) || !isfinite(tot_wdu) || (tot_wdu > 0.001f);
    const bool row_fb  = nf_r || (tok_bad && wdu_r > 0.0f);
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
                        const float inv = stream_inv[std::int64_t(tok) * kStreams + s];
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
        u_bf             = common::bf16_rn(static_cast<float>(hc_silu_f64(x64)));
    }

    const unsigned u_bits = unsigned(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    }
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) wmax[row >> 5] = largest;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, wmax[w]);

    float u_scale        = 1.0f;
    float u_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float u_el1 = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[std::int64_t(tok) * kRank + row] = __float2half_rn(0.0f);
    } else {
        const float uf = __bfloat162float(u_bf);
        const half uh  = __float2half_rn(uf * u_scale);
        out_u_fp16[std::int64_t(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d);
    if ((row & 31) == 0) s_ul1[row >> 5] = u_el1;
    __syncthreads();
    float total_u_l1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_u_l1 += s_ul1[w];

    if (row == 0) {
        u_inv_out[tok]    = u_fb ? 0.0f : u_inv;
        u_fb_out[tok]     = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0f : total_u_l1;
    }
    if (__builtin_expect(u_fb || total_u_l1 > 0.0f, false)) {
        out_u_bf16[std::int64_t(tok) * kRank + row] = u_bf;
    }
}

// 2 tokens/CTA x 256 threads (8 contiguous features/thread = full 2048 width coalesced):
// reads cuBLAS FP32-out up_f32 + z_fp16 -> writes coalesced BF16 out_x.
template <bool FusedFallback>
__global__ __launch_bounds__(256, 2) void hc_collapse_prefill_v100_kernel(
    const float* __restrict__ up_f32, const half* __restrict__ z_fp16,
    const float* __restrict__ u_inv, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const float* __restrict__ z_inv,
    const std::uint8_t* __restrict__ z_fb, const float* __restrict__ z_err_max,
    const __nv_bfloat16* __restrict__ u_bf16, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ stream_inv, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, __nv_bfloat16* __restrict__ out_x, int n,
    int tok_offset) {
    const int f  = int(threadIdx.x) * 8; // 0..2040
    const int t0 = int(blockIdx.y) * 2;

#pragma unroll 1
    for (int dt = 0; dt < 2; ++dt) {
        const int tok = t0 + dt;
        if (tok >= n) break;
        const int g_tok        = tok_offset + tok;
        const bool fb_u        = u_fb[tok] != 0u;
        const bool fb_z        = z_fb[tok] != 0u;
        const float umul       = u_inv[tok];
        const float zmul       = z_inv[tok];
        const float u_err_base = 3.5f * u_err_l1[tok];
        const float z_err_tol  = 4.0f * z_err_max[tok];

        const auto recompute_feature = [&](int d, bool exact_u, bool exact_z) -> float {
            float sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r = s * kWidth + d;
                float dot     = 0.0f;
                if (exact_u) {
                    const auto* ub = u_bf16 + std::int64_t(tok) * kRank;
                    const auto* wr = up_codes + std::int64_t(w_r) * kRank;
                    for (int k = 0; k < kRank; k += 16) {
                        const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                        const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                        const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                        dot            = dot_fp8_bf16_k16(dot, w, u0, u1);
                    }
                    dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
                } else {
                    dot = apply_fp8_row_scale_256(up_f32[std::int64_t(tok) * kTotal + w_r] * umul,
                                                  up_scales[w_r]);
                }
                float zv;
                if (exact_z) {
                    if constexpr (FusedFallback) {
                        const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
                        const float hv         = __bfloat162float(residual[row * kWidth + d]);
                        const float gw         = __bfloat162float(norm_weight[w_r]);
                        const float inv        = stream_inv[std::int64_t(tok) * kStreams + s];
                        zv = __bfloat162float(common::bf16_rn(hv * inv * (1.0f + gw)));
                    } else {
                        zv = __bfloat162float(z_bf16[std::int64_t(g_tok) * kTotal + w_r]);
                    }
                } else {
                    zv = __half2float(z_fp16[std::int64_t(tok) * kTotal + w_r]) * zmul;
                }
                sum = fmaf(common::sigmoid(dot), zv, sum);
            }
            return sum;
        };

        if (__builtin_expect(!fb_u && !fb_z, true)) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const auto accum_stream = [&](int s) {
                const uint4 sc_u4      = __ldg(reinterpret_cast<const uint4*>(up_scales + s * kWidth + f));
                const std::int64_t off = std::int64_t(tok) * kTotal + s * kWidth + f;
                const float4 u0        = __ldg(reinterpret_cast<const float4*>(up_f32 + off));
                const float4 u1        = __ldg(reinterpret_cast<const float4*>(up_f32 + off + 4));
                const uint4 zr         = __ldg(reinterpret_cast<const uint4*>(z_fp16 + off));
                const auto pair = [&](unsigned sw, float ux, float uy, unsigned zw, float& a,
                                      float& b) {
                    const float2 zf = __half22float2(*reinterpret_cast<const half2*>(&zw));
                    const float gx  = apply_fp8_scale_bits_256(ux * umul, sw & 0xffffu);
                    const float gy  = apply_fp8_scale_bits_256(uy * umul, sw >> 16);
                    a               = fmaf(common::sigmoid(gx), zf.x * zmul, a);
                    b               = fmaf(common::sigmoid(gy), zf.y * zmul, b);
                };
                pair(sc_u4.x, u0.x, u0.y, zr.x, s0, s1);
                pair(sc_u4.y, u0.z, u0.w, zr.y, s2, s3);
                pair(sc_u4.z, u1.x, u1.y, zr.z, s4, s5);
                pair(sc_u4.w, u1.z, u1.w, zr.w, s6, s7);
            };
            accum_stream(0);
            accum_stream(1);
            accum_stream(2);
            accum_stream(3);

            if (__builtin_expect(u_err_base > 0.0f || z_err_tol > 0.0f, false)) {
                const float u_err_256 = u_err_base * 256.0f;
                const auto maybe_fix  = [&](int j, float& sv) {
                    float total_err = z_err_tol;
                    if (u_err_base > 0.0f) {
                        const int d = f + j;
                        for (int s = 0; s < kStreams; ++s) {
                            const int w_r = s * kWidth + d;
                            const float zv =
                                __half2float(z_fp16[std::int64_t(tok) * kTotal + w_r]) * zmul;
                            const float sf = fabsf(__bfloat162float(up_scales[w_r]));
                            total_err += 0.25f * fabsf(zv) * (u_err_256 * sf);
                        }
                    }
                    if (!isfinite(total_err) || total_err > 1e-5f * fabsf(sv)) {
                        sv = recompute_feature(f + j, u_err_base > 0.0f, z_err_tol > 0.0f);
                    }
                };
                maybe_fix(0, s0);
                maybe_fix(1, s1);
                maybe_fix(2, s2);
                maybe_fix(3, s3);
                maybe_fix(4, s4);
                maybe_fix(5, s5);
                maybe_fix(6, s6);
                maybe_fix(7, s7);
            }

            uint4 packed;
            auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            h2[0]    = common::bf16x2_rn(s0 * 0.25f, s1 * 0.25f);
            h2[1]    = common::bf16x2_rn(s2 * 0.25f, s3 * 0.25f);
            h2[2]    = common::bf16x2_rn(s4 * 0.25f, s5 * 0.25f);
            h2[3]    = common::bf16x2_rn(s6 * 0.25f, s7 * 0.25f);
            *reinterpret_cast<uint4*>(out_x + std::int64_t(g_tok) * kWidth + f) = packed;
        } else {
            // Rare adversarial fallback: compute one feature at a time to keep zero local stack.
            for (int j = 0; j < 8; ++j) {
                const float sum =
                    recompute_feature(f + j, fb_u || u_err_base > 0.0f, fb_z || z_err_tol > 0.0f);
                out_x[std::int64_t(g_tok) * kWidth + f + j] = common::bf16_rn(sum * 0.25f);
            }
        }
    }
}

struct V100Scratch {
    __nv_bfloat16* u;
    half* u_fp16;
    float* scales;
    std::uint8_t* fb;
    float* u_err_l1;
    float* partials;
    double* down_sum;
    float* down_abs_sum;
    float* z_err_l1;
    float* z_sq;
    float* col_max_up;
    float* w_dn_l2;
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
    s.u        = static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {kRank, n}, 256).data);
    s.u_fp16   = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
    s.scales   = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    s.fb       = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    s.u_err_l1 = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    if (n <= kDownFp64MaxM) {
        // 3 <= M <= 256: contiguous FP64 down_sum + FP32 down_abs_sum (56-76% below baseline).
        s.zero_bytes = std::size_t(kRank) * std::size_t(n) * (sizeof(double) + sizeof(float));
        void* block  = arena.alloc_bytes(s.zero_bytes, 256).data;
        s.down_sum   = static_cast<double*>(block);
        s.down_abs_sum =
            block ? reinterpret_cast<float*>(s.down_sum + std::size_t(kRank) * n) : nullptr;
    } else {
        // 257 <= M <= 1024: FP64 down_sum + z_err_l1 + z_sq + col_max_up (zeroed in 1 memset) +
        // w_dn_l2.
        const std::size_t sum_bytes = std::size_t(kRank) * std::size_t(n) * sizeof(double);
        s.zero_bytes = sum_bytes + (std::size_t(2) * std::size_t(n) + kRank) * sizeof(float);
        void* block  = arena.alloc_bytes(s.zero_bytes + std::size_t(kRank) * sizeof(float), 256).data;
        s.down_sum   = static_cast<double*>(block);
        auto* tail   = block ? reinterpret_cast<float*>(s.down_sum + std::size_t(kRank) * n) : nullptr;
        s.z_err_l1   = tail;
        s.z_sq       = tail ? (tail + n) : nullptr;
        s.col_max_up = tail ? (tail + 2 * n) : nullptr;
        s.w_dn_l2    = tail ? (tail + 2 * n + kRank) : nullptr;
    }
    return s;
}

struct V100PrefillWeights {
    half* w_up_fp16;
    float* w_dn_l2;
    float* col_max_up;
};

struct V100PrefillChunk {
    half* z_fp16;
    float* z_inv;
    std::uint8_t* z_fb;
    float* z_err_l1;
    float* z_err_max;
    float* z_l2;
    float* stream_inv;
    __nv_bfloat16* u_bf16;
    half* u_fp16;
    float* u_inv;
    std::uint8_t* u_fb;
    float* u_err_l1;
    float* down_f32;
    float* up_f32;
};

template <class Arena>
V100PrefillWeights allocate_prefill_weights(Arena& arena) {
    V100PrefillWeights w{};
    w.w_up_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(kTotal) * kRank * sizeof(half), 256).data);
    void* meta   = arena.alloc_bytes(std::size_t(2) * kRank * sizeof(float), 256).data;
    w.w_dn_l2    = static_cast<float*>(meta);
    w.col_max_up = meta ? (w.w_dn_l2 + kRank) : nullptr;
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
        c.stream_inv = static_cast<float*>(arena.alloc(DType::FP32, {kStreams, n}, 256).data);
    }
    c.u_bf16   = static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {kRank, n}, 256).data);
    c.u_fp16   = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
    c.u_inv    = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.u_fb     = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    c.u_err_l1 = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    // down_f32 = kRank * n floats << kTotal * n floats (up_f32), so both alias tail.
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
    for (int edge : {kFusedGemvMaxM, kFusedHmmaMaxM, 128, 256}) {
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
    CUDA_CHECK(cudaMemsetAsync(pw.col_max_up, 0, std::size_t(kRank) * sizeof(float), stream));
    hc_decode_fp8_up_weights_v100_kernel<true><<<64, 256, 0, stream>>>(up_codes, up_sc,
                                                                       pw.w_up_fp16, pw.col_max_up);
    CUDA_CHECK(cudaGetLastError());
    hc_compute_dn_l2_v100_kernel<<<kRank, 256, 0, stream>>>(dn_codes, pw.w_dn_l2);
    CUDA_CHECK(cudaGetLastError());

    for (int offset = 0; offset < total_m; offset += kPrefillChunk) {
        const int n      = std::min(kPrefillChunk, total_m - offset);
        auto chunk_scope = local.scope();
        const auto c     = allocate_prefill_chunk(local, n, Combine);

        if constexpr (Combine) {
            if (unit) {
                if (j_base)
                    hc_prefill_prep_v100_kernel<true, true, true><<<n, 256, 0, stream>>>(
                        o, nullptr, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, j_base, offset);
                else
                    hc_prefill_prep_v100_kernel<true, true, false><<<n, 256, 0, stream>>>(
                        o, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, nullptr, offset);
            } else {
                if (j_base)
                    hc_prefill_prep_v100_kernel<true, false, true><<<n, 256, 0, stream>>>(
                        o, nullptr, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, j_base, offset);
                else
                    hc_prefill_prep_v100_kernel<true, false, false><<<n, 256, 0, stream>>>(
                        o, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.z_l2, c.stream_inv, nullptr, offset);
            }
        } else {
            if (j_base)
                hc_prefill_prep_v100_kernel<false, false, true><<<n, 256, 0, stream>>>(
                    o, z_base, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max, c.z_l2,
                    nullptr, j_base, offset);
            else
                hc_prefill_prep_v100_kernel<false, false, false><<<n, 256, 0, stream>>>(
                    o, z_base, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max, c.z_l2,
                    nullptr, nullptr, offset);
        }
        CUDA_CHECK(cudaGetLastError());

        const dim3 dn_grid(kRank / 64, common::div_up(n, 64), 1);
        hc_down_prefill_v100_kernel<true><<<dn_grid, 256, 0, stream>>>(
            c.z_fp16, dn_codes, c.down_f32, nullptr, nullptr, n, 1);
        CUDA_CHECK(cudaGetLastError());

        hc_gates_prefill_v100_kernel<Combine><<<n, 256, 0, stream>>>(
            c.down_f32, pw.w_dn_l2, pw.col_max_up, c.z_inv, c.z_fb, c.z_err_l1, c.z_l2, z_base,
            res_ptr, wt_ptr, c.stream_inv, dn_codes, dn_sc, c.u_bf16, c.u_fp16, c.u_inv, c.u_fb,
            c.u_err_l1, offset);
        CUDA_CHECK(cudaGetLastError());

        hc_cublas_gemm_tn(pw.w_up_fp16, c.u_fp16, c.up_f32, CUDA_R_32F, kTotal, n, kRank, 1.0f,
                          stream);

        const dim3 col_grid(1u, static_cast<unsigned>(common::div_up(n, 2)));
        hc_collapse_prefill_v100_kernel<Combine><<<col_grid, 256, 0, stream>>>(
            c.up_f32, c.z_fp16, c.u_inv, c.u_fb, c.u_err_l1, c.z_inv, c.z_fb, c.z_err_max,
            c.u_bf16, z_base, res_ptr, wt_ptr, c.stream_inv, up_codes, up_sc, x_base, n, offset);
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
                                                             dn_codes, w_inj, s.partials, total_m,
                                                             stream);
        else
            launch_fused_gemv_down_typed<false, false, false>(empty_o, z_base, nullptr, nullptr,
                                                              dn_codes, nullptr, s.partials,
                                                              total_m, stream);
        launch_fused_gemv_up(s.partials, dn_sc, z_base, up_codes, up_sc, x_base, j_base, nullptr,
                             nullptr, total_m, stream);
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
                                                                 dn_codes, w_inj, s.partials, m,
                                                                 stream);
            else
                launch_fused_gemv_down_typed<false, false, false>(empty_o, z_in, nullptr, nullptr,
                                                                  dn_codes, nullptr, s.partials, m,
                                                                  stream);
            launch_fused_gemv_up(s.partials, dn_sc, z_in, up_codes, up_sc, x_out, j_out, nullptr,
                                 nullptr, m, stream);
            continue;
        }

        if (j_out) {
            hc_inject_v100_kernel<<<m, 256, 0, stream>>>(z_in, w_inj, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        }

        if (m <= kDownFp64MaxM) {
            const int splits = hc_down_fp64_2d_splits(m);
            if (splits > 1) CUDA_CHECK(cudaMemsetAsync(s.down_sum, 0, s.zero_bytes, stream));
            hc_down_fp64_2d_v100_kernel
                <<<dim3(kRank / 16, splits, common::div_up(m, 4)), 128, 0, stream>>>(
                    z_in, dn_codes, s.down_sum, s.down_abs_sum, m, splits);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
                s.down_sum, s.down_abs_sum, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc,
                up_sc, s.u, s.u_fp16, m);
            CUDA_CHECK(cudaGetLastError());
            if (m <= 8) {
                hc_up_hmma_small_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
                    s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            } else if (m <= kFusedHmmaMaxM) {
                hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                    s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            } else {
                hc_up_prefill_v100_kernel<<<dim3(kWidth / 32, common::div_up(m, 64)), 256, 0,
                                            stream>>>(
                    s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(cudaMemsetAsync(s.down_sum, 0, s.zero_bytes, stream));
            hc_decode_fp8_up_weights_v100_kernel<false><<<64, 256, 0, stream>>>(
                up_codes, up_sc, nullptr, s.col_max_up);
            CUDA_CHECK(cudaGetLastError());
            hc_compute_dn_l2_v100_kernel<<<kRank, 256, 0, stream>>>(dn_codes, s.w_dn_l2);
            CUDA_CHECK(cudaGetLastError());
            const int splits = m <= 128 ? 8 : 4;
            const dim3 grid(kRank / 64, common::div_up(m, 64), splits);
            hc_down_prefill_v100_kernel<false><<<grid, 256, 0, stream>>>(
                z_in, dn_codes, s.down_sum, s.z_err_l1, s.z_sq, m, splits);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_prefill_v100_kernel<<<m, kRank, 0, stream>>>(
                s.down_sum, s.w_dn_l2, s.col_max_up, s.z_err_l1, s.z_sq, z_in, s.scales, s.fb,
                s.u_err_l1, dn_codes, dn_sc, s.u, s.u_fp16, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_prefill_v100_kernel<<<dim3(kWidth / 32, common::div_up(m, 64)), 256, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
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

// ---------- Fused Reduce + Up + Mix (3 <= M <= 16): Zero-Barrier Half-Warp Setup + HMMA.884 ----------
// Prefetches up_codes from HBM2 before computing SiLU/scale/u_fp16 via 16-thread half-warp shuffles
// (1 half-warp per token, 0 extra __syncthreads()), eliminating the hc_down_reduce launch completely.
template <int Tiles>
__global__ __launch_bounds__(128, 4) void hc_up_hmma_fused_v100_kernel(
    const double* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ dn_codes,
    const __nv_bfloat16* __restrict__ dn_scales, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, const float* __restrict__ inj_partials,
    __nv_bfloat16* __restrict__ out_x, float* __restrict__ j_out, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2

    __shared__ uint4 u_s[kTileN][kRank / 8];    // 4 KB (Tiles=1) or 8 KB (Tiles=2)
    __shared__ uint4 u_bf_s[kTileN][kRank / 8]; // exact BF16 u for rare per-feature fallback
    union alignas(16) {
        half w_s[32 * kStride];   // 8,704 B
        float sm[4][kTileN * 32]; // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_err[kTileN];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0       = int(blockIdx.x) * 8;
    const int tok0        = int(blockIdx.y) * kTileN;
    const int local_count = min(kTileN, count - tok0);
    if (local_count <= 0) return;
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2;
    const int load_col = tid & 3;

    // Issue first HBM2 up_codes prefetch immediately so the half-warp u_fp16 prep hides under it.
    const int g_load_row = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row    = up_codes + std::int64_t(g_load_row) * kRank;
    uint4 cw0            = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1            = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    const int half_id        = tid >> 4; // 0..7 (1 half-warp per token)
    const int lane16         = tid & 15; // 0..15 (2 coalesced 8-elem stripes: k0=lane16, k1=lane16+16)
    const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    const int k0             = lane16;
    const int k1             = lane16 + 16;
    const int r0             = k0 * 8;
    const int r1             = k1 * 8;

    // Compute max |up_scale| across the 32 rows (4 streams x 8 features) owned by this CTA.
    const int up_s0 = lane16 >> 2;
    const int up_f0 = feat0 + (lane16 & 3);
    unsigned cta_up_max_bits =
        max(unsigned(__bfloat16_as_ushort(up_scales[up_s0 * kWidth + up_f0])) & 0x7fffu,
            unsigned(__bfloat16_as_ushort(up_scales[up_s0 * kWidth + up_f0 + 4])) & 0x7fffu);
#pragma unroll
    for (int d = 8; d > 0; d >>= 1)
        cta_up_max_bits = max(cta_up_max_bits, __shfl_xor_sync(half_mask, cta_up_max_bits, d, 16));
    const float cta_max_up_sc =
        cta_up_max_bits >= 0x7f80u ? CUDART_INF_F : __uint_as_float(cta_up_max_bits << 16);

    const uint4 sc_raw0 = __ldg(reinterpret_cast<const uint4*>(dn_scales + r0));
    const uint4 sc_raw1 = __ldg(reinterpret_cast<const uint4*>(dn_scales + r1));
    __align__(16) __nv_bfloat16 dsc_bf[16];
    *reinterpret_cast<uint4*>(&dsc_bf[0]) = sc_raw0;
    *reinterpret_cast<uint4*>(&dsc_bf[8]) = sc_raw1;

#pragma unroll
    for (int rep = 0; rep < Tiles; ++rep) {
        const int t = rep * 8 + half_id;
        if (t < local_count) {
            const int g_tok = tok0 + t;
            const auto* ds  = down_sum + std::int64_t(g_tok) * kRank;
            const auto* da  = down_abs_sum + std::int64_t(g_tok) * kRank;

            __align__(16) __nv_bfloat16 u_bf[16];
            unsigned straddle_bits  = 0u;
            unsigned nonfinite_bits = 0u;
            float lane_du           = 0.0f;
            const int chunk_base[4]{r0, r0 + 4, r1, r1 + 4};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const double2 dv0 = __ldg(reinterpret_cast<const double2*>(ds + chunk_base[c]));
                const double2 dv1 = __ldg(reinterpret_cast<const double2*>(ds + chunk_base[c] + 2));
                const float4 av   = __ldg(reinterpret_cast<const float4*>(da + chunk_base[c]));
                const double vc[4]{dv0.x, dv0.y, dv1.x, dv1.y};
                const float ac[4]{av.x, av.y, av.z, av.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i             = c * 4 + j;
                    const __nv_bfloat16 scb = dsc_bf[i];
                    const unsigned sc_bits  = unsigned(__bfloat16_as_ushort(scb)) & 0x7fffu;
                    const double sc64       = 64.0 * static_cast<double>(__bfloat162float(scb));
                    const double x64        = vc[j] * sc64;
                    const float x_f         = static_cast<float>(x64);
                    const float y_f         = common::silu(x_f);
                    const __nv_bfloat16 ub  = common::bf16_rn(y_f);
                    const double dx64 =
                        1.0e-12 * static_cast<double>(ac[j]) * fabs(sc64) + 1.0e-15 * fabs(x64);
                    const float dx_f =
                        1.001f * static_cast<float>(dx64) + (2.0f * 5.9604645e-8f) * fabsf(x_f);
                    const float dy_f =
                        fmaf(1.102f, dx_f, (6.0f * 1.1920929e-7f) * fabsf(y_f) + 2.0e-38f);
                    const float y_lo = y_f - dy_f;
                    const float y_hi = y_f + dy_f;
                    const bool fin_ok =
                        sc_bits < 0x7f80u && isfinite(vc[j]) && isfinite(ac[j]) && isfinite(x64) &&
                        isfinite(dx64) && isfinite(x_f) && isfinite(y_f) && isfinite(y_lo) &&
                        isfinite(y_hi) && !(dx_f == 0.0f && ac[j] > 0.0f && sc_bits != 0u);
                    if (__builtin_expect(fin_ok, true)) {
                        u_bf[i] = ub;
                        if (sc_bits != 0u && ac[j] > 0.0f) {
                            const __nv_bfloat16 ub_lo = common::bf16_rn(y_lo);
                            const __nv_bfloat16 ub_hi = common::bf16_rn(y_hi);
                            if (__builtin_expect(__bfloat16_as_ushort(ub_lo) !=
                                                     __bfloat16_as_ushort(ub_hi),
                                                 false)) {
                                const float du = fabsf(__bfloat162float(ub_hi) -
                                                       __bfloat162float(ub_lo));
                                if (du > 0.0f) {
                                    straddle_bits |= (1u << i);
                                    lane_du += du;
                                }
                            }
                        }
                    } else {
                        nonfinite_bits |= (1u << i);
                        u_bf[i] = __float2bfloat16_rn(0.0f);
                    }
                }
            }

            float tot_du    = lane_du;
            unsigned any_nf = nonfinite_bits != 0u ? 1u : 0u;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tot_du += __shfl_xor_sync(half_mask, tot_du, off, 16);
                any_nf |= __shfl_xor_sync(half_mask, any_nf, off, 16);
            }
            const bool need_cold =
                (any_nf != 0u) ||
                (tot_du > 0.0f &&
                 (!isfinite(cta_max_up_sc) || !isfinite(tot_du) ||
                  (112.0f * cta_max_up_sc) * tot_du > 0.001f));
            if (__builtin_expect(need_cold, false)) {
                auto* u_smem0          = reinterpret_cast<__nv_bfloat16*>(&u_s[t][hc_u_col(t, k0)]);
                auto* u_smem1          = reinterpret_cast<__nv_bfloat16*>(&u_s[t][hc_u_col(t, k1)]);
                const unsigned orig_bm = nonfinite_bits | straddle_bits;
                if (orig_bm != 0u) {
                    u_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                    u_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
                }
                // Stage 1 (zero HBM reads): refine straddling ranks using exact FP64 SiLU
                // endpoints on [x64 - dx64, x64 + dx64] and commit exact BF16 bin into u_smem.
                unsigned cand = straddle_bits;
                straddle_bits = 0u;
                float tight_du = 0.0f;
                while (cand != 0u) {
                    const int bi = __ffs(cand) - 1;
                    cand &= cand - 1u;
                    const int rr            = (bi < 8) ? (r0 + bi) : (r1 + bi - 8);
                    const double v          = __ldg(ds + rr);
                    const float ap          = __ldg(da + rr);
                    const __nv_bfloat16 scb = dn_scales[rr];
                    __nv_bfloat16 tmp_ub;
                    const float du = hc_down_rank_du_f64(v, ap, scb, tmp_ub);
                    if (!isfinite(du)) {
                        nonfinite_bits |= (1u << bi);
                    } else {
                        if (bi < 8)
                            u_smem0[bi] = tmp_ub;
                        else
                            u_smem1[bi - 8] = tmp_ub;
                        if (du > 0.0f) {
                            straddle_bits |= (1u << bi);
                            tight_du += du;
                        }
                    }
                }
                tot_du = tight_du;
                any_nf = nonfinite_bits != 0u ? 1u : 0u;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    tot_du += __shfl_xor_sync(half_mask, tot_du, off, 16);
                    any_nf |= __shfl_xor_sync(half_mask, any_nf, off, 16);
                }
                const bool run_f64 =
                    (any_nf != 0u) ||
                    (tot_du > 0.0f &&
                     (!isfinite(cta_max_up_sc) || !isfinite(tot_du) ||
                      (112.0f * cta_max_up_sc) * tot_du > 0.001f));
                if (run_f64) {
                    const unsigned bad_bits = nonfinite_bits | straddle_bits;
                    unsigned any_lane_mask  = __ballot_sync(half_mask, bad_bits != 0u) & half_mask;
                    const auto* zx          = z + std::int64_t(g_tok) * kTotal;
                    while (any_lane_mask != 0u) {
                        const int src_lane = __ffs(any_lane_mask) - 1;
                        any_lane_mask &= any_lane_mask - 1u;
                        const int src_lane16 = src_lane & 15;
                        unsigned src_bits    = __shfl_sync(half_mask, bad_bits, src_lane16, 16);
                        const int src_r0     = __shfl_sync(half_mask, r0, src_lane16, 16);
                        const int src_r1     = __shfl_sync(half_mask, r1, src_lane16, 16);
                        while (src_bits != 0u) {
                            const int bi = __ffs(src_bits) - 1;
                            src_bits &= src_bits - 1u;
                            const int fb_row = (bi < 8) ? (src_r0 + bi) : (src_r1 + bi - 8);
                            const auto* wr   = dn_codes + std::int64_t(fb_row) * kTotal;
                            const double sum =
                                hc_exact_dot_fp8_bf16_f64<16>(half_mask, lane16, wr, zx);
                            if (lane == src_lane) {
                                const double x64 =
                                    (sum * 64.0) *
                                    static_cast<double>(__bfloat162float(dn_scales[fb_row]));
                                const __nv_bfloat16 ub =
                                    common::bf16_rn(static_cast<float>(hc_silu_f64(x64)));
                                if (bi < 8)
                                    u_smem0[bi] = ub;
                                else
                                    u_smem1[bi - 8] = ub;
                            }
                        }
                    }
                }
                if (orig_bm != 0u) {
                    *reinterpret_cast<uint4*>(&u_bf[0]) = u_s[t][hc_u_col(t, k0)];
                    *reinterpret_cast<uint4*>(&u_bf[8]) = u_s[t][hc_u_col(t, k1)];
                }
            }
            unsigned largest = 0u;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                largest = max(largest, unsigned(__bfloat16_as_ushort(u_bf[i])) & 0x7fffu);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                largest = max(largest, __shfl_xor_sync(half_mask, largest, off, 16));

            float u_scale        = 1.0f;
            float u_inv          = 1.0f;
            unsigned min_exact_u = 0x0080u;
            bool u_fb            = false;
            if (largest >= 0x7f80u) {
                u_fb = true;
            } else if (largest != 0u) {
                const int exp_max = int(largest >> 7) - 127;
                const int shift   = min(120, max(-120, 14 - exp_max));
                u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
                u_inv             = inverse_pow2(u_scale);
                if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 ||
                    exp_max + shift < -10) {
                    u_fb = true;
                } else {
                    const int min_exp = -17 - shift + 127;
                    min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
                }
            }
            float u_el1 = 0.0f;
            if (u_fb) {
                u_bf_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                u_bf_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
                u_s[t][hc_u_col(t, k0)]    = uint4{};
                u_s[t][hc_u_col(t, k1)]    = uint4{};
            } else {
                uint4 out0, out1;
                auto* h0 = reinterpret_cast<half2*>(&out0);
                auto* h1 = reinterpret_cast<half2*>(&out1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f0x = __bfloat162float(u_bf[2 * j]);
                    const float f0y = __bfloat162float(u_bf[2 * j + 1]);
                    const half2 hv0 = __floats2half2_rn(f0x * u_scale, f0y * u_scale);
                    h0[j]           = hv0;
                    const unsigned b0x = unsigned(__bfloat16_as_ushort(u_bf[2 * j])) & 0x7fffu;
                    const unsigned b0y = unsigned(__bfloat16_as_ushort(u_bf[2 * j + 1])) & 0x7fffu;
                    if (__builtin_expect((b0x != 0u && b0x < min_exact_u) ||
                                             (b0y != 0u && b0y < min_exact_u),
                                         false)) {
                        const float2 hf = __half22float2(hv0);
                        u_el1 += fabsf(f0x - hf.x * u_inv) + fabsf(f0y - hf.y * u_inv);
                    }

                    const float f1x = __bfloat162float(u_bf[8 + 2 * j]);
                    const float f1y = __bfloat162float(u_bf[8 + 2 * j + 1]);
                    const half2 hv1 = __floats2half2_rn(f1x * u_scale, f1y * u_scale);
                    h1[j]           = hv1;
                    const unsigned b1x = unsigned(__bfloat16_as_ushort(u_bf[8 + 2 * j])) & 0x7fffu;
                    const unsigned b1y =
                        unsigned(__bfloat16_as_ushort(u_bf[8 + 2 * j + 1])) & 0x7fffu;
                    if (__builtin_expect((b1x != 0u && b1x < min_exact_u) ||
                                             (b1y != 0u && b1y < min_exact_u),
                                         false)) {
                        const float2 hf = __half22float2(hv1);
                        u_el1 += fabsf(f1x - hf.x * u_inv) + fabsf(f1y - hf.y * u_inv);
                    }
                }
                u_s[t][hc_u_col(t, k0)] = out0;
                u_s[t][hc_u_col(t, k1)] = out1;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                u_el1 += __shfl_xor_sync(half_mask, u_el1, off, 16);
            if (__builtin_expect(!u_fb && u_el1 > 0.0f, false)) {
                u_bf_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                u_bf_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
            }
            if (lane16 == 0) {
                s_inv[t]   = u_inv;
                s_u_err[t] = u_fb ? 0.0f : (3.5f * u_el1);
                s_fb[t]    = u_fb ? 1u : 0u;
            }
        } else {
            if (lane16 == 0) {
                s_inv[t]   = 0.0f;
                s_u_err[t] = 0.0f;
                s_fb[t]    = 0u;
            }
            u_s[t][hc_u_col(t, k0)] = uint4{};
            u_s[t][hc_u_col(t, k1)] = uint4{};
        }
    }

    if (blockIdx.x == 0 && inj_partials && tid < local_count * kStreams) {
        const int tok  = tok0 + (tid >> 2);
        const int r_id = tid & 3;
        const auto* pt = inj_partials + std::int64_t(tok) * kStreams * kStreams + r_id;
        const float v  = pt[0] + pt[kStreams] + pt[2 * kStreams] + pt[3 * kStreams];
        j_out[std::int64_t(tok) * kStreams + r_id] = 2.0f * common::sigmoid(v * 0.25f);
    }

    const int wr            = qp * 8 + r;
    const int phys_load_row = hc_w_row(load_row);
    const int phys_wr       = hc_w_row(wr);
    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    float c[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + phys_load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int u_vec0 = (kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok  = t * 8 + r;
                const uint4 av = u_s[tok][hc_u_col(tok, u_vec0 + s)];
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok    = t * 8 + tok_idx;
            smem.sm[warp][ltok * 32 + hc_pcol(ltok, qp * 8 + col_idx)] = c[t][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < local_count * 8; e += 128) {
        const int tok         = e >> 3;
        const int g_tok       = tok0 + tok;
        const int ff          = e & 7;
        const int d           = feat0 + ff;
        const bool tok_fb     = s_fb[tok] != 0u;
        const float u_err_256 = s_u_err[tok] * 256.0f;
        float sum             = 0.0f;
        float u_out_err       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(tok_fb, false)) {
                const auto* wr_p = up_codes + std::int64_t(w_r) * kRank;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
            } else {
                const int idx = tok * 32 + hc_pcol(tok, s * 8 + ff);
                const float raw =
                    (smem.sm[0][idx] + smem.sm[1][idx] + smem.sm[2][idx] + smem.sm[3][idx]) *
                    s_inv[tok];
                dot = apply_fp8_row_scale_256(raw, up_scales[w_r]);
            }
            const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0f, false)) {
                u_out_err +=
                    0.25f * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(up_scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0f &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5f * fabsf(sum)),
                             false)) {
            sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* wr_p = up_codes + std::int64_t(w_r) * kRank;
                float dot        = 0.0f;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, up_scales[w_r]);
                const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[std::int64_t(g_tok) * kWidth + d] = common::bf16_rn(sum * 0.25f);
    }
}

struct FusedHmmaScratch {
    __nv_bfloat16* z_norm;
    double* down_sum;
    float* down_abs_sum;
    float* inj_partials;
    __nv_bfloat16* u;
    half* u_fp16;
    float* scales;
    std::uint8_t* fb;
    float* u_err_l1;
};

template <class Arena>
FusedHmmaScratch allocate_fused_hmma(Arena& arena, int m, bool inject) {
    FusedHmmaScratch s{};
    // Reading L2-resident z_norm directly in hc_down_fp64 eliminates z_fp16 (16 KiB/tok),
    // keeping fused HC decode workspace ~39-42% below baseline with exact FP64 down accumulation.
    s.z_norm = static_cast<__nv_bfloat16*>(
        arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data);
    s.down_sum = static_cast<double*>(
        arena.alloc_bytes(std::size_t(kRank) * std::size_t(m) * sizeof(double), 256).data);
    s.down_abs_sum = static_cast<float*>(arena.alloc(DType::FP32, {kRank, m}, 256).data);
    if (inject) {
        s.inj_partials =
            static_cast<float*>(arena.alloc(DType::FP32, {kStreams, kStreams, m}, 256).data);
    }
    if (m > 8) {
        s.u        = static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {kRank, m}, 256).data);
        s.u_fp16   = static_cast<half*>(arena.alloc(DType::FP16, {kRank, m}, 256).data);
        s.scales   = static_cast<float*>(arena.alloc(DType::FP32, {m}, 256).data);
        s.fb       = static_cast<std::uint8_t*>(arena.alloc(DType::U8, {m}, 256).data);
        s.u_err_l1 = static_cast<float*>(arena.alloc(DType::FP32, {m}, 256).data);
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
                                                               dn_codes, w_inj, partials, m, stream);
            else
                launch_fused_gemv_down_typed<true, true, false>(o, nullptr, residual_dst, z_norm,
                                                                dn_codes, nullptr, partials, m,
                                                                stream);
        } else {
            if (j_out)
                launch_fused_gemv_down_typed<true, false, true>(o, nullptr, residual_dst, z_norm,
                                                                dn_codes, w_inj, partials, m,
                                                                stream);
            else
                launch_fused_gemv_down_typed<true, false, false>(o, nullptr, residual_dst, z_norm,
                                                                 dn_codes, nullptr, partials, m,
                                                                 stream);
        }
        launch_fused_gemv_up(partials, dn_sc, z_norm, up_codes, up_sc,
                             static_cast<__nv_bfloat16*>(x.data), j_out, staged, residual_out, m,
                             stream);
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
                    o, s.z_norm, s.down_sum, s.down_abs_sum, w_inj, s.inj_partials);
            else
                hc_combine_norm_inject_v100_kernel<true, false><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, nullptr, nullptr);
        } else {
            if (j_out)
                hc_combine_norm_inject_v100_kernel<false, true><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, w_inj, s.inj_partials);
            else
                hc_combine_norm_inject_v100_kernel<false, false><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.down_sum, s.down_abs_sum, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        const int splits = hc_down_fp64_2d_splits(m);
        hc_down_fp64_2d_v100_kernel
            <<<dim3(kRank / 16, splits, common::div_up(m, 4)), 128, 0, stream>>>(
                s.z_norm, dn_codes, s.down_sum, s.down_abs_sum, m, splits);
        CUDA_CHECK(cudaGetLastError());
        if (m <= 8) {
            hc_up_hmma_fused_v100_kernel<1><<<dim3(kWidth / 8, 1), 128, 0, stream>>>(
                s.down_sum, s.down_abs_sum, s.z_norm, dn_codes, dn_sc, up_codes, up_sc,
                s.inj_partials, x_out, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
                s.down_sum, s.down_abs_sum, s.z_norm, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc,
                up_sc, s.u, s.u_fp16, m, s.inj_partials, j_out);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, s.z_norm, up_codes, up_sc, x_out, m);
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
