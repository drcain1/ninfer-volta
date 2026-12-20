#pragma once
#include "ops/common/numeric/convert.cuh"
#include <cuda_bf16.h>

namespace ninfer::ops::detail::hc {
__device__ __forceinline__ float norm_f64_to_f32_ro(double v) {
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

__device__ __forceinline__ bool norm_inv_need_f64(double inv_d) {
    // Force FP64 affine whenever inv_d rounds to an FP32 subnormal, zero, overflow, or NaN
    // (subnormal FP32 inv_f loses >0.5 ULP precision even when y and r are normal).
    const double a = fabs(inv_d);
    return !(a >= 0x1p-126 && a < 0x1p+127);
}

__device__ __forceinline__ bool norm_need_f64(float x, float y, float r) {
    // When inv_d is normal FP32, (x * float(inv_d)) * (1.f + w) differs from FP64 by <= 2.5 FP32
    // ULPs on normal outputs, so +/-4 ULPs around every BF16 midpoint (low16 == 0x8000) is provably
    // sufficient while firing 28x less often than +/-128 ULPs (<0.9% warp rate vs 22%).
    const unsigned bits = __float_as_uint(r);
    const unsigned mag  = bits & 0x7fffffffu;
    const unsigned ymag = __float_as_uint(y) & 0x7fffffffu;
    return mag >= 0x7f7e0000u || (x != 0.0f && (mag < 0x00800000u || ymag < 0x00800000u)) ||
           (((bits - 0x7ffcu) & 0xffffu) <= 0x8u);
}

__device__ __forceinline__ __nv_bfloat16 normalize_scalar(__nv_bfloat16 value, __nv_bfloat16 gain,
                                                          double inv_d) {
    const float x     = __bfloat162float(value);
    const float w     = __bfloat162float(gain);
    const float inv_f = static_cast<float>(inv_d);
    const float y     = x * inv_f;
    const float r     = y * (1.F + w);
    if (__builtin_expect(norm_inv_need_f64(inv_d) || norm_need_f64(x, y, r), false)) {
        const double rd = (static_cast<double>(x) * inv_d) * (1.0 + static_cast<double>(w));
        return common::bf16_rn(norm_f64_to_f32_ro(rd));
    }
    return common::bf16_rn(r);
}

__device__ __forceinline__ __nv_bfloat162 normalize_pair(__nv_bfloat162 value, __nv_bfloat162 gain,
                                                         double inv_d) {
    const auto x      = __bfloat1622float2(value);
    const auto w      = __bfloat1622float2(gain);
    const float inv_f = static_cast<float>(inv_d);
    const float y0    = x.x * inv_f;
    const float y1    = x.y * inv_f;
    const float r0    = y0 * (1.F + w.x);
    const float r1    = y1 * (1.F + w.y);
    if (__builtin_expect(
            norm_inv_need_f64(inv_d) || norm_need_f64(x.x, y0, r0) || norm_need_f64(x.y, y1, r1),
            false)) {
        const double d0 = (static_cast<double>(x.x) * inv_d) * (1.0 + static_cast<double>(w.x));
        const double d1 = (static_cast<double>(x.y) * inv_d) * (1.0 + static_cast<double>(w.y));
        return common::bf16x2_rn(norm_f64_to_f32_ro(d0), norm_f64_to_f32_ro(d1));
    }
    return common::bf16x2_rn(r0, r1);
}

__device__ __forceinline__ __nv_bfloat162 normalize_pair(__nv_bfloat162 value, __nv_bfloat162 gain,
                                                         float inverse) {
    return normalize_pair(value, gain, static_cast<double>(inverse));
}
} // namespace ninfer::ops::detail::hc
