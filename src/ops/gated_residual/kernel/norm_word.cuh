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

__device__ __forceinline__ __nv_bfloat16 normalize_scalar(__nv_bfloat16 value, __nv_bfloat16 gain,
                                                          float inverse) {
    const float x = __bfloat162float(value);
    const float w = __bfloat162float(gain);
    const float y = x * inverse;
    const float r = y * (1.F + w);
    if (__builtin_expect((x != 0.0f && fabsf(y) < 1.18e-38f) || fabsf(r) >= 3.38e38f, false)) {
        const double rd =
            (static_cast<double>(x) * static_cast<double>(inverse)) * (1.0 + static_cast<double>(w));
        return common::bf16_rn(norm_f64_to_f32_ro(rd));
    }
    return common::bf16_rn(r);
}

__device__ __forceinline__ __nv_bfloat162 normalize_pair(__nv_bfloat162 value, __nv_bfloat162 gain,
                                                         float inverse) {
    const auto x   = __bfloat1622float2(value);
    const auto w   = __bfloat1622float2(gain);
    const float y0 = x.x * inverse;
    const float y1 = x.y * inverse;
    const float r0 = y0 * (1.F + w.x);
    const float r1 = y1 * (1.F + w.y);
    if (__builtin_expect((x.x != 0.0f && fabsf(y0) < 1.18e-38f) ||
                             (x.y != 0.0f && fabsf(y1) < 1.18e-38f) || fabsf(r0) >= 3.38e38f ||
                             fabsf(r1) >= 3.38e38f,
                         false)) {
        const double inv_d = static_cast<double>(inverse);
        const double d0 = (static_cast<double>(x.x) * inv_d) * (1.0 + static_cast<double>(w.x));
        const double d1 = (static_cast<double>(x.y) * inv_d) * (1.0 + static_cast<double>(w.y));
        return common::bf16x2_rn(norm_f64_to_f32_ro(d0), norm_f64_to_f32_ro(d1));
    }
    return common::bf16x2_rn(r0, r1);
}
} // namespace ninfer::ops::detail::hc
