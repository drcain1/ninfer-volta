#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::v100::residual::hc {

inline constexpr int kStreams = kHcStreams;

struct HcCombineArgs {
    const __nv_bfloat16* input  = nullptr;
    const __nv_bfloat16* block  = nullptr;
    const float* injection      = nullptr;
    const __nv_bfloat16* weight = nullptr;
    __nv_bfloat16* residual     = nullptr;
    float epsilon               = 1e-6F;
};

inline const __nv_bfloat16* bf16_weight_ptr(const Weight& w) noexcept {
    return static_cast<const __nv_bfloat16*>(w.qdata ? w.qdata : w.payload);
}

inline const std::uint8_t* fp8_codes_ptr(const Weight& w) noexcept {
    return static_cast<const std::uint8_t*>(w.qdata);
}

inline const __nv_bfloat16* fp8_scales_ptr(const Weight& w) noexcept {
    return static_cast<const __nv_bfloat16*>(w.scales);
}

inline bool is_bf16_contig_weight(const Weight& w) noexcept {
    return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous &&
           (w.qdata != nullptr || w.payload != nullptr);
}

inline bool is_fp8_row_weight(const Weight& w) noexcept {
    return w.qtype == QType::FP8_E4M3FN_ROW_BF16 && w.layout == QuantLayout::RowScale &&
           w.scale_dtype == DType::BF16 && w.qdata != nullptr && w.scales != nullptr &&
           w.prepared.storage_tag == 0U;
}

#if defined(__CUDACC__)

__device__ __forceinline__ __nv_bfloat16 hc_bf16_rn(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ __nv_bfloat162 hc_bf16x2_rn(float lo, float hi) {
    const std::uint32_t bits = common::pack_bf16x2(lo, hi);
    return common::load_vec<__nv_bfloat162>(&bits);
}

__device__ __forceinline__ __nv_bfloat162 hc_normalize_pair(__nv_bfloat162 value,
                                                            __nv_bfloat162 gain, float inverse) {
    const float2 x = __bfloat1622float2(value);
    const float2 w = __bfloat1622float2(gain);
    return hc_bf16x2_rn(x.x * inverse * (1.0F + w.x), x.y * inverse * (1.0F + w.y));
}

template <bool Unit>
__device__ __forceinline__ __nv_bfloat162 hc_update_pair(__nv_bfloat162 res, __nv_bfloat162 blk,
                                                         float coeff) {
    const float2 r = __bfloat1622float2(res);
    const float2 b = __bfloat1622float2(blk);
    if constexpr (Unit) {
        return hc_bf16x2_rn(__fadd_rn(r.x, b.x), __fadd_rn(r.y, b.y));
    } else {
        return hc_bf16x2_rn(__fmaf_rn(coeff, b.x, r.x), __fmaf_rn(coeff, b.y, r.y));
    }
}

// SWAR E4M3FN quad decode -> two half2 values scaled by 2^-8 (exact for all E4M3FN codes
// including subnormals and 0x7f/0xff NaNs; restore 2^8 once in FP32 epilogue).
__device__ __forceinline__ void fp8_u32_to_half2x2(unsigned word, half2& h0, half2& h1) {
    const unsigned p0       = __byte_perm(word, word, 0x0110);
    const unsigned p1       = __byte_perm(word, word, 0x2332);
    unsigned v0             = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    unsigned v1             = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    const unsigned nan_mask = ((word & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
    if (__builtin_expect(nan_mask != 0u, false)) {
        if (nan_mask & 0x00000080u) { v0 |= 0x00007fffu; }
        if (nan_mask & 0x00008000u) { v0 |= 0x7fff0000u; }
        if (nan_mask & 0x00800000u) { v1 |= 0x00007fffu; }
        if (nan_mask & 0x80000000u) { v1 |= 0x7fff0000u; }
    }
    h0 = *reinterpret_cast<const half2*>(&v0);
    h1 = *reinterpret_cast<const half2*>(&v1);
}

// Multiply an FP8-decoded (2^-8 scaled) dot by row_scale * 256 without overflowing row_scale >= 2^120.
__device__ __forceinline__ float apply_fp8_row_scale_256(float dot, __nv_bfloat16 row_scale) {
    const unsigned bits = static_cast<unsigned>(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    const float sc      = __bfloat162float(row_scale);
    if (__builtin_expect(bits < 0x7b80u, true)) { return dot * (sc * 256.0F); }
    return (dot * 256.0F) * sc;
}

// Multiply an FP8-decoded (2^-8 scaled) dot by 0.25 * row_scale * 256 = row_scale * 64.
__device__ __forceinline__ float apply_fp8_row_scale_64(float dot, __nv_bfloat16 row_scale) {
    const unsigned bits = static_cast<unsigned>(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    const float sc      = __bfloat162float(row_scale);
    if (__builtin_expect(bits < 0x7c80u, true)) { return dot * (sc * 64.0F); }
    return (dot * 64.0F) * sc;
}

__device__ __forceinline__ float apply_fp8_scale_bits_256(float dot, unsigned bf16_bits) {
    const float sc = __uint_as_float(bf16_bits << 16);
    if (__builtin_expect((bf16_bits & 0x7fffu) < 0x7b80u, true)) { return dot * (sc * 256.0F); }
    return (dot * 256.0F) * sc;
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

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::v100::residual::hc
