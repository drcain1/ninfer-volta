#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::v100 {

// Native Volta FP16 Tensor Core HMMA.884 (row.col, FP32 accumulation).
__device__ __forceinline__ void volta_qpn_mma(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                              unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Bijective zero-SMEM column permutation for Volta QPN 32-column FP32 partial buffers.
__device__ __forceinline__ int volta_qpn_partial_col(int token, int col) {
    return col ^ (token & 5) ^ ((token & 1) << 4);
}

// Exact branchless E4M3FN quad decode -> two half2 values scaled by 2^-8.
// Exact for every finite E4M3FN value (including all subnormals and +/-0); restore via * 256.0f.
__device__ __forceinline__ void decode_fp8_quad_scaled(unsigned word, half2& lo, half2& hi) {
    const unsigned p0 = __byte_perm(word, word, 0x0110);
    const unsigned p1 = __byte_perm(word, word, 0x2332);
    const unsigned v0 = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    const unsigned v1 = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    lo                = *reinterpret_cast<const half2*>(&v0);
    hi                = *reinterpret_cast<const half2*>(&v1);
}

// Exact IEEE-754 float decode of a 4-bit signed nibble in [-8, 7] via bit-insertion.
// Pass `shifted` such that the nibble (after XOR with 0x8) occupies bits [22:19].
__device__ __forceinline__ float q4_nibble_f32(unsigned shifted) {
    return __uint_as_float((shifted & 0x00780000u) | 0x41800000u) - 24.0f;
}

// Decode a single E2M1 nibble [0..15] to FP32 without lookup tables or branches.
__device__ __forceinline__ float decode_e2m1_nibble_f32(unsigned nib) {
    const unsigned mag  = nib & 7u;
    const unsigned bits = (mag < 2u)
                              ? (mag * 0x3f000000u)
                              : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(((nib & 8u) << 28) | bits);
}

// Decode two packed E2M1 nibbles in one byte to float2 (lo nibble, hi nibble).
__device__ __forceinline__ float2 decode_e2m1_byte_f32x2(std::uint8_t byte) {
    return make_float2(decode_e2m1_nibble_f32(byte & 0x0fu),
                       decode_e2m1_nibble_f32(byte >> 4));
}

// Exact E4M3FN byte -> FP32 (handles subnormals, normals, NaN).
__device__ __forceinline__ float decode_e4m3_f32(std::uint8_t code) {
    const unsigned mag  = code & 127u;
    const unsigned sign = static_cast<unsigned>(code & 128u) << 24;
    if (mag == 127u) { return __uint_as_float(sign | 0x7fc00000u); }
    if (mag < 8u) {
        const float v = static_cast<float>(mag) * 0x1p-9f;
        return __uint_as_float(sign | __float_as_uint(v));
    }
    return __uint_as_float(sign | ((mag + 960u) << 20));
}

__device__ __forceinline__ float unscale_pow2(float v, int s) {
    if (__builtin_expect(s >= -126 && s <= 127, true)) {
        return v * __uint_as_float(static_cast<unsigned>(s + 127) << 23);
    }
    const int s0 = s >> 1;
    const int s1 = s - s0;
    return (v * __uint_as_float(static_cast<unsigned>(s0 + 127) << 23)) *
           __uint_as_float(static_cast<unsigned>(s1 + 127) << 23);
}

__device__ __forceinline__ void update_bf16_extrema_u4(uint4 raw, unsigned& max_u,
                                                       unsigned& min_nz) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffu;
        const unsigned hi = (words[j] >> 16) & 0x7fffu;
        max_u             = max(max_u, max(lo, hi));
        min_nz            = min(min_nz, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
    }
}

__device__ __forceinline__ void compute_exact_bf16_row_shift(unsigned bmax, unsigned bmin,
                                                             int& shift, unsigned& fb) {
    if (bmax >= 0x7f80u) {
        shift = 0;
        fb    = 1u;
    } else if (bmax == 0u) {
        shift = 0;
        fb    = 0u;
    } else {
        const int exp_max = (bmax >= 0x0080u) ? (static_cast<int>(bmax >> 7) - 127) : -127;
        const int sh      = max(-120, min(120, 14 - exp_max));
        // Normal BF16 LSB is 2^(e_b - 134) -> exact in FP16 iff e_b + sh >= 110.
        // Subnormal BF16 LSB is >= 2^-133 -> exact in FP16 iff sh >= 109.
        const bool exact = (bmin >= 0x0080u) ? (static_cast<int>(bmin >> 7) + sh >= 110)
                                             : (sh >= 109);
        shift = exact ? sh : 0;
        fb    = exact ? 0u : 1u;
    }
}

__device__ __forceinline__ uint4 scale_bf16_u4_to_fp16(uint4 raw, float scale) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = common::bf16x2_bits_to_float2(words[j]);
        h[j]           = __floats2half2_rn(f.x * scale, f.y * scale);
    }
    return *reinterpret_cast<const uint4*>(h);
}

// Warp-level register bitonic sort descending on uint64_t keys.
__device__ __forceinline__ std::uint64_t warp_bitonic_sort_desc_u64(std::uint64_t key, int lane) {
#pragma unroll
    for (int span = 2; span <= 32; span <<= 1) {
#pragma unroll
        for (int stride = span >> 1; stride; stride >>= 1) {
            const auto peer = __shfl_xor_sync(0xffffffffu, key, stride);
            const bool high = ((lane & span) == 0) == ((lane & stride) == 0);
            key             = high ? max(key, peer) : min(key, peer);
        }
    }
    return key;
}

__device__ __forceinline__ std::uint64_t warp_bitonic_merge_desc_u64(std::uint64_t key, int lane) {
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        const auto peer = __shfl_xor_sync(0xffffffffu, key, stride);
        key             = (lane & stride) ? min(key, peer) : max(key, peer);
    }
    return key;
}

} // namespace ninfer::ops::v100
