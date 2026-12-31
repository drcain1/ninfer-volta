#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {

__device__ __forceinline__ void hmma_row_col(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                             unsigned b1) {
    v100::volta_qpn_mma(d, a0, a1, b0, b1);
}

__device__ __forceinline__ void hmma_row_row(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                             unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint4 lds128(std::uint32_t addr) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "r"(addr)
                 : "memory");
    return r;
}

__device__ __forceinline__ uint2 lds64(std::uint32_t addr) {
    uint2 r;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr) : "memory");
    return r;
}

__device__ __forceinline__ void sts128(std::uint32_t addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

// Quadpair row-wise max/sum across lanes {0,2,4,6,8,10,12,14} (XOR masks 2, 4, 8).
__device__ __forceinline__ float qp_row_max3(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
}

__device__ __forceinline__ float qp_row_sum3(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v + __shfl_xor_sync(0xffffffffu, v, 8);
}

__device__ __forceinline__ int warp_reduce_or_s32(int x, unsigned mask = 0xffffffffu) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x |= __shfl_xor_sync(mask, x, offset);
    }
    return x;
}

__device__ __forceinline__ int warp_reduce_max_s32(int x, unsigned mask = 0xffffffffu) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x = max(x, __shfl_xor_sync(mask, x, offset));
    }
    return x;
}

// Exact per-row power-of-two scaling mapping arbitrary finite BF16/FP32 magnitudes safely
// into normal FP16 [16384, 32768) with zero mantissa rounding before HMMA.884.
struct Pow2Scale {
    float scale;
    float inv;
};

__device__ __forceinline__ Pow2Scale make_pow2_scale(float max_abs) {
    if (max_abs == 0.0f) { return {1.0f, 0.0f}; }
    if (!isfinite(max_abs)) { return {1.0f, 1.0f}; }
    const unsigned u = __float_as_uint(max_abs);
    if (u < 0x00800000u) { return {0x1p120f, 0x1p-120f}; }
    const int exp   = static_cast<int>(u >> 23) - 127;
    const int shift = min(120, max(-120, 14 - exp));
    return {__uint_as_float(static_cast<unsigned>(shift + 127) << 23),
            __uint_as_float(static_cast<unsigned>(127 - shift) << 23)};
}

// Exact branchless FP32 -> E2M1 RN-even nibble encoder (zero FP64, zero stack/local spills).
// Levels: 0(0.0), 1(0.5), 2(1.0), 3(1.5), 4(2.0), 5(3.0), 6(4.0), 7(6.0).
// Midpoints tie-to-even: 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6.
__device__ __forceinline__ unsigned encode_fp4_e2m1_rn(float x) {
    const unsigned bits = __float_as_uint(x);
    const unsigned sign = (bits >> 28) & 8u;
    const float ax      = fabsf(x);
    const unsigned mag = static_cast<unsigned>(ax > 0.25f) + static_cast<unsigned>(ax >= 0.75f) +
                         static_cast<unsigned>(ax > 1.25f) + static_cast<unsigned>(ax >= 1.75f) +
                         static_cast<unsigned>(ax > 2.5f) + static_cast<unsigned>(ax >= 3.5f) +
                         static_cast<unsigned>(ax > 5.0f);
    return sign | mag;
}

__device__ __forceinline__ std::uint8_t encode_fp4_e2m1x2_rn(float lo, float hi) {
    return static_cast<std::uint8_t>(encode_fp4_e2m1_rn(lo) | (encode_fp4_e2m1_rn(hi) << 4));
}

// Branchless FP8 E4M3 quad -> 2x FP16 pairs scaled by 2^-8 (4 ALU insts/half2).
__device__ __forceinline__ void fp8_u32_to_half2_u32(unsigned word, unsigned& h0, unsigned& h1) {
    const unsigned b01 = __byte_perm(word, 0u, 0x1404);
    const unsigned b23 = __byte_perm(word, 0u, 0x3424);
    h0                 = (b01 & 0x80008000u) | ((b01 & 0x7f007f00u) >> 1);
    h1                 = (b23 & 0x80008000u) | ((b23 & 0x7f007f00u) >> 1);
}

__device__ __forceinline__ void fp8_u32_to_half2_u32_nan(unsigned word, unsigned& h0,
                                                         unsigned& h1) {
    fp8_u32_to_half2_u32(word, h0, h1);
    const unsigned n0 = (((h0 & 0x00007fffu) == 0x00003f80u) ? 0x00007e00u : 0u) |
                        (((h0 & 0x7fff0000u) == 0x3f800000u) ? 0x7e000000u : 0u);
    const unsigned n1 = (((h1 & 0x00007fffu) == 0x00003f80u) ? 0x00007e00u : 0u) |
                        (((h1 & 0x7fff0000u) == 0x3f800000u) ? 0x7e000000u : 0u);
    h0 |= n0;
    h1 |= n1;
}

// Fast Volta INT8x16 + FP16 scale -> 16 FP16 values in registers (lo, hi).
__device__ __forceinline__ void dequant_int8_16_f16(uint4 codes, __half scale, uint4& lo,
                                                    uint4& hi) {
    const __half2 bias  = __half2half2(__ushort_as_half(0x6480u));
    const __half2 s2    = __half2half2(scale);
    const unsigned w[4] = {codes.x ^ 0x80808080u, codes.y ^ 0x80808080u, codes.z ^ 0x80808080u,
                           codes.w ^ 0x80808080u};
    unsigned out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned p0 = __byte_perm(w[i], 0x64646464u, 0x4140);
        const unsigned p1 = __byte_perm(w[i], 0x64646464u, 0x4342);
        const __half2 h0  = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p0), bias), s2);
        const __half2 h1  = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p1), bias), s2);
        out[2 * i]        = *reinterpret_cast<const unsigned*>(&h0);
        out[2 * i + 1]    = *reinterpret_cast<const unsigned*>(&h1);
    }
    lo = make_uint4(out[0], out[1], out[2], out[3]);
    hi = make_uint4(out[4], out[5], out[6], out[7]);
}

// Fast Volta FP8 E4M3FNx16 + UE8M0 scale -> 16 FP16 values in registers (lo, hi).
__device__ __forceinline__ void dequant_fp8_16_f16(uint4 raw, std::uint8_t scale, uint4& lo,
                                                   uint4& hi) {
    const unsigned ws[4]{raw.x, raw.y, raw.z, raw.w};
    unsigned h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        fp8_u32_to_half2_u32(ws[i], h[2 * i], h[2 * i + 1]);
    }
    if (scale >= 105 && scale <= 134) {
        const __half s   = __ushort_as_half(static_cast<unsigned short>((int(scale) - 104) << 10));
        const __half2 s2 = __halves2half2(s, s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), s2);
            h[i]            = *reinterpret_cast<const unsigned*>(&v);
        }
    } else {
        const __half s256 = __ushort_as_half(0x5c00u);
        const __half2 m0  = __halves2half2(s256, s256);
        const int primary = min(142, max(113, int(scale)));
        const __half f1   = __ushort_as_half(static_cast<unsigned short>((primary - 112) << 10));
        const __half2 m1  = __halves2half2(f1, f1);
        const bool extra  = int(scale) != primary;
        const int res     = min(15, max(-24, int(scale) - primary));
        const __half f2   = __float2half_rn(__uint_as_float(static_cast<unsigned>(res + 127) << 23));
        const __half2 m2  = __halves2half2(f2, f2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), m0);
            v         = __hmul2(v, m1);
            if (extra) { v = __hmul2(v, m2); }
            h[i] = *reinterpret_cast<const unsigned*>(&v);
        }
    }
    lo = make_uint4(h[0], h[1], h[2], h[3]);
    hi = make_uint4(h[4], h[5], h[6], h[7]);
}

// Fast branchless NVFP4 E2M1x16 (uint2 = 8 bytes) + E4M3FN scale -> 16 FP16 values in registers.
__device__ __forceinline__ void dequant_nvfp4_16_f16(uint2 packed, std::uint8_t scale_code,
                                                     uint4& lo, uint4& hi) {
    const float sc      = v100::decode_e4m3_f32(scale_code);
    const unsigned w[2] = {packed.x, packed.y};
    unsigned h[8];
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const std::uint8_t byte = static_cast<std::uint8_t>((w[wi] >> (b * 8)) & 0xffu);
            const float2 f          = v100::decode_e2m1_byte_f32x2(byte);
            const __half2 hv        = __floats2half2_rn(f.x * sc, f.y * sc);
            h[wi * 4 + b]           = *reinterpret_cast<const unsigned*>(&hv);
        }
    }
    lo = make_uint4(h[0], h[1], h[2], h[3]);
    hi = make_uint4(h[4], h[5], h[6], h[7]);
}

// Fast branchless MXFP4 E2M1x16 (uint2 = 8 bytes) + UE8M0 scale -> 16 FP16 values in registers.
__device__ __forceinline__ void dequant_mxfp4_16_f16(uint2 packed, std::uint8_t ue8m0_code,
                                                     uint4& lo, uint4& hi) {
    const float sc      = __uint_as_float(ue8m0_code ? (static_cast<unsigned>(ue8m0_code) << 23)
                                                     : 0x00400000u);
    const unsigned w[2] = {packed.x, packed.y};
    unsigned h[8];
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const std::uint8_t byte = static_cast<std::uint8_t>((w[wi] >> (b * 8)) & 0xffu);
            const float2 f          = v100::decode_e2m1_byte_f32x2(byte);
            const __half2 hv        = __floats2half2_rn(f.x * sc, f.y * sc);
            h[wi * 4 + b]           = *reinterpret_cast<const unsigned*>(&hv);
        }
    }
    lo = make_uint4(h[0], h[1], h[2], h[3]);
    hi = make_uint4(h[4], h[5], h[6], h[7]);
}

__device__ __forceinline__ double shfl_xor_f64(double v, int lane_mask) {
    const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), lane_mask);
    const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), lane_mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double ldexp_pow2_f64(double x, int exp) {
    const int e = max(-1022, min(1023, exp));
    return x * __longlong_as_double(static_cast<std::int64_t>(e + 1023) << 52);
}

__device__ __forceinline__ int fast_ilogb_plus1_f64(double v) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));
    return static_cast<int>((bits >> 52) & 0x7ffULL) - 1022;
}

} // namespace ninfer::ops::v100_attn
