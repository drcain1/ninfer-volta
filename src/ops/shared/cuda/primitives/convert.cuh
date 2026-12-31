#pragma once

#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::common {

template <int Width>
struct alignas(2 * Width) Bf16Vector {
    __nv_bfloat16 word[Width];

    __device__ static Bf16Vector load(const __nv_bfloat16* p) {
        return *reinterpret_cast<const Bf16Vector*>(p);
    }

    __device__ void store(__nv_bfloat16* p) const { *reinterpret_cast<Bf16Vector*>(p) = *this; }
};

template <int Width>
struct alignas(Width < 4 ? 4 * Width : 16) F32Vector {
    float word[Width];

    __device__ static F32Vector load(const float* p) {
        return *reinterpret_cast<const F32Vector*>(p);
    }

    __device__ void store(float* p) const { *reinterpret_cast<F32Vector*>(p) = *this; }
};

template <int Pairs>
struct alignas(Pairs* static_cast<int>(sizeof(__nv_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __nv_bfloat162 pair[Pairs];
};

using Bf16x4Pack = Bf16PairPack<2>;
using Bf16x8Pack = Bf16PairPack<4>;

union alignas(16) Bf16x8Bits {
    uint4 raw;
    __nv_bfloat162 pair[4];
};

static_assert(sizeof(Bf16x8Bits) == 16);

static_assert(sizeof(Bf16x4Pack) == 8);
static_assert(sizeof(Bf16x8Pack) == 16);

__device__ __forceinline__ std::uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    auto to_bf16 = [](float v) -> std::uint32_t {
        std::uint32_t u = __float_as_uint(v);
        if ((u & 0x7fffffffU) > 0x7f800000U) { return 0x7fc0U; }
        const std::uint32_t lsb = (u >> 16) & 1U;
        u += 0x7fffU + lsb;
        return u >> 16;
    };
    return to_bf16(lo) | (to_bf16(hi) << 16);
#else
    std::uint32_t out;
    const std::uint32_t lo_bits = __float_as_uint(lo);
    const std::uint32_t hi_bits = __float_as_uint(hi);
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(hi_bits), "r"(lo_bits));
    return out;
#endif
}

// Exact widening of the two signed bytes in the low 16 bits.
__device__ __forceinline__ unsigned int8x2_to_bf16x2_bits(unsigned values) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    const float f0 = static_cast<float>(static_cast<std::int8_t>(values & 0xffu));
    const float f1 = static_cast<float>(static_cast<std::int8_t>((values >> 8) & 0xffu));
    return pack_bf16x2(f0, f1);
#else
    union PairBits {
        __nv_bfloat162 pair;
        unsigned bits;
    };

    PairBits biased;
    biased.bits          = __byte_perm(values, 0x43004300u, 0x7150) & 0xff7fff7fu;
    const unsigned signs = (values & 0x80u) | ((values & 0x8000u) << 8);
    PairBits bias;
    bias.bits = 0x43004300u | signs;
    PairBits result;
    result.pair = __hsub2_rn(biased.pair, bias.pair);
    return result.bits;
#endif
}

// Exact BF16 expansion for consumers that need FP32 operand bits, including TF32 MMA.
__device__ __forceinline__ void unpack_bf16x2_to_fp32_bits(unsigned packed, unsigned& low,
                                                           unsigned& high) {
    low  = packed << 16;
    high = packed & 0xffff0000U;
}

__device__ __forceinline__ std::uint32_t pack_f16x2(float lo, float hi) {
    const __half2 packed = __floats2half2_rn(lo, hi);
    return load_vec<std::uint32_t>(&packed);
}

__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    const __half2 converted =
        __floats2half2_rn(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000U));
    return load_vec<std::uint32_t>(&converted);
#else
    const __nv_bfloat162 source = load_vec<__nv_bfloat162>(&bits);
    const __half2 converted =
        __halves2half2(__half(__low2bfloat16(source)), __half(__high2bfloat16(source)));
    return load_vec<std::uint32_t>(&converted);
#endif
}

__device__ __forceinline__ int4 bf16x8_bits_to_f16x8_bits(int4 bits) {
    return make_int4(
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.x))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.y))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.z))),
        static_cast<int>(bf16x2_bits_to_f16x2_bits(static_cast<std::uint32_t>(bits.w))));
}

__device__ __forceinline__ float2 bf16x2_to_float2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return bf16x2_to_float2(load_vec<__nv_bfloat162>(&bits));
}

__device__ __forceinline__ void load_bf16x4(float (&values)[4], const __nv_bfloat16* source) {
    // The source must be 8-byte aligned. A built-in vector keeps one 64-bit load;
    // loading a pair-of-pairs struct can scalarize into two 32-bit requests.
    const uint2 packed = load_vec<uint2>(source);
    const float2 low   = bf16x2_bits_to_float2(packed.x);
    const float2 high  = bf16x2_bits_to_float2(packed.y);
    values[0]          = low.x;
    values[1]          = low.y;
    values[2]          = high.x;
    values[3]          = high.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* destination, const float (&values)[4]) {
    const uint2 packed{pack_bf16x2(values[0], values[1]), pack_bf16x2(values[2], values[3])};
    store_vec(destination, packed);
}

template <class StateT>
__device__ __forceinline__ void load_state_vec4(float (&values)[4], const StateT* source) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        store_vec(values, load_vec<float4>(source));
    } else {
        load_bf16x4(values, source);
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_vec4(StateT* destination, const float (&values)[4]) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        store_vec(destination, load_vec<float4>(values));
    } else {
        store_bf16x4(destination, values);
    }
}

template <class StateT>
__device__ __forceinline__ float4 load_state_float4(const StateT* source) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        return load_vec<float4>(source);
    } else {
        float values[4];
        load_bf16x4(values, source);
        return make_float4(values[0], values[1], values[2], values[3]);
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_float4(StateT* destination, float4 value) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        store_vec(destination, value);
    } else {
        const uint2 packed{pack_bf16x2(value.x, value.y), pack_bf16x2(value.z, value.w)};
        store_vec(destination, packed);
    }
}

template <class StateT>
__device__ __forceinline__ float4 load_state_float4_l2_retained(const StateT* source) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<StateT, float>) {
        float4 value;
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(value.x), "=f"(value.y), "=f"(value.z), "=f"(value.w)
                     : "l"(source));
        return value;
    } else {
        uint2 packed;
        asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                     : "=r"(packed.x), "=r"(packed.y)
                     : "l"(source));
        const float2 low  = bf16x2_bits_to_float2(packed.x);
        const float2 high = bf16x2_bits_to_float2(packed.y);
        return make_float4(low.x, low.y, high.x, high.y);
    }
#else
    const auto policy = l2_retained_policy();
    if constexpr (std::is_same_v<StateT, float>) {
        float4 value;
        asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=f"(value.x), "=f"(value.y), "=f"(value.z), "=f"(value.w)
                     : "l"(source), "l"(policy));
        return value;
    } else {
        uint2 packed;
        asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                     : "=r"(packed.x), "=r"(packed.y)
                     : "l"(source), "l"(policy));
        const float2 low  = bf16x2_bits_to_float2(packed.x);
        const float2 high = bf16x2_bits_to_float2(packed.y);
        return make_float4(low.x, low.y, high.x, high.y);
    }
#endif
}

template <class StateT>
__device__ __forceinline__ void store_state_float4_streaming(StateT* destination, float4 value) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(destination), "f"(value.x),
                     "f"(value.y), "f"(value.z), "f"(value.w)
                     : "memory");
    } else {
        const std::uint32_t low  = pack_bf16x2(value.x, value.y);
        const std::uint32_t high = pack_bf16x2(value.z, value.w);
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(destination), "r"(low), "r"(high)
                     : "memory");
    }
}

template <class StateT>
__device__ __forceinline__ float load_state_scalar(const StateT* source) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) return *source;
    return __bfloat162float(*source);
}

template <class StateT>
__device__ __forceinline__ void store_state_scalar(StateT* destination, float value) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>)
        *destination = value;
    else
        *destination = __float2bfloat16_rn(value);
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    return load_vec<__half2>(&bits);
}

__device__ __forceinline__ float load_fp16_unaligned(const std::uint8_t* source) {
    const auto bits =
        static_cast<std::uint16_t>(source[0]) | (static_cast<std::uint16_t>(source[1]) << 8);
    return __half2float(__ushort_as_half(static_cast<std::uint16_t>(bits)));
}

} // namespace ninfer::ops::common
