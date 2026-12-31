#pragma once

#include "ninfer/context/types.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::v100::linear_attn {

inline constexpr std::int64_t kInvalidStateOffset =
    static_cast<std::int64_t>(context::kInvalidByteOffset);

__device__ __forceinline__ bool is_valid_state_offset(std::int64_t off) noexcept {
    return off != kInvalidStateOffset;
}

__device__ __forceinline__ __nv_bfloat16 bf16_pos_zero() noexcept {
    return __ushort_as_bfloat16(0U);
}

enum class StateLoadPolicy : int {
    Cached     = 0, // Standard L1/L2 cached load
    L2Retained = 1, // ld.global.cg (L2-cached, bypasses L1)
    Streaming  = 2, // ld.global.cs (streaming load)
};

// Coalesced load of 4 consecutive state elements (16B for FP32, 8B for BF16).
template <StateLoadPolicy LoadPol, class StateT>
__device__ __forceinline__ void load_state_4(float (&dst)[4], const StateT* ptr) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        float4 v;
        if constexpr (LoadPol == StateLoadPolicy::L2Retained) {
            asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "l"(ptr));
        } else if constexpr (LoadPol == StateLoadPolicy::Streaming) {
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "l"(ptr));
        } else {
            v = common::load_vec<float4>(ptr);
        }
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    } else {
        uint2 v;
        if constexpr (LoadPol == StateLoadPolicy::L2Retained) {
            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                         : "=r"(v.x), "=r"(v.y)
                         : "l"(ptr));
        } else if constexpr (LoadPol == StateLoadPolicy::Streaming) {
            asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                         : "=r"(v.x), "=r"(v.y)
                         : "l"(ptr));
        } else {
            v = common::load_vec<uint2>(ptr);
        }
        const float2 p0 = common::bf16x2_bits_to_float2(v.x);
        const float2 p1 = common::bf16x2_bits_to_float2(v.y);
        dst[0]          = p0.x;
        dst[1]          = p0.y;
        dst[2]          = p1.x;
        dst[3]          = p1.y;
    }
}

// Coalesced store of 4 consecutive state elements (16B for FP32, 8B for BF16).
template <bool Streaming, class StateT>
__device__ __forceinline__ void store_state_4(StateT* ptr, const float (&src)[4]) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, float>) {
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr), "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3])
                         : "memory");
        } else {
            common::store_vec(ptr, make_float4(src[0], src[1], src[2], src[3]));
        }
    } else {
        const uint2 v{common::pack_bf16x2(src[0], src[1]), common::pack_bf16x2(src[2], src[3])};
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                         :
                         : "l"(ptr), "r"(v.x), "r"(v.y)
                         : "memory");
        } else {
            common::store_vec(ptr, v);
        }
    }
}

// Coalesced load of 8 consecutive state elements (16B for BF16, dual 16B for FP32).
template <StateLoadPolicy LoadPol, class StateT>
__device__ __forceinline__ void load_state_8_pol(float (&dst)[8], const StateT* ptr) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        uint4 v;
        if constexpr (LoadPol == StateLoadPolicy::L2Retained) {
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
        } else if constexpr (LoadPol == StateLoadPolicy::Streaming) {
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
        } else {
            v = common::load_vec<uint4>(ptr);
        }
        const float2 p0 = common::bf16x2_bits_to_float2(v.x);
        const float2 p1 = common::bf16x2_bits_to_float2(v.y);
        const float2 p2 = common::bf16x2_bits_to_float2(v.z);
        const float2 p3 = common::bf16x2_bits_to_float2(v.w);
        dst[0]          = p0.x;
        dst[1]          = p0.y;
        dst[2]          = p1.x;
        dst[3]          = p1.y;
        dst[4]          = p2.x;
        dst[5]          = p2.y;
        dst[6]          = p3.x;
        dst[7]          = p3.y;
    } else {
        float a[4], b[4];
        load_state_4<LoadPol>(a, ptr);
        load_state_4<LoadPol>(b, ptr + 4);
        dst[0] = a[0];
        dst[1] = a[1];
        dst[2] = a[2];
        dst[3] = a[3];
        dst[4] = b[0];
        dst[5] = b[1];
        dst[6] = b[2];
        dst[7] = b[3];
    }
}

// Coalesced store of 8 consecutive state elements (16B for BF16, dual 16B for FP32).
template <bool Streaming, class StateT>
__device__ __forceinline__ void store_state_8(StateT* ptr, const float (&src)[8]) {
    static_assert(std::is_same_v<StateT, float> || std::is_same_v<StateT, __nv_bfloat16>);
    if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
        const uint4 v{
            common::pack_bf16x2(src[0], src[1]),
            common::pack_bf16x2(src[2], src[3]),
            common::pack_bf16x2(src[4], src[5]),
            common::pack_bf16x2(src[6], src[7]),
        };
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                         : "memory");
        } else {
            common::store_vec(ptr, v);
        }
    } else {
        if constexpr (Streaming) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr), "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3])
                         : "memory");
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                         :
                         : "l"(ptr + 4), "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7])
                         : "memory");
        } else {
            common::store_vec(ptr, make_float4(src[0], src[1], src[2], src[3]));
            common::store_vec(ptr + 4, make_float4(src[4], src[5], src[6], src[7]));
        }
    }
}

__device__ __forceinline__ uint4 load_bf16_8(float (&dst)[8], const __nv_bfloat16* ptr) {
    const uint4 v   = common::load_vec<uint4>(ptr);
    const float2 p0 = common::bf16x2_bits_to_float2(v.x);
    const float2 p1 = common::bf16x2_bits_to_float2(v.y);
    const float2 p2 = common::bf16x2_bits_to_float2(v.z);
    const float2 p3 = common::bf16x2_bits_to_float2(v.w);
    dst[0]          = p0.x;
    dst[1]          = p0.y;
    dst[2]          = p1.x;
    dst[3]          = p1.y;
    dst[4]          = p2.x;
    dst[5]          = p2.y;
    dst[6]          = p3.x;
    dst[7]          = p3.y;
    return v;
}

__device__ __forceinline__ uint2 load_bf16_4(float (&dst)[4], const __nv_bfloat16* ptr) {
    const uint2 v   = common::load_vec<uint2>(ptr);
    const float2 p0 = common::bf16x2_bits_to_float2(v.x);
    const float2 p1 = common::bf16x2_bits_to_float2(v.y);
    dst[0]          = p0.x;
    dst[1]          = p0.y;
    dst[2]          = p1.x;
    dst[3]          = p1.y;
    return v;
}

__device__ __forceinline__ void store_uint4_streaming(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void store_float4_streaming(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

} // namespace ninfer::ops::v100::linear_attn
