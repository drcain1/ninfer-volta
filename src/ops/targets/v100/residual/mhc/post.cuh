#pragma once

#include "targets/v100/residual/mhc/residual.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::v100::residual::mhc {

template <int D, bool HasAux, int Threads, int Values, bool Stream = false>
__global__ __launch_bounds__(Threads) void post_register_kernel(Operands o,
                                                                std::int64_t tile_offset) {
    constexpr int kHiddenTile = Threads * Values;
    const auto tile           = tile_offset + static_cast<std::int64_t>(blockIdx.x);
    const auto m              = tile / (D / kHiddenTile);
    const int d               = static_cast<int>(tile % (D / kHiddenTile)) * kHiddenTile +
                  static_cast<int>(threadIdx.x) * Values;
    const auto post = common::F32Vector<4>::load(o.post + m * 4);
    const auto mix  = common::F32Vector<16>::load(o.mix + m * 16);
    common::Bf16Vector<Values> values[4];
    mixed_vectors<D, HasAux>(o, m, d, post.word, mix.word, values);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto* dst = static_cast<__nv_bfloat16*>(o.updated) + m * (4 * D) + j * D + d;
        if constexpr (Stream) {
            static_assert(Values == 8);
            const auto words = common::load_vec<uint4>(&values[j]);
            asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst), "r"(words.x),
                         "r"(words.y), "r"(words.z), "r"(words.w)
                         : "memory");
        } else {
            values[j].store(dst);
        }
    }
}

template <int D, bool HasAux, int Threads, int Values, bool Stream = false>
__global__ __launch_bounds__(Threads) void post_vector_kernel(Operands o,
                                                              std::int64_t tile_offset) {
    constexpr int kHiddenTile = Threads * Values;
    const auto tile           = tile_offset + static_cast<std::int64_t>(blockIdx.x);
    const auto m              = tile / (D / kHiddenTile);
    const int d               = static_cast<int>(tile % (D / kHiddenTile)) * kHiddenTile +
                  static_cast<int>(threadIdx.x) * Values;
    __shared__ float coeff[20];
    if (threadIdx.x < 4U) { coeff[threadIdx.x] = o.post[m * 4 + threadIdx.x]; }
    if (threadIdx.x < 16U) { coeff[4 + threadIdx.x] = o.mix[m * 16 + threadIdx.x]; }
    __syncthreads();
    common::Bf16Vector<Values> values[4];
    mixed_vectors<D, HasAux>(o, m, d, coeff, coeff + 4, values);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto* dst = static_cast<__nv_bfloat16*>(o.updated) + m * (4 * D) + j * D + d;
        if constexpr (Stream) {
            static_assert(Values == 4);
            const auto words = common::load_vec<uint2>(&values[j]);
            asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(dst), "r"(words.x), "r"(words.y)
                         : "memory");
        } else {
            values[j].store(dst);
        }
    }
}

template <int D, bool HasAux, int Threads>
__global__ __launch_bounds__(Threads) void post_kernel(Operands o, std::int64_t tile_offset) {
    const auto tile = tile_offset + static_cast<std::int64_t>(blockIdx.x);
    const auto m    = tile / (D / Threads);
    const int d     = static_cast<int>(tile % (D / Threads)) * Threads + static_cast<int>(threadIdx.x);
    __nv_bfloat16 values[4];
    residual_values<D, Form::Post, HasAux>(o, m, d, values);
}

} // namespace ninfer::ops::v100::residual::mhc
