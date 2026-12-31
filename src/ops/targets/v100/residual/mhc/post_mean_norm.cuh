#pragma once

#include "targets/v100/residual/mhc/coefficients.cuh"
#include "targets/v100/residual/mhc/residual.cuh"
#include "shared/cuda/primitives/reduce.cuh"

namespace ninfer::ops::v100::residual::mhc {

template <int D, class Gamma, int Threads, int Values, bool Extended, bool HasAux>
__global__ __launch_bounds__(Threads) void post_mean_norm_vector_kernel(Operands o) {
    constexpr int kGroups = D / (Threads * Values);
    const auto m          = static_cast<std::int64_t>(blockIdx.x);
    const int tid         = static_cast<int>(threadIdx.x);
    __shared__ float sums[Threads / 32];
    __shared__ float inverse;
    const auto post = common::F32Vector<4>::load(o.post + m * 4);
    const auto mix  = common::F32Vector<16>::load(o.mix + m * 16);
    float values[kGroups][Values];
    float square = 0.0F;
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
        const int d = (group * Threads + tid) * Values;
        common::Bf16Vector<Values> residual[4];
        mixed_vectors<D, HasAux>(o, m, d, post.word, mix.word, residual);
        collapse_post<Extended>(o, m, d, residual, values[group], square);
    }
    square = common::block_reduce_sum<Threads>(square, sums);
    if (tid == 0) { inverse = rsqrtf(square / static_cast<float>(D) + o.parameters.branch_epsilon); }
    __syncthreads();
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
        const int d      = (group * Threads + tid) * Values;
        const auto gamma = GammaVector<Gamma, Values>::load(static_cast<const Gamma*>(o.gamma) + d);
        common::Bf16Vector<Values> out;
#pragma unroll
        for (int v = 0; v < Values; ++v) {
            out.word[v] =
                __float2bfloat16_rn(scalar_to_f32(gamma.word[v]) * values[group][v] * inverse);
        }
        out.store(static_cast<__nv_bfloat16*>(o.output) + m * D + d);
    }
}

} // namespace ninfer::ops::v100::residual::mhc
