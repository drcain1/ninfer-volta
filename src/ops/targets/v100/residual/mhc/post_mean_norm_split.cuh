#pragma once

#include "targets/v100/residual/mhc/coefficients.cuh"
#include "targets/v100/residual/mhc/residual.cuh"
#include "shared/cuda/primitives/reduce.cuh"

namespace ninfer::ops::v100::residual::mhc {

template <int D, int Threads, int V, bool Extended, bool HasAux>
__global__ __launch_bounds__(Threads) void post_mean_norm_partial_kernel(Operands o, float* work) {
    constexpr int kH     = Threads * V;
    constexpr int kParts = D / kH;
    const auto m         = static_cast<std::int64_t>(blockIdx.x / kParts);
    const int part       = static_cast<int>(blockIdx.x % kParts);
    const int tid        = static_cast<int>(threadIdx.x);
    const int d          = part * kH + tid * V;
    __shared__ float sums[Threads / 32];
    common::Bf16Vector<V> residual[4];
    mixed_vectors<D, HasAux>(o, m, d, o.post + m * 4, o.mix + m * 16, residual);
    float values[V];
    float ss = 0.0F;
    collapse_post<Extended>(o, m, d, residual, values, ss);
#pragma unroll
    for (int v = 0; v < V; ++v) { work[m * D + d + v] = values[v]; }
    ss = common::block_reduce_sum<Threads>(ss, sums);
    if (tid == 0) {
        work[static_cast<std::int64_t>(o.columns) * D + m * kParts + part] = ss;
    }
}

template <int D, class Gamma, int Parts, int Threads, int V>
__global__ __launch_bounds__(Threads) void post_mean_norm_finish_kernel(Operands o,
                                                                        const float* work) {
    constexpr int kH = Threads * V;
    const auto m     = static_cast<std::int64_t>(blockIdx.x / (D / kH));
    const int d      = static_cast<int>(blockIdx.x % (D / kH)) * kH +
                  static_cast<int>(threadIdx.x) * V;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float ss       = 0.0F;
#pragma unroll
    for (int i = lane; i < Parts; i += 32) {
        ss += work[static_cast<std::int64_t>(o.columns) * D + m * Parts + i];
    }
    ss               = common::warp_sum(ss);
    const float inv  = rsqrtf(ss / static_cast<float>(D) + o.parameters.branch_epsilon);
    const auto gamma = GammaVector<Gamma, V>::load(static_cast<const Gamma*>(o.gamma) + d);
    common::Bf16Vector<V> output;
#pragma unroll
    for (int v = 0; v < V; ++v) {
        output.word[v] =
            __float2bfloat16_rn(scalar_to_f32(gamma.word[v]) * work[m * D + d + v] * inv);
    }
    output.store(static_cast<__nv_bfloat16*>(o.output) + m * D + d);
}

} // namespace ninfer::ops::v100::residual::mhc
