#pragma once

#include "targets/v100/residual/mhc/coefficients.cuh"
#include "shared/cuda/primitives/convert.cuh"

namespace ninfer::ops::v100::residual::mhc {

template <int D, class Gamma, int Block>
__global__ __launch_bounds__(Block) void expand_finish_v100_kernel(Operands o, const float* partial,
                                                                   int parts) {
    constexpr int kVector = 8;
    constexpr int kGroups = D / (Block * kVector);
    static_assert(D % (Block * kVector) == 0 && Block % 32 == 0);

    const auto m   = static_cast<std::int64_t>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    __shared__ float pre[4];
    __shared__ float gain;

    const float value = reduce_projection<Block>(partial, parts, m);
    float logit       = 0.0F;
    if (warp == 0) {
        const float square = __shfl_sync(0xffffffffU, value, 24);
        logit              = activate_coefficients<D, false>(o, value, m, pre);
        __syncwarp();
        if (tid == 0) {
            const float gate = (pre[0] + pre[1]) + (pre[2] + pre[3]);
            gain = gate * rsqrtf(gate * gate * (square / static_cast<float>(4 * D)) +
                                 o.parameters.branch_epsilon);
        }
    }
    __syncthreads();
    const float g_scale = gain;

#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const int d = (g * Block + tid) * kVector;
        const auto embedding =
            common::Bf16Vector<kVector>::load(static_cast<const __nv_bfloat16*>(o.residual) + m * D + d);
        const auto gamma = GammaVector<Gamma, kVector>::load(static_cast<const Gamma*>(o.gamma) + d);
        common::Bf16Vector<kVector> output;
#pragma unroll
        for (int v = 0; v < kVector; ++v) {
            output.word[v] = __float2bfloat16_rn(scalar_to_f32(gamma.word[v]) *
                                                 __bfloat162float(embedding.word[v]) * g_scale);
        }
        output.store(static_cast<__nv_bfloat16*>(o.output) + m * D + d);
    }

    if (warp == 0) {
        if (o.parameters.sinkhorn_iters == 20) {
            sinkhorn<20>(o, logit, m);
        } else {
            sinkhorn(o, logit, m);
        }
    }
}

} // namespace ninfer::ops::v100::residual::mhc
