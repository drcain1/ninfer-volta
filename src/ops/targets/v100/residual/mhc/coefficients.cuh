#pragma once

#include "targets/v100/residual/mhc/launch.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <type_traits>

namespace ninfer::ops::v100::residual::mhc {

template <class Scalar, int Width>
using GammaVector = std::conditional_t<std::is_same_v<Scalar, float>, common::F32Vector<Width>,
                                       common::Bf16Vector<Width>>;

__device__ __forceinline__ float scalar_to_f32(float v) { return v; }
__device__ __forceinline__ float scalar_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float coefficient(const void* data, DType type, int index) {
    return type == DType::FP32 ? static_cast<const float*>(data)[index]
                               : __bfloat162float(static_cast<const __nv_bfloat16*>(data)[index]);
}

template <int Threads>
__device__ __forceinline__ float reduce_projection(const float* partial, int parts,
                                                   std::int64_t m) {
    constexpr int kWarps = Threads / 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int lane       = tid & 31;
    const int warp       = tid >> 5;
    __shared__ float sums[kWarps][32];
    float value = 0.0F;
    if (lane <= 24) {
        for (int p = warp; p < parts; p += kWarps) {
            value += partial[(m * parts + p) * 32 + lane];
        }
    }
    sums[warp][lane] = value;
    __syncthreads();
    value = 0.0F;
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { value += sums[w][lane]; }
    }
    return value;
}

// A warp holds [pre:4 | post:4 | mix:16 | square sum] across lanes 0..24.
// Uses IEEE expf and division (non-FTZ) so extreme logits and 1e-20 epsilons match FP64 tightly.
template <int D, bool Extended = false>
__device__ __forceinline__ float activate_coefficients(Operands o, float value, std::int64_t m,
                                                       float* pre, bool valid = true) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float r  = rsqrtf(__shfl_sync(0xffffffffU, value, 24) / static_cast<float>(4 * D) +
                            o.parameters.coeff_epsilon);
    float logit    = 0.0F;
    if (lane < 24) {
        const int group = (lane < 4) ? 0 : ((lane < 8) ? 1 : 2);
        logit           = fmaf(coefficient(o.scale, o.scale_type, group), value * r,
                               coefficient(o.base, o.base_type, lane));
    }
    if (lane < 4) {
        const float gate = 1.0F / (1.0F + expf(-logit)) + o.parameters.pre_epsilon;
        if constexpr (Extended) {
            if (valid && o.next_pre != nullptr) { o.next_pre[m * 4 + lane] = gate; }
            if (o.external_pre_mix == nullptr) { pre[lane] = gate; }
        } else {
            pre[lane] = gate;
        }
    }
    if (valid && lane >= 4 && lane < 8) {
        o.next_post[m * 4 + lane - 4] =
            o.parameters.post_multiplier / (1.0F + expf(-logit));
    }
    return __shfl_sync(0xffffffffU, logit, (lane + 8) & 31);
}

template <int FixedIterations = 0>
__device__ __forceinline__ void sinkhorn(Operands o, float logit, std::int64_t m) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float eps = o.parameters.sinkhorn_epsilon;
    float values[4];
#pragma unroll
    for (int row = 0; row < 4; ++row) {
        const float z = __shfl_sync(0xffffffffU, logit, row * 4 + (lane & 3));
        values[row]   = expf(z - common::warp_max<4>(z));
    }
#pragma unroll
    for (int row = 0; row < 4; ++row) {
        values[row] = values[row] / common::warp_sum<4>(values[row]) + eps;
    }
    const auto normalize_columns = [&] {
        const float sum = (values[0] + values[1]) + (values[2] + values[3]);
        const float inv = 1.0F / (sum + eps);
#pragma unroll
        for (int row = 0; row < 4; ++row) { values[row] *= inv; }
    };
    normalize_columns();
    const auto round = [&] {
        float sums[4];
#pragma unroll
        for (int row = 0; row < 4; ++row) { sums[row] = common::warp_sum<4>(values[row]); }
#pragma unroll
        for (int row = 0; row < 4; ++row) { values[row] /= (sums[row] + eps); }
        normalize_columns();
    };
    if constexpr (FixedIterations > 0) {
#pragma unroll
        for (int iteration = 1; iteration < FixedIterations; ++iteration) { round(); }
    } else {
        for (int iteration = 1; iteration < o.parameters.sinkhorn_iters; ++iteration) { round(); }
    }
    // Avoid dynamic indexing into local array `values[4]` to guarantee zero local memory spills.
    const float pair0 = ((lane & 4) != 0) ? values[1] : values[0];
    const float pair1 = ((lane & 4) != 0) ? values[3] : values[2];
    if (lane < 16) { o.next_mix[m * 16 + lane] = ((lane & 8) != 0) ? pair1 : pair0; }
}

} // namespace ninfer::ops::v100::residual::mhc
