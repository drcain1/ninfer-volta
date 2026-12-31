#include "targets/v100/residual/engram/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::v100::residual::engram {
namespace {

struct Moments {
    float h2;
    float k2;
    float dot;
};

__device__ __forceinline__ float weight_to_f32(float v) { return v; }
__device__ __forceinline__ float weight_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

template <int Width, class WeightVec>
__device__ __forceinline__ void accumulate(Moments& sum, common::Bf16Vector<Width> h,
                                           common::Bf16Vector<Width> k, WeightVec w) {
#pragma unroll
    for (int d = 0; d < Width; ++d) {
        const float x = __bfloat162float(h.word[d]);
        const float y = __bfloat162float(k.word[d]);
        sum.h2        = fmaf(x, x, sum.h2);
        sum.k2        = fmaf(y, y, sum.k2);
        sum.dot       = fmaf(x * weight_to_f32(w.word[d]), y, sum.dot);
    }
}

template <int Block>
__device__ __forceinline__ float block_gate(Moments sum, float inv_h, EngramGateParams params) {
    constexpr int kWarps = Block / 32;
    __shared__ Moments partial[kWarps];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    sum = {common::warp_reduce_sum(sum.h2), common::warp_reduce_sum(sum.k2),
           common::warp_reduce_sum(sum.dot)};
    if (lane == 0) { partial[warp] = sum; }
    __syncthreads();

    const Moments m = (lane < kWarps) ? partial[lane] : Moments{0.0F, 0.0F, 0.0F};
    const float h2  = common::warp_sum(m.h2);
    const float k2  = common::warp_sum(m.k2);
    const float rstd =
        rsqrtf(h2 * inv_h + params.norm_epsilon) * rsqrtf(k2 * inv_h + params.norm_epsilon);
    const float dot = common::warp_sum(m.dot) * rstd * sqrtf(inv_h);
    const float mag = sqrtf(fmaxf(fabsf(dot), params.dot_clamp_min));
    return 1.0F / (1.0F + expf(-copysignf(mag, dot)));
}

template <int Width>
__device__ __forceinline__ common::Bf16Vector<Width>
inject(common::Bf16Vector<Width> h, common::Bf16Vector<Width> v, float gate) {
#pragma unroll
    for (int d = 0; d < Width; ++d) {
        h.word[d] = __float2bfloat16_rn(
            fmaf(gate, __bfloat162float(v.word[d]), __bfloat162float(h.word[d])));
    }
    return h;
}

template <class WeightVec, int Width, int Block, int Hidden>
__global__ __launch_bounds__(Block) void engram_gated_kernel(
    const common::Bf16Vector<Width>* __restrict__ key,
    const common::Bf16Vector<Width>* __restrict__ value, const WeightVec* __restrict__ weight,
    const common::Bf16Vector<Width>* residual, const std::uint8_t* __restrict__ mask,
    common::Bf16Vector<Width>* out, int hidden, int streams, EngramGateParams params) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int row   = static_cast<int>(blockIdx.x);
    const int token = row / streams;
    const int h     = (Hidden != 0) ? Hidden : hidden;
    const int n     = h / Width;
    const auto base = static_cast<std::size_t>(row) * static_cast<std::size_t>(n);
    residual += base;
    out += base;
    if (mask != nullptr && mask[token] == 0U) {
        if (out != residual) {
            for (int d = tid; d < n; d += Block) { out[d] = residual[d]; }
        }
        return;
    }

    key += base;
    value += static_cast<std::size_t>(token) * static_cast<std::size_t>(n);
    weight += static_cast<std::size_t>(row % streams) * static_cast<std::size_t>(n);
    Moments sum{0.0F, 0.0F, 0.0F};
    if constexpr (Hidden != 0) {
        static_assert(Hidden % (Block * Width) == 0);
        constexpr int kCount = Hidden / (Block * Width);
        common::Bf16Vector<Width> x[kCount];
        common::Bf16Vector<Width> v[kCount];
#pragma unroll
        for (int i = 0; i < kCount; ++i) {
            const int d = tid + i * Block;
            x[i]        = residual[d];
            v[i]        = value[d];
            accumulate(sum, x[i], key[d], weight[d]);
        }
        const float gate = block_gate<Block>(sum, 1.0F / static_cast<float>(Hidden), params);
#pragma unroll
        for (int i = 0; i < kCount; ++i) { out[tid + i * Block] = inject(x[i], v[i], gate); }
    } else {
        for (int d = tid; d < n; d += Block) { accumulate(sum, residual[d], key[d], weight[d]); }
        const float gate = block_gate<Block>(sum, 1.0F / static_cast<float>(h), params);
        for (int d = tid; d < n; d += Block) { out[d] = inject(residual[d], value[d], gate); }
    }
}

} // namespace

void launch_gated_residual(const Tensor& key, const Tensor& value, const Tensor& weight,
                           const Tensor& residual, const Tensor& mask, EngramGateParams params,
                           Tensor& out, common::ValidatedEngramGatedResidual shape,
                           cudaStream_t stream) {
    if (shape.tokens == 0) { return; }
    const auto addresses = reinterpret_cast<std::uintptr_t>(key.data) |
                           reinterpret_cast<std::uintptr_t>(value.data) |
                           reinterpret_cast<std::uintptr_t>(weight.data) |
                           reinterpret_cast<std::uintptr_t>(residual.data) |
                           reinterpret_cast<std::uintptr_t>(out.data);
    auto launch = [&]<int Width, int Block, int Hidden>() {
        using Vec = common::Bf16Vector<Width>;
        auto run  = [&]<class WeightVec>() {
            engram_gated_kernel<WeightVec, Width, Block, Hidden>
                <<<shape.streams * shape.tokens, Block, 0, stream>>>(
                    static_cast<const Vec*>(key.data), static_cast<const Vec*>(value.data),
                    static_cast<const WeightVec*>(weight.data),
                    static_cast<const Vec*>(residual.data),
                    shape.has_active_mask ? static_cast<const std::uint8_t*>(mask.data) : nullptr,
                    static_cast<Vec*>(out.data), shape.hidden, shape.streams, params);
        };
        if (shape.qk_weight_dtype == DType::FP32) {
            run.template operator()<common::F32Vector<Width>>();
        } else {
            run.template operator()<Vec>();
        }
    };
    if ((addresses & 15U) != 0U) {
        launch.template operator()<1, 256, 0>();
    } else if (shape.hidden == 5120) {
        launch.template operator()<8, 320, 5120>();
    } else if (shape.hidden == 4096) {
        launch.template operator()<8, 256, 4096>();
    } else {
        launch.template operator()<8, 128, 0>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100::residual::engram
