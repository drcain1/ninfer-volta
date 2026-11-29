#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"
#include "ops/moe/topk_sigmoid_route/dispatch.h"

#include <climits>

namespace ninfer::ops::detail {
namespace {

constexpr int H = 2304, E = 128, K = 8;

struct RouteOutput {
    const float* bias;
    int* ids;
    float* coefficients;
    int tokens;
    float scale, epsilon;
    moe_cuda::TokenValidity validity;
};

__device__ __forceinline__ unsigned warp_max_u32(unsigned v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_xor_sync(0xffffffffu, v, offset);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ int warp_min_i32(int v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int other = __shfl_xor_sync(0xffffffffu, v, offset);
        if (other < v) v = other;
    }
    return v;
}

template <class LoadLogit>
__device__ __forceinline__ void finish_route(RouteOutput out, int token, LoadLogit load_logit) {
    constexpr unsigned warp_mask = 0xffffffffu;
    const int lane               = threadIdx.x & 31;
    const auto offset            = std::int64_t(token) * K;
    if (!out.validity.contains(token)) {
        if (lane < K) {
            out.ids[offset + lane]          = -1;
            out.coefficients[offset + lane] = 0.0f;
        }
        return;
    }

    unsigned keys[E / 32];
    float probabilities[E / 32];
#pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        const int expert    = j * 32 + lane;
        const float logit   = load_logit(expert);
        const float exp_abs = expf(-fabsf(logit));
        probabilities[j]    = (logit < 0.0f ? exp_abs : 1.0f) / (1.0f + exp_abs);
        keys[j]             = common::ordered_score_bits(probabilities[j] + out.bias[expert]);
    }

    float numerator = 0.0f, denominator = out.epsilon;
    int chosen = -1;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        unsigned local_key      = keys[0];
        int slot                = 0;
        float local_probability = probabilities[0];
#pragma unroll
        for (int j = 1; j < E / 32; ++j) {
            const bool better = keys[j] > local_key;
            local_key         = max(local_key, keys[j]);
            if (better) {
                slot              = j;
                local_probability = probabilities[j];
            }
        }
        const unsigned key      = warp_max_u32(local_key);
        const int selected      = warp_min_i32(local_key == key ? slot * 32 + lane : INT_MAX);
        const float probability = __shfl_sync(warp_mask, local_probability, selected & 31);
        denominator += probability;
        if (lane == k) {
            chosen    = selected;
            numerator = probability;
        }
#pragma unroll
        for (int j = 0; j < E / 32; ++j)
            if (selected == j * 32 + lane) keys[j] = 0;
    }
    if (lane < K) {
        out.ids[offset + lane]          = chosen;
        out.coefficients[offset + lane] = (numerator / denominator) * out.scale;
    }
}

// Fast multi-CTA router GEMV for small token counts (T <= 16):
// Grid = (E / ExpertsPerBlock, T), 1 warp per expert, vectorized 8-BF16 loads.
template <int ExpertsPerBlock>
__global__ __launch_bounds__(ExpertsPerBlock * 32, 4) void router_small_logits(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits, int tokens) {
    const int expert = int(blockIdx.x) * ExpertsPerBlock + int(threadIdx.x) / 32;
    const int token  = int(blockIdx.y);
    const int lane   = int(threadIdx.x) & 31;
    if (expert >= E || token >= tokens) return;

    const auto* xv = reinterpret_cast<const uint4*>(x + std::int64_t(token) * H);
    const auto* wv = reinterpret_cast<const uint4*>(weight + std::int64_t(expert) * H);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int i = lane; i < H / 8; i += 32) {
        const uint4 a = __ldg(xv + i);
        const uint4 b = __ldg(wv + i);
        const float2 a0 = common::bf16x2_bits_to_float2(a.x), b0 = common::bf16x2_bits_to_float2(b.x);
        const float2 a1 = common::bf16x2_bits_to_float2(a.y), b1 = common::bf16x2_bits_to_float2(b.y);
        const float2 a2 = common::bf16x2_bits_to_float2(a.z), b2 = common::bf16x2_bits_to_float2(b.z);
        const float2 a3 = common::bf16x2_bits_to_float2(a.w), b3 = common::bf16x2_bits_to_float2(b.w);
        acc0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, acc0));
        acc1 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc1));
        acc2 = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, acc2));
        acc3 = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc3));
    }
    const float sum = common::warp_reduce_sum((acc0 + acc1) + (acc2 + acc3));
    if (lane == 0) logits[std::int64_t(token) * E + expert] = sum;
}

struct LogitsOutput {
    float* logits;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        logits[std::int64_t(token) * E + row] = value;
    }
};

using MmaSchedule = Bf16ScheduleInstance<
    Bf16A16MmaSchedule<64, 32, 64, 32, 16, 2, 2, Cache::cg, Cache::cg,
                       Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>,
    H>;

template <int Warps>
__global__ __launch_bounds__(Warps * 32) void route_logits(const float* __restrict__ logits,
                                                           RouteOutput out) {
    const int token = int(blockIdx.x) * Warps + int(threadIdx.x) / 32;
    if (token >= out.tokens) return;
    const float* row = logits + std::int64_t(token) * E;
    finish_route(out, token, [=](int expert) { return row[expert]; });
}

} // namespace

const RouteProfile moe_sigmoid::registered_route{H, E, K};

std::size_t moe_sigmoid::workspace_capacity_bytes(int, int last) {
    return std::size_t(last) * E * sizeof(float);
}

void moe_sigmoid::launch(const Tensor& x, const Weight& w, const Tensor& bias, ExpertRoutes& routes,
                         const SigmoidRouteProfile& profile, float* logits,
                         moe_cuda::TokenValidity validity, cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    const RouteOutput out{static_cast<const float*>(bias.data),
                          static_cast<int*>(routes.ids.data),
                          static_cast<float*>(routes.coefficients.data),
                          p.tokens,
                          profile.scaling_factor,
                          profile.normalization_epsilon,
                          validity};
    if (p.tokens <= 16) {
        constexpr int kExpertsPerBlock = 4;
        const dim3 grid(E / kExpertsPerBlock, p.tokens);
        router_small_logits<kExpertsPerBlock>
            <<<grid, kExpertsPerBlock * 32, 0, stream>>>(p.x, p.weight, logits, p.tokens);
        CUDA_CHECK(cudaGetLastError());
    } else {
        launch_bf16_a16_mma<MmaSchedule>(p, LogitsOutput{logits}, LinearIdentityEpilogue{}, stream);
    }
    constexpr int kRouteWarps = 4;
    route_logits<kRouteWarps>
        <<<common::div_up(p.tokens, kRouteWarps), kRouteWarps * 32, 0, stream>>>(logits, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
