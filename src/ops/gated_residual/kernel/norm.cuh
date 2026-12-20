#pragma once
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/gated_residual/kernel/norm_word.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/memory.cuh"

namespace ninfer::ops::detail::hc {
__device__ __forceinline__ double hc_warp_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), d);
        const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), d);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

// A CTA owns every read and write of one (stream,column), including exact in-place updates.
template <int Width, Form Kind, int Block>
__launch_bounds__(Block) __global__ void norm_kernel(Operands o, std::int64_t first) {
    constexpr int kPairs  = Width / 2;
    constexpr int kValues = kPairs / Block;
    static_assert(kPairs % Block == 0);
    const std::int64_t row = first + blockIdx.x;
    const auto m           = row / kStreams;
    const int s            = int(row % kStreams);
    const auto base        = row * kPairs;
    const auto* input      = static_cast<const __nv_bfloat162*>(o.input);
    const auto* block      = static_cast<const __nv_bfloat162*>(o.block);
    const auto* weight     = static_cast<const __nv_bfloat162*>(o.weight) + s * kPairs;
    auto* residual         = static_cast<__nv_bfloat162*>(o.residual);
    auto* normalized       = static_cast<__nv_bfloat162*>(o.normalized);
    const float j          = Kind == Form::CombineNorm ? o.injection[row] : 1.0f;
    __nv_bfloat162 values[kValues];
    __nv_bfloat162 weights[kValues];
    double sum = 0.0;
#pragma unroll
    for (int v = 0; v < kValues; ++v) {
        const int d = threadIdx.x + v * Block;
        auto value  = input[(Kind == Form::ExpandNorm ? m * kPairs : base) + d];
        if constexpr (Kind == Form::CombineNorm || Kind == Form::AddNorm)
            value = update<Kind>(value, block[m * kPairs + d], j);
        values[v]    = value;
        weights[v]   = weight[d];
        const auto x = __bfloat1622float2(value);
        sum          = fma(double(x.x), double(x.x), fma(double(x.y), double(x.y), sum));
    }
    __shared__ double warp_sums_d[Block / common::kWarpSize];
    __shared__ double inverse;
    sum = hc_warp_sum_f64(sum);
    if ((threadIdx.x & 31) == 0) warp_sums_d[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total_d = 0.0;
#pragma unroll
        for (int w = 0; w < Block / common::kWarpSize; ++w) total_d += warp_sums_d[w];
        inverse = rsqrt(total_d * (1.0 / double(Width)) + double(o.epsilon));
    }
    __syncthreads();
    const double inv_d = inverse;
#pragma unroll
    for (int v = 0; v < kValues; ++v) {
        const int d = threadIdx.x + v * Block;
        if constexpr (Kind != Form::GroupedNorm) residual[base + d] = values[v];
        normalized[base + d] = normalize_pair(values[v], weights[v], inv_d);
    }
}

// A stream/column belongs to one CTA. Vector slots stay in registers across
// reduction; tail slots contribute zero and never touch another row.
template <int Width, Form Kind, int Block, bool StreamingInput, int Rows = 1>
__launch_bounds__(Block* Rows) __global__ void norm_vector_kernel(Operands o, std::int64_t first) {
    constexpr int kVectors = Width / 8, kWarps = Block / common::kWarpSize;
    constexpr int kSlots = (kVectors + Block - 1) / Block;
    static_assert(Width % 8 == 0 && Block % common::kWarpSize == 0);
    static_assert(Block * Rows <= 1024);
    const int local_row = Rows == 1 ? 0 : threadIdx.x / Block;
    const int tid       = Rows == 1 ? threadIdx.x : threadIdx.x % Block;
    const auto row = first + std::int64_t(blockIdx.x) * Rows + local_row, m = row / kStreams;
    const int s = int(row % kStreams);
    const auto* input =
        static_cast<const uint4*>(o.input) + (Kind == Form::ExpandNorm ? m : row) * kVectors;
    common::Bf16x8Pack values[kSlots];
    double sum = 0.0;
#pragma unroll
    for (int v = 0; v < kSlots; ++v) {
        const int d = tid + v * Block;
        if (d < kVectors) {
            const uint4 bits = StreamingInput ? common::streaming_load(input + d) : input[d];
            auto value       = common::load_vec<common::Bf16x8Pack>(&bits);
            if constexpr (Kind == Form::CombineNorm || Kind == Form::AddNorm) {
                const auto block_bits = static_cast<const uint4*>(o.block)[m * kVectors + d];
                const auto block      = common::load_vec<common::Bf16x8Pack>(&block_bits);
                const float j         = Kind == Form::CombineNorm ? o.injection[row] : 1.F;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    value.pair[i] = update<Kind>(value.pair[i], block.pair[i], j);
            }
            values[v] = value;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto x = __bfloat1622float2(value.pair[i]);
                sum          = fma(double(x.x), double(x.x), fma(double(x.y), double(x.y), sum));
            }
        }
    }
    double inverse;
    if constexpr (kWarps == 1) {
        const double tot_d = hc_warp_sum_f64(sum);
        inverse            = rsqrt(tot_d * (1.0 / double(Width)) + double(o.epsilon));
    } else {
        __shared__ double sums_d[Rows][kWarps], inverses[Rows];
        const int warp = tid / common::kWarpSize, lane = tid % common::kWarpSize;
        sum = hc_warp_sum_f64(sum);
        if (lane == 0) sums_d[local_row][warp] = sum;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            double tot_d = 0.0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) tot_d += sums_d[local_row][w];
            inverses[local_row] = rsqrt(tot_d * (1.0 / double(Width)) + double(o.epsilon));
        }
        __syncthreads();
        inverse = inverses[local_row];
    }
#pragma unroll
    for (int v = 0; v < kSlots; ++v) {
        const int d = tid + v * Block;
        if (d < kVectors) {
            const auto weight_bits = static_cast<const uint4*>(o.weight)[s * kVectors + d];
            const auto weight      = common::load_vec<common::Bf16x8Pack>(&weight_bits);
            common::Bf16x8Pack normalized;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                normalized.pair[i] = normalize_pair(values[v].pair[i], weight.pair[i], inverse);
            }
            if constexpr (Kind != Form::GroupedNorm)
                static_cast<uint4*>(o.residual)[row * kVectors + d] =
                    common::load_vec<uint4>(&values[v]);
            static_cast<uint4*>(o.normalized)[row * kVectors + d] =
                common::load_vec<uint4>(&normalized);
        }
    }
}
} // namespace ninfer::ops::detail::hc
