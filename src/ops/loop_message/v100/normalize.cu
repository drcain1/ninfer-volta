#include "ops/loop_message/rtx5090/kernel.cuh"
#include "core/pdl.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::loop_message {
namespace {

constexpr int kNormalizeThreads = 256;

__global__ void normalize_chunk(Chunk a) {
    const int row   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int Tiles = a.sum_tiles;
    const Token token(a, row);
    pdl::wait_for_dependencies();
    __shared__ float scale;
    if (tid < 32) {
        const float inverse = tile_inverse_rms(a.sums + row * Tiles, Tiles,
                                               a.blended + row * kHidden, kHidden, a.args.norm_eps);
        if (tid == 0) scale = inverse;
    }
    __syncthreads();
    const auto* blended = reinterpret_cast<const float4*>(a.blended + row * kHidden);
    for (int i = tid; i < kHidden / 4; i += kNormalizeThreads) {
        const auto v      = blended[i];
        const auto* gamma = reinterpret_cast<const __nv_bfloat162*>(token.gamma) + i * 2;
        const auto g0 = __bfloat1622float2(gamma[0]), g1 = __bfloat1622float2(gamma[1]);
        auto* out = reinterpret_cast<__nv_bfloat162*>(token.out) + i * 2;
        out[0]    = __floats2bfloat162_rn(v.x * scale * g0.x, v.y * scale * g0.y);
        out[1]    = __floats2bfloat162_rn(v.z * scale * g1.x, v.w * scale * g1.y);
    }
}

} // namespace

void launch_normalize(Chunk a, cudaStream_t stream) {
    const auto rows = unsigned(a.tokens * a.streams);
    CUDA_CHECK(pdl::launch_dependent({rows, kNormalizeThreads, 0, stream}, normalize_chunk, a));
}

void launch_prefill(Chunk, Route, cudaStream_t) {
    throw std::logic_error("loop_message_blend_rmsnorm: prefill chunk route unused on V100");
}

void launch_cluster_prefill(Arguments, Route, cudaStream_t) {
    throw std::logic_error("loop_message_blend_rmsnorm: cluster route unsupported on V100");
}

} // namespace ninfer::ops::detail::loop_message
