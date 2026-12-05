#include "ops/linear/kernels/volta/prepared.h"
#include "ops/linear/kernels/volta/tiled.cuh"
#include "ops/linear/split/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail::linear_split {
namespace {
template <int Rows, int Input, int... Segments>
std::size_t capacity(LinearPolicy, std::int32_t, std::int32_t last) {
    return volta_linear_capacity(Rows, Input, last);
}

template <int Rows, int Input, int... Segments>
void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs,
            MemoryArena* workspace, cudaStream_t stream) {
    if (workspace) {
        auto scope = workspace->scope();
        return volta_linear_projection(
            x, weights.first, outputs,
            allocate_volta_linear(*workspace, weights.first.n, weights.first.k, x.ne[1]), stream);
    }
    if (weights.first.layout == QuantLayout::VoltaQpn)
        throw std::invalid_argument("Volta-packed split requires caller workspace");
    LinearBf16SegmentedOutput<Segments...> out{};
    for (std::size_t i = 0; i < sizeof...(Segments); ++i)
        out.data[i] = static_cast<__nv_bfloat16*>(outputs[i].data);
    launch_volta_linear<2, 32, false, 1>(fp8_a16_operands(x, weights.first), out,
                                         LinearIdentityEpilogue{}, stream);
}
} // namespace

const SplitShape kFp8SplitN9856K2048{
    9856, 2048, kSplitRows<512, 512, 128, 4096, 4096, 512>,
    launch<9856, 2048, 512, 512, 128, 4096, 4096, 512>,
    capacity<9856, 2048, 512, 512, 128, 4096, 4096, 512>};

const SplitShape kFp8SplitN1152K2048{1152, 2048, kSplitRows<512, 512, 128>,
                                     launch<1152, 2048, 512, 512, 128>,
                                     capacity<1152, 2048, 512, 512, 128>};

const SplitShape kFp8SplitN12288K2048{12288, 2048, kSplitRows<8192, 4096>,
                                      launch<12288, 2048, 8192, 4096>,
                                      capacity<12288, 2048, 8192, 4096>};
} // namespace ninfer::ops::detail::linear_split
