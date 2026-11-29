#include "ops/linear/projection/bf16/v100/inkling2_schedules.cuh"
#include "ops/linear/split/bf16/launch.cuh"
#include "ops/linear/split/dispatch.h"

namespace ninfer::ops::detail::linear_split {
namespace {

template <class Output>
struct Bf16SplitBiasRoutes {
    Bf16A16Operands operands;
    Output output;
    LinearBiasEpilogue epilogue;
    cudaStream_t stream;

    template <class S>
    void gemv() const {
        launch_bf16_a16_gemv<S>(operands, output, epilogue, stream);
    }

    template <class S>
    void sliced() const {
        launch_bf16_a16_sliced_k_mma<S>(operands, output, epilogue, stream);
    }

    template <class S>
    void mma() const {
        launch_bf16_a16_mma<S>(operands, output, epilogue, stream);
    }
};

void launch_n2048_k2304(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                        cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<1024, 1024>;
    const Output output{
        {static_cast<__nv_bfloat16*>(out[0].data), static_cast<__nv_bfloat16*>(out[1].data)}};
    v100_bf16::Schedules<2304>::select(
        x.ne[1], Bf16SplitRoutes<Output>{bf16_a16_operands(x, weights.first), output, stream});
}

void launch_n5120_k2304(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                        cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<1024, 1024, 3072>;
    const Output output{{static_cast<__nv_bfloat16*>(out[0].data),
                         static_cast<__nv_bfloat16*>(out[1].data),
                         static_cast<__nv_bfloat16*>(out[2].data)}};
    v100_bf16::Schedules<2304>::select(
        x.ne[1], Bf16SplitRoutes<Output>{bf16_a16_operands(x, weights.first), output, stream});
}

void launch_n6528_k2304(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                        cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<3072, 3072, 384>;
    const Output output{{static_cast<__nv_bfloat16*>(out[0].data),
                         static_cast<__nv_bfloat16*>(out[1].data),
                         static_cast<__nv_bfloat16*>(out[2].data)}};
    v100_bf16::Schedules<2304>::select(
        x.ne[1], Bf16SplitRoutes<Output>{bf16_a16_operands(x, weights.first), output, stream});
}

void launch_n8576_k2304(const Tensor& x, Weights weights, std::span<const Tensor> out, MemoryArena*,
                        cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<1024, 1024, 3072, 3072, 384>;
    const Output output{
        {static_cast<__nv_bfloat16*>(out[0].data), static_cast<__nv_bfloat16*>(out[1].data),
         static_cast<__nv_bfloat16*>(out[2].data), static_cast<__nv_bfloat16*>(out[3].data),
         static_cast<__nv_bfloat16*>(out[4].data)}};
    v100_bf16::Schedules<2304>::select(
        x.ne[1], Bf16SplitRoutes<Output>{bf16_a16_operands(x, weights.first), output, stream});
}

void launch_n3072_k1024_bias(const Tensor& x, const Weight& weight, const Tensor& bias,
                             std::span<const Tensor> outputs, LinearPolicy, MemoryArena*,
                             cudaStream_t stream) {
    using Output = LinearBf16SegmentedOutput<1024, 1024, 1024>;
    const Output output{{static_cast<__nv_bfloat16*>(outputs[0].data),
                         static_cast<__nv_bfloat16*>(outputs[1].data),
                         static_cast<__nv_bfloat16*>(outputs[2].data)}};
    const auto operands = bf16_a16_operands(x, weight);
    v100_bf16::Schedules<1024>::select(
        operands.tokens,
        Bf16SplitBiasRoutes<Output>{
            operands, output, {static_cast<const __nv_bfloat16*>(bias.data)}, stream});
}

} // namespace

const SplitShape kBf16SplitN2048K2304{2048, 2304, kSplitRows<1024, 1024>, launch_n2048_k2304};
const SplitShape kBf16SplitN5120K2304{5120, 2304, kSplitRows<1024, 1024, 3072>, launch_n5120_k2304};
const SplitShape kBf16SplitN6528K2304{6528, 2304, kSplitRows<3072, 3072, 384>, launch_n6528_k2304};
const SplitShape kBf16SplitN8576K2304{8576, 2304, kSplitRows<1024, 1024, 3072, 3072, 384>,
                                      launch_n8576_k2304};
const SplitBiasShape kBf16SplitBiasN3072K1024{3072, 1024, kSplitRows<1024, 1024, 1024>,
                                              launch_n3072_k1024_bias};

} // namespace ninfer::ops::detail::linear_split
