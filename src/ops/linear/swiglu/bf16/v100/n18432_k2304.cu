#include "ops/linear/kernels/bf16/bf16_a16_volta_hmma.cuh"
#include "ops/linear/swiglu/bf16/paired.cuh"
#include "ops/linear/swiglu/dispatch.h"

namespace ninfer::ops::detail {
namespace {

constexpr int kInputRows    = 2304;
constexpr int kIntermediate = 9216;

struct V100SwiGluPairEpilogue {
    SwiGluProduct product;

    template <class Output>
    __device__ __forceinline__ void apply_pair(Output out, int row, int token, float gate,
                                               float up) const {
        out.store(row, token, swiglu_product(product, row, gate, up));
    }
};

} // namespace

void launch_bf16_swiglu_n18432_k2304(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(y.data), kIntermediate};
    if (p.tokens == 1) {
        swiglu_bf16_paired_gemv<kInputRows, kIntermediate>
            <<<kIntermediate / 4, 128, 0, stream>>>(p.x, p.weight, out, SwiGluProduct{});
        CUDA_CHECK(cudaGetLastError());
    } else {
        launch_bf16_volta_hmma<true>(p, out, V100SwiGluPairEpilogue{}, stream);
    }
}

} // namespace ninfer::ops::detail
