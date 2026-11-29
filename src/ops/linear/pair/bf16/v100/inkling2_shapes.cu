#include "ops/linear/pair/bf16/launch.cuh"
#include "ops/linear/pair/bf16/rtx5090/small_launch.cuh"
#include "ops/linear/pair/dispatch.h"
#include "ops/linear/projection/bf16/v100/inkling2_schedules.cuh"

namespace ninfer::ops::detail {
namespace {

template <bool SmallN>
void launch_pair_k2304(const Tensor& x0, const Tensor& x1, const Weight& w0, const Weight& w1,
                       Tensor& y0, Tensor& y1, cudaStream_t stream) {
    using S      = v100_bf16::Schedules<2304, SmallN>;
    const auto a = bf16_a16_operands(x0, w0), b = bf16_a16_operands(x1, w1);
    const LinearBf16Output first{static_cast<__nv_bfloat16*>(y0.data), a.rows};
    const LinearBf16Output second{static_cast<__nv_bfloat16*>(y1.data), b.rows};
    if (a.tokens == 1) return launch_bf16_pair_gemv<typename S::Gemv>(a, b, first, second, stream);
    if (a.tokens <= 8)
        return launch_bf16_pair_sliced<typename S::Sliced8>(a, b, first, second, stream);
    if (a.tokens <= 32)
        return launch_bf16_pair_sliced<typename S::Sliced16>(a, b, first, second, stream);
    return launch_bf16_pair_mma<typename S::Mma, LinearIdentityEpilogue>(a, b, first, second,
                                                                         stream);
}

} // namespace

void launch_bf16_pair_n32_k2304(const Tensor& x0, const Tensor& x1, const Weight& w0,
                                const Weight& w1, Tensor& y0, Tensor& y1, cudaStream_t stream) {
    launch_pair_k2304<true>(x0, x1, w0, w1, y0, y1, stream);
}

void launch_bf16_pair_n1024_k2304(const Tensor& x0, const Tensor& x1, const Weight& w0,
                                  const Weight& w1, Tensor& y0, Tensor& y1, cudaStream_t stream) {
    launch_pair_k2304<false>(x0, x1, w0, w1, y0, y1, stream);
}

} // namespace ninfer::ops::detail
