#include "ops/linear/bias/bf16_launch.cuh"
#include "ops/linear/bias/dispatch.h"
#include "ops/linear/kernels/bf16/bf16_a16_volta_hmma.cuh"
#include "ops/linear/projection/bf16/v100/inkling2_schedules.cuh"

namespace ninfer::ops::detail::linear_bias {
namespace {

void launch_v100_bias_hmma(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
                           cudaStream_t stream) {
    launch_bf16_volta_hmma(bf16_a16_operands(x, w),
                           LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                           LinearBiasEpilogue{static_cast<const __nv_bfloat16*>(bias.data)},
                           stream);
}

template <int K>
Launch select_v100_bias(int columns) {
    if (columns == 1) return linear_bias::gemv<typename v100_bf16::Schedules<K>::Gemv>;
    return launch_v100_bias_hmma;
}

} // namespace

Launch select_n768_k2304(int columns) { return select_v100_bias<2304>(columns); }
Launch select_n1024_k1024(int columns) { return select_v100_bias<1024>(columns); }
Launch select_n4096_k1024(int columns) { return select_v100_bias<1024>(columns); }
Launch select_n1024_k4096(int columns) { return select_v100_bias<4096>(columns); }

} // namespace ninfer::ops::detail::linear_bias
