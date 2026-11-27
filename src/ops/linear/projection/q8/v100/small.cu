#include "ops/linear/projection/q8/v100/small.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/volta/q8_qpn.cuh"

namespace ninfer::ops::detail {
void launch_q8_volta_eight_tokens(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream) {
    launch_volta_q8_qpn<false>(x, w, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                               LinearIdentityEpilogue{}, stream);
}
} // namespace ninfer::ops::detail
