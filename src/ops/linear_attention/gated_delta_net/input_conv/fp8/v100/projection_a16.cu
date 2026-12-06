#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/linear/kernels/volta/tiled.cuh"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {

void launch_matrix(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                   cudaStream_t stream) {
    launch_volta_linear<2, 32>(
        fp8_a16_operands(x, weight),
        LinearBf16SegmentedOutput<kChannels, kValueRows>{static_cast<__nv_bfloat16*>(qkv.data),
                                                         static_cast<__nv_bfloat16*>(z.data)},
        LinearIdentityEpilogue{}, stream);
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
