#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"

#include <stdexcept>

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {

void launch_a8(const Tensor& /*x*/, const Weight& /*weight*/, Tensor& /*qkv*/, Tensor& /*z*/,
               Fp8A8Workspace /*workspace*/, cudaStream_t /*stream*/) {
    throw std::logic_error("gdn_fp8_n12288_k2048: FP8 A8 path unsupported on V100");
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
