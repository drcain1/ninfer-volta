#pragma once

#include "ninfer/ops/gdn_input_conv.h"
#include "ops/linear_attention/gated_delta_net/control/operands.h"
#include "ops/linear_attention/gated_delta_net/input_conv/operands.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail::gdn_v100 {

void launch_qpn_conv_control(const Tensor& x, const Weight& input_weight, const Tensor& conv,
                             ConstStateFieldView source, GdnConvDestination destination,
                             const Tensor& valid, GdnConvOutputs out,
                             const gdn_control::Weights& control_weights, GdnConvControl control,
                             gdn_input::Batch batch, cudaStream_t stream);

} // namespace ninfer::ops::detail::gdn_v100
