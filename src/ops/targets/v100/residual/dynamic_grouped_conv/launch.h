#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/ops/residual/dynamic_grouped_conv.h"

#include <cuda_runtime_api.h>

namespace ninfer::ops::v100::residual {

void launch_dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                                 Tensor& out, DynamicGroupedConvOptions opts, cudaStream_t stream);

} // namespace ninfer::ops::v100::residual
