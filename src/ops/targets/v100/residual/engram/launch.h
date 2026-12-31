#pragma once

#include "common/residual/engram_operands.h"

#include <cuda_runtime_api.h>

namespace ninfer::ops::v100::residual::engram {

void launch_dequant(const Tensor& packed, Tensor& out, common::ValidatedEngramDequant shape,
                    cudaStream_t stream);

void launch_gated_residual(const Tensor& key, const Tensor& value, const Tensor& weight,
                           const Tensor& residual, const Tensor& mask, EngramGateParams params,
                           Tensor& out, common::ValidatedEngramGatedResidual shape,
                           cudaStream_t stream);

} // namespace ninfer::ops::v100::residual::engram
