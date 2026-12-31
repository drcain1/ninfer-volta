#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/moe/types.h"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::moe {

// Evaluates shared expert FFN (any supported V100 MoE weight format on gate_up and down,
// independently) writing contiguous Device BF16 [H, T] to `shared_out`.
// `mid_fp32` must hold at least `tokens * ffn.intermediate` floats.
void launch_v100_shared_expert(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                               const MoeFfnSpec& ffn, const SharedExpertWeights& weights,
                               DeviceValidity validity, float* mid_fp32,
                               __nv_bfloat16* shared_out, cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
