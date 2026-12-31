#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/moe/types.h"
#include "targets/v100/moe/core/grouping.cuh"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::moe {

struct IntMoeScratch {
    GroupedRoutingBuffers grp{};
    float* mid_fp32         = nullptr; // Small-T direct: [I, A] FP32
    __nv_bfloat16* mid_bf16 = nullptr; // Grouped HMMA: [I, A] BF16
    float* routed_sum       = nullptr; // Grouped HMMA: [H, T] FP32
};

void launch_int_routed_moe(const __nv_bfloat16* x, std::int32_t tokens, const RoutedMoeSpec& spec,
                           const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                           const float* route_weights, DeviceSubset subset, DeviceValidity validity,
                           MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                           const float* shared_coeff, const void* residual, void* out,
                           DType out_dtype, MoeEpilogue epilogue, const IntMoeScratch& sc,
                           cudaEvent_t shared_ready, cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
