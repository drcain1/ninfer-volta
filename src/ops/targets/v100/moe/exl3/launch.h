#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/moe/types.h"
#include "targets/v100/moe/core/grouping.cuh"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::moe {

struct Exl3MoeScratch {
    GroupedRoutingBuffers grp{};
    __half* mid_had   = nullptr; // [I, A] FP16 Hadamard-transformed down input
    float* routed_sum = nullptr; // [H, T] FP32
};

void launch_exl3_routed_moe(const __nv_bfloat16* x, std::int32_t tokens, const RoutedMoeSpec& spec,
                            const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                            const float* route_weights, DeviceSubset subset,
                            DeviceValidity validity, MoeHitCounter hit_counter,
                            const __nv_bfloat16* shared_out, const float* shared_coeff,
                            const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                            const Exl3MoeScratch& sc, cudaEvent_t shared_ready,
                            cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
