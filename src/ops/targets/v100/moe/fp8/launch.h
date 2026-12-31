#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/moe/types.h"
#include "targets/v100/moe/core/grouping.cuh"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::moe {

struct Fp8MoeScratch {
    GroupedRoutingBuffers grp{};
    float* mid_fp32         = nullptr; // Small-T direct & force_a16: [I, A] FP32
    __nv_bfloat16* mid_bf16 = nullptr; // Grouped AllowA8: [I, A] BF16
    std::uint8_t* in_codes  = nullptr; // MXFP8 AllowA8 (when !has_preq_a8): [H, T]
    std::uint8_t* in_scales = nullptr; // MXFP8 AllowA8 (when !has_preq_a8): [H/32, T] UE8M0
    float* routed_sum       = nullptr; // [H, T] FP32
};

void launch_fp8_routed_moe(const __nv_bfloat16* x_bf16, const PreQuantizedInput& preq,
                           std::int32_t tokens, const RoutedMoeSpec& spec,
                           const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                           const float* route_weights, DeviceSubset subset, DeviceValidity validity,
                           MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                           const float* shared_coeff, const void* residual, void* out,
                           DType out_dtype, MoeEpilogue epilogue, bool force_a16,
                           const Fp8MoeScratch& sc, cudaEvent_t shared_ready, cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
