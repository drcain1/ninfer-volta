#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/moe/types.h"
#include "targets/v100/moe/core/grouping.cuh"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::moe {

struct Nvfp4MoeScratch {
    GroupedRoutingBuffers grp{};
    float* mid_fp32               = nullptr; // A16 path: [I, A] FP32
    std::uint8_t* in_codes        = nullptr; // A4 uniform path: [H/2, T]
    std::uint8_t* in_scales       = nullptr; // A4 uniform path: [H/16, T]
    std::uint8_t* gathered_codes  = nullptr; // A4 per-assignment path: [H/2, A]
    std::uint8_t* gathered_scales = nullptr; // A4 per-assignment path: [scale_stride, A]
    std::uint8_t* mid_codes       = nullptr; // A4 path: [I/2, A]
    std::uint8_t* mid_scales      = nullptr; // A4 path: [I/16, A]
    float* routed_sum             = nullptr; // [H, T] FP32
};

void launch_nvfp4_routed_moe(const __nv_bfloat16* x_bf16, const PreQuantizedInput& preq,
                             std::int32_t tokens, const RoutedMoeSpec& spec,
                             const MoeExpertsView& experts, const std::int32_t* route_ids,
                             const float* route_weights, DeviceSubset subset,
                             DeviceValidity validity, MoeHitCounter hit_counter,
                             const __nv_bfloat16* shared_out, const float* shared_coeff,
                             const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                             bool force_a16, const Nvfp4MoeScratch& sc, cudaEvent_t shared_ready,
                             cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
