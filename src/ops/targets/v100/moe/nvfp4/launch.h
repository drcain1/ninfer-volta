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
    bool use_volta_w4a16          = false;
    float* mid_fp32               = nullptr; // A16 / direct small-T path: [I, A] FP32
    std::uint16_t* x_fp16         = nullptr; // Volta W4A16 path: [H, T] K8-permuted FP16
    float* x_scale                = nullptr; // Volta W4A16 path: [T]
    std::uint8_t* x_fallback      = nullptr; // Volta W4A16 path: [T]
    std::uint16_t* product_fp16   = nullptr; // Volta W4A16 path: [I, A] K8-permuted FP16
    unsigned* prod_max            = nullptr; // Volta W4A16 path: [A]
    unsigned* any_fb              = nullptr; // Volta W4A16 path: [1]
    float* det_contrib            = nullptr; // Volta W4A16 T<=16 deterministic [H, A] FP32
    std::uint8_t* in_codes        = nullptr; // A4 uniform path: [H/2, T]
    std::uint8_t* in_scales       = nullptr; // A4 uniform path: [H/16, T]
    std::uint8_t* gathered_codes  = nullptr; // A4 per-assignment path: [H/2, A]
    std::uint8_t* gathered_scales = nullptr; // A4 per-assignment path: [scale_stride, A]
    std::uint8_t* mid_codes       = nullptr; // A4 path: [I/2, A]
    std::uint8_t* mid_scales      = nullptr; // A4 path: [I/16, A]
    float* routed_sum             = nullptr; // [H, T] FP32
};

[[nodiscard]] constexpr bool use_volta_w4a16_direct_small_t(std::int32_t tokens,
                                                            std::int32_t hidden,
                                                            std::int32_t intermediate,
                                                            std::int32_t top_k) noexcept {
    return tokens >= 1 && tokens <= 4 && hidden == 2048 && intermediate == 512 && top_k == 8;
}

[[nodiscard]] bool can_use_volta_w4a16_nvfp4(const __nv_bfloat16* x_bf16,
                                             const PreQuantizedInput& preq,
                                             const RoutedMoeSpec& spec,
                                             const MoeExpertsView& experts) noexcept;

void launch_v100_nvfp4_w4a16(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                             const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                             const std::int32_t* route_ids, const float* route_weights,
                             DeviceSubset subset, DeviceValidity validity,
                             MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                             const float* shared_coeff, const void* residual, void* out,
                             DType out_dtype, MoeEpilogue epilogue, const Nvfp4MoeScratch& sc,
                             cudaEvent_t shared_ready, cudaStream_t stream);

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
