#pragma once

#include "cuda_bridge.h"
#include "common/moe/planner.h"
#include "ninfer/ops/moe/routing.h"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::v100::moe {

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const MoeRoutingInputs& weights, std::int32_t* out_ids,
                         float* out_weights, float* out_shared_gate, DeviceValidity validity,
                         float* scratch_scores, cudaStream_t stream,
                         std::int32_t max_split_k = 1);

void launch_pack_token_packet(const __nv_bfloat16* x, const std::int32_t* route_ids,
                              const float* route_weights, std::int32_t tokens,
                              std::int32_t hidden, std::int32_t top_k,
                              const common::MoeTokenPacketLayout& layout,
                              float nvfp4_input_scale, DeviceValidity validity,
                              std::byte* out_packets, cudaStream_t stream);

void launch_unpack_token_packet(const std::byte* packets, std::int32_t tokens,
                                std::int32_t hidden, std::int32_t top_k,
                                const common::MoeTokenPacketLayout& layout,
                                float nvfp4_input_scale, std::int32_t* out_ids,
                                float* out_weights, __nv_bfloat16* out_x_bf16,
                                std::uint8_t* out_qcodes, void* out_qscales,
                                cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
