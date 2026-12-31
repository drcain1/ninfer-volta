#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/moe/types.h"
#include "targets/v100/moe/core/types.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::v100::moe {

#if defined(__CUDACC__)

// Identity epilogue for masked tokens. Avoid floating-point conversion of the residual
// (preserving raw bit patterns including NaN payloads and -0.0) and leave in-place sums alone.
__device__ __forceinline__ void store_inactive(std::int64_t idx, const void* residual, void* out,
                                               DType dtype, MoeEpilogue epilogue) {
    const bool add = (epilogue == MoeEpilogue::AddResidual);
    if (add && (!residual || residual == out)) { return; }
    if (dtype == DType::BF16) {
        static_cast<std::uint16_t*>(out)[idx] =
            add ? static_cast<const std::uint16_t*>(residual)[idx] : std::uint16_t{0};
    } else {
        static_cast<std::uint32_t*>(out)[idx] =
            add ? static_cast<const std::uint32_t*>(residual)[idx] : std::uint32_t{0};
    }
}

__device__ __forceinline__ void store_epilogue_elem(std::int64_t idx, float val,
                                                    const __nv_bfloat16* shared_out,
                                                    const float* shared_coeff, std::int32_t t,
                                                    const void* residual, void* out,
                                                    DType out_dtype, MoeEpilogue epilogue) {
    if (shared_out) {
        const float sh = __bfloat162float(shared_out[idx]);
        val += shared_coeff ? (sh * shared_coeff[t]) : sh;
    }
    if (epilogue == MoeEpilogue::AddResidual) {
        const void* rptr = residual ? residual : out;
        if (out_dtype == DType::BF16) {
            val += __bfloat162float(static_cast<const __nv_bfloat16*>(rptr)[idx]);
        } else {
            val += static_cast<const float*>(rptr)[idx];
        }
    }
    if (out_dtype == DType::BF16) {
        static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(val);
    } else {
        static_cast<float*>(out)[idx] = val;
    }
}

#endif // defined(__CUDACC__)

void launch_zero_fp32_buffer(float* ptr, std::size_t count, cudaStream_t stream);

void launch_combine_contributions(const float* contributions, const std::int32_t* route_ids,
                                  const float* route_weights, DeviceSubset subset,
                                  const __nv_bfloat16* shared_out, const float* shared_coeff,
                                  const void* residual, void* out, DType out_dtype,
                                  MoeEpilogue epilogue, DeviceValidity validity,
                                  std::int32_t hidden, std::int32_t tokens, std::int32_t top_k,
                                  cudaStream_t stream);

void launch_finalize_routed_sum(const float* routed_sum, const __nv_bfloat16* shared_out,
                                const float* shared_coeff, const void* residual, void* out,
                                DType out_dtype, MoeEpilogue epilogue, DeviceValidity validity,
                                std::int32_t hidden, std::int32_t tokens, cudaStream_t stream);

void launch_epilogue_only(const __nv_bfloat16* shared_out, const float* shared_coeff,
                          const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                          DeviceValidity validity, std::int32_t hidden, std::int32_t tokens,
                          cudaStream_t stream);

// Decode opaque quantized ActivationPacket storage into contiguous BF16 [K, T] when bf16_view is
// absent (e.g., opaque-only FP8_ROW/FP8_BLOCK/MXFP8/NVFP4 packets used by shared experts).
void launch_decode_activation_packet_to_bf16(std::uint32_t runtime_kind,
                                             const std::uint8_t* codes, const void* scales,
                                             float nvfp4_divisor, std::int32_t k,
                                             std::int32_t tokens, __nv_bfloat16* out_bf16,
                                             cudaStream_t stream);

} // namespace ninfer::ops::v100::moe
