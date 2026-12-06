#pragma once

#include "core/platform.h"
#if NINFER_TARGET_V100

#    include "core/arena.h"
#    include "core/device.h"
#    include "core/record_view.h"
#    include "core/tensor.h"
#    include "core/weight.h"
#    include "ninfer/ops/gdn_input_proj.h"
#    include "ninfer/ops/projection_weights.h"

#    include <cstddef>
#    include <cstdint>
#    include <span>

namespace ninfer::ops {

inline constexpr std::int32_t kVoltaGmMaxTokens = 16;

inline constexpr std::size_t volta_gm_buffer_bytes(std::int32_t k, std::int32_t tokens) {
    const std::size_t padded = tokens <= 8 ? 8 : 16;
    return padded * static_cast<std::size_t>(k) * 2;
}

inline bool volta_gm_weight_supported(const Weight& w) {
    return w.layout == QuantLayout::VoltaQpn &&
           (w.qtype == QType::NVFP4 || w.qtype == QType::FP8_E4M3FN_ROW_BF16);
}

inline bool volta_gdn_control_supported(const ProjectionWeights& control) {
    if (const auto* single = std::get_if<SingleProjectionWeight>(&control)) {
        const auto& w = single->weight;
        return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.n == 96 &&
               w.k == 5120;
    }
    const auto& pair = std::get<PairedProjectionWeights>(control);
    return pair.first.weight.qtype == QType::BF16 &&
           pair.first.weight.layout == QuantLayout::Contiguous && pair.first.weight.n == 48 &&
           pair.first.weight.k == 5120 && pair.second.weight.qtype == QType::BF16 &&
           pair.second.weight.layout == QuantLayout::Contiguous && pair.second.weight.n == 48 &&
           pair.second.weight.k == 5120;
}

// Fused offset RMSNorm (D=5120, T<=16) emitting GroupMajor FP16 directly.
void volta_rmsnorm_offset_to_gm(const Tensor& x, const Tensor& weight, float eps, void* out_gm,
                                CudaExecutionView execution);

// Fused sigmoid_mul (K%16==0, T<=16) emitting GroupMajor FP16 directly.
void volta_sigmoid_mul_to_gm(const Tensor& gate, const Tensor& x, void* out_gm,
                             CudaExecutionView execution);

// Fused SiLU-gated RMSNorm (head_dim=128, heads=48 -> K=6144, T<=16) emitting GroupMajor FP16.
void volta_silu_gated_rmsnorm_to_gm(const Tensor& o, const Tensor& weight, const Tensor& z,
                                    float eps, void* out_gm, CudaExecutionView execution);

// Fused high-occupancy GDN input RMSNorm + a/b control projection (D=5120, H=48, T<=16)
// emitting GroupMajor FP16 normalized hidden alongside g and beta.
void volta_gdn_norm_control_to_gm(const Tensor& residual, const Tensor& norm_weight, float eps,
                                  const ProjectionWeights& control, const Tensor& a_log,
                                  const Tensor& dt_bias, void* out_gm, Tensor& g, Tensor& beta,
                                  CudaExecutionView execution);

// Volta QPN linear projection consuming GroupMajor FP16 into 1..4 segmented BF16 outputs.
void volta_linear_gm_projection(const void* gm_x, std::int32_t k, std::int32_t tokens,
                                const Weight& w, std::span<const Tensor> outputs,
                                CudaExecutionView execution);

// Volta QPN SwiGLU consuming GroupMajor FP16 and emitting GroupMajor FP16 directly for down-proj.
void volta_linear_gm_swiglu_to_gm(const void* gm_x, std::int32_t k, std::int32_t tokens,
                                  const Weight& w, void* out_gm, CudaExecutionView execution);

// Volta QPN residual-add projection consuming GroupMajor FP16 into BF16 residual.
void volta_linear_gm_add(const void* gm_x, std::int32_t k, std::int32_t tokens, const Weight& w,
                         Tensor& residual, CudaExecutionView execution);

// Volta GroupMajor GDN qkvz projection + parallel conv record/update.
void volta_gdn_gm_input_proj_conv_record(const void* gm_x, std::int32_t k, std::int32_t width,
                                         std::int32_t batch, const Weight& qkvz,
                                         const Tensor& conv_weight, ConstStateFieldView source,
                                         const Tensor& valid_columns, Tensor& conv_record,
                                         GdnConvOutputs out, CudaExecutionView execution);

void volta_gdn_gm_input_proj_conv_update(const void* gm_x, std::int32_t k, std::int32_t width,
                                         std::int32_t batch, const Weight& qkvz,
                                         const Tensor& conv_weight, ConstStateFieldView source,
                                         StateFieldView destination, const Tensor& valid_columns,
                                         GdnConvOutputs out, MemoryArena& workspace,
                                         CudaExecutionView execution);

// Load-time in-place prepacking of Q8/Q4 RowSplit and FP8 RowScale weights into VoltaQpn layout.
void volta_prepack_q8_qpn(Weight& weight, CudaExecutionView execution);
void volta_prepack_q4_qpn(Weight& weight, CudaExecutionView execution);
void volta_prepack_fp8_qpn(Weight& weight, CudaExecutionView execution);

// Stage [K, tokens] BF16 (K%16==0, 1<=tokens<=16) into stream-local GroupMajor FP16 scratch.
// Returns nullptr if staging is unavailable (e.g., unsupported K or uninitialized during capture).
const void* volta_stage_bf16_to_gm(const void* bf16_x, std::int32_t k, std::int32_t tokens,
                                   cudaStream_t stream);

} // namespace ninfer::ops

#endif
