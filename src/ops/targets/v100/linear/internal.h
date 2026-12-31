#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/grouped_linear.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "common/linear/split_plan.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::v100 {

inline constexpr std::int32_t kLinearRowStrip   = 2048;
inline constexpr std::int32_t kLinearTokenStrip = 2048;

[[nodiscard]] bool is_supported_linear_qtype(QType qtype, QuantLayout layout) noexcept;
void require_supported_linear_qtype(QType qtype, QuantLayout layout, const char* op_name);
void require_supported_linear_geometry(QType qtype, QuantLayout layout, std::int32_t n,
                                       std::int32_t k, const char* op_name);

// Workspace capacity calculators (monotone in tokens).
[[nodiscard]] std::size_t v100_linear_ws_bytes(QType qtype, QuantLayout layout, std::int32_t n,
                                               std::int32_t k, std::int32_t max_tokens);
[[nodiscard]] std::size_t v100_swiglu_ws_bytes(QType qtype, QuantLayout layout,
                                               std::int32_t gate_up_rows, std::int32_t k,
                                               std::int32_t max_tokens);
[[nodiscard]] std::size_t v100_candidates_ws_bytes(QType qtype, QuantLayout layout, std::int32_t n,
                                                   std::int32_t k, const CandidateSpec& spec,
                                                   std::int32_t max_tokens);
[[nodiscard]] std::size_t v100_grouped_ws_bytes(QType qtype, QuantLayout layout,
                                                std::int32_t groups, std::int32_t n_per_group,
                                                std::int32_t k_per_group,
                                                std::int32_t max_tokens);

// Resolve ActivationPacket to a contiguous Device BF16 [K, T] tensor, using workspace if needed.
// If pkt.bf16_view is present and valid, returns it directly (zero copy/overhead).
// Otherwise decodes pkt.opaque_storage (FP8_ROW/MXFP8/FP8_BLOCK/NVFP4*) into workspace.
[[nodiscard]] Tensor resolve_packet_as_bf16(const ActivationPacket& pkt, WorkspaceArena& workspace,
                                            int device_id, cudaStream_t stream,
                                            const char* op_name);

// Emit BF16 [K, T] tensor into a pre-planned ActivationPacket (used by linear_swiglu_to_packet).
void emit_bf16_to_packet(const Tensor& src_bf16, const ActivationPacketPlan& out_plan,
                         ActivationPacket& out_packet, int device_id, cudaStream_t stream,
                         const char* op_name);

// Decode / thin-M fast path (direct GEMV / Volta HMMA.884). Returns true if handled.
[[nodiscard]] bool try_launch_v100_decode_linear(const Tensor& x, const Weight& w, Tensor& out,
                                                 const LinearEpilogue& epilogue,
                                                 WorkspaceArena& workspace, int device_id,
                                                 cudaStream_t stream);

// Direct zero-workspace GEMV for arbitrary token counts (used by pool diagnostics and tiny workspaces).
void launch_v100_direct_gemv_linear(const Tensor& x, const Weight& w, Tensor& out,
                                    const LinearEpilogue& epilogue, int device_id,
                                    cudaStream_t stream);
void launch_v100_direct_gemv_split(const Tensor& x, const Weight& w,
                                   const common::LinearSplitPlan& plan, const Tensor* bias,
                                   int device_id, cudaStream_t stream);
void launch_v100_direct_gemv_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out,
                                    const Tensor* bias, float clamp_limit, int device_id,
                                    cudaStream_t stream);

// Uniform Split-K direct GEMV/GEMM kernel (uses only n * tokens * splits * sizeof(float) workspace).
void launch_v100_splitk_linear(const Tensor& x, const Weight& w, Tensor& out,
                               const LinearEpilogue& epilogue, std::int32_t splits,
                               WorkspaceArena& workspace, int device_id, cudaStream_t stream);

[[nodiscard]] bool try_launch_v100_decode_split(const Tensor& x, const Weight& w,
                                                const common::LinearSplitPlan& plan,
                                                const Tensor* bias, WorkspaceArena& workspace,
                                                int device_id, cudaStream_t stream);

[[nodiscard]] bool try_launch_v100_decode_swiglu(const Tensor& x, const Weight& gate_up_w,
                                                 Tensor& out, const Tensor* bias, float clamp_limit,
                                                 WorkspaceArena& workspace, int device_id,
                                                 cudaStream_t stream);

// General / prefill cuBLAS FP16 Tensor Core GEMM paths (all 14 QTypes, arbitrary shapes).
void launch_v100_cublas_linear(const Tensor& x, const Weight& w, Tensor& out,
                               const LinearEpilogue& epilogue, WorkspaceArena& workspace,
                               int device_id, cudaStream_t stream);

void launch_v100_cublas_split(const Tensor& x, const Weight& w,
                              const common::LinearSplitPlan& plan, const Tensor* bias,
                              WorkspaceArena& workspace, int device_id, cudaStream_t stream);

void launch_v100_cublas_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out,
                               const Tensor* bias, float clamp_limit, WorkspaceArena& workspace,
                               int device_id, cudaStream_t stream);

void launch_v100_grouped_linear(const Tensor& x, const Weight& w, Tensor& out,
                                WorkspaceArena& workspace, int device_id, cudaStream_t stream);

// Candidates (fused Q4/FP8/BF16/MXFP8 single-pass decode + chunked prefill).
void launch_v100_linear_candidates(const Tensor& x, const Weight& w, Tensor& out_keys,
                                   const CandidateSpec& spec, const Tensor* bias,
                                   WorkspaceArena& workspace, int device_id, cudaStream_t stream);

// Packet planning & preparation.
[[nodiscard]] ActivationPacketPlan v100_plan_activation_packet(
    std::span<const ActivationConsumerDesc> consumers, std::int32_t min_tokens,
    std::int32_t max_tokens, ActivationPacketPlanOptions opts);

void v100_prepare_activation_packet(const Tensor& x, const ActivationPacketPlan& plan,
                                    ActivationPacket& out, WorkspaceArena& scratch,
                                    const ExecutionView& exec);

} // namespace ninfer::ops::v100
