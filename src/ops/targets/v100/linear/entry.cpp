#include "targets/v100/linear/internal.h"
#include "targets/v100/hw_profile.h"

#include "cuda_bridge.h"
#include "common/linear/operands.h"
#include "common/linear/pool_diagnostics.h"
#include "common/linear/split_plan.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/grouped_linear.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::v100 {

bool is_supported_linear_qtype(QType qtype, QuantLayout layout) noexcept {
    for (const auto& f : target_hw::kV100LinearFormats) {
        if (f.qtype == qtype && f.layout == layout) { return true; }
    }
    return false;
}

void require_supported_linear_qtype(QType qtype, QuantLayout layout, const char* op_name) {
    if (!is_supported_linear_qtype(qtype, layout)) {
        throw std::invalid_argument(std::string(op_name) + ": unsupported QType/layout on V100");
    }
}

void require_supported_linear_geometry(QType qtype, QuantLayout layout, std::int32_t n,
                                       std::int32_t k, const char* op_name) {
    require_supported_linear_qtype(qtype, layout, op_name);
    if (n <= 0 || k <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": n and k must be > 0");
    }
    switch (qtype) {
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        if ((k % 64) != 0) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": no eligible kernel (groupwise 64 requires K % 64 == 0)");
        }
        break;
    case QType::Q8_G32_FP16:
        if ((k % 32) != 0) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": no eligible kernel (Q8 requires K % 32 == 0)");
        }
        break;
    case QType::MXFP8:
        if (k < 64 || (k % 32) != 0) {
            throw std::invalid_argument(
                std::string(op_name) +
                ": no eligible kernel for MXFP8 geometry (requires K >= 64 and K % 32 == 0)");
        }
        break;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if ((k % 16) != 0) {
            throw std::invalid_argument(std::string(op_name) +
                                        ": no eligible kernel (NVFP4 requires K % 16 == 0)");
        }
        break;
    default: break;
    }
}

namespace {

void require_packet_compatible_with_weight(const ActivationPacket& pkt, const Weight& w,
                                           ActivationPolicy policy, const char* op_name) {
    if (pkt.bf16_view.data != nullptr) { return; }
    if (w.qtype == QType::BF16 || policy == ActivationPolicy::A16Only) {
        throw std::invalid_argument(
            std::string(op_name) +
            ": activation packet has no bf16_view for BF16/A16Only projection");
    }
}

void run_linear_impl(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                     const ExecutionView& exec, const LinearEpilogue& epilogue) {
    const int dev           = exec.device_id();
    const cudaStream_t strm = cuda_stream_of(exec);
    if (try_launch_v100_decode_linear(x, w, out, epilogue, workspace, dev, strm)) { return; }
    const std::size_t need = v100_linear_ws_bytes(QType::BF16, QuantLayout::Contiguous, w.n, w.k, x.ne[1]);
    if (workspace.remaining_bytes() < need) {
        launch_v100_direct_gemv_linear(x, w, out, epilogue, dev, strm);
        return;
    }
    launch_v100_cublas_linear(x, w, out, epilogue, workspace, dev, strm);
}

void run_split_impl(const Tensor& x, const Weight& w, const common::LinearSplitPlan& plan,
                    const Tensor* bias, WorkspaceArena& workspace, const ExecutionView& exec) {
    const int dev           = exec.device_id();
    const cudaStream_t strm = cuda_stream_of(exec);
    if (try_launch_v100_decode_split(x, w, plan, bias, workspace, dev, strm)) { return; }
    const std::size_t need = v100_linear_ws_bytes(QType::BF16, QuantLayout::Contiguous, w.n, w.k, x.ne[1]);
    if (workspace.remaining_bytes() < need) {
        launch_v100_direct_gemv_split(x, w, plan, bias, dev, strm);
        return;
    }
    launch_v100_cublas_split(x, w, plan, bias, workspace, dev, strm);
}

void run_swiglu_impl(const Tensor& x, const Weight& gate_up_w, Tensor& out, const Tensor* bias,
                     float clamp_limit, WorkspaceArena& workspace, const ExecutionView& exec) {
    const int dev           = exec.device_id();
    const cudaStream_t strm = cuda_stream_of(exec);
    if (try_launch_v100_decode_swiglu(x, gate_up_w, out, bias, clamp_limit, workspace, dev, strm)) {
        return;
    }
    const std::size_t need =
        v100_swiglu_ws_bytes(QType::BF16, QuantLayout::Contiguous, gate_up_w.n, gate_up_w.k, x.ne[1]);
    if (workspace.remaining_bytes() < need) {
        launch_v100_direct_gemv_swiglu(x, gate_up_w, out, bias, clamp_limit, dev, strm);
        return;
    }
    launch_v100_cublas_swiglu(x, gate_up_w, out, bias, clamp_limit, workspace, dev, strm);
}

enum V100PoolKernelId : std::uint32_t {
    kV100KernelGemvNarrow  = 1001U, // bn=1, bm=4 (handles non-aligned m % bm != 0)
    kV100KernelGemvWide    = 1002U, // bn=1, bm=8 (second bn=1 multi-row kernel)
    kV100KernelGemvBatch   = 1003U, // bn=8, bm=4 (thin-M decode)
    kV100KernelSplitK      = 1004U, // Uniform Split-K direct kernel
    kV100KernelCublasTile  = 1005U, // 128x64 cuBLAS FP16 TC (supports Uniform + TailWave Split-K)
    kV100KernelCublasLarge = 1006U, // 128x256 cuBLAS FP16 TC (wide prefill strip)
};

} // namespace
} // namespace ninfer::ops::v100

namespace ninfer::ops {

ActivationPacketPlan plan_activation_packet(std::span<const ActivationConsumerDesc> consumers,
                                            std::int32_t min_tokens, std::int32_t max_tokens,
                                            ActivationPacketPlanOptions opts) {
    return v100::v100_plan_activation_packet(consumers, min_tokens, max_tokens, opts);
}

void prepare_activation_packet(const Tensor& x, const ActivationPacketPlan& plan,
                               ActivationPacket& out, WorkspaceArena& scratch,
                               const ExecutionView& exec) {
    v100::v100_prepare_activation_packet(x, plan, out, scratch, exec);
}

std::size_t linear_workspace_capacity_bytes(QType qtype, QuantLayout layout, std::int32_t n,
                                            std::int32_t k, ActivationPolicy,
                                            std::int32_t min_tokens, std::int32_t max_tokens, bool,
                                            bool) {
    common::validate_token_range(min_tokens, max_tokens, "linear_workspace_capacity_bytes");
    v100::require_supported_linear_geometry(qtype, layout, n, k, "linear_workspace_capacity_bytes");
    return v100::v100_linear_ws_bytes(qtype, layout, n, k, max_tokens);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, ActivationPolicy,
            WorkspaceArena& workspace, const ExecutionView& exec, LinearEpilogue epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear: invalid execution view"); }
    common::validate_linear_operands(x, w, out, epilogue, exec.device_id());
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "linear");
    v100::run_linear_impl(x, w, out, workspace, exec, epilogue);
}

std::size_t linear_pair_workspace_capacity_bytes(QType qtype, QuantLayout layout, std::int32_t n,
                                                 std::int32_t k, ActivationPolicy policy,
                                                 std::int32_t min_tokens, std::int32_t max_tokens,
                                                 bool has_bias, bool has_residual) {
    return linear_workspace_capacity_bytes(qtype, layout, n, k, policy, min_tokens, max_tokens,
                                           has_bias, has_residual);
}

void linear_pair(const Tensor& first_input, const Tensor& second_input, const Weight& first_weight,
                 const Weight& second_weight, Tensor& first_out, Tensor& second_out,
                 ActivationPolicy, WorkspaceArena& workspace, const ExecutionView& exec,
                 LinearEpilogue first_epilogue, LinearEpilogue second_epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear_pair: invalid execution view"); }
    common::validate_linear_pair_operands(first_input, second_input, first_weight, second_weight,
                                          first_out, second_out, first_epilogue, second_epilogue,
                                          exec.device_id());
    v100::require_supported_linear_geometry(first_weight.qtype, first_weight.layout, first_weight.n,
                                            first_weight.k, "linear_pair");
    {
        auto scope = workspace.scope();
        v100::run_linear_impl(first_input, first_weight, first_out, workspace, exec,
                              first_epilogue);
    }
    {
        auto scope = workspace.scope();
        v100::run_linear_impl(second_input, second_weight, second_out, workspace, exec,
                              second_epilogue);
    }
}

void linear(const ActivationPacket& x, const Weight& w, Tensor& out, ActivationPolicy policy,
            WorkspaceArena& workspace, const ExecutionView& exec, LinearEpilogue epilogue) {
    if (!exec.valid()) { throw std::invalid_argument("linear(packet): invalid execution view"); }
    common::validate_linear_packet_operands(x, w, out, epilogue, exec.device_id());
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "linear(packet)");
    v100::require_packet_compatible_with_weight(x, w, policy, "linear(packet)");
    auto scope        = workspace.scope();
    const Tensor x_bf = v100::resolve_packet_as_bf16(x, workspace, exec.device_id(),
                                                     cuda_stream_of(exec), "linear(packet)");
    v100::run_linear_impl(x_bf, w, out, workspace, exec, epilogue);
}

std::size_t linear_split_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                  std::span<const std::int32_t> segment_rows,
                                                  std::int32_t k, ActivationPolicy,
                                                  std::int32_t min_tokens, std::int32_t max_tokens,
                                                  bool) {
    common::validate_token_range(min_tokens, max_tokens, "linear_split_workspace_capacity_bytes");
    const std::int32_t total_n = common::validate_split_widths(segment_rows);
    v100::require_supported_linear_geometry(qtype, layout, total_n, k,
                                            "linear_split_workspace_capacity_bytes");
    return v100::v100_linear_ws_bytes(qtype, layout, total_n, k, max_tokens);
}

void linear_split(const Tensor& x, const Weight& w, std::span<const SplitOutputSlice> outputs,
                  ActivationPolicy, WorkspaceArena& workspace, const ExecutionView& exec,
                  const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_split: invalid execution view"); }
    const auto plan = common::validate_linear_split_operands(x, w, outputs, bias, exec.device_id());
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "linear_split");
    v100::run_split_impl(x, w, plan, bias, workspace, exec);
}

void linear_split(const ActivationPacket& x, const Weight& w,
                  std::span<const SplitOutputSlice> outputs, ActivationPolicy policy,
                  WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) {
        throw std::invalid_argument("linear_split(packet): invalid execution view");
    }
    const auto plan =
        common::validate_linear_split_packet_operands(x, w, outputs, bias, exec.device_id());
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "linear_split(packet)");
    v100::require_packet_compatible_with_weight(x, w, policy, "linear_split(packet)");
    auto scope        = workspace.scope();
    const Tensor x_bf = v100::resolve_packet_as_bf16(x, workspace, exec.device_id(),
                                                     cuda_stream_of(exec), "linear_split(packet)");
    v100::run_split_impl(x_bf, w, plan, bias, workspace, exec);
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                   std::int32_t gate_up_rows, std::int32_t k,
                                                   ActivationPolicy, std::int32_t min_tokens,
                                                   std::int32_t max_tokens, bool) {
    common::validate_token_range(min_tokens, max_tokens, "linear_swiglu_workspace_capacity_bytes");
    if (gate_up_rows <= 0 || (gate_up_rows & 1) != 0) {
        throw std::invalid_argument(
            "linear_swiglu_workspace_capacity_bytes: gate_up_rows must be positive and even");
    }
    v100::require_supported_linear_geometry(qtype, layout, gate_up_rows, k,
                                            "linear_swiglu_workspace_capacity_bytes");
    return v100::v100_swiglu_ws_bytes(qtype, layout, gate_up_rows, k, max_tokens);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out, ActivationPolicy,
                   WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias,
                   float clamp_limit) {
    if (!exec.valid()) { throw std::invalid_argument("linear_swiglu: invalid execution view"); }
    common::validate_linear_swiglu_operands(x, gate_up_w, out, bias, clamp_limit, exec.device_id());
    v100::require_supported_linear_geometry(gate_up_w.qtype, gate_up_w.layout, gate_up_w.n,
                                            gate_up_w.k, "linear_swiglu");
    v100::run_swiglu_impl(x, gate_up_w, out, bias, clamp_limit, workspace, exec);
}

void linear_swiglu(const ActivationPacket& x, const Weight& gate_up_w, Tensor& out,
                   ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec,
                   const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) {
        throw std::invalid_argument("linear_swiglu(packet): invalid execution view");
    }
    common::validate_linear_swiglu_packet_operands(x, gate_up_w, out, bias, clamp_limit,
                                                   exec.device_id());
    v100::require_supported_linear_geometry(gate_up_w.qtype, gate_up_w.layout, gate_up_w.n,
                                            gate_up_w.k, "linear_swiglu(packet)");
    v100::require_packet_compatible_with_weight(x, gate_up_w, policy, "linear_swiglu(packet)");
    auto scope        = workspace.scope();
    const Tensor x_bf = v100::resolve_packet_as_bf16(x, workspace, exec.device_id(),
                                                     cuda_stream_of(exec), "linear_swiglu(packet)");
    v100::run_swiglu_impl(x_bf, gate_up_w, out, bias, clamp_limit, workspace, exec);
}

std::size_t linear_swiglu_to_packet_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t gate_up_rows, std::int32_t k,
    const ActivationPacketPlan&, ActivationPolicy, std::int32_t min_tokens, std::int32_t max_tokens,
    bool) {
    common::validate_token_range(min_tokens, max_tokens,
                                 "linear_swiglu_to_packet_workspace_capacity_bytes");
    if (gate_up_rows <= 0 || (gate_up_rows & 1) != 0) {
        throw std::invalid_argument(
            "linear_swiglu_to_packet_workspace_capacity_bytes: gate_up_rows must be even > 0");
    }
    v100::require_supported_linear_geometry(qtype, layout, gate_up_rows, k,
                                            "linear_swiglu_to_packet_workspace_capacity_bytes");
    const std::size_t mid_bf16 = common::align_up<256>(
        static_cast<std::size_t>(gate_up_rows / 2) * static_cast<std::size_t>(max_tokens) * 2ULL);
    return mid_bf16 + v100::v100_swiglu_ws_bytes(qtype, layout, gate_up_rows, k, max_tokens);
}

void linear_swiglu_to_packet(const Tensor& x, const Weight& gate_up_w,
                             const ActivationPacketPlan& out_plan, ActivationPacket& out_packet,
                             ActivationPolicy, WorkspaceArena& workspace, const ExecutionView& exec,
                             const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) {
        throw std::invalid_argument("linear_swiglu_to_packet: invalid execution view");
    }
    common::validate_linear_swiglu_to_packet_operands(x, gate_up_w, out_plan, out_packet, bias,
                                                      clamp_limit, exec.device_id());
    v100::require_supported_linear_geometry(gate_up_w.qtype, gate_up_w.layout, gate_up_w.n,
                                            gate_up_w.k, "linear_swiglu_to_packet");
    auto scope              = workspace.scope();
    const std::int32_t m    = gate_up_w.n / 2;
    const std::int32_t toks = x.ne[1];
    auto mid_span = workspace.alloc_bytes(
        common::align_up<256>(static_cast<std::size_t>(m) * static_cast<std::size_t>(toks) * 2ULL),
        256ULL);
    Tensor mid_bf16(mid_span, DType::BF16, {m, toks});
    {
        auto sub = workspace.scope();
        v100::run_swiglu_impl(x, gate_up_w, mid_bf16, bias, clamp_limit, workspace, exec);
    }
    v100::emit_bf16_to_packet(mid_bf16, out_plan, out_packet, exec.device_id(),
                              cuda_stream_of(exec), "linear_swiglu_to_packet");
}

void linear_swiglu_to_packet(const ActivationPacket& x, const Weight& gate_up_w,
                             const ActivationPacketPlan& out_plan, ActivationPacket& out_packet,
                             ActivationPolicy policy, WorkspaceArena& workspace,
                             const ExecutionView& exec, const Tensor* bias, float clamp_limit) {
    if (!exec.valid()) {
        throw std::invalid_argument("linear_swiglu_to_packet(packet): invalid execution view");
    }
    common::validate_linear_swiglu_packet_to_packet_operands(x, gate_up_w, out_plan, out_packet,
                                                             bias, clamp_limit, exec.device_id());
    v100::require_supported_linear_geometry(gate_up_w.qtype, gate_up_w.layout, gate_up_w.n,
                                            gate_up_w.k, "linear_swiglu_to_packet(packet)");
    v100::require_packet_compatible_with_weight(x, gate_up_w, policy,
                                                "linear_swiglu_to_packet(packet)");
    auto scope              = workspace.scope();
    const std::int32_t m    = gate_up_w.n / 2;
    const std::int32_t toks = x.tokens;
    const Tensor x_bf = v100::resolve_packet_as_bf16(x, workspace, exec.device_id(),
                                                     cuda_stream_of(exec),
                                                     "linear_swiglu_to_packet(packet)");
    auto mid_span = workspace.alloc_bytes(
        common::align_up<256>(static_cast<std::size_t>(m) * static_cast<std::size_t>(toks) * 2ULL),
        256ULL);
    Tensor mid_bf16(mid_span, DType::BF16, {m, toks});
    {
        auto sub = workspace.scope();
        v100::run_swiglu_impl(x_bf, gate_up_w, mid_bf16, bias, clamp_limit, workspace, exec);
    }
    v100::emit_bf16_to_packet(mid_bf16, out_plan, out_packet, exec.device_id(),
                              cuda_stream_of(exec), "linear_swiglu_to_packet(packet)");
}

std::size_t linear_candidates_workspace_capacity_bytes(
    QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k, const CandidateSpec& spec,
    ActivationPolicy, std::int32_t min_tokens, std::int32_t max_tokens, bool) {
    common::validate_token_range(min_tokens, max_tokens,
                                 "linear_candidates_workspace_capacity_bytes");
    common::validate_candidate_spec(spec, n, MemoryKind::Device, 0, /*require_device_map=*/false);
    v100::require_supported_linear_geometry(qtype, layout, n, k,
                                            "linear_candidates_workspace_capacity_bytes");
    return v100::v100_candidates_ws_bytes(qtype, layout, n, k, spec, max_tokens);
}

void linear_candidates(const Tensor& x, const Weight& w, Tensor& out_keys,
                       const CandidateSpec& spec, ActivationPolicy, WorkspaceArena& workspace,
                       const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) { throw std::invalid_argument("linear_candidates: invalid execution view"); }
    common::validate_linear_candidates_operands(x, w, out_keys, spec, bias, exec.device_id());
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "linear_candidates");
    v100::launch_v100_linear_candidates(x, w, out_keys, spec, bias, workspace, exec.device_id(),
                                        cuda_stream_of(exec));
}

void linear_candidates(const ActivationPacket& x, const Weight& w, Tensor& out_keys,
                       const CandidateSpec& spec, ActivationPolicy policy,
                       WorkspaceArena& workspace, const ExecutionView& exec, const Tensor* bias) {
    if (!exec.valid()) {
        throw std::invalid_argument("linear_candidates(packet): invalid execution view");
    }
    common::validate_linear_candidates_packet_operands(x, w, out_keys, spec, bias,
                                                       exec.device_id());
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k,
                                            "linear_candidates(packet)");
    v100::require_packet_compatible_with_weight(x, w, policy, "linear_candidates(packet)");
    auto scope        = workspace.scope();
    const Tensor x_bf = v100::resolve_packet_as_bf16(
        x, workspace, exec.device_id(), cuda_stream_of(exec), "linear_candidates(packet)");
    v100::launch_v100_linear_candidates(x_bf, w, out_keys, spec, bias, workspace, exec.device_id(),
                                        cuda_stream_of(exec));
}

std::size_t grouped_linear_workspace_capacity_bytes(QType qtype, QuantLayout layout,
                                                    std::int32_t groups, std::int32_t n_per_group,
                                                    std::int32_t k_per_group,
                                                    ActivationPolicy policy,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    common::validate_grouped_linear_workspace_args(qtype, layout, groups, n_per_group, k_per_group,
                                                   policy, min_tokens, max_tokens);
    v100::require_supported_linear_geometry(qtype, layout, n_per_group, k_per_group,
                                            "grouped_linear_workspace_capacity_bytes");
    return v100::v100_grouped_ws_bytes(qtype, layout, groups, n_per_group, k_per_group, max_tokens);
}

void grouped_linear(const Tensor& x, const Weight& w, Tensor& out, ActivationPolicy,
                    WorkspaceArena& workspace, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("grouped_linear: invalid execution view"); }
    common::validate_grouped_linear_operands(x, w, out, exec.device_id());
    if (x.data == nullptr && out.data == nullptr) { return; }
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "grouped_linear");
    v100::launch_v100_grouped_linear(x, w, out, workspace, exec.device_id(), cuda_stream_of(exec));
}

void grouped_linear(const ActivationPacket& x, const Weight& w, Tensor& out,
                    ActivationPolicy policy, WorkspaceArena& workspace, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("grouped_linear(packet): invalid execution view");
    }
    common::validate_grouped_linear_packet_operands(x, w, out, exec.device_id());
    if (x.tokens == 0 && out.data == nullptr) { return; }
    v100::require_supported_linear_geometry(w.qtype, w.layout, w.n, w.k, "grouped_linear(packet)");
    v100::require_packet_compatible_with_weight(x, w, policy, "grouped_linear(packet)");
    auto scope        = workspace.scope();
    const Tensor x_bf = v100::resolve_packet_as_bf16(
        x, workspace, exec.device_id(), cuda_stream_of(exec), "grouped_linear(packet)");
    const std::int32_t g      = w.shape[0];
    const std::int32_t tokens = x.tokens / g;
    const Tensor x_3d         = x_bf.view({w.k, g, tokens});
    v100::launch_v100_grouped_linear(x_3d, w, out, workspace, exec.device_id(),
                                     cuda_stream_of(exec));
}

namespace common::tuning {

static const char* v100_qtype_label(QType qt) noexcept {
    switch (qt) {
    case QType::BF16: return "bf16";
    case QType::Q4_G64_FP16: return "q4_g64_fp16";
    case QType::Q5_G64_FP16: return "q5_g64_fp16";
    case QType::Q6_G64_FP16: return "q6_g64_fp16";
    case QType::Q8_G32_FP16: return "q8_g32_fp16";
    case QType::FP8_E4M3FN_ROW_BF16: return "fp8_e4m3fn_row_bf16";
    case QType::MXFP8: return "mxfp8";
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: return "fp8_e4m3fn_block128x128_fp32";
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: return "fp8_e4m3fn_block128x128_bf16";
    case QType::NVFP4: return "nvfp4";
    case QType::NVFP4_MUL: return "nvfp4_mul";
    default: return "unknown";
    }
}

std::vector<PoolDescriptorInfo> dump_linear_pool_descriptors() {
    std::vector<PoolDescriptorInfo> out;
    for (const auto& f : target_hw::kV100LinearFormats) {
        const std::string qn = v100_qtype_label(f.qtype);
        auto push            = [&](std::uint32_t id, const char* name, std::int32_t bm,
                        std::int32_t bn, std::int32_t bk, SplitKCapability sk, bool swiglu) {
            PoolDescriptorInfo d{};
            d.qtype_name     = qn;
            d.kernel_id      = id;
            d.name           = name;
            d.archetype      = (bn <= 8) ? "v100_gemv" : "v100_cublas_hmma";
            d.act_path       = ActivationPath::A16;
            d.bm             = bm;
            d.bn             = bn;
            d.bk             = bk;
            d.warps_per_cta  = 4;
            d.split_k_cap    = sk;
            d.supports_swiglu = swiglu;
            d.real_occ       = 4;
            out.push_back(std::move(d));
        };
        push(v100::kV100KernelGemvNarrow, "v100_gemv_r4_t1", 4, 1, 64, SplitKCapability::None, true);
        push(v100::kV100KernelGemvWide, "v100_gemv_r8_t1", 8, 1, 64, SplitKCapability::None, true);
        push(v100::kV100KernelGemvBatch, "v100_gemv_r4_t8", 4, 8, 64, SplitKCapability::None, true);
        push(v100::kV100KernelSplitK, "v100_splitk_r4", 4, 8, 64, SplitKCapability::Uniform, false);
        push(v100::kV100KernelCublasTile, "v100_cublas_128x64", 128, 64, 32, SplitKCapability::Both,
             true);
        push(v100::kV100KernelCublasLarge, "v100_cublas_128x256", 128, 256, 32,
             SplitKCapability::Both, true);
    }
    return out;
}

std::vector<PoolCandidateInfo>
inspect_linear_pool(QType qtype, QuantLayout layout, std::int32_t n, std::int32_t k,
                    std::int32_t tokens, ActivationPolicy, bool, bool, bool, ProjectionKind kind,
                    bool, std::int32_t, ScaleLayout, std::size_t) {
    if (!v100::is_supported_linear_qtype(qtype, layout) || n <= 0 || k <= 0 || tokens <= 0) {
        return {};
    }
    if (qtype == QType::MXFP8 && (k < 64 || (k % 32) != 0)) { return {}; }
    if ((qtype == QType::Q4_G64_FP16 || qtype == QType::Q5_G64_FP16 ||
         qtype == QType::Q6_G64_FP16) &&
        (k % 64) != 0) {
        return {};
    }
    if (qtype == QType::Q8_G32_FP16 && (k % 32) != 0) { return {}; }

    const std::size_t ws_cublas =
        (kind == ProjectionKind::SwiGlu) ? v100::v100_swiglu_ws_bytes(qtype, layout, n, k, tokens)
                                         : v100::v100_linear_ws_bytes(qtype, layout, n, k, tokens);

    std::vector<PoolCandidateInfo> out;
    auto add = [&](std::uint32_t id, const char* name, std::int32_t bm, std::int32_t bn,
                   std::int32_t bk, SplitKCapability sk_cap, SplitKPlan sk_plan, std::size_t ws,
                   bool selected) {
        PoolCandidateInfo c{};
        c.kernel_id             = id;
        c.name                  = name;
        c.archetype             = (bn <= 8) ? "v100_gemv" : "v100_cublas_hmma";
        c.act_path              = ActivationPath::A16;
        c.bm                    = bm;
        c.bn                    = bn;
        c.bk                    = bk;
        c.min_blocks            = 1;
        c.warps_per_cta         = 4;
        c.split_k_cap           = sk_cap;
        c.split_k               = sk_plan;
        c.raster                = RasterPlan{};
        c.workspace_bytes       = ws;
        c.selected_by_heuristic = selected;
        c.real_occ              = 4;
        out.push_back(std::move(c));
    };

    if (kind == ProjectionKind::SwiGlu) {
        if (tokens <= 16) {
            add(v100::kV100KernelGemvBatch, "v100_swiglu_gemv", 4, 8, 64, SplitKCapability::None, {},
                0ULL, true);
        }
        add(v100::kV100KernelCublasTile, "v100_swiglu_cublas_128x64", 128, 64, 32,
            SplitKCapability::None, {}, ws_cublas, tokens > 16);
        return out;
    }

    if (tokens == 1) {
        add(v100::kV100KernelGemvNarrow, "v100_gemv_r4_t1", 4, 1, 64, SplitKCapability::None, {},
            0ULL, true);
        add(v100::kV100KernelGemvWide, "v100_gemv_r8_t1", 8, 1, 64, SplitKCapability::None, {}, 0ULL,
            false);
    } else if (tokens <= 16) {
        add(v100::kV100KernelGemvBatch, "v100_gemv_r4_t8", 4, 8, 64, SplitKCapability::None, {},
            0ULL, true);
    }

    // Expose Uniform Split-K candidate across epilogues & splits (uses exact n*t*splits*4 bytes).
    const std::int32_t default_splits = (k >= 2048) ? 2 : 1;
    const SplitKPlan sk_default =
        (default_splits > 1) ? SplitKPlan{.mode = SplitKMode::Uniform, .splits = default_splits}
                             : SplitKPlan{};
    const std::size_t sk_ws =
        (default_splits > 1)
            ? static_cast<std::size_t>(n) * static_cast<std::size_t>(tokens) *
                  static_cast<std::size_t>(default_splits) * sizeof(float)
            : 0ULL;
    add(v100::kV100KernelSplitK, "v100_splitk_r4", 4, 8, 64, SplitKCapability::Uniform, sk_default,
        sk_ws, false);

    add(v100::kV100KernelCublasTile, "v100_cublas_128x64", 128, 64, 32, SplitKCapability::Both, {},
        ws_cublas, tokens > 16);
    if (tokens >= 128) {
        add(v100::kV100KernelCublasLarge, "v100_cublas_128x256", 128, 256, 32,
            SplitKCapability::Both, {}, ws_cublas, false);
    }
    return out;
}

void launch_linear_pool_candidate(std::uint32_t kernel_id, const common::SplitKPlan& split_k,
                                  const common::RasterPlan&, const Tensor& x, const Weight& w,
                                  Tensor& out, ActivationPolicy policy, WorkspaceArena& workspace,
                                  const ExecutionView& exec, LinearEpilogue epilogue,
                                  const ActivationPacket* prequantized_packet) {
    if (!exec.valid()) {
        throw std::invalid_argument("launch_linear_pool_candidate: invalid execution view");
    }
    auto scope        = workspace.scope();
    const int dev     = exec.device_id();
    const auto stream = cuda_stream_of(exec);
    const Tensor x_use =
        (prequantized_packet != nullptr)
            ? v100::resolve_packet_as_bf16(*prequantized_packet, workspace, dev, stream,
                                           "launch_linear_pool_candidate")
            : x;

    if (split_k.mode == SplitKMode::Uniform && split_k.splits > 1) {
        v100::launch_v100_splitk_linear(x_use, w, out, epilogue, split_k.splits, workspace, dev,
                                        stream);
        return;
    }
    if (kernel_id == v100::kV100KernelGemvNarrow || kernel_id == v100::kV100KernelGemvWide ||
        kernel_id == v100::kV100KernelGemvBatch || kernel_id == v100::kV100KernelSplitK) {
        if (!v100::try_launch_v100_decode_linear(x_use, w, out, epilogue, workspace, dev, stream)) {
            v100::launch_v100_direct_gemv_linear(x_use, w, out, epilogue, dev, stream);
        }
        return;
    }
    (void)policy;
    v100::launch_v100_cublas_linear(x_use, w, out, epilogue, workspace, dev, stream);
}

void launch_derived_pool_candidate(const PoolCandidateInfo& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, std::span<const SplitOutputSlice> split,
                                   ActivationPolicy policy, WorkspaceArena& workspace,
                                   const ExecutionView& exec, const Tensor* bias,
                                   float clamp_limit) {
    if (!split.empty()) {
        linear_split(x, w, split, policy, workspace, exec, bias);
        return;
    }
    if (plan.kernel_id == v100::kV100KernelGemvBatch) {
        if (v100::try_launch_v100_decode_swiglu(x, w, out, bias, clamp_limit, workspace,
                                                exec.device_id(), cuda_stream_of(exec))) {
            return;
        }
    }
    v100::launch_v100_cublas_swiglu(x, w, out, bias, clamp_limit, workspace, exec.device_id(),
                                    cuda_stream_of(exec));
}

} // namespace common::tuning

} // namespace ninfer::ops
