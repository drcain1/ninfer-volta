#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "common/moe/operands.h"
#include "common/moe/planner.h"
#include "shared/cuda/primitives/packet_encoding.h"
#include "targets/v100/hw_profile.h"
#include "targets/v100/moe/bf16/launch.h"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/moe/core/grouping.cuh"
#include "targets/v100/moe/core/types.cuh"
#include "targets/v100/moe/exl3/launch.h"
#include "targets/v100/moe/fp8/launch.h"
#include "targets/v100/moe/groupwise_int/launch.h"
#include "targets/v100/moe/nvfp4/launch.h"
#include "targets/v100/moe/routing/launch.h"
#include "targets/v100/moe/shared/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using v100::moe::Bf16MoeScratch;
using v100::moe::DeviceValidity;
using v100::moe::Exl3MoeScratch;
using v100::moe::Fp8MoeScratch;
using v100::moe::GroupedRoutingBuffers;
using v100::moe::IntMoeScratch;
using v100::moe::Nvfp4MoeScratch;
using v100::moe::PreQuantizedInput;

constexpr std::int32_t kConcurrentSharedMaxTokens = 256;

GroupedRoutingBuffers alloc_grouping_buffers(WorkspaceArena& ws, std::int32_t tokens,
                                             std::int32_t experts, std::int32_t top_k) {
    const auto A        = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    const auto max_jobs = (A / 8U) + static_cast<std::size_t>(experts) + 32U;
    GroupedRoutingBuffers g{};
    g.counts = reinterpret_cast<std::int32_t*>(
        ws.alloc_bytes((static_cast<std::size_t>(experts) + 1U) * sizeof(std::int32_t)).data);
    g.offsets = reinterpret_cast<std::int32_t*>(
        ws.alloc_bytes((static_cast<std::size_t>(experts) + 1U) * sizeof(std::int32_t)).data);
    g.cursors = reinterpret_cast<std::int32_t*>(
        ws.alloc_bytes((static_cast<std::size_t>(experts) + 1U) * sizeof(std::int32_t)).data);
    g.sorted_assign = reinterpret_cast<std::int32_t*>(
        ws.alloc_bytes(A * sizeof(std::int32_t)).data);
    g.sorted_tokens = reinterpret_cast<std::int32_t*>(
        ws.alloc_bytes(A * sizeof(std::int32_t)).data);
    g.sorted_weights = reinterpret_cast<float*>(ws.alloc_bytes(A * sizeof(float)).data);
    g.job_experts =
        reinterpret_cast<std::int32_t*>(ws.alloc_bytes(max_jobs * sizeof(std::int32_t)).data);
    g.job_starts =
        reinterpret_cast<std::int32_t*>(ws.alloc_bytes(max_jobs * sizeof(std::int32_t)).data);
    g.job_counts =
        reinterpret_cast<std::int32_t*>(ws.alloc_bytes(max_jobs * sizeof(std::int32_t)).data);
    g.meta = reinterpret_cast<std::int32_t*>(ws.alloc_bytes(32U * sizeof(std::int32_t)).data);
    return g;
}

struct SharedJoinGuard {
    cudaStream_t main_stream = nullptr;
    cudaEvent_t join_event   = nullptr;
    bool joined              = true;

    [[nodiscard]] cudaEvent_t event() const noexcept { return joined ? nullptr : join_event; }

    void mark_joined() noexcept { joined = true; }

    void join() {
        if (!joined && join_event != nullptr) {
            joined = true;
            CUDA_CHECK(cudaStreamWaitEvent(main_stream, join_event, 0));
        }
    }

    ~SharedJoinGuard() noexcept {
        if (!joined && join_event != nullptr) {
            (void)cudaStreamWaitEvent(main_stream, join_event, 0);
        }
    }
};

void eval_shared_expert_body(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                             const SharedExpertSpec& spec, const SharedExpertTerm& term,
                             DeviceValidity validity, __nv_bfloat16* shared_out, WorkspaceArena& ws,
                             cudaStream_t stream) {
    const std::size_t T = static_cast<std::size_t>(tokens);
    const std::size_t I = static_cast<std::size_t>(spec.ffn.intermediate);
    auto* mid_fp32      = reinterpret_cast<float*>(ws.alloc_bytes(T * I * sizeof(float)).data);
    v100::moe::launch_v100_shared_expert(x_bf16, tokens, spec.ffn, term.weights, validity, mid_fp32,
                                         shared_out, stream);
}

const __nv_bfloat16* eval_shared_expert_sequential(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                                                   const SharedExpertSpec& spec,
                                                   const SharedExpertTerm& term,
                                                   DeviceValidity validity, WorkspaceArena& ws,
                                                   const ExecutionView& exec) {
    if (term.kind == SharedExpertKind::None) { return nullptr; }
    auto* shared_out = reinterpret_cast<__nv_bfloat16*>(
        ws.alloc_bytes(static_cast<std::size_t>(tokens) *
                       static_cast<std::size_t>(spec.ffn.hidden) * sizeof(std::uint16_t))
            .data);
    auto tmp_scope = ws.scope();
    eval_shared_expert_body(x_bf16, tokens, spec, term, validity, shared_out, ws,
                            cuda_stream_of(exec));
    return shared_out;
}

const __nv_bfloat16* launch_shared_expert_concurrent(const __nv_bfloat16* x_bf16,
                                                     std::int32_t tokens,
                                                     const SharedExpertSpec& spec,
                                                     const SharedExpertTerm& term,
                                                     DeviceValidity validity, WorkspaceArena& ws,
                                                     const ExecutionView& exec,
                                                     SharedJoinGuard& guard) {
    if (term.kind == SharedExpertKind::None) { return nullptr; }
    auto* shared_out = reinterpret_cast<__nv_bfloat16*>(
        ws.alloc_bytes(static_cast<std::size_t>(tokens) *
                       static_cast<std::size_t>(spec.ffn.hidden) * sizeof(std::uint16_t))
            .data);
    const auto main_s = cuda_stream_of(exec);
    const auto aux_s  = static_cast<cudaStream_t>(exec.aux_stream());
    const auto fork   = static_cast<cudaEvent_t>(exec.aux_fork_event());
    const auto join   = static_cast<cudaEvent_t>(exec.aux_join_event());
    if (!aux_s || !fork || !join) {
        guard.joined   = true;
        auto tmp_scope = ws.scope();
        eval_shared_expert_body(x_bf16, tokens, spec, term, validity, shared_out, ws, main_s);
        return shared_out;
    }
    CUDA_CHECK(cudaEventRecord(fork, main_s));
    CUDA_CHECK(cudaStreamWaitEvent(aux_s, fork, 0));
    guard.main_stream = main_s;
    guard.join_event  = join;
    guard.joined      = false;
    try {
        // Keep mid_fp32 alive until join_event completes (covered by sh_conc_tmp for T <= 256).
        eval_shared_expert_body(x_bf16, tokens, spec, term, validity, shared_out, ws, aux_s);
    } catch (...) {
        (void)cudaEventRecord(join, aux_s);
        throw;
    }
    CUDA_CHECK(cudaEventRecord(join, aux_s));
    return shared_out;
}

SharedExpertSpec infer_shared_spec(const SharedExpertTerm& term, std::int32_t hidden,
                                   const MoeActivationSpec& default_act) {
    SharedExpertSpec s{};
    s.kind = term.kind;
    if (term.kind != SharedExpertKind::None) {
        s.ffn.hidden         = hidden;
        s.ffn.intermediate   = term.weights.down.k;
        s.ffn.gate_up_qtype  = term.weights.gate_up.qtype;
        s.ffn.down_qtype     = term.weights.down.qtype;
        s.ffn.gate_up_layout = term.weights.gate_up.layout;
        s.ffn.down_layout    = term.weights.down.layout;
        s.ffn.gate_up_policy = term.gate_up_policy;
        s.ffn.down_policy    = term.down_policy;
        s.ffn.activation     = default_act;
    }
    return s;
}

void run_route_tokens_impl(const Tensor& x, const MoeRoutingSpec& spec,
                           const MoeRoutingInputs& weights, ExpertRoutes& routes,
                           Tensor* shared_coefficients, WorkspaceArena& workspace,
                           const ExecutionView& exec, const MoeExecOptions& opts) {
    common::validate_routing_tensors(x, spec, weights, &routes, shared_coefficients,
                                     exec.device_id(), opts);
    const std::int32_t T = x.ne[1];
    const auto ctrl_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    const auto padded_rows   = common::moe_align_up(static_cast<std::size_t>(ctrl_rows), 16U);
    const std::size_t base_b = padded_rows * static_cast<std::size_t>(T) * sizeof(float);
    std::int32_t max_split_k = 1;
    if (T >= 9 && T <= 64 && spec.kind == MoeRoutingKind::TopKSoftmax && spec.experts == 256 &&
        spec.top_k == 8) {
        const std::size_t align_pad =
            common::moe_align_up(workspace.used_bytes(), 256U) - workspace.used_bytes();
        const std::size_t avail =
            (workspace.remaining_bytes() > align_pad) ? (workspace.remaining_bytes() - align_pad) : 0U;
        if (avail >= base_b * 8U) {
            max_split_k = 8;
        } else if (avail >= base_b * 4U) {
            max_split_k = 4;
        } else if (avail >= base_b * 2U) {
            max_split_k = 2;
        }
    }
    auto* scores = reinterpret_cast<float*>(
        workspace.alloc_bytes(base_b * static_cast<std::size_t>(max_split_k)).data);
    float* sh_ptr = (spec.has_shared_gate && shared_coefficients)
                        ? static_cast<float*>(shared_coefficients->data)
                        : nullptr;
    v100::moe::launch_route_tokens(
        static_cast<const __nv_bfloat16*>(x.data), T, spec, weights,
        static_cast<std::int32_t*>(routes.ids.data), static_cast<float*>(routes.coefficients.data),
        sh_ptr, v100::moe::make_device_validity(opts), scores, cuda_stream_of(exec), max_split_k);
}

SharedExpertSpec validate_routed_common(const Tensor* x_bf16, std::int32_t tokens,
                                        const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                                        const ExpertRoutes* routes, ExpertSubset subset,
                                        const SharedExpertTerm& shared, MoeEpilogue epilogue,
                                        const Tensor& out, const ExecutionView& exec,
                                        const MoeExecOptions& opts) {
    common::validate_moe_io_tensors(x_bf16, spec.ffn.hidden, tokens, out.dtype, epilogue, out, opts,
                                    true, exec.device_id());
    common::validate_moe_subset(subset, spec.experts, true, exec.device_id());
    common::validate_moe_hit_counter(opts.hit_counter, spec.experts);
    if (routes != nullptr && subset.kind != ExpertSubsetKind::None) {
        common::validate_moe_routes(*routes, spec.top_k, tokens, true, exec.device_id());
    }
    common::validate_moe_experts_device(experts, spec, subset.kind, exec.device_id());
    const auto shared_spec = infer_shared_spec(shared, spec.ffn.hidden, spec.ffn.activation);
    common::validate_shared_expert_spec(shared_spec, spec.ffn.hidden);
    common::validate_shared_expert_term(shared, shared_spec, tokens, exec.device_id());
    if (shared_spec.kind != SharedExpertKind::None) {
        auto check_shared_qtype = [](QType qt, const char* role) {
            switch (qt) {
            case QType::BF16:
            case QType::FP8_E4M3FN_ROW_BF16:
            case QType::FP8_E4M3FN_BLOCK128X128_BF16:
            case QType::FP8_E4M3FN_BLOCK128X128_FP32:
            case QType::FP8_E4M3FN_BLOCK64X64_BF16:
            case QType::MXFP8:
            case QType::NVFP4:
            case QType::NVFP4_MUL:
            case QType::Q4_G64_FP16:
            case QType::Q5_G64_FP16:
            case QType::Q6_G64_FP16:
            case QType::Q8_G32_FP16: return;
            default:
                throw std::invalid_argument(std::string("v100 shared expert: unsupported ") + role +
                                            " weight qtype");
            }
        };
        check_shared_qtype(shared_spec.ffn.gate_up_qtype, "gate_up");
        check_shared_qtype(shared_spec.ffn.down_qtype, "down");
    }
    return shared_spec;
}

void dispatch_routed_moe_core(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                              const std::int32_t* route_ids, const float* route_weights,
                              ExpertSubset subset, const SharedExpertSpec& shared_spec,
                              const SharedExpertTerm& shared, MoeEpilogue epilogue, Tensor& out,
                              WorkspaceArena& ws, const ExecutionView& exec,
                              const MoeExecOptions& opts, PreQuantizedInput preq = {},
                              const __nv_bfloat16* prelaunched_shared_out = nullptr,
                              SharedJoinGuard* prelaunched_shared_guard = nullptr) {
    const bool force_a16 = common::moe_requires_a16(spec.ffn);
    if (force_a16 && subset.kind != ExpertSubsetKind::None &&
        (common::is_moe_fp8_family_qtype(spec.ffn.gate_up_qtype) ||
         common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype)) &&
        (!x_bf16 || tokens > 65535)) {
        throw std::invalid_argument("routed_moe: A16 requires BF16 input and at most 65535 tokens");
    }

    const auto validity = v100::moe::make_device_validity(opts);
    const auto dsubset =
        v100::moe::make_device_subset(subset, opts.global_token_offset, spec.experts);
    const cudaStream_t stream = cuda_stream_of(exec);

    SharedJoinGuard local_shared_guard{};
    SharedJoinGuard* active_shared_guard = prelaunched_shared_guard;
    const __nv_bfloat16* shared_out      = prelaunched_shared_out;

    if (shared_out == nullptr && shared.kind != SharedExpertKind::None) {
        if (subset.kind != ExpertSubsetKind::None && tokens <= kConcurrentSharedMaxTokens &&
            x_bf16 != nullptr) {
            shared_out = launch_shared_expert_concurrent(x_bf16, tokens, shared_spec, shared,
                                                         validity, ws, exec, local_shared_guard);
            active_shared_guard = &local_shared_guard;
        } else {
            shared_out = eval_shared_expert_sequential(x_bf16, tokens, shared_spec, shared,
                                                       validity, ws, exec);
        }
    }

    const float* shared_coeff = (shared.kind == SharedExpertKind::Scaled)
                                    ? static_cast<const float*>(shared.coefficients.data)
                                    : nullptr;
    const void* res_ptr       = opts.aux_residual ? opts.aux_residual->data : nullptr;

    if (subset.kind == ExpertSubsetKind::None) {
        if (active_shared_guard) { active_shared_guard->join(); }
        v100::moe::launch_epilogue_only(shared_out, shared_coeff, res_ptr, out.data, out.dtype,
                                        epilogue, validity, spec.ffn.hidden, tokens, stream);
        return;
    }

    const auto shared_ready = active_shared_guard ? active_shared_guard->event() : nullptr;
    const std::size_t T     = static_cast<std::size_t>(tokens);
    const std::size_t H     = static_cast<std::size_t>(spec.ffn.hidden);
    const std::size_t I     = static_cast<std::size_t>(spec.ffn.intermediate);
    const std::size_t A     = T * static_cast<std::size_t>(spec.top_k);

    if (spec.ffn.gate_up_qtype == QType::BF16 && spec.ffn.down_qtype == QType::BF16) {
        Bf16MoeScratch sc{};
        if (tokens <= 8) {
            sc.mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(A * I * sizeof(float)).data);
        } else {
            sc.grp      = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
            sc.mid_bf16 = reinterpret_cast<__nv_bfloat16*>(
                ws.alloc_bytes(A * I * sizeof(std::uint16_t)).data);
            sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
        }
        v100::moe::launch_bf16_routed_moe(
            x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue, sc,
            shared_ready, stream);
        if (active_shared_guard) { active_shared_guard->mark_joined(); }
        return;
    }

    if (common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_nvfp4_qtype(spec.ffn.down_qtype)) {
        const bool per_assign = v100::moe::per_assignment_input(experts.calibration);
        const bool has_preq_a4 =
            (preq.kind == cuda_detail::kPktTagNvfp4RowMajor && preq.codes && preq.scales);
        bool use_volta_w4a16 = v100::moe::can_use_volta_w4a16_nvfp4(x_bf16, preq, spec, experts);

        Nvfp4MoeScratch sc{};
        if (use_volta_w4a16 && v100::moe::use_volta_w4a16_direct_small_t(
                                   tokens, spec.ffn.hidden, spec.ffn.intermediate, spec.top_k)) {
            const std::size_t mid_bytes = A * I * sizeof(float);
            const std::size_t align_pad =
                common::moe_align_up(ws.used_bytes(), 256U) - ws.used_bytes();
            if (ws.remaining_bytes() >= align_pad + mid_bytes) {
                sc.use_volta_w4a16 = true;
                sc.mid_fp32        = reinterpret_cast<float*>(ws.alloc_bytes(mid_bytes).data);
            } else {
                use_volta_w4a16 = false;
            }
        } else if (use_volta_w4a16 && tokens > 1) {
            const std::size_t max_jobs = (A / 8U) + static_cast<std::size_t>(spec.experts) + 32U;
            const std::size_t grp_est =
                common::moe_align_up((static_cast<std::size_t>(spec.experts) + 1U) * 4U, 256U) * 3U +
                common::moe_align_up(A * 4U, 256U) * 3U +
                common::moe_align_up(max_jobs * 4U, 256U) * 3U + 256U;
            const bool want_det = (tokens <= 16);
            const std::size_t w4a16_est =
                grp_est + common::moe_align_up(T * H * sizeof(std::uint16_t), 256U) +
                common::moe_align_up(T * sizeof(float), 256U) +
                common::moe_align_up(T * sizeof(std::uint8_t), 256U) +
                common::moe_align_up(A * I * sizeof(std::uint16_t), 256U) +
                common::moe_align_up(A * sizeof(unsigned), 256U) + 256U +
                common::moe_align_up((want_det ? A : T) * H * sizeof(float), 256U);
            if (ws.remaining_bytes() >= w4a16_est) {
                sc.use_volta_w4a16 = true;
                sc.grp             = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
                sc.x_fp16          = reinterpret_cast<std::uint16_t*>(
                    ws.alloc_bytes(T * H * sizeof(std::uint16_t)).data);
                sc.x_scale    = reinterpret_cast<float*>(ws.alloc_bytes(T * sizeof(float)).data);
                sc.x_fallback = reinterpret_cast<std::uint8_t*>(
                    ws.alloc_bytes(T * sizeof(std::uint8_t)).data);
                sc.product_fp16 = reinterpret_cast<std::uint16_t*>(
                    ws.alloc_bytes(A * I * sizeof(std::uint16_t)).data);
                sc.prod_max = reinterpret_cast<unsigned*>(ws.alloc_bytes(A * sizeof(unsigned)).data);
                sc.any_fb   = reinterpret_cast<unsigned*>(ws.alloc_bytes(sizeof(unsigned)).data);
                if (want_det) {
                    sc.det_contrib =
                        reinterpret_cast<float*>(ws.alloc_bytes(A * H * sizeof(float)).data);
                } else {
                    sc.routed_sum =
                        reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
                }
            } else {
                use_volta_w4a16 = false;
            }
        } else {
            use_volta_w4a16 = false;
        }

        if (!use_volta_w4a16) {
            const bool use_a16 =
                (x_bf16 != nullptr) &&
                (force_a16 || (!per_assign && !has_preq_a4 && tokens == 1));
            if (use_a16 && tokens <= 8) {
                sc.mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(A * I * sizeof(float)).data);
            } else if (use_a16) {
                sc.grp        = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
                sc.mid_fp32   = reinterpret_cast<float*>(ws.alloc_bytes(A * I * sizeof(float)).data);
                sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
            } else {
                sc.grp        = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
                sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
                sc.mid_codes  = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * (I >> 1)).data);
                sc.mid_scales = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * (I >> 4)).data);
                if (per_assign) {
                    sc.gathered_codes =
                        reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * (H >> 1)).data);
                    sc.gathered_scales =
                        reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(A * (H >> 4)).data);
                } else if (!has_preq_a4) {
                    sc.in_codes = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * (H >> 1)).data);
                    sc.in_scales =
                        reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * (H >> 4)).data);
                }
            }
        }
        v100::moe::launch_nvfp4_routed_moe(
            x_bf16, preq, tokens, spec, experts, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue,
            force_a16, sc, shared_ready, stream);
        if (active_shared_guard) { active_shared_guard->mark_joined(); }
        return;
    }

    if ((common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) &&
         common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype)) ||
        (spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8)) {
        const bool is_mx = (spec.ffn.gate_up_qtype == QType::MXFP8);
        const bool has_preq_a8 =
            (preq.codes != nullptr && preq.scales != nullptr) &&
            (is_mx ? (preq.kind == common::kPktTagMxfp8A8)
                   : (preq.kind == common::kPktTagFp8BlockA8 ||
                      preq.kind == common::kPktTagFp8RowA8));
        const bool use_direct = (x_bf16 != nullptr) && !has_preq_a8 &&
                                (tokens <= 2 || (force_a16 && tokens <= 8));

        Fp8MoeScratch sc{};
        if (use_direct) {
            sc.mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(A * I * sizeof(float)).data);
        } else {
            sc.grp        = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
            sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
            if (force_a16) {
                sc.mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(A * I * sizeof(float)).data);
            } else {
                sc.mid_bf16 = reinterpret_cast<__nv_bfloat16*>(
                    ws.alloc_bytes(A * I * sizeof(std::uint16_t)).data);
                if (is_mx && !has_preq_a8 && x_bf16 != nullptr) {
                    sc.in_codes = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * H).data);
                    sc.in_scales =
                        reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(T * (H >> 5)).data);
                }
            }
        }
        v100::moe::launch_fp8_routed_moe(
            x_bf16, preq, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue,
            force_a16, sc, shared_ready, stream);
        if (active_shared_guard) { active_shared_guard->mark_joined(); }
        return;
    }

    if (common::is_moe_int_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_int_qtype(spec.ffn.down_qtype)) {
        IntMoeScratch sc{};
        if (tokens <= 8) {
            sc.mid_fp32 = reinterpret_cast<float*>(ws.alloc_bytes(A * I * sizeof(float)).data);
        } else {
            sc.grp      = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
            sc.mid_bf16 = reinterpret_cast<__nv_bfloat16*>(
                ws.alloc_bytes(A * I * sizeof(std::uint16_t)).data);
            sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
        }
        v100::moe::launch_int_routed_moe(
            x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue, sc,
            shared_ready, stream);
        if (active_shared_guard) { active_shared_guard->mark_joined(); }
        return;
    }

    if (v100::moe::is_exl3_qtype(spec.ffn.gate_up_qtype) &&
        v100::moe::is_exl3_qtype(spec.ffn.down_qtype)) {
        Exl3MoeScratch sc{};
        sc.grp        = alloc_grouping_buffers(ws, tokens, spec.experts, spec.top_k);
        sc.mid_had    = reinterpret_cast<__half*>(ws.alloc_bytes(A * I * sizeof(__half)).data);
        sc.routed_sum = reinterpret_cast<float*>(ws.alloc_bytes(T * H * sizeof(float)).data);
        v100::moe::launch_exl3_routed_moe(
            x_bf16, tokens, spec, experts.bank, route_ids, route_weights, dsubset, validity,
            opts.hit_counter, shared_out, shared_coeff, res_ptr, out.data, out.dtype, epilogue, sc,
            shared_ready, stream);
        if (active_shared_guard) { active_shared_guard->mark_joined(); }
        return;
    }

    throw std::runtime_error("routed_moe: unsupported expert weight format combination");
}

} // namespace

std::size_t route_tokens_workspace_capacity_bytes(const MoeRoutingSpec& spec,
                                                  std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    return common::plan_route_tokens_workspace_bytes(spec, min_tokens, max_tokens);
}

void route_tokens(const Tensor& x, const MoeRoutingSpec& spec, const MoeRoutingInputs& weights,
                  ExpertRoutes& routes, Tensor* shared_coefficients, WorkspaceArena& workspace,
                  const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("route_tokens: invalid ExecutionView"); }
    auto scope = workspace.scope();
    run_route_tokens_impl(x, spec, weights, routes, shared_coefficients, workspace, exec, opts);
}

MoeTokenPacketPlan plan_moe_token_packet(const MoeRoutingSpec& routing,
                                         const RoutedMoeSpec& consumer, std::int32_t min_tokens,
                                         std::int32_t max_tokens) {
    return common::plan_moe_token_packet_common(routing, consumer, min_tokens, max_tokens);
}

void route_and_pack_tokens(const Tensor& x, const MoeRoutingSpec& routing,
                           const MoeRoutingInputs& weights, const MoeTokenPacketPlan& plan,
                           MoeTokenPacket& out_packet, Tensor* shared_coefficients,
                           WorkspaceArena& workspace, const ExecutionView& exec,
                           const MoeExecOptions& opts) {
    if (!exec.valid()) {
        throw std::invalid_argument("route_and_pack_tokens: invalid ExecutionView");
    }
    common::validate_routing_tensors(x, routing, weights, nullptr, shared_coefficients,
                                     exec.device_id(), opts);
    const std::int32_t T = x.ne[1];
    const auto layout = common::compute_moe_token_packet_layout(routing.hidden, routing.top_k,
                                                                plan.opaque_encoding_tag);
    if (layout.bytes_per_token != plan.bytes_per_token) {
        throw std::invalid_argument("route_and_pack_tokens: plan disagrees with routing geometry");
    }
    if (out_packet.opaque_storage.bytes < layout.bytes_per_token * static_cast<std::size_t>(T) ||
        !out_packet.opaque_storage.data || !is_device_memory(out_packet.opaque_storage.kind)) {
        throw std::invalid_argument(
            "route_and_pack_tokens: out_packet.opaque_storage is missing or too small");
    }

    auto scope       = workspace.scope();
    const auto ids_t = workspace.alloc_tensor(DType::I32, {routing.top_k, T});
    const auto wts_t = workspace.alloc_tensor(DType::FP32, {routing.top_k, T});
    ExpertRoutes tmp_routes{ids_t, wts_t};
    route_tokens(x, routing, weights, tmp_routes, shared_coefficients, workspace, exec, opts);

    v100::moe::launch_pack_token_packet(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::int32_t*>(ids_t.data),
        static_cast<const float*>(wts_t.data), T, routing.hidden, routing.top_k, layout, 1.0F,
        v100::moe::make_device_validity(opts), out_packet.opaque_storage.data,
        cuda_stream_of(exec));

    out_packet.bytes_per_token     = layout.bytes_per_token;
    out_packet.opaque_encoding_tag = layout.tag;
    out_packet.hidden              = routing.hidden;
    out_packet.top_k               = routing.top_k;
    out_packet.tokens              = T;
}

std::size_t routed_moe_workspace_capacity_bytes(const RoutedMoeSpec& spec,
                                                const SharedExpertSpec& shared,
                                                ExpertSubsetKind subset, DType output_dtype,
                                                MoeEpilogue epilogue, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    return common::plan_routed_moe_workspace_bytes(spec, shared, subset, output_dtype, epilogue,
                                                   min_tokens, max_tokens,
                                                   target_hw::kChipProfile);
}

void routed_moe(const Tensor& x, const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                const ExpertRoutes& routes, ExpertSubset subset, const SharedExpertTerm& shared,
                MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("routed_moe: invalid ExecutionView"); }
    common::validate_routed_moe_spec(spec);
    const std::int32_t T   = x.ne[1];
    const auto shared_spec = validate_routed_common(&x, T, spec, experts, &routes, subset, shared,
                                                    epilogue, out, exec, opts);

    auto scope = workspace.scope();
    dispatch_routed_moe_core(
        static_cast<const __nv_bfloat16*>(x.data), T, spec, experts,
        subset.kind != ExpertSubsetKind::None ? static_cast<const std::int32_t*>(routes.ids.data)
                                              : nullptr,
        subset.kind != ExpertSubsetKind::None ? static_cast<const float*>(routes.coefficients.data)
                                              : nullptr,
        subset, shared_spec, shared, epilogue, out, workspace, exec, opts);
}

void routed_moe(const ActivationPacket& x, const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                const ExpertRoutes& routes, ExpertSubset subset, const SharedExpertTerm& shared,
                MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("routed_moe(packet): invalid ExecutionView"); }
    common::validate_routed_moe_spec(spec);
    if (x.k != spec.ffn.hidden || x.tokens <= 0) {
        throw std::invalid_argument("routed_moe(packet): ActivationPacket geometry disagrees");
    }
    const std::int32_t T = x.tokens;
    if (v100::moe::per_assignment_input(experts.calibration)) {
        if (!x.bf16_view.data || x.bf16_view.ne[1] != T) {
            throw std::invalid_argument(
                "routed_moe: per-expert calibration requires original BF16 input");
        }
        routed_moe(x.bf16_view, spec, experts, routes, subset, shared, epilogue, out, workspace,
                   exec, opts);
        return;
    }

    const std::uint32_t kind = common::packet_tag_kind(x.opaque_encoding_tag);
    std::uint32_t rt_kind    = kind;
    PreQuantizedInput preq{};
    if (x.opaque_storage.data != nullptr && cuda_detail::is_nvfp4_packet_kind(kind) &&
        common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_nvfp4_qtype(spec.ffn.down_qtype)) {
        rt_kind        = cuda_detail::resolve_runtime_nvfp4_packet_kind(kind, T, x.k);
        const auto sub = cuda_detail::compute_cuda_packet_subbuffers(rt_kind, T, x.k);
        if (x.opaque_storage.bytes >= sub.quant_bytes) {
            preq.kind  = cuda_detail::kPktTagNvfp4RowMajor;
            preq.codes = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) +
                         sub.code_offset;
            preq.scales = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) +
                          sub.scale_offset;
            preq.scale_stride      = x.k >> 4;
            preq.scale_tile_tokens = (rt_kind == cuda_detail::kPktTagNvfp4Tiled256)
                                         ? 256
                                         : (rt_kind == cuda_detail::kPktTagNvfp4Tiled128 ? 128 : 0);
            preq.nvfp4_divisor     = common::packet_tag_scale(x.opaque_encoding_tag);
        }
    } else if (x.opaque_storage.data != nullptr &&
               (kind == common::kPktTagFp8BlockA8 || kind == common::kPktTagFp8RowA8) &&
               common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) &&
               common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype)) {
        const auto sub = cuda_detail::compute_cuda_packet_subbuffers(kind, T, x.k);
        if (x.opaque_storage.bytes >= sub.quant_bytes) {
            preq.kind  = kind;
            preq.codes = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) +
                         sub.code_offset;
            preq.scales = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) +
                          sub.scale_offset;
            preq.fp8_group_k = (kind == common::kPktTagFp8BlockA8) ? -T : 0;
        }
    } else if (x.opaque_storage.data != nullptr && kind == common::kPktTagMxfp8A8 &&
               spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8) {
        const auto sub = cuda_detail::compute_cuda_packet_subbuffers(kind, T, x.k);
        if (x.opaque_storage.bytes >= sub.quant_bytes) {
            preq.kind  = common::kPktTagMxfp8A8;
            preq.codes = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) +
                         sub.code_offset;
            preq.scales = reinterpret_cast<const std::uint8_t*>(x.opaque_storage.data) +
                          sub.scale_offset;
            preq.fp8_group_k = 32;
        }
    }

    const auto inferred_sh = infer_shared_spec(shared, spec.ffn.hidden, spec.ffn.activation);
    const bool shared_needs_a16 =
        (shared.kind != SharedExpertKind::None) && common::moe_requires_a16(inferred_sh.ffn);
    const bool routed_needs_a16 = common::moe_requires_a16(spec.ffn);

    if (preq.codes != nullptr && !routed_needs_a16 &&
        (!shared_needs_a16 || x.bf16_view.data != nullptr)) {
        const auto shared_spec =
            validate_routed_common(x.bf16_view.data ? &x.bf16_view : nullptr, T, spec, experts,
                                   &routes, subset, shared, epilogue, out, exec, opts);
        auto scope                  = workspace.scope();
        const __nv_bfloat16* x_bf16 = x.bf16_view.data
                                          ? static_cast<const __nv_bfloat16*>(x.bf16_view.data)
                                          : nullptr;
        if (shared.kind != SharedExpertKind::None && x_bf16 == nullptr) {
            auto* dec = reinterpret_cast<__nv_bfloat16*>(
                workspace
                    .alloc_bytes(static_cast<std::size_t>(T) * static_cast<std::size_t>(x.k) *
                                 sizeof(std::uint16_t))
                    .data);
            v100::moe::launch_decode_activation_packet_to_bf16(
                rt_kind, preq.codes, preq.scales, preq.nvfp4_divisor, x.k, T, dec,
                cuda_stream_of(exec));
            x_bf16 = dec;
        }
        dispatch_routed_moe_core(
            x_bf16, T, spec, experts,
            subset.kind != ExpertSubsetKind::None
                ? static_cast<const std::int32_t*>(routes.ids.data)
                : nullptr,
            subset.kind != ExpertSubsetKind::None
                ? static_cast<const float*>(routes.coefficients.data)
                : nullptr,
            subset, shared_spec, shared, epilogue, out, workspace, exec, opts, preq);
        return;
    }
    if (x.bf16_view.data != nullptr) {
        routed_moe(x.bf16_view, spec, experts, routes, subset, shared, epilogue, out, workspace,
                   exec, opts);
        return;
    }
    throw std::invalid_argument(
        "routed_moe(ActivationPacket): incompatible opaque_encoding_tag without BF16 fallback");
}

void routed_moe(const MoeTokenPacket& packet, const RoutedMoeSpec& spec,
                const MoeExpertsView& experts, ExpertSubset subset, const SharedExpertTerm& shared,
                MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
                const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) {
        throw std::invalid_argument("routed_moe(MoeTokenPacket): invalid ExecutionView");
    }
    common::validate_routed_moe_spec(spec);
    if (packet.hidden != spec.ffn.hidden || packet.top_k != spec.top_k || packet.tokens <= 0 ||
        !packet.opaque_storage.data) {
        throw std::invalid_argument("routed_moe(MoeTokenPacket): packet geometry disagrees");
    }
    const std::int32_t T = packet.tokens;
    const auto layout    = common::compute_moe_token_packet_layout(packet.hidden, packet.top_k,
                                                                   packet.opaque_encoding_tag);
    if (layout.bytes_per_token != packet.bytes_per_token ||
        packet.opaque_storage.bytes < layout.bytes_per_token * static_cast<std::size_t>(T)) {
        throw std::invalid_argument("routed_moe(MoeTokenPacket): corrupt packet layout/size");
    }
    if (layout.tag != common::kMoePacketTagBf16 &&
        (common::moe_requires_a16(spec.ffn) ||
         v100::moe::per_assignment_input(experts.calibration))) {
        throw std::invalid_argument("routed_moe: activation policy requires a BF16 token packet");
    }
    const auto shared_spec = validate_routed_common(nullptr, T, spec, experts, nullptr, subset,
                                                    shared, epilogue, out, exec, opts);

    auto scope = workspace.scope();
    auto* ids  = reinterpret_cast<std::int32_t*>(
        workspace
            .alloc_bytes(static_cast<std::size_t>(T) * static_cast<std::size_t>(spec.top_k) *
                         sizeof(std::int32_t))
            .data);
    auto* wts = reinterpret_cast<float*>(
        workspace
            .alloc_bytes(static_cast<std::size_t>(T) * static_cast<std::size_t>(spec.top_k) *
                         sizeof(float))
            .data);
    constexpr float nvfp4_div = 1.0F;
    const bool direct_nvfp4_pkt =
        (layout.tag == common::kMoePacketTagNvfp4) &&
        common::is_moe_nvfp4_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_nvfp4_qtype(spec.ffn.down_qtype);
    const bool direct_fp8_pkt =
        (layout.tag == common::kMoePacketTagFp8Group128) &&
        common::is_moe_fp8_non_mx_qtype(spec.ffn.gate_up_qtype) &&
        common::is_moe_fp8_non_mx_qtype(spec.ffn.down_qtype);
    const bool direct_mxfp8_pkt =
        (layout.tag == common::kMoePacketTagMxfp8) &&
        spec.ffn.gate_up_qtype == QType::MXFP8 && spec.ffn.down_qtype == QType::MXFP8;
    const bool any_direct = direct_nvfp4_pkt || direct_fp8_pkt || direct_mxfp8_pkt;
    const bool need_bf16  = !any_direct || (shared.kind != SharedExpertKind::None);
    const std::size_t H   = static_cast<std::size_t>(spec.ffn.hidden);
    __nv_bfloat16* x_bf16 =
        need_bf16
            ? reinterpret_cast<__nv_bfloat16*>(
                  workspace.alloc_bytes(static_cast<std::size_t>(T) * H * sizeof(std::uint16_t))
                      .data)
            : nullptr;

    PreQuantizedInput preq{};
    std::uint8_t* qcodes = nullptr;
    void* qscales        = nullptr;
    if (direct_nvfp4_pkt) {
        qcodes = reinterpret_cast<std::uint8_t*>(
            workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 1)).data);
        qscales            = workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 4)).data;
        preq.kind          = cuda_detail::kPktTagNvfp4RowMajor;
        preq.codes         = qcodes;
        preq.scales        = qscales;
        preq.scale_stride  = spec.ffn.hidden >> 4;
        preq.nvfp4_divisor = nvfp4_div;
    } else if (direct_fp8_pkt) {
        qcodes = reinterpret_cast<std::uint8_t*>(
            workspace.alloc_bytes(static_cast<std::size_t>(T) * H).data);
        qscales =
            workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 7) * sizeof(float)).data;
        preq.kind        = common::kPktTagFp8BlockA8;
        preq.codes       = qcodes;
        preq.scales      = qscales;
        preq.fp8_group_k = 128;
    } else if (direct_mxfp8_pkt) {
        qcodes = reinterpret_cast<std::uint8_t*>(
            workspace.alloc_bytes(static_cast<std::size_t>(T) * H).data);
        qscales          = workspace.alloc_bytes(static_cast<std::size_t>(T) * (H >> 5)).data;
        preq.kind        = common::kPktTagMxfp8A8;
        preq.codes       = qcodes;
        preq.scales      = qscales;
        preq.fp8_group_k = 32;
    }

    v100::moe::launch_unpack_token_packet(packet.opaque_storage.data, T, spec.ffn.hidden,
                                          spec.top_k, layout, nvfp4_div, ids, wts, x_bf16, qcodes,
                                          qscales, cuda_stream_of(exec));

    dispatch_routed_moe_core(x_bf16, T, spec, experts, ids, wts, subset, shared_spec, shared,
                             epilogue, out, workspace, exec, opts, preq);
}

std::size_t fused_moe_workspace_capacity_bytes(const FusedMoeSpec& spec, ExpertSubsetKind subset,
                                               DType output_dtype, MoeEpilogue epilogue,
                                               std::int32_t min_tokens, std::int32_t max_tokens) {
    return common::plan_fused_moe_workspace_bytes(spec, subset, output_dtype, epilogue, min_tokens,
                                                  max_tokens, target_hw::kChipProfile);
}

void fused_moe(const Tensor& x, const FusedMoeSpec& spec, const FusedMoeWeights& weights,
               ExpertSubset subset, MoeEpilogue epilogue, Tensor& out, WorkspaceArena& workspace,
               const ExecutionView& exec, const MoeExecOptions& opts) {
    if (!exec.valid()) { throw std::invalid_argument("fused_moe: invalid ExecutionView"); }
    common::validate_fused_moe_spec(spec);
    const std::int32_t T = x.ne[1];
    common::validate_moe_io_tensors(&x, spec.routed.ffn.hidden, T, out.dtype, epilogue, out, opts,
                                    true, exec.device_id());
    common::validate_moe_subset(subset, spec.routed.experts, true, exec.device_id());
    common::validate_moe_hit_counter(opts.hit_counter, spec.routed.experts);
    common::validate_moe_experts_device(weights.routed, spec.routed, subset.kind, exec.device_id());

    auto scope = workspace.scope();

    Tensor shared_coeff_t{};
    if (spec.routing.has_shared_gate) {
        shared_coeff_t = workspace.alloc_tensor(DType::FP32, {T});
    }

    if (subset.kind == ExpertSubsetKind::None) {
        if (spec.routing.has_shared_gate) {
            auto rscope = workspace.scope();
            auto ids_t  = workspace.alloc_tensor(DType::I32, {spec.routing.top_k, T});
            auto wts_t  = workspace.alloc_tensor(DType::FP32, {spec.routing.top_k, T});
            ExpertRoutes dummy{ids_t, wts_t};
            run_route_tokens_impl(x, spec.routing, weights.routing, dummy, &shared_coeff_t,
                                  workspace, exec, opts);
        }
        SharedExpertTerm sh_term{spec.shared.kind, weights.shared, shared_coeff_t,
                                 spec.shared.ffn.gate_up_policy, spec.shared.ffn.down_policy};
        common::validate_shared_expert_term(sh_term, spec.shared, T, exec.device_id());
        dispatch_routed_moe_core(static_cast<const __nv_bfloat16*>(x.data), T, spec.routed,
                                 weights.routed, nullptr, nullptr, subset, spec.shared, sh_term,
                                 epilogue, out, workspace, exec, opts);
        return;
    }

    auto ids_t = workspace.alloc_tensor(DType::I32, {spec.routing.top_k, T});
    auto wts_t = workspace.alloc_tensor(DType::FP32, {spec.routing.top_k, T});
    ExpertRoutes routes{ids_t, wts_t};

    SharedExpertTerm sh_term{spec.shared.kind, weights.shared, shared_coeff_t,
                             spec.shared.ffn.gate_up_policy, spec.shared.ffn.down_policy};
    common::validate_shared_expert_term(sh_term, spec.shared, T, exec.device_id());

    const auto* x_bf16  = static_cast<const __nv_bfloat16*>(x.data);
    const auto validity = v100::moe::make_device_validity(opts);

    SharedJoinGuard shared_guard{};
    const __nv_bfloat16* prelaunched_shared_out = nullptr;
    const bool overlap_shared =
        (spec.shared.kind != SharedExpertKind::None) && (T <= kConcurrentSharedMaxTokens);
    if (overlap_shared) {
        prelaunched_shared_out = launch_shared_expert_concurrent(
            x_bf16, T, spec.shared, sh_term, validity, workspace, exec, shared_guard);
    }

    {
        auto rscope = workspace.scope();
        run_route_tokens_impl(x, spec.routing, weights.routing, routes,
                              spec.routing.has_shared_gate ? &shared_coeff_t : nullptr, workspace,
                              exec, opts);
    }

    dispatch_routed_moe_core(x_bf16, T, spec.routed, weights.routed,
                             static_cast<const std::int32_t*>(routes.ids.data),
                             static_cast<const float*>(routes.coefficients.data), subset,
                             spec.shared, sh_term, epilogue, out, workspace, exec, opts, {},
                             prelaunched_shared_out, overlap_shared ? &shared_guard : nullptr);
}

} // namespace ninfer::ops
