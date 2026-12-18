#include "ninfer/ops/gdn_input_conv.h"
#include "ops/linear_attention/gated_delta_net/control/execute.h"
#include "ops/linear_attention/gated_delta_net/input_conv/execute.h"
#include "ops/linear_attention/gated_delta_net/input_conv/workspace.h"
#include "ops/common/host/operands.h"
#include "core/platform.h"
#include "ops/linear_attention/gated_delta_net/input_conv/fp8/control_launch.h"
#if NINFER_TARGET_V100
#    include "ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.h"
#endif

namespace ninfer::ops {
namespace input = detail::gdn_input;
namespace ctrl  = detail::gdn_control;

namespace {
#if NINFER_TARGET_V100
bool supports_v100_qpn_conv_control(const input::WeightProfile& input_weights,
                                    QuantLayout input_layout, bool has_second_input,
                                    const ctrl::Geometry& control_geometry) {
    return !has_second_input && input_weights.format == input::Format::Fp8 &&
           input_layout == QuantLayout::VoltaQpn && input_weights.geometry.input_rows == 2048 &&
           input_weights.geometry.value_rows == 4096 && control_geometry.heads == 32;
}
#endif
} // namespace

std::size_t gdn_input_proj_conv_control_workspace_capacity_bytes(const ProjectionProfile& weights,
                                                                 const ProjectionProfile& control,
                                                                 int batch, int first, int last) {
    const auto input_weights   = input::describe_profile(weights);
    const auto control_weights = ctrl::describe_profile(control);
    if (control_weights.input_rows != input_weights.geometry.input_rows)
        throw std::invalid_argument(
            "GDN input and control projections require the same input width");
    input::validate_batch_interval(input::Publication::Snapshot, batch, first, last);
#if NINFER_TARGET_V100
    if (supports_v100_qpn_conv_control(input_weights, weights.first.layout,
                                       weights.second.has_value(), control_weights)) {
        // Tokens in [1, 8] execute the scratch-free fused VoltaQpn conv+control kernel.
        if (last <= 8) return 0;
        const int fallback_first = std::max(9, first);
        return std::max(
            input::convolution_capacity(input_weights, input::Publication::Record, batch,
                                        fallback_first, last),
            ctrl::capacity(control_weights, false, batch * fallback_first, batch * last));
    }
#endif
    std::size_t need = 0;
    if (first == 1)
        need = input::convolution_capacity(input_weights, input::Publication::Update, batch, 1, 1);
    if (last >= 2)
        need = std::max(need, input::convolution_capacity(input_weights, input::Publication::Record,
                                                          batch, std::max(2, first), last));
    return std::max(need, ctrl::capacity(control_weights, false, batch * first, batch * last));
}

void gdn_input_proj_conv_control(const Tensor& x, const ProjectionWeights& weights,
                                 const Tensor& conv, ConstStateFieldView source,
                                 GdnConvDestination destination, const Tensor& valid,
                                 GdnConvOutputs out, GdnConvControl control, MemoryArena& workspace,
                                 CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gdn_input_proj_conv_control";
    operand::device(workspace.device(), execution.device(), op, "workspace");
    const auto input_weights   = input::describe_weights(weights);
    const auto control_weights = ctrl::describe_weights(control.weights);
    input::validate_weights(input_weights);
    ctrl::validate_weights(control_weights);
    auto* dst                = std::get_if<StateFieldView>(&destination);
    auto& destination_tensor = dst ? dst->records.byte_offsets : std::get<Tensor>(destination);
    const auto publication   = dst ? input::Publication::Update : input::Publication::Record;
    const auto batch = input::validate_convolution(x, input_weights, conv, source, valid, out,
                                                   publication, destination_tensor);
    if (dst)
        input::validate_update_destination(*dst, input_weights.geometry.channels(), batch,
                                           execution.device());
    const auto flat = x.view({input_weights.geometry.input_rows, batch.columns()});
    ctrl::validate_projection(flat, control_weights, control.a_log, control.dt_bias, control.out);
    const auto plan = input::select_conv_plan(input_weights, batch);
    const auto control_plan =
        ctrl::select_projection_plan(control_weights.geometry, batch.columns());
#if NINFER_TARGET_V100
    const bool use_v100_qpn =
        supports_v100_qpn_conv_control(input_weights, input_weights.first->layout,
                                       input_weights.second != nullptr, control_weights.geometry) &&
        batch.tokens >= 1 && batch.tokens <= 8;
#else
    constexpr bool use_v100_qpn = false;
#endif
    const auto bytes =
        use_v100_qpn
            ? std::size_t(0)
            : std::max(input::workspace_bytes(input_weights, plan.projection, batch.columns(),
                                              dst && plan.materialized()),
                       ctrl::workspace_bytes(control_weights.geometry, control_plan,
                                             batch.columns()));
    const std::array<const Tensor*, 13> tensors{&x,
                                                &conv,
                                                &source.records.byte_offsets,
                                                &valid,
                                                &destination_tensor,
                                                &out.query,
                                                &out.key,
                                                &out.value,
                                                &out.z,
                                                &control.a_log,
                                                &control.dt_bias,
                                                &control.out.g,
                                                &control.out.beta};
    {
        auto scope         = workspace.scope();
        const auto scratch = bytes ? workspace.alloc_bytes(bytes, 256) : MemorySpan{};
        input::validate_storage(input_weights, tensors, execution, scratch,
                                &source.records.byte_offsets, dst ? &destination_tensor : nullptr);
        ctrl::validate_storage(&control_weights, {}, execution, scratch);
        for (auto* weight : {control_weights.first, control_weights.second}) {
            if (!weight) continue;
            const auto r = ctrl::weight_storage(*weight);
            for (const auto* tensor : tensors) {
                if (tensor->data && operand::overlaps(operand::blocks(*tensor, op), r))
                    throw std::invalid_argument("GDN convolution operand overlaps control weights");
            }
            for (auto* other : {input_weights.first, input_weights.second})
                if (other)
                    operand::disjoint(r, operand::range(other->payload, other->payload_bytes, op),
                                      op);
        }
    }
#if NINFER_TARGET_V100
    if (use_v100_qpn) {
        return detail::gdn_v100::launch_qpn_conv_control(
            x, *input_weights.first, conv, source, destination, valid, out, control_weights,
            control, batch, execution.stream());
    }
#endif
    if (plan.kernel == input::ConvKernel::Fp8Fused && input_weights.geometry.input_rows == 2048)
        return detail::gdn_fp8_n12288_k2048::launch_control(
            x, *input_weights.first, conv, source, destination, valid, out, *control_weights.first,
            control, execution.stream());
    {
        auto scope         = workspace.scope();
        const auto scratch = ctrl::allocate_workspace(workspace, control_weights.geometry,
                                                      control_plan, batch.columns());
        ctrl::execute_projection(flat, control_weights, control.a_log, control.dt_bias, control.out,
                                 control_plan, scratch, execution);
    }
    auto scope         = workspace.scope();
    const auto scratch = input::allocate_workspace(workspace, input_weights, plan.projection,
                                                   batch.columns(), dst && plan.materialized());
    if (dst) {
        const input::HistoryDestination publish{
            dst->records.storage.data, static_cast<const std::int64_t*>(destination_tensor.data),
            nullptr, dst->field.tensor.region.offset, 0};
        input::launch_snapshot(x, input_weights, conv, source, publish, valid, out, batch, plan,
                               scratch, execution.stream());
    } else
        input::launch_record(x, input_weights, conv, source, valid, out, destination_tensor, batch,
                             plan, scratch, execution.stream());
}

} // namespace ninfer::ops
