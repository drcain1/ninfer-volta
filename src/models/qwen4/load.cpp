#include "models/qwen4/load.h"

#include "models/common/bindings.h"
#include "core/nf4.h"
#include "core/platform.h"
#include "models/qwen4/ple/placement.h"
#if NINFER_TARGET_V100
#    include "models/qwen4/v100/prepack_policy.h"
#    include "ninfer/ops/volta_fused.h"
#endif

namespace ninfer::models::qwen4 {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::vector<Device> devices, std::vector<Device> bank_devices,
                                   std::shared_ptr<const ple::disk::Table> ple)
    : reader_(&reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)), devices_(std::move(devices)),
      bank_devices_(std::move(bank_devices)), disk_ple_(std::move(ple)),
      rank_(plan_single_rank(*definition_)) {}

const ple::disk::Table& ResolvedLoadPlan::disk_ple_table() {
    if (rank_.ple_placement != ple::Placement::Disk)
        throw std::logic_error("load plan does not use Disk PLE");
    if (!disk_ple_)
        disk_ple_ =
            std::make_shared<const ple::disk::Table>(*reader_, definition_->ple_parameters());
    return *disk_ple_;
}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda,
                              std::optional<Device> main_experts,
                              std::optional<ple::Placement> placement,
                              std::shared_ptr<const ple::disk::Table> table,
                              const artifact::Reader* external_ple) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("model definition belongs to another artifact");
    if (!definition->config().text.ple)
        placement.reset();
    else if (!placement)
        throw artifact::ArtifactError("missing local Qwen4 PLE placement");
    if (placement) definition->ple_parameters().require_placement(*placement);
    if (placement == ple::Placement::Host) {
        ple::require_host_placement();
        const auto& params = definition->ple_parameters();
        if (params.row.bf16() &&
            (!external_ple || !params.external_artifact_id ||
             external_ple->artifact_id() != *params.external_artifact_id))
            throw artifact::ArtifactError("BF16 PLE requires its matching external table reader");
    }
    const auto expert_device = main_experts.value_or(cuda);
    if (cuda.type() != DeviceType::CUDA ||
        (expert_device != cuda && expert_device != Device::cpu()))
        throw artifact::ArtifactError("weight placement requires the selected GPU or CPU");
    std::vector<Device> devices(definition->weight_data().size(), cuda);
    std::vector<Device> banks(definition->expert_banks().size(), cuda);
    for (const auto& layer : definition->weights().text.layers) {
        if (!std::holds_alternative<MoeWeights>(layer.ffn)) continue;
        const auto& w = std::get<MoeWeights>(layer.ffn);
        for (const auto id : {w.gate, w.up, w.down}) devices[id.index] = expert_device;
        banks[w.bank.index] = expert_device;
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < devices.size(); ++i)
        for (const auto& part : definition->parameter({i}).binding.parts)
            requests.push_back({part.object, devices[i],
                                devices[i] == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                            : artifact::HostAccess::CpuOnly});
    std::vector<std::size_t> device_ple;
    if (placement == ple::Placement::Device) {
        for (const auto& shard : definition->ple_parameters().shards) {
            device_ple.push_back(requests.size());
            requests.push_back({shard.object, cuda, artifact::HostAccess::CpuOnly});
        }
    }
    auto storage = artifact::plan_materialization(reader, requests);
    ResolvedLoadPlan out(reader, std::move(definition), std::move(storage), std::move(devices),
                         std::move(banks), std::move(table));
    out.external_ple_        = external_ple;
    out.rank_.ple_placement  = placement;
    out.device_ple_requests_ = std::move(device_ple);
    return out;
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device, const artifact::Reader* external_ple) {
    if (rank.size == 1)
        return resolve_load(reader, std::move(definition), device, {}, rank.ple_placement, {},
                            external_ple);
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("rank definition belongs to another artifact");
    if (definition->config().text.ple)
        definition->ple_parameters().require_placement(ple::Placement::Device);
    if (definition->config().draft)
        throw std::invalid_argument("Qwen4 DFlash2 requires a single GPU");
    if (definition->config().text.ple && rank.ple_placement != ple::Placement::Device)
        throw artifact::ArtifactError("distributed Qwen4 requires Device PLE placement");
    auto selection = select_weights(reader, *definition, rank, device);
    auto storage   = artifact::plan_materialization(reader, selection.weights.requests);
    ResolvedLoadPlan out(reader, std::move(definition), std::move(storage), {}, {}, {});
    out.rank_      = std::move(rank);
    out.selection_ = std::move(selection);
    out.parents_.reserve(out.materialization_.tensors.size());
    for (const auto& tensor : out.materialization_.tensors)
        out.parents_.push_back({tensor.geometry, device, nullptr, {}});
    out.descriptions_ =
        bind_selected_weights(out.definition_->weight_data(), out.selection_->weights,
                              out.materialization_.requests, out.parents_);
    return out;
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("load plan was already consumed");
    if (plan.rank_.ple_placement == ple::Placement::Disk) (void)plan.disk_ple_table();
    auto definition         = std::move(plan.definition_);
    auto requests           = std::move(plan.materialization_.requests);
    const auto parent_count = plan.materialization_.tensors.size();
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    PleTable table;
    if (plan.rank_.ple_placement) {
        switch (*plan.rank_.ple_placement) {
        case ple::Placement::Host: {
            const auto& params = definition->ple_parameters();
            if (params.row.bf16() && !plan.external_ple_)
                throw artifact::ArtifactError("BF16 PLE requires its matching external table reader");
            table.emplace<ple::host::Table>(params.row.bf16() ? *plan.external_ple_ : *plan.reader_,
                                            params);
            break;
        }
        case ple::Placement::Disk:
            table = std::move(plan.disk_ple_);
            break;
        case ple::Placement::Device: {
            const auto& indices =
                plan.selection_ ? plan.selection_->ple : plan.device_ple_requests_;
            DevicePleTable device_table;
            device_table.decode =
                DeviceBuffer(device.device(), indices.size() * sizeof(Nf4Bf16Lut));
            for (std::size_t i = 0; i < indices.size(); ++i) {
                const auto shard_id = plan.rank_.ple_shards.begin + i;
                const auto& shard   = definition->ple_parameters().shards.at(shard_id);
                const auto& p       = backing.parent(requests.at(indices[i]), device.device());
                const auto lut      = make_nf4_bf16_lut(shard.divisor);
                const auto offset   = i * sizeof(lut);
                device_table.decode.copy_from_host(&lut, sizeof(lut), offset);
                device_table.shards.push_back(
                    {{p.data, p.geometry.matrix_scale_offset, device.device()},
                     Tensor(device_table.decode.span().subspan(offset, sizeof(lut)), DType::BF16,
                            {16, 128}),
                     static_cast<std::uint32_t>(shard.row_end - shard.geometry.shape[0]),
                     static_cast<std::uint32_t>(shard.geometry.shape[0])});
            }
            table = std::move(device_table);
            break;
        }
        }
    }
    if (plan.selection_) {
        auto out = std::unique_ptr<ModelShard>(
            new ModelShard(definition, std::move(backing), {}, {}, std::move(table)));
        out->rank_ = std::move(plan.rank_);
        out->local_parents_.reserve(parent_count);
        for (std::size_t i = 0; i < parent_count; ++i)
            out->local_parents_.push_back(out->backing_.parent({i}, device.device()));
        out->bound_ = bind_selected_weights(definition->weight_data(), plan.selection_->weights,
                                            requests, out->local_parents_);
        out->local_banks_         = bind_selected_experts(plan.selection_->weights, requests,
                                                          out->local_parents_, device.device());
        out->expert_descriptions_ = std::move(plan.selection_->weights.expert_descriptions);
        return out;
    }
    std::vector<PendingWeight> pending;
    pending.reserve(definition->weight_data().size());
    for (std::size_t i = 0; i < definition->weight_data().size(); ++i) {
        const auto& description = definition->weight_data()[i];
        pending.push_back(
            {definition->parameter({i}), description.uses, description.source_objects});
    }
    auto bound = resolve_weights(std::move(pending), backing, plan.devices_);
    auto banks = moe::bind_banks(definition->expert_banks(), backing, plan.bank_devices_);
#if NINFER_TARGET_V100
    v100::visit_volta_prepack_parents(
        definition->weights(), bound,
        [&](const WeightParent* parent, v100::VoltaPrepackKind kind) {
            if (parent->device != device.device()) return;
            auto& mutable_parent = const_cast<WeightParent&>(*parent);
            auto& g              = mutable_parent.geometry;
            Weight wt{};
            wt.device          = mutable_parent.device;
            wt.qtype           = g.format;
            wt.layout          = g.layout;
            wt.n               = static_cast<std::int32_t>(g.shape[0]);
            wt.k               = static_cast<std::int32_t>(g.shape[1]);
            wt.padded_shape[0] = wt.n;
            wt.padded_shape[1] = wt.k;
            wt.qdata           = mutable_parent.data;
            wt.scales          = mutable_parent.data + g.scale_offset;
            switch (kind) {
            case v100::VoltaPrepackKind::Fp8:
                ops::volta_prepack_fp8_qpn(wt, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
                break;
            case v100::VoltaPrepackKind::Q8:
                ops::volta_prepack_q8_qpn(wt, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
                break;
            case v100::VoltaPrepackKind::Q4:
                ops::volta_prepack_q4_qpn(wt, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
                break;
            case v100::VoltaPrepackKind::None:
                break;
            }
        });
#endif
    auto out = std::unique_ptr<ModelShard>(new ModelShard(std::move(definition), std::move(backing),
                                                          std::move(bound), std::move(banks),
                                                          std::move(table)));
    out->rank_ = std::move(plan.rank_);
    return out;
}

} // namespace ninfer::models::qwen4
