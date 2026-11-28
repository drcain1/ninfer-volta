#include "models/qwen3_5/load.h"

#include "core/platform.h"
#include "models/common/bindings.h"
#if NINFER_TARGET_V100
#    include "ninfer/ops/volta_fused.h"
#endif

namespace ninfer::models::qwen3_5 {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::vector<Device> devices, std::vector<Device> bank_devices)
    : reader_(&reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)), devices_(std::move(devices)),
      bank_devices_(std::move(bank_devices)) {}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda,
                              std::optional<Device> main_experts,
                              DraftGatherPlacement draft_gathers) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("model definition belongs to another artifact");
    const auto expert_device = main_experts.value_or(cuda);
    if (cuda.type() != DeviceType::CUDA ||
        (expert_device != cuda && expert_device != Device::cpu()))
        throw artifact::ArtifactError("weight placement requires the selected GPU or CPU");
    std::vector<Device> devices(definition->weight_data().size(), cuda);
    std::vector<Device> banks(definition->expert_banks().size(), cuda);
    for (const auto& layer : definition->weights().text.layers) {
        if (const auto* moe = std::get_if<MoeWeights>(&layer.ffn)) {
            banks[moe->bank.index] = expert_device;
            for (const auto& expert : moe->experts)
                for (const auto id : {expert.gate, expert.up, expert.down})
                    devices[id.index] = expert_device;
        }
    }
    std::vector<artifact::PlacementRequest> requests;
    std::vector<artifact::ObjectHandle> mapped_objects;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& weights     = definition->weights();
        const bool is_codebook  = weights.draft && weights.draft->selector &&
                                  (i == weights.draft->selector->predecessor_codebook.index ||
                                   i == weights.draft->selector->successor_codebook.index);
        const bool is_embedding = i == weights.text.token_embedding.index;
        const bool mapped =
            (draft_gathers == DraftGatherPlacement::SelectorCodebooks && is_codebook) ||
            (draft_gathers == DraftGatherPlacement::AllDraftGathers &&
             (is_codebook || is_embedding));
        const auto storage_device = mapped ? Device::cpu() : devices[i];
        for (const auto& part : definition->parameter({i}).binding.parts) {
            requests.push_back({part.object, storage_device,
                                storage_device == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                                : artifact::HostAccess::CpuOnly});
            if (mapped) mapped_objects.push_back(part.object);
        }
    }
    auto storage = artifact::plan_materialization(reader, requests);
    ResolvedLoadPlan plan(reader, std::move(definition), std::move(storage), std::move(devices),
                          std::move(banks));
    plan.mapped_objects_ = std::move(mapped_objects);
    return plan;
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("load plan was already consumed");
    auto definition = std::move(plan.definition_);
    auto backing    = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                            device.transfer_view(), observer);
    for (auto object : plan.mapped_objects_) backing.expose_registered_parent(object);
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
    if (definition->config().draft && definition->config().draft->dflash2 &&
        definition->weights().draft) {
        auto prepack_parent = [&](const WeightParent* parent, bool paired) {
            if (!parent || parent->device != device.device()) return;
            auto& mutable_parent = const_cast<WeightParent&>(*parent);
            auto& g              = mutable_parent.geometry;
            if (g.layout != QuantLayout::RowSplit || g.shape.size() != 2) return;
            const auto n = g.shape[0], k = g.shape[1];
            if (g.padded_columns != k || (n % (paired ? 64 : 32)) != 0) return;
            Weight w{};
            w.device          = mutable_parent.device;
            w.qtype           = g.format;
            w.layout          = g.layout;
            w.n               = static_cast<std::int32_t>(n);
            w.k               = static_cast<std::int32_t>(k);
            w.padded_shape[0] = w.n;
            w.padded_shape[1] = w.k;
            w.qdata           = mutable_parent.data;
            w.scales          = mutable_parent.data + g.scale_offset;
            if (g.format == QType::Q8_G32_FP16 && (k % 128) == 0) {
                ops::volta_prepack_q8_qpn(w, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
            } else if (g.format == QType::Q4_G64_FP16 && !paired && (k % 64) == 0) {
                ops::volta_prepack_q4_qpn(w, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
            }
        };
        const auto& draft = *definition->weights().draft;
        {
            const auto& fpv = bound.at(draft.feature_projection.index).view;
            if (is_complete_weight(fpv)) prepack_parent(fpv.parts.front().parent, false);
        }
        auto aligned_q8_slice = [](const WeightView& v, const WeightParent* parent) {
            if (v.parts.size() != 1 || v.parts[0].parent != parent) return false;
            const auto& g = parent->geometry;
            if (g.shape.size() != 2 || g.shape[1] == 0) return false;
            const auto tile_elems = std::uint64_t{32} * g.shape[1];
            return (v.parts[0].begin % tile_elems) == 0 && (v.parts[0].end % tile_elems) == 0;
        };
        for (const auto& layer : draft.layers) {
            const auto& a   = layer.attention;
            const auto& qv  = bound.at(a.query.index).view;
            const auto& kv  = bound.at(a.key.index).view;
            const auto& vv  = bound.at(a.value.index).view;
            const auto& ckv = bound.at(a.context_key.index).view;
            const auto& cvv = bound.at(a.context_value.index).view;
            const auto* qkv_parent = qv.parts.empty() ? nullptr : qv.parts[0].parent;
            const bool ckv_shared  = qkv_parent && !ckv.parts.empty() && ckv.parts[0].parent == qkv_parent;
            const bool cvv_shared  = qkv_parent && !cvv.parts.empty() && cvv.parts[0].parent == qkv_parent;
            const bool context_ok =
                (!ckv_shared || aligned_q8_slice(ckv, qkv_parent)) &&
                (!cvv_shared || aligned_q8_slice(cvv, qkv_parent));
            if (context_ok && qv.parts.size() == 1 && kv.parts.size() == 1 &&
                vv.parts.size() == 1 && qkv_parent &&
                qkv_parent == kv.parts[0].parent &&
                qkv_parent == vv.parts[0].parent && qv.parts[0].begin == 0 &&
                qv.parts[0].end == kv.parts[0].begin && kv.parts[0].end == vv.parts[0].begin &&
                vv.parts[0].end == qkv_parent->geometry.elements) {
                prepack_parent(qkv_parent, false);
            }
            if (!ckv_shared && is_complete_weight(ckv))
                prepack_parent(ckv.parts.front().parent, false);
            if (!cvv_shared && is_complete_weight(cvv))
                prepack_parent(cvv.parts.front().parent, false);
            const auto& ov = bound.at(a.output.index).view;
            if (is_complete_weight(ov)) prepack_parent(ov.parts.front().parent, false);
            const auto& gv = bound.at(layer.mlp.gate.index).view;
            const auto& uv = bound.at(layer.mlp.up.index).view;
            if (gv.parts.size() == 1 && uv.parts.size() == 1 && gv.parts[0].parent &&
                gv.parts[0].parent == uv.parts[0].parent && gv.parts[0].begin == 0 &&
                gv.parts[0].end == uv.parts[0].begin &&
                uv.parts[0].end == gv.parts[0].parent->geometry.elements) {
                prepack_parent(gv.parts[0].parent, true);
            }
            const auto& dv = bound.at(layer.mlp.down.index).view;
            if (is_complete_weight(dv)) prepack_parent(dv.parts.front().parent, false);
        }
        if (definition->weights().proposal) {
            const auto& hv = bound.at(definition->weights().proposal->head.index).view;
            if (is_complete_weight(hv)) prepack_parent(hv.parts.front().parent, false);
        }
    }
#endif
    return std::unique_ptr<ModelShard>(new ModelShard(std::move(definition), std::move(backing),
                                                      std::move(bound), std::move(banks)));
}

} // namespace ninfer::models::qwen3_5
