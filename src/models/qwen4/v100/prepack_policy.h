#pragma once

#include "core/layout.h"
#include "models/qwen4/definition.h"

#include <cstdint>
#include <span>
#include <unordered_set>
#include <variant>

namespace ninfer::models::qwen4::v100 {

enum class VoltaPrepackKind { None, Fp8, Q8, Q4 };

inline VoltaPrepackKind prepack_kind(const WeightGeometry& g, bool paired) noexcept {
    if (g.shape.size() != 2) return VoltaPrepackKind::None;
    const auto n = g.shape[0];
    const auto k = g.shape[1];
    if ((n % (paired ? 64 : 32)) != 0) return VoltaPrepackKind::None;
    if (g.format == QType::FP8_E4M3FN_ROW_BF16 && g.layout == QuantLayout::RowScale &&
        (k % 128) == 0)
        return VoltaPrepackKind::Fp8;
    if (g.format == QType::Q8_G32_FP16 && g.layout == QuantLayout::RowSplit &&
        g.padded_columns == k && (k % 128) == 0)
        return VoltaPrepackKind::Q8;
    if (g.format == QType::Q4_G64_FP16 && g.layout == QuantLayout::RowSplit && !paired &&
        g.padded_columns == k && (k % 64) == 0)
        return VoltaPrepackKind::Q4;
    return VoltaPrepackKind::None;
}

// Single authoritative VoltaQpn prepack policy shared by both startup workspace planning
// (execution/profile.cpp) and weight materialization (load.cpp).
template <class OnEligible>
void visit_volta_prepack_parents(const ModelWeights& w, std::span<const BoundWeight> bound,
                                 OnEligible&& on_eligible) {
    std::unordered_set<const WeightParent*> excluded;
    auto exclude_id = [&](WeightId id) {
        if (id.index >= bound.size()) return;
        for (const auto& part : bound[id.index].view.parts)
            if (part.parent) excluded.insert(part.parent);
    };
    auto exclude_hc = [&](const HcWeights& hc) {
        exclude_id(hc.down);
        exclude_id(hc.up);
    };
    for (const auto& bw : bound) {
        for (const auto& part : bw.view.parts) {
            if (!part.parent) continue;
            const auto& g = part.parent->geometry;
            if (g.shape.size() != 2 || g.shape[1] == 0) {
                excluded.insert(part.parent);
                continue;
            }
            const auto tile_elems = std::uint64_t{32} * g.shape[1];
            if ((part.begin % tile_elems) != 0 || (part.end % tile_elems) != 0)
                excluded.insert(part.parent);
        }
    }
    exclude_id(w.text.embedding);
    exclude_hc(w.text.final_hc);
    for (const auto& layer : w.text.layers) {
        exclude_hc(layer.attention_hc);
        exclude_hc(layer.ffn_hc);
    }
    if (w.mtp) {
        exclude_id(w.mtp->embedding);
        exclude_hc(w.mtp->layer.attention_hc);
        exclude_hc(w.mtp->layer.ffn_hc);
        exclude_hc(w.mtp->final_hc);
    }
    if (w.draft) exclude_id(w.draft->token_embedding);

    std::unordered_set<const WeightParent*> visited;
    auto visit_parent = [&](const WeightParent* parent, bool paired) {
        if (!parent || excluded.count(parent) || !visited.insert(parent).second) return;
        const auto kind = prepack_kind(parent->geometry, paired);
        if (kind != VoltaPrepackKind::None) on_eligible(parent, kind);
    };
    auto visit_id = [&](WeightId id, bool paired = false) {
        if (id.index >= bound.size()) return;
        const auto& view = bound[id.index].view;
        if (view.parts.size() != 1) return;
        visit_parent(view.parts[0].parent, paired);
    };
    auto visit_block = [&](const BlockWeights& blk) {
        if (const auto* gdn = std::get_if<GdnWeights>(&blk.mixer)) {
            visit_id(gdn->query);
            visit_id(gdn->key);
            visit_id(gdn->value);
            visit_id(gdn->z);
            visit_id(gdn->output);
        } else {
            const auto& qsa = std::get<QsaWeights>(blk.mixer);
            visit_id(qsa.key);
            visit_id(qsa.value);
            visit_id(qsa.index_key);
            visit_id(qsa.query);
            visit_id(qsa.gate);
            visit_id(qsa.index_query);
            visit_id(qsa.output);
        }
        if (const auto* dense = std::get_if<DenseWeights>(&blk.ffn)) {
            visit_id(dense->gate, true);
            visit_id(dense->up, true);
            visit_id(dense->down);
        } else {
            const auto& moe = std::get<MoeWeights>(blk.ffn);
            visit_id(moe.shared_gate, true);
            visit_id(moe.shared_up, true);
            visit_id(moe.shared_down);
        }
    };

    visit_id(w.text.head);
    for (const auto& layer : w.text.layers) visit_block(layer);
    if (w.text.ple) {
        visit_id(w.text.ple->key);
        visit_id(w.text.ple->value);
    }
    if (w.mtp) {
        visit_id(w.mtp->head);
        visit_id(w.mtp->fc_embedding);
        visit_id(w.mtp->fc_hidden);
        visit_block(w.mtp->layer);
    }
    if (w.draft) {
        visit_id(w.draft->feature_projection);
        visit_id(w.draft->output_head);
        for (const auto& layer : w.draft->layers) {
            visit_id(layer.attention.query);
            visit_id(layer.attention.key);
            visit_id(layer.attention.value);
            visit_id(layer.attention.output);
            visit_id(layer.mlp.gate, true);
            visit_id(layer.mlp.up, true);
            visit_id(layer.mlp.down);
        }
    }
}

} // namespace ninfer::models::qwen4::v100
