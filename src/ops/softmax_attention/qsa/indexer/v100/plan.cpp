#include "ops/softmax_attention/qsa/indexer/plan.h"

#include <algorithm>

namespace ninfer::ops::detail::qsa {
namespace {
constexpr int kPrefillScoreBudget = 32 * 1024 * 1024;
constexpr int kGraphScoreBudget   = 32 * 1024 * 1024;
constexpr int kGraphPatchMaxSlots = 256;

int graph_score_slots(int columns) {
    return std::max(1, std::min(kGraphPatchMaxSlots, kGraphScoreBudget / int(columns * sizeof(float))));
}
} // namespace

int indexer_workspace_breakpoint(int batch, ContextBucket bucket) {
    return graph_score_slots(context_bucket_tokens(bucket) / 4) / batch;
}

IndexerPlan select_indexer_plan(int tokens, int batch, ContextBucket bucket) {
    const auto slots      = std::int64_t(tokens) * batch;
    const int columns     = context_bucket_tokens(bucket) / 4;
    const int parts       = columns <= kIndexerSelected ? 0 : std::max(1, columns / kIndexerPartition);
    const int patch_nodes = slots <= kGraphPatchMaxSlots ? 3 : 0;
    if (!parts) return {tokens, 0, columns, 0, batch, false, patch_nodes};

    // Volta has no thread-block clusters, so partition scores always live in global scratch.
    const int budget_slots = std::max(1, (patch_nodes ? kGraphScoreBudget : kPrefillScoreBudget) /
                                             int(columns * sizeof(float)));
    const int capacity     = std::min(patch_nodes ? int(slots) : 4096, budget_slots);
    const int rows         = std::min(batch, capacity);
    const int width        = std::max(1, std::min(tokens, capacity / rows));
    return {width, rows * width, columns, parts, rows, false, patch_nodes};
}

IndexerWindowPlan select_indexer_window(IndexerPlan plan, int width, int batch, int sms, bool,
                                        int max_query_span) {
    const auto slots = std::int64_t(width) * batch;
    if (!plan.partitions) return {0, 0, indexer_workers(2, sms, slots)};
    const int span = std::min(width, max_query_span);
    if (plan.window_queries <= 4 && plan.columns > kIndexerPartition && span <= 2) {
        const auto tiles = slots * (plan.columns / kIndexerKeyTile);
        return {1, indexer_workers(4, sms, tiles), int(slots * plan.partitions), 2,
                IndexerScore::Simt16};
    }
    const int tile    = span <= 4 ? 4 : span <= 8 ? 8 : span <= 16 ? 16 : 32;
    const int groups  = ((width + tile - 1) / tile) * batch;
    const auto tiles  = std::int64_t(groups) * (plan.columns / kIndexerStageKeys<kIndexHeadDim>);
    const int workers = indexer_workers(4, sms, tiles);
    const int stripes = (workers + groups - 1) / groups;
    return {tile, stripes * groups, int(slots * plan.partitions), 2};
}

} // namespace ninfer::ops::detail::qsa
