#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "common/linear_attention/operands.h"
#include "common/linear_attention/planner.h"
#include "common/numeric/math.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace ninfer::ops::v100::linear_attn {

inline constexpr std::int32_t kV100KdaChunkSize        = common::kLinearChunkSize; // 16
inline constexpr std::int32_t kV100KdaMinChunkTokens   = 12;
inline constexpr std::size_t kV100KdaChunk16Bytes      = 15104; // 59 * 256B
inline constexpr std::size_t kV100KdaWindowBudgetBytes = 4ULL << 20; // L2-friendly (~67% of 6 MiB)
inline constexpr std::int32_t kV100KdaMinWindowChunks  = 4;
inline constexpr std::int32_t kV100KdaMaxWindowChunks  = 128;

struct V100KdaWorkspacePlan {
    std::int32_t window_chunks = 0;
    std::int32_t max_chunks    = 0;
    bool needs_chunked         = false;
    bool needs_multi_window    = false;
    bool needs_fp32_carry      = false;
    std::int32_t carry_slots   = 0;

    LayoutRegion packets{};
    LayoutRegion fp32_carry{};
    LayoutRegion ragged_header{};
    LayoutRegion short_segments{};
    LayoutRegion chunked_entries{};
    std::size_t total_bytes = 0;
};

[[nodiscard]] inline std::int32_t max_ragged_chunks16(std::int32_t total_tokens,
                                                      std::int32_t num_seqs) noexcept {
    if (total_tokens < kV100KdaMinChunkTokens || num_seqs <= 0) { return 0; }
    const std::int64_t m_max =
        std::min<std::int64_t>(num_seqs, static_cast<std::int64_t>(total_tokens) /
                                             kV100KdaMinChunkTokens);
    if (m_max <= 0) { return 0; }
    return static_cast<std::int32_t>(
        (static_cast<std::int64_t>(total_tokens) + m_max * (kV100KdaChunkSize - 1)) /
        kV100KdaChunkSize);
}

[[nodiscard]] inline V100KdaWorkspacePlan
plan_v100_kda_workspace(LinearAttentionGeometry geom, std::int32_t max_tokens,
                        std::int32_t max_seqs, bool is_ragged, DType state_dtype) {
    V100KdaWorkspacePlan plan{};
    const std::int32_t total_chunks =
        is_ragged ? max_ragged_chunks16(max_tokens, max_seqs)
                  : (max_tokens >= kV100KdaMinChunkTokens
                         ? common::div_up(max_tokens, kV100KdaChunkSize)
                         : 0);
    plan.max_chunks = total_chunks;
    if (total_chunks == 0) { return plan; }

    const std::size_t per_chunk =
        static_cast<std::size_t>(geom.value_heads) * kV100KdaChunk16Bytes;
    const std::size_t raw_cap = per_chunk > 0 ? (kV100KdaWindowBudgetBytes / per_chunk) : 0;
    const std::int32_t cap    = static_cast<std::int32_t>(
        std::clamp<std::int64_t>(static_cast<std::int64_t>(raw_cap), kV100KdaMinWindowChunks,
                                 kV100KdaMaxWindowChunks));

    plan.needs_chunked      = true;
    plan.window_chunks      = std::min(total_chunks, cap);
    plan.needs_multi_window = total_chunks > plan.window_chunks;
    plan.needs_fp32_carry   = plan.needs_multi_window && (state_dtype == DType::BF16);
    plan.carry_slots        = plan.needs_fp32_carry ? (is_ragged ? 2 : 1) : 0;

    if (static_cast<std::size_t>(plan.window_chunks) >
        std::numeric_limits<std::size_t>::max() / std::max<std::size_t>(1, per_chunk)) {
        throw std::overflow_error("KDA V100 BT=16 workspace size overflow");
    }

    LayoutBuilder builder;
    const std::size_t pkt_bytes =
        static_cast<std::size_t>(plan.window_chunks) * per_chunk;
    plan.packets = builder.add(pkt_bytes, 256, "kda.v100.pkt16");

    if (plan.carry_slots > 0) {
        const std::size_t one_state_fp32 = static_cast<std::size_t>(geom.value_heads) *
                                           static_cast<std::size_t>(geom.value_dim) *
                                           static_cast<std::size_t>(geom.key_dim) * sizeof(float);
        plan.fp32_carry = builder.add(static_cast<std::size_t>(plan.carry_slots) * one_state_fp32,
                                      256, "kda.v100.fp32_carry");
    }

    if (is_ragged) {
        plan.ragged_header = builder.add(sizeof(common::RaggedChunkHeader), 64, "kda.v100.rhdr");
        plan.short_segments =
            builder.add(static_cast<std::size_t>(max_seqs) * sizeof(std::int32_t), 64,
                        "kda.v100.short_segs");
        plan.chunked_entries =
            builder.add(static_cast<std::size_t>(max_seqs) * sizeof(common::RaggedChunkEntry), 64,
                        "kda.v100.chunked_entries");
    }

    plan.total_bytes = builder.finish(256, "V100KdaChunk16Workspace");
    return plan;
}

struct KdaKernelArgs {
    const void* q;
    const void* k;
    const void* v;
    const void* g;
    const void* beta;
    const float* a_log;
    const float* dt_bias;
    const void* state_in;
    void* state_out;
    const std::int64_t* src_offsets;
    const std::int64_t* dst_offsets;
    const std::int32_t* valid_columns;
    void* out;
    DType state_dtype;
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t width;
    std::int32_t batch;
    float lower_bound;
    float scale;
    bool normalize_qk;
};

void launch_kda_recurrent_direct(const KdaKernelArgs& args, cudaStream_t stream);
void launch_kda_recurrent_batched(const KdaKernelArgs& args, cudaStream_t stream);
void launch_kda_recurrent_ragged_short(const KdaKernelArgs& args,
                                       const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments,
                                       std::int32_t max_seqs, cudaStream_t stream);

void launch_kda_chunked_single(const KdaKernelArgs& args, const V100KdaWorkspacePlan& ws_plan,
                               MemorySpan scratch, cudaStream_t stream);

void launch_kda_chunked_ragged(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                               const V100KdaWorkspacePlan& ws_plan, MemorySpan scratch,
                               cudaStream_t stream);

void launch_kda_replay_record(const KdaKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, cudaStream_t stream);

void launch_kda_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v, cudaStream_t stream);

void launch_kda_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v, cudaStream_t stream);

} // namespace ninfer::ops::v100::linear_attn
