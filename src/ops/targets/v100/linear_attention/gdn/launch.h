#pragma once

#include "ninfer/core/layout.h"
#include "ninfer/ops/linear_attention/gdn.h"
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

inline constexpr std::int32_t kV100GdnChunkSize             = 64;
inline constexpr std::int32_t kV100GdnMinChunkTokens        = 128;
inline constexpr std::size_t kV100GdnQkChunk64Bytes         = 32768;
inline constexpr std::size_t kV100GdnControlChunk64Bytes    = 11520;
inline constexpr std::size_t kV100GdnFallbackChunk64Bytes   = 20480;
inline constexpr std::size_t kV100GdnWindowBudgetBytes      = 31ULL << 20;
inline constexpr std::int32_t kV100GdnMinWindowChunks       = 4;
inline constexpr std::int32_t kV100GdnMaxWindowChunks       = 64;

struct V100GdnWorkspacePlan {
    std::int32_t window_chunks = 0;
    std::int32_t max_chunks    = 0;
    bool needs_chunked         = false;
    bool needs_multi_window    = false;
    bool needs_fp32_carry      = false;
    std::int32_t carry_slots   = 0;

    LayoutRegion qk_packets{};
    LayoutRegion control_packets{};
    LayoutRegion fallback_packets{};
    LayoutRegion fp32_carry{};
    LayoutRegion ragged_header{};
    LayoutRegion short_segments{};
    LayoutRegion chunked_entries{};
    std::size_t total_bytes = 0;
};

[[nodiscard]] inline std::int32_t max_ragged_chunks64(std::int32_t total_tokens,
                                                      std::int32_t num_seqs) noexcept {
    if (total_tokens < kV100GdnMinChunkTokens || num_seqs <= 0) { return 0; }
    const std::int64_t m_max =
        std::min<std::int64_t>(num_seqs, static_cast<std::int64_t>(total_tokens) /
                                             kV100GdnMinChunkTokens);
    if (m_max <= 0) { return 0; }
    return static_cast<std::int32_t>(
        (static_cast<std::int64_t>(total_tokens) + m_max * (kV100GdnChunkSize - 1)) /
        kV100GdnChunkSize);
}

[[nodiscard]] inline V100GdnWorkspacePlan
plan_v100_gdn_workspace(LinearAttentionGeometry geom, std::int32_t max_tokens,
                        std::int32_t max_seqs, bool is_ragged, DType state_dtype) {
    V100GdnWorkspacePlan plan{};
    const std::int32_t total_chunks =
        is_ragged ? max_ragged_chunks64(max_tokens, max_seqs)
                  : (max_tokens >= kV100GdnMinChunkTokens
                         ? common::div_up(max_tokens, kV100GdnChunkSize)
                         : 0);
    plan.max_chunks = total_chunks;
    if (total_chunks == 0) { return plan; }

    const std::size_t per_chunk =
        static_cast<std::size_t>(geom.qk_heads) * kV100GdnQkChunk64Bytes +
        static_cast<std::size_t>(geom.value_heads) *
            (kV100GdnControlChunk64Bytes + kV100GdnFallbackChunk64Bytes);
    const std::size_t raw_cap = per_chunk > 0 ? (kV100GdnWindowBudgetBytes / per_chunk) : 0;
    const std::int32_t cap    = static_cast<std::int32_t>(
        std::clamp<std::int64_t>(static_cast<std::int64_t>(raw_cap), kV100GdnMinWindowChunks,
                                 kV100GdnMaxWindowChunks));

    plan.needs_chunked      = true;
    plan.window_chunks      = std::min(total_chunks, cap);
    plan.needs_multi_window = total_chunks > plan.window_chunks;
    plan.needs_fp32_carry   = plan.needs_multi_window && (state_dtype == DType::BF16);
    plan.carry_slots        = plan.needs_fp32_carry ? (is_ragged ? 2 : 1) : 0;

    if (static_cast<std::size_t>(plan.window_chunks) >
        std::numeric_limits<std::size_t>::max() / std::max<std::size_t>(1, per_chunk)) {
        throw std::overflow_error("GDN V100 BT=64 workspace size overflow");
    }

    LayoutBuilder builder;
    const std::size_t qk_bytes = static_cast<std::size_t>(geom.qk_heads) *
                                 static_cast<std::size_t>(plan.window_chunks) *
                                 kV100GdnQkChunk64Bytes;
    const std::size_t ctrl_bytes = static_cast<std::size_t>(geom.value_heads) *
                                   static_cast<std::size_t>(plan.window_chunks) *
                                   kV100GdnControlChunk64Bytes;
    const std::size_t fb_bytes = static_cast<std::size_t>(geom.value_heads) *
                                 static_cast<std::size_t>(plan.window_chunks) *
                                 kV100GdnFallbackChunk64Bytes;

    plan.qk_packets       = builder.add(qk_bytes, 256, "gdn.v100.qk64");
    plan.control_packets  = builder.add(ctrl_bytes, 256, "gdn.v100.ctrl64");
    plan.fallback_packets = builder.add(fb_bytes, 256, "gdn.v100.fb64");

    if (plan.carry_slots > 0) {
        const std::size_t one_state_fp32 = static_cast<std::size_t>(geom.value_heads) *
                                           static_cast<std::size_t>(geom.value_dim) *
                                           static_cast<std::size_t>(geom.key_dim) * sizeof(float);
        plan.fp32_carry = builder.add(static_cast<std::size_t>(plan.carry_slots) * one_state_fp32,
                                      256, "gdn.v100.fp32_carry");
    }

    if (is_ragged) {
        plan.ragged_header = builder.add(sizeof(common::RaggedChunkHeader), 64, "gdn.v100.rhdr");
        plan.short_segments =
            builder.add(static_cast<std::size_t>(max_seqs) * sizeof(std::int32_t), 64,
                        "gdn.v100.short_segs");
        plan.chunked_entries =
            builder.add(static_cast<std::size_t>(max_seqs) * sizeof(common::RaggedChunkEntry), 64,
                        "gdn.v100.chunked_entries");
    }

    plan.total_bytes = builder.finish(256, "V100GdnChunk64Workspace");
    return plan;
}

struct GdnKernelArgs {
    const void* q;
    const void* k;
    const void* v;
    const float* g;
    const float* beta;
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
    float scale;
    bool normalize_qk;
};

void launch_gdn_recurrent_direct(const GdnKernelArgs& args, cudaStream_t stream);
void launch_gdn_recurrent_batched(const GdnKernelArgs& args, cudaStream_t stream);
void launch_gdn_recurrent_ragged_short(const GdnKernelArgs& args,
                                       const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments,
                                       std::int32_t max_seqs, cudaStream_t stream);

void launch_gdn_chunk64_single(const GdnKernelArgs& args, const V100GdnWorkspacePlan& ws_plan,
                               MemorySpan scratch, cudaStream_t stream);

void launch_gdn_chunk64_ragged(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                               const V100GdnWorkspacePlan& ws_plan, MemorySpan scratch,
                               cudaStream_t stream);

void launch_gdn_replay_record(const GdnKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, cudaStream_t stream);

void launch_gdn_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v, cudaStream_t stream);

void launch_gdn_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v, cudaStream_t stream);

void launch_gdn_control(const void* a, const void* b, const float* a_log, const float* dt_bias,
                        float* g_out, float* beta_out, std::int32_t heads, std::int32_t tokens,
                        cudaStream_t stream);

void launch_gdn_control_proj(const void* x, const void* norm_weight, const void* a_weight,
                             const void* b_weight, const float* a_log, const float* dt_bias,
                             void* normalized_out, float* g_out, float* beta_out,
                             const common::ValidatedGdnControlProj& v, cudaStream_t stream,
                             const void* residual = nullptr, void* residual_out = nullptr);

} // namespace ninfer::ops::v100::linear_attn
