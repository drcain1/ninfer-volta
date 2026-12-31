#pragma once

#include "common/attention/operands.h"
#include "common/attention/planner.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/geometry.h"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/core/softmax.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {

[[nodiscard]] inline constexpr bool
v100_has_tier1_causal_mma(AttentionHeadGeometry g, common::KvCodecKind codec) noexcept {
    if (!g.valid()) { return false; }
    const std::int32_t grp = g.group_size();
    if (g.head_dim == 256 && (grp == 4 || grp == 6 || grp == 8)) { return true; }
    if (g.head_dim == 128 && (grp == 1 || grp == 2 || grp == 4 || grp == 8) &&
        (codec == common::KvCodecKind::Bf16F16 || codec == common::KvCodecKind::Bf16Bf16 ||
         codec == common::KvCodecKind::Fp8G128)) {
        return true;
    }
    return false;
}

struct CausalPartialView {
    float* acc = nullptr;
    float* m   = nullptr;
    float* l   = nullptr;
};

struct alignas(16) RaggedShortSegDesc {
    std::int32_t q_start;
    std::int32_t seq_len;
    std::int32_t tbl_row;
    std::int32_t reserved;
};

struct alignas(16) RaggedLongTileDesc {
    std::int32_t q_start;
    std::int32_t seq_end;
    std::int32_t tbl_row;
    int tiles;
    int num_splits;
    int partial_base;
    int merge_tile;
};

struct alignas(16) RaggedLongWorkItem {
    int q_start, seq_end, tbl_row, tile_id;
    int local_split, num_splits, partial_base, sort_key;
};

struct CausalBatchedLaunchArgs {
    int device_id                              = 0;
    const __nv_bfloat16* q                     = nullptr;
    const __nv_bfloat16* k_in                  = nullptr;
    const __nv_bfloat16* v_in                  = nullptr;
    const std::int32_t* pos                    = nullptr;
    const std::int32_t* valid                  = nullptr;
    const std::int32_t* tbl_rows               = nullptr;
    __nv_bfloat16* out                         = nullptr;
    AttentionHeadGeometry geom{};
    std::int32_t width                         = 0;
    std::int32_t batch                         = 0;
    common::KvCodecKind codec                  = common::KvCodecKind::Bf16F16;
    common::PersistentSplitConfig split{};
    PagedKvDeviceDesc paged{};
    CausalPartialView partials{};
    DeviceMathModifiers mod{};
    common::SplitPoolHeader* split_plan        = nullptr;
    const RaggedShortSegDesc* ragged_short     = nullptr;
    const RaggedLongTileDesc* ragged_long      = nullptr;
    const RaggedLongWorkItem* ragged_long_work = nullptr;
    const std::int32_t* ragged_hdr             = nullptr;
    int ragged_max_merges                      = 0;
};

void launch_split_pool(const CausalBatchedLaunchArgs& args, cudaStream_t stream);

void launch_causal_append_batched(const CausalBatchedLaunchArgs& args, cudaStream_t stream);

void launch_causal_append_ragged(const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 const std::int32_t* cu_seqlens, const std::int32_t* table_rows,
                                 const std::int32_t* positions, std::int32_t num_seqs,
                                 std::int32_t total_tokens, AttentionHeadGeometry geom,
                                 common::KvCodecKind codec, const PagedKvDeviceDesc& paged,
                                 bool hadamard_k, bool hadamard_v, cudaStream_t stream);

void launch_causal_stateless_merge(const CausalBatchedLaunchArgs& args, bool log2_max,
                                   cudaStream_t stream);

void launch_causal_tiled_merge(const CausalBatchedLaunchArgs& args, int q_tile, bool log2_max,
                               cudaStream_t stream);

void launch_causal_volta_grouped(const CausalBatchedLaunchArgs& args, cudaStream_t stream);
void launch_causal_volta_tiled(const CausalBatchedLaunchArgs& args, cudaStream_t stream);

void launch_causal_general_batched(const CausalBatchedLaunchArgs& args, cudaStream_t stream);

void launch_causal_ragged_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const RaggedBatchView& batch, AttentionHeadGeometry geom,
                                    const common::ValidatedCausalRaggedOperands& v_ops,
                                    const PagedKvDeviceDesc& paged, const DeviceMathModifiers& mod,
                                    const common::AttentionTargetPolicy& policy,
                                    std::int32_t sm_count, void* ws_ptr, std::size_t ws_bytes,
                                    Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::v100_attn
