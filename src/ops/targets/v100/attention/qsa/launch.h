#pragma once

#include "common/attention/qsa_operands.h"
#include "common/target_hardware.h"
#include "ninfer/ops/attention/qsa.h"
#include "targets/v100/attention/core/page_accessor.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {

struct QsaTailStateDeviceDesc {
    std::uint8_t* arena_base        = nullptr;
    const std::int64_t* src_offsets = nullptr;
    const std::int64_t* dst_offsets = nullptr;
    std::size_t raw_keys_off        = 0;
    std::size_t first_rope_off      = 0;
};

struct QsaIndexTrackWriteDesc {
    std::uint8_t* arena_base = nullptr;
    const void* page_table   = nullptr;
    std::size_t key_data_off = 0;
    std::uint32_t max_pages  = 0;
    bool host_direct         = false;
};

struct QsaPrepareLaunchArgs {
    const void* proj_query             = nullptr;
    const void* proj_key               = nullptr;
    const void* proj_value             = nullptr;
    const void* proj_index_query       = nullptr;
    const void* proj_index_key         = nullptr;
    const void* query_norm             = nullptr;
    const void* key_norm               = nullptr;
    const void* index_query_norm       = nullptr;
    const void* index_key_norm         = nullptr;
    void* out_query                    = nullptr;
    void* out_index_query              = nullptr;
    const std::int32_t* positions      = nullptr;
    const std::int32_t* valid_cols     = nullptr;
    const std::int32_t* table_rows     = nullptr;
    const std::int32_t* cu_seqlens     = nullptr;
    const std::int32_t* rope_positions = nullptr;
    void* rec_raw_keys                 = nullptr;
    std::int32_t* rec_rope_positions   = nullptr;
    const std::int32_t* rec_offsets    = nullptr;
    QsaTailStateDeviceDesc before{};
    PagedKvDeviceDesc main_desc{};
    QsaIndexTrackWriteDesc index_desc{};
    common::KvCodecKind main_codec = common::KvCodecKind::Bf16F16;
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
    bool hadamard_k                = false;
    bool hadamard_v                = false;
    bool v_is_f16                  = true;
    float rms_epsilon              = 1e-6F;
    float rope_theta               = 1e7F;
    std::int32_t query_heads       = 0;
    std::int32_t kv_heads          = 0;
    std::int32_t tokens            = 0;
    std::int32_t batch             = 0;
    std::int32_t num_seqs          = 0;
    std::int32_t rope_axes         = 1;
    std::int32_t record_cols       = 0;
    bool has_queries               = false;
    bool has_records               = false;
    bool is_ragged                 = false;
};

struct QsaTailExtractLaunchArgs {
    QsaTailStateDeviceDesc before{};
    QsaTailStateDeviceDesc after{};
    const void* rec_raw_keys           = nullptr;
    const std::int32_t* rec_rope_pos   = nullptr;
    const std::int32_t* base_positions = nullptr;
    const std::int32_t* record_valid   = nullptr;
    const std::int32_t* accepted_cols  = nullptr;
    const std::int32_t* live_rows      = nullptr;
    const std::int32_t* cu_seqlens     = nullptr;
    const std::int32_t* positions      = nullptr;
    std::int32_t num_seqs              = 0;
    std::int32_t record_cols           = 0;
    bool is_ragged                     = false;
};

struct QsaSparseGqaLaunchArgs {
    const void* query                = nullptr;
    const void* output_gate          = nullptr;
    void* out                        = nullptr;
    const std::int32_t* positions    = nullptr;
    const std::int32_t* valid_cols   = nullptr;
    const std::int32_t* table_rows   = nullptr;
    const std::int32_t* cu_seqlens   = nullptr;
    const std::int32_t* block_ids    = nullptr;
    const std::int32_t* block_counts = nullptr;
    float* ws_acc                    = nullptr;
    float* ws_ml                     = nullptr;
    common::QsaScheduleHeader* hdr   = nullptr;
    common::QsaSplitRow* rows        = nullptr;
    int* workers                     = nullptr;
    void* ws_union_tiles             = nullptr;
    int* fallback_q_ids              = nullptr;
    int* union_counts                = nullptr;
    PagedKvDeviceDesc main_desc{};
    AttentionHeadGeometry geom{};
    common::KvCodecKind codec      = common::KvCodecKind::Bf16F16;
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
    bool hadamard_k                = false;
    bool hadamard_v                = false;
    std::int32_t tokens            = 0;
    std::int32_t batch             = 0;
    std::int32_t num_seqs          = 0;
    std::int32_t top_k             = kQsaSelectedBlocks;
    int max_tiles                  = 0;
    int union_splits               = 1;
    int pool_splits                = 0;
    bool is_ragged                 = false;
};

void launch_qsa_prepare(const QsaPrepareLaunchArgs& args, cudaStream_t stream);
void launch_qsa_tail_extract(const QsaTailExtractLaunchArgs& args, cudaStream_t stream);
void launch_qsa_sparse_gqa(const QsaSparseGqaLaunchArgs& args,
                           const common::ChipHardwareProfile& hw, int dev, cudaStream_t stream);

} // namespace ninfer::ops::v100_attn
