#pragma once

#include "common/target_hardware.h"

#include <array>

namespace ninfer::ops::target_hw {

// Tesla V100 PCIe 32GB (sm_70): 80 SMs, 6 MiB L2, 96 KiB max SMEM/SM, 4096-bit HBM2.
// Peak FP16 Tensor Core HMMA.884 throughput is ~112 TFLOPS (PCIe 250W) / ~125 TFLOPS (SXM2).
// HBM2 bandwidth is ~900 GB/s at stock 877.5 MHz (~1078 GB/s at tuned 1053 MHz), scaled at runtime
// in target_chip_profile() from the device memory clock attribute.
inline constexpr common::ChipHardwareProfile kChipProfile{
    .name                       = "v100",
    .sm_count                   = 80,
    .l2_bytes                   = 6ULL << 20,
    .smem_per_sm_bytes          = 96ULL << 10,
    .dram_spec_gbps             = 900.0,
    .hbm_bw_gbps                = 830.0,
    .hbm_write_bw_gbps          = 780.0,
    .l2_bw_gbps                 = 3100.0,
    .bw_sat_fraction            = 0.40,
    .bf16_tflops                = 112.0,
    .fp8_tflops                 = 112.0,
    .mxfp8_tflops               = 112.0,
    .fp4_tflops                 = 112.0,
    .int8_tflops                = 28.0,
    .sm_clock_ghz               = 1.380,
    .launch_overhead_us         = 3.0,
    .bf16_fp32_flops_per_sm_clk = 1024,
    .bw_sat_curve               = {},
    .bw_sat_curve_wide          = {},
    .bw_sat_points              = 0,
    .bw_sat_wide_points         = 0,
    .pdl_overlap_frac           = 0.0,
    .mixed_bw_gbps              = 810.0,
};

inline constexpr std::array<common::LinearFormatSupport, 11> kV100LinearFormats = {{
    {QType::BF16, QuantLayout::Contiguous},
    {QType::Q4_G64_FP16, QuantLayout::RowSplit},
    {QType::Q5_G64_FP16, QuantLayout::RowSplit},
    {QType::Q6_G64_FP16, QuantLayout::RowSplit},
    {QType::Q8_G32_FP16, QuantLayout::RowSplit},
    {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale},
    {QType::MXFP8, QuantLayout::RowGroupScale},
    {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128},
    {QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128},
    {QType::NVFP4, QuantLayout::BlockScaleK16M128x4},
    {QType::NVFP4_MUL, QuantLayout::BlockScaleK16M128x4},
}};

inline constexpr std::array<common::LinearFormatSupport, 20> kV100MoeFormats = {{
    {QType::BF16, QuantLayout::Contiguous},
    {QType::Q4_G64_FP16, QuantLayout::RowSplit},
    {QType::Q5_G64_FP16, QuantLayout::RowSplit},
    {QType::Q6_G64_FP16, QuantLayout::RowSplit},
    {QType::Q8_G32_FP16, QuantLayout::RowSplit},
    {QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale},
    {QType::MXFP8, QuantLayout::RowGroupScale},
    {QType::FP8_E4M3FN_BLOCK128X128_FP32, QuantLayout::BlockScaleM128K128},
    {QType::FP8_E4M3FN_BLOCK128X128_BF16, QuantLayout::BlockScaleM128K128},
    {QType::FP8_E4M3FN_BLOCK64X64_BF16, QuantLayout::BlockScaleM64K64},
    {QType::NVFP4, QuantLayout::BlockScaleK16M128x4},
    {QType::NVFP4, QuantLayout::BatchedBlockScaleK16M128x4},
    {QType::NVFP4_MUL, QuantLayout::BatchedBlockScaleK16M128x4},
    {QType::NVFP4_MUL, QuantLayout::Csf32},
    {QType::EXL3_MUL1_B2, QuantLayout::Exl3TileNMajor},
    {QType::EXL3_MUL1_B2, QuantLayout::Exl3TileKMajor},
    {QType::EXL3_MUL1_B3, QuantLayout::Exl3TileNMajor},
    {QType::EXL3_MUL1_B3, QuantLayout::Exl3TileKMajor},
    {QType::EXL3_MUL1_B4, QuantLayout::Exl3TileNMajor},
    {QType::EXL3_MUL1_B4, QuantLayout::Exl3TileKMajor},
}};

inline constexpr std::array<QType, 4> kV100EmbeddingQTypes = {{
    QType::BF16,
    QType::Q8_G32_FP16,
    QType::Q6_G64_FP16,
    QType::FP8_E4M3FN_ROW_BF16,
}};

inline constexpr std::array<QType, 3> kV100KvMaterializeQTypes = {{
    QType::BF16,
    QType::Q8_G32_FP16,
    QType::FP8_E4M3FN_ROW_BF16,
}};

inline constexpr common::AttentionKvSupport kV100AttentionKvFormats[] = {
    {context::KvQuantFormat::None, context::KvQuantFormat::None},
    {context::KvQuantFormat::Int8Group64F16, context::KvQuantFormat::Int8Group64F16},
    {context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Fp8Group128Ue8m0},
    {context::KvQuantFormat::Nvfp4Group16Ue4m3, context::KvQuantFormat::Nvfp4Group16Ue4m3},
    {context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Nvfp4Group16Ue4m3},
};

inline constexpr common::TargetCapabilities kV100Capabilities{
    .linear_formats        = kV100LinearFormats,
    .moe_formats           = kV100MoeFormats,
    .embedding_qtypes      = kV100EmbeddingQTypes,
    .kv_materialize_qtypes = kV100KvMaterializeQTypes,
    .attention_kv_formats  = kV100AttentionKvFormats,
    .has_fused_bf16_swiglu = true,
    .has_sparse_attention  = true,
    .has_qsa_attention     = true,
    .has_hc_ple            = true,
    .has_native_fp4_a4     = false,
};

} // namespace ninfer::ops::target_hw
