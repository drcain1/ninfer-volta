#pragma once

#include "common/attention/planner.h"

namespace ninfer::ops::target_attention {

// Calibrated for Tesla V100 PCIe 32GB (sm_70: 80 SMs, 900-1078 GB/s HBM2, 6 MiB L2, 96 KiB SMEM).
// max_splits_per_seq=64 saturates all 80 SMs on B=1 decode with 1-warp CTAs across Hkv=2..4.
inline constexpr common::AttentionTargetPolicy kPolicy{
    .decode_waves               = 4,
    .verify_waves               = 2,
    .max_splits_per_seq         = 64,
    .min_tiles_per_split        = 2,
    .swa_waves                  = 2,
    .swa_max_splits             = 32,
    .swa_min_tiles              = 1,
    .grouped_max_width          = {128, 128, 128, 128, 128, 128},
    .tiled_max_splits           = 8,
    .enable_vision_singleton64  = true,
    .vision_d64_tile128_min_seg = 0,
};

} // namespace ninfer::ops::target_attention
