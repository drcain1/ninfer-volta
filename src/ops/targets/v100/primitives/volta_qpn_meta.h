#pragma once

#include "ninfer/core/weight.h"

#include <cstdint>

namespace ninfer::ops::v100 {

inline constexpr std::uint32_t kV100VoltaQpnTag = 0x56313030U;

[[nodiscard]] inline constexpr bool is_volta_qpn_weight(const Weight& w) noexcept {
    return w.prepared.storage_tag == kV100VoltaQpnTag;
}

#if defined(__CUDACC__)

// Bijection between logical row within a 32-row VoltaQpn block and warp lane (0..31).
__device__ __forceinline__ int volta_qpn_lane_from_row(int row) noexcept {
    const int r = row & 31;
    return ((r >> 3) << 2) | (r & 3) | ((r & 4) << 2);
}

__device__ __forceinline__ int volta_qpn_row_from_lane(int lane) noexcept {
    return (((lane >> 2) & 3) << 3) | (lane & 3) | ((lane & 16) ? 4 : 0);
}

// Physical byte index of FP8_E4M3FN_ROW_BF16 code (row, col) in VoltaQpn layout.
// Tile [N/32][K/16][lane 0..31][16 bytes].
__device__ __forceinline__ std::int64_t volta_qpn_fp8_code_offset(int row, int col,
                                                                  int k) noexcept {
    const int tile   = row >> 5;
    const int lane   = volta_qpn_lane_from_row(row);
    const int group  = col >> 4;
    const int groups = k >> 4;
    return ((static_cast<std::int64_t>(tile) * groups + group) * 32 + lane) * 16 + (col & 15);
}

// Physical offsets of Q4_G64_FP16 code byte and scale index for (row, col) in VoltaQpn layout.
// Codes: [N/32][padded_groups][2 uint4 slices][lane 0..31][16 bytes].
// Scales: [N/32][padded_groups][lane 0..31] uint16_t.
__device__ __forceinline__ std::int64_t volta_qpn_q4_code_byte_offset(int row, int col,
                                                                      int padded_groups) noexcept {
    const int tile  = row >> 5;
    const int lane  = volta_qpn_lane_from_row(row);
    const int g     = col >> 6;
    const int j     = col & 63;
    const int b_in  = j >> 1; // 0..31
    const int slice = b_in >> 4;
    const int off16 = b_in & 15;
    return (((static_cast<std::int64_t>(tile) * padded_groups + g) * 2 + slice) * 32 + lane) * 16 +
           off16;
}

__device__ __forceinline__ std::int64_t volta_qpn_q4_scale_index(int row, int g,
                                                                 int padded_groups) noexcept {
    const int tile = row >> 5;
    const int lane = volta_qpn_lane_from_row(row);
    return (static_cast<std::int64_t>(tile) * padded_groups + g) * 32 + lane;
}

// Physical offsets of Q8_G32_FP16 code byte and scale index for (row, col) in VoltaQpn layout.
// Codes: [N/32][padded_groups][2 uint4 slices][lane 0..31][16 bytes].
// Scales: [N/32][padded_groups][lane 0..31] uint16_t.
__device__ __forceinline__ std::int64_t volta_qpn_q8_code_byte_offset(int row, int col,
                                                                      int padded_groups) noexcept {
    const int tile  = row >> 5;
    const int lane  = volta_qpn_lane_from_row(row);
    const int g     = col >> 5;
    const int b_in  = col & 31;
    const int slice = b_in >> 4;
    const int off16 = b_in & 15;
    return (((static_cast<std::int64_t>(tile) * padded_groups + g) * 2 + slice) * 32 + lane) * 16 +
           off16;
}

__device__ __forceinline__ std::int64_t volta_qpn_q8_scale_index(int row, int g,
                                                                 int padded_groups) noexcept {
    const int tile = row >> 5;
    const int lane = volta_qpn_lane_from_row(row);
    return (static_cast<std::int64_t>(tile) * padded_groups + g) * 32 + lane;
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::v100
