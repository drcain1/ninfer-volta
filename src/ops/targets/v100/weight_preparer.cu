#include "ninfer/ops/weight_preparer.h"

#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "targets/v100/primitives/volta_qpn_meta.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <memory>

namespace ninfer::ops {
namespace {

inline constexpr std::uint64_t kMaxPrepChunkBytes = 16ULL << 20;

// Pack `chunk_tiles` 32-row blocks of raw FP8_E4M3FN_ROW_BF16 [chunk_tiles*32, K]
// into VoltaQpn [chunk_tiles][K/16][lane 0..31] uint4.
__global__ __launch_bounds__(256) void pack_volta_qpn_fp8_kernel(
    const uint4* __restrict__ src_u4, uint4* __restrict__ dst_u4, int chunk_tiles, int groups16) {
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= chunk_tiles) { return; }
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r_in32 = v100::volta_qpn_row_from_lane(lane);
    const int row    = tile * 32 + r_in32;

    const uint4* s_row = src_u4 + static_cast<std::int64_t>(row) * groups16;
    uint4* d_tile      = dst_u4 + static_cast<std::int64_t>(tile) * groups16 * 32 + lane;
    for (int g = warp; g < groups16; g += 8) {
        d_tile[static_cast<std::int64_t>(g) * 32] = s_row[g];
    }
}

// Pack `chunk_tiles` 32-row blocks of raw Q4_G64_FP16 RowSplit
// codes [chunk_tiles*32, padded_groups*2] uint4 -> [chunk_tiles][padded_groups][2][lane] uint4
// scales [chunk_tiles*32, padded_groups] uint16 -> [chunk_tiles][padded_groups][lane] uint16.
__global__ __launch_bounds__(256) void pack_volta_qpn_q4_kernel(
    const uint4* __restrict__ src_codes, const std::uint16_t* __restrict__ src_scales,
    uint4* __restrict__ dst_codes, std::uint16_t* __restrict__ dst_scales, int chunk_tiles,
    int padded_groups) {
    const int tile = static_cast<int>(blockIdx.x);
    if (tile >= chunk_tiles) { return; }
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r_in32 = v100::volta_qpn_row_from_lane(lane);
    const int row    = tile * 32 + r_in32;

    const uint4* s_crow        = src_codes + static_cast<std::int64_t>(row) * padded_groups * 2;
    const std::uint16_t* s_srow = src_scales + static_cast<std::int64_t>(row) * padded_groups;
    uint4* d_ctile             = dst_codes + static_cast<std::int64_t>(tile) * padded_groups * 64 + lane;
    std::uint16_t* d_stile     = dst_scales + static_cast<std::int64_t>(tile) * padded_groups * 32 + lane;

    for (int g = warp; g < padded_groups; g += 8) {
        d_ctile[static_cast<std::int64_t>(g) * 64]      = s_crow[g * 2];
        d_ctile[static_cast<std::int64_t>(g) * 64 + 32] = s_crow[g * 2 + 1];
        d_stile[static_cast<std::int64_t>(g) * 32]      = s_srow[g];
    }
}

bool eligible_fp8_volta_qpn(const artifact::WeightPrepRequest& req) noexcept {
    const auto& g = req.geometry;
    if (req.usage != WeightUsage::LinearMatrix || g.shape.size() != 2U) { return false; }
    if (g.format != QType::FP8_E4M3FN_ROW_BF16 || g.layout != QuantLayout::RowScale) {
        return false;
    }
    if (req.row_slice_alignment != 0U && (req.row_slice_alignment % 32U) != 0U) { return false; }
    const std::uint64_t n = g.shape[0];
    const std::uint64_t k = g.shape[1];
    if (n < 2048U || k < 1024U || (n % 32U) != 0U || (k % 128U) != 0U) { return false; }
    const std::uint64_t expected_code  = n * k;
    const std::uint64_t expected_scale = n * 2U;
    return g.code_bytes == expected_code && g.scale_bytes == expected_scale &&
           g.scale_offset >= g.code_bytes && g.scale_offset + g.scale_bytes <= g.bytes;
}

bool eligible_q4_volta_qpn(const artifact::WeightPrepRequest& req) noexcept {
    const auto& g = req.geometry;
    if (req.usage != WeightUsage::LinearMatrix || g.shape.size() != 2U) { return false; }
    if (g.format != QType::Q4_G64_FP16 || g.layout != QuantLayout::RowSplit) { return false; }
    if (req.row_slice_alignment != 0U && (req.row_slice_alignment % 32U) != 0U) { return false; }
    const std::uint64_t n     = g.shape[0];
    const std::uint64_t k     = g.shape[1];
    const std::uint64_t pad_k = g.padded_columns ? g.padded_columns : k;
    if (n < 512U || k < 512U || (n % 32U) != 0U || (k % 64U) != 0U || (pad_k % 64U) != 0U) {
        return false;
    }
    const std::uint64_t pg             = pad_k / 64U;
    const std::uint64_t expected_code  = n * pg * 32U;
    const std::uint64_t expected_scale = n * pg * 2U;
    return g.code_bytes == expected_code && g.scale_bytes == expected_scale &&
           g.scale_offset >= g.code_bytes && g.scale_offset + g.scale_bytes <= g.bytes;
}

bool eligible_q8_volta_qpn(const artifact::WeightPrepRequest& req) noexcept {
    const auto& g = req.geometry;
    if (req.usage != WeightUsage::LinearMatrix || g.shape.size() != 2U) { return false; }
    if (g.format != QType::Q8_G32_FP16 || g.layout != QuantLayout::RowSplit) { return false; }
    if (req.row_slice_alignment != 0U && (req.row_slice_alignment % 32U) != 0U) { return false; }
    const std::uint64_t n     = g.shape[0];
    const std::uint64_t k     = g.shape[1];
    const std::uint64_t pad_k = g.padded_columns ? g.padded_columns : k;
    if (n < 2048U || k < 2048U || (n % 32U) != 0U || (k % 64U) != 0U || (pad_k % 64U) != 0U) {
        return false;
    }
    const std::uint64_t pg             = pad_k / 32U;
    const std::uint64_t expected_code  = n * pg * 32U;
    const std::uint64_t expected_scale = n * pg * 2U;
    return g.code_bytes == expected_code && g.scale_bytes == expected_scale &&
           g.scale_offset >= g.code_bytes && g.scale_offset + g.scale_bytes <= g.bytes;
}

struct V100WeightPreparer final : artifact::WeightStoragePreparer {
    artifact::WeightPrepPlan plan_device_weight(
        const artifact::WeightPrepRequest& req) const override {
        const auto& g = req.geometry;
        if (eligible_fp8_volta_qpn(req)) {
            const std::uint64_t n          = g.shape[0];
            const std::uint64_t k          = g.shape[1];
            const std::uint64_t block_code = 32U * k;
            const std::uint64_t tiles      = n / 32U;
            const std::uint64_t chunk_t =
                std::max<std::uint64_t>(1U, std::min(tiles, kMaxPrepChunkBytes / block_code));
            const std::uint64_t scratch_b = common::align_up<256>(chunk_t * block_code);

            PreparedWeightMeta meta{};
            meta.storage_tag       = v100::kV100VoltaQpnTag;
            meta.slice_kind        = PreparedSliceKind::RowBlocked;
            meta.slice_rows        = 32U;
            meta.padded_rows       = static_cast<std::uint32_t>(n);
            meta.padded_cols       = static_cast<std::uint32_t>(k);
            meta.leading_rows      = static_cast<std::uint32_t>(n);
            meta.total_bytes       = g.bytes;
            meta.code_offset       = 0U;
            meta.code_bytes        = g.code_bytes;
            meta.scale_offset      = g.scale_offset;
            meta.scale_bytes       = g.scale_bytes;
            meta.code_stride       = g.code_bytes;
            meta.scale_stride      = g.scale_bytes;
            meta.block_code_bytes  = block_code;
            meta.block_scale_bytes = 64U;
            return {g.bytes, g.alignment, scratch_b, meta};
        }

        if (eligible_q4_volta_qpn(req) || eligible_q8_volta_qpn(req)) {
            const std::uint64_t n           = g.shape[0];
            const std::uint64_t k           = g.shape[1];
            const std::uint64_t pad_k       = g.padded_columns ? g.padded_columns : k;
            const std::uint64_t pg          = (g.format == QType::Q8_G32_FP16) ? (pad_k / 32U) : (pad_k / 64U);
            const std::uint64_t block_code  = 32U * pg * 32U;
            const std::uint64_t block_scale = 32U * pg * 2U;
            const std::uint64_t tiles       = n / 32U;
            const std::uint64_t chunk_t     = std::max<std::uint64_t>(
                1U, std::min(tiles, kMaxPrepChunkBytes / (block_code + block_scale)));
            const std::uint64_t scratch_b = common::align_up<256>(chunk_t * block_code) +
                                            common::align_up<256>(chunk_t * block_scale);

            PreparedWeightMeta meta{};
            meta.storage_tag       = v100::kV100VoltaQpnTag;
            meta.slice_kind        = PreparedSliceKind::RowBlocked;
            meta.slice_rows        = 32U;
            meta.padded_rows       = static_cast<std::uint32_t>(n);
            meta.padded_cols       = static_cast<std::uint32_t>(pad_k);
            meta.leading_rows      = static_cast<std::uint32_t>(n);
            meta.total_bytes       = g.bytes;
            meta.code_offset       = 0U;
            meta.code_bytes        = g.code_bytes;
            meta.scale_offset      = g.scale_offset;
            meta.scale_bytes       = g.scale_bytes;
            meta.code_stride       = g.code_bytes;
            meta.scale_stride      = g.scale_bytes;
            meta.block_code_bytes  = block_code;
            meta.block_scale_bytes = block_scale;
            return {g.bytes, g.alignment, scratch_b, meta};
        }

        return {g.bytes, g.alignment, 0U, {}};
    }

    void prepare_device_weight(const ninfer::WeightParent& parent,
                               const artifact::WeightPrepRequest& req,
                               MemorySpan mutable_device_bytes, MemorySpan scratch,
                               const ExecutionView& upload_stream) const override {
        const auto plan = plan_device_weight(req);
        if (plan.meta.storage_tag != v100::kV100VoltaQpnTag) { return; }

        const auto& g             = parent.geometry;
        const cudaStream_t stream = cuda_stream_of(upload_stream);
        auto* base                = mutable_device_bytes.data;
        auto* scratch_base        = scratch.data;

        if (g.format == QType::FP8_E4M3FN_ROW_BF16) {
            const std::uint64_t n          = g.shape[0];
            const std::uint64_t k          = g.shape[1];
            const std::uint64_t block_code = 32U * k;
            const std::uint64_t tiles      = n / 32U;
            const std::uint64_t chunk_t =
                std::max<std::uint64_t>(1U, std::min(tiles, scratch.bytes / block_code));
            const int groups16 = static_cast<int>(k / 16U);

            for (std::uint64_t t0 = 0; t0 < tiles; t0 += chunk_t) {
                const std::uint64_t ct    = std::min(chunk_t, tiles - t0);
                const std::size_t cbytes  = static_cast<std::size_t>(ct * block_code);
                auto* dst_chunk           = base + t0 * block_code;
                pack_volta_qpn_fp8_kernel<<<static_cast<unsigned>(ct), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(dst_chunk),
                    reinterpret_cast<uint4*>(scratch_base), static_cast<int>(ct), groups16);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(
                    cudaMemcpyAsync(dst_chunk, scratch_base, cbytes, cudaMemcpyDeviceToDevice, stream));
            }
            return;
        }

        if (g.format == QType::Q4_G64_FP16 || g.format == QType::Q8_G32_FP16) {
            const std::uint64_t n           = g.shape[0];
            const std::uint64_t k           = g.shape[1];
            const std::uint64_t pad_k       = g.padded_columns ? g.padded_columns : k;
            const std::uint64_t pg          = (g.format == QType::Q8_G32_FP16) ? (pad_k / 32U) : (pad_k / 64U);
            const std::uint64_t block_code  = 32U * pg * 32U;
            const std::uint64_t block_scale = 32U * pg * 2U;
            const std::uint64_t tiles       = n / 32U;
            const std::uint64_t chunk_t     = std::max<std::uint64_t>(
                1U, std::min(tiles, (scratch.bytes >= 512U ? scratch.bytes - 256U : scratch.bytes) /
                                        (block_code + block_scale)));
            auto* scales_base = base + g.scale_offset;

            for (std::uint64_t t0 = 0; t0 < tiles; t0 += chunk_t) {
                const std::uint64_t ct        = std::min(chunk_t, tiles - t0);
                const std::size_t cbytes      = static_cast<std::size_t>(ct * block_code);
                const std::size_t sbytes      = static_cast<std::size_t>(ct * block_scale);
                const std::size_t s_off       = common::align_up<256>(cbytes);
                auto* dst_cchunk              = base + t0 * block_code;
                auto* dst_schunk              = scales_base + t0 * block_scale;
                auto* scratch_c               = scratch_base;
                auto* scratch_s               = scratch_base + s_off;
                pack_volta_qpn_q4_kernel<<<static_cast<unsigned>(ct), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(dst_cchunk),
                    reinterpret_cast<const std::uint16_t*>(dst_schunk),
                    reinterpret_cast<uint4*>(scratch_c),
                    reinterpret_cast<std::uint16_t*>(scratch_s), static_cast<int>(ct),
                    static_cast<int>(pg));
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(
                    cudaMemcpyAsync(dst_cchunk, scratch_c, cbytes, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(
                    cudaMemcpyAsync(dst_schunk, scratch_s, sbytes, cudaMemcpyDeviceToDevice, stream));
            }
            return;
        }
    }
};

} // namespace

std::unique_ptr<artifact::WeightStoragePreparer> make_weight_preparer() {
    return std::make_unique<V100WeightPreparer>();
}

} // namespace ninfer::ops
