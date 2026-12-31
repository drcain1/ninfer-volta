#include "cuda_bridge.h"
#include "targets/v100/linear_attention/core/linear_fold.cuh"
#include "targets/v100/linear_attention/gdn/launch.h"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::v100::linear_attn {
namespace {

bool conv_is_vec8_aligned(const LinearReplayRecordView& records,
                          const LinearStateAllLayersView& states,
                          const common::ValidatedReplayFold& v) noexcept {
    if (v.conv_channels <= 0) { return true; }
    if ((v.conv_channels & 7) != 0) { return false; }
    const auto mask = reinterpret_cast<std::uintptr_t>(states.state.arena_base.data) |
                      reinterpret_cast<std::uintptr_t>(records.conv.data) |
                      static_cast<std::uintptr_t>(v.conv_offset_bytes) |
                      static_cast<std::uintptr_t>(v.conv_layer_stride);
    return (mask & 15U) == 0U;
}

template <class StateT, class Rows>
void launch_gdn_fold_typed(const LinearReplayRecordView& records,
                           const LinearStateAllLayersView& states, const Rows& rows, int batch,
                           int batch_begin, const common::ValidatedReplayFold& v,
                           cudaStream_t stream) {
    const auto planes = common::LinearReplayRecordAccess::planes(records);
    LinearFoldArgs<StateT> a{
        static_cast<const __nv_bfloat16*>(planes.key.data),
        static_cast<const float*>(planes.delta.data),
        static_cast<const float*>(planes.alpha.data),
        v.conv_channels > 0 ? static_cast<const __nv_bfloat16*>(records.conv.data) : nullptr,
        states.state.arena_base.data,
        v.recurrent_offset_bytes,
        v.recurrent_layer_stride,
        v.conv_offset_bytes,
        v.conv_layer_stride,
        v.layers,
        v.geometry.qk_heads,
        v.geometry.value_heads,
        common::FastDivisorU31::make(static_cast<std::uint32_t>(v.geometry.group_size())),
        v.conv_channels,
        v.width,
        v.record_capacity,
        v.record_row_begin,
        0,
        batch_begin,
        v.normalize_qk,
    };

    constexpr int kWarps      = 8;
    constexpr int kRowsPerPas = 2;
    const bool conv_vec8      = conv_is_vec8_aligned(records, states, v);
    const bool multi_tile     = (v.width > kFoldTileWidth);

    auto run_stream = [&]<bool MultiTile, bool ConvVec8, bool Norm>() {
        for (int l0 = 0; l0 < v.layers; l0 += 65535) {
            a.layer_begin = l0;
            const int nl  = std::min(65535, v.layers - l0);
            const dim3 grid(static_cast<unsigned>(v.geometry.value_heads),
                            static_cast<unsigned>(nl), static_cast<unsigned>(batch));
            linear_replay_fold_kernel<false, kWarps, kRowsPerPas, MultiTile, ConvVec8, Norm, true,
                                      StateT, Rows><<<grid, kWarps * 32, 0, stream>>>(a, rows);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    auto d_n = [&]<bool MT, bool ConvVec8>() {
        if (v.normalize_qk) run_stream.template operator()<MT, ConvVec8, true>();
        else run_stream.template operator()<MT, ConvVec8, false>();
    };
    auto d_v = [&]<bool MT>() {
        if (conv_vec8) d_n.template operator()<MT, true>();
        else d_n.template operator()<MT, false>();
    };
    if (multi_tile) d_v.template operator()<true>();
    else d_v.template operator()<false>();
}

} // namespace

void launch_gdn_replay_fold_device(const LinearReplayRecordView& records,
                                   const LinearStateAllLayersView& states,
                                   const std::int32_t* commit_columns,
                                   const common::ValidatedReplayFold& v, cudaStream_t stream) {
    const auto* src_off = static_cast<const std::int64_t*>(states.state.src_offsets.data);
    const auto* dst_off = static_cast<const std::int64_t*>(states.state.dst_offsets.data);
    for (int b0 = 0; b0 < v.active_rows; b0 += 65535) {
        const int nb = std::min(65535, v.active_rows - b0);
        const DeviceFoldRows dr{src_off + b0, dst_off + b0, commit_columns + b0};
        if (v.state_dtype == DType::BF16)
            launch_gdn_fold_typed<__nv_bfloat16>(records, states, dr, nb, b0, v, stream);
        else
            launch_gdn_fold_typed<float>(records, states, dr, nb, b0, v, stream);
    }
}

void launch_gdn_replay_fold_host(const LinearReplayRecordView& records,
                                 const LinearStateAllLayersView& states,
                                 std::span<const LinearReplayFoldRow> rows,
                                 const common::ValidatedReplayFold& v, cudaStream_t stream) {
    for (int b0 = 0; b0 < v.active_rows; b0 += kMaxHostFoldRows) {
        const int nb = std::min(kMaxHostFoldRows, v.active_rows - b0);
        HostFoldRows hr{};
        for (int i = 0; i < nb; ++i) { hr.rows[i] = rows[static_cast<std::size_t>(b0 + i)]; }
        if (v.state_dtype == DType::BF16)
            launch_gdn_fold_typed<__nv_bfloat16>(records, states, hr, nb, b0, v, stream);
        else
            launch_gdn_fold_typed<float>(records, states, hr, nb, b0, v, stream);
    }
}

} // namespace ninfer::ops::v100::linear_attn
