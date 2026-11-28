#include "core/platform.h"
#include "ops/kv_cache/context_materialize/dispatch.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/kv_cache/context_materialize/projection.cuh"
#if NINFER_TARGET_V100
#    include "ops/kv_cache/context_materialize/volta.cuh"
#endif

namespace ninfer::ops::detail::context_kv {
namespace {

template <int Rows, int Columns, int BlockK, int ColumnWarps>
void launch_mma(const Tensor& x, const Tensor& positions, const Tensor& counts,
                const int* token_to_seq, DeviceLayers layers,
                ContextKVMaterializeExecutionEnvelope envelope, const Tensor& scratch,
                cudaStream_t stream) {
    constexpr int bytes   = sizeof(MaterializeStorage<Rows, Columns, BlockK>);
    constexpr auto kernel = context_kv_mma_kernel<Rows, Columns, BlockK, ColumnWarps>;
    (void)common::prepare_shared<bytes, kernel, true>();
    context_kv_mma_kernel<Rows, Columns, BlockK, ColumnWarps>
        <<<dim3(1024 / Rows, (envelope.max_count * x.ne[2] + Columns - 1) / Columns, 10),
           Rows / 16 * ColumnWarps * 32, bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const int*>(positions.data),
            static_cast<const int*>(counts.data), token_to_seq, layers,
            static_cast<float*>(scratch.data), x.ne[1], x.ne[2], envelope.min_count,
            envelope.max_count);
    CUDA_CHECK(cudaGetLastError());
}

template <int Columns, int KWarps = 8>
void launch_grouped(const Tensor& x, const Tensor& positions, const Tensor& counts,
                    const int* token_to_seq, DeviceLayers layers,
                    ContextKVMaterializeExecutionEnvelope envelope, const Tensor& scratch,
                    cudaStream_t stream) {
    constexpr auto kernel = context_kv_grouped_kernel<Columns, KWarps>;
    const int shared =
        common::prepare_shared<GroupedSchedule<Columns, KWarps>::kSharedBytes, kernel>();
    kernel<<<dim3(64, (envelope.max_count * x.ne[2] + Columns - 1) / Columns, 10), KWarps * 32,
             shared, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), token_to_seq, layers,
        static_cast<float*>(scratch.data), x.ne[1], x.ne[2], envelope.min_count,
        envelope.max_count);
    CUDA_CHECK(cudaGetLastError());
}

template <auto Projection, bool KeyPost>
void launch_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts,
    const Tensor* token_to_seq,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    const ContextKVMaterializeProfile& profile, ContextKVMaterializeExecutionEnvelope envelope,
    const Tensor& key_scratch, cudaStream_t stream) {
    const auto device_layers = make_device_layers(layers, profile);
    const auto* seq_ptr =
        token_to_seq ? static_cast<const int*>(token_to_seq->data) : nullptr;
    Projection(context, positions, counts, seq_ptr, device_layers, envelope, key_scratch, stream);
    if constexpr (KeyPost) {
        context_kv_key_post_kernel<<<dim3(envelope.max_count * context.ne[2], kLayers), 256, 0,
                                     stream>>>(
            static_cast<const float*>(key_scratch.data), static_cast<const int*>(positions.data),
            static_cast<const int*>(counts.data), seq_ptr, device_layers, context.ne[2],
            context.ne[1], envelope.min_count, envelope.max_count);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <auto Projection, bool KeyPost>
constexpr ContextKVMaterializeImplementation implementation() {
    return {launch_materialize<Projection, KeyPost>, KeyPost};
}

#if NINFER_TARGET_V100
template <int Tiles, bool Prepacked, bool UseGm>
void launch_volta_qpn_impl(const Tensor& x, const uint4* gm_x, const Tensor& positions,
                           const Tensor& counts, const int* token_to_seq, DeviceLayers layers,
                           ContextKVMaterializeExecutionEnvelope envelope, const Tensor& scratch,
                           unsigned grid_y, cudaStream_t stream) {
    context_kv_volta_qpn_kernel<Tiles, Prepacked, UseGm>
        <<<dim3(kRows / 32, grid_y, 2 * kLayers), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), gm_x, static_cast<const int*>(positions.data),
            static_cast<const int*>(counts.data), token_to_seq, layers,
            static_cast<float*>(scratch.data), x.ne[1], x.ne[2], envelope.min_count,
            envelope.max_count);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Prepacked>
void launch_volta_qpn_layout(const Tensor& context, const Tensor& positions, const Tensor& counts,
                             const int* seq_ptr, DeviceLayers device_layers,
                             ContextKVMaterializeExecutionEnvelope envelope,
                             const Tensor& key_scratch, cudaStream_t stream) {
    const int columns = static_cast<int>(envelope.max_count) * context.ne[2];
    const bool gm_ok  = columns <= 16 &&
                       (seq_ptr != nullptr || context.ne[1] == static_cast<int>(envelope.max_count));
    const auto* gm_x = gm_ok ? static_cast<const uint4*>(
                                   volta_stage_bf16_to_gm(context.data, 5120, columns, stream))
                             : nullptr;
    if (columns <= 8) {
        if (gm_x)
            launch_volta_qpn_impl<1, Prepacked, true>(context, gm_x, positions, counts, seq_ptr,
                                                      device_layers, envelope, key_scratch, 1,
                                                      stream);
        else
            launch_volta_qpn_impl<1, Prepacked, false>(context, nullptr, positions, counts, seq_ptr,
                                                       device_layers, envelope, key_scratch, 1,
                                                       stream);
    } else if (columns <= 16) {
        if (gm_x)
            launch_volta_qpn_impl<2, Prepacked, true>(context, gm_x, positions, counts, seq_ptr,
                                                      device_layers, envelope, key_scratch, 1,
                                                      stream);
        else
            launch_volta_qpn_impl<2, Prepacked, false>(context, nullptr, positions, counts, seq_ptr,
                                                       device_layers, envelope, key_scratch, 1,
                                                       stream);
    } else {
        const unsigned grid_y = static_cast<unsigned>((columns + 15) / 16);
        launch_volta_qpn_impl<2, Prepacked, false>(context, nullptr, positions, counts, seq_ptr,
                                                   device_layers, envelope, key_scratch, grid_y,
                                                   stream);
    }
    context_kv_key_post_kernel<<<dim3(envelope.max_count * context.ne[2], kLayers), 256, 0,
                                 stream>>>(
        static_cast<const float*>(key_scratch.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), seq_ptr, device_layers, context.ne[2], context.ne[1],
        envelope.min_count, envelope.max_count);
    CUDA_CHECK(cudaGetLastError());
}

void launch_volta_q8_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts,
    const Tensor* token_to_seq,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    const ContextKVMaterializeProfile& profile, ContextKVMaterializeExecutionEnvelope envelope,
    const Tensor& key_scratch, cudaStream_t stream) {
    const int columns    = static_cast<int>(envelope.max_count) * context.ne[2];
    const bool prepacked = layers[0].key_weight.layout == QuantLayout::VoltaQpn;
    if (prepacked || columns <= 16) {
        const auto device_layers = make_device_layers(layers, profile);
        const auto* seq_ptr =
            token_to_seq ? static_cast<const int*>(token_to_seq->data) : nullptr;
        if (prepacked)
            launch_volta_qpn_layout<true>(context, positions, counts, seq_ptr, device_layers,
                                          envelope, key_scratch, stream);
        else
            launch_volta_qpn_layout<false>(context, positions, counts, seq_ptr, device_layers,
                                           envelope, key_scratch, stream);
        return;
    }
    if (columns <= 24)
        launch_materialize<launch_grouped<24>, true>(context, positions, counts, token_to_seq,
                                                     layers, profile, envelope, key_scratch, stream);
    else if (columns <= 32)
        launch_materialize<launch_grouped<16>, true>(context, positions, counts, token_to_seq,
                                                     layers, profile, envelope, key_scratch, stream);
    else if (columns <= 64)
        launch_materialize<launch_mma<64, 32, 128, 2>, true>(
            context, positions, counts, token_to_seq, layers, profile, envelope, key_scratch, stream);
    else if (columns <= 80)
        launch_materialize<launch_mma<64, 80, 128, 5>, true>(
            context, positions, counts, token_to_seq, layers, profile, envelope, key_scratch, stream);
    else if (columns <= 96)
        launch_materialize<launch_mma<64, 96, 128, 6>, true>(
            context, positions, counts, token_to_seq, layers, profile, envelope, key_scratch, stream);
    else if (columns <= 256)
        launch_materialize<launch_mma<128, 64, 128, 2>, false>(
            context, positions, counts, token_to_seq, layers, profile, envelope, key_scratch, stream);
    else
        launch_materialize<launch_mma<64, 64, 64, 2>, true>(
            context, positions, counts, token_to_seq, layers, profile, envelope, key_scratch, stream);
}
#endif

} // namespace
} // namespace ninfer::ops::detail::context_kv

namespace ninfer::ops::detail {

ContextKVMaterializeImplementation
select_context_kv_materialize(const ContextKVMaterializeProfile& profile, std::int32_t columns) {
    if (profile.weight_type == QType::BF16) return select_bf16_context_kv_materialize(columns);
    using namespace context_kv;
#if NINFER_TARGET_V100
    (void)columns;
    return {launch_volta_q8_materialize, true};
#endif
    if (columns <= 16) return implementation<launch_grouped<16>, true>();
    if (columns <= 24) return implementation<launch_grouped<24>, true>();
    if (columns <= 32) return implementation<launch_grouped<16>, true>();
    if (columns <= 64) return implementation<launch_mma<64, 32, 128, 2>, true>();
    if (columns <= 80) return implementation<launch_mma<64, 80, 128, 5>, true>();
    if (columns <= 96) return implementation<launch_mma<64, 96, 128, 6>, true>();
#if NINFER_TARGET_SPARK
    return implementation<launch_mma<128, 64, 128, 2>, false>();
#else
    if (columns <= 256) return implementation<launch_mma<128, 64, 128, 2>, false>();
    return implementation<launch_mma<64, 64, 64, 2>, true>();
#endif
}

} // namespace ninfer::ops::detail
