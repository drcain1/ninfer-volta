#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "shared/cuda/primitives/launch.h"
#include "targets/v100/attention/kpool_mla/attention.cuh"
#include "targets/v100/attention/kpool_mla/factor.cuh"
#include "targets/v100/attention/kpool_mla/launch.h"

#include <algorithm>

namespace ninfer::ops::v100_attn::kpool {

void sparse(common::kpool::Batch batch, const Tensor& query, const KpoolMlaFactors& f,
            const PagedKvTrackView& latent, unsigned layer, const SparseBlockSelection& sel,
            const Tensor& rows, KpoolMlaGeometry g, WorkspaceArena& ws, Tensor& out,
            const ExecutionView& exec, KpoolSparseMlaOptions opts, int sms) {
    const auto t = common::kpool::track(latent, layer, 512);
    common::kpool::validate_sparse(batch, query, f, sel, rows, g, out, opts, t);
    const bool fp8 = (t.scales != nullptr);

    Arguments a{};
    a.batch          = batch;
    a.query          = static_cast<const __nv_bfloat16*>(query.data);
    a.key_up         = f.key_up.qdata;
    a.value_up       = f.value_up.qdata;
    a.key_scales     = static_cast<const std::uint8_t*>(f.key_up.scales);
    a.value_scales   = static_cast<const std::uint8_t*>(f.value_up.scales);
    a.key_mxfp8      = (f.key_up.qtype == QType::MXFP8);
    a.value_mxfp8    = (f.value_up.qtype == QType::MXFP8);
    a.latent         = reinterpret_cast<const __nv_bfloat16*>(t.data);
    a.latent_fp8     = fp8 ? t.data : nullptr;
    a.latent_scales  = t.scales;
    a.tables         = t.pages;
    a.table_stride   = t.stride;
    a.selection_rows = static_cast<const int*>(rows.data);
    a.ids            = static_cast<const int*>(sel.block_ids.data);
    a.counts         = static_cast<const int*>(sel.block_counts.data);
    a.ends           = static_cast<const int*>(sel.selection_end.data);
    a.pool           = g.block_tokens;
    a.top            = g.selected_blocks;
    a.shift          = t.page_shift;
    a.cp_rank        = t.cp_rank;
    a.cp_size        = t.cp_size;
    a.device         = exec.device_id();
    a.out            = static_cast<__nv_bfloat16*>(out.data);
    a.lse            = opts.lse_out ? static_cast<float*>(opts.lse_out->data) : nullptr;
    a.scale          = opts.scale ? opts.scale : 0.0625F;
    a.tile           = 32;

    const auto stream = cuda_stream_of(exec);
    const bool cp     = (t.cp_size > 1);

    for (a.begin = 0; a.begin < batch.columns; a.begin += common::kpool::kWindow) {
        const int n =
            static_cast<int>(std::min<std::int64_t>(common::kpool::kWindow, batch.columns - a.begin));
        a.width     = n;
        auto scope  = ws.scope();
        auto alloc  = [&](std::size_t bytes) -> void* { return ws.alloc_bytes(bytes, 256).data; };
        a.mapped    = static_cast<__nv_bfloat16*>(alloc(static_cast<std::size_t>(n) * 64 * 1024));
        a.splits    = common::kpool::split_capacity(n, sms);
        a.numerator = a.maximum = a.denominator = nullptr;
        if (a.splits > 1) {
            const std::size_t count = static_cast<std::size_t>(n) * a.splits * 64;
            a.numerator             = static_cast<float*>(alloc(count * 512 * sizeof(float)));
            a.maximum               = static_cast<float*>(alloc(count * sizeof(float)));
            a.denominator           = static_cast<float*>(alloc(count * sizeof(float)));
        }

        // Stage 1: mapped = key_up^T * query
        launch_mla_factor<true>(a, stream);

        // Stage 2: Volta HMMA.884 sparse latent attention (D=512, Hq=64, single-read K==V)
        const dim3 attn_grid(static_cast<unsigned>(n * 2), static_cast<unsigned>(a.splits), 1U);
        auto launch_attn = [&]<bool Fp8, bool IsCp>() {
            constexpr auto kernel = mla_volta_hmma_attention_kernel<Fp8, IsCp>;
            const int shared = common::prepare_shared<kMlaVoltaSmemBytes, kernel, true, true>(a.device);
            kernel<<<attn_grid, 128, shared, stream>>>(a);
            CUDA_CHECK(cudaGetLastError());
        };
        if (fp8) {
            if (cp) { launch_attn.template operator()<true, true>(); }
            else { launch_attn.template operator()<true, false>(); }
        } else {
            if (cp) { launch_attn.template operator()<false, true>(); }
            else { launch_attn.template operator()<false, false>(); }
        }

        // Stage 2b: Split-KV merge (if splits > 1)
        if (a.splits > 1) {
            if (cp) { mla_merge_kernel<true><<<n * 64, 128, 0, stream>>>(a); }
            else { mla_merge_kernel<false><<<n * 64, 128, 0, stream>>>(a); }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stage 3: out = value_up * mapped
        launch_mla_factor<false>(a, stream);
    }
}

} // namespace ninfer::ops::v100_attn::kpool
