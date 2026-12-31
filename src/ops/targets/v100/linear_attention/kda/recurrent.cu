#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/hw_profile.h"
#include "targets/v100/linear_attention/core/state_io.cuh"
#include "targets/v100/linear_attention/kda/launch.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::v100::linear_attn {
namespace {

enum class KdaRecMode : int {
    Direct      = 0,
    Batched     = 1,
    RaggedShort = 2,
    Decode      = 3,
};

// Pure sm_70 KDA recurrence kernel.
// Splits live ranges (gate/alpha -> key/state update -> query/readout) to keep
// register pressure minimal (STACK:0 LOCAL:0) across FP32 and BF16 state images.
template <int Warps, int RowsPerSub, bool Normalize, StateLoadPolicy Load, KdaRecMode Mode,
          class StateT, int Lanes = 16, bool Adjacent = false>
__global__ __launch_bounds__(Warps * 32, 3) void kda_recurrent_kernel(
    const __grid_constant__ KdaKernelArgs args, common::FastDivisorU31 group_div, int batch_begin,
    const std::int32_t* __restrict__ cu_seqlens, const common::RaggedChunkHeader* ragged_header,
    const std::int32_t* short_segments) {
    constexpr bool Streaming = (Load != StateLoadPolicy::Cached);
    static_assert(Lanes == 16 || Lanes == 32);
    constexpr int kBlockDv = Warps * (32 / Lanes) * RowsPerSub;
    constexpr int kCols    = 128 / Lanes;
    constexpr int kTiles   = 128 / kBlockDv;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane / Lanes;
    const int slane = lane % Lanes;
    const int col   = slane * kCols;

    const int head         = static_cast<int>(blockIdx.x) / (Adjacent ? kTiles : 1);
    const int item_idx     = batch_begin + static_cast<int>(blockIdx.y);
    const int tile         = Adjacent ? (static_cast<int>(blockIdx.x) % kTiles)
                                      : static_cast<int>(blockIdx.z);
    const int qh           = static_cast<int>(group_div.divide(static_cast<std::uint32_t>(head)));
    const int warp_dv_base = tile * kBlockDv + warp * ((32 / Lanes) * RowsPerSub);
    const int dv_row       = warp_dv_base + sub * RowsPerSub;

    auto* out_p          = static_cast<__nv_bfloat16*>(args.out);
    int seq_id           = 0;
    std::int64_t tok_col = 0;
    int valid_tokens     = 0;

    if constexpr (Mode != KdaRecMode::RaggedShort) {
        (void)cu_seqlens;
        (void)ragged_header;
        (void)short_segments;
    }
    if constexpr (Mode == KdaRecMode::Direct) {
        (void)item_idx;
        seq_id       = 0;
        tok_col      = 0;
        valid_tokens = args.width;
    } else if constexpr (Mode == KdaRecMode::Decode) {
        seq_id  = item_idx;
        tok_col = seq_id;
        if (args.valid_columns != nullptr && args.valid_columns[seq_id] == 0) {
            if (slane < RowsPerSub) {
                const std::int64_t vo      = (tok_col * args.value_heads + head) * 128;
                out_p[vo + dv_row + slane] = bf16_pos_zero();
            }
            return;
        }
        valid_tokens = 1;
    } else if constexpr (Mode == KdaRecMode::Batched) {
        seq_id       = item_idx;
        tok_col      = static_cast<std::int64_t>(seq_id) * args.width;
        valid_tokens = args.valid_columns != nullptr ? args.valid_columns[seq_id] : args.width;
    } else {
        if (ragged_header != nullptr) {
            if (item_idx >= ragged_header->num_short) { return; }
            seq_id = short_segments[item_idx];
        } else {
            seq_id = item_idx;
        }
        tok_col      = cu_seqlens[seq_id];
        valid_tokens = cu_seqlens[seq_id + 1] - static_cast<int>(tok_col);
    }

    const auto zero_tail = [&] {
        if (slane < RowsPerSub) {
            for (int t = valid_tokens; t < args.width; ++t) {
                const std::int64_t vo      = ((tok_col + t) * args.value_heads + head) * 128;
                out_p[vo + dv_row + slane] = bf16_pos_zero();
            }
        }
    };
    if constexpr (Mode == KdaRecMode::Batched) {
        if (valid_tokens <= 0) {
            zero_tail();
            return;
        }
    }

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * 128 * 128;
    const StateT* src_ptr         = nullptr;
    StateT* dst_ptr               = nullptr;
    bool valid_src                = false;

    if constexpr (Mode == KdaRecMode::Direct) {
        valid_src = (args.state_in != nullptr);
        src_ptr   = valid_src ? (static_cast<const StateT*>(args.state_in) + head_elems) : nullptr;
        dst_ptr   = static_cast<StateT*>(args.state_out) + head_elems;
    } else {
        const std::int64_t soff = args.src_offsets[seq_id];
        const std::int64_t doff = args.dst_offsets[seq_id];
        if constexpr (Mode == KdaRecMode::RaggedShort) {
            if (!is_valid_state_offset(doff)) { return; }
        }
        valid_src = is_valid_state_offset(soff);
        src_ptr   = valid_src ? (reinterpret_cast<const StateT*>(
                                   static_cast<const std::byte*>(args.state_in) + soff) +
                               head_elems)
                            : nullptr;
        dst_ptr   = reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) +
                  head_elems;
        if constexpr (Mode == KdaRecMode::RaggedShort) {
            if (valid_tokens <= 0) {
                if (valid_src && args.state_in == args.state_out && soff == doff) { return; }
                float st[kCols]{};
                for (int r = 0; r < RowsPerSub; ++r) {
                    const int idx = (dv_row + r) * 128 + col;
                    if constexpr (kCols == 4) {
                        if (valid_src) { load_state_4<Load>(st, src_ptr + idx); }
                        store_state_4<Streaming>(dst_ptr + idx, st);
                    } else {
                        if (valid_src) { load_state_8_pol<Load>(st, src_ptr + idx); }
                        store_state_8<Streaming>(dst_ptr + idx, st);
                    }
                }
                return;
            }
        }
    }

    float state[RowsPerSub][kCols];
    if (valid_src) {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const auto* src = src_ptr + (dv_row + r) * 128 + col;
            if constexpr (kCols == 4) {
                load_state_4<Load>(state[r], src);
            } else {
                load_state_8_pol<Load>(state[r], src);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) { state[r][c] = 0.0F; }
        }
    }

    const float a_scale  = expf(args.a_log[head]);
    const float lb_log2e = args.lower_bound * common::kLog2E;
    float dt_b[kCols];
#pragma unroll
    for (int i = 0; i < kCols; i += 4) {
        const auto v = common::load_vec<float4>(args.dt_bias + head * 128 + col + i);
        dt_b[i]      = v.x;
        dt_b[i + 1]  = v.y;
        dt_b[i + 2]  = v.z;
        dt_b[i + 3]  = v.w;
    }

    const auto* q_p    = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p    = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_p    = static_cast<const __nv_bfloat16*>(args.v);
    const auto* g_p    = static_cast<const __nv_bfloat16*>(args.g);
    const auto* beta_p = static_cast<const __nv_bfloat16*>(args.beta);

    for (int t = 0; t < valid_tokens; ++t) {
        const std::int64_t tc = tok_col + t;
        const std::int64_t qo = (tc * args.qk_heads + qh) * 128 + col;
        const std::int64_t vo = (tc * args.value_heads + head) * 128;

        // Phase 1: gate -> alpha in-place, and key load + optional L2 norm.
        float alpha[kCols];
        float kv[kCols];
        if constexpr (kCols == 4) {
            common::load_bf16x4(alpha, g_p + vo + col);
            common::load_bf16x4(kv, k_p + qo);
        } else {
            load_bf16_8(alpha, g_p + vo + col);
            load_bf16_8(kv, k_p + qo);
        }
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            alpha[c] = common::exp2_approx_ftz(
                lb_log2e * common::sigmoid(a_scale * (alpha[c] + dt_b[c])));
        }
        if constexpr (Normalize) {
            float ks = 0.0F;
#pragma unroll
            for (int c = 0; c < kCols; ++c) { ks = fmaf(kv[c], kv[c], ks); }
            ks             = common::warp_sum<Lanes>(ks);
            const float ki = rsqrtf(ks + common::kLinearQkL2NormEps);
#pragma unroll
            for (int c = 0; c < kCols; ++c) { kv[c] *= ki; }
        }

        const float bv = common::sigmoid(__bfloat162float(beta_p[tc * args.value_heads + head]));
        const float v_local =
            (slane < RowsPerSub) ? __bfloat162float(v_p[vo + dv_row + slane]) : 0.0F;

        // Phase 2: decay state and apply rank-1 delta update.
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
                state[r][c] *= alpha[c];
                dot = fmaf(state[r][c], kv[c], dot);
            }
            dot               = common::warp_sum<Lanes>(dot);
            const float val   = __shfl_sync(common::kFullWarpMask, v_local, r, Lanes);
            const float delta = bv * (val - dot);
#pragma unroll
            for (int c = 0; c < kCols; ++c) { state[r][c] = fmaf(delta, kv[c], state[r][c]); }
        }

        // Phase 3: query load + optional L2 norm + readout (alpha & kv dead).
        float qv[kCols];
        if constexpr (kCols == 4) {
            common::load_bf16x4(qv, q_p + qo);
        } else {
            load_bf16_8(qv, q_p + qo);
        }
        if constexpr (Normalize) {
            float qs = 0.0F;
#pragma unroll
            for (int c = 0; c < kCols; ++c) { qs = fmaf(qv[c], qv[c], qs); }
            qs             = common::warp_sum<Lanes>(qs);
            const float qi = rsqrtf(qs + common::kLinearQkL2NormEps);
#pragma unroll
            for (int c = 0; c < kCols; ++c) { qv[c] *= qi; }
        }

        float o_local = 0.0F;
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            float odot = 0.0F;
#pragma unroll
            for (int c = 0; c < kCols; ++c) { odot = fmaf(state[r][c], qv[c], odot); }
            odot = common::warp_sum<Lanes>(odot);
            if (slane == r) { o_local = odot; }
        }
        if (slane < RowsPerSub) {
            out_p[vo + dv_row + slane] = __float2bfloat16_rn(o_local * args.scale);
        }
    }

    if constexpr (Mode == KdaRecMode::Batched) { zero_tail(); }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        auto* dst = dst_ptr + (dv_row + r) * 128 + col;
        if constexpr (kCols == 4) {
            store_state_4<Streaming>(dst, state[r]);
        } else {
            store_state_8<Streaming>(dst, state[r]);
        }
    }
}

template <KdaRecMode Mode>
void dispatch_kda_recurrent(const KdaKernelArgs& args, int max_items,
                            const std::int32_t* cu_seqlens,
                            const common::RaggedChunkHeader* header,
                            const std::int32_t* short_segments, cudaStream_t stream) {
    if (max_items <= 0) { return; }
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * max_items;
    const std::int64_t sm          = target_hw::kChipProfile.sm_count;
    const std::size_t l2_bytes     = target_hw::kChipProfile.l2_bytes;

    const std::size_t state_bytes = static_cast<std::size_t>(total_heads) * 128ULL * 128ULL *
                                    dtype_size(args.state_dtype);
    const bool streaming =
        (state_bytes * 2 > static_cast<std::size_t>(static_cast<double>(l2_bytes) * 0.85));
    const bool narrow    = (Mode == KdaRecMode::Decode && !streaming) || (total_heads * 8 < sm * 3);
    const int group      = args.value_heads / args.qk_heads;
    const auto group_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));

    const auto submit = [&]<int RowsPerSub, bool Norm, StateLoadPolicy Load, class StateT,
                            int Lanes = 16, bool GroupTiles = false>() {
        constexpr bool Stream    = (Load != StateLoadPolicy::Cached);
        constexpr int kWarps     = 4;
        constexpr int kBlockDv   = kWarps * (32 / Lanes) * RowsPerSub;
        constexpr int kTiles     = 128 / kBlockDv;
        constexpr bool kAdjacent = GroupTiles ||
                                   ((Mode == KdaRecMode::Decode || Mode == KdaRecMode::RaggedShort) &&
                                    Stream);
        for (int b0 = 0; b0 < max_items; b0 += 65535) {
            const int nb = std::min(65535, max_items - b0);
            const dim3 grid(static_cast<unsigned>(args.value_heads) * (kAdjacent ? kTiles : 1),
                            static_cast<unsigned>(nb), kAdjacent ? 1U : static_cast<unsigned>(kTiles));
            kda_recurrent_kernel<kWarps, RowsPerSub, Norm, Load, Mode, StateT, Lanes, kAdjacent>
                <<<grid, kWarps * 32, 0, stream>>>(args, group_div, b0, cu_seqlens, header,
                                                   short_segments);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    // Full-warp (32-lane, float4) path for FP32 decode/short-ragged keeps 16B coalescing.
    if constexpr (Mode == KdaRecMode::Decode || Mode == KdaRecMode::RaggedShort) {
        if (args.state_dtype == DType::FP32 && streaming) {
            if (args.normalize_qk) {
                submit.template operator()<2, true, StateLoadPolicy::L2Retained, float, 32, true>();
            } else {
                submit.template operator()<2, false, StateLoadPolicy::L2Retained, float, 32, true>();
            }
            return;
        }
    }

    const auto d_stream = [&]<int R, bool N, class StateT>() {
        if (!streaming) {
            submit.template operator()<R, N, StateLoadPolicy::Cached, StateT>();
        } else if constexpr (Mode == KdaRecMode::Decode) {
            if (state_bytes <= l2_bytes) {
                submit.template operator()<R, N, StateLoadPolicy::L2Retained, StateT>();
            } else {
                submit.template operator()<R, N, StateLoadPolicy::Streaming, StateT>();
            }
        } else {
            submit.template operator()<R, N, StateLoadPolicy::L2Retained, StateT>();
        }
    };
    const auto d_state = [&]<int R, bool N>() {
        if (args.state_dtype == DType::BF16) {
            d_stream.template operator()<R, N, __nv_bfloat16>();
        } else {
            d_stream.template operator()<R, N, float>();
        }
    };
    const auto d_norm = [&]<int R>() {
        if (args.normalize_qk) {
            d_state.template operator()<R, true>();
        } else {
            d_state.template operator()<R, false>();
        }
    };
    if (narrow) {
        d_norm.template operator()<1>();
    } else {
        d_norm.template operator()<2>();
    }
}

} // namespace

void launch_kda_recurrent_direct(const KdaKernelArgs& args, cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::Direct>(args, 1, nullptr, nullptr, nullptr, stream);
}

void launch_kda_recurrent_batched(const KdaKernelArgs& args, cudaStream_t stream) {
    if (args.width == 1) {
        dispatch_kda_recurrent<KdaRecMode::Decode>(args, args.batch, nullptr, nullptr, nullptr,
                                                   stream);
    } else {
        dispatch_kda_recurrent<KdaRecMode::Batched>(args, args.batch, nullptr, nullptr, nullptr,
                                                    stream);
    }
}

void launch_kda_recurrent_ragged_short(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments, std::int32_t max_seqs,
                                       cudaStream_t stream) {
    dispatch_kda_recurrent<KdaRecMode::RaggedShort>(args, max_seqs, cu_seqlens, header,
                                                    short_segments, stream);
}

} // namespace ninfer::ops::v100::linear_attn
