#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/linear_attention/core/state_io.cuh"
#include "targets/v100/linear_attention/gdn/launch.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::v100::linear_attn {
namespace {

inline constexpr int kStateDim = common::kLinearHeadDim; // 128
inline constexpr int kNumWarps = 4;
inline constexpr int kBlockDv  = 16; // 4 warps * 4 8-lane subwarps/warp
inline constexpr int kTiles    = kStateDim / kBlockDv; // 8

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_warp32(float (&vec)[4]) {
    if constexpr (Normalize) {
        float sq        = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2] + vec[3] * vec[3];
        sq              = common::warp_sum<32>(sq);
        const float inv = rsqrtf(sq + common::kLinearQkL2NormEps);
#pragma unroll
        for (int i = 0; i < 4; ++i) { vec[i] *= inv; }
    } else {
        (void)vec;
    }
}

template <StateLoadPolicy LoadPol, class StateT>
__device__ __forceinline__ void load_sub8_row(float4 (&s)[4], const StateT* row_ptr, int sl) {
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int col = g4 * 32 + sl * 4;
        float vals[4];
        load_state_4<LoadPol>(vals, row_ptr + col);
        s[g4] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    }
}

template <bool Streaming, class StateT>
__device__ __forceinline__ void store_sub8_row(StateT* row_ptr, const float4 (&s)[4], int sl) {
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int col = g4 * 32 + sl * 4;
        const float vals[4]{s[g4].x, s[g4].y, s[g4].z, s[g4].w};
        store_state_4<Streaming>(row_ptr + col, vals);
    }
}

// V100 8-lane subwarp GDN recurrence core (6 CTAs/SM, 3+3 XOR shuffles vs 5+5,
// streaming state loads overlapped behind parallel SMEM Q/K normalization).
// Handles SingleToken (W==1) and arbitrary multi-token lengths in windows of 8 tokens.
template <bool Normalize, bool Streaming, bool SingleToken, class StateT>
__device__ __forceinline__ void run_v100_sub8_seq(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const StateT* src_state, bool valid_src, StateT* dst_state,
    __nv_bfloat16* __restrict__ out, std::int64_t col_base, int valid, int qk_heads,
    int value_heads, int qh, int head, float scale, int warp, int lane, int dv_tile_base) {
    constexpr int kWinCap              = SingleToken ? 1 : 8;
    constexpr StateLoadPolicy kLoadPol = Streaming ? StateLoadPolicy::Streaming
                                                   : StateLoadPolicy::Cached;

    __shared__ __align__(16) float sk[kWinCap][kStateDim];
    __shared__ __align__(16) float sq[kWinCap][kStateDim];
    __shared__ float sv_sh[kWinCap][kBlockDv];
    __shared__ float salpha[kWinCap];
    __shared__ float sbeta[kWinCap];

    const int tid       = warp * 32 + lane;
    const int sub       = lane >> 3;
    const int sl        = lane & 7;
    const int local_row = warp * 4 + sub;
    const int dv        = dv_tile_base + local_row;
    const int dqk_base  = lane * 4;

    // Issue state-tile loads first so HBM2 latency overlaps with token-0 Q/K/V prep.
    float4 s[4];
    if (valid_src) {
        load_sub8_row<kLoadPol>(s, src_state + static_cast<std::int64_t>(dv) * kStateDim, sl);
    } else {
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) { s[g4] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
    }

    auto step_token = [&](int lt, std::int64_t tc) {
        const float alpha = salpha[lt];
        const float bv    = sbeta[lt];
        const float vr    = sv_sh[lt][local_row];

        float4 kt[4];
        float p = 0.0F;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col = g4 * 32 + sl * 4;
            kt[g4]        = common::load_vec<float4>(&sk[lt][col]);
            p             = fmaf(s[g4].x, kt[g4].x,
                                 fmaf(s[g4].y, kt[g4].y,
                                      fmaf(s[g4].z, kt[g4].z, fmaf(s[g4].w, kt[g4].w, p))));
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            p += __shfl_xor_sync(common::kFullWarpMask, p, off, 8);
        }

        const float delta = bv * (vr - alpha * p);

        float o = 0.0F;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col   = g4 * 32 + sl * 4;
            const float4 qt = common::load_vec<float4>(&sq[lt][col]);
            s[g4].x         = fmaf(delta, kt[g4].x, alpha * s[g4].x);
            s[g4].y         = fmaf(delta, kt[g4].y, alpha * s[g4].y);
            s[g4].z         = fmaf(delta, kt[g4].z, alpha * s[g4].z);
            s[g4].w         = fmaf(delta, kt[g4].w, alpha * s[g4].w);
            o               = fmaf(s[g4].x, qt.x,
                                   fmaf(s[g4].y, qt.y, fmaf(s[g4].z, qt.z, fmaf(s[g4].w, qt.w, o))));
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            o += __shfl_xor_sync(common::kFullWarpMask, o, off, 8);
        }
        if (sl == 0) {
            const std::int64_t vo = (tc * value_heads + head) * kStateDim + dv;
            out[vo]               = __float2bfloat16_rn(o * scale);
        }
    };

    if constexpr (SingleToken) {
        (void)valid;
        (void)tid;
        // Overlap K norm (warp 0), Q norm (warp 1), and V+gate load (warp 2) in parallel.
        const std::int64_t qk_o = (col_base * qk_heads + qh) * kStateDim;
        const std::int64_t v_o  = (col_base * value_heads + head) * kStateDim;
        const std::int64_t gb_o = col_base * value_heads + head;

        if (warp == 0) {
            float kv[4];
            load_bf16_4(kv, k + qk_o + dqk_base);
            normalize_qk_warp32<Normalize>(kv);
            common::store_vec(&sk[0][dqk_base], make_float4(kv[0], kv[1], kv[2], kv[3]));
        } else if (warp == 1) {
            float qv[4];
            load_bf16_4(qv, q + qk_o + dqk_base);
            normalize_qk_warp32<Normalize>(qv);
            common::store_vec(&sq[0][dqk_base], make_float4(qv[0], qv[1], qv[2], qv[3]));
        } else if (warp == 2) {
            if (lane < kBlockDv) { sv_sh[0][lane] = __bfloat162float(v[v_o + dv_tile_base + lane]); }
            if (lane == 0) {
                salpha[0] = expf(g[gb_o]);
                sbeta[0]  = beta[gb_o];
            }
        }
        __syncthreads();
        step_token(0, col_base);
    } else {
        for (int t0 = 0; t0 < valid; t0 += kWinCap) {
            const int win_len = min(kWinCap, valid - t0);
            for (int lt = warp; lt < win_len; lt += kNumWarps) {
                const std::int64_t tc   = col_base + t0 + lt;
                const std::int64_t qk_o = (tc * qk_heads + qh) * kStateDim;
                const std::int64_t gb_o = tc * value_heads + head;

                float kv[4];
                load_bf16_4(kv, k + qk_o + dqk_base);
                normalize_qk_warp32<Normalize>(kv);
                common::store_vec(&sk[lt][dqk_base], make_float4(kv[0], kv[1], kv[2], kv[3]));

                float qv[4];
                load_bf16_4(qv, q + qk_o + dqk_base);
                normalize_qk_warp32<Normalize>(qv);
                common::store_vec(&sq[lt][dqk_base], make_float4(qv[0], qv[1], qv[2], qv[3]));

                if (lane == 0) {
                    salpha[lt] = expf(g[gb_o]);
                    sbeta[lt]  = beta[gb_o];
                }
            }
            for (int idx = tid; idx < win_len * kBlockDv; idx += 32 * kNumWarps) {
                const int lt           = idx / kBlockDv;
                const int d            = idx % kBlockDv;
                const std::int64_t v_o = ((col_base + t0 + lt) * value_heads + head) * kStateDim;
                sv_sh[lt][d]           = __bfloat162float(v[v_o + dv_tile_base + d]);
            }
            __syncthreads();

            for (int lt = 0; lt < win_len; ++lt) { step_token(lt, col_base + t0 + lt); }
            if (t0 + kWinCap < valid) { __syncthreads(); }
        }
    }

    store_sub8_row<Streaming>(dst_state + static_cast<std::int64_t>(dv) * kStateDim, s, sl);
}

template <bool Batched, bool Normalize, bool Streaming, bool SingleToken, class StateT>
__global__ __launch_bounds__(128, 6) void gdn_recurrent_v100_sub8_kernel(
    const __grid_constant__ GdnKernelArgs args, common::FastDivisorU31 group_div, int batch_begin) {
    const int lane         = static_cast<int>(threadIdx.x);
    const int warp         = static_cast<int>(threadIdx.y);
    const int head         = static_cast<int>(blockIdx.x);
    const int b            = Batched ? (batch_begin + static_cast<int>(blockIdx.y)) : 0;
    const int tile         = static_cast<int>(blockIdx.z);
    const int qh           = static_cast<int>(group_div.divide(static_cast<std::uint32_t>(head)));
    const int dv_tile_base = tile * kBlockDv;
    const int sub          = lane >> 3;
    const int sl           = lane & 7;
    const int dv           = dv_tile_base + warp * 4 + sub;

    const std::int64_t col_base =
        SingleToken ? static_cast<std::int64_t>(b) : (static_cast<std::int64_t>(b) * args.width);
    const int valid = (Batched && args.valid_columns) ? args.valid_columns[b]
                                                      : (SingleToken ? 1 : args.width);
    auto* out_p     = static_cast<__nv_bfloat16*>(args.out);

    if (valid <= 0) {
        if (sl == 0) {
            if constexpr (SingleToken) {
                const std::int64_t v_o = (col_base * args.value_heads + head) * kStateDim + dv;
                out_p[v_o]             = bf16_pos_zero();
            } else {
                for (int t = 0; t < args.width; ++t) {
                    const std::int64_t v_o =
                        ((col_base + t) * args.value_heads + head) * kStateDim + dv;
                    out_p[v_o] = bf16_pos_zero();
                }
            }
        }
        return;
    }

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const StateT* src_state       = nullptr;
    StateT* dst_state             = nullptr;
    bool valid_src                = false;

    if constexpr (Batched) {
        const std::int64_t soff = args.src_offsets[b];
        valid_src               = is_valid_state_offset(soff);
        if (valid_src) {
            src_state = reinterpret_cast<const StateT*>(
                            static_cast<const std::byte*>(args.state_in) + soff) +
                        head_elems;
        }
        const std::int64_t doff = args.dst_offsets[b];
        dst_state = reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) +
                    head_elems;
    } else {
        valid_src = (args.state_in != nullptr);
        if (valid_src) { src_state = static_cast<const StateT*>(args.state_in) + head_elems; }
        dst_state = static_cast<StateT*>(args.state_out) + head_elems;
    }

    run_v100_sub8_seq<Normalize, Streaming, SingleToken>(
        static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
        static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
        dst_state, out_p, col_base, valid, args.qk_heads, args.value_heads, qh, head, args.scale,
        warp, lane, dv_tile_base);

    if constexpr (!SingleToken) {
        if (sl == 0) {
            for (int t = valid; t < args.width; ++t) {
                const std::int64_t v_o =
                    ((col_base + t) * args.value_heads + head) * kStateDim + dv;
                out_p[v_o] = bf16_pos_zero();
            }
        }
    }
}

template <bool Normalize, bool Streaming, class StateT>
__global__ __launch_bounds__(128, 6) void gdn_recurrent_ragged_short_v100_kernel(
    const __grid_constant__ GdnKernelArgs args, const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* header, const std::int32_t* short_segments,
    common::FastDivisorU31 group_div) {
    const int num_short = (header != nullptr) ? header->num_short : args.batch;
    if (num_short <= 0) { return; }

    const int lane         = static_cast<int>(threadIdx.x);
    const int warp         = static_cast<int>(threadIdx.y);
    const int head         = static_cast<int>(blockIdx.x);
    const int tile         = static_cast<int>(blockIdx.z);
    const int qh           = static_cast<int>(group_div.divide(static_cast<std::uint32_t>(head)));
    const int dv_tile_base = tile * kBlockDv;
    const int sub          = lane >> 3;
    const int sl           = lane & 7;
    const int dv           = dv_tile_base + warp * 4 + sub;

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * kStateDim * kStateDim;

    for (int idx = static_cast<int>(blockIdx.y); idx < num_short;
         idx += static_cast<int>(gridDim.y)) {
        const int seg   = (short_segments != nullptr) ? short_segments[idx] : idx;
        const int begin = cu_seqlens[seg];
        const int len   = cu_seqlens[seg + 1] - begin;

        const std::int64_t soff = args.src_offsets[seg];
        const std::int64_t doff = args.dst_offsets[seg];
        if (!is_valid_state_offset(doff)) { continue; }
        const bool valid_src    = is_valid_state_offset(soff);
        const StateT* src_state = valid_src ? (reinterpret_cast<const StateT*>(
                                                   static_cast<const std::byte*>(args.state_in) +
                                                   soff) +
                                               head_elems)
                                            : nullptr;
        StateT* dst_state =
            reinterpret_cast<StateT*>(static_cast<std::byte*>(args.state_out) + doff) + head_elems;

        if (len <= 0) {
            const bool same_slot = valid_src && (args.state_in == args.state_out) && (soff == doff);
            if (!same_slot) {
                float4 s[4];
                if (valid_src) {
                    load_sub8_row<StateLoadPolicy::Cached>(
                        s, src_state + static_cast<std::int64_t>(dv) * kStateDim, sl);
                } else {
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) { s[g4] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
                }
                store_sub8_row<Streaming>(dst_state + static_cast<std::int64_t>(dv) * kStateDim, s,
                                          sl);
            }
            continue;
        }

        run_v100_sub8_seq<Normalize, Streaming, false>(
            static_cast<const __nv_bfloat16*>(args.q), static_cast<const __nv_bfloat16*>(args.k),
            static_cast<const __nv_bfloat16*>(args.v), args.g, args.beta, src_state, valid_src,
            dst_state, static_cast<__nv_bfloat16*>(args.out), begin, len, args.qk_heads,
            args.value_heads, qh, head, args.scale, warp, lane, dv_tile_base);
        __syncthreads();
    }
}

template <bool Batched>
void launch_gdn_recurrent_impl(const GdnKernelArgs& args, cudaStream_t stream) {
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * args.batch;
    const std::size_t state_bytes  = static_cast<std::size_t>(total_heads) * 128ULL * 128ULL *
                                     dtype_size(args.state_dtype);
    // V100 L2 is 6 MiB -> use streaming loads/stores whenever 2x working state exceeds 5 MiB.
    const bool streaming = (state_bytes * 2 > (5ULL << 20));
    const bool single_tok = (args.width == 1);
    const int group       = args.value_heads / args.qk_heads;
    const auto group_div  = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const dim3 block(32, kNumWarps, 1);

    const auto submit = [&]<bool Norm, bool Stream, bool Single, class StateT>() {
        for (int b0 = 0; b0 < args.batch; b0 += 65535) {
            const int nb = std::min(65535, args.batch - b0);
            const dim3 grid(static_cast<unsigned>(args.value_heads), static_cast<unsigned>(nb),
                            static_cast<unsigned>(kTiles));
            gdn_recurrent_v100_sub8_kernel<Batched, Norm, Stream, Single, StateT>
                <<<grid, block, 0, stream>>>(args, group_div, b0);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto d_state = [&]<bool N, bool S, bool ST>() {
        if (args.state_dtype == DType::BF16)
            submit.template operator()<N, S, ST, __nv_bfloat16>();
        else
            submit.template operator()<N, S, ST, float>();
    };
    const auto d_single = [&]<bool N, bool S>() {
        if (single_tok) d_state.template operator()<N, S, true>();
        else d_state.template operator()<N, S, false>();
    };
    const auto d_stream = [&]<bool N>() {
        if (streaming) d_single.template operator()<N, true>();
        else d_single.template operator()<N, false>();
    };
    if (args.normalize_qk) d_stream.template operator()<true>();
    else d_stream.template operator()<false>();
}

} // namespace

void launch_gdn_recurrent_direct(const GdnKernelArgs& args, cudaStream_t stream) {
    launch_gdn_recurrent_impl<false>(args, stream);
}

void launch_gdn_recurrent_batched(const GdnKernelArgs& args, cudaStream_t stream) {
    launch_gdn_recurrent_impl<true>(args, stream);
}

void launch_gdn_recurrent_ragged_short(const GdnKernelArgs& args, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* header,
                                       const std::int32_t* short_segments, std::int32_t max_seqs,
                                       cudaStream_t stream) {
    if (max_seqs <= 0) { return; }
    const int group        = args.value_heads / args.qk_heads;
    const auto group_div   = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const unsigned grid_y  = static_cast<unsigned>(std::min<std::int64_t>(65535, max_seqs));
    const std::size_t state_bytes = static_cast<std::size_t>(args.value_heads) *
                                    static_cast<std::size_t>(max_seqs) * 128ULL * 128ULL *
                                    dtype_size(args.state_dtype);
    const bool streaming = (state_bytes * 2 > (5ULL << 20));
    const dim3 block(32, kNumWarps, 1);
    const dim3 grid(static_cast<unsigned>(args.value_heads), grid_y, static_cast<unsigned>(kTiles));

    const auto submit = [&]<bool Norm, bool Stream, class StateT>() {
        gdn_recurrent_ragged_short_v100_kernel<Norm, Stream, StateT>
            <<<grid, block, 0, stream>>>(args, cu_seqlens, header, short_segments, group_div);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto d_state = [&]<bool N, bool S>() {
        if (args.state_dtype == DType::BF16) submit.template operator()<N, S, __nv_bfloat16>();
        else submit.template operator()<N, S, float>();
    };
    const auto d_stream = [&]<bool N>() {
        if (streaming) d_state.template operator()<N, true>();
        else d_state.template operator()<N, false>();
    };
    if (args.normalize_qk) d_stream.template operator()<true>();
    else d_stream.template operator()<false>();
}

} // namespace ninfer::ops::v100::linear_attn
