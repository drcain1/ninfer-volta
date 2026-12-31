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

namespace ninfer::ops::v100::linear_attn {
namespace {

inline constexpr int kStateDim = common::kLinearHeadDim; // 128
inline constexpr int kNumWarps = 4;
inline constexpr int kBlockDv  = 16;
inline constexpr int kTiles    = kStateDim / kBlockDv; // 8
inline constexpr int kWinCap   = 8;

template <bool Normalize, class StateT>
__global__ __launch_bounds__(128, 6) void gdn_replay_record_v100_sub8_kernel(
    const __grid_constant__ GdnKernelArgs args, __nv_bfloat16* __restrict__ key_record,
    float* __restrict__ delta_record, float* __restrict__ alpha_record,
    common::FastDivisorU31 group_div, int batch_begin) {
    const int lane         = static_cast<int>(threadIdx.x);
    const int warp         = static_cast<int>(threadIdx.y);
    const int tid          = warp * 32 + lane;
    const int head         = static_cast<int>(blockIdx.x);
    const int b            = batch_begin + static_cast<int>(blockIdx.y);
    const int tile         = static_cast<int>(blockIdx.z);
    const int group        = args.value_heads / args.qk_heads;
    const int qh           = static_cast<int>(group_div.divide(static_cast<std::uint32_t>(head)));
    const int g_idx        = head - qh * group;
    const int dv_tile_base = tile * kBlockDv;
    const int sub          = lane >> 3;
    const int sl           = lane & 7;
    const int local_row    = warp * 4 + sub;
    const int dv           = dv_tile_base + local_row;
    const int dqk_base     = lane * 4;

    const int valid         = args.valid_columns ? args.valid_columns[b] : args.width;
    const std::int64_t col0 = static_cast<std::int64_t>(b) * args.width;
    auto* out_p             = static_cast<__nv_bfloat16*>(args.out);

    if (valid <= 0) {
        if (sl == 0) {
            for (int t = 0; t < args.width; ++t) {
                const std::int64_t vo = ((col0 + t) * args.value_heads + head) * kStateDim + dv;
                out_p[vo]             = bf16_pos_zero();
            }
        }
        return;
    }

    __shared__ __align__(16) float sk[kWinCap][kStateDim];
    __shared__ __align__(16) float sq[kWinCap][kStateDim];
    __shared__ float sv_sh[kWinCap][kBlockDv];
    __shared__ float salpha[kWinCap];
    __shared__ float sbeta[kWinCap];

    // Load read-only initial state S0 first to hide HBM2 latency behind token-0 prep.
    const std::int64_t soff = args.src_offsets[b];
    const bool valid_src    = is_valid_state_offset(soff);
    float4 s[4];
    if (valid_src) {
        const auto* st = reinterpret_cast<const StateT*>(
                             static_cast<const std::byte*>(args.state_in) + soff) +
                         (static_cast<std::int64_t>(head) * kStateDim + dv) * kStateDim;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col = g4 * 32 + sl * 4;
            float vals[4];
            load_state_4<StateLoadPolicy::Streaming>(vals, st + col);
            s[g4] = make_float4(vals[0], vals[1], vals[2], vals[3]);
        }
    } else {
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) { s[g4] = make_float4(0.0F, 0.0F, 0.0F, 0.0F); }
    }

    const auto* q_p        = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p        = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_p        = static_cast<const __nv_bfloat16*>(args.v);
    const bool write_key   = (tile == 0 && g_idx == 0);
    const bool write_alpha = (tile == 0 && lane == 0);

    for (int t0 = 0; t0 < valid; t0 += kWinCap) {
        const int win_len = min(kWinCap, valid - t0);
        for (int lt = warp; lt < win_len; lt += kNumWarps) {
            const std::int64_t tc   = col0 + t0 + lt;
            const std::int64_t qk_o = (tc * args.qk_heads + qh) * kStateDim;
            const std::int64_t gb_o = tc * args.value_heads + head;

            float kv[4];
            const uint2 k_bits = load_bf16_4(kv, k_p + qk_o + dqk_base);
            if (write_key) { common::store_vec(key_record + qk_o + dqk_base, k_bits); }
            if constexpr (Normalize) {
                float ks        = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
                ks              = common::warp_sum<32>(ks);
                const float inv = rsqrtf(ks + common::kLinearQkL2NormEps);
#pragma unroll
                for (int i = 0; i < 4; ++i) { kv[i] *= inv; }
            }
            common::store_vec(&sk[lt][dqk_base], make_float4(kv[0], kv[1], kv[2], kv[3]));

            float qv[4];
            load_bf16_4(qv, q_p + qk_o + dqk_base);
            if constexpr (Normalize) {
                float qs        = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
                qs              = common::warp_sum<32>(qs);
                const float inv = rsqrtf(qs + common::kLinearQkL2NormEps);
#pragma unroll
                for (int i = 0; i < 4; ++i) { qv[i] *= inv; }
            }
            common::store_vec(&sq[lt][dqk_base], make_float4(qv[0], qv[1], qv[2], qv[3]));

            if (lane == 0) {
                const float alpha = expf(args.g[gb_o]);
                salpha[lt]        = alpha;
                sbeta[lt]         = args.beta[gb_o];
                if (write_alpha) { alpha_record[gb_o] = alpha; }
            }
        }
        for (int idx = tid; idx < win_len * kBlockDv; idx += 32 * kNumWarps) {
            const int lt           = idx / kBlockDv;
            const int d            = idx % kBlockDv;
            const std::int64_t v_o = ((col0 + t0 + lt) * args.value_heads + head) * kStateDim;
            sv_sh[lt][d]           = __bfloat162float(v_p[v_o + dv_tile_base + d]);
        }
        __syncthreads();

        for (int lt = 0; lt < win_len; ++lt) {
            const std::int64_t tc = col0 + t0 + lt;
            const std::int64_t vo = (tc * args.value_heads + head) * kStateDim + dv;
            const float alpha     = salpha[lt];
            const float bv        = sbeta[lt];
            const float vr        = sv_sh[lt][local_row];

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
            if (sl == 0) { delta_record[vo] = delta; }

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
                                       fmaf(s[g4].y, qt.y,
                                            fmaf(s[g4].z, qt.z, fmaf(s[g4].w, qt.w, o))));
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                o += __shfl_xor_sync(common::kFullWarpMask, o, off, 8);
            }
            if (sl == 0) { out_p[vo] = __float2bfloat16_rn(o * args.scale); }
        }
        if (t0 + kWinCap < valid) { __syncthreads(); }
    }

    if (sl == 0) {
        for (int t = valid; t < args.width; ++t) {
            const std::int64_t vo = ((col0 + t) * args.value_heads + head) * kStateDim + dv;
            out_p[vo]             = bf16_pos_zero();
        }
    }
}

} // namespace

void launch_gdn_replay_record(const GdnKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, cudaStream_t stream) {
    const int group      = args.value_heads / args.qk_heads;
    const auto group_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const dim3 block(32, kNumWarps, 1);

    const auto submit = [&]<bool Norm, class StateT>() {
        for (int b0 = 0; b0 < args.batch; b0 += 65535) {
            const int nb = std::min(65535, args.batch - b0);
            const dim3 grid(static_cast<unsigned>(args.value_heads), static_cast<unsigned>(nb),
                            static_cast<unsigned>(kTiles));
            gdn_replay_record_v100_sub8_kernel<Norm, StateT><<<grid, block, 0, stream>>>(
                args, static_cast<__nv_bfloat16*>(key_record), delta_record, alpha_record,
                group_div, b0);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto d_state = [&]<bool N>() {
        if (args.state_dtype == DType::BF16) submit.template operator()<N, __nv_bfloat16>();
        else submit.template operator()<N, float>();
    };
    if (args.normalize_qk) d_state.template operator()<true>();
    else d_state.template operator()<false>();
}

} // namespace ninfer::ops::v100::linear_attn
