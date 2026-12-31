#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/linear_attention/core/state_io.cuh"
#include "targets/v100/linear_attention/kda/launch.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::v100::linear_attn {
namespace {

// Pure sm_70 KDA read-only ReplaySSM record kernel.
// Produces normalized Q/K and per-key-dim decay once per CTA across 4-token windows,
// holding each stripe's FP32 state in registers (STACK:0 LOCAL:0).
template <int Rows, int AdjacentTiles, bool Normalize, class StateT>
__global__ __launch_bounds__(128, 2) void kda_record_four_kernel(
    const __grid_constant__ KdaKernelArgs a, __nv_bfloat16* __restrict__ keys,
    float* __restrict__ deltas, float* __restrict__ alphas, common::FastDivisorU31 group,
    int batch_begin) {
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int head   = static_cast<int>(blockIdx.x) / AdjacentTiles;
    const int tile   = static_cast<int>(blockIdx.z) * AdjacentTiles +
                       (static_cast<int>(blockIdx.x) % AdjacentTiles);
    const int b      = batch_begin + static_cast<int>(blockIdx.y);
    const int qh     = static_cast<int>(group.divide(static_cast<std::uint32_t>(head)));
    const int dk     = lane * 4;
    const int dv     = (tile * 4 + warp) * Rows;
    const auto first = static_cast<std::int64_t>(b) * a.width;
    const int valid  = a.valid_columns != nullptr ? a.valid_columns[b] : a.width;
    auto* out        = static_cast<__nv_bfloat16*>(a.out);

    if (lane < Rows) {
        for (int t = valid; t < a.width; ++t) {
            out[((first + t) * a.value_heads + head) * 128 + dv + lane] = bf16_pos_zero();
        }
    }
    if (valid <= 0) { return; }

    float state[Rows][4]{};
    __shared__ __align__(16) float4 key[4][32];
    __shared__ __align__(16) float4 query[4][32];
    __shared__ __align__(16) float4 decay[4][32];
    __shared__ __align__(16) float values[4][128];
    __shared__ float beta[4];

    const float scale    = expf(a.a_log[head]);
    const float lb_log2e = a.lower_bound * common::kLog2E;
    const auto bias      = common::load_vec<float4>(a.dt_bias + head * 128 + dk);
    const float db[4]{bias.x, bias.y, bias.z, bias.w};

    const bool write_key =
        (tile == 0) &&
        (head == 0 ||
         static_cast<int>(group.divide(static_cast<std::uint32_t>(head - 1))) != qh);

    auto load_qk = [&](const void* ptr, std::int64_t index) -> float4 {
        float x[4];
        common::load_bf16x4(x, static_cast<const __nv_bfloat16*>(ptr) + index);
        if constexpr (Normalize) {
            const float sq  = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
            const float inv = rsqrtf(common::warp_sum(sq) + common::kLinearQkL2NormEps);
            return make_float4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
        } else {
            return make_float4(x[0], x[1], x[2], x[3]);
        }
    };

    for (int base = 0; base < valid; base += 4) {
        if (base + warp < valid) {
            const std::int64_t tc = first + base + warp;
            const std::int64_t qo = (tc * a.qk_heads + qh) * 128 + dk;
            const std::int64_t vo = (tc * a.value_heads + head) * 128 + dk;

            float gate[4], value[4];
            common::load_bf16x4(gate, static_cast<const __nv_bfloat16*>(a.g) + vo);
            common::load_bf16x4(value, static_cast<const __nv_bfloat16*>(a.v) + vo);
            key[warp][lane]   = load_qk(a.k, qo);
            query[warp][lane] = load_qk(a.q, qo);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gate[j] =
                    common::exp2_approx_ftz(lb_log2e * common::sigmoid(scale * (gate[j] + db[j])));
            }
            decay[warp][lane] = make_float4(gate[0], gate[1], gate[2], gate[3]);
            common::store_vec(values[warp] + dk,
                              make_float4(value[0], value[1], value[2], value[3]));
            if (tile == 0) {
                common::store_vec(alphas + vo, decay[warp][lane]);
                if (write_key) {
                    common::store_vec(keys + qo, common::load_vec<uint2>(
                                                     static_cast<const __nv_bfloat16*>(a.k) + qo));
                }
            }
            if (lane == 0) {
                beta[warp] = common::sigmoid(__bfloat162float(
                    static_cast<const __nv_bfloat16*>(a.beta)[tc * a.value_heads + head]));
            }
        }

        if (base == 0 && is_valid_state_offset(a.src_offsets[b])) {
            constexpr StateLoadPolicy kLoad = std::is_same_v<StateT, float>
                                                  ? StateLoadPolicy::Cached
                                                  : StateLoadPolicy::L2Retained;
            const auto* src = reinterpret_cast<const StateT*>(
                static_cast<const std::byte*>(a.state_in) + a.src_offsets[b]);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                load_state_4<kLoad>(state[r], src + (head * 128 + dv + r) * 128 + dk);
            }
        }
        __syncthreads();

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (base + t >= valid) { break; }
            const float4 k  = key[t][lane];
            const float4 q  = query[t][lane];
            const float4 g  = decay[t][lane];
            const float kv[4]{k.x, k.y, k.z, k.w};
            const float qv[4]{q.x, q.y, q.z, q.w};
            const float gv[4]{g.x, g.y, g.z, g.w};
            const float bv  = beta[t];
            float delta_out = 0.0F;
            float out_val   = 0.0F;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float pred = 0.0F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    state[r][j] *= gv[j];
                    pred = fmaf(state[r][j], kv[j], pred);
                }
                const float d = bv * (values[t][dv + r] - common::warp_sum(pred));
                float readout = 0.0F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    state[r][j] = fmaf(d, kv[j], state[r][j]);
                    readout     = fmaf(state[r][j], qv[j], readout);
                }
                readout = common::warp_sum(readout);
                if (r == lane) {
                    delta_out = d;
                    out_val   = readout;
                }
            }
            if (lane < Rows) {
                const std::int64_t idx =
                    ((first + base + t) * a.value_heads + head) * 128 + dv + lane;
                deltas[idx] = delta_out;
                out[idx]    = __float2bfloat16_rn(out_val * a.scale);
            }
        }
        if (base + 4 < valid) { __syncthreads(); }
    }
}

} // namespace

void launch_kda_replay_record(const KdaKernelArgs& args, void* key_record, float* delta_record,
                              float* alpha_record, cudaStream_t stream) {
    if (args.batch <= 0 || args.width <= 0) { return; }
    const int group                = args.value_heads / args.qk_heads;
    const auto div                 = common::FastDivisorU31::make(static_cast<std::uint32_t>(group));
    const std::int64_t total_heads = static_cast<std::int64_t>(args.value_heads) * args.batch;

    auto launch = [&]<int Rows, int AdjacentTiles, bool Norm, class StateT>() {
        static_assert(32 % (Rows * AdjacentTiles) == 0);
        for (int b0 = 0; b0 < args.batch; b0 += 65535) {
            const int nb = std::min(65535, args.batch - b0);
            const dim3 grid(static_cast<unsigned>(args.value_heads * AdjacentTiles),
                            static_cast<unsigned>(nb),
                            static_cast<unsigned>(32 / (Rows * AdjacentTiles)));
            kda_record_four_kernel<Rows, AdjacentTiles, Norm, StateT>
                <<<grid, 128, 0, stream>>>(args, static_cast<__nv_bfloat16*>(key_record),
                                           delta_record, alpha_record, div, b0);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    auto d_state = [&]<int Rows, int AdjacentTiles, bool Norm>() {
        if (args.state_dtype == DType::BF16) {
            launch.template operator()<Rows, AdjacentTiles, Norm, __nv_bfloat16>();
        } else {
            launch.template operator()<Rows, AdjacentTiles, Norm, float>();
        }
    };
    auto d_norm = [&]<int Rows, int AdjacentTiles>() {
        if (args.normalize_qk) {
            d_state.template operator()<Rows, AdjacentTiles, true>();
        } else {
            d_state.template operator()<Rows, AdjacentTiles, false>();
        }
    };

    if (total_heads >= 256 && args.value_heads <= 16383) {
        d_norm.template operator()<8, 2>();
    } else if (args.width >= 8) {
        d_norm.template operator()<8, 1>();
    } else {
        d_norm.template operator()<4, 1>();
    }
}

} // namespace ninfer::ops::v100::linear_attn
