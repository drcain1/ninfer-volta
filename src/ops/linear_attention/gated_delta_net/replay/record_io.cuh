#pragma once

#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/linear_attention/gated_delta_net/kernels/transition.cuh"

namespace ninfer::ops::detail::gated_delta_net {
struct RecordEffects : OutputEffects {
    static constexpr bool kRecordTransition = true;
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access& access,
                                                       const RecurrentCoordinates& coord,
                                                       std::int32_t token, const RawQkLane& key) {
        access.store_key(coord, token, key);
    }
};

template <bool Masked, class StateT>
struct RecordAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const StateT* states;
    const std::int32_t* valid_columns;
    const std::int64_t* initial_offsets;
    __nv_bfloat16* key_record;
    float* delta_record;
    float* alpha_record;
    __nv_bfloat16* out;
    HeadMap heads;
    std::int32_t width;
    float scale;

    void advance_rows(std::int32_t rows) {
        const auto columns = std::int64_t(rows) * width;
        const auto qk      = columns * heads.H_qk * kStateDim;
        const auto values  = columns * heads.H_v * kStateDim;
        q += qk;
        k += qk;
        v += values;
        g += columns * heads.H_v;
        beta += columns * heads.H_v;
        initial_offsets += rows;
        if constexpr (Masked) valid_columns += rows;
        key_record += qk;
        delta_record += values;
        alpha_record += columns * heads.H_v;
        out += values;
    }

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return width;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }

    __device__ __forceinline__ const StateT*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + initial_offsets[coord.batch] / static_cast<std::int64_t>(sizeof(StateT)) +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        store_key_chunk(coord, token, coord.dqk_base, raw);
    }

    __device__ __forceinline__ void store_key_chunk(const RecurrentCoordinates& coord,
                                                    std::int32_t token, int key_column,
                                                    const RawQkLane& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 &&
            static_cast<int>(coord.value_head) % heads.group_size() == 0) {
            __nv_bfloat16* destination =
                key_record + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
            common::store_vec(destination + key_column, raw.bits);
        }
    }

    __device__ __forceinline__ void store_delta_element(const RecurrentCoordinates& coord,
                                                        int token, int row, float delta) const {
        delta_record[(column(coord, token) * heads.H_v + coord.value_head) * kStateDim + row] =
            delta;
    }

    __device__ __forceinline__ void store_alpha(const RecurrentCoordinates& coord, int token,
                                                float alpha) const {
        if (coord.state_tile == 0 && coord.warp == 0 && coord.lane == 0) {
            alpha_record[column(coord, token) * heads.H_v + coord.value_head] = alpha;
        }
    }

    __device__ __forceinline__ void store_key_par(const RecurrentCoordinates& coord,
                                                  std::int32_t token,
                                                  common::Bf16x4Pack bits) const {
        if (coord.state_tile == 0 &&
            static_cast<int>(coord.value_head) % heads.group_size() == 0) {
            __nv_bfloat16* destination =
                key_record + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
            common::store_vec(destination + coord.dqk_base, bits);
        }
    }

    __device__ __forceinline__ void store_alpha_par(const RecurrentCoordinates& coord, int token,
                                                    float alpha) const {
        if (coord.state_tile == 0 && coord.lane == 0) {
            alpha_record[column(coord, token) * heads.H_v + coord.value_head] = alpha;
        }
    }
};

#if NINFER_TARGET_V100
// V100 narrow-width (width <= 8) GDN recurrent-record kernel using 8-lane subwarps
// (4 dv rows per warp, 16 dqk elements per lane -> 3 shuffles instead of 5) with parallel
// smem Q/K normalization overlapped behind streaming state-tile loads.
template <bool Masked, class StateT>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 6)
    recurrent_record_v100_sub8_kernel(RecordAccess<Masked, StateT> access) {
    constexpr int kMaxTok = 8;
    const RecurrentCoordinates coord = access.coordinates();
    const std::int32_t valid         = access.active_columns(coord);
    if constexpr (Masked) {
        if (!valid) {
            zero_output_suffix(access, coord, 0, access.width);
            return;
        }
    }

    __shared__ float sk[kMaxTok][kStateDim];
    __shared__ float sq[kMaxTok][kStateDim];
    __shared__ float sv_sh[kMaxTok][kBlockDv];
    __shared__ float salpha[kMaxTok];
    __shared__ float sbeta[kMaxTok];

    const int lane         = coord.lane;
    const int warp         = coord.warp;
    const int tid          = warp * common::kWarpSize + lane;
    const int dv_tile_base = coord.state_tile * kBlockDv;

    // 8-lane subwarp owns 1 dv row (16 dqk elems = 4 float4s at stride 32).
    const int sub       = lane >> 3;
    const int sl        = lane & 7;
    const int local_row = warp * 4 + sub;
    const int dv        = dv_tile_base + local_row;

    // Issue streaming state-tile loads first so HBM latency overlaps with Q/K/V prep.
    const StateT* row_ptr =
        access.state_read_base(coord) + static_cast<std::int64_t>(dv) * kStateDim;
    float4 s[4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int col = g4 * 32 + sl * 4;
        if constexpr (std::is_same_v<StateT, float>) {
            s[g4] = __ldcs(reinterpret_cast<const float4*>(row_ptr + col));
        } else {
            const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(row_ptr + col));
            const auto* b   = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 lo = common::bf16x2_to_float2(b[0]);
            const float2 hi = common::bf16x2_to_float2(b[1]);
            s[g4]           = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }

    // Parallel Q/K normalization and key/alpha record writes across the 4 warps.
    for (int t = warp; t < valid; t += kNumWarps) {
        const common::Bf16x4Pack kb =
            common::load_vec<common::Bf16x4Pack>(access.key_ptr(coord, t) + coord.dqk_base);
        access.store_key_par(coord, t, kb);
        float kv[kQkPerLane];
        unpack_qk_lane(kv, kb);
        normalize_qk_lane<true>(kv, lane);
        *reinterpret_cast<float4*>(&sk[t][coord.dqk_base]) =
            make_float4(kv[0], kv[1], kv[2], kv[3]);

        const common::Bf16x4Pack qb =
            common::load_vec<common::Bf16x4Pack>(access.query_ptr(coord, t) + coord.dqk_base);
        float qv[kQkPerLane];
        unpack_qk_lane(qv, qb);
        normalize_qk_lane<true>(qv, lane);
        *reinterpret_cast<float4*>(&sq[t][coord.dqk_base]) =
            make_float4(qv[0], qv[1], qv[2], qv[3]);

        if (lane == 0) {
            const RawGatePair gate = access.load_gate(coord, t);
            const float alpha      = expf(gate.g);
            salpha[t]              = alpha;
            sbeta[t]               = gate.beta;
            access.store_alpha_par(coord, t, alpha);
        }
    }

    for (int idx = tid; idx < valid * kBlockDv; idx += common::kWarpSize * kNumWarps) {
        const int t = idx / kBlockDv;
        const int d = idx % kBlockDv;
        sv_sh[t][d] = __bfloat162float(__ldg(access.value_ptr(coord, t) + dv_tile_base + d));
    }
    __syncthreads();

    auto step = [&](int t) {
        const float alpha = salpha[t];
        const float beta  = sbeta[t];
        const float vr    = sv_sh[t][local_row];

        float4 kt[4];
        float p = 0.0f;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col = g4 * 32 + sl * 4;
            kt[g4]        = *reinterpret_cast<const float4*>(&sk[t][col]);
            p += s[g4].x * kt[g4].x + s[g4].y * kt[g4].y + s[g4].z * kt[g4].z +
                 s[g4].w * kt[g4].w;
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            p += __shfl_xor_sync(common::kFullWarpMask, p, off, 8);
        }

        const float delta = beta * (vr - alpha * p);
        if (sl == 0) access.store_delta_element(coord, t, dv, delta);

        float o = 0.0f;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col   = g4 * 32 + sl * 4;
            const float4 qt = *reinterpret_cast<const float4*>(&sq[t][col]);
            s[g4].x         = fmaf(delta, kt[g4].x, alpha * s[g4].x);
            s[g4].y         = fmaf(delta, kt[g4].y, alpha * s[g4].y);
            s[g4].z         = fmaf(delta, kt[g4].z, alpha * s[g4].z);
            s[g4].w         = fmaf(delta, kt[g4].w, alpha * s[g4].w);
            o += s[g4].x * qt.x + s[g4].y * qt.y + s[g4].z * qt.z + s[g4].w * qt.w;
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            o += __shfl_xor_sync(common::kFullWarpMask, o, off, 8);
        }
        if (sl == 0) { access.output_ptr(coord, t)[dv] = __float2bfloat16(o * access.scale); }
    };

    if (valid == kMaxTok) {
#pragma unroll
        for (int t = 0; t < kMaxTok; ++t) { step(t); }
    } else {
        for (int t = 0; t < valid; ++t) { step(t); }
    }

    if constexpr (Masked) {
        if (valid < access.width) { zero_output_suffix(access, coord, valid, access.width); }
    }
}
#endif

template <bool Masked, class StateT, bool PrefetchKey = true>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, NINFER_TARGET_V100 ? 6 : 2)
    recurrent_record_kernel(RecordAccess<Masked, StateT> access) {
    const RecurrentCoordinates coord = access.coordinates();
    const std::int32_t valid         = access.active_columns(coord);
    if constexpr (Masked) {
        if (!valid) {
            zero_output_suffix(access, coord, 0, access.width);
            return;
        }
    }
#if NINFER_TARGET_V100
    if (valid > 0) {
        // Overlap token-0 input loads with state-tile HBM reads and prefetch query alongside
        // key/value/gate so readout never stalls on query DRAM latency (bit-exact).
        common::Bf16x4Pack cur_key_bits =
            common::load_vec<common::Bf16x4Pack>(access.key_ptr(coord, 0) + coord.dqk_base);
        common::Bf16x4Pack cur_q_bits =
            common::load_vec<common::Bf16x4Pack>(access.query_ptr(coord, 0) + coord.dqk_base);
        RawGatePair gate = access.load_gate(coord, 0);
        float value      = load_value_lane(access.value_ptr(coord, 0), coord.lane, coord.dv_base);

        __align__(16) float state[kDvPerWarp][kQkPerLane];
        load_state_tile(state, access.state_read_base(coord), coord);

        RawQkLane key;
        key.bits = cur_key_bits;
        unpack_qk_lane(key.value, cur_key_bits);
        access.store_key(coord, 0, key);
        normalize_qk_lane<true>(key.value, coord.lane);

        float query[kQkPerLane];
        unpack_qk_lane(query, cur_q_bits);
        normalize_qk_lane<true>(query, coord.lane);

        for (std::int32_t token = 0; token < valid; ++token) {
            common::Bf16x4Pack next_key_bits{};
            common::Bf16x4Pack next_q_bits{};
            RawGatePair next_gate{};
            float next_value = 0.0f;
            if (token + 1 < valid) {
                next_key_bits = common::load_vec<common::Bf16x4Pack>(
                    access.key_ptr(coord, token + 1) + coord.dqk_base);
                next_q_bits = common::load_vec<common::Bf16x4Pack>(
                    access.query_ptr(coord, token + 1) + coord.dqk_base);
                next_gate  = access.load_gate(coord, token + 1);
                next_value = load_value_lane(access.value_ptr(coord, token + 1), coord.lane,
                                             coord.dv_base);
            }

            apply_gdn_transition<RecordEffects>(state, key.value, value, gate.g, gate.beta, access,
                                                coord, token);
            readout_normalized_and_store(state, query, access.output_ptr(coord, token),
                                         coord.dv_base, coord.lane, access.scale);

            if (token + 1 < valid) {
                key.bits = next_key_bits;
                unpack_qk_lane(key.value, next_key_bits);
                gate  = next_gate;
                value = next_value;
                access.store_key(coord, token + 1, key);
                normalize_qk_lane<true>(key.value, coord.lane);
                unpack_qk_lane(query, next_q_bits);
                normalize_qk_lane<true>(query, coord.lane);
            }
        }
    }
#else
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<true, RecordEffects, PrefetchKey>(state, access, coord, valid);
#endif
    zero_output_suffix(access, coord, valid, access.width);
}

} // namespace ninfer::ops::detail::gated_delta_net
