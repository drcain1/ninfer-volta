#include "targets/v100/linear/internal.h"
#include "targets/v100/linear/weight_decode.cuh"
#include "targets/v100/primitives/cublas_ctx.h"
#include "targets/v100/primitives/volta_hmma.cuh"

#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::v100 {
namespace {

inline constexpr int kCandFusedBlockRows = 128;
inline constexpr int kCandStripRows      = 2048;
inline constexpr int kCandStripTokens    = 512;

struct CandParams {
    const __nv_bfloat16* bias             = nullptr;
    const std::int32_t* row_to_global_ids = nullptr;
    std::int32_t rows                     = 0;
    std::int32_t token_begin              = 0;
    std::int32_t token_domain             = 0;
    std::int32_t groups                   = 0;
    std::int32_t eff_k                    = 1;
    std::uint8_t kind                     = 0;

    __device__ __forceinline__ int gid(int row) const {
        if (row_to_global_ids != nullptr) { return row_to_global_ids[row]; }
        const int g = token_begin + row;
        return g < token_domain ? g : INT_MAX;
    }

    __device__ __forceinline__ float add_bias(int row, float v) const {
        if (bias != nullptr) { v += __bfloat162float(bias[row]); }
        return v;
    }
};

inline CandParams make_cand_params(std::int32_t rows, const Tensor* bias,
                                   const CandidateSpec& spec, int panel_rows) {
    const std::int32_t domain =
        spec.token_domain == 0 ? (spec.token_begin + rows) : spec.token_domain;
    const auto* id_map =
        spec.row_to_global_ids ? static_cast<const std::int32_t*>(spec.row_to_global_ids->data)
                               : nullptr;
    return CandParams{
        .bias              = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
        .row_to_global_ids = id_map,
        .rows              = rows,
        .token_begin       = spec.token_begin,
        .token_domain      = domain,
        .groups            = common::div_up(rows, panel_rows),
        .eff_k             = (spec.kind == CandidateKind::TopK) ? spec.k : 1,
        .kind              = static_cast<std::uint8_t>(spec.kind),
    };
}

__device__ __forceinline__ std::uint64_t warp_reduce_max_u64(std::uint64_t v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const std::uint64_t o = __shfl_xor_sync(0xffffffffu, v, d);
        if (o > v) { v = o; }
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, d); }
    return v;
}

template <bool Ascending>
__device__ __forceinline__ std::uint64_t warp_bitonic_sort_32(std::uint64_t v, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = (k == 32) ? Ascending : (((lane & k) == 0) == Ascending);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const std::uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
            const bool is_lo      = (lane & j) == 0;
            const bool want_min   = (is_lo == dir);
            v = want_min ? (v < o ? v : o) : (v > o ? v : o);
        }
    }
    return v;
}

template <bool Ascending>
__device__ __forceinline__ std::uint64_t warp_bitonic_merge_32(std::uint64_t v, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const std::uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
        const bool is_lo      = (lane & j) == 0;
        const bool want_min   = (is_lo == Ascending);
        v = want_min ? (v < o ? v : o) : (v > o ? v : o);
    }
    return v;
}

// Merge an arbitrary 32-key warp batch into a descending top-64 state (hi = ranks 0..31, lo = 32..63).
__device__ __forceinline__ void warp_topk64_merge_unsorted(std::uint64_t& hi, std::uint64_t& lo,
                                                           std::uint64_t cand, int eff_k,
                                                           int lane) {
    const std::uint64_t tau =
        __shfl_sync(0xffffffffu, (eff_k <= 32) ? hi : lo, (eff_k - 1) & 31);
    if (!__any_sync(0xffffffffu, cand > tau)) { return; }
    const std::uint64_t cand_asc = warp_bitonic_sort_32<true>(cand, lane);
    const std::uint64_t hi_bit   = (hi > cand_asc) ? hi : cand_asc;
    const std::uint64_t spill    = (hi > cand_asc) ? cand_asc : hi;
    hi                           = warp_bitonic_merge_32<false>(hi_bit, lane);
    if (eff_k > 32) {
        const std::uint64_t spill_asc = warp_bitonic_merge_32<true>(spill, lane);
        const std::uint64_t lo_bit    = (lo > spill_asc) ? lo : spill_asc;
        lo                            = warp_bitonic_merge_32<false>(lo_bit, lane);
    }
}

// Merge a sorted descending 32-key batch into (hi, lo) (6 shuffles for k<=32, 16 for k<=64).
__device__ __forceinline__ void warp_topk64_merge_sorted_desc(std::uint64_t& hi, std::uint64_t& lo,
                                                              std::uint64_t cand_desc, int eff_k,
                                                              int lane) {
    const std::uint64_t tau =
        __shfl_sync(0xffffffffu, (eff_k <= 32) ? hi : lo, (eff_k - 1) & 31);
    if (!__any_sync(0xffffffffu, cand_desc > tau)) { return; }
    const std::uint64_t cand_asc = __shfl_sync(0xffffffffu, cand_desc, 31 - lane);
    const std::uint64_t hi_bit   = (hi > cand_asc) ? hi : cand_asc;
    const std::uint64_t spill    = (hi > cand_asc) ? cand_asc : hi;
    hi                           = warp_bitonic_merge_32<false>(hi_bit, lane);
    if (eff_k > 32) {
        const std::uint64_t spill_asc = warp_bitonic_merge_32<true>(spill, lane);
        const std::uint64_t lo_bit    = (lo > spill_asc) ? lo : spill_asc;
        lo                            = warp_bitonic_merge_32<false>(lo_bit, lane);
    }
}

__device__ __forceinline__ void cswap_desc(std::uint64_t& a, std::uint64_t& b) {
    const std::uint64_t hi = (a > b) ? a : b;
    const std::uint64_t lo = (a > b) ? b : a;
    a                      = hi;
    b                      = lo;
}

// Fused Stage-1 candidates kernel for decode / thin-M (T <= 16).
// 1 CTA = 8 warps (256 threads) = 128 output rows x TT tokens.
// Accumulates into SMEM s_scores across K tiles so each thread only holds acc[TT] (<= 8 regs),
// achieving STACK:0 LOCAL:0 and high occupancy on V100.
template <int FastMode, int TT>
__global__ __launch_bounds__(256) void v100_candidates_fused_kernel(
    const __nv_bfloat16* __restrict__ x, WeightDevView w, CandParams cp,
    std::int64_t* __restrict__ out_or_partials, int tokens) {
    // FastMode: 0 = Generic, 1 = BF16, 2 = FP8_ROW, 3 = Q4_G64, 4 = Q8_G32
    const int group = static_cast<int>(blockIdx.x);
    const int tok0  = static_cast<int>(blockIdx.y) * TT;
    const int row0  = group * kCandFusedBlockRows;
    if (row0 >= w.n || tok0 >= tokens) { return; }

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int col_count = min(TT, tokens - tok0);

    constexpr int BK = (TT <= 4) ? 256 : 128;
    __shared__ float s_x[TT][BK];
    __shared__ float s_scores[kCandFusedBlockRows][TT + 1];

    for (int i = tid; i < kCandFusedBlockRows * (TT + 1); i += 256) {
        s_scores[i / (TT + 1)][i % (TT + 1)] = 0.0f;
    }
    __syncthreads();

    const int k = w.k;
    for (int k0 = 0; k0 < k; k0 += BK) {
        const int k_len   = min(BK, k - k0);
        const int total_x = col_count * k_len;
        for (int idx = tid; idx < total_x; idx += 256) {
            const int t = idx / k_len;
            const int c = idx % k_len;
            s_x[t][c] =
                __bfloat162float(__ldg(x + static_cast<std::int64_t>(tok0 + t) * k + (k0 + c)));
        }
        __syncthreads();

        const bool full_tile = (k_len == BK);
        for (int ri = 0; ri < 16; ++ri) {
            const int local_row = warp + ri * 8;
            const int row       = row0 + local_row;
            if (row >= w.n) { continue; }

            float acc[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) { acc[t] = 0.0f; }

            if constexpr (FastMode == 3) {
                // Q4_G64_FP16
                if (full_tile) {
                    const int ng = w.padded_k >> 6;
                    const auto* qrow =
                        static_cast<const std::uint8_t*>(w.qdata) +
                        static_cast<std::int64_t>(row) * (w.padded_k >> 1);
                    const auto* srow = static_cast<const half*>(w.scales) +
                                       static_cast<std::int64_t>(row) * ng;
                    if constexpr (BK == 256) {
                        const std::uint32_t word =
                            *reinterpret_cast<const std::uint32_t*>(qrow + (k0 >> 1) + lane * 4);
                        const float sc = __half2float(__ldg(srow + (k0 >> 6) + (lane >> 3)));
                        const int c0   = lane * 8;
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            const float wv =
                                static_cast<float>(
                                    static_cast<int>(((word >> (b * 4)) & 0xfu) ^ 0x8u) - 8) *
                                sc;
#pragma unroll
                            for (int t = 0; t < TT; ++t) {
                                if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c0 + b], acc[t]); }
                            }
                        }
                    } else {
                        const std::uint16_t word =
                            *reinterpret_cast<const std::uint16_t*>(qrow + (k0 >> 1) + lane * 2);
                        const float sc = __half2float(__ldg(srow + (k0 >> 6) + (lane >> 4)));
                        const int c0   = lane * 4;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float wv =
                                static_cast<float>(
                                    static_cast<int>(((word >> (b * 4)) & 0xfu) ^ 0x8u) - 8) *
                                sc;
#pragma unroll
                            for (int t = 0; t < TT; ++t) {
                                if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c0 + b], acc[t]); }
                            }
                        }
                    }
                } else {
                    for (int c = lane; c < k_len; c += 32) {
                        const float wv = decode_weight_elem_f32(w, row, k0 + c);
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c], acc[t]); }
                        }
                    }
                }
            } else if constexpr (FastMode == 4) {
                // Q8_G32_FP16
                if (full_tile) {
                    const int ng = w.padded_k >> 5;
                    const auto* qrow =
                        static_cast<const std::int8_t*>(w.qdata) +
                        static_cast<std::int64_t>(row) * w.padded_k;
                    const auto* srow = static_cast<const half*>(w.scales) +
                                       static_cast<std::int64_t>(row) * ng;
                    constexpr int kElems = BK / 32;
                    const int c0         = lane * kElems;
                    const float sc       = __half2float(__ldg(srow + ((k0 + c0) >> 5)));
#pragma unroll
                    for (int b = 0; b < kElems; ++b) {
                        const float wv = static_cast<float>(__ldg(qrow + k0 + c0 + b)) * sc;
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c0 + b], acc[t]); }
                        }
                    }
                } else {
                    for (int c = lane; c < k_len; c += 32) {
                        const float wv = decode_weight_elem_f32(w, row, k0 + c);
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c], acc[t]); }
                        }
                    }
                }
            } else if constexpr (FastMode == 2) {
                // FP8_E4M3FN_ROW_BF16
                const auto* qdata = static_cast<const std::uint8_t*>(w.qdata);
                const std::int64_t row_off = static_cast<std::int64_t>(row) * k + k0;
#pragma unroll 1
                for (int c = lane; c < k_len; c += 32) {
                    const float wv = decode_e4m3_f32(qdata[row_off + c]);
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c], acc[t]); }
                    }
                }
            } else if constexpr (FastMode == 1) {
                // BF16
                const auto* qdata = static_cast<const __nv_bfloat16*>(w.qdata);
                const std::int64_t row_off = static_cast<std::int64_t>(row) * k + k0;
#pragma unroll 1
                for (int c = lane; c < k_len; c += 32) {
                    const float wv = __bfloat162float(qdata[row_off + c]);
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c], acc[t]); }
                    }
                }
            } else {
                // Generic (all other QTypes)
                for (int c = lane; c < k_len; c += 32) {
                    const float wv = decode_weight_elem_f32(w, row, k0 + c);
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < col_count) { acc[t] = fmaf(wv, s_x[t][c], acc[t]); }
                    }
                }
            }

#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < col_count) {
                    const float v = common::warp_sum(acc[t]);
                    if (lane == 0) { s_scores[local_row][t] += v; }
                }
            }
        }
        __syncthreads();
    }

    // Apply FP8 row scale once after full K accumulation.
    if constexpr (FastMode == 2) {
        for (int lr = tid; lr < kCandFusedBlockRows; lr += 256) {
            const int row = row0 + lr;
            if (row < w.n) {
                const float rs =
                    __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(w.scales) + row));
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t < col_count) { s_scores[lr][t] *= rs; }
                }
            }
        }
        __syncthreads();
    }

    // Candidate selection: each warp handles one token column across all 128 rows.
    const bool direct = (cp.groups == 1);
    for (int col = warp; col < col_count; col += 8) {
        const int global_tok = tok0 + col;
        std::uint64_t keys[4];
        float vals[4];
        bool valid[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lr  = lane * 4 + i;
            const int row = row0 + lr;
            const int gid = (row < cp.rows) ? cp.gid(row) : INT_MAX;
            valid[i]      = (gid != INT_MAX);
            if (valid[i]) {
                const float s = cp.add_bias(row, s_scores[lr][col]);
                vals[i]       = s;
                keys[i]       = common::score_id_order_key(s, gid);
            } else {
                vals[i] = -CUDART_INF_F;
                keys[i] = 0ULL;
            }
        }

        if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1)) {
            std::uint64_t best = keys[0];
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (keys[i] > best) { best = keys[i]; }
            }
            best = warp_reduce_max_u64(best);
            if (lane == 0) {
                const std::int64_t dst =
                    direct ? static_cast<std::int64_t>(global_tok)
                           : (static_cast<std::int64_t>(global_tok) * cp.groups + group);
                out_or_partials[dst] = static_cast<std::int64_t>(best);
            }
        } else if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1WithLse)) {
            std::uint64_t best = keys[0];
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (keys[i] > best) { best = keys[i]; }
            }
            best = warp_reduce_max_u64(best);
            const double max_score =
                (best == 0ULL) ? -CUDART_INF
                               : static_cast<double>(common::score_from_order_key(best));
            double sum = 0.0;
            if (isfinite(max_score)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (valid[i]) {
                        const double dv = static_cast<double>(vals[i]);
                        if (!isnan(dv)) { sum += exp(dv - max_score); }
                    }
                }
            }
            sum = warp_reduce_sum_f64(sum);
            if (lane == 0) {
                if (direct) {
                    out_or_partials[static_cast<std::int64_t>(global_tok) * 2] =
                        static_cast<std::int64_t>(best);
                    const double lse = isfinite(max_score) ? (max_score + log(sum)) : max_score;
                    out_or_partials[static_cast<std::int64_t>(global_tok) * 2 + 1] =
                        __double_as_longlong(lse);
                } else {
                    const std::int64_t dst =
                        (static_cast<std::int64_t>(global_tok) * cp.groups + group) * 2;
                    out_or_partials[dst]     = static_cast<std::int64_t>(best);
                    out_or_partials[dst + 1] = __double_as_longlong(sum);
                }
            }
        } else {
            cswap_desc(keys[0], keys[1]);
            cswap_desc(keys[2], keys[3]);
            cswap_desc(keys[0], keys[2]);
            cswap_desc(keys[1], keys[3]);
            cswap_desc(keys[1], keys[2]);

            std::uint64_t hi = warp_bitonic_sort_32<false>(keys[0], lane);
            std::uint64_t lo = 0ULL;
            if (cp.eff_k > 32) {
                warp_topk64_merge_unsorted(hi, lo, keys[1], cp.eff_k, lane);
                warp_topk64_merge_unsorted(hi, lo, keys[2], cp.eff_k, lane);
                warp_topk64_merge_unsorted(hi, lo, keys[3], cp.eff_k, lane);
            } else {
                warp_topk64_merge_unsorted(hi, lo, keys[1], cp.eff_k, lane);
                warp_topk64_merge_unsorted(hi, lo, keys[2], cp.eff_k, lane);
                warp_topk64_merge_unsorted(hi, lo, keys[3], cp.eff_k, lane);
            }
            const std::int64_t base =
                direct ? (static_cast<std::int64_t>(global_tok) * cp.eff_k)
                       : ((static_cast<std::int64_t>(global_tok) * cp.groups + group) * cp.eff_k);
            if (lane < cp.eff_k) { out_or_partials[base + lane] = static_cast<std::int64_t>(hi); }
            if (cp.eff_k > 32 && (lane + 32) < cp.eff_k) {
                out_or_partials[base + lane + 32] = static_cast<std::int64_t>(lo);
            }
        }
    }
}

// Stage-2 merge across `groups` partials for each token.
// 1 CTA = 8 warps (256 threads) per token. Handles Top1, Top1WithLse, and TopK (1 <= k <= 64).
__global__ __launch_bounds__(256) void v100_candidates_stage2_kernel(
    CandParams cp, const std::int64_t* __restrict__ partials, std::int64_t* __restrict__ out_keys,
    int out_tok_offset, int tokens_in_batch) {
    const int lt = static_cast<int>(blockIdx.x);
    if (lt >= tokens_in_batch) { return; }
    const int out_tok = out_tok_offset + lt;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1)) {
        __shared__ std::uint64_t s_best[8];
        const auto* base   = partials + static_cast<std::int64_t>(lt) * cp.groups;
        std::uint64_t best = 0ULL;
        for (int g = tid; g < cp.groups; g += 256) {
            const std::uint64_t k = static_cast<std::uint64_t>(base[g]);
            if (k > best) { best = k; }
        }
        best = warp_reduce_max_u64(best);
        if (lane == 0) { s_best[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            best = (lane < 8) ? s_best[lane] : 0ULL;
            best = warp_reduce_max_u64(best);
            if (lane == 0) { out_keys[out_tok] = static_cast<std::int64_t>(best); }
        }
        return;
    }

    if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1WithLse)) {
        __shared__ std::uint64_t s_best[8];
        __shared__ double s_sum[8];
        const auto* base   = partials + static_cast<std::int64_t>(lt) * cp.groups * 2;
        std::uint64_t best = 0ULL;
        for (int g = tid; g < cp.groups; g += 256) {
            const std::uint64_t k = static_cast<std::uint64_t>(base[g * 2]);
            if (k > best) { best = k; }
        }
        best = warp_reduce_max_u64(best);
        if (lane == 0) { s_best[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            best = (lane < 8) ? s_best[lane] : 0ULL;
            best = warp_reduce_max_u64(best);
            if (lane == 0) { s_best[0] = best; }
        }
        __syncthreads();
        const std::uint64_t g_best = s_best[0];
        const double global_max =
            (g_best == 0ULL) ? -CUDART_INF
                             : static_cast<double>(common::score_from_order_key(g_best));

        double sum = 0.0;
        if (isfinite(global_max)) {
            for (int g = tid; g < cp.groups; g += 256) {
                const std::uint64_t pk = static_cast<std::uint64_t>(base[g * 2]);
                if (pk == 0ULL) { continue; }
                const double gm = static_cast<double>(common::score_from_order_key(pk));
                if (!isfinite(gm)) { continue; }
                const double gs = __longlong_as_double(base[g * 2 + 1]);
                sum += gs * exp(gm - global_max);
            }
        }
        sum = warp_reduce_sum_f64(sum);
        if (lane == 0) { s_sum[warp] = sum; }
        __syncthreads();
        if (warp == 0) {
            sum = (lane < 8) ? s_sum[lane] : 0.0;
            sum = warp_reduce_sum_f64(sum);
            if (lane == 0) {
                out_keys[static_cast<std::int64_t>(out_tok) * 2] =
                    static_cast<std::int64_t>(g_best);
                const double lse = isfinite(global_max) ? (global_max + log(sum)) : global_max;
                out_keys[static_cast<std::int64_t>(out_tok) * 2 + 1] = __double_as_longlong(lse);
            }
        }
        return;
    }

    // TopK (1 <= eff_k <= 64).
    __shared__ std::uint64_t s_top[8][64];
    const auto* base = partials + static_cast<std::int64_t>(lt) * cp.groups * cp.eff_k;
    std::uint64_t hi = 0ULL;
    std::uint64_t lo = 0ULL;
    for (int g = warp; g < cp.groups; g += 8) {
        const auto* gp        = base + static_cast<std::int64_t>(g) * cp.eff_k;
        const std::uint64_t a = (lane < cp.eff_k) ? static_cast<std::uint64_t>(gp[lane]) : 0ULL;
        warp_topk64_merge_sorted_desc(hi, lo, a, cp.eff_k, lane);
        if (cp.eff_k > 32) {
            const std::uint64_t b =
                ((lane + 32) < cp.eff_k) ? static_cast<std::uint64_t>(gp[lane + 32]) : 0ULL;
            warp_topk64_merge_sorted_desc(hi, lo, b, cp.eff_k, lane);
        }
    }
    s_top[warp][lane]      = hi;
    s_top[warp][lane + 32] = lo;
    __syncthreads();

    if (warp == 0) {
        for (int w_idx = 1; w_idx < 8; ++w_idx) {
            warp_topk64_merge_sorted_desc(hi, lo, s_top[w_idx][lane], cp.eff_k, lane);
            if (cp.eff_k > 32) {
                warp_topk64_merge_sorted_desc(hi, lo, s_top[w_idx][lane + 32], cp.eff_k, lane);
            }
        }
        auto* dst = out_keys + static_cast<std::int64_t>(out_tok) * cp.eff_k;
        if (lane < cp.eff_k) { dst[lane] = static_cast<std::int64_t>(hi); }
        if (cp.eff_k > 32 && (lane + 32) < cp.eff_k) {
            dst[lane + 32] = static_cast<std::int64_t>(lo);
        }
    }
}

// Prefill / general cuBLAS staging kernels (local copies to keep candidates.cu self-contained).
__global__ __launch_bounds__(128) void cand_stage_x_fp16_kernel(
    const __nv_bfloat16* __restrict__ src, int k, int k_pad, int tokens, int t_pad,
    half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_row  = dst + static_cast<std::int64_t>(tok) * k_pad;
    if (tok >= tokens) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0 && tok < t_pad) {
            shift_out[tok] = 0;
            fb_out[tok]    = 0u;
        }
        return;
    }
    __shared__ unsigned s_max[4];
    __shared__ unsigned s_min[4];
    const auto* src_row = src + static_cast<std::int64_t>(tok) * k;
    unsigned max_u      = 0u;
    unsigned min_nz     = 0x7fffu;
    for (int i = tid; i < k; i += 128) {
        const unsigned u =
            static_cast<unsigned>(*reinterpret_cast<const std::uint16_t*>(&src_row[i])) & 0x7fffu;
        max_u  = max(max_u, u);
        min_nz = min(min_nz, u ? u : 0x7fffu);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        max_u  = max(max_u, __shfl_down_sync(0xffffffffu, max_u, d));
        min_nz = min(min_nz, __shfl_down_sync(0xffffffffu, min_nz, d));
    }
    if (lane == 0) {
        s_max[warp] = max_u;
        s_min[warp] = min_nz;
    }
    __syncthreads();
    const unsigned bmax = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
    const unsigned bmin = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));
    int shift           = 0;
    unsigned fb         = 0u;
    compute_exact_bf16_row_shift(bmax, bmin, shift, fb);
    if (tid == 0) {
        shift_out[tok] = static_cast<std::int8_t>(shift);
        fb_out[tok]    = static_cast<std::uint8_t>(fb);
    }
    if (fb != 0u || bmax == 0u) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float sc = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        for (int i = tid; i < k; i += 128) {
            dst_row[i] = __float2half_rn(__bfloat162float(src_row[i]) * sc);
        }
        for (int i = k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    }
}

__global__ __launch_bounds__(128) void cand_stage_w_fp16_kernel(
    WeightDevView w, int row0, int rows_in_strip, int m_pad, int k_pad, half* __restrict__ dst,
    std::int8_t* __restrict__ shift_out, std::uint8_t* __restrict__ fb_out, bool is_fp8_row) {
    const int lr   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_row  = dst + static_cast<std::int64_t>(lr) * k_pad;
    if (lr >= rows_in_strip) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0 && lr < m_pad) {
            shift_out[lr] = 0;
            fb_out[lr]    = 0u;
        }
        return;
    }
    const int row = row0 + lr;
    if (is_fp8_row) {
        if (tid == 0) {
            shift_out[lr] = -8;
            fb_out[lr]    = 0u;
        }
        const auto* src = static_cast<const std::uint8_t*>(w.qdata) +
                          static_cast<std::int64_t>(row) * w.k;
        for (int i = tid; i < w.k; i += 128) {
            dst_row[i] = __float2half_rn(decode_e4m3_f32(src[i]) * (1.0f / 256.0f));
        }
        for (int i = w.k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        return;
    }
    __shared__ float s_max[4];
    __shared__ int s_nf[4];
    float lmax = 0.0f;
    int lnf    = 0;
    for (int col = tid; col < w.k; col += 128) {
        const float v = decode_weight_elem_f32(w, row, col);
        if (!isfinite(v)) {
            lnf = 1;
        } else {
            lmax = fmaxf(lmax, fabsf(v));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, d));
        lnf |= __shfl_down_sync(0xffffffffu, lnf, d);
    }
    if (lane == 0) {
        s_max[warp] = lmax;
        s_nf[warp]  = lnf;
    }
    __syncthreads();
    const float rmax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const bool nf    = (s_nf[0] | s_nf[1] | s_nf[2] | s_nf[3]) != 0;
    int shift        = 0;
    std::uint8_t fb  = 0u;
    compute_f32_row_shift(rmax, nf, shift, fb);
    if (tid == 0) {
        shift_out[lr] = static_cast<std::int8_t>(shift);
        fb_out[lr]    = fb;
    }
    if (fb != 0u || rmax == 0.0f) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float sc = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        for (int col = tid; col < w.k; col += 128) {
            dst_row[col] = __float2half_rn(decode_weight_elem_f32(w, row, col) * sc);
        }
        for (int col = w.k + tid; col < k_pad; col += 128) { dst_row[col] = __ushort_as_half(0); }
    }
}

__device__ __forceinline__ float cand_exact_dot_f64(const __nv_bfloat16* x_tok,
                                                    const WeightDevView& w, int row) {
    double acc = 0.0;
    for (int col = 0; col < w.k; ++col) {
        acc += static_cast<double>(decode_weight_elem_f32(w, row, col)) *
               static_cast<double>(__bfloat162float(x_tok[col]));
    }
    return static_cast<float>(acc);
}

// Select candidates from a cuBLAS FP32 strip [m_pad, t_pad] for one strip group.
// 1 CTA = 256 threads (8 warps) per token in strip.
__global__ __launch_bounds__(256) void v100_candidates_strip_select_kernel(
    const float* __restrict__ c_f32, const std::int8_t* __restrict__ w_shift,
    const std::uint8_t* __restrict__ w_fb, const std::int8_t* __restrict__ x_shift,
    const std::uint8_t* __restrict__ x_fb, const __nv_bfloat16* __restrict__ x_orig,
    WeightDevView w, CandParams cp, int r0, int m_cur, int m_pad, int group, int t0, int t_cur,
    bool apply_fp8_row, std::int64_t* __restrict__ out_or_partials) {
    const int lt = static_cast<int>(blockIdx.x);
    if (lt >= t_cur) { return; }
    const int tok  = t0 + lt;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto* c_col    = c_f32 + static_cast<std::int64_t>(lt) * m_pad;
    const auto* x_tok    = x_orig + static_cast<std::int64_t>(tok) * w.k;
    const int xs         = static_cast<int>(x_shift[lt]);
    const bool x_is_fb   = (x_fb[lt] != 0u);
    const bool direct    = (cp.groups == 1);

    auto eval_row = [&](int lr) -> float {
        const int row = r0 + lr;
        float val     = 0.0f;
        if (__builtin_expect(!x_is_fb && w_fb[lr] == 0u, true)) {
            val = unscale_pow2(c_col[lr], -(static_cast<int>(w_shift[lr]) + xs));
            if (apply_fp8_row) {
                val *= __bfloat162float(
                    __ldg(static_cast<const __nv_bfloat16*>(w.scales) + row));
            }
        } else {
            val = cand_exact_dot_f64(x_tok, w, row);
        }
        return cp.add_bias(row, val);
    };

    if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1)) {
        __shared__ std::uint64_t s_best[8];
        std::uint64_t best = 0ULL;
        for (int lr = tid; lr < m_cur; lr += 256) {
            const int gid = cp.gid(r0 + lr);
            if (gid == INT_MAX) { continue; }
            const std::uint64_t k = common::score_id_order_key(eval_row(lr), gid);
            if (k > best) { best = k; }
        }
        best = warp_reduce_max_u64(best);
        if (lane == 0) { s_best[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            best = (lane < 8) ? s_best[lane] : 0ULL;
            best = warp_reduce_max_u64(best);
            if (lane == 0) {
                const std::int64_t dst =
                    direct ? static_cast<std::int64_t>(tok)
                           : (static_cast<std::int64_t>(lt) * cp.groups + group);
                out_or_partials[dst] = static_cast<std::int64_t>(best);
            }
        }
        return;
    }

    if (cp.kind == static_cast<std::uint8_t>(CandidateKind::Top1WithLse)) {
        __shared__ std::uint64_t s_best[8];
        __shared__ double s_sum[8];
        std::uint64_t best = 0ULL;
        for (int lr = tid; lr < m_cur; lr += 256) {
            const int gid = cp.gid(r0 + lr);
            if (gid == INT_MAX) { continue; }
            const std::uint64_t k = common::score_id_order_key(eval_row(lr), gid);
            if (k > best) { best = k; }
        }
        best = warp_reduce_max_u64(best);
        if (lane == 0) { s_best[warp] = best; }
        __syncthreads();
        if (warp == 0) {
            best = (lane < 8) ? s_best[lane] : 0ULL;
            best = warp_reduce_max_u64(best);
            if (lane == 0) { s_best[0] = best; }
        }
        __syncthreads();
        const std::uint64_t strip_best = s_best[0];
        const double max_score =
            (strip_best == 0ULL) ? -CUDART_INF
                                 : static_cast<double>(common::score_from_order_key(strip_best));
        double sum = 0.0;
        if (isfinite(max_score)) {
            for (int lr = tid; lr < m_cur; lr += 256) {
                const int gid = cp.gid(r0 + lr);
                if (gid == INT_MAX) { continue; }
                const double dv = static_cast<double>(eval_row(lr));
                if (!isnan(dv)) { sum += exp(dv - max_score); }
            }
        }
        sum = warp_reduce_sum_f64(sum);
        if (lane == 0) { s_sum[warp] = sum; }
        __syncthreads();
        if (warp == 0) {
            sum = (lane < 8) ? s_sum[lane] : 0.0;
            sum = warp_reduce_sum_f64(sum);
            if (lane == 0) {
                if (direct) {
                    out_or_partials[static_cast<std::int64_t>(tok) * 2] =
                        static_cast<std::int64_t>(strip_best);
                    const double lse = isfinite(max_score) ? (max_score + log(sum)) : max_score;
                    out_or_partials[static_cast<std::int64_t>(tok) * 2 + 1] =
                        __double_as_longlong(lse);
                } else {
                    const std::int64_t dst =
                        (static_cast<std::int64_t>(lt) * cp.groups + group) * 2;
                    out_or_partials[dst]     = static_cast<std::int64_t>(strip_best);
                    out_or_partials[dst + 1] = __double_as_longlong(sum);
                }
            }
        }
        return;
    }

    // TopK (1 <= eff_k <= 64).
    __shared__ std::uint64_t s_top[8][64];
    std::uint64_t hi = 0ULL;
    std::uint64_t lo = 0ULL;
    for (int base_lr = warp * 32; base_lr < m_cur; base_lr += 256) {
        const int lr          = base_lr + lane;
        std::uint64_t cand    = 0ULL;
        if (lr < m_cur) {
            const int gid = cp.gid(r0 + lr);
            if (gid != INT_MAX) { cand = common::score_id_order_key(eval_row(lr), gid); }
        }
        warp_topk64_merge_unsorted(hi, lo, cand, cp.eff_k, lane);
    }
    s_top[warp][lane]      = hi;
    s_top[warp][lane + 32] = lo;
    __syncthreads();
    if (warp == 0) {
        for (int w_idx = 1; w_idx < 8; ++w_idx) {
            warp_topk64_merge_sorted_desc(hi, lo, s_top[w_idx][lane], cp.eff_k, lane);
            if (cp.eff_k > 32) {
                warp_topk64_merge_sorted_desc(hi, lo, s_top[w_idx][lane + 32], cp.eff_k, lane);
            }
        }
        const std::int64_t dst_base =
            direct ? (static_cast<std::int64_t>(tok) * cp.eff_k)
                   : ((static_cast<std::int64_t>(lt) * cp.groups + group) * cp.eff_k);
        if (lane < cp.eff_k) { out_or_partials[dst_base + lane] = static_cast<std::int64_t>(hi); }
        if (cp.eff_k > 32 && (lane + 32) < cp.eff_k) {
            out_or_partials[dst_base + lane + 32] = static_cast<std::int64_t>(lo);
        }
    }
}

// Select TopK (>32) directly from BF16 logits [N, T] (bit-exact with ops::linear).
__global__ __launch_bounds__(256) void v100_candidates_from_bf16_logits_kernel(
    const __nv_bfloat16* __restrict__ logits, CandParams cp, int tokens,
    std::int64_t* __restrict__ out_or_partials) {
    const int group = static_cast<int>(blockIdx.x);
    const int tok   = static_cast<int>(blockIdx.y);
    const int r0    = group * kCandStripRows;
    if (r0 >= cp.rows || tok >= tokens) { return; }
    const int m_cur   = min(kCandStripRows, cp.rows - r0);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const bool direct = (cp.groups == 1);
    const auto* col   = logits + static_cast<std::int64_t>(tok) * cp.rows + r0;

    __shared__ std::uint64_t s_top[8][64];
    std::uint64_t hi = 0ULL;
    std::uint64_t lo = 0ULL;
    for (int base_lr = warp * 32; base_lr < m_cur; base_lr += 256) {
        const int lr       = base_lr + lane;
        std::uint64_t cand = 0ULL;
        if (lr < m_cur) {
            const int gid = cp.gid(r0 + lr);
            if (gid != INT_MAX) {
                cand = common::score_id_order_key(__bfloat162float(col[lr]), gid);
            }
        }
        warp_topk64_merge_unsorted(hi, lo, cand, cp.eff_k, lane);
    }
    s_top[warp][lane]      = hi;
    s_top[warp][lane + 32] = lo;
    __syncthreads();
    if (warp == 0) {
        for (int w_idx = 1; w_idx < 8; ++w_idx) {
            warp_topk64_merge_sorted_desc(hi, lo, s_top[w_idx][lane], cp.eff_k, lane);
            if (cp.eff_k > 32) {
                warp_topk64_merge_sorted_desc(hi, lo, s_top[w_idx][lane + 32], cp.eff_k, lane);
            }
        }
        const std::int64_t dst_base =
            direct ? (static_cast<std::int64_t>(tok) * cp.eff_k)
                   : ((static_cast<std::int64_t>(tok) * cp.groups + group) * cp.eff_k);
        if (lane < cp.eff_k) { out_or_partials[dst_base + lane] = static_cast<std::int64_t>(hi); }
        if (cp.eff_k > 32 && (lane + 32) < cp.eff_k) {
            out_or_partials[dst_base + lane + 32] = static_cast<std::int64_t>(lo);
        }
    }
}

template <class Fn>
void dispatch_cand_fast_mode(QType qt, Fn&& fn) {
    switch (qt) {
    case QType::BF16: fn.template operator()<1>(); break;
    case QType::FP8_E4M3FN_ROW_BF16: fn.template operator()<2>(); break;
    case QType::Q4_G64_FP16: fn.template operator()<3>(); break;
    case QType::Q8_G32_FP16: fn.template operator()<4>(); break;
    default: fn.template operator()<0>(); break;
    }
}

std::size_t cand_partial_words_per_group(const CandidateSpec& spec) noexcept {
    if (spec.kind == CandidateKind::Top1) { return 1ULL; }
    if (spec.kind == CandidateKind::Top1WithLse) { return 2ULL; }
    return static_cast<std::size_t>(spec.k);
}

} // namespace

std::size_t v100_candidates_ws_bytes(QType, QuantLayout, std::int32_t n, std::int32_t k,
                                     const CandidateSpec& spec, std::int32_t max_tokens) {
    const std::size_t pkt_unpack =
        common::align_up<256>(static_cast<std::size_t>(k) * static_cast<std::size_t>(max_tokens) * 2ULL);
    const std::size_t words = cand_partial_words_per_group(spec);

    // Fused decode partials (T <= 16).
    const std::int32_t fused_t      = std::min(max_tokens, 16);
    const std::int32_t fused_groups = common::div_up(n, kCandFusedBlockRows);
    const std::size_t fused_ws =
        (fused_groups > 1)
            ? common::align_up<256>(static_cast<std::size_t>(fused_t) *
                                    static_cast<std::size_t>(fused_groups) * words *
                                    sizeof(std::int64_t))
            : 0ULL;

    // Prefill cuBLAS strip + strip partials.
    const std::int32_t m_strip      = std::min(n, kCandStripRows);
    const std::int32_t t_strip      = std::min(max_tokens, kCandStripTokens);
    const std::int32_t strip_groups = common::div_up(n, m_strip);
    const std::size_t m_pad         = static_cast<std::size_t>(common::round_up(m_strip, 8));
    const std::size_t t_pad         = static_cast<std::size_t>(common::round_up(t_strip, 8));
    const std::size_t k_pad         = static_cast<std::size_t>(common::round_up(k, 8));
    const std::size_t strip_partials =
        (strip_groups > 1)
            ? common::align_up<256>(static_cast<std::size_t>(t_strip) *
                                    static_cast<std::size_t>(strip_groups) * words *
                                    sizeof(std::int64_t))
            : 0ULL;
    const std::size_t prefill_ws =
        common::align_up<256>(m_pad * k_pad * sizeof(half)) +
        common::align_up<256>(t_pad * k_pad * sizeof(half)) +
        common::align_up<256>(m_pad * t_pad * sizeof(float)) +
        common::align_up<256>(m_pad) * 2ULL + common::align_up<256>(t_pad) * 2ULL +
        common::align_up<256>(kCublasWorkspaceBytes) + strip_partials;

    std::size_t topk_large_ws = 0ULL;
    if (spec.kind == CandidateKind::TopK && spec.k > 32) {
        const std::size_t logits_bytes = common::align_up<256>(
            static_cast<std::size_t>(n) * static_cast<std::size_t>(t_strip) * 2ULL);
        topk_large_ws = logits_bytes + strip_partials +
                        v100_linear_ws_bytes(QType::BF16, QuantLayout::Contiguous, n, k, t_strip);
    }

    const std::size_t lse_fused_ws =
        (spec.kind == CandidateKind::Top1WithLse && fused_groups > 1 && n <= 2048)
            ? common::align_up<256>(static_cast<std::size_t>(t_strip) *
                                    static_cast<std::size_t>(fused_groups) * words *
                                    sizeof(std::int64_t))
            : 0ULL;

    return pkt_unpack + std::max({fused_ws, prefill_ws, topk_large_ws, lse_fused_ws});
}

void launch_v100_linear_candidates(const Tensor& x, const Weight& w, Tensor& out_keys,
                                   const CandidateSpec& spec, const Tensor* bias,
                                   WorkspaceArena& workspace, int device_id, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }

    auto* out_ptr          = static_cast<std::int64_t*>(out_keys.data);
    const auto* x_ptr      = static_cast<const __nv_bfloat16*>(x.data);
    const WeightDevView wv = make_weight_dev_view(w);
    const int out_rows     = static_cast<int>(cand_partial_words_per_group(spec));

    // For TopK with k > 32, materialize BF16 logits via the exact same linear() engine so keys
    // match the 2-pass BF16 contract bit-for-bit across arbitrary N and K.
    if (spec.kind == CandidateKind::TopK && spec.k > 32) {
        auto scope            = workspace.scope();
        const int t_strip_max = std::min(tokens, kCandStripTokens);
        const CandParams cp   = make_cand_params(w.n, bias, spec, kCandStripRows);
        auto logits_span = workspace.alloc_bytes(
            static_cast<std::size_t>(w.n) * static_cast<std::size_t>(t_strip_max) * 2ULL, 256ULL);
        std::int64_t* partials = nullptr;
        if (cp.groups > 1) {
            const std::size_t pbytes =
                static_cast<std::size_t>(t_strip_max) * static_cast<std::size_t>(cp.groups) *
                static_cast<std::size_t>(spec.k) * sizeof(std::int64_t);
            partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(pbytes, 256ULL).data);
        }
        const LinearEpilogue ep{.bias = bias, .residual = nullptr};
        for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
            const int t_cur = std::min(t_strip_max, tokens - t0);
            const std::size_t x_off = static_cast<std::size_t>(t0) * static_cast<std::size_t>(w.k) * 2ULL;
            const std::size_t x_len = static_cast<std::size_t>(t_cur) * static_cast<std::size_t>(w.k) * 2ULL;
            Tensor x_sub(
                MemorySpan{reinterpret_cast<std::byte*>(x.data) + x_off, x_len, x.memory_kind,
                           x.device_id},
                DType::BF16, {w.k, t_cur});
            Tensor logits_sub(
                logits_span.subspan(0, static_cast<std::size_t>(w.n) *
                                           static_cast<std::size_t>(t_cur) * 2ULL),
                DType::BF16, {w.n, t_cur});
            {
                auto sub = workspace.scope();
                if (!try_launch_v100_decode_linear(x_sub, w, logits_sub, ep, workspace, device_id,
                                                   stream)) {
                    launch_v100_cublas_linear(x_sub, w, logits_sub, ep, workspace, device_id,
                                              stream);
                }
            }
            const dim3 grid(static_cast<unsigned>(cp.groups), static_cast<unsigned>(t_cur));
            std::int64_t* stage1_dst =
                (cp.groups == 1) ? (out_ptr + static_cast<std::int64_t>(t0) * out_rows) : partials;
            v100_candidates_from_bf16_logits_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(logits_sub.data), cp, t_cur, stage1_dst);
            CUDA_CHECK(cudaGetLastError());
            if (cp.groups > 1) {
                v100_candidates_stage2_kernel<<<static_cast<unsigned>(t_cur), 256, 0, stream>>>(
                    cp, partials, out_ptr, t0, t_cur);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return;
    }

    const bool is_groupwise_int =
        (w.qtype == QType::Q4_G64_FP16 || w.qtype == QType::Q5_G64_FP16 ||
         w.qtype == QType::Q6_G64_FP16 || w.qtype == QType::Q8_G32_FP16);
    const bool use_fused =
        (tokens <= 16) ||
        (spec.kind == CandidateKind::Top1WithLse && is_groupwise_int && w.n <= 2048);

    if (use_fused) {
        auto scope            = workspace.scope();
        const int t_strip_max = std::min(tokens, kCandStripTokens);
        const CandParams cp   = make_cand_params(w.n, bias, spec, kCandFusedBlockRows);
        std::int64_t* partials = nullptr;
        if (cp.groups > 1) {
            const std::size_t bytes =
                static_cast<std::size_t>(t_strip_max) * static_cast<std::size_t>(cp.groups) *
                static_cast<std::size_t>(out_rows) * sizeof(std::int64_t);
            partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(bytes, 256ULL).data);
        }

        for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
            const int t_cur = std::min(t_strip_max, tokens - t0);
            const auto* x_sub = x_ptr + static_cast<std::int64_t>(t0) * w.k;
            std::int64_t* stage1_dst =
                (cp.groups == 1) ? (out_ptr + static_cast<std::int64_t>(t0) * out_rows) : partials;

            dispatch_cand_fast_mode(w.qtype, [&]<int FM>() {
                if (t_cur == 1) {
                    const dim3 grid(static_cast<unsigned>(cp.groups), 1u);
                    v100_candidates_fused_kernel<FM, 1>
                        <<<grid, 256, 0, stream>>>(x_sub, wv, cp, stage1_dst, t_cur);
                } else if (t_cur <= 2) {
                    const dim3 grid(static_cast<unsigned>(cp.groups), 1u);
                    v100_candidates_fused_kernel<FM, 2>
                        <<<grid, 256, 0, stream>>>(x_sub, wv, cp, stage1_dst, t_cur);
                } else if (t_cur <= 4) {
                    const dim3 grid(static_cast<unsigned>(cp.groups), 1u);
                    v100_candidates_fused_kernel<FM, 4>
                        <<<grid, 256, 0, stream>>>(x_sub, wv, cp, stage1_dst, t_cur);
                } else if (t_cur <= 8) {
                    const dim3 grid(static_cast<unsigned>(cp.groups), 1u);
                    v100_candidates_fused_kernel<FM, 8>
                        <<<grid, 256, 0, stream>>>(x_sub, wv, cp, stage1_dst, t_cur);
                } else {
                    const dim3 grid(static_cast<unsigned>(cp.groups),
                                    static_cast<unsigned>(common::div_up(t_cur, 8)));
                    v100_candidates_fused_kernel<FM, 8>
                        <<<grid, 256, 0, stream>>>(x_sub, wv, cp, stage1_dst, t_cur);
                }
            });
            CUDA_CHECK(cudaGetLastError());

            if (cp.groups > 1) {
                v100_candidates_stage2_kernel<<<static_cast<unsigned>(t_cur), 256, 0, stream>>>(
                    cp, partials, out_ptr, t0, t_cur);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return;
    }

    // Prefill / large-T path: N-striped + T-striped cuBLAS FP16 Tensor Core GEMM -> FP32 strip select.
    auto scope            = workspace.scope();
    const int m_strip_max = std::min(w.n, kCandStripRows);
    const int t_strip_max = std::min(tokens, kCandStripTokens);
    const int m_pad_max   = common::round_up(m_strip_max, 8);
    const int t_pad_max   = common::round_up(t_strip_max, 8);
    const int k_pad       = common::round_up(w.k, 8);
    const CandParams cp   = make_cand_params(w.n, bias, spec, m_strip_max);
    const bool apply_fp8  = (w.qtype == QType::FP8_E4M3FN_ROW_BF16);

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * k_pad * sizeof(half), 256ULL)
            .data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max) * k_pad * sizeof(half), 256ULL)
            .data);
    auto* c_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float),
                              256ULL)
            .data);
    auto* w_shift = reinterpret_cast<std::int8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* w_fb = reinterpret_cast<std::uint8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* x_shift = reinterpret_cast<std::int8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    auto* x_fb = reinterpret_cast<std::uint8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    void* cb_ws = workspace.alloc_bytes(kCublasWorkspaceBytes, 256ULL).data;

    std::int64_t* partials = nullptr;
    if (cp.groups > 1) {
        const std::size_t pbytes =
            static_cast<std::size_t>(t_strip_max) * static_cast<std::size_t>(cp.groups) *
            cand_partial_words_per_group(spec) * sizeof(std::int64_t);
        partials = reinterpret_cast<std::int64_t*>(workspace.alloc_bytes(pbytes, 256ULL).data);
    }

    for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
        const int t_cur = std::min(t_strip_max, tokens - t0);
        const int t_pad = common::round_up(t_cur, 8);
        cand_stage_x_fp16_kernel<<<static_cast<unsigned>(t_pad), 128, 0, stream>>>(
            x_ptr + static_cast<std::int64_t>(t0) * w.k, w.k, k_pad, t_cur, t_pad, x_fp16, x_shift,
            x_fb);
        CUDA_CHECK(cudaGetLastError());

        for (int group = 0; group < cp.groups; ++group) {
            const int r0    = group * m_strip_max;
            const int m_cur = std::min(m_strip_max, w.n - r0);
            const int m_pad = common::round_up(m_cur, 8);

            cand_stage_w_fp16_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
                wv, r0, m_cur, m_pad, k_pad, w_fp16, w_shift, w_fb, apply_fp8);
            CUDA_CHECK(cudaGetLastError());

            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, c_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kCublasWorkspaceBytes, device_id, stream);

            std::int64_t* stage1_dst = (cp.groups == 1) ? out_ptr : partials;
            v100_candidates_strip_select_kernel<<<static_cast<unsigned>(t_cur), 256, 0, stream>>>(
                c_f32, w_shift, w_fb, x_shift, x_fb, x_ptr, wv, cp, r0, m_cur, m_pad, group, t0,
                t_cur, apply_fp8, stage1_dst);
            CUDA_CHECK(cudaGetLastError());
        }

        if (cp.groups > 1) {
            v100_candidates_stage2_kernel<<<static_cast<unsigned>(t_cur), 256, 0, stream>>>(
                cp, partials, out_ptr, t0, t_cur);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace ninfer::ops::v100
