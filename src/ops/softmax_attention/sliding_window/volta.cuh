#pragma once

#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/softmax_attention/kernels/context_query/kernel.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
__device__ __forceinline__ void swa_mma_row_row(float (&d)[8], unsigned a0, unsigned a1,
                                                unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float swa_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float swa_max3(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
}

__device__ __forceinline__ float swa_sum3(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v + __shfl_xor_sync(0xffffffffu, v, 8);
}
#endif

template <int Tokens>
__host__ __device__ constexpr int sliding_window_volta_gqa_warps() {
    return (kContextQueryGroup * Tokens + 7) / 8;
}

template <int Tokens>
__host__ __device__ constexpr std::size_t sliding_window_volta_gqa_smem_bytes() {
    constexpr int kWarps   = sliding_window_volta_gqa_warps<Tokens>();
    constexpr int kQStride = kContextQueryHeadDim + 8;  // 136 halves
    constexpr int kKStride = kContextQueryHeadDim + 8;  // 136 halves
    constexpr int kVStride = kContextQueryHeadDim + 16; // 144 halves
    constexpr int kPStride = 32 + 8;                    // 40 halves
    return static_cast<std::size_t>(kWarps * 8 * kQStride + 32 * kKStride + 32 * kVStride +
                                    kWarps * 8 * kPStride) *
           sizeof(half);
}

// Tensor-core (mma.sync.m8n8k4) grouped-query draft sliding-window attention on Volta,
// adapted from ninfer-v100-fast 8e6a6312 to the maintained cyclic state-offset interface.
// Supports both SplitKv and DirectOutput routes, windows 2048/4096, T=1..16, and B=1..8.
template <int Tokens, bool DirectOutput>
__launch_bounds__(sliding_window_volta_gqa_warps<Tokens>() * 32, 2) __global__
    void sliding_window_attention_volta_gqa_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
        const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ positions,
        const std::int32_t* __restrict__ valid_columns,
        const std::int64_t* __restrict__ key_offsets,
        const std::int64_t* __restrict__ value_offsets, const __nv_bfloat16* __restrict__ context_k,
        const __half* __restrict__ context_v, int padded_context, int window_mask, int max_context,
        int split_capacity, float scale, float* __restrict__ partial_acc,
        float* __restrict__ partial_m, float* __restrict__ partial_l,
        __nv_bfloat16* __restrict__ out) {
    static_assert(Tokens >= 1 && Tokens <= 16);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    constexpr int D                  = kContextQueryHeadDim;
    constexpr int KeyBlock           = 32;
    constexpr int kWarps             = sliding_window_volta_gqa_warps<Tokens>();
    constexpr int kThreads           = kWarps * 32;
    constexpr int kQStride           = D + 8;
    constexpr int kKStride           = D + 8;
    constexpr int kVStride           = D + 16;
    constexpr int kPStride           = KeyBlock + 8;
    constexpr std::int64_t QElems    = static_cast<std::int64_t>(D) * kContextQueryQHeads * Tokens;
    constexpr std::int64_t KVElems   = static_cast<std::int64_t>(D) * kContextQueryKVHeads * Tokens;
    constexpr std::int64_t StatElems = static_cast<std::int64_t>(kContextQueryQHeads) * Tokens;
    constexpr float Log2E            = 1.4426950408889634074f;
    constexpr float kLn2             = 0.6931471805599453094f;
    constexpr float kNegInf          = -INFINITY;

    extern __shared__ __align__(16) unsigned char gqa_smem_raw[];
    half* q_s   = reinterpret_cast<half*>(gqa_smem_raw);
    half* k_s   = q_s + kWarps * 8 * kQStride;
    half* v_s   = k_s + KeyBlock * kKStride;
    half* p_all = v_s + KeyBlock * kVStride;

    const int kv_group = static_cast<int>(blockIdx.x);
    const int split    = static_cast<int>(blockIdx.y);
    const int batch    = static_cast<int>(blockIdx.z);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int valid    = valid_columns[batch];

    if (kv_group >= kContextQueryKVHeads || split >= split_capacity || valid < 0 ||
        valid > Tokens) {
        return;
    }

    if constexpr (DirectOutput) {
        out += QElems * batch;
        if (valid == 0) {
            constexpr int kTotalRows = kContextQueryGroup * Tokens;
            for (int r = warp * 8; r < min(warp * 8 + 8, kTotalRows); ++r) {
                const int tok = r >> 2;
                const int qh  = kv_group * kContextQueryGroup + (r & 3);
#pragma unroll
                for (int item = 0; item < 4; ++item) {
                    out[context_query_q_index(qh, lane + item * 32, tok)] =
                        __ushort_as_bfloat16(0);
                }
            }
            return;
        }
    } else {
        if (valid == 0) return;
    }

    positions += static_cast<std::int64_t>(Tokens) * batch;
    const int length = positions[0];
    if (length < 0 || length > max_context) {
        if constexpr (DirectOutput) {
            constexpr int kTotalRows = kContextQueryGroup * Tokens;
            for (int r = warp * 8; r < min(warp * 8 + 8, kTotalRows); ++r) {
                const int tok = r >> 2;
                const int qh  = kv_group * kContextQueryGroup + (r & 3);
#pragma unroll
                for (int item = 0; item < 4; ++item) {
                    out[context_query_q_index(qh, lane + item * 32, tok)] =
                        __ushort_as_bfloat16(0);
                }
            }
        }
        return;
    }

    q += QElems * batch;
    query_k += KVElems * batch;
    query_v += KVElems * batch;
    if constexpr (!DirectOutput) {
        partial_acc += QElems * split_capacity * batch;
        partial_m += StatElems * split_capacity * batch;
        partial_l += StatElems * split_capacity * batch;
    }
    context_k += key_offsets[batch] / 2;
    context_v += value_offsets[batch] / 2;

    const int window        = window_mask + 1;
    const int context_count = min(length, window_mask);
    const int context_start = length - context_count;
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits =
        DirectOutput ? 1 : (context_tiles > 0 ? min(context_tiles, split_capacity) : 1);
    if (split >= active_splits) return;

    const int tile_begin =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * split) / active_splits);
    const int tile_end =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * (split + 1)) / active_splits);
    const int key_begin   = context_start + tile_begin * KeyBlock;
    const int key_end     = min(length, context_start + tile_end * KeyBlock);
    const bool owns_query = split == active_splits - 1;
    const float scale_l2  = scale * Log2E;

    const int row0      = warp * 8;
    const int live_rows = valid * kContextQueryGroup;
    for (int rr = 0; rr < 8; ++rr) {
        const int row   = row0 + rr;
        half* dst       = q_s + (warp * 8 + rr) * kQStride;
        const int tok   = row >> 2;
        const int qh    = kv_group * kContextQueryGroup + (row & 3);
        const bool live = row < live_rows;
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int d = lane + item * 32;
            dst[d]      = live ? __float2half_rn(
                                __bfloat162float(q[context_query_q_index(qh, d, tok)]) * scale_l2)
                               : __ushort_as_half(0);
        }
    }

    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp       = (lane >> 2) & 3;
    const int b_sel    = qp * 4 + (lane & 3) + ((lane & 16) ? 16 : 0);
    const int c_sel    = qp * 4 + (((lane >> 1) & 1) << 1);
    const int c_row_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row_lo   = row0 + c_row_lo;
    const int row_hi   = row_lo + 2;
    const bool live_lo = row_lo < live_rows;
    const bool live_hi = row_hi < live_rows;
    const int pos_lo   = live_lo ? positions[row_lo >> 2] : 0;
    const int pos_hi   = live_hi ? positions[row_hi >> 2] : 0;

    half* p_s        = p_all + warp * 8 * kPStride;
    const half* qrow = q_s + (warp * 8 + r) * kQStride;
    const half* krow = k_s + b_sel * kKStride;
    const half* prow = p_s + r * kPStride;
    const half* vcol = v_s + (lane & 3) * kVStride + qp * 8 + ((lane & 16) ? 32 : 0);

    float o[4][8];
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[cb][i] = 0.0f;
    }
    float m_lo = kNegInf, m_hi = kNegInf, l_lo = 0.0f, l_hi = 0.0f;

    auto attend_tile = [&](int key_count, int key_base_pos, bool use_query_positions) {
        float s[8]  = {};
        float s2[8] = {};
#pragma unroll
        for (int kk = 0; kk < D / 8; ++kk) {
            const uint4 a = *reinterpret_cast<const uint4*>(qrow + kk * 8);
            const uint4 b = *reinterpret_cast<const uint4*>(krow + kk * 8);
            volta_qpn_mma(s, a.x, a.y, b.x, b.y);
            volta_qpn_mma(s2, a.z, a.w, b.z, b.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += s2[i];

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key_idx = c_sel + (i & 1) + ((i >> 2) << 4);
            const bool is_hi  = (i & 2) != 0;
            const bool live   = is_hi ? live_hi : live_lo;
            const int qpos    = is_hi ? pos_hi : pos_lo;
            bool allowed      = false;
            if (live && key_idx < key_count) {
                const int kpos = use_query_positions ? positions[key_idx] : (key_base_pos + key_idx);
                allowed        = abs(kpos - qpos) < window;
            }
            s[i] = allowed ? s[i] : kNegInf;
        }

        const float mx_lo    = swa_max3(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5])));
        const float mx_hi    = swa_max3(fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7])));
        const float new_lo   = fmaxf(m_lo, mx_lo);
        const float new_hi   = fmaxf(m_hi, mx_hi);
        const float alpha_lo = (m_lo == kNegInf || new_lo == kNegInf)
                                   ? (m_lo == kNegInf ? 0.0f : 1.0f)
                                   : swa_ex2(m_lo - new_lo);
        const float alpha_hi = (m_hi == kNegInf || new_hi == kNegInf)
                                   ? (m_hi == kNegInf ? 0.0f : 1.0f)
                                   : swa_ex2(m_hi - new_hi);
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o[cb][i] *= (i & 2) ? alpha_hi : alpha_lo;
        }
        m_lo = new_lo;
        m_hi = new_hi;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool is_hi = (i & 2) != 0;
            const float base = is_hi ? m_hi : m_lo;
            const float p    = (s[i] == kNegInf) ? 0.0f : swa_ex2(s[i] - base);
            s[i]             = p;
            if (is_hi)
                l_hi += p;
            else
                l_lo += p;
        }

#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = (i & 2) | c_row_lo;
            const int col = c_sel + ((i >> 2) << 4);
            *reinterpret_cast<half2*>(p_s + row * kPStride + col) =
                __floats2half2_rn(s[i], s[i + 1]);
        }
        __syncwarp();

        uint4 pa[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);
#pragma unroll
        for (int ks = 0; ks < KeyBlock / 4; ++ks) {
            const unsigned a0 = (ks & 1) ? pa[ks >> 1].z : pa[ks >> 1].x;
            const unsigned a1 = (ks & 1) ? pa[ks >> 1].w : pa[ks >> 1].y;
            const half* vrow  = vcol + ks * 4 * kVStride;
#pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                const uint4 b = *reinterpret_cast<const uint4*>(vrow + cp * 64);
                swa_mma_row_row(o[2 * cp], a0, a1, b.x, b.y);
                swa_mma_row_row(o[2 * cp + 1], a0, a1, b.z, b.w);
            }
        }
    };

    const std::int64_t kv_tile_base =
        static_cast<std::int64_t>(D) * padded_context * kv_group;
    constexpr int ChunksPerKey = D / 8;

    for (int block_key = key_begin; block_key < key_end; block_key += KeyBlock) {
        const int count = min(KeyBlock, key_end - block_key);
        for (int c = tid; c < KeyBlock * ChunksPerKey; c += kThreads) {
            const int j     = c / ChunksPerKey;
            const int piece = c % ChunksPerKey;
            uint4 kpacked   = make_uint4(0, 0, 0, 0);
            uint4 vpacked   = make_uint4(0, 0, 0, 0);
            if (j < count) {
                const int slot           = (block_key + j) & window_mask;
                const std::int64_t index = kv_tile_base + static_cast<std::int64_t>(D) * slot +
                                           piece * 8;
                const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(context_k + index));
                vpacked          = __ldg(reinterpret_cast<const uint4*>(context_v + index));
                const auto* k2   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                auto* kdst       = reinterpret_cast<half2*>(&kpacked);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __bfloat1622float2(k2[e]);
                    kdst[e]        = __floats2half2_rn(f.x, f.y);
                }
            }
            *reinterpret_cast<uint4*>(k_s + j * kKStride + piece * 8) = kpacked;
            *reinterpret_cast<uint4*>(v_s + j * kVStride + piece * 8) = vpacked;
        }
        __syncthreads();
        attend_tile(count, block_key, false);
        __syncthreads();
    }

    if (owns_query) {
        for (int c = tid; c < KeyBlock * ChunksPerKey; c += kThreads) {
            const int j     = c / ChunksPerKey;
            const int piece = c % ChunksPerKey;
            uint4 kpacked   = make_uint4(0, 0, 0, 0);
            uint4 vpacked   = make_uint4(0, 0, 0, 0);
            if (j < valid) {
                const auto index = context_query_query_kv_index(kv_group, piece * 8, j);
                const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(query_k + index));
                const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(query_v + index));
                const auto* k2   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                const auto* v2   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                auto* kdst       = reinterpret_cast<half2*>(&kpacked);
                auto* vdst       = reinterpret_cast<half2*>(&vpacked);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 kf = __bfloat1622float2(k2[e]);
                    const float2 vf = __bfloat1622float2(v2[e]);
                    kdst[e]         = __floats2half2_rn(kf.x, kf.y);
                    vdst[e]         = __floats2half2_rn(vf.x, vf.y);
                }
            }
            *reinterpret_cast<uint4*>(k_s + j * kKStride + piece * 8) = kpacked;
            *reinterpret_cast<uint4*>(v_s + j * kVStride + piece * 8) = vpacked;
        }
        __syncthreads();
        attend_tile(valid, 0, true);
        __syncthreads();
    }

    l_lo = swa_sum3(l_lo);
    l_hi = swa_sum3(l_hi);
    if constexpr (DirectOutput) {
        const float inv_lo = l_lo > 0.0f ? 1.0f / l_lo : 0.0f;
        const float inv_hi = l_hi > 0.0f ? 1.0f / l_hi : 0.0f;
        constexpr int kTotalRows = kContextQueryGroup * Tokens;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = row0 + ((i & 2) | c_row_lo);
            if (row >= kTotalRows) continue;
            const int tok    = row >> 2;
            const int qh     = kv_group * kContextQueryGroup + (row & 3);
            const bool live  = row < live_rows;
            const float invl = (i & 2) ? inv_hi : inv_lo;
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                const int col = (cb >> 1) * 64 + qp * 8 + ((i >> 2) << 5) + (cb & 1) * 4 +
                                (((lane >> 1) & 1) << 1);
                const auto idx = context_query_q_index(qh, col, tok);
                out[idx] = live ? __float2bfloat16(o[cb][i] * invl) : __ushort_as_bfloat16(0);
                out[idx + 1] =
                    live ? __float2bfloat16(o[cb][i + 1] * invl) : __ushort_as_bfloat16(0);
            }
        }
    } else {
        if ((lane & 14) == 0) {
            if (live_lo) {
                const int tok   = row_lo >> 2;
                const int qh    = kv_group * kContextQueryGroup + (row_lo & 3);
                const auto stat = context_query_stat_index<Tokens>(qh, tok, split);
                partial_m[stat] = l_lo > 0.0f ? m_lo * kLn2 : kNegInf;
                partial_l[stat] = l_lo;
            }
            if (live_hi) {
                const int tok   = row_hi >> 2;
                const int qh    = kv_group * kContextQueryGroup + (row_hi & 3);
                const auto stat = context_query_stat_index<Tokens>(qh, tok, split);
                partial_m[stat] = l_hi > 0.0f ? m_hi * kLn2 : kNegInf;
                partial_l[stat] = l_hi;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = row0 + ((i & 2) | c_row_lo);
            if (row >= live_rows) continue;
            const int tok = row >> 2;
            const int qh  = kv_group * kContextQueryGroup + (row & 3);
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                const int col = (cb >> 1) * 64 + qp * 8 + ((i >> 2) << 5) + (cb & 1) * 4 +
                                (((lane >> 1) & 1) << 1);
                *reinterpret_cast<float2*>(
                    partial_acc + context_query_partial_index<Tokens>(qh, col, tok, split)) =
                    make_float2(o[cb][i], o[cb][i + 1]);
            }
        }
    }
#endif
}

template <int Tokens>
__host__ __device__ constexpr int causal_sliding_window_volta_warps() {
    return Tokens <= 8 ? Tokens : 8;
}

template <int Tokens>
__host__ __device__ constexpr std::size_t causal_sliding_window_volta_smem_bytes() {
    constexpr int kWarps   = causal_sliding_window_volta_warps<Tokens>();
    constexpr int kQStride = kContextQueryHeadDim + 8;  // 136 halves
    constexpr int kKStride = kContextQueryHeadDim + 8;  // 136 halves
    constexpr int kVStride = kContextQueryHeadDim + 16; // 144 halves
    constexpr int kPStride = 32 + 8;                    // 40 halves (= 20 floats)
    return static_cast<std::size_t>(kWarps * 8 * kQStride + 32 * kKStride + 32 * kVStride +
                                    kWarps * 8 * kPStride) *
           sizeof(half);
}

// Native Volta HMMA.884 causal sliding-window attention (q16/kv2, Group=8, window=2048).
// Uses HMMA.884 for all context tiles (FP16 V) and exact FP32 PV on the single query tile
// to preserve full BF16 exponent range and strictly avoid touching masked future values.
template <int Tokens>
__launch_bounds__(causal_sliding_window_volta_warps<Tokens>() * 32, 2) __global__
    void causal_sliding_window_attention_volta_gqa_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
        const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ positions,
        const std::int32_t* __restrict__ valid_columns,
        const std::int64_t* __restrict__ key_offsets,
        const std::int64_t* __restrict__ value_offsets, const __nv_bfloat16* __restrict__ context_k,
        const __half* __restrict__ context_v, int padded_context, int window_mask, int max_context,
        int split_capacity, float scale, float* __restrict__ partial_acc,
        float* __restrict__ partial_m, float* __restrict__ partial_l) {
    static_assert(Tokens >= 1 && Tokens <= 16);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    constexpr int kKVHeads         = 2;
    constexpr int kGroup           = 8;
    constexpr int kQHeads          = kKVHeads * kGroup; // 16
    constexpr int D                = kContextQueryHeadDim;
    constexpr int KeyBlock         = 32;
    constexpr int kWarps           = causal_sliding_window_volta_warps<Tokens>();
    constexpr int kThreads         = kWarps * 32;
    constexpr int kRowsPerCta      = kWarps * 8;
    constexpr int kQStride         = D + 8;
    constexpr int kKStride         = D + 8;
    constexpr int kVStride         = D + 16;
    constexpr int kPStride         = KeyBlock + 8; // 40 halves = 20 floats
    constexpr std::int64_t QElems  = static_cast<std::int64_t>(D) * kQHeads * Tokens;
    constexpr std::int64_t KVElems = static_cast<std::int64_t>(D) * kKVHeads * Tokens;
    constexpr std::int64_t StatElems = static_cast<std::int64_t>(kQHeads) * Tokens;
    constexpr float Log2E          = 1.4426950408889634074f;
    constexpr float kLn2           = 0.6931471805599453094f;
    constexpr float kNegInf        = -INFINITY;

    extern __shared__ __align__(16) unsigned char gqa_smem_raw[];
    half* q_s   = reinterpret_cast<half*>(gqa_smem_raw);
    half* k_s   = q_s + kWarps * 8 * kQStride;
    half* v_s   = k_s + KeyBlock * kKStride;
    half* p_all = v_s + KeyBlock * kVStride;

    const int kv_group = static_cast<int>(blockIdx.x) % kKVHeads;
    const int q_tile   = static_cast<int>(blockIdx.x) / kKVHeads;
    const int row_base = q_tile * kRowsPerCta;
    const int split    = static_cast<int>(blockIdx.y);
    const int batch    = static_cast<int>(blockIdx.z);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int valid    = valid_columns[batch];

    if (split >= split_capacity || valid <= 0 || valid > Tokens) return;
    const int live_rows = valid * kGroup;
    if (row_base >= live_rows) return;

    positions += static_cast<std::int64_t>(Tokens) * batch;
    const int length = positions[0];
    if (length < 0 || length > max_context) return;

    const int context_count = min(length, window_mask);
    const int context_start = length - context_count;
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    if (split >= active_splits) return;

    q += QElems * batch;
    query_k += KVElems * batch;
    query_v += KVElems * batch;
    partial_acc += QElems * split_capacity * batch;
    partial_m += StatElems * split_capacity * batch;
    partial_l += StatElems * split_capacity * batch;
    if (context_count > 0) {
        context_k += key_offsets[batch] / 2;
        context_v += value_offsets[batch] / 2;
    }

    const int tile_begin =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * split) / active_splits);
    const int tile_end =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * (split + 1)) / active_splits);
    const int key_begin   = context_start + tile_begin * KeyBlock;
    const int key_end     = min(length, context_start + tile_end * KeyBlock);
    const bool owns_query = split == active_splits - 1;
    const float scale_l2  = scale * Log2E;

    const int row0 = row_base + warp * 8;
    for (int rr = 0; rr < 8; ++rr) {
        const int row   = row0 + rr;
        half* dst       = q_s + (warp * 8 + rr) * kQStride;
        const int tok   = row >> 3;
        const int qh    = kv_group * kGroup + (row & 7);
        const bool live = row < live_rows;
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int d = lane + item * 32;
            dst[d]      = live ? __float2half_rn(
                                __bfloat162float(q[context_query_q_index<kQHeads>(qh, d, tok)]) *
                                scale_l2)
                               : __ushort_as_half(0);
        }
    }

    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp       = (lane >> 2) & 3;
    const int b_sel    = qp * 4 + (lane & 3) + ((lane & 16) ? 16 : 0);
    const int c_sel    = qp * 4 + (((lane >> 1) & 1) << 1);
    const int c_row_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row_lo   = row0 + c_row_lo;
    const int row_hi   = row_lo + 2;
    const bool live_lo = row_lo < live_rows;
    const bool live_hi = row_hi < live_rows;
    const int tok_lo   = row_lo >> 3;
    const int tok_hi   = row_hi >> 3;
    const int pos_lo   = length + tok_lo;
    const int pos_hi   = length + tok_hi;

    half* p_s        = p_all + warp * 8 * kPStride;
    const half* qrow = q_s + (warp * 8 + r) * kQStride;
    const half* krow = k_s + b_sel * kKStride;
    const half* prow = p_s + r * kPStride;
    const half* vcol = v_s + (lane & 3) * kVStride + qp * 8 + ((lane & 16) ? 32 : 0);

    float o[4][8];
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) o[cb][i] = 0.0f;
    }
    float m_lo = kNegInf, m_hi = kNegInf, l_lo = 0.0f, l_hi = 0.0f;

    const std::int64_t kv_tile_base =
        static_cast<std::int64_t>(D) * padded_context * kv_group;
    constexpr int ChunksPerKey = D / 8;

    for (int block_key = key_begin; block_key < key_end; block_key += KeyBlock) {
        const int count = min(KeyBlock, key_end - block_key);
        for (int c = tid; c < KeyBlock * ChunksPerKey; c += kThreads) {
            const int j     = c / ChunksPerKey;
            const int piece = c % ChunksPerKey;
            uint4 kpacked   = make_uint4(0, 0, 0, 0);
            uint4 vpacked   = make_uint4(0, 0, 0, 0);
            if (j < count) {
                const int slot = (block_key + j) & window_mask;
                const std::int64_t index =
                    kv_tile_base + static_cast<std::int64_t>(D) * slot + piece * 8;
                const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(context_k + index));
                vpacked          = __ldg(reinterpret_cast<const uint4*>(context_v + index));
                const auto* k2   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                auto* kdst       = reinterpret_cast<half2*>(&kpacked);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __bfloat1622float2(k2[e]);
                    kdst[e]        = __floats2half2_rn(f.x, f.y);
                }
            }
            *reinterpret_cast<uint4*>(k_s + j * kKStride + piece * 8) = kpacked;
            *reinterpret_cast<uint4*>(v_s + j * kVStride + piece * 8) = vpacked;
        }
        __syncthreads();

        float s[8]  = {};
        float s2[8] = {};
#pragma unroll
        for (int kk = 0; kk < D / 8; ++kk) {
            const uint4 a = *reinterpret_cast<const uint4*>(qrow + kk * 8);
            const uint4 b = *reinterpret_cast<const uint4*>(krow + kk * 8);
            volta_qpn_mma(s, a.x, a.y, b.x, b.y);
            volta_qpn_mma(s2, a.z, a.w, b.z, b.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += s2[i];

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key_idx = c_sel + (i & 1) + ((i >> 2) << 4);
            const bool is_hi  = (i & 2) != 0;
            const bool live   = is_hi ? live_hi : live_lo;
            const int qpos    = is_hi ? pos_hi : pos_lo;
            const bool allowed =
                live && key_idx < count && (block_key + key_idx) >= (qpos - window_mask);
            s[i] = allowed ? s[i] : kNegInf;
        }

        const float mx_lo    = swa_max3(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5])));
        const float mx_hi    = swa_max3(fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7])));
        const float new_lo   = fmaxf(m_lo, mx_lo);
        const float new_hi   = fmaxf(m_hi, mx_hi);
        const float alpha_lo = (m_lo == kNegInf || new_lo == kNegInf)
                                   ? (m_lo == kNegInf ? 0.0f : 1.0f)
                                   : swa_ex2(m_lo - new_lo);
        const float alpha_hi = (m_hi == kNegInf || new_hi == kNegInf)
                                   ? (m_hi == kNegInf ? 0.0f : 1.0f)
                                   : swa_ex2(m_hi - new_hi);
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o[cb][i] *= (i & 2) ? alpha_hi : alpha_lo;
        }
        m_lo = new_lo;
        m_hi = new_hi;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool is_hi = (i & 2) != 0;
            const float base = is_hi ? m_hi : m_lo;
            const float p    = (s[i] == kNegInf) ? 0.0f : swa_ex2(s[i] - base);
            s[i]             = p;
            if (is_hi)
                l_hi += p;
            else
                l_lo += p;
        }

#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int row = (i & 2) | c_row_lo;
            const int col = c_sel + ((i >> 2) << 4);
            *reinterpret_cast<half2*>(p_s + row * kPStride + col) =
                __floats2half2_rn(s[i], s[i + 1]);
        }
        __syncwarp();

        uint4 pa[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);
#pragma unroll
        for (int ks = 0; ks < KeyBlock / 4; ++ks) {
            const unsigned a0 = (ks & 1) ? pa[ks >> 1].z : pa[ks >> 1].x;
            const unsigned a1 = (ks & 1) ? pa[ks >> 1].w : pa[ks >> 1].y;
            const half* vrow  = vcol + ks * 4 * kVStride;
#pragma unroll
            for (int cp = 0; cp < 2; ++cp) {
                const uint4 b = *reinterpret_cast<const uint4*>(vrow + cp * 64);
                swa_mma_row_row(o[2 * cp], a0, a1, b.x, b.y);
                swa_mma_row_row(o[2 * cp + 1], a0, a1, b.z, b.w);
            }
        }
        __syncthreads();
    }

    if (owns_query) {
        auto* v_bf_s = reinterpret_cast<__nv_bfloat16*>(v_s);
        for (int c = tid; c < KeyBlock * ChunksPerKey; c += kThreads) {
            const int j     = c / ChunksPerKey;
            const int piece = c % ChunksPerKey;
            uint4 kpacked   = make_uint4(0, 0, 0, 0);
            uint4 vraw      = make_uint4(0, 0, 0, 0);
            if (j < valid) {
                const auto index = context_query_query_kv_index<kKVHeads>(kv_group, piece * 8, j);
                const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(query_k + index));
                vraw             = __ldg(reinterpret_cast<const uint4*>(query_v + index));
                const auto* k2   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                auto* kdst       = reinterpret_cast<half2*>(&kpacked);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 kf = __bfloat1622float2(k2[e]);
                    kdst[e]         = __floats2half2_rn(kf.x, kf.y);
                }
            }
            *reinterpret_cast<uint4*>(k_s + j * kKStride + piece * 8)    = kpacked;
            *reinterpret_cast<uint4*>(v_bf_s + j * kVStride + piece * 8) = vraw;
        }
        __syncthreads();

        float s[8]  = {};
        float s2[8] = {};
#pragma unroll
        for (int kk = 0; kk < D / 8; ++kk) {
            const uint4 a = *reinterpret_cast<const uint4*>(qrow + kk * 8);
            const uint4 b = *reinterpret_cast<const uint4*>(krow + kk * 8);
            volta_qpn_mma(s, a.x, a.y, b.x, b.y);
            volta_qpn_mma(s2, a.z, a.w, b.z, b.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] += s2[i];

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key_idx  = c_sel + (i & 1) + ((i >> 2) << 4);
            const bool is_hi   = (i & 2) != 0;
            const bool live    = is_hi ? live_hi : live_lo;
            const int qtok     = is_hi ? tok_hi : tok_lo;
            const bool allowed = live && key_idx < valid && key_idx <= qtok;
            s[i]               = allowed ? s[i] : kNegInf;
        }

        const float mx_lo    = swa_max3(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5])));
        const float mx_hi    = swa_max3(fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7])));
        const float new_lo   = fmaxf(m_lo, mx_lo);
        const float new_hi   = fmaxf(m_hi, mx_hi);
        const float alpha_lo = (m_lo == kNegInf || new_lo == kNegInf)
                                   ? (m_lo == kNegInf ? 0.0f : 1.0f)
                                   : swa_ex2(m_lo - new_lo);
        const float alpha_hi = (m_hi == kNegInf || new_hi == kNegInf)
                                   ? (m_hi == kNegInf ? 0.0f : 1.0f)
                                   : swa_ex2(m_hi - new_hi);
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) o[cb][i] *= (i & 2) ? alpha_hi : alpha_lo;
        }
        m_lo = new_lo;
        m_hi = new_hi;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const bool is_hi = (i & 2) != 0;
            const float base = is_hi ? m_hi : m_lo;
            const float p    = (s[i] == kNegInf) ? 0.0f : swa_ex2(s[i] - base);
            s[i]             = p;
            if (is_hi)
                l_hi += p;
            else
                l_lo += p;
        }

        // Exact FP32 PV over the causal query prefix (keys 0..max_tok) using BF16 V in v_bf_s.
        constexpr int kPfStride = kPStride / 2; // 20 floats >= 16 keys
        float* pf_s             = reinterpret_cast<float*>(p_s);
        if (c_sel < 16) {
            pf_s[c_row_lo * kPfStride + c_sel]           = s[0];
            pf_s[c_row_lo * kPfStride + c_sel + 1]       = s[1];
            pf_s[(c_row_lo + 2) * kPfStride + c_sel]     = s[2];
            pf_s[(c_row_lo + 2) * kPfStride + c_sel + 1] = s[3];
        }
        __syncwarp();

        const int k_limit = min(valid, max(live_lo ? tok_lo + 1 : 0, live_hi ? tok_hi + 1 : 0));
        for (int k = 0; k < k_limit; ++k) {
            const float p_lo = (live_lo && k <= tok_lo) ? pf_s[c_row_lo * kPfStride + k] : 0.0f;
            const float p_hi =
                (live_hi && k <= tok_hi) ? pf_s[(c_row_lo + 2) * kPfStride + k] : 0.0f;
            if (p_lo == 0.0f && p_hi == 0.0f) continue;
            const auto* vk = v_bf_s + k * kVStride;
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                const int col0  = (cb >> 1) * 64 + qp * 8 + (cb & 1) * 4 + (((lane >> 1) & 1) << 1);
                const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vk + col0));
                const float2 v4 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vk + col0 + 32));
                o[cb][0] = fmaf(p_lo, v0.x, o[cb][0]);
                o[cb][1] = fmaf(p_lo, v0.y, o[cb][1]);
                o[cb][2] = fmaf(p_hi, v0.x, o[cb][2]);
                o[cb][3] = fmaf(p_hi, v0.y, o[cb][3]);
                o[cb][4] = fmaf(p_lo, v4.x, o[cb][4]);
                o[cb][5] = fmaf(p_lo, v4.y, o[cb][5]);
                o[cb][6] = fmaf(p_hi, v4.x, o[cb][6]);
                o[cb][7] = fmaf(p_hi, v4.y, o[cb][7]);
            }
        }
    }

    l_lo = swa_sum3(l_lo);
    l_hi = swa_sum3(l_hi);
    if ((lane & 14) == 0) {
        if (live_lo) {
            const int qh    = kv_group * kGroup + (row_lo & 7);
            const auto stat = context_query_stat_index<Tokens, kQHeads>(qh, tok_lo, split);
            partial_m[stat] = l_lo > 0.0f ? m_lo * kLn2 : kNegInf;
            partial_l[stat] = l_lo;
        }
        if (live_hi) {
            const int qh    = kv_group * kGroup + (row_hi & 7);
            const auto stat = context_query_stat_index<Tokens, kQHeads>(qh, tok_hi, split);
            partial_m[stat] = l_hi > 0.0f ? m_hi * kLn2 : kNegInf;
            partial_l[stat] = l_hi;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const int row = row0 + ((i & 2) | c_row_lo);
        if (row >= live_rows) continue;
        const int tok = row >> 3;
        const int qh  = kv_group * kGroup + (row & 7);
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            const int col = (cb >> 1) * 64 + qp * 8 + ((i >> 2) << 5) + (cb & 1) * 4 +
                            (((lane >> 1) & 1) << 1);
            *reinterpret_cast<float2*>(
                partial_acc + context_query_partial_index<Tokens, kQHeads>(qh, col, tok, split)) =
                make_float2(o[cb][i], o[cb][i + 1]);
        }
    }
#endif
}

} // namespace ninfer::ops::detail
