#pragma once

#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/softmax_attention/relative/attention/rtx5090/device.cuh"

#include <climits>
#include <cstdint>

namespace ninfer::ops::relative {
namespace v100_hmma {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
__device__ __forceinline__ void mma_row_col(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                            unsigned b1) {
    ninfer::ops::detail::volta_qpn_mma(d, a0, a1, b0, b1);
}

__device__ __forceinline__ void mma_row_row(float (&d)[8], unsigned a0, unsigned a1, unsigned b0,
                                            unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
                 "{%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ float row_max3(float v) {
    v = fmaxf(v, __shfl_xor_sync(kWarp, v, 2));
    v = fmaxf(v, __shfl_xor_sync(kWarp, v, 4));
    return fmaxf(v, __shfl_xor_sync(kWarp, v, 8));
}

__device__ __forceinline__ float row_sum3(float v) {
    v += __shfl_xor_sync(kWarp, v, 2);
    v += __shfl_xor_sync(kWarp, v, 4);
    return v + __shfl_xor_sync(kWarp, v, 8);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(kWarp, v, d));
    return v;
}

__device__ __forceinline__ float halfwarp_max_f32(float v) {
    const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(mask, v, d, 16));
    return v;
}

// Fast branchless E4M3FN pair -> FP16 pair (exact including subnormals & NaN).
__device__ __forceinline__ half2 fp8_pair_to_half2(unsigned lo, unsigned hi) {
    const unsigned packed = (lo & 255u) | ((hi & 255u) << 16);
    unsigned bits         = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    if ((lo & 127u) == 127u) bits |= 0x7fffu;
    if ((hi & 127u) == 127u) bits |= 0x7fff0000u;
    return __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(256.0f));
}

struct Pow2Scale {
    float scale;
    float inv;
};

__device__ __forceinline__ Pow2Scale make_pow2_scale(float max_abs) {
    if (max_abs == 0.0f) return {1.0f, 0.0f};
    if (!isfinite(max_abs)) return {1.0f, 1.0f};
    const unsigned u = __float_as_uint(max_abs);
    if (u < 0x00800000u) return {0x1p120f, 0x1p-120f};
    const int exp   = int(u >> 23) - 127;
    const int shift = min(120, max(-120, 14 - exp));
    return {__uint_as_float(unsigned(shift + 127) << 23),
            __uint_as_float(unsigned(127 - shift) << 23)};
}

constexpr int kKeyBlock = 32;
constexpr int kQStride  = kDim + 8;     // 136 halves
constexpr int kRStride  = kRelDim + 8;  // 24 halves
constexpr int kKStride  = kDim + 8;     // 136 halves
constexpr int kVStride  = kDim + 16;    // 144 halves
constexpr int kPStride  = kKeyBlock + 8; // 40 halves
constexpr int kRelRows  = kKeyBlock + 16; // 48 distances

union alignas(16) WarpScratch {
    float bias_s[8][kRelRows];
    half p_s[8 * kPStride];
};

template <int QWarps>
struct alignas(16) VoltaTileStorage {
    half q_s[QWarps * 8 * kQStride];
    half r_s[QWarps * 8 * kRStride];
    half k_s[kKeyBlock * kKStride];
    half v_s[kKeyBlock * kVStride];
    half proj_s[kRelRows * kRStride];
    float q_inv_scale[QWarps * 8];
    float r_inv_scale[QWarps * 8];
    float k_inv_scale[kKeyBlock];
    float v_scale[kKeyBlock];
    float proj_inv_scale[kRelRows];
    WarpScratch scratch[QWarps];
};

struct QRowInfo {
    std::int64_t index;
    int position;
    bool owns;
};

template <bool Ragged, int QRows, int HeadGroup>
__device__ __forceinline__ QRowInfo make_qrow(Query q, std::int64_t first, int live, int width,
                                              int first_head, int row, int limit) {
    const int token = Ragged ? (row % QRows) : (row / kGroup);
    const int head  = first_head + (Ragged ? (row / QRows) : (row % kGroup));
    const bool owns = Ragged ? (token < width && row < QRows * HeadGroup)
                             : (token < width && row < width * kGroup);
    int pos         = (token < live && (Ragged ? row < QRows * HeadGroup : row < live * kGroup))
                          ? q.positions[first + token]
                          : -1;
    if (pos < 0 || pos > limit) pos = -1;
    return {(first + token) * kHeads + head, pos, owns};
}

} // namespace v100_hmma

template <bool Fp8, bool Swa, bool Ragged, int QWarps, bool Direct, int QRows = 16,
          int HeadGroup = kGroup>
__device__ __forceinline__ void
volta_tiled_attention(Query q, CacheView cache, int sequence, std::int64_t sequence_first,
                      std::int64_t first, int live, int width, int head_index, int split,
                      int splits, Partials partials, std::size_t total_rows,
                      v100_hmma::VoltaTileStorage<QWarps>& smem) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    using namespace v100_hmma;
    constexpr int kThreads = QWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int kvhead       = HeadGroup == 1 ? head_index / kGroup : head_index;
    const int first_head   = head_index * HeadGroup;
    const int limit        = position_limit<Swa>(cache);
    const auto range       = key_range<Swa, kKeyBlock, Ragged ? QRows : 16>(
        q.positions + first, live, split, splits, limit);

    // Quadpair HMMA.884 coordinates (identical to sliding_window/volta.cuh).
    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp       = (lane >> 2) & 3;
    const int b_sel    = qp * 4 + (lane & 3) + ((lane & 16) ? 16 : 0);
    const int c_sel    = qp * 4 + (((lane >> 1) & 1) << 1);
    const int c_row_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row0     = warp * 8;
    const int row_lo   = row0 + c_row_lo;
    const int row_hi   = row_lo + 2;

    const auto qr_lo = make_qrow<Ragged, QRows, HeadGroup>(q, first, live, width, first_head,
                                                           row_lo, limit);
    const auto qr_hi = make_qrow<Ragged, QRows, HeadGroup>(q, first, live, width, first_head,
                                                           row_hi, limit);

    // Fast exit for empty split-KV blocks: skip Q/R HBM staging and barriers completely.
    if constexpr (!Direct) {
        if (range.first >= range.last) {
            if ((lane & 14) == 0) {
                if (qr_lo.owns) partials.lse[split * total_rows + qr_lo.index] = -CUDART_INF_F;
                if (qr_hi.owns) partials.lse[split * total_rows + qr_hi.index] = -CUDART_INF_F;
            }
            return;
        }
    }

    // Stage Q (128 BF16 -> FP16) and R (16 BF16 -> FP16) with per-row power-of-two scaling.
    for (int rr = 0; rr < 8; ++rr) {
        const int row = row0 + rr;
        const auto qr =
            make_qrow<Ragged, QRows, HeadGroup>(q, first, live, width, first_head, row, limit);
        half* q_dst = smem.q_s + row * kQStride;
        half* r_dst = smem.r_s + row * kRStride;
        if (qr.position >= 0) {
            const uint2 raw =
                common::load_vec<uint2>(q.q + qr.index * kDim + lane * 4);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float local_max =
                fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            const auto qs = make_pow2_scale(warp_max_f32(local_max));
            if (lane == 0) smem.q_inv_scale[row] = qs.inv;
            *reinterpret_cast<half2*>(q_dst + lane * 4) =
                __floats2half2_rn(f0.x * qs.scale, f0.y * qs.scale);
            *reinterpret_cast<half2*>(q_dst + lane * 4 + 2) =
                __floats2half2_rn(f1.x * qs.scale, f1.y * qs.scale);

            const float rv = lane < kRelDim ? bf16(q.r[qr.index * kRelDim + lane]) : 0.0f;
            const auto rs  = make_pow2_scale(warp_max_f32(fabsf(rv)));
            if (lane == 0) smem.r_inv_scale[row] = rs.inv;
            if (lane < kRelDim) r_dst[lane] = __float2half_rn(rv * rs.scale);
        } else {
            if (lane == 0) {
                smem.q_inv_scale[row] = 0.0f;
                smem.r_inv_scale[row] = 0.0f;
            }
            *reinterpret_cast<uint2*>(q_dst + lane * 4) = make_uint2(0u, 0u);
            if (lane < kRelDim) r_dst[lane] = __ushort_as_half(0);
        }
    }
    __syncthreads();

    const float q_inv_lo = smem.q_inv_scale[row_lo];
    const float q_inv_hi = smem.q_inv_scale[row_hi];
    const float r_inv_lo = smem.r_inv_scale[row_lo];
    const float r_inv_hi = smem.r_inv_scale[row_hi];

    float o[4][8]{};
    float m_lo = -CUDART_INF_F, m_hi = -CUDART_INF_F;
    float l_lo = 0.0f, l_hi = 0.0f;

    const int high          = range.high;
    const int low           = range.low;
    const int begin         = range.first;
    const int first_visible = Swa ? max(0, low - (kWindow - 1)) : 0;
    const int table         = begin < range.last ? cache_row<Swa>(cache, sequence) : -1;

    if (table >= 0 && table < cache.table_count) {
        const float scale2   = q.scale * kLog2E;
        const bool can_hmma_rel = high >= 0 && (high - low) < 16;
        int chunk_start      = 0;
        if constexpr (Swa)
            if (cache.chunk.k) chunk_start = q.positions[sequence_first];
        const CacheRows<Swa, Fp8> rows(cache, table, kvhead, sequence_first, chunk_start,
                                       !cache.chunk.k ||
                                           max(begin * kKeyBlock, first_visible) < chunk_start);

        const half* qrow = smem.q_s + (row0 + r) * kQStride;
        const half* rrow = smem.r_s + (row0 + r) * kRStride;
        const half* krow = smem.k_s + b_sel * kKStride;
        const half* prow = smem.scratch[warp].p_s + r * kPStride;
        const half* vcol = smem.v_s + (lane & 3) * kVStride + qp * 8 + ((lane & 16) ? 32 : 0);

        for (int tile = begin; tile < range.last; ++tile) {
            const int key = tile * kKeyBlock;
            if (key > high || (Swa && key + (kKeyBlock - 1) < low - (kWindow - 1))) continue;

            const int count     = min(kKeyBlock - 1, high - key) + 1;
            const auto record   = rows.record(key);
            const bool chunk    = rows.is_chunk(key);
            const bool boundary = !chunk && rows.is_chunk(key + (count - 1));
            const int stride    = chunk ? kKvHeads * CacheRows<Swa, Fp8>::Bytes
                                        : CacheRows<Swa, Fp8>::Bytes;
            const int lower     = Swa ? max(0, first_visible - key) : 0;
            const auto* k_base  = rows.codes(false, key + (boundary ? count - 1 : 0), record);
            const auto* v_base  = rows.codes(true, key + (boundary ? count - 1 : 0), record);

            // Stage K and V (32 rows x 128 elements), 1 warp per key row -> coalesced loads.
            for (int j = warp; j < kKeyBlock; j += QWarps) {
                const bool live_k = unsigned(j - lower) < unsigned(count - lower);
                half* k_dst       = smem.k_s + j * kKStride;
                half* v_dst       = smem.v_s + j * kVStride;
                if (live_k) {
                    const auto* k_src =
                        (Swa && boundary) ? rows.codes(false, key + j, record) : (k_base + j * stride);
                    const auto* v_src =
                        (Swa && boundary) ? rows.codes(true, key + j, record) : (v_base + j * stride);
                    if constexpr (Fp8) {
                        const unsigned k4 =
                            *reinterpret_cast<const unsigned*>(k_src + lane * 4);
                        const unsigned v4 =
                            *reinterpret_cast<const unsigned*>(v_src + lane * 4);
                        *reinterpret_cast<half2*>(k_dst + lane * 4) =
                            fp8_pair_to_half2(k4, k4 >> 8);
                        *reinterpret_cast<half2*>(k_dst + lane * 4 + 2) =
                            fp8_pair_to_half2(k4 >> 16, k4 >> 24);
                        *reinterpret_cast<half2*>(v_dst + lane * 4) =
                            fp8_pair_to_half2(v4, v4 >> 8);
                        *reinterpret_cast<half2*>(v_dst + lane * 4 + 2) =
                            fp8_pair_to_half2(v4 >> 16, v4 >> 24);
                        if (lane == 0) {
                            smem.k_inv_scale[j] =
                                common::ue8m0_to_float(*rows.scale(false, key + j, record));
                            smem.v_scale[j] =
                                common::ue8m0_to_float(*rows.scale(true, key + j, record));
                        }
                    } else {
                        const uint2 kr  = common::load_vec<uint2>(k_src + lane * 8);
                        const uint2 vr  = common::load_vec<uint2>(v_src + lane * 8);
                        const float2 f0 = common::bf16x2_bits_to_float2(kr.x);
                        const float2 f1 = common::bf16x2_bits_to_float2(kr.y);
                        const float lmax =
                            fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                        const auto ks = make_pow2_scale(warp_max_f32(lmax));
                        if (lane == 0) smem.k_inv_scale[j] = ks.inv;
                        *reinterpret_cast<half2*>(k_dst + lane * 4) =
                            __floats2half2_rn(f0.x * ks.scale, f0.y * ks.scale);
                        *reinterpret_cast<half2*>(k_dst + lane * 4 + 2) =
                            __floats2half2_rn(f1.x * ks.scale, f1.y * ks.scale);
                        *reinterpret_cast<uint2*>(v_dst + lane * 4) = vr;
                    }
                } else {
                    if (lane == 0) {
                        smem.k_inv_scale[j] = 0.0f;
                        if constexpr (Fp8) smem.v_scale[j] = 0.0f;
                    }
                    *reinterpret_cast<uint2*>(k_dst + lane * 4) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(v_dst + lane * 4) = make_uint2(0u, 0u);
                }
            }

            // Stage relative projection table slice [high - key .. high - key - 47] if needed.
            const bool near = (low - (key + (kKeyBlock - 1)) < kExtent) && (high >= key);
            if (can_hmma_rel && near) {
                const int origin = high - key;
                const int rl     = tid & 15;
                for (int idx = tid >> 4; idx < kRelRows; idx += (kThreads >> 4)) {
                    const int d = origin - idx;
                    if (unsigned(d) < kExtent) {
                        const float val = bf16(q.projection[d * kRelDim + rl]);
                        const auto ps   = make_pow2_scale(halfwarp_max_f32(fabsf(val)));
                        if (rl == 0) smem.proj_inv_scale[idx] = ps.inv;
                        smem.proj_s[idx * kRStride + rl] = __float2half_rn(val * ps.scale);
                    } else {
                        if (rl == 0) smem.proj_inv_scale[idx] = 0.0f;
                        smem.proj_s[idx * kRStride + rl] = __ushort_as_half(0);
                    }
                }
            }
            __syncthreads();

            // 1) Relative bias R (8x16) * Proj^T (48x16) via Volta HMMA.884 (only 8 instructions!).
            if (can_hmma_rel && near) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(rrow);
                const uint4 r1 = *reinterpret_cast<const uint4*>(rrow + 8);
                {
                    float b0[8]{};
                    const half* pr = smem.proj_s + b_sel * kRStride;
                    const uint4 p0 = *reinterpret_cast<const uint4*>(pr);
                    const uint4 p1 = *reinterpret_cast<const uint4*>(pr + 8);
                    mma_row_col(b0, r0.x, r0.y, p0.x, p0.y);
                    mma_row_col(b0, r0.z, r0.w, p0.z, p0.w);
                    mma_row_col(b0, r1.x, r1.y, p1.x, p1.y);
                    mma_row_col(b0, r1.z, r1.w, p1.z, p1.w);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int col = c_sel + (i & 1) + ((i >> 2) << 4);
                        const int rl  = (i & 2) ? (c_row_lo + 2) : c_row_lo;
                        const float s = ((i & 2) ? r_inv_hi : r_inv_lo) * smem.proj_inv_scale[col];
                        smem.scratch[warp].bias_s[rl][col] = b0[i] * s;
                    }
                }
                {
                    float b1[8]{};
                    const int p_row = min(32 + b_sel, kRelRows - 1);
                    const half* pr  = smem.proj_s + p_row * kRStride;
                    const uint4 p0  = *reinterpret_cast<const uint4*>(pr);
                    const uint4 p1  = *reinterpret_cast<const uint4*>(pr + 8);
                    mma_row_col(b1, r0.x, r0.y, p0.x, p0.y);
                    mma_row_col(b1, r0.z, r0.w, p0.z, p0.w);
                    mma_row_col(b1, r1.x, r1.y, p1.x, p1.y);
                    mma_row_col(b1, r1.z, r1.w, p1.z, p1.w);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int col = c_sel + (i & 1) + ((i >> 2) << 4);
                        if (col < 16) {
                            const int rl = (i & 2) ? (c_row_lo + 2) : c_row_lo;
                            const float s =
                                ((i & 2) ? r_inv_hi : r_inv_lo) * smem.proj_inv_scale[32 + col];
                            smem.scratch[warp].bias_s[rl][32 + col] = b1[i] * s;
                        }
                    }
                }
                __syncwarp();
            }

            // 2) Q (8x128) * K^T (32x128) via Volta HMMA.884.
            float s[8]{};
            float s2[8]{};
#pragma unroll
            for (int kk = 0; kk < kDim / 8; ++kk) {
                const uint4 a = *reinterpret_cast<const uint4*>(qrow + kk * 8);
                const uint4 b = *reinterpret_cast<const uint4*>(krow + kk * 8);
                mma_row_col(s, a.x, a.y, b.x, b.y);
                mma_row_col(s2, a.z, a.w, b.z, b.w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += s2[i];

            // 3) Scale, add relative bias, and apply causal + SWA mask.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key_idx = c_sel + (i & 1) + ((i >> 2) << 4);
                const bool is_hi  = (i & 2) != 0;
                const int qpos    = is_hi ? qr_hi.position : qr_lo.position;
                const int dist    = qpos - (key + key_idx);
                if (qpos >= 0 && dist >= 0 && (!Swa || dist < kWindow)) {
                    const float qk =
                        s[i] * ((is_hi ? q_inv_hi : q_inv_lo) * smem.k_inv_scale[key_idx]);
                    float rel = 0.0f;
                    if (near) {
                        if (can_hmma_rel) {
                            const int rl = is_hi ? (c_row_lo + 2) : c_row_lo;
                            rel          = smem.scratch[warp].bias_s[rl][(high - qpos) + key_idx];
                        } else {
                            const auto qidx = is_hi ? qr_hi.index : qr_lo.index;
                            rel             = relative_dot(q.r + qidx * kRelDim, q.projection, dist);
                        }
                    }
                    s[i] = fmaf(qk, scale2, rel * kLog2E);
                } else {
                    s[i] = -CUDART_INF_F;
                }
            }
            // Ensure all lanes finish reading bias_s before reusing scratch union for p_s.
            if (can_hmma_rel && near) __syncwarp();

            // 4) Online softmax update.
            const float mx_lo    = row_max3(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5])));
            const float mx_hi    = row_max3(fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7])));
            float new_lo         = fmaxf(m_lo, mx_lo);
            float new_hi         = fmaxf(m_hi, mx_hi);
            if constexpr (!Fp8) {
                const float total_lo = row_sum3(l_lo);
                const float total_hi = row_sum3(l_hi);
                const auto boost_ref = [](float maximum, float tile_max, float total) {
                    if (tile_max < maximum - 10.0f && tile_max != -CUDART_INF_F) {
                        const int exponent = int(__float_as_uint(total) >> 23) - 127;
                        const float shift  = float(min(40, max(0, 80 - exponent)));
                        return fmaxf(tile_max, maximum - shift);
                    }
                    return maximum;
                };
                new_lo = boost_ref(new_lo, mx_lo, total_lo);
                new_hi = boost_ref(new_hi, mx_hi, total_hi);
            }
            const float safe_lo  = new_lo == -CUDART_INF_F ? 0.0f : new_lo;
            const float safe_hi  = new_hi == -CUDART_INF_F ? 0.0f : new_hi;
            const float alpha_lo = (m_lo == -CUDART_INF_F) ? 0.0f : common::exp2_approx(m_lo - safe_lo);
            const float alpha_hi = (m_hi == -CUDART_INF_F) ? 0.0f : common::exp2_approx(m_hi - safe_hi);
            l_lo *= alpha_lo;
            l_hi *= alpha_hi;
            if (__any_sync(kWarp, alpha_lo != 1.0f || alpha_hi != 1.0f)) {
#pragma unroll
                for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[cb][i] *= (i & 2) ? alpha_hi : alpha_lo;
                }
            }
            m_lo = new_lo;
            m_hi = new_hi;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool is_hi = (i & 2) != 0;
                const float base = is_hi ? safe_hi : safe_lo;
                const float prob = (s[i] == -CUDART_INF_F) ? 0.0f : common::exp2_approx(s[i] - base);
                s[i]             = prob;
                if (is_hi)
                    l_hi += prob;
                else
                    l_lo += prob;
            }

            // 5) P (8x32) * V (32x128) via Volta HMMA.884 (row.row).
            if constexpr (Fp8) {
                float pv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key_idx = c_sel + (i & 1) + ((i >> 2) << 4);
                    pv[i]             = s[i] * smem.v_scale[key_idx];
                }
                const float pv_max_lo =
                    row_max3(fmaxf(fmaxf(fabsf(pv[0]), fabsf(pv[1])), fmaxf(fabsf(pv[4]), fabsf(pv[5]))));
                const float pv_max_hi =
                    row_max3(fmaxf(fmaxf(fabsf(pv[2]), fabsf(pv[3])), fmaxf(fabsf(pv[6]), fabsf(pv[7]))));
                const auto pns_lo = make_pow2_scale(pv_max_lo);
                const auto pns_hi = make_pow2_scale(pv_max_hi);

#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const int row   = (i & 2) | c_row_lo;
                    const int col   = c_sel + ((i >> 2) << 4);
                    const float psc = (i & 2) ? pns_hi.scale : pns_lo.scale;
                    *reinterpret_cast<half2*>(smem.scratch[warp].p_s + row * kPStride + col) =
                        __floats2half2_rn(pv[i] * psc, pv[i + 1] * psc);
                }
                __syncwarp();

                uint4 pa[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);
#pragma unroll
                for (int cp = 0; cp < 2; ++cp) {
                    float ot0[8]{};
                    float ot1[8]{};
#pragma unroll
                    for (int ks = 0; ks < kKeyBlock / 4; ++ks) {
                        const unsigned a0 = (ks & 1) ? pa[ks >> 1].z : pa[ks >> 1].x;
                        const unsigned a1 = (ks & 1) ? pa[ks >> 1].w : pa[ks >> 1].y;
                        const half* vrow  = vcol + ks * 4 * kVStride + cp * 64;
                        const uint4 b     = *reinterpret_cast<const uint4*>(vrow);
                        mma_row_row(ot0, a0, a1, b.x, b.y);
                        mma_row_row(ot1, a0, a1, b.z, b.w);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float invp = (i & 2) ? pns_hi.inv : pns_lo.inv;
                        o[2 * cp][i]     = fmaf(ot0[i], invp, o[2 * cp][i]);
                        o[2 * cp + 1][i] = fmaf(ot1[i], invp, o[2 * cp + 1][i]);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const int row = (i & 2) | c_row_lo;
                    const int col = c_sel + ((i >> 2) << 4);
                    *reinterpret_cast<half2*>(smem.scratch[warp].p_s + row * kPStride + col) =
                        __floats2half2_rn(s[i], s[i + 1]);
                }
                __syncwarp();

                uint4 pa[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) pa[j] = *reinterpret_cast<const uint4*>(prow + j * 8);
#pragma unroll
                for (int ks = 0; ks < kKeyBlock / 4; ++ks) {
                    const unsigned a0 = (ks & 1) ? pa[ks >> 1].z : pa[ks >> 1].x;
                    const unsigned a1 = (ks & 1) ? pa[ks >> 1].w : pa[ks >> 1].y;
                    const half* vrow  = vcol + ks * 4 * kVStride;
#pragma unroll
                    for (int cp = 0; cp < 2; ++cp) {
                        const uint4 b = *reinterpret_cast<const uint4*>(vrow + cp * 64);
                        mma_row_row(o[2 * cp], a0, a1, b.x, b.y);
                        mma_row_row(o[2 * cp + 1], a0, a1, b.z, b.w);
                    }
                }
            }
            __syncthreads();
        }
    }

    // 6) Final reduction and output / split-KV partial store.
    l_lo             = row_sum3(l_lo);
    l_hi             = row_sum3(l_hi);
    const bool vis_lo = qr_lo.position >= 0 && l_lo > 0.0f;
    const bool vis_hi = qr_hi.position >= 0 && l_hi > 0.0f;
    const float lse_lo = vis_lo ? (m_lo + __log2f(l_lo)) : -CUDART_INF_F;
    const float lse_hi = vis_hi ? (m_hi + __log2f(l_hi)) : -CUDART_INF_F;
    const float inv_lo = vis_lo ? __frcp_rn(l_lo) : 0.0f;
    const float inv_hi = vis_hi ? __frcp_rn(l_hi) : 0.0f;

    if constexpr (Direct) {
        const float fac_lo = vis_lo ? sink_factor(q, qr_lo.index, lse_lo) : 0.0f;
        const float fac_hi = vis_hi ? sink_factor(q, qr_hi.index, lse_hi) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const bool is_hi = (i & 2) != 0;
            const auto& qr   = is_hi ? qr_hi : qr_lo;
            if (!qr.owns) continue;
            const bool vis   = is_hi ? vis_hi : vis_lo;
            const float inv  = is_hi ? inv_hi : inv_lo;
            const float fac  = is_hi ? fac_hi : fac_lo;
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                const int col = (cb >> 1) * 64 + qp * 8 + ((i >> 2) << 5) + (cb & 1) * 4 +
                                (((lane >> 1) & 1) << 1);
                const unsigned short v0 = vis ? gated(q, qr.index, col, o[cb][i] * inv, fac) : 0u;
                const unsigned short v1 =
                    vis ? gated(q, qr.index, col + 1, o[cb][i + 1] * inv, fac) : 0u;
                common::store_vec(q.out + qr.index * kDim + col,
                                  unsigned(v0) | (unsigned(v1) << 16));
            }
        }
    } else {
        if ((lane & 14) == 0) {
            if (qr_lo.owns) partials.lse[split * total_rows + qr_lo.index] = lse_lo;
            if (qr_hi.owns) partials.lse[split * total_rows + qr_hi.index] = lse_hi;
        }
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const bool is_hi = (i & 2) != 0;
            const auto& qr   = is_hi ? qr_hi : qr_lo;
            const bool vis   = is_hi ? vis_hi : vis_lo;
            if (!qr.owns || !vis) continue;
            const float inv = is_hi ? inv_hi : inv_lo;
            const auto rec  = split * total_rows + qr.index;
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                const int col = (cb >> 1) * 64 + qp * 8 + ((i >> 2) << 5) + (cb & 1) * 4 +
                                (((lane >> 1) & 1) << 1);
                common::store_vec(partials.values + rec * kDim + col,
                                  make_float2(o[cb][i] * inv, o[cb][i + 1] * inv));
            }
        }
    }
#endif
}

// ---------- High-Occupancy 12-Warp 96x64 Volta Tensor Core Ragged Prefill Kernel ----------
// 12 warps (384 threads, 1 block/SM = 12 warps/SM in 96 KiB dynamic SMEM, STACK:0 LOCAL:0):
//   - Rows=32 tokens x Heads=3 (kGroup) = 96 Q rows (8 Q rows/warp -> half the regs, zero spills!)
//   - Bc=64 K/V rows (1 exact FP8 page, 2 N-tiles of 32), K & V overlayed in 16 KiB XOR-swizzled SMEM
//   - Register-prefetched K/V overlapped with HMMA.884, register-shuffled P (zero p_s SMEM)
//   - Dedicated bias_s[12][8][64] (24 KiB) -> only 3 __syncthreads() per 64-key tile even for SWA!
namespace v100_prefill {

constexpr int kWarps      = 12;
constexpr int kThreads    = kWarps * 32; // 384
constexpr int kQRows      = 32;
constexpr int kTotalQRows = kQRows * kGroup; // 96
constexpr int kBc         = 64;
constexpr int kRelRows64  = kBc + kQRows; // 96 distances

struct alignas(16) Storage96x64 {
    half q_s[kTotalQRows * kDim];       // 24,576 B (XOR-swizzled)
    half kv_s[kBc * kDim];              // 16,384 B (XOR-swizzled K/V overlay)
    half r_s[kTotalQRows * kRelDim];    //  3,072 B
    half proj_s[kRelRows64 * kRelDim];  //  3,072 B
    float bias_s[kWarps][8][64];        // 24,576 B (dedicated per-warp relative bias scratch)
    float q_inv_scale[kTotalQRows];     //    384 B
    float r_inv_scale[kTotalQRows];     //    384 B
    float k_inv_scale[kBc];             //    256 B
    float v_scale[kBc];                 //    256 B
    float proj_inv_scale[kRelRows64];   //    384 B
};
static_assert(sizeof(Storage96x64) == 73344 && sizeof(Storage96x64) <= 96 * 1024);

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint4 lds128(std::uint32_t addr) {
    uint4 r;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "r"(addr));
    return r;
}

__device__ __forceinline__ uint2 lds64(std::uint32_t addr) {
    uint2 r;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr));
    return r;
}

__device__ __forceinline__ void sts128(std::uint32_t addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ int swiz_k8(int r, int col8) {
    return col8 ^ ((r & 3) | ((r >> 1) & 4));
}

__device__ __forceinline__ float oct_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(kWarp, v, 4, 8));
    v = fmaxf(v, __shfl_xor_sync(kWarp, v, 2, 8));
    return fmaxf(v, __shfl_xor_sync(kWarp, v, 1, 8));
}

} // namespace v100_prefill

template <bool Fp8, bool Swa>
__device__ __forceinline__ void
volta_prefill_relative_96x64(Query q, CacheView cache, int sequence, std::int64_t sequence_first,
                             std::int64_t first, int live, int width, int kvhead,
                             v100_prefill::Storage96x64& smem) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    using namespace v100_hmma;
    using namespace v100_prefill;

    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int first_head = kvhead * kGroup;
    const int limit      = position_limit<Swa>(cache);
    const auto range     = key_range<Swa, kBc, kQRows>(q.positions + first, live, 0, 1, limit);

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int row0     = warp * 8;

    const auto qr_a =
        make_qrow<true, kQRows, kGroup>(q, first, live, width, first_head, row0 + lane_row, limit);
    const auto qr_b = make_qrow<true, kQRows, kGroup>(q, first, live, width, first_head,
                                                      row0 + lane_row + 2, limit);

    // Stage 8 Q rows per warp into XOR-swizzled FP16 SMEM + 8 R rows into r_s.
    for (int rr = 0; rr < 8; ++rr) {
        const int row   = row0 + rr;
        const auto qr   = make_qrow<true, kQRows, kGroup>(q, first, live, width, first_head, row, limit);
        half* q_dst     = smem.q_s + row * kDim;
        half* r_dst     = smem.r_s + row * kRelDim;
        const int col8  = swiz_k8(rr, lane >> 1);
        const int h_off = (lane & 1) * 4;
        if (qr.position >= 0) {
            const uint2 raw = common::load_vec<uint2>(q.q + qr.index * kDim + lane * 4);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float lmax =
                fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            const auto qs = make_pow2_scale(warp_max_f32(lmax));
            if (lane == 0) smem.q_inv_scale[row] = qs.inv;
            *reinterpret_cast<half2*>(q_dst + col8 * 8 + h_off) =
                __floats2half2_rn(f0.x * qs.scale, f0.y * qs.scale);
            *reinterpret_cast<half2*>(q_dst + col8 * 8 + h_off + 2) =
                __floats2half2_rn(f1.x * qs.scale, f1.y * qs.scale);

            const float rv = lane < kRelDim ? bf16(q.r[qr.index * kRelDim + lane]) : 0.0f;
            const auto rs  = make_pow2_scale(warp_max_f32(fabsf(rv)));
            if (lane == 0) smem.r_inv_scale[row] = rs.inv;
            if (lane < kRelDim) r_dst[lane] = __float2half_rn(rv * rs.scale);
        } else {
            if (lane == 0) {
                smem.q_inv_scale[row] = 0.0f;
                smem.r_inv_scale[row] = 0.0f;
            }
            *reinterpret_cast<uint2*>(q_dst + col8 * 8 + h_off) = make_uint2(0u, 0u);
            if (lane < kRelDim) r_dst[lane] = __ushort_as_half(0);
        }
    }
    __syncthreads();

    const float q_inv_a = smem.q_inv_scale[row0 + lane_row];
    const float q_inv_b = smem.q_inv_scale[row0 + lane_row + 2];
    const float r_inv_a = smem.r_inv_scale[row0 + lane_row];
    const float r_inv_b = smem.r_inv_scale[row0 + lane_row + 2];

    float acc[4][8]{};
    float m_a = -CUDART_INF_F, m_b = -CUDART_INF_F;
    float l_a = 0.0f, l_b = 0.0f;

    const int high          = range.high;
    const int low           = range.low;
    const int begin         = range.first;
    const int first_visible = Swa ? max(0, low - (kWindow - 1)) : 0;
    const int table         = begin < range.last ? cache_row<Swa>(cache, sequence) : -1;

    if (table >= 0 && table < cache.table_count) {
        const float scale2      = q.scale * kLog2E;
        const bool can_hmma_rel = high >= 0 && (high - low) < kQRows;
        int chunk_start         = 0;
        if constexpr (Swa)
            if (cache.chunk.k) chunk_start = q.positions[sequence_first];
        const CacheRows<Swa, Fp8> rows(cache, table, kvhead, sequence_first, chunk_start,
                                       !cache.chunk.k ||
                                           max(begin * kBc, first_visible) < chunk_start);

        const std::uint32_t qs_base  = smem_u32(smem.q_s);
        const std::uint32_t ks_base  = smem_u32(smem.kv_s);
        const std::uint32_t qr0_base = qs_base + (row0 + a_row) * kDim * 2;
        const std::uint32_t q_swiz_xor =
            static_cast<std::uint32_t>((a_row & 3) | ((a_row >> 1) & 4)) * 16u;
        const int k_local           = qp * 8 + a_row;
        const std::uint32_t k0_base = ks_base + k_local * kDim * 2;
        const std::uint32_t k_swiz_xor =
            static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16u;

        const int v_sub               = (2 * qp + h) ^ (t & 1);
        const int v_flip              = (t & 2) ? 8 : 0;
        const std::uint32_t v_base_ev = ks_base + (t * kDim + (v_sub + v_flip) * 4) * 2;
        const std::uint32_t v_base_od = ks_base + (t * kDim + (v_sub + (8 - v_flip)) * 4) * 2;

        // Cooperative 12-warp loader: 8 lanes/row x 48 rows/pass x 2 passes = 64 rows (warp-uniform!).
        const int load_r = tid >> 3; // 0..47 (4 rows per warp)
        const int load_c = tid & 7;  // 0..7

        struct TileMeta {
            int key, count, lower, stride;
            bool boundary;
            std::int64_t record;
            const unsigned char* k_base;
            const unsigned char* v_base;
        };

        const auto make_meta = [&](int tile_idx) -> TileMeta {
            const int key      = tile_idx * kBc;
            const int count    = min(kBc - 1, high - key) + 1;
            const auto record  = rows.record(key);
            const bool chunk   = rows.is_chunk(key);
            const bool bound   = !chunk && rows.is_chunk(key + (count - 1));
            const int stride   = chunk ? kKvHeads * CacheRows<Swa, Fp8>::Bytes
                                       : CacheRows<Swa, Fp8>::Bytes;
            const int lower    = Swa ? max(0, first_visible - key) : 0;
            const auto* k_base = rows.codes(false, key + (bound ? count - 1 : 0), record);
            const auto* v_base = rows.codes(true, key + (bound ? count - 1 : 0), record);
            return {key, count, lower, stride, bound, record, k_base, v_base};
        };

        uint4 buf_lo[2], buf_hi[2];
        unsigned char sc_buf[2];

        const auto prefetch_kv = [&](const TileMeta& tm, bool is_v) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int j = p * 48 + load_r;
                if (j < kBc) {
                    const bool live_k = unsigned(j - tm.lower) < unsigned(tm.count - tm.lower);
                    if (live_k) {
                        const auto* src =
                            (Swa && tm.boundary)
                                ? rows.codes(is_v, tm.key + j, tm.record)
                                : ((is_v ? tm.v_base : tm.k_base) + j * tm.stride);
                        if constexpr (Fp8) {
                            buf_lo[p] =
                                __ldg(reinterpret_cast<const uint4*>(src + load_c * 16));
                            if (load_c == 0)
                                sc_buf[p] = *rows.scale(is_v, tm.key + j, tm.record);
                        } else {
                            buf_lo[p] =
                                __ldg(reinterpret_cast<const uint4*>(src + load_c * 16));
                            buf_hi[p] =
                                __ldg(reinterpret_cast<const uint4*>(src + 128 + load_c * 16));
                        }
                    } else {
                        buf_lo[p] = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (!Fp8) buf_hi[p] = make_uint4(0u, 0u, 0u, 0u);
                        sc_buf[p] = 0u;
                    }
                }
            }
        };

        const auto store_k_smem = [&](const TileMeta& tm) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int j = p * 48 + load_r;
                if (j >= kBc) continue; // Warp-uniform: 48 and 64 are multiples of 4 rows/warp.
                const bool live_k      = unsigned(j - tm.lower) < unsigned(tm.count - tm.lower);
                const std::uint32_t ra = ks_base + j * kDim * 2;
                const std::uint32_t sw =
                    static_cast<std::uint32_t>((j & 3) | ((j >> 1) & 4)) * 16u;
                if constexpr (Fp8) {
                    if (load_c == 0)
                        smem.k_inv_scale[j] = live_k ? common::ue8m0_to_float(sc_buf[p]) : 0.0f;
                    __align__(16) half2 h0[4], h1[4];
                    const uint4 v = buf_lo[p];
                    h0[0]         = fp8_pair_to_half2(v.x, v.x >> 8);
                    h0[1]         = fp8_pair_to_half2(v.x >> 16, v.x >> 24);
                    h0[2]         = fp8_pair_to_half2(v.y, v.y >> 8);
                    h0[3]         = fp8_pair_to_half2(v.y >> 16, v.y >> 24);
                    h1[0]         = fp8_pair_to_half2(v.z, v.z >> 8);
                    h1[1]         = fp8_pair_to_half2(v.z >> 16, v.z >> 24);
                    h1[2]         = fp8_pair_to_half2(v.w, v.w >> 8);
                    h1[3]         = fp8_pair_to_half2(v.w >> 16, v.w >> 24);
                    const std::uint32_t c0 = static_cast<std::uint32_t>(load_c * 2) * 16u;
                    const std::uint32_t c1 = static_cast<std::uint32_t>(load_c * 2 + 1) * 16u;
                    sts128(ra + (c0 ^ sw), *reinterpret_cast<const uint4*>(h0));
                    sts128(ra + (c1 ^ sw), *reinterpret_cast<const uint4*>(h1));
                } else {
                    const unsigned w[8]{buf_lo[p].x, buf_lo[p].y, buf_lo[p].z, buf_lo[p].w,
                                        buf_hi[p].x, buf_hi[p].y, buf_hi[p].z, buf_hi[p].w};
                    float2 f[8];
                    float lmax = 0.0f;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        f[q] = common::bf16x2_bits_to_float2(w[q]);
                        lmax = fmaxf(lmax, fmaxf(fabsf(f[q].x), fabsf(f[q].y)));
                    }
                    // Unconditional warp-wide shuffle across all 32 lanes (zero divergence!).
                    const float rmax = oct_max_f32(live_k ? lmax : 0.0f);
                    const auto ks    = live_k ? make_pow2_scale(rmax) : Pow2Scale{0.0f, 0.0f};
                    if (load_c == 0) smem.k_inv_scale[j] = ks.inv;
                    __align__(16) half2 h0[4], h1[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        h0[q] = __floats2half2_rn(f[q].x * ks.scale, f[q].y * ks.scale);
                        h1[q] = __floats2half2_rn(f[q + 4].x * ks.scale, f[q + 4].y * ks.scale);
                    }
                    const std::uint32_t c0 = static_cast<std::uint32_t>(load_c) * 16u;
                    const std::uint32_t c1 = static_cast<std::uint32_t>(load_c + 8) * 16u;
                    sts128(ra + (c0 ^ sw), *reinterpret_cast<const uint4*>(h0));
                    sts128(ra + (c1 ^ sw), *reinterpret_cast<const uint4*>(h1));
                }
            }
        };

        const auto store_v_smem = [&](const TileMeta& tm) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int j = p * 48 + load_r;
                if (j >= kBc) continue;
                const bool live_k      = unsigned(j - tm.lower) < unsigned(tm.count - tm.lower);
                const std::uint32_t ra = ks_base + j * kDim * 2;
                const std::uint32_t sw = (j & 2) ? 64u : 0u;
                const bool odd_r       = (j & 1) != 0;
                if constexpr (Fp8) {
                    if (load_c == 0)
                        smem.v_scale[j] = live_k ? common::ue8m0_to_float(sc_buf[p]) : 0.0f;
                    __align__(16) half2 h0[4], h1[4];
                    const uint4 v = buf_lo[p];
                    h0[0]         = fp8_pair_to_half2(v.x, v.x >> 8);
                    h0[1]         = fp8_pair_to_half2(v.x >> 16, v.x >> 24);
                    h0[2]         = fp8_pair_to_half2(v.y, v.y >> 8);
                    h0[3]         = fp8_pair_to_half2(v.y >> 16, v.y >> 24);
                    h1[0]         = fp8_pair_to_half2(v.z, v.z >> 8);
                    h1[1]         = fp8_pair_to_half2(v.z >> 16, v.z >> 24);
                    h1[2]         = fp8_pair_to_half2(v.w, v.w >> 8);
                    h1[3]         = fp8_pair_to_half2(v.w >> 16, v.w >> 24);
                    const uint4 u0 = *reinterpret_cast<const uint4*>(h0);
                    const uint4 u1 = *reinterpret_cast<const uint4*>(h1);
                    const std::uint32_t c0 = static_cast<std::uint32_t>(load_c * 2) * 16u;
                    const std::uint32_t c1 = static_cast<std::uint32_t>(load_c * 2 + 1) * 16u;
                    sts128(ra + (c0 ^ sw), odd_r ? make_uint4(u0.z, u0.w, u0.x, u0.y) : u0);
                    sts128(ra + (c1 ^ sw), odd_r ? make_uint4(u1.z, u1.w, u1.x, u1.y) : u1);
                } else {
                    const uint4 u0         = buf_lo[p];
                    const uint4 u1         = buf_hi[p];
                    const std::uint32_t c0 = static_cast<std::uint32_t>(load_c) * 16u;
                    const std::uint32_t c1 = static_cast<std::uint32_t>(load_c + 8) * 16u;
                    sts128(ra + (c0 ^ sw), odd_r ? make_uint4(u0.z, u0.w, u0.x, u0.y) : u0);
                    sts128(ra + (c1 ^ sw), odd_r ? make_uint4(u1.z, u1.w, u1.x, u1.y) : u1);
                }
            }
        };

        // Prefetch first tile's K.
        TileMeta cur_meta = make_meta(begin);
        prefetch_kv(cur_meta, false);

        for (int tile = begin; tile < range.last; ++tile) {
            const TileMeta tm = cur_meta;
            store_k_smem(tm);

            const bool near = (low - (tm.key + (kBc - 1)) < kExtent) && (high >= tm.key);
            if (can_hmma_rel && near) {
                const int origin = high - tm.key;
                const int rl     = tid & 15;
                for (int idx = tid >> 4; idx < kRelRows64; idx += (kThreads >> 4)) {
                    const int d = origin - idx;
                    if (unsigned(d) < kExtent) {
                        const float val = bf16(q.projection[d * kRelDim + rl]);
                        const auto ps   = make_pow2_scale(halfwarp_max_f32(fabsf(val)));
                        if (rl == 0) smem.proj_inv_scale[idx] = ps.inv;
                        smem.proj_s[idx * kRelDim + rl] = __float2half_rn(val * ps.scale);
                    } else {
                        if (rl == 0) smem.proj_inv_scale[idx] = 0.0f;
                        smem.proj_s[idx * kRelDim + rl] = __ushort_as_half(0);
                    }
                }
            }
            __syncthreads();

            // Overlap V prefetch from HBM with QK^T + relative bias!
            prefetch_kv(tm, true);

            // 1) Q (8x128) * K^T (64x128) via Volta HMMA.884 (1 M-tile x 2 N-tiles).
            float s[2][8]{};
#pragma unroll 2
            for (int sub = 0; sub < 8; ++sub) {
                const std::uint32_t q_off = (static_cast<std::uint32_t>(sub) * 16u) ^ q_swiz_xor;
                const std::uint32_t k_off = (static_cast<std::uint32_t>(sub) * 16u) ^ k_swiz_xor;
                const std::uint32_t qa    = qr0_base + q_off;
                const std::uint32_t ka0   = k0_base + k_off;
                const std::uint32_t ka1   = k0_base + 32 * kDim * 2 + k_off;
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const std::uint32_t d = static_cast<std::uint32_t>(b) * 128u;
                    const uint4 q0        = lds128(qa + d);
                    const uint4 k0v       = lds128(ka0 + d);
                    const uint4 k1v       = lds128(ka1 + d);
                    mma_row_col(s[0], q0.x, q0.y, k0v.x, k0v.y);
                    mma_row_col(s[1], q0.x, q0.y, k1v.x, k1v.y);
                    mma_row_col(s[0], q0.z, q0.w, k0v.z, k0v.w);
                    mma_row_col(s[1], q0.z, q0.w, k1v.z, k1v.w);
                }
            }

            // 2) Apply Q/K scales, relative bias (dedicated bias_s -> overlaps with V fetch!), mask.
            if (can_hmma_rel && near) {
                const half* rrow = smem.r_s + (row0 + a_row) * kRelDim;
                const uint4 r0   = *reinterpret_cast<const uint4*>(rrow);
                const uint4 r1   = *reinterpret_cast<const uint4*>(rrow + 8);
                const auto run_proj_tile = [&](int p_base, int dst_off) {
                    float b_acc[8]{};
                    const half* pr = smem.proj_s + (p_base + k_local) * kRelDim;
                    const uint4 p0 = *reinterpret_cast<const uint4*>(pr);
                    const uint4 p1 = *reinterpret_cast<const uint4*>(pr + 8);
                    mma_row_col(b_acc, r0.x, r0.y, p0.x, p0.y);
                    mma_row_col(b_acc, r0.z, r0.w, p0.z, p0.w);
                    mma_row_col(b_acc, r1.x, r1.y, p1.x, p1.y);
                    mma_row_col(b_acc, r1.z, r1.w, p1.z, p1.w);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int col  = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const int rl   = (i & 2) ? (lane_row + 2) : lane_row;
                        const float sc = ((i & 2) ? r_inv_b : r_inv_a) *
                                         smem.proj_inv_scale[p_base + col];
                        smem.bias_s[warp][rl][dst_off + col] = b_acc[i] * sc;
                    }
                };
                run_proj_tile(0, 0);
                run_proj_tile(32, 32);
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key_idx = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const bool is_hi  = (i & 2) != 0;
                    const int qpos    = is_hi ? qr_b.position : qr_a.position;
                    const int dist    = qpos - (tm.key + key_idx);
                    if (qpos >= 0 && dist >= 0 && (!Swa || dist < kWindow)) {
                        const float qk =
                            s[0][i] * ((is_hi ? q_inv_b : q_inv_a) * smem.k_inv_scale[key_idx]);
                        const int rl   = is_hi ? (lane_row + 2) : lane_row;
                        const float rv = smem.bias_s[warp][rl][(high - qpos) + key_idx];
                        s[0][i]        = fmaf(qk, scale2, rv * kLog2E);
                    } else {
                        s[0][i] = -CUDART_INF_F;
                    }
                }
                __syncwarp();
                run_proj_tile(64, 0);
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key_idx = 32 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const bool is_hi  = (i & 2) != 0;
                    const int qpos    = is_hi ? qr_b.position : qr_a.position;
                    const int dist    = qpos - (tm.key + key_idx);
                    if (qpos >= 0 && dist >= 0 && (!Swa || dist < kWindow)) {
                        const float qk =
                            s[1][i] * ((is_hi ? q_inv_b : q_inv_a) * smem.k_inv_scale[key_idx]);
                        const int rl   = is_hi ? (lane_row + 2) : lane_row;
                        const int idx  = ((high - qpos) + key_idx) & 63;
                        const float rv = smem.bias_s[warp][rl][idx];
                        s[1][i]        = fmaf(qk, scale2, rv * kLog2E);
                    } else {
                        s[1][i] = -CUDART_INF_F;
                    }
                }
            } else {
#pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int key_idx = pi * 32 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const bool is_hi  = (i & 2) != 0;
                        const int qpos    = is_hi ? qr_b.position : qr_a.position;
                        const int dist    = qpos - (tm.key + key_idx);
                        if (qpos >= 0 && dist >= 0 && (!Swa || dist < kWindow)) {
                            const float qk =
                                s[pi][i] * ((is_hi ? q_inv_b : q_inv_a) * smem.k_inv_scale[key_idx]);
                            float rv = 0.0f;
                            if (near) {
                                const auto qidx = is_hi ? qr_b.index : qr_a.index;
                                rv = relative_dot(q.r + qidx * kRelDim, q.projection, dist);
                            }
                            s[pi][i] = fmaf(qk, scale2, rv * kLog2E);
                        } else {
                            s[pi][i] = -CUDART_INF_F;
                        }
                    }
                }
            }

            // Ensure all warps finished reading K from kv_s, store V, sync, then prefetch next K!
            __syncthreads();
            store_v_smem(tm);
            __syncthreads();
            if (tile + 1 < range.last) {
                cur_meta = make_meta(tile + 1);
                prefetch_kv(cur_meta, false);
            }

            // 3) Online softmax + pack P into registers p_reg[2][4] (zero p_s SMEM!).
            unsigned p_reg[2][4];
            Pow2Scale pns_a{1.0f, 1.0f}, pns_b{1.0f, 1.0f};
            float mx_a = -CUDART_INF_F, mx_b = -CUDART_INF_F;
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
                mx_a = fmaxf(mx_a, fmaxf(fmaxf(s[pi][0], s[pi][1]), fmaxf(s[pi][4], s[pi][5])));
                mx_b = fmaxf(mx_b, fmaxf(fmaxf(s[pi][2], s[pi][3]), fmaxf(s[pi][6], s[pi][7])));
            }
            mx_a       = row_max3(mx_a);
            mx_b       = row_max3(mx_b);
            float nm_a = fmaxf(m_a, mx_a);
            float nm_b = fmaxf(m_b, mx_b);
            if constexpr (!Fp8) {
                const float tot_a    = row_sum3(l_a);
                const float tot_b    = row_sum3(l_b);
                const auto boost_ref = [](float maximum, float tile_max, float total) {
                    if (tile_max < maximum - 10.0f && tile_max != -CUDART_INF_F) {
                        const int exponent = int(__float_as_uint(total) >> 23) - 127;
                        const float shift  = float(min(40, max(0, 80 - exponent)));
                        return fmaxf(tile_max, maximum - shift);
                    }
                    return maximum;
                };
                nm_a = boost_ref(nm_a, mx_a, tot_a);
                nm_b = boost_ref(nm_b, mx_b, tot_b);
            }
            const float safe_a  = nm_a == -CUDART_INF_F ? 0.0f : nm_a;
            const float safe_b  = nm_b == -CUDART_INF_F ? 0.0f : nm_b;
            const float alpha_a = (m_a == -CUDART_INF_F) ? 0.0f : common::exp2_approx(m_a - safe_a);
            const float alpha_b = (m_b == -CUDART_INF_F) ? 0.0f : common::exp2_approx(m_b - safe_b);
            l_a *= alpha_a;
            l_b *= alpha_b;
            if (__any_sync(kWarp, alpha_a != 1.0f || alpha_b != 1.0f)) {
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[n][i] *= (i & 2) ? alpha_b : alpha_a;
            }
            m_a = nm_a;
            m_b = nm_b;

            if constexpr (Fp8) {
                float pv[2][8];
                float pv_max_a = 0.0f, pv_max_b = 0.0f;
#pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool is_hi = (i & 2) != 0;
                        const float base = is_hi ? safe_b : safe_a;
                        const float prob = (s[pi][i] == -CUDART_INF_F)
                                               ? 0.0f
                                               : common::exp2_approx(s[pi][i] - base);
                        if (is_hi)
                            l_b += prob;
                        else
                            l_a += prob;
                        const int key_idx = pi * 32 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                        const float v     = prob * smem.v_scale[key_idx];
                        pv[pi][i]         = v;
                        if (is_hi)
                            pv_max_b = fmaxf(pv_max_b, fabsf(v));
                        else
                            pv_max_a = fmaxf(pv_max_a, fabsf(v));
                    }
                }
                pns_a = make_pow2_scale(row_max3(pv_max_a));
                pns_b = make_pow2_scale(row_max3(pv_max_b));
#pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int i    = g * 2;
                        const float sc = (g & 1) ? pns_b.scale : pns_a.scale;
                        const half2 h2 = __floats2half2_rn(pv[pi][i] * sc, pv[pi][i + 1] * sc);
                        p_reg[pi][g]   = *reinterpret_cast<const unsigned*>(&h2);
                    }
                }
            } else {
#pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int i      = g * 2;
                        const bool is_hi = (g & 1) != 0;
                        const float base = is_hi ? safe_b : safe_a;
                        const float p0   = (s[pi][i] == -CUDART_INF_F)
                                               ? 0.0f
                                               : common::exp2_approx(s[pi][i] - base);
                        const float p1   = (s[pi][i + 1] == -CUDART_INF_F)
                                               ? 0.0f
                                               : common::exp2_approx(s[pi][i + 1] - base);
                        if (is_hi)
                            l_b += p0 + p1;
                        else
                            l_a += p0 + p1;
                        const half2 h2 = __floats2half2_rn(p0, p1);
                        p_reg[pi][g]   = *reinterpret_cast<const unsigned*>(&h2);
                    }
                }
            }

            // 4) P (8x64) * V (64x128) via register-shuffled Volta HMMA.884 (row.row).
            if constexpr (Fp8) {
                float ot[4][8]{};
#pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
#pragma unroll 2
                    for (int step = 0; step < 8; ++step) {
                        const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
                        const int src_y  = src_x | 2;
                        const int lo_idx = (step & 1) ? 2 : 0;
                        const int hi_idx = lo_idx + 1;
                        const unsigned xl = __shfl_sync(kWarp, p_reg[pi][lo_idx], src_x);
                        const unsigned xh = __shfl_sync(kWarp, p_reg[pi][hi_idx], src_x);
                        const unsigned yl = __shfl_sync(kWarp, p_reg[pi][lo_idx], src_y);
                        const unsigned yh = __shfl_sync(kWarp, p_reg[pi][hi_idx], src_y);
                        const unsigned px = (lane & 2) ? xh : xl;
                        const unsigned py = (lane & 2) ? yh : yl;

                        const std::uint32_t ro =
                            static_cast<std::uint32_t>((pi * 32 + 4 * step) * kDim * 2);
                        const uint2 va0 = lds64(v_base_ev + ro);
                        const uint2 vb0 = lds64(v_base_od + ro);
                        const uint2 va1 = lds64(v_base_ev + ro + 128);
                        const uint2 vb1 = lds64(v_base_od + ro + 128);
                        mma_row_row(ot[0], px, py, va0.x, va0.y);
                        mma_row_row(ot[1], px, py, vb0.x, vb0.y);
                        mma_row_row(ot[2], px, py, va1.x, va1.y);
                        mma_row_row(ot[3], px, py, vb1.x, vb1.y);
                    }
                }
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[n][i] = fmaf(ot[n][i], (i & 2) ? pns_b.inv : pns_a.inv, acc[n][i]);
            } else {
#pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
#pragma unroll 2
                    for (int step = 0; step < 8; ++step) {
                        const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
                        const int src_y  = src_x | 2;
                        const int lo_idx = (step & 1) ? 2 : 0;
                        const int hi_idx = lo_idx + 1;
                        const unsigned xl = __shfl_sync(kWarp, p_reg[pi][lo_idx], src_x);
                        const unsigned xh = __shfl_sync(kWarp, p_reg[pi][hi_idx], src_x);
                        const unsigned yl = __shfl_sync(kWarp, p_reg[pi][lo_idx], src_y);
                        const unsigned yh = __shfl_sync(kWarp, p_reg[pi][hi_idx], src_y);
                        const unsigned px = (lane & 2) ? xh : xl;
                        const unsigned py = (lane & 2) ? yh : yl;

                        const std::uint32_t ro =
                            static_cast<std::uint32_t>((pi * 32 + 4 * step) * kDim * 2);
                        const uint2 va0 = lds64(v_base_ev + ro);
                        const uint2 vb0 = lds64(v_base_od + ro);
                        const uint2 va1 = lds64(v_base_ev + ro + 128);
                        const uint2 vb1 = lds64(v_base_od + ro + 128);
                        mma_row_row(acc[0], px, py, va0.x, va0.y);
                        mma_row_row(acc[1], px, py, vb0.x, vb0.y);
                        mma_row_row(acc[2], px, py, va1.x, va1.y);
                        mma_row_row(acc[3], px, py, vb1.x, vb1.y);
                    }
                }
            }
            if (tile + 1 < range.last) __syncthreads();
        }
    }

    // 5) Final reduction + gated BF16 store.
    l_a               = row_sum3(l_a);
    l_b               = row_sum3(l_b);
    const bool vis_a  = qr_a.position >= 0 && l_a > 0.0f;
    const bool vis_b  = qr_b.position >= 0 && l_b > 0.0f;
    const float lse_a = vis_a ? (m_a + __log2f(l_a)) : -CUDART_INF_F;
    const float lse_b = vis_b ? (m_b + __log2f(l_b)) : -CUDART_INF_F;
    const float inv_a = vis_a ? __frcp_rn(l_a) : 0.0f;
    const float inv_b = vis_b ? __frcp_rn(l_b) : 0.0f;
    const float fac_a = vis_a ? sink_factor(q, qr_a.index, lse_a) : 0.0f;
    const float fac_b = vis_b ? sink_factor(q, qr_b.index, lse_b) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const bool is_hi = (i & 2) != 0;
        const auto& qr   = is_hi ? qr_b : qr_a;
        if (!qr.owns) continue;
        const bool vis  = is_hi ? vis_b : vis_a;
        const float inv = is_hi ? inv_b : inv_a;
        const float fac = is_hi ? fac_b : fac_a;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int col           = 32 * n + 8 * qp + (i & 4) + (lane & 2);
            const unsigned short v0 = vis ? gated(q, qr.index, col, acc[n][i] * inv, fac) : 0u;
            const unsigned short v1 =
                vis ? gated(q, qr.index, col + 1, acc[n][i + 1] * inv, fac) : 0u;
            common::store_vec(q.out + qr.index * kDim + col,
                              unsigned(v0) | (unsigned(v1) << 16));
        }
    }
#endif
}

} // namespace ninfer::ops::relative
