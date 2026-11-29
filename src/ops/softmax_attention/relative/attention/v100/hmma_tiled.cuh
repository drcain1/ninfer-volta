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

} // namespace ninfer::ops::relative
