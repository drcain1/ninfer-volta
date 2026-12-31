#include "targets/v100/attention/csa2/indexer_select.cuh"

#include "ninfer/core/execution_arena.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace v100_attn::csa2 {
namespace {

constexpr Format kFmtMx        = Format::Mxfp4Group32Ue8m0;
constexpr Format kFmtFp8       = Format::Fp8Group128Ue8m0;
constexpr Format kFmtFp8Static = Format::Fp8Static;
constexpr Format kFmtBf16      = Format::None;

struct QueryDesc {
    const BF* raw;
    const void* weights;
    bool fp32;
    float scale;
};

struct IndexArgs {
    QueryDesc q;
    Batch b;
    Pages p;
    int ratio;
    int splits;
    Selection slots;
    Selection blocks;
    const int* filter;
    const int* counts;
    Key* partial;

    __device__ __forceinline__ int visible(int i) const {
        return (b.valid && (i % b.t) >= b.valid[i / b.t]) ? 0 : max(0, b.pos[i] + 1) / ratio;
    }

    __device__ __forceinline__ int length(int i, int vis) const {
        if (filter) { return vis ? max(0, min(blocks.k, counts[i])) : 0; }
        const int blks = (vis + 7) >> 3;
        if (p.cp == 1U) { return blks; }
        const int span  = static_cast<int>(1U << (p.shift - 3U));
        const int cycle = span * static_cast<int>(p.cp);
        return (blks / cycle) * span +
               min(span, max(0, (blks % cycle) - static_cast<int>(p.rank) * span));
    }

    template <bool Source>
    __device__ __forceinline__ int global_block(int q_idx, int m) const {
        if (!Source && filter) {
            const int id = filter[static_cast<std::size_t>(q_idx) * blocks.k + m];
            return (id >= 0 && p.owned(static_cast<unsigned>(id) * 8U)) ? id : -1;
        }
        if (p.cp == 1U) { return m; }
        const unsigned shift = p.shift - 3U;
        const unsigned um    = static_cast<unsigned>(m);
        return static_cast<int>((((um >> shift) * p.cp + p.rank) << shift) +
                                (um & ((1U << shift) - 1U)));
    }

    // Only unsharded rows without a requested score stream can emit contiguous IDs directly.
    // Sharded CP ranks must always compute real scores (including the pinned tail block).
    __device__ __forceinline__ bool dense_candidates(int n) const {
        return blocks.ids && !blocks.keys && p.cp == 1U && n <= blocks.k;
    }

    __device__ __forceinline__ int fanout(int len) const {
        return min(splits, max(1, (len + 63) / 64));
    }
};

constexpr int kHistExtraKeys = threads * static_cast<int>(sizeof(int)) / static_cast<int>(sizeof(Key));

__device__ __forceinline__ int coarse_digit(Key key) {
    const int v   = static_cast<int>(static_cast<unsigned>(key >> 32) ^ 0x80000000U) >> 20;
    const int mag = min(127, max(0, abs(v) - 120 * 8));
    return v < 0 ? (127 - mag) : (128 + mag);
}

struct Histogram {
    int bins[256];
    int above[8];
    int digit;
    int need;
    int hits;

    __device__ void locate(int k) {
        const int t    = static_cast<int>(threadIdx.x);
        const int lane = t & 31;
        const int w    = t >> 5;
        const int v    = bins[255 - t];
        int sum        = v;
#pragma unroll
        for (int d = 1; d <= 16; d <<= 1) {
            const int p = __shfl_up_sync(0xffffffffU, sum, d);
            if (lane >= d) { sum += p; }
        }
        if (lane == 31) { above[w] = sum; }
        __syncthreads();
        int warp = (lane < 8) ? above[lane] : 0;
#pragma unroll
        for (int d = 1; d <= 4; d <<= 1) {
            const int p = __shfl_up_sync(0xffffffffU, warp, d);
            if (lane >= d) { warp += p; }
        }
        const int prev = __shfl_sync(0xffffffffU, warp, (w + 7) & 7);
        sum += w ? prev : 0;
        if (sum >= k && sum - v < k) {
            digit = 255 - t;
            need  = k - sum + v;
            hits  = v;
        }
        __syncthreads();
    }

    __device__ Key threshold(const Key* src, int n, int k) {
        Key prefix = 0ULL;
        Key mask   = 0ULL;
        const int t = static_cast<int>(threadIdx.x);
        for (int bit = 56; bit >= 0; bit -= 8) {
            bins[t] = 0;
            __syncthreads();
            for (int i = t; i < n; i += threads) {
                const Key key = src[i];
                if ((key & mask) == prefix) {
                    atomicAdd(bins + static_cast<unsigned>((key >> bit) & 255ULL), 1);
                }
            }
            __syncthreads();
            locate(k);
            prefix |= static_cast<Key>(digit) << bit;
            mask |= static_cast<Key>(255) << bit;
            k               = need;
            const bool done = (hits == k);
            __syncthreads();
            if (done) { break; }
        }
        return prefix;
    }
};

__device__ __forceinline__ void append_key(Key* keys, int* size, Key key, bool keep) {
    const unsigned ballot = __ballot_sync(0xffffffffU, keep);
    if (!ballot) { return; }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int off        = lane ? 0 : atomicAdd(size, __popc(ballot));
    off            = __shfl_sync(0xffffffffU, off, 0);
    if (keep) { keys[off + __popc(ballot & ((1U << lane) - 1U))] = key; }
}

template <int Capacity>
struct FrontierBuffer {
    Key keys[Capacity];
    Key cut;
    int size;

    __device__ void init() {
        if (threadIdx.x == 0) {
            cut  = 0ULL;
            size = 0;
        }
    }

    __device__ __forceinline__ void insert(Key k) { append_key(keys, &size, k, k > cut); }

    __device__ void prune(Histogram& hist, int k) {
        const int n = size;
        if (n <= k) { return; }
        const Key bound = hist.threshold(keys, n, k);
        constexpr int kLocal = (Capacity + threads - 1) / threads;
        Key local[kLocal];
#pragma unroll
        for (int j = 0; j < kLocal; ++j) {
            const int i = j * threads + static_cast<int>(threadIdx.x);
            local[j]    = (i < n) ? keys[i] : 0ULL;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            size = 0;
            cut  = bound;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kLocal; ++j) { append_key(keys, &size, local[j], local[j] >= bound); }
        __syncthreads();
    }

    __device__ void finish(Histogram& hist, Selection out, Key* dst, int width, int* bins) {
        prune(hist, out.k);
        const int tid = static_cast<int>(threadIdx.x);
        if (dst != nullptr) {
            hist.bins[tid] = 0;
            __syncthreads();
            for (int i = tid; i < width; i += threads) {
                const Key k = (i < size) ? keys[i] : 0ULL;
                dst[i]      = k;
                atomicAdd(hist.bins + coarse_digit(k), 1);
            }
            __syncthreads();
            bins[tid] = hist.bins[tid];
            __syncthreads();
        } else {
            for (int i = size + tid; i < out.k; i += threads) {
                out.ids[i] = -1;
                if (out.keys) { out.keys[i] = 0ULL; }
            }
            if (size > 0) {
                out.k = size;
                publish_selection<false>(keys, out, 1U, 0U, 1U, false);
            } else if (tid == 0) {
                *out.count = 0;
            }
        }
    }
};

__device__ void enumerate_blocks(Selection out, int n) {
    if (threadIdx.x == 0) { *out.count = n; }
    for (int i = static_cast<int>(threadIdx.x); i < out.k; i += threads) {
        out.ids[i] = (i < n) ? i : -1;
    }
}

__device__ void clear_selection(Selection out) {
    if (threadIdx.x == 0) { *out.count = 0; }
    for (int i = static_cast<int>(threadIdx.x); i < out.k; i += threads) {
        out.ids[i] = -1;
        if (out.keys) { out.keys[i] = 0ULL; }
    }
}

// ============================================================================
// Stage 32 query heads x 128 dims into FP16 SMEM with exact per-head Pow2Scale
// ============================================================================
template <Format F>
__device__ void stage_csa2_query_hmma(const QueryDesc& q, int q_idx, __half* s_q, float* s_q_inv,
                                      float* s_q_w) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h          = warp * 4 + hi;
        const std::size_t gh = static_cast<std::size_t>(q_idx) * 32ULL + static_cast<std::size_t>(h);
        const BF* qp         = q.raw + gh * 128ULL + lane * 4;
        const uint2 raw      = common::load_ldg<uint2>(qp);
        const float2 f0      = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1      = common::bf16x2_bits_to_float2(raw.y);
        if constexpr (F == kFmtFp8 || F == kFmtFp8Static) {
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax       = fmaxf(1.0e-4F, common::warp_max<32>(amax));
            const auto sc     = common::fp8_ue8m0_scale(amax);
            const unsigned lo = common::fp8_quant_code2(f0.x, f0.y, sc.inverse_scale);
            const unsigned hi = common::fp8_quant_code2(f1.x, f1.y, sc.inverse_scale);
            unsigned h0, h1;
            fp8_u32_to_half2_u32(lo | (hi << 16), h0, h1);
            *reinterpret_cast<uint2*>(s_q + h * 128 + lane * 4) = make_uint2(h0, h1);
            if (lane == 0) {
                const float w = q.fp32 ? static_cast<const float*>(q.weights)[gh]
                                       : __bfloat162float(static_cast<const BF*>(q.weights)[gh]);
                s_q_inv[h] = common::ue8m0_to_float(sc.scale) * 256.0F;
                s_q_w[h]   = w * q.scale;
            }
        } else if constexpr (F == kFmtMx) {
            float gmax = fmaxf(0x1.8p-124F,
                               fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                     fmaxf(fabsf(f1.x), fabsf(f1.y))));
            gmax       = fmaxf(gmax, __shfl_xor_sync(0xffffffffU, gmax, 1));
            gmax       = fmaxf(gmax, __shfl_xor_sync(0xffffffffU, gmax, 2));
            gmax       = fmaxf(gmax, __shfl_xor_sync(0xffffffffU, gmax, 4));
            const int exp      = min(253, mx_exponent(gmax));
            const float gscale = common::ue8m0_to_float(static_cast<std::uint8_t>(exp));
            const float ginv   = __uint_as_float(static_cast<unsigned>(254 - exp) << 23);
            const float q0 = v100::decode_e2m1_nibble_f32(encode_fp4_e2m1_rn(f0.x * ginv)) * gscale;
            const float q1 = v100::decode_e2m1_nibble_f32(encode_fp4_e2m1_rn(f0.y * ginv)) * gscale;
            const float q2 = v100::decode_e2m1_nibble_f32(encode_fp4_e2m1_rn(f1.x * ginv)) * gscale;
            const float q3 = v100::decode_e2m1_nibble_f32(encode_fp4_e2m1_rn(f1.y * ginv)) * gscale;
            float amax     = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3)));
            amax           = common::warp_max<32>(amax);
            const Pow2Scale ps = make_pow2_scale(amax);
            const unsigned h0  = common::pack_f16x2(q0 * ps.scale, q1 * ps.scale);
            const unsigned h1  = common::pack_f16x2(q2 * ps.scale, q3 * ps.scale);
            *reinterpret_cast<uint2*>(s_q + h * 128 + lane * 4) = make_uint2(h0, h1);
            if (lane == 0) {
                const float w = q.fp32 ? static_cast<const float*>(q.weights)[gh]
                                       : __bfloat162float(static_cast<const BF*>(q.weights)[gh]);
                s_q_inv[h] = ps.inv;
                s_q_w[h]   = w * q.scale;
            }
        } else {
            float amax         = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax               = common::warp_max<32>(amax);
            const Pow2Scale ps = make_pow2_scale(amax);
            const unsigned h0  = common::pack_f16x2(f0.x * ps.scale, f0.y * ps.scale);
            const unsigned h1  = common::pack_f16x2(f1.x * ps.scale, f1.y * ps.scale);
            *reinterpret_cast<uint2*>(s_q + h * 128 + lane * 4) = make_uint2(h0, h1);
            if (lane == 0) {
                const float w = q.fp32 ? static_cast<const float*>(q.weights)[gh]
                                       : __bfloat162float(static_cast<const BF*>(q.weights)[gh]);
                s_q_inv[h] = ps.inv;
                s_q_w[h]   = w * q.scale;
            }
        }
    }
}

// ============================================================================
// Native Volta HMMA.884 Zero-K-SMEM Scorer for 4 x 8-slot candidate blocks (32 slots/warp!)
//   - Single pass over K (outer c16 = 0..7, inner 4 head groups acc[4][8] = 32 acc regs!)
//   - Supports ALL 4 CSA2 index_k_quant formats (BF16, Fp8Static, Fp8Group128, Mxfp4Group32)
//   - Zero K SMEM, zero local spills (STACK:0 LOCAL:0)
// ============================================================================
template <Format F>
__device__ void score_4blocks_volta_hmma(const Pages& p, int table_row, const int (&blk_ids)[4],
                                         int vis, const __half* s_q, const float* s_q_inv,
                                         const float* s_q_w, float (&out_scores)[4]) {
    constexpr unsigned full = 0xffffffffU;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int qp            = (lane >> 2) & 3;
    const int h             = lane >> 4;
    const int t             = lane & 3;
    const int a_row         = t + 4 * h; // 0..7 within candidate block `blk_ids[qp]`!
    const int lane_row      = (lane & 1) + 4 * h;

    const int my_blk   = blk_ids[qp];
    const int my_slot  = (my_blk >= 0) ? (my_blk * 8 + a_row) : -1;
    const bool my_live = (my_blk >= 0 && my_slot < vis);

    constexpr int kSlotBytes =
        (F == kFmtMx) ? 64 : ((F == kFmtFp8 || F == kFmtFp8Static) ? 128 : 256);

    const Byte* k_ptr     = nullptr;
    float k_scale         = 0.0F;
    float k_pre           = 1.0F;
    float mx_rel[4]       = {1.0F, 1.0F, 1.0F, 1.0F};

    if (my_live) {
        const unsigned uslot = static_cast<unsigned>(my_slot);
        const std::size_t off = p.offset(table_row, uslot);
        const unsigned in_pg  = p.slot(uslot);
        k_ptr                 = p.codes + off + static_cast<std::size_t>(in_pg) * kSlotBytes;

        if constexpr (F == kFmtFp8Static) {
            k_scale = 1.0F;
        } else if constexpr (F == kFmtFp8) {
            k_scale = common::ue8m0_to_float(p.scales[off + in_pg]);
        } else if constexpr (F == kFmtMx) {
            const unsigned sc_pack =
                common::load_ldg<unsigned>(p.scales + off + static_cast<std::size_t>(in_pg) * 4U);
            const int e0 = static_cast<int>(sc_pack & 0xffU);
            const int e1 = static_cast<int>((sc_pack >> 8) & 0xffU);
            const int e2 = static_cast<int>((sc_pack >> 16) & 0xffU);
            const int e3 = static_cast<int>((sc_pack >> 24) & 0xffU);
            const int emax = max(max(e0, e1), max(e2, e3));
            k_scale        = common::ue8m0_to_float(static_cast<std::uint8_t>(emax));
            const int es[4] = {e0, e1, e2, e3};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int delta = es[g] - emax;
                mx_rel[g] =
                    (delta >= -24) ? __uint_as_float(static_cast<unsigned>(127 + delta) << 23) : 0.0F;
            }
        } else {
            // BF16: fast L1-cached amax scan + exact Pow2Scale so arbitrary BF16 ranges never overflow FP16
            float k_amax    = 0.0F;
            const auto* kp  = reinterpret_cast<const BF*>(k_ptr);
#pragma unroll 4
            for (int c = 0; c < 16; ++c) {
                const uint4 raw = common::load_ldg<uint4>(kp + c * 8);
                const float2 a0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 a1 = common::bf16x2_bits_to_float2(raw.y);
                const float2 a2 = common::bf16x2_bits_to_float2(raw.z);
                const float2 a3 = common::bf16x2_bits_to_float2(raw.w);
                k_amax = fmaxf(k_amax, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)),
                                             fmaxf(fabsf(a1.x), fabsf(a1.y))));
                k_amax = fmaxf(k_amax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)),
                                             fmaxf(fabsf(a3.x), fabsf(a3.y))));
            }
            const Pow2Scale kps = make_pow2_scale(k_amax);
            k_pre               = kps.scale;
            k_scale             = kps.inv;
        }
    }

    float acc[4][8];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[g][i] = 0.0F; }
    }

    const std::uint32_t sq_base = smem_u32(s_q);

    // Single pass over K[0..127] (8 chunks x 16 dims) shared across all 4 head groups (32 heads)!
#pragma unroll 2
    for (int c16 = 0; c16 < 8; ++c16) {
        unsigned kh[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
        if (my_live) {
            if constexpr (F == kFmtFp8 || F == kFmtFp8Static) {
                const uint4 kraw = common::load_ldg<uint4>(k_ptr + c16 * 16);
                fp8_u32_to_half2_u32(kraw.x, kh[0], kh[1]);
                fp8_u32_to_half2_u32(kraw.y, kh[2], kh[3]);
                fp8_u32_to_half2_u32(kraw.z, kh[4], kh[5]);
                fp8_u32_to_half2_u32(kraw.w, kh[6], kh[7]);
            } else if constexpr (F == kFmtMx) {
                const uint2 kraw  = common::load_ldg<uint2>(k_ptr + c16 * 8);
                const float rel   = mx_rel[c16 >> 1];
                const unsigned w0 = kraw.x;
                const unsigned w1 = kraw.y;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float2 p0 = v100::decode_e2m1_byte_f32x2(
                        static_cast<std::uint8_t>((w0 >> (b * 8)) & 0xffU));
                    const float2 p1 = v100::decode_e2m1_byte_f32x2(
                        static_cast<std::uint8_t>((w1 >> (b * 8)) & 0xffU));
                    kh[b]     = common::pack_f16x2(p0.x * rel, p0.y * rel);
                    kh[b + 4] = common::pack_f16x2(p1.x * rel, p1.y * rel);
                }
            } else {
                const auto* kp = reinterpret_cast<const BF*>(k_ptr);
                const uint4 r0 = common::load_ldg<uint4>(kp + c16 * 16);
                const uint4 r1 = common::load_ldg<uint4>(kp + c16 * 16 + 8);
                const float2 f0 = common::bf16x2_bits_to_float2(r0.x);
                const float2 f1 = common::bf16x2_bits_to_float2(r0.y);
                const float2 f2 = common::bf16x2_bits_to_float2(r0.z);
                const float2 f3 = common::bf16x2_bits_to_float2(r0.w);
                const float2 f4 = common::bf16x2_bits_to_float2(r1.x);
                const float2 f5 = common::bf16x2_bits_to_float2(r1.y);
                const float2 f6 = common::bf16x2_bits_to_float2(r1.z);
                const float2 f7 = common::bf16x2_bits_to_float2(r1.w);
                kh[0] = common::pack_f16x2(f0.x * k_pre, f0.y * k_pre);
                kh[1] = common::pack_f16x2(f1.x * k_pre, f1.y * k_pre);
                kh[2] = common::pack_f16x2(f2.x * k_pre, f2.y * k_pre);
                kh[3] = common::pack_f16x2(f3.x * k_pre, f3.y * k_pre);
                kh[4] = common::pack_f16x2(f4.x * k_pre, f4.y * k_pre);
                kh[5] = common::pack_f16x2(f5.x * k_pre, f5.y * k_pre);
                kh[6] = common::pack_f16x2(f6.x * k_pre, f6.y * k_pre);
                kh[7] = common::pack_f16x2(f7.x * k_pre, f7.y * k_pre);
            }
        }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t q_row_addr =
                sq_base + static_cast<std::uint32_t>((g * 8 + a_row) * 256 + c16 * 32);
            const uint4 q0 = lds128(q_row_addr);
            const uint4 q1 = lds128(q_row_addr + 16U);
            hmma_row_col(acc[g], q0.x, q0.y, kh[0], kh[1]);
            hmma_row_col(acc[g], q0.z, q0.w, kh[2], kh[3]);
            hmma_row_col(acc[g], q1.x, q1.y, kh[4], kh[5]);
            hmma_row_col(acc[g], q1.z, q1.w, kh[6], kh[7]);
        }
    }

    constexpr float kFp8Restore = (F == kFmtFp8 || F == kFmtFp8Static) ? 256.0F : 1.0F;
    float col_sum[4]            = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ra    = g * 8 + lane_row;
        const int rb    = ra + 2;
        const float qia = s_q_inv[ra];
        const float qib = s_q_inv[rb];
        const float wa  = s_q_w[ra];
        const float wb  = s_q_w[rb];
        col_sum[0] = fmaf(wa, fmaxf(0.0F, (acc[g][0] * kFp8Restore) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[g][2] * kFp8Restore) * qib), col_sum[0]));
        col_sum[1] = fmaf(wa, fmaxf(0.0F, (acc[g][1] * kFp8Restore) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[g][3] * kFp8Restore) * qib), col_sum[1]));
        col_sum[2] = fmaf(wa, fmaxf(0.0F, (acc[g][4] * kFp8Restore) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[g][6] * kFp8Restore) * qib), col_sum[2]));
        col_sum[3] = fmaf(wa, fmaxf(0.0F, (acc[g][5] * kFp8Restore) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[g][7] * kFp8Restore) * qib), col_sum[3]));
    }

#pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        col_sum[ci] += __shfl_xor_sync(full, col_sum[ci], 1);
        col_sum[ci] += __shfl_xor_sync(full, col_sum[ci], 16);
    }

    const int base_lane = lane & ~17;
    const float ks0     = __shfl_sync(full, k_scale, base_lane);
    const float ks1     = __shfl_sync(full, k_scale, base_lane | 1);
    const float ks4     = __shfl_sync(full, k_scale, base_lane | 16);
    const float ks5     = __shfl_sync(full, k_scale, base_lane | 17);
    out_scores[0]       = col_sum[0] * ks0;
    out_scores[1]       = col_sum[1] * ks1;
    out_scores[2]       = col_sum[2] * ks4;
    out_scores[3]       = col_sum[3] * ks5;
}

template <bool Source>
struct ScoreSmem {
    static constexpr int kSlotCap  = Source ? 2560 : 3072;
    static constexpr int kBlockCap = Source ? 2560 : 1;
    FrontierBuffer<kSlotCap> slots;
    FrontierBuffer<kBlockCap> blocks;
    Histogram hist;
    alignas(16) __half s_q[32 * 128];
    float s_q_inv[32];
    float s_q_w[32];
};

template <Format F, bool Source>
__global__ __launch_bounds__(threads, Source ? 1 : 2) void score_kernel(
    const __grid_constant__ IndexArgs a) {
    extern __shared__ __align__(16) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<ScoreSmem<Source>*>(raw_smem);

    const int q     = static_cast<int>(blockIdx.x) / a.splits;
    const int split = static_cast<int>(blockIdx.x) % a.splits;
    const int vis   = a.visible(q);
    const int n     = a.length(q, vis);
    if (!vis && a.splits == 1) {
        clear_selection(a.slots.row(q));
        if constexpr (Source) { clear_selection(a.blocks.row(q)); }
        return;
    }
    const int fan = a.fanout(n);
    if (split >= fan) { return; }
    const bool dense = Source && a.dense_candidates(n);
    if (dense && split == 0) { enumerate_blocks(a.blocks.row(q), n); }

    const int lo  = static_cast<int>((static_cast<std::int64_t>(n) * split) / fan);
    const int hi  = static_cast<int>((static_cast<std::int64_t>(n) * (split + 1)) / fan);
    const int row = a.b.rows[a.b.segment(q)];

    sm.slots.init();
    if constexpr (Source) { sm.blocks.init(); }
    if (n > 0) { stage_csa2_query_hmma<F>(a.q, q, sm.s_q, sm.s_q_inv, sm.s_q_w); }
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int qp   = (lane >> 2) & 3;
    const int pin_blk = (vis > 0) ? ((vis - 1) >> 3) : -1;

    // Outer step of 64 candidate blocks = 512 slots max per prune check (guaranteed <= kSlotCap).
    for (int base = lo; base < hi; base += 64) {
        if (sm.slots.size > ScoreSmem<Source>::kSlotCap - 512) {
            sm.slots.prune(sm.hist, a.slots.k);
        }
        if constexpr (Source) {
            if (!dense && sm.blocks.size > ScoreSmem<Source>::kBlockCap - 64) {
                sm.blocks.prune(sm.hist, a.blocks.k);
            }
        }
        __syncthreads();

        const int step_end = min(base + 64, hi);
#pragma unroll 1
        for (int m = base + warp * 4; m < step_end; m += 32) {
            int blk_ids[4];
            bool any_valid = false;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int id = (m + i < step_end) ? a.global_block<Source>(q, m + i) : -1;
                blk_ids[i]   = (id >= 0 && id * 8 < vis) ? id : -1;
                any_valid    = any_valid || (blk_ids[i] >= 0);
            }
            if (!any_valid) { continue; }

            float sc[4];
            score_4blocks_volta_hmma<F>(a.p, row, blk_ids, vis, sm.s_q, sm.s_q_inv, sm.s_q_w, sc);

            const bool is_emitter = ((lane & 17) == 0);
            const int my_blk      = blk_ids[qp];
            const int c0          = lane & 2;
            const int slot_ids[4] = {
                my_blk * 8 + c0,
                my_blk * 8 + c0 + 1,
                my_blk * 8 + c0 + 4,
                my_blk * 8 + c0 + 5,
            };

            float bmax = -CUDART_INF_F;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const bool ok = is_emitter && (my_blk >= 0) && (slot_ids[ci] < vis);
                sm.slots.insert(ok ? pack(sc[ci], static_cast<unsigned>(slot_ids[ci])) : 0ULL);
                if (ok) { bmax = fmaxf(bmax, sc[ci]); }
            }
            if constexpr (Source) {
                if (!dense) {
                    // Combine the two emitter lanes per candidate block (lane^2) for exact 8-slot max!
                    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffU, bmax, 2));
                    if (my_blk == pin_blk) { bmax = CUDART_INF_F; }
                    const bool emit_blk = ((lane & 19) == 0) && (my_blk >= 0);
                    sm.blocks.insert(emit_blk ? pack(bmax, static_cast<unsigned>(my_blk)) : 0ULL);
                }
            }
        }
        __syncthreads();
    }

    const int stride = a.slots.k + kHistExtraKeys +
                       (a.blocks.ids ? (a.blocks.k + kHistExtraKeys) : 0);
    Key* dst        = (a.splits == 1)
                          ? nullptr
                          : (a.partial + static_cast<std::size_t>(q) * a.splits * stride);
    const int width = (n + fan - 1) / fan;
    const int sw    = min(width * 8, a.slots.k);
    sm.slots.finish(sm.hist, a.slots.row(q), dst ? (dst + split * sw) : nullptr, sw,
                    dst ? reinterpret_cast<int*>(dst + fan * sw + split * kHistExtraKeys)
                        : nullptr);
    if constexpr (Source) {
        if (!dense) {
            if (dst) { dst += fan * (sw + kHistExtraKeys); }
            const int bw = min(width, a.blocks.k);
            sm.blocks.finish(sm.hist, a.blocks.row(q), dst ? (dst + split * bw) : nullptr, bw,
                             dst ? reinterpret_cast<int*>(dst + fan * bw + split * kHistExtraKeys)
                                 : nullptr);
        }
    }
}

__global__ __launch_bounds__(threads, 2) void finish_kernel(const __grid_constant__ IndexArgs a) {
    __shared__ Histogram hist;
    __shared__ FrontierBuffer<4096> top;

    const int q       = static_cast<int>(blockIdx.x);
    const bool is_blk = (blockIdx.y != 0U);
    Selection out     = (is_blk ? a.blocks : a.slots).row(q);

    const int stride = a.slots.k + kHistExtraKeys +
                       (a.blocks.ids ? (a.blocks.k + kHistExtraKeys) : 0);
    const int len    = a.length(q, a.visible(q));
    if (is_blk && a.dense_candidates(len)) { return; }

    const int fan   = a.fanout(len);
    const int width = (len + fan - 1) / fan;
    const int sw    = min(width * 8, a.slots.k);
    const Key* src  = a.partial + static_cast<std::size_t>(q) * a.splits * stride +
                     (is_blk ? (fan * (sw + kHistExtraKeys)) : 0);
    const int n     = fan * (is_blk ? min(width, a.blocks.k) : sw);

    top.init();
    __syncthreads();

    int digit = 0;
    Key cut   = 0ULL;
    if (n > out.k) {
        const auto* bins = reinterpret_cast<const int*>(src + n);
        int sum          = 0;
#pragma unroll 4
        for (int s = 0; s < fan; ++s) { sum += bins[s * threads + static_cast<int>(threadIdx.x)]; }
        hist.bins[threadIdx.x] = sum;
        __syncthreads();
        hist.locate(out.k);
        digit             = hist.digit;
        const bool refine = (out.k - hist.need + hist.hits > 4096);
        __syncthreads();
        if (refine) { cut = hist.threshold(src, n, out.k); }
    }

    for (int base = 0; base < n; base += 8 * threads) {
        const int i = base + static_cast<int>(threadIdx.x);
        Key keys[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            keys[j] = (i + j * threads < n) ? src[i + j * threads] : 0ULL;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const Key key = keys[j];
            append_key(top.keys, &top.size, key,
                       key != 0ULL && coarse_digit(key) >= digit && key >= cut);
        }
    }
    __syncthreads();
    top.finish(hist, out, nullptr, 0, nullptr);
}

template <Format F>
void launch_csa2_indexer(const IndexArgs& a, int dev, cudaStream_t stream) {
    if (a.blocks.ids != nullptr) {
        constexpr int kSmem = static_cast<int>(sizeof(ScoreSmem<true>));
        static_assert(kSmem <= 96 * 1024);
        const int shared = common::prepare_shared<kSmem, score_kernel<F, true>, true>(dev);
        score_kernel<F, true>
            <<<static_cast<unsigned>(a.b.n * a.splits), threads, shared, stream>>>(a);
    } else {
        constexpr int kSmem = static_cast<int>(sizeof(ScoreSmem<false>));
        static_assert(kSmem <= 96 * 1024);
        const int shared = common::prepare_shared<kSmem, score_kernel<F, false>, true>(dev);
        score_kernel<F, false>
            <<<static_cast<unsigned>(a.b.n * a.splits), threads, shared, stream>>>(a);
    }
    if (a.splits > 1) {
        finish_kernel<<<dim3(static_cast<unsigned>(a.b.n), a.blocks.ids ? 2U : 1U), threads, 0,
                        stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

void run_index(const Tensor& q, const Tensor& weights, const Csa2CompressedTrackBinding& binding,
               Batch b, Csa2IndexerGeometry g, WorkspaceArena& ws, Csa2IndexerSelection& out,
               const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("csa2_sparse_indexer: invalid ExecutionView"); }
    const int dev = exec.device_id();
    require(g.valid() && g.head_dim == 128 && g.index_heads == 32 &&
                g.candidate_topk_blocks <= max_k && !(out.candidates_in && out.candidates_out),
            "csa2: invalid index geometry");
    require(binding.plane_base + 3 <= kMaxPagedTrackPlanes, "csa2: invalid plane base");
    const auto& tr = binding.track;
    Csa2KvFormat fmt{};
    fmt.page_tokens         = tr.block_tokens;
    fmt.compressed_kv_quant = tr.planes[binding.plane_base].quant;
    fmt.index_k_quant       = tr.planes[binding.plane_base + 2].quant;
    require(binding.plane_base + fmt.planes_per_group() <= tr.num_planes,
            "csa2: invalid plane base");
    require(common::is_valid_csa2_kv_format(fmt, 512, 128) &&
                tr.block_tokens >= 8U * static_cast<std::uint32_t>(g.compress_ratio),
            "csa2: index format or page size");
    const Pages p = pages(binding, fmt, g.compress_ratio, dev, true);
    check(q, DType::BF16, 4096LL * b.n, dev, "query");
    const bool fp32 = (weights.dtype == DType::FP32);
    check(weights, fp32 ? DType::FP32 : DType::BF16, 32LL * b.n, dev, "head_weights");
    require(q.ne[0] == 128 && q.ne[1] == 32 && weights.ne[0] == 32, "csa2: expected [128,32,Q]");

    IndexArgs a{};
    a.b     = b;
    a.p     = p;
    a.ratio = g.compress_ratio;
    a.slots = output(out.slot_ids, out.slot_counts, out.slot_keys, g.top_k, b.n, dev, p.cp > 1U);
    if (out.candidates_out || out.candidates_in) {
        require(g.candidate_block_size == 8 && g.candidate_topk_blocks > 0,
                "csa2: expected candidate blocks of 8");
        if (auto* c = out.candidates_out) {
            a.blocks = output(c->block_ids, c->block_counts, c->block_keys, g.candidate_topk_blocks,
                              b.n, dev, p.cp > 1U);
        } else {
            const auto& src = *out.candidates_in;
            const auto inp  = output(src.block_ids, src.block_counts, src.block_keys,
                                     g.candidate_topk_blocks, b.n, dev, false);
            a.filter        = inp.ids;
            a.counts        = inp.count;
            a.blocks.k      = inp.k;
        }
    }

    const int sms    = exec.multiprocessor_count() > 0 ? exec.multiprocessor_count() : 80;
    const auto bytes = common::compute_csa2_indexer_workspace_bytes(g, fmt.index_k_quant, 1, b.n,
                                                                    b.n, sms);
    auto scope       = ws.scope();
    auto* base       = reinterpret_cast<Byte*>(ws.alloc_bytes(bytes, 256).data);
    a.q              = QueryDesc{
        ptr<BF>(q),
        weights.data,
        fp32,
        g.score_scale > 0.0F
            ? g.score_scale
            : 1.0F / std::sqrt(static_cast<float>(g.head_dim) * static_cast<float>(g.index_heads)),
    };
    a.partial = reinterpret_cast<Key*>(base);
    const std::size_t stride =
        sizeof(Key) * static_cast<std::size_t>(a.slots.k + kHistExtraKeys +
                                               (a.blocks.ids ? (a.blocks.k + kHistExtraKeys) : 0));
    const int budget = static_cast<int>(bytes / stride);
    a.splits         = std::max(1, std::min(budget, sms * 2) / b.n);

    auto stream = cuda_stream_of(exec);
    switch (fmt.index_k_quant) {
    case kFmtMx:
        launch_csa2_indexer<kFmtMx>(a, dev, stream);
        return;
    case kFmtFp8:
        launch_csa2_indexer<kFmtFp8>(a, dev, stream);
        return;
    case kFmtFp8Static:
        launch_csa2_indexer<kFmtFp8Static>(a, dev, stream);
        return;
    case kFmtBf16:
        launch_csa2_indexer<kFmtBf16>(a, dev, stream);
        return;
    default:
        throw std::invalid_argument("csa2: unsupported index format");
    }
}

} // namespace
} // namespace v100_attn::csa2

void csa2_sparse_indexer(const Tensor& q, const Tensor& w,
                         const Csa2CompressedTrackBinding& binding, const Tensor& p,
                         const Tensor& valid, const Tensor& rows, Csa2IndexerGeometry g,
                         WorkspaceArena& ws, Csa2IndexerSelection& out, const ExecutionView& exec) {
    using namespace v100_attn::csa2;
    run_index(q, w, binding, batch_view(p, valid, rows, nullptr, exec.device_id()), g, ws, out,
              exec);
}

void csa2_sparse_indexer(const Tensor& q, const Tensor& w,
                         const Csa2CompressedTrackBinding& binding, const RaggedBatchView& b,
                         Csa2IndexerGeometry g, WorkspaceArena& ws, Csa2IndexerSelection& out,
                         const ExecutionView& exec) {
    using namespace v100_attn::csa2;
    run_index(q, w, binding, batch_view(b.positions, {}, b.table_rows, &b, exec.device_id()), g, ws,
              out, exec);
}

} // namespace ninfer::ops
