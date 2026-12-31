#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/split_pool_dev.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/indexer/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace ninfer::ops::v100_attn {
namespace {

using Layout            = common::IndexerWorkspace;
using Tile              = common::IndexerTile;
using Key               = std::uint64_t;
constexpr unsigned full = 0xffffffffU;
constexpr float kRegime1SentinelScore = 3.402823466e+38F;

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float x) {
    if (x == 0.0F) { x = 0.0F; }
    const std::uint32_t u = __float_as_uint(x);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

__device__ __forceinline__ std::uint64_t pack_score_key(float score, std::uint32_t block_id) {
    if (isnan(score)) { return 0ULL; }
    return (static_cast<std::uint64_t>(float_to_ordered_u32(score)) << 32) |
           static_cast<std::uint64_t>(~block_id);
}

__device__ __forceinline__ std::int32_t unpack_block_id(std::uint64_t key) {
    return static_cast<std::int32_t>(~static_cast<std::uint32_t>(key & 0xffffffffULL));
}

// Non-Hadamard FP8 G128 index keys treat byte 0 as 0.0F (matches indexer_reference.cpp).
__device__ __forceinline__ float ue8m0_zero_or_pow2(std::uint8_t e) {
    if (e == 0U) { return 0.0F; }
    return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

__host__ __device__ __forceinline__ int idiv_up(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ int find_ragged_seg(const std::int32_t* cu, int num_seqs, int q_idx) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= q_idx) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

__device__ __forceinline__ int segment_of(const IndexerLaunchArgs& a, int q) {
    return a.is_ragged ? find_ragged_seg(a.cu_seqlens, a.num_seqs, q) : (q / a.tokens);
}

__device__ __forceinline__ int query_end(const IndexerLaunchArgs& a, int q) {
    if (a.valid_cols && (q % a.tokens) >= a.valid_cols[q / a.tokens]) { return 0; }
    return max(0, a.positions[q] + 1);
}

__device__ __forceinline__ int global_visibility(const IndexerLaunchArgs& a, int q) {
    return query_end(a, q) >> (__ffs(a.geom.block_tokens) - 1);
}

template <bool Cp>
__device__ __forceinline__ int local_visibility_from_global(const IndexerLaunchArgs& a, int C) {
    if constexpr (!Cp) { return C; }
    if (C <= 0) { return 0; }
    const std::uint32_t bpp    = a.track.blocks_per_page;
    const std::uint32_t cp_r   = a.track.cp_rank;
    const std::uint32_t cp_s   = a.track.cp_size;
    const std::uint32_t uC     = static_cast<std::uint32_t>(C);
    const std::uint32_t P      = uC / bpp;
    const std::uint32_t r      = uC - P * bpp;
    const std::uint32_t p_full = (P > cp_r) ? ((P - 1U - cp_r) / cp_s + 1U) : 0U;
    const bool has_tail        = (r > 0U) && ((P % cp_s) == cp_r);
    return static_cast<int>(p_full * bpp + (has_tail ? r : 0U));
}

template <bool Cp, bool FixedBpp16 = false>
__device__ __forceinline__ std::uint32_t local_to_global_block(const IndexerTrackDeviceDesc& tr,
                                                               int lg) {
    if constexpr (!Cp) { return static_cast<std::uint32_t>(lg); }
    const std::uint32_t ulg = static_cast<std::uint32_t>(lg);
    if constexpr (FixedBpp16) {
        const std::uint32_t lp   = ulg >> 4;
        const std::uint32_t slot = ulg & 15U;
        return ((lp * tr.cp_size + tr.cp_rank) << 4) + slot;
    } else {
        const std::uint32_t bpp  = tr.blocks_per_page;
        const std::uint32_t lp   = ulg / bpp;
        const std::uint32_t slot = ulg - lp * bpp;
        return (lp * tr.cp_size + tr.cp_rank) * bpp + slot;
    }
}

__device__ __forceinline__ const std::uint8_t*
resolve_page_ptr(const IndexerTrackDeviceDesc& tr, int table_row, std::uint32_t page_idx) {
    const std::int64_t idx = static_cast<std::int64_t>(table_row) * tr.max_pages + page_idx;
    if (tr.host_direct) {
        const std::uint64_t off =
            static_cast<std::uint64_t>(__ldg(static_cast<const std::int64_t*>(tr.page_table) + idx));
        return tr.arena_base + off;
    }
    const std::uint32_t raw = __ldg(static_cast<const std::uint32_t*>(tr.page_table) + idx);
    return tr.arena_base + (static_cast<std::uint64_t>(raw) << 8);
}

__device__ __forceinline__ float load_head_weight(const IndexerLaunchArgs& a, int q_abs, int h) {
    if (!a.geom.weighted || a.head_weights == nullptr) { return 1.0F; }
    const std::int64_t idx = static_cast<std::int64_t>(q_abs) * a.geom.index_heads + h;
    if (a.weights_fp32) { return static_cast<const float*>(a.head_weights)[idx]; }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(a.head_weights)[idx]);
}

__device__ __forceinline__ int block_prefix_s32(int n, int* sums) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    int x          = n;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int v = __shfl_up_sync(full, x, s);
        if (lane >= s) { x += v; }
    }
    if (lane == 31) { sums[warp] = x; }
    __syncthreads();
    const int before = common::warp_reduce_add_s32(lane < warp ? sums[lane] : 0);
    return x - n + before;
}

__device__ __forceinline__ unsigned warp_reduce_min_u32(unsigned x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned other = __shfl_xor_sync(full, x, off);
        if (other < x) { x = other; }
    }
    return x;
}

// ============================================================================
// Hadamard-128 + FP8 E4M3FN Query Preparation (100% sm_70 clean, Regime 1 safe)
// ============================================================================
__global__ void prepare_index_query_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    const int head = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int q    = head / a.geom.index_heads;
    if (q >= a.queries || global_visibility(a, q) <= a.geom.top_k) { return; }
    const auto off = static_cast<std::size_t>(head) * 128 + lane * 4;
    const auto raw =
        common::load_vec<uint2>(static_cast<const __nv_bfloat16*>(a.index_query) + off);
    const auto* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { x[j] = __bfloat162float(bf[j]); }
#pragma unroll
    for (int s = 1; s < 4; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j & s) { continue; }
            const float lo = x[j], hi = x[j + s];
            x[j]     = lo + hi;
            x[j + s] = lo - hi;
        }
    }
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float peer = __shfl_xor_sync(full, x[j], s);
            x[j]             = (lane & s) ? (peer - x[j]) : (peer + x[j]);
        }
    }
    float peak = 1.0e-4F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] *= 0.08838834764831845F;
        peak = fmaxf(peak, fabsf(x[j]));
    }
    peak              = common::warp_max<32>(peak);
    const auto scale  = common::fp8_ue8m0_scale(peak);
    const unsigned lo = common::fp8_quant_code2(x[0], x[1], scale.inverse_scale);
    const unsigned hi = common::fp8_quant_code2(x[2], x[3], scale.inverse_scale);
    *reinterpret_cast<unsigned*>(a.prepared_query + off) = lo | (hi << 16);
    if (lane == 0) {
        a.coefficients[head] =
            load_head_weight(a, q, head % a.geom.index_heads) * common::ue8m0_to_float(scale.scale);
    }
}

// ============================================================================
// Exact 64-bit Histogram-Radix Top-K Selection (100% sm_70 clean, 2x512 hist = 4 KiB)
// ============================================================================
struct TopKShared {
    int hist[2][512];
    int sums[32];
    unsigned maxima[32];
    int cutoff, above, boundary;
    Key ties[128];
};

template <bool AllowShort, int N, class Store>
__device__ __forceinline__ int fast_select_topk(const Key (&keys)[N], int k, TopKShared& sm,
                                                Store store) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    unsigned mask   = 0U;
    if constexpr (AllowShort) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (keys[j] != 0ULL) { mask |= (1U << j); }
        }
        const int base  = block_prefix_s32(__popc(mask), sm.sums);
        const int total = common::warp_reduce_add_s32(lane < warps ? sm.sums[lane] : 0);
        if (total <= k) {
            int out = base;
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (mask & (1U << j)) { store(out++, keys[j]); }
            }
            for (int i = total + tid; i < k; i += static_cast<int>(blockDim.x)) {
                store(i, Key(0));
            }
            return total;
        }
    } else {
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (keys[j] != 0ULL) { mask |= (1U << j); }
        }
    }

    unsigned hi = 0U;
#pragma unroll
    for (int j = 0; j < N; ++j) { hi = max(hi, static_cast<unsigned>(keys[j] >> 32)); }
    hi = common::warp_reduce_max_u32(hi);
    if (lane == 0) { sm.maxima[warp] = hi; }

    int need                 = k;
    int emitted              = 0;
    constexpr int kReplicas  = 2;
    constexpr int kBuckets   = 512;

    for (int pass = -1; pass < 8; ++pass) {
        for (int i = tid; i < kReplicas * kBuckets; i += static_cast<int>(blockDim.x)) {
            sm.hist[i >> 9][i & 511] = 0;
        }
        __syncthreads();
        const unsigned m = common::warp_reduce_max_u32(lane < warps ? sm.maxima[lane] : 0U);
        const unsigned anchor = m - min(m, 4U << 23);
        auto bin = [&](Key x) -> int {
            const unsigned v = static_cast<unsigned>(x >> 32);
            return pass < 0 ? min(kBuckets - 1, static_cast<int>((max(v, anchor) - anchor) >> 16))
                            : static_cast<int>((x >> ((7 - pass) * 8)) & 255ULL);
        };
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (mask & (1U << j)) { atomicAdd(&sm.hist[warp & 1][bin(keys[j])], 1); }
        }
        __syncthreads();

        const int b    = (kBuckets - 1) - tid;
        auto get_count = [&](int idx) -> int { return sm.hist[0][idx] + sm.hist[1][idx]; };
        const bool pair = (static_cast<int>(blockDim.x) == 256);
        const int c0    = (tid < kBuckets) ? get_count(pair ? (511 - tid * 2) : b) : 0;
        const int count = c0 + (pair ? get_count(510 - tid * 2) : 0);
        const int above = block_prefix_s32(count, sm.sums);
        if (above < need && above + count >= need) {
            const bool second = (above + c0 < need);
            sm.cutoff         = pair ? (511 - tid * 2 - static_cast<int>(second)) : b;
            sm.above          = above + (second ? c0 : 0);
            sm.boundary       = second ? (count - c0) : c0;
        }
        __syncthreads();

        const int cut      = sm.cutoff;
        const int keep     = need - sm.above;
        const int boundary = sm.boundary;
        const bool all     = (keep == boundary);
        const bool small   = (boundary <= 128);
        unsigned better    = 0U;
        unsigned equal     = 0U;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (mask & (1U << j)) {
                const int v = bin(keys[j]);
                if (v > cut || (all && v == cut)) {
                    better |= (1U << j);
                } else if (v == cut) {
                    equal |= (1U << j);
                }
            }
        }
        const int idx = block_prefix_s32((__popc(better) << 16) + __popc(equal), sm.sums);
        int out       = emitted + (idx >> 16);
        int tie       = idx & 65535;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (better & (1U << j)) { store(out++, keys[j]); }
            if (small && (equal & (1U << j))) { sm.ties[tie++] = keys[j]; }
        }
        if (all) { return k; }
        if (small) {
            __syncthreads();
            if (tid < boundary) {
                const Key key = sm.ties[tid];
                int rank      = 0;
#pragma unroll 8
                for (int j = 0; j < boundary; ++j) { rank += static_cast<int>(sm.ties[j] > key); }
                if (rank < keep) { store(k - keep + rank, key); }
            }
            return k;
        }
        mask    = equal;
        need    = keep;
        emitted = k - keep;
        __syncthreads();
    }
    return k;
}

template <int N, bool AllowShort = false>
__device__ __forceinline__ void compress_keys(Key* sm_keys, int n, int k, TopKShared& sm) {
    Key keys[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const int idx = static_cast<int>(threadIdx.x) + static_cast<int>(blockDim.x) * j;
        keys[j]       = idx < n ? sm_keys[idx] : 0ULL;
    }
    fast_select_topk<AllowShort>(keys, k, sm, [&](int idx, Key key) { sm_keys[idx] = key; });
    __syncthreads();
}

__device__ __forceinline__ Key kth_key(Key* keys, int n, TopKShared& sm) {
    Key value = ~Key(0);
    for (int i = static_cast<int>(threadIdx.x); i < n; i += static_cast<int>(blockDim.x)) {
        value = min(value, keys[i]);
    }
    auto reduce_min_u64 = [](Key x) -> Key {
        const unsigned hi = warp_reduce_min_u32(static_cast<unsigned>(x >> 32));
        const unsigned lo = warp_reduce_min_u32(
            (hi == static_cast<unsigned>(x >> 32)) ? static_cast<unsigned>(x) : full);
        return (static_cast<Key>(hi) << 32) | lo;
    };
    value          = reduce_min_u64(value);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) { sm.ties[warp] = value; }
    __syncthreads();
    const int warps = static_cast<int>(blockDim.x) >> 5;
    return reduce_min_u64(lane < warps ? sm.ties[lane] : ~Key(0));
}

template <bool Cp>
__device__ __forceinline__ void emit_keys(const IndexerLaunchArgs& a, int q, int slot, int splits,
                                          Key* keys, int count) {
    const int k   = a.geom.top_k;
    const int tid = static_cast<int>(threadIdx.x);
    if (splits == 1) {
        if constexpr (Cp) {
            auto* dst = a.out_block_keys + static_cast<std::size_t>(q) * k;
            for (int i = tid; i < k; i += static_cast<int>(blockDim.x)) {
                dst[i] = i < count ? keys[i] : Key(0);
            }
            if (a.out_block_ids) {
                auto* ids = a.out_block_ids + static_cast<std::size_t>(q) * k;
                for (int i = tid; i < count; i += static_cast<int>(blockDim.x)) {
                    ids[i] = unpack_block_id(keys[i]);
                }
            }
            if (a.out_block_counts && tid == 0) { a.out_block_counts[q] = count; }
        } else {
            auto* ids = a.out_block_ids + static_cast<std::size_t>(q) * k;
            for (int i = tid; i < count; i += static_cast<int>(blockDim.x)) {
                ids[i] = unpack_block_id(keys[i]);
            }
            if (tid == 0) { a.out_block_counts[q] = count; }
        }
    } else {
        auto* dst = a.ws_cands + static_cast<std::size_t>(slot) * k;
        for (int i = tid; i < k; i += static_cast<int>(blockDim.x)) {
            dst[i] = i < count ? keys[i] : Key(0);
        }
    }
}

// ============================================================================
// Split Planner (100% sm_70 clean, O(1) workspace up to L = 4M+)
// ============================================================================
__host__ __device__ constexpr int max_indexer_parts(int top_k) {
    return top_k <= 512 ? 32 : (16384 / top_k);
}

template <bool Cp>
__global__ void indexer_plan_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    __shared__ int sums[32], n, base, shortest, longest;
    __shared__ unsigned long long total;
    __shared__ unsigned long long order[1024];
    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        n        = 0;
        total    = 0ULL;
        base     = 0;
        shortest = INT_MAX;
        longest  = 0;
    }
    __syncthreads();

    for (int q = tid; q < a.queries; q += static_cast<int>(blockDim.x)) {
        const int vg = global_visibility(a, q);
        const int vl = local_visibility_from_global<Cp>(a, vg);
        a.query_tile[q] = -1;
        if (vg <= a.geom.top_k || (Cp && vl == 0)) { continue; }
        const int seq          = segment_of(a, q);
        const int j            = atomicAdd(&n, 1);
        a.tiles[a.queries + j] = {q, 1, a.table_rows[seq], vl, 0, 1};
        atomicAdd(&total, static_cast<unsigned long long>(vl));
        atomicMin(&shortest, vl);
        atomicMax(&longest, vl);
        if (j < 1024) { order[j] = (static_cast<unsigned long long>(vl) << 32) | static_cast<unsigned>(j); }
    }
    __syncthreads();

    int size        = 1;
    const bool sort = (shortest < longest);
    if (sort && n <= 1024) {
        while (size < n) { size <<= 1; }
    }
    for (int i = tid + n; i < size; i += static_cast<int>(blockDim.x)) { order[i] = 0ULL; }
    __syncthreads();
    for (int k = 2; k <= size; k <<= 1) {
        for (int d = k >> 1; d > 0; d >>= 1) {
            for (int i = tid; i < (size >> 1); i += static_cast<int>(blockDim.x)) {
                const int l = ((i * 2) & -(2 * d)) + (i & (d - 1));
                const auto x = order[l], y = order[l + d];
                order[l]     = (l & k) ? min(x, y) : max(x, y);
                order[l + d] = (l & k) ? max(x, y) : min(x, y);
            }
            __syncthreads();
        }
    }

    Tile* src = a.tiles + a.queries;
    if (sort && n > 1024) {
        Tile* dst = a.tiles;
        for (int run = 1; run < n; run <<= 1) {
            for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
                const int start = (i & -run) ^ run;
                int lo = min(start, n), hi = min(start + run, n);
                const auto item = src[i];
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    const int v   = src[mid].visible;
                    if (v > item.visible || (v == item.visible && start < i)) { lo = mid + 1; }
                    else { hi = mid; }
                }
                dst[(i & -(run * 2)) + (i & (run - 1)) + (lo - min(start, n))] = item;
            }
            __syncthreads();
            Tile* tmp = dst;
            dst       = src;
            src       = tmp;
        }
    }

    const int max_s = max_indexer_parts(a.geom.top_k);
    for (int off = 0; off < n; off += static_cast<int>(blockDim.x)) {
        const int i = off + tid;
        Tile tile{};
        if (i < n) {
            const int j = (sort && n <= 1024) ? static_cast<int>(order[i] & 0xffffffffULL) : i;
            tile        = src[j];
            if (n < a.pool && total > 0ULL) {
                const int share =
                    1 + static_cast<int>(
                            (static_cast<unsigned long long>(a.pool - n) * tile.visible) / total);
                tile.splits = min(min(max_s, share), max(1, tile.visible / 512));
            }
        }
        const int idx = block_prefix_s32(tile.splits, sums);
        tile.base     = base + idx;
        __syncthreads();
        if (tid == static_cast<int>(blockDim.x) - 1) { base = tile.base + tile.splits; }
        if (i < n) {
            a.tiles[i]             = tile;
            a.query_tile[tile.first] = i;
        }
        __syncthreads();
    }
    if (tid == 0) { *a.plan = {n, a.pool, base}; }
}

__device__ __forceinline__ Tile planned_tile(const IndexerLaunchArgs& a, int slot) {
    if (slot >= a.plan->slots) { return {}; }
    int lo = 0, hi = a.plan->active;
    if (hi == a.plan->slots) { return a.tiles[slot]; }
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (a.tiles[mid].base <= slot) { lo = mid; }
        else { hi = mid; }
    }
    return a.tiles[lo];
}

__device__ __forceinline__ int next_slot(const IndexerLaunchArgs& a, int& shared) {
    if (a.plan->slots <= static_cast<int>(gridDim.x)) { return -1; }
    __syncthreads();
    if (threadIdx.x == 0) { shared = atomicAdd(&a.plan->cursor, 1); }
    __syncthreads();
    return shared;
}

// ============================================================================
// Native Volta HMMA.884 Warp Scorer (D = 128, bpp = 16, H_I in {4, 32})
//   - Scores 32 keys (2 pages of 16 blocks) per warp in registers with ZERO SMEM for K!
//   - Lane `lane` loads its own distinct key row `k_local = qp*8 + (lane&3) + 4*(lane>>4)`.
//   - Exact Pow2Scale on Q (BF16) and dynamic extreme-range fallback on K (BF16).
//   - Exact FP8 E4M3FN -> 2^-8 FP16 HMMA.884 for KPool-MLA FP8+H128 and non-Hadamard FP8!
// ============================================================================
template <int Heads, bool Fp8, bool Hadamard>
__device__ __forceinline__ void stage_volta_indexer_q(
    const IndexerLaunchArgs& a, int q_abs, __half* __restrict__ s_q, float* __restrict__ s_q_inv,
    float* __restrict__ s_q_w) {
    constexpr int PaddedH = (Heads == 4) ? 8 : 32;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int warps       = static_cast<int>(blockDim.x) >> 5;

    for (int h = warp; h < PaddedH; h += warps) {
        if (h >= Heads) {
            if (lane == 0) {
                s_q_inv[h] = 0.0F;
                s_q_w[h]   = 0.0F;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) { s_q[h * 128 + c * 32 + lane] = __ushort_as_half(0); }
            continue;
        }
        if constexpr (Hadamard) {
            const std::size_t qh_idx = static_cast<std::size_t>(q_abs) * Heads + h;
            if (lane == 0) {
                s_q_inv[h] = 65536.0F; // cancels 2^-8 (Q) * 2^-8 (K) exact E4M3 scale!
                s_q_w[h]   = a.coefficients[qh_idx];
            }
            const std::uint8_t* qp = a.prepared_query + qh_idx * 128;
            const unsigned word    = *reinterpret_cast<const unsigned*>(qp + lane * 4);
            unsigned h0, h1;
            fp8_u32_to_half2_u32(word, h0, h1);
            *reinterpret_cast<uint2*>(s_q + h * 128 + lane * 4) = make_uint2(h0, h1);
        } else {
            const __nv_bfloat16* qp = static_cast<const __nv_bfloat16*>(a.index_query) +
                                      (static_cast<std::int64_t>(q_abs) * Heads + h) * 128;
            float qv[4];
            float amax = 0.0F;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float x = __bfloat162float(qp[c * 32 + lane]);
                qv[c]         = x;
                amax          = fmaxf(amax, fabsf(x));
            }
            amax               = common::warp_max<32>(amax);
            const Pow2Scale ps = make_pow2_scale(amax);
            if (lane == 0) {
                s_q_inv[h] = ps.inv;
                s_q_w[h]   = load_head_weight(a, q_abs, h);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_q[h * 128 + c * 32 + lane] = __float2half_rn(qv[c] * ps.scale);
            }
        }
    }
}

template <int Heads, bool Fp8, bool Hadamard>
__device__ __forceinline__ void score_32_blocks_volta_hmma(
    const IndexerLaunchArgs& a, const std::uint8_t* page0, const std::uint8_t* page1,
    const __half* __restrict__ s_q, const float* __restrict__ s_q_inv,
    const float* __restrict__ s_q_w, float (&out_scores)[4]) {
    constexpr int Groups = (Heads + 7) / 8; // 1 for H_I=4, 4 for H_I=32
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int qp         = (lane >> 2) & 3;
    const int h_half     = lane >> 4;
    const int t          = lane & 3;
    const int a_row      = t + 4 * h_half;
    const int lane_row   = (lane & 1) + 4 * h_half;
    const int k_local    = qp * 8 + a_row; // bijective 0..31!

    const std::uint8_t* my_page = (k_local < 16) ? page0 : page1;
    const int slot              = k_local & 15;

    float k_scale = 0.0F;
    float k_pre   = 1.0F;
    const std::uint8_t* k_row_ptr = nullptr;

    if (my_page != nullptr) {
        if constexpr (Fp8) {
            k_row_ptr              = my_page + a.track.key_data_off + static_cast<std::size_t>(slot) * 128;
            const std::uint8_t scb = my_page[a.track.key_scale_off + slot];
            k_scale                = Hadamard ? common::ue8m0_to_float(scb) : ue8m0_zero_or_pow2(scb);
        } else {
            k_row_ptr = my_page + a.track.key_data_off + static_cast<std::size_t>(slot) * 256;
            k_scale   = 1.0F;
            // Fast 1-pass check for extreme BF16 values outside normal FP16 range
            float k_amax = 0.0F;
            const auto* kp_bf = reinterpret_cast<const __nv_bfloat16*>(k_row_ptr);
#pragma unroll 4
            for (int c = 0; c < 16; ++c) {
                const uint4 raw = common::load_ldg<uint4>(kp_bf + c * 8);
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

    float col_sum[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    const std::uint32_t sq_base = smem_u32(s_q);

#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        const std::uint32_t q_row_addr =
            sq_base + static_cast<std::uint32_t>((g * 8 + a_row) * 256);

        if constexpr (Fp8) {
#pragma unroll 4
            for (int c16 = 0; c16 < 8; ++c16) {
                const uint4 kraw = (k_row_ptr != nullptr)
                                       ? common::load_ldg<uint4>(k_row_ptr + c16 * 16)
                                       : make_uint4(0U, 0U, 0U, 0U);
                unsigned kh[8];
                fp8_u32_to_half2_u32(kraw.x, kh[0], kh[1]);
                fp8_u32_to_half2_u32(kraw.y, kh[2], kh[3]);
                fp8_u32_to_half2_u32(kraw.z, kh[4], kh[5]);
                fp8_u32_to_half2_u32(kraw.w, kh[6], kh[7]);

                const uint4 q0 = lds128(q_row_addr + static_cast<std::uint32_t>(c16 * 32));
                const uint4 q1 = lds128(q_row_addr + static_cast<std::uint32_t>(c16 * 32 + 16));
                hmma_row_col(acc, q0.x, q0.y, kh[0], kh[1]);
                hmma_row_col(acc, q0.z, q0.w, kh[2], kh[3]);
                hmma_row_col(acc, q1.x, q1.y, kh[4], kh[5]);
                hmma_row_col(acc, q1.z, q1.w, kh[6], kh[7]);
            }
        } else {
            const auto* kp_bf = reinterpret_cast<const __nv_bfloat16*>(k_row_ptr);
#pragma unroll 4
            for (int c8 = 0; c8 < 16; ++c8) {
                unsigned kh0 = 0U, kh1 = 0U, kh2 = 0U, kh3 = 0U;
                if (kp_bf != nullptr) {
                    const uint4 raw = common::load_ldg<uint4>(kp_bf + c8 * 8);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    kh0             = common::pack_f16x2(f0.x * k_pre, f0.y * k_pre);
                    kh1             = common::pack_f16x2(f1.x * k_pre, f1.y * k_pre);
                    kh2             = common::pack_f16x2(f2.x * k_pre, f2.y * k_pre);
                    kh3             = common::pack_f16x2(f3.x * k_pre, f3.y * k_pre);
                }
                const uint4 q0 = lds128(q_row_addr + static_cast<std::uint32_t>(c8 * 16));
                hmma_row_col(acc, q0.x, q0.y, kh0, kh1);
                hmma_row_col(acc, q0.z, q0.w, kh2, kh3);
            }
        }

        const int ra      = g * 8 + lane_row;
        const int rb      = ra + 2;
        const float qia   = s_q_inv[ra];
        const float qib   = s_q_inv[rb];
        const float wa    = s_q_w[ra];
        const float wb    = s_q_w[rb];
        const float fp8_c = (Fp8 && !Hadamard) ? 256.0F : 1.0F;
        col_sum[0] = fmaf(wa, fmaxf(0.0F, (acc[0] * fp8_c) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[2] * fp8_c) * qib), col_sum[0]));
        col_sum[1] = fmaf(wa, fmaxf(0.0F, (acc[1] * fp8_c) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[3] * fp8_c) * qib), col_sum[1]));
        col_sum[2] = fmaf(wa, fmaxf(0.0F, (acc[4] * fp8_c) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[6] * fp8_c) * qib), col_sum[2]));
        col_sum[3] = fmaf(wa, fmaxf(0.0F, (acc[5] * fp8_c) * qia),
                          fmaf(wb, fmaxf(0.0F, (acc[7] * fp8_c) * qib), col_sum[3]));
    }

#pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        col_sum[ci] += __shfl_xor_sync(full, col_sum[ci], 1);
        col_sum[ci] += __shfl_xor_sync(full, col_sum[ci], 16);
    }

    // Fetch exact k_scale for keys c0(lane), c1(lane|1), c4(lane|16), c5(lane|17)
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

// ============================================================================
// Generic Scalar Fallback Scorer (any D, any H_I, any blocks_per_page, HostDirect)
// ============================================================================
template <bool Fp8Keys>
__device__ float score_single_block_generic(const IndexerLaunchArgs& a, int q_abs, int table_row,
                                            int block_id) {
    const int H_I               = a.geom.index_heads;
    const int D                 = a.geom.head_dim;
    const __nv_bfloat16* q_base = static_cast<const __nv_bfloat16*>(a.index_query) +
                                  static_cast<std::int64_t>(q_abs) * H_I * D;
    const std::uint32_t bpp  = a.track.blocks_per_page;
    const std::uint32_t pg   = static_cast<std::uint32_t>(block_id) / bpp;
    const std::uint32_t slot = static_cast<std::uint32_t>(block_id) - pg * bpp;
    const std::uint8_t* p    = resolve_page_ptr(a.track, table_row, pg);

    float total = 0.0F;
    if constexpr (!Fp8Keys) {
        const auto* k_ptr =
            reinterpret_cast<const __nv_bfloat16*>(p + a.track.key_data_off) +
            static_cast<std::size_t>(slot) * D;
        for (int h = 0; h < H_I; ++h) {
            const __nv_bfloat16* qh = q_base + static_cast<std::int64_t>(h) * D;
            float dot               = 0.0F;
            for (int d = 0; d < D; ++d) {
                dot = fmaf(__bfloat162float(qh[d]), __bfloat162float(k_ptr[d]), dot);
            }
            total += load_head_weight(a, q_abs, h) * fmaxf(0.0F, dot);
        }
    } else {
        const std::uint8_t* dp = p + a.track.key_data_off + static_cast<std::size_t>(slot) * D;
        const int groups       = D >> 7;
        const std::uint8_t* sp = p + a.track.key_scale_off + static_cast<std::size_t>(slot) * groups;
        if (a.geom.hadamard_keys) {
            for (int h = 0; h < H_I; ++h) {
                const auto head = static_cast<std::size_t>(q_abs) * H_I + h;
                float dot       = 0.0F;
                for (int d = 0; d < 128; ++d) {
                    dot = fmaf(v100::decode_e4m3_f32(a.prepared_query[head * 128 + d]),
                               v100::decode_e4m3_f32(dp[d]), dot);
                }
                total += a.coefficients[head] * fmaxf(dot, 0.0F);
            }
            return total * common::ue8m0_to_float(*sp);
        }
        for (int h = 0; h < H_I; ++h) {
            const __nv_bfloat16* qh = q_base + static_cast<std::int64_t>(h) * D;
            float dot               = 0.0F;
            for (int g = 0; g < groups; ++g) {
                const float sc = ue8m0_zero_or_pow2(sp[g]);
                float gdot     = 0.0F;
                for (int d = 0; d < 128; ++d) {
                    const int idx = (g << 7) + d;
                    gdot          = fmaf(__bfloat162float(qh[idx]), v100::decode_e4m3_f32(dp[idx]), gdot);
                }
                dot = fmaf(gdot, sc, dot);
            }
            total += load_head_weight(a, q_abs, h) * fmaxf(0.0F, dot);
        }
    }
    return total;
}

// ============================================================================
// Persistent Streaming Worker Kernel (HMMA.884 for Heads in {4,32}, General for Heads==0)
//   - Total SMEM <= 46 KiB (fits static 48 KiB on V100 -> 2 CTAs/SM!)
//   - Handles arbitrary L up to 4M+ in O(1) workspace!
// ============================================================================
template <int Heads, bool Fp8, bool Hadamard, bool Cp>
__launch_bounds__(256, 2) __global__
    void indexer_score_worker_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    constexpr int kThreads = 256;
    constexpr int kWarps   = 8;
    constexpr int kStep    = Heads ? (kWarps * 32) : kThreads; // 256 blocks per outer step!
    constexpr int kSmemQ   = (Heads == 32) ? 32 : (Heads == 4 ? 8 : 1);

    __shared__ Key keys[4096];
    __shared__ TopKShared sm;
    __shared__ __align__(16) __half s_q[kSmemQ * 128];
    __shared__ float s_q_inv[kSmemQ];
    __shared__ float s_q_w[kSmemQ];
    __shared__ int s_count;
    __shared__ int s_next;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int k    = a.geom.top_k;

    if (tid == 0) { ninfer::pdl::trigger_dependents(); }

    int slot = static_cast<int>(blockIdx.x);
    while (slot >= 0) {
        const Tile tile = planned_tile(a, slot);
        if (tile.splits <= 0) { break; }

        const int part  = slot - tile.base;
        const int bpp   = static_cast<int>(a.track.blocks_per_page);
        const int pages = idiv_up(tile.visible, bpp);
        int begin       = bpp * (pages * part / tile.splits);
        const int end   = min(tile.visible, bpp * (pages * (part + 1) / tile.splits));

        if constexpr (Heads != 0) {
            stage_volta_indexer_q<Heads, Fp8, Hadamard>(a, tile.first, s_q, s_q_inv, s_q_w);
            __syncthreads();
        }

        // Fast direct write when entire split fits in top_k and splits > 1
        if (tile.splits > 1 && end - begin <= k) {
            Key* out = a.ws_cands + static_cast<std::size_t>(slot) * k;
            if constexpr (Heads != 0) {
                for (int g = begin + warp * 32; g < end; g += kStep) {
                    const std::uint8_t* p0 =
                        resolve_page_ptr(a.track, tile.row, static_cast<std::uint32_t>(g >> 4));
                    const std::uint8_t* p1 =
                        (g + 16 < end) ? resolve_page_ptr(a.track, tile.row,
                                                          static_cast<std::uint32_t>((g + 16) >> 4))
                                       : nullptr;
                    float sc[4];
                    score_32_blocks_volta_hmma<Heads, Fp8, Hadamard>(a, p0, p1, s_q, s_q_inv, s_q_w,
                                                                     sc);
                    if ((lane & 17) == 0) {
                        const int c0    = qp * 8 + (lane & 2);
                        const int ids[4] = {g + c0, g + c0 + 1, g + c0 + 4, g + c0 + 5};
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            if (ids[ci] < end) {
                                out[ids[ci] - begin] = pack_score_key(
                                    sc[ci], local_to_global_block<Cp, true>(a.track, ids[ci]));
                            }
                        }
                    }
                }
            } else {
                for (int g = begin + tid; g < end; g += kThreads) {
                    const float sc = score_single_block_generic<Fp8>(a, tile.first, tile.row, g);
                    out[g - begin] = pack_score_key(sc, local_to_global_block<Cp, false>(a.track, g));
                }
            }
            for (int j = (end - begin) + tid; j < k; j += kThreads) { out[j] = Key(0); }
            slot = next_slot(a, s_next);
            continue;
        }

        // Streaming top-K with dynamic cutoff pruning in keys[4096]
        Key cutoff = 0ULL;
        int n      = 0;
        while (begin < end) {
            const int cap_blocks = ((4096 - n) / kStep) * kStep;
            const int stop       = min(begin + max(kStep, cap_blocks), end);
            if (tid == 0) { s_count = n; }
            __syncthreads();

            auto append_block = [&](int g, float sc) {
                const Key key =
                    pack_score_key(sc, local_to_global_block<Cp, (Heads != 0)>(a.track, g));
                if (key > cutoff) {
                    const int dst = (cutoff != 0ULL) ? atomicAdd(&s_count, 1) : (n + (g - begin));
                    keys[dst]     = key;
                }
            };

            if constexpr (Heads != 0) {
                for (int g = begin + warp * 32; g < stop; g += kStep) {
                    const std::uint8_t* p0 =
                        resolve_page_ptr(a.track, tile.row, static_cast<std::uint32_t>(g >> 4));
                    const std::uint8_t* p1 =
                        (g + 16 < stop) ? resolve_page_ptr(a.track, tile.row,
                                                           static_cast<std::uint32_t>((g + 16) >> 4))
                                        : nullptr;
                    float sc[4];
                    score_32_blocks_volta_hmma<Heads, Fp8, Hadamard>(a, p0, p1, s_q, s_q_inv, s_q_w,
                                                                     sc);
                    if ((lane & 17) == 0) {
                        const int c0     = qp * 8 + (lane & 2);
                        const int ids[4] = {g + c0, g + c0 + 1, g + c0 + 4, g + c0 + 5};
#pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            if (ids[ci] < stop) { append_block(ids[ci], sc[ci]); }
                        }
                    }
                }
            } else {
                for (int g = begin + tid; g < stop; g += kThreads) {
                    append_block(g, score_single_block_generic<Fp8>(a, tile.first, tile.row, g));
                }
            }
            __syncthreads();
            n     = (cutoff != 0ULL) ? s_count : (n + (stop - begin));
            begin = stop;
            if (n > k && (begin == end || n + kStep > 4096)) {
                compress_keys<16, false>(keys, n, k, sm);
                n      = k;
                cutoff = kth_key(keys, k, sm);
                __syncthreads();
            }
        }
        emit_keys<Cp>(a, tile.first, slot, tile.splits, keys, min(n, k));
        slot = next_slot(a, s_next);
    }
}

// ============================================================================
// Final Merge + Regime 1 Initcheck-Safe Fast Path
// ============================================================================
template <bool Cp>
__launch_bounds__(512) __global__
    void indexer_merge_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    __shared__ TopKShared sm;
    __shared__ Key buf[4096];

    const int tid = static_cast<int>(threadIdx.x);
    const int q   = static_cast<int>(blockIdx.x);
    if (q >= a.queries) { return; }

    const int end = query_end(a, q);
    if (a.selection_end != nullptr && tid == 0) { a.selection_end[q] = end; }
    const int vg = end >> (__ffs(a.geom.block_tokens) - 1);
    const int vl = local_visibility_from_global<Cp>(a, vg);
    const int k  = a.geom.top_k;

    // Regime 1 (C <= top_k): NEVER touch index_query, head_weights, or page_table!
    if (vg <= k) {
        if constexpr (Cp) {
            auto* dst = a.out_block_keys + static_cast<std::size_t>(q) * k;
            for (int i = tid; i < k; i += 512) {
                dst[i] = i < vl ? pack_score_key(kRegime1SentinelScore,
                                                 local_to_global_block<true>(a.track, i))
                                : Key(0);
            }
            if (a.out_block_ids != nullptr) {
                auto* ids = a.out_block_ids + static_cast<std::size_t>(q) * k;
                for (int i = tid; i < vl; i += 512) {
                    ids[i] = static_cast<std::int32_t>(local_to_global_block<true>(a.track, i));
                }
            }
            if (a.out_block_counts != nullptr && tid == 0) { a.out_block_counts[q] = vl; }
        } else {
            auto* ids = a.out_block_ids + static_cast<std::size_t>(q) * k;
            for (int i = tid; i < vl; i += 512) { ids[i] = i; }
            if (tid == 0) { a.out_block_counts[q] = vl; }
        }
        return;
    }

    if constexpr (Cp) {
        if (vl == 0) {
            auto* dst = a.out_block_keys + static_cast<std::size_t>(q) * k;
            for (int i = tid; i < k; i += 512) { dst[i] = Key(0); }
            if (a.out_block_counts != nullptr && tid == 0) { a.out_block_counts[q] = 0; }
            return;
        }
    }

    ninfer::pdl::wait_for_dependencies();
    const int ti = a.query_tile[q];
    if (ti < 0) { return; }
    const Tile t = a.tiles[ti];
    if (t.splits <= 1) { return; }

    // Streaming merge across t.splits candidate lists (each of length k, up to 32 splits)
    int n_kept = 0;
    int s      = 0;
    while (s < t.splits) {
        int n = n_kept;
        while (s < t.splits && n + k <= 4096) {
            const Key* src = a.ws_cands + static_cast<std::size_t>(t.base + s) * k;
            for (int i = tid; i < k; i += 512) { buf[n + i] = src[i]; }
            n += k;
            ++s;
        }
        __syncthreads();
        Key keys[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + j * 512;
            keys[j]       = idx < n ? buf[idx] : Key(0);
        }
        __syncthreads();
        n_kept = fast_select_topk<true>(keys, k, sm, [&](int idx, Key key) { buf[idx] = key; });
        __syncthreads();
    }

    if constexpr (Cp) {
        auto* out_keys = a.out_block_keys + static_cast<std::size_t>(q) * k;
        auto* out_ids  = a.out_block_ids ? (a.out_block_ids + static_cast<std::size_t>(q) * k) : nullptr;
        for (int i = tid; i < k; i += 512) {
            const Key kv = (i < n_kept) ? buf[i] : Key(0);
            out_keys[i]  = kv;
            if (out_ids && kv != 0ULL) { out_ids[i] = unpack_block_id(kv); }
        }
        if (a.out_block_counts && tid == 0) { a.out_block_counts[q] = n_kept; }
    } else {
        auto* ids = a.out_block_ids + static_cast<std::size_t>(q) * k;
        for (int i = tid; i < n_kept; i += 512) { ids[i] = unpack_block_id(buf[i]); }
        if (tid == 0) { a.out_block_counts[q] = n_kept; }
    }
}

// ============================================================================
// CP Cross-Rank Top-K Merge + Local Rank Ownership Filter (100% sm_70 clean)
// ============================================================================
template <int N>
__launch_bounds__(512) __global__
    void sparse_block_topk_merge_fast_kernel(const __grid_constant__ TopkMergeLaunchArgs a) {
    __shared__ TopKShared sm;
    __shared__ Key selected[512];
    const int tid = static_cast<int>(threadIdx.x);
    const int q   = static_cast<int>(blockIdx.x);
    Key keys[N];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        keys[r] = (r < static_cast<int>(a.cp_size) && tid < a.top_k)
                      ? a.gathered_keys[(static_cast<std::size_t>(r) * a.queries + q) * a.top_k + tid]
                      : Key(0);
    }
    const int n_sel = fast_select_topk<true>(
        keys, a.top_k, sm, [&](int idx, Key key) { selected[idx] = key; });
    __syncthreads();
    std::int32_t my_id = 0;
    bool owned         = false;
    if (tid < n_sel) {
        const std::uint32_t gg = static_cast<std::uint32_t>(unpack_block_id(selected[tid]));
        if (((gg / a.blocks_per_page) % a.cp_size) == a.cp_rank) {
            owned = true;
            my_id = static_cast<std::int32_t>(gg);
        }
    }
    const int pos = block_prefix_s32(owned ? 1 : 0, sm.sums);
    if (owned) { a.out_block_ids[static_cast<std::size_t>(q) * a.top_k + pos] = my_id; }
    if (tid == 511) { a.out_block_counts[q] = pos + (owned ? 1 : 0); }
}

__launch_bounds__(512) __global__
    void sparse_block_topk_merge_general_kernel(const __grid_constant__ TopkMergeLaunchArgs a) {
    __shared__ TopKShared sm;
    __shared__ Key buf[4096];
    const int tid = static_cast<int>(threadIdx.x);
    const int q   = static_cast<int>(blockIdx.x);
    int n_kept    = 0;
    int r         = 0;
    while (r < static_cast<int>(a.cp_size)) {
        int n = n_kept;
        while (r < static_cast<int>(a.cp_size) && n + a.top_k <= 4096) {
            const Key* src =
                a.gathered_keys + (static_cast<std::size_t>(r) * a.queries + q) * a.top_k;
            for (int i = tid; i < a.top_k; i += 512) { buf[n + i] = src[i]; }
            n += a.top_k;
            ++r;
        }
        __syncthreads();
        Key keys[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + j * 512;
            keys[j]       = idx < n ? buf[idx] : Key(0);
        }
        __syncthreads();
        n_kept = fast_select_topk<true>(keys, a.top_k, sm, [&](int idx, Key key) { buf[idx] = key; });
        __syncthreads();
    }
    int out_base = 0;
    for (int chunk = 0; chunk < n_kept; chunk += 512) {
        const int idx      = chunk + tid;
        std::int32_t my_id = 0;
        bool owned         = false;
        if (idx < n_kept) {
            const std::uint32_t gg = static_cast<std::uint32_t>(unpack_block_id(buf[idx]));
            if (((gg / a.blocks_per_page) % a.cp_size) == a.cp_rank) {
                owned = true;
                my_id = static_cast<std::int32_t>(gg);
            }
        }
        const int pos = block_prefix_s32(owned ? 1 : 0, sm.sums);
        if (owned) {
            a.out_block_ids[static_cast<std::size_t>(q) * a.top_k + out_base + pos] = my_id;
        }
        const int chunk_cnt = common::warp_reduce_add_s32((tid & 31) < 16 ? sm.sums[tid & 31] : 0);
        out_base += chunk_cnt;
        __syncthreads();
    }
    if (tid == 0) { a.out_block_counts[q] = out_base; }
}

} // namespace

void launch_sparse_block_indexer(IndexerLaunchArgs a, const common::ChipHardwareProfile& hw,
                                 int, cudaStream_t stream) {
    if (a.queries <= 0) { return; }
    const bool cp = (a.track.cp_size > 1U) || (a.out_block_keys != nullptr);

    if (a.geom.hadamard_keys) {
        prepare_index_query_kernel<<<idiv_up(a.queries * a.geom.index_heads, 4), 128, 0, stream>>>(
            a);
        CUDA_CHECK(cudaGetLastError());
    }

    const int max_s    = max_indexer_parts(a.geom.top_k);
    const int cap_slot = static_cast<int>(a.candidate_bytes / (sizeof(Key) * a.geom.top_k));
    a.sm_count         = hw.sm_count > 0 ? hw.sm_count : 80;
    a.pool             = std::max(1, std::min({a.queries * max_s, a.sm_count * 2, cap_slot}));

    const bool hmma_qsa = (a.geom.head_dim == 128 && a.geom.index_heads == 4 &&
                           !a.track.is_fp8 && a.track.blocks_per_page == 16);
    const bool hmma_kpool = (a.geom.head_dim == 128 && a.geom.index_heads == 32 &&
                             a.track.blocks_per_page == 16);

    auto run = [&]<bool Cp>() {
        indexer_plan_kernel<Cp><<<1, 512, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());

        if (hmma_qsa) {
            indexer_score_worker_kernel<4, false, false, Cp><<<a.pool, 256, 0, stream>>>(a);
        } else if (hmma_kpool) {
            if (a.geom.hadamard_keys) {
                indexer_score_worker_kernel<32, true, true, Cp><<<a.pool, 256, 0, stream>>>(a);
            } else if (a.track.is_fp8) {
                indexer_score_worker_kernel<32, true, false, Cp><<<a.pool, 256, 0, stream>>>(a);
            } else {
                indexer_score_worker_kernel<32, false, false, Cp><<<a.pool, 256, 0, stream>>>(a);
            }
        } else {
            if (a.track.is_fp8) {
                indexer_score_worker_kernel<0, true, false, Cp><<<a.pool, 256, 0, stream>>>(a);
            } else {
                indexer_score_worker_kernel<0, false, false, Cp><<<a.pool, 256, 0, stream>>>(a);
            }
        }
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(ninfer::pdl::launch_dependent(
            {dim3(static_cast<unsigned>(a.queries)), dim3(512), 0, stream},
            indexer_merge_kernel<Cp>, a));
    };

    if (cp) { run.template operator()<true>(); }
    else { run.template operator()<false>(); }
}

void launch_sparse_block_topk_merge(TopkMergeLaunchArgs a, cudaStream_t stream) {
    if (a.queries <= 0) { return; }
    const dim3 grid(static_cast<unsigned>(a.queries));
    if (a.top_k <= 512 && a.cp_size <= 16U) {
        if (a.cp_size == 1U) {
            sparse_block_topk_merge_fast_kernel<1><<<grid, 512, 0, stream>>>(a);
        } else if (a.cp_size == 2U) {
            sparse_block_topk_merge_fast_kernel<2><<<grid, 512, 0, stream>>>(a);
        } else if (a.cp_size <= 4U) {
            sparse_block_topk_merge_fast_kernel<4><<<grid, 512, 0, stream>>>(a);
        } else if (a.cp_size <= 8U) {
            sparse_block_topk_merge_fast_kernel<8><<<grid, 512, 0, stream>>>(a);
        } else {
            sparse_block_topk_merge_fast_kernel<16><<<grid, 512, 0, stream>>>(a);
        }
    } else {
        sparse_block_topk_merge_general_kernel<<<grid, 512, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100_attn
