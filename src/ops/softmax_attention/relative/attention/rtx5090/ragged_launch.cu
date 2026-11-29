#include "core/platform.h"
#include "ops/softmax_attention/relative/attention/rtx5090/tiled.cuh"
#if NINFER_TARGET_V100
#    include "ops/softmax_attention/relative/attention/v100/hmma_tiled.cuh"
#endif

namespace ninfer::ops::relative {
namespace {

template <int Rows, int Heads = kGroup>
inline constexpr int kRaggedWarps = (Rows * Heads + 15) / 16;

template <bool Fp8, int Rows, int Keys, int Heads, bool RegisterBias = false>
using RaggedStorage =
    TileStorage<kRaggedWarps<Rows, Heads>, true, Fp8, Keys, Rows, Heads != 1, RegisterBias>;

__global__ void build_tiles(const int* prefix, int segments, RaggedTile* tiles, int count) {
    const auto i = blockIdx.x * std::uint64_t(blockDim.x) + threadIdx.x;
    if (i >= static_cast<unsigned>(count)) return;
    int lower = 0, upper = segments;
    const auto tile_begin = [&](int seq) { return ragged_tiles(prefix[seq], seq); };
    while (lower + 1 < upper) {
        const int mid = lower + (upper - lower) / 2;
        if (tile_begin(mid) <= i)
            lower = mid;
        else
            upper = mid;
    }
    const auto first = prefix[lower] + (i - tile_begin(lower)) * kRaggedRows;
    const int end    = prefix[lower + 1];
    tiles[i]         = {static_cast<int>(min(first, std::uint64_t(end))),
                first < static_cast<unsigned>(end) ? min(kRaggedRows, end - int(first)) : 0, lower,
                        prefix[lower]};
}

#if NINFER_TARGET_V100
template <bool Swa, bool Fp8, int Rows, int Heads>
__global__ __launch_bounds__(((Rows * Heads + 7) / 8) * 32,
                             ((Rows * Heads + 7) / 8) <= 3 ? 2 : 1)
void relative_ragged_v100_hmma(Query q, CacheView cache, int tokens, int tile_count,
                               const RaggedTile* tiles) {
    constexpr int QWarps = (Rows * Heads + 7) / 8;
    __shared__ v100_hmma::VoltaTileStorage<QWarps> storage;
    const int index = tile_count - 1 - int(blockIdx.x);
    const int first = index * kRaggedRows;
    const auto tile =
        tiles ? tiles[index] : RaggedTile{first, min(kRaggedRows, tokens - first), 0, 0};
    constexpr int HeadTiles = kHeads / Heads;
    const int offset        = Rows == kRaggedRows ? 0 : (int(blockIdx.y) / HeadTiles) * Rows;
    const int head          = Rows == kRaggedRows ? int(blockIdx.y) : int(blockIdx.y) % HeadTiles;
    const int count         = min(Rows, tile.count - offset);
    if (count <= 0) return;
    const auto start = std::int64_t(tile.first) + offset;
    volta_tiled_attention<Fp8, Swa, true, QWarps, true, Rows, Heads>(
        q, cache, tile.sequence, tile.sequence_first, start, count, count, head, 0, 1, {}, 0,
        storage);
}

template <bool Swa, bool Fp8>
__global__ __launch_bounds__(v100_prefill::kThreads, 1) void relative_ragged_v100_fast96x64(
    Query q, CacheView cache, int tokens, int tile_count, const RaggedTile* tiles) {
    extern __shared__ __align__(16) unsigned char raw_smem[];
    auto& storage   = *reinterpret_cast<v100_prefill::Storage96x64*>(raw_smem);
    const int index = tile_count - 1 - int(blockIdx.x);
    const int first = index * kRaggedRows;
    const auto tile =
        tiles ? tiles[index] : RaggedTile{first, min(kRaggedRows, tokens - first), 0, 0};
    constexpr int HeadTiles = kKvHeads;
    const int offset        = (int(blockIdx.y) / HeadTiles) * v100_prefill::kQRows;
    const int kvhead        = int(blockIdx.y) % HeadTiles;
    const int count         = min(v100_prefill::kQRows, tile.count - offset);
    if (count <= 0) return;
    const auto start = std::int64_t(tile.first) + offset;
    volta_prefill_relative_96x64<Fp8, Swa>(q, cache, tile.sequence, tile.sequence_first, start,
                                           count, count, kvhead, storage);
}
#endif

template <bool Swa, bool Fp8, int Rows, int Keys, int Heads, bool RegisterBias = false>
__global__ __launch_bounds__(kRaggedWarps<Rows, Heads> *
                             32) void relative_ragged(Query q, CacheView cache, int tokens,
                                                      int tile_count, const RaggedTile* tiles) {
    using Storage = RaggedStorage<Fp8, Rows, Keys, Heads, RegisterBias>;
    Storage* smem;
    if constexpr (Fp8 || sizeof(Storage) > 48 * 1024) {
        extern __shared__ __align__(16) unsigned char memory[];
        smem = reinterpret_cast<Storage*>(memory);
    } else {
        __shared__ Storage storage;
        smem = &storage;
    }
    const int index = tile_count - 1 - blockIdx.x;
    const int first = index * kRaggedRows;
    const auto tile =
        tiles ? tiles[index] : RaggedTile{first, min(kRaggedRows, tokens - first), 0, 0};
    constexpr int HeadTiles = kHeads / Heads;
    const int offset        = Rows == kRaggedRows ? 0 : (blockIdx.y / HeadTiles) * Rows;
    const int head          = Rows == kRaggedRows ? blockIdx.y : blockIdx.y % HeadTiles;
    const int count         = min(Rows, tile.count - offset);
    if (count <= 0) return;
    constexpr int Warps = kRaggedWarps<Rows, Heads>;
    const auto start    = std::int64_t(tile.first) + offset;
    if constexpr (RegisterBias) {
        // Inspect device positions so graph replay can still use irregular inputs.
        const std::int64_t low = q.positions[start];
        const bool consecutive =
            low >= 0 && low + count - 1 <= position_limit<Swa>(cache) &&
            (threadIdx.x >= count || q.positions[start + threadIdx.x] == low + threadIdx.x);
        if (__syncthreads_and(consecutive)) {
            tiled_attention<Fp8, Swa, true, Warps, Warps * 32, true, Keys, Rows, Heads,
                            RegisterBias, true>(q, cache, tile.sequence, tile.sequence_first, start,
                                                count, count, head, 0, 1, {}, 0, *smem);
            return;
        }
    }
    tiled_attention<Fp8, Swa, true, Warps, Warps * 32, true, Keys, Rows, Heads, RegisterBias>(
        q, cache, tile.sequence, tile.sequence_first, start, count, count, head, 0, 1, {}, 0,
        *smem);
}

} // namespace

void launch_ragged(Query q, CacheView cache, bool swa, KvCacheStorage storage, const int* prefix,
                   int tokens, int segments, RaggedTile* descriptors, int tiles, int sms,
                   cudaStream_t stream) {
    if (descriptors) {
        build_tiles<<<(unsigned(tiles) + 127) / 128, 128, 0, stream>>>(prefix, segments,
                                                                       descriptors, tiles);
        CUDA_CHECK(cudaGetLastError());
    }
    const bool fp8    = storage == KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
    const auto launch = [&]<bool Swa, bool Fp8>() {
#if NINFER_TARGET_V100
        const auto submit_v100 = [&]<int Rows, int Heads>() {
            static_assert(kRaggedRows % Rows == 0);
            constexpr int QWarps = (Rows * Heads + 7) / 8;
            const dim3 grid(tiles, (kHeads / Heads) * (kRaggedRows / Rows));
            relative_ragged_v100_hmma<Swa, Fp8, Rows, Heads>
                <<<grid, QWarps * 32, 0, stream>>>(q, cache, tokens, tiles, descriptors);
        };
        // Small prefill uses 1 head per CTA (2 warps, 96 CTAs per 64-tok tile -> full 80-SM fill);
        // medium-to-long prefill uses 12-warp 96x64 (Rows=32, Heads=3, Bc=64, 73 KiB dynamic SMEM).
        if (std::int64_t(tiles) * kKvHeads * (kRaggedRows / v100_prefill::kQRows) >= sms) {
            constexpr int kSmemBytes     = int(sizeof(v100_prefill::Storage96x64));
            static const bool configured = []() {
                cudaFuncSetAttribute(relative_ragged_v100_fast96x64<Swa, Fp8>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
                cudaFuncSetAttribute(relative_ragged_v100_fast96x64<Swa, Fp8>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                return true;
            }();
            (void)configured;
            const dim3 grid(tiles, kKvHeads * (kRaggedRows / v100_prefill::kQRows));
            relative_ragged_v100_fast96x64<Swa, Fp8>
                <<<grid, v100_prefill::kThreads, kSmemBytes, stream>>>(q, cache, tokens, tiles,
                                                                       descriptors);
        } else if (std::int64_t(tiles) * kKvHeads * (kRaggedRows / 16) < sms) {
            submit_v100.template operator()<16, 1>();
        } else {
            submit_v100.template operator()<16, kGroup>();
        }
#else
        const auto submit = [&]<int Rows, int Keys, int Heads, bool RegisterBias = false>() {
            static_assert(kRaggedRows % Rows == 0);
            constexpr int bytes  = sizeof(RaggedStorage<Fp8, Rows, Keys, Heads, RegisterBias>);
            constexpr int shared = Fp8 || bytes > 48 * 1024 ? bytes : 0;
            const dim3 grid(tiles, kHeads / Heads * (kRaggedRows / Rows));
            if constexpr (shared > 48 * 1024)
                CUDA_CHECK(
                    cudaFuncSetAttribute(relative_ragged<Swa, Fp8, Rows, Keys, Heads, RegisterBias>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
            relative_ragged<Swa, Fp8, Rows, Keys, Heads, RegisterBias>
                <<<grid, kRaggedWarps<Rows, Heads> * 32, shared, stream>>>(q, cache, tokens, tiles,
                                                                           descriptors);
        };
        if constexpr (Fp8) {
            if constexpr (!Swa) {
                // Long paged histories benefit from more query reuse once the
                // wider tiles supply at least two waves of independent CTAs.
                if (std::int64_t(tokens) * kKvHeads >= 2 * std::int64_t(sms) * 32) {
                    submit.template operator()<32, 32, kGroup>();
                    return;
                }
            }
            submit.template operator()<16, 32, kGroup>();
        } else {
            // Long Full tiles spend most of their time beyond the support of the relative
            // bias. Keep their streaming path, and retain grouped tiles for very small grids.
            const int min_independent_ctas = Swa ? sms / (2 * kGroup) : sms;
            if (std::int64_t(tiles) * kHeads < min_independent_ctas) {
                submit.template operator()<16, 64, kGroup>();
            } else if (Swa || std::int64_t(cache.stride) * kPagedKVPageSize <= 8 * kExtent) {
                submit.template operator()<kRaggedRows, kKeyTile, 1, true>();
            } else {
                submit.template operator()<kRaggedRows, kKeyTile, 1>();
            }
        }
#endif
    };
    if (swa) {
        if (fp8)
            launch.template operator()<true, true>();
        else
            launch.template operator()<true, false>();
    } else {
        if (fp8)
            launch.template operator()<false, true>();
        else
            launch.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::relative
