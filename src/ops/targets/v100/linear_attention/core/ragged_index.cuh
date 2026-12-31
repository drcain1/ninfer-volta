#pragma once

#include "common/linear_attention/planner.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::v100::linear_attn {

void launch_build_ragged_chunk_index(const std::int32_t* cu_seqlens, std::int32_t num_seqs,
                                     std::int32_t first_chunked, std::int32_t chunk_size,
                                     common::RaggedChunkHeader* header,
                                     std::int32_t* short_segments,
                                     common::RaggedChunkEntry* chunked_entries,
                                     cudaStream_t stream);

#if defined(__CUDACC__)
__device__ __forceinline__ int find_ragged_chunk_index(const common::RaggedChunkEntry* entries,
                                                       std::int32_t num_chunked,
                                                       std::int32_t global_chunk) {
    std::int32_t lo = 0;
    std::int32_t hi = num_chunked;
    while (lo + 1 < hi) {
        const std::int32_t mid = lo + ((hi - lo) >> 1);
        if (entries[mid].first_chunk <= global_chunk) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ common::RaggedChunkEntry
find_ragged_chunk_entry(const common::RaggedChunkEntry* entries, std::int32_t num_chunked,
                        std::int32_t global_chunk) {
    return entries[find_ragged_chunk_index(entries, num_chunked, global_chunk)];
}
#endif

} // namespace ninfer::ops::v100::linear_attn
