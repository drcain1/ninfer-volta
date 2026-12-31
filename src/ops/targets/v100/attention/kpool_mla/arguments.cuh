#pragma once

#include "common/attention/kpool_mla_operands.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::v100_attn::kpool {

__device__ inline int segment(common::kpool::Batch a, int m) {
    if (!a.cu) { return m / a.tokens; }
    int lo = 0, hi = a.sequences;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (a.cu[mid] <= m) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

struct Work {
    int row, end, pools, tail, size;
};

struct Arguments {
    common::kpool::Batch batch;
    const __nv_bfloat16 *query, *latent;
    const void *key_up, *value_up;
    const std::uint8_t *key_scales, *value_scales;
    bool key_mxfp8, value_mxfp8;
    const std::uint8_t *latent_fp8, *latent_scales;
    const int *selection_rows, *ids, *counts, *ends;
    const std::uint32_t* tables;
    std::int64_t table_stride, begin;
    __nv_bfloat16 *mapped, *out;
    float *numerator, *maximum, *denominator, *lse;
    int width, splits, tile, pool, top, shift, cp_rank, cp_size, device;
    float scale;

    __device__ bool selection(int local, int& row) const {
        if (local >= width) { return false; }
        const int m = static_cast<int>(begin) + local;
        if (batch.valid && m % batch.tokens >= batch.valid[m / batch.tokens]) { return false; }
        row = selection_rows ? selection_rows[m] : m;
        return true;
    }

    __device__ int endpoint(int local, int row) const {
        return ends ? ends[row] : (batch.positions[begin + local] + 1);
    }

    __device__ bool active(int local) const {
        int row;
        if (!selection(local, row)) { return false; }
        if (counts[row]) { return true; }
        const int end      = endpoint(local, row);
        const int raw_tail = end & (pool - 1);
        if (!raw_tail) { return false; }
        if (cp_size == 1) { return true; }
        return (((static_cast<unsigned>(end - 1) >> shift) % static_cast<unsigned>(cp_size)) ==
                static_cast<unsigned>(cp_rank));
    }

    template <bool Cp = true>
    __device__ Work work(int local) const {
        int row;
        if (!selection(local, row)) { return {}; }
        const int end      = endpoint(local, row);
        const int n        = counts[row];
        const int raw_tail = end & (pool - 1);
        int tail           = raw_tail;
        if constexpr (Cp) {
            if (cp_size > 1 && raw_tail > 0) {
                const unsigned gp = static_cast<unsigned>(end - 1) >> shift;
                if ((gp % static_cast<unsigned>(cp_size)) != static_cast<unsigned>(cp_rank)) {
                    tail = 0;
                }
            }
        }
        return {row, end, n, tail, n * pool + tail};
    }

    __device__ int token(Work w, int i) const {
        const int block = i / pool;
        return block < w.pools
                   ? (ids[static_cast<std::int64_t>(w.row) * top + block] * pool + (i % pool))
                   : (w.end - w.tail + i - w.pools * pool);
    }

    template <bool Cp = true>
    __device__ std::uint64_t page_byte_offset(const std::uint32_t* table, int tok) const {
        const unsigned gp = static_cast<unsigned>(tok) >> shift;
        const unsigned lp = (Cp && cp_size > 1) ? (gp / static_cast<unsigned>(cp_size)) : gp;
        return static_cast<std::uint64_t>(__ldg(table + lp)) << 8;
    }

    __device__ int split_count(Work w, int tiles) const { return min(splits, tiles); }

    __device__ int split_count(Work w) const { return split_count(w, (w.size + tile - 1) / tile); }

    __device__ int partial(int local, int split, int head) const {
        return (local * splits + split) * 64 + head;
    }
};

} // namespace ninfer::ops::v100_attn::kpool
