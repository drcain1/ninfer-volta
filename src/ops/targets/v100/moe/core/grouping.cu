#include "targets/v100/moe/core/grouping.cuh"

#include "cuda_bridge.h"

#include <algorithm>
#include <cstddef>

namespace ninfer::ops::v100::moe {
namespace {

__global__ void clear_counts_and_meta_kernel(std::int32_t* counts, std::int32_t* cursors,
                                             std::int32_t* meta, std::int32_t experts) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx <= experts) {
        counts[idx]  = 0;
        cursors[idx] = 0;
    }
    if (idx < 8) { meta[idx] = 0; }
}

__global__ void count_routes_kernel(const std::int32_t* __restrict__ route_ids,
                                    std::int32_t tokens, std::int32_t top_k,
                                    DeviceSubset subset, DeviceValidity validity,
                                    MoeHitCounter hit_counter,
                                    std::int32_t* __restrict__ counts) {
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    const std::int32_t live  = validity.live_tokens(tokens);
    const std::int32_t total = live * top_k;
    std::uint32_t* hits      = nullptr;
    if (hit_counter.base) {
        const std::uint32_t bank = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
        hits = hit_counter.base + static_cast<std::size_t>(bank) * hit_counter.bank_stride;
    }
    for (int a = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); a < total;
         a += static_cast<int>(gridDim.x * blockDim.x)) {
        const std::int32_t t = a / top_k;
        if (!validity.column_valid(t)) { continue; }
        const std::int32_t e = route_ids[a];
        if (!subset.valid_route(e)) { continue; }
        if (hits) { atomicAdd(&hits[e], 1U); }
        if (!subset.selects_valid(e, t)) { continue; }
        atomicAdd(&counts[e], 1);
    }
}

__global__ void scan_and_build_jobs_kernel(const std::int32_t* __restrict__ counts,
                                           std::int32_t* __restrict__ offsets,
                                           std::int32_t* __restrict__ job_experts,
                                           std::int32_t* __restrict__ job_starts,
                                           std::int32_t* __restrict__ job_counts,
                                           std::int32_t* __restrict__ meta,
                                           std::int32_t experts, std::int32_t tile_n) {
    constexpr int kThreads = 256;
    __shared__ std::int32_t s_cnt[kThreads];
    __shared__ std::int32_t s_job[kThreads];
    __shared__ std::int32_t s_warp_cnt[8];
    __shared__ std::int32_t s_warp_job[8];
    __shared__ std::int32_t s_carry_off;
    __shared__ std::int32_t s_carry_job;
    __shared__ std::int32_t s_active;
    __shared__ std::int32_t s_max_load;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_carry_off = 0;
        s_carry_job = 0;
        s_active    = 0;
        s_max_load  = 0;
    }
    __syncthreads();

    for (int base = 0; base < experts; base += kThreads) {
        const int e          = base + tid;
        const std::int32_t c = (e < experts) ? counts[e] : 0;
        const std::int32_t j = (tile_n > 0) ? ((c + tile_n - 1) / tile_n) : 0;

        std::int32_t wc = c;
        std::int32_t wj = j;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, d);
            const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, wj, d);
            if (lane >= d) {
                wc += pc;
                wj += pj;
            }
        }
        s_cnt[tid] = wc;
        s_job[tid] = wj;
        if (lane == 31) {
            s_warp_cnt[warp] = wc;
            s_warp_job[warp] = wj;
        }
        __syncthreads();

        if (warp == 0) {
            std::int32_t vc = (lane < 8) ? s_warp_cnt[lane] : 0;
            std::int32_t vj = (lane < 8) ? s_warp_job[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, vc, d);
                const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, vj, d);
                if (lane >= d) {
                    vc += pc;
                    vj += pj;
                }
            }
            if (lane < 8) {
                s_warp_cnt[lane] = vc;
                s_warp_job[lane] = vj;
            }
        }
        __syncthreads();

        const std::int32_t warp_c_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const std::int32_t warp_j_off = (warp > 0) ? s_warp_job[warp - 1] : 0;
        const std::int32_t ex_off     = s_carry_off + warp_c_off + (s_cnt[tid] - c);
        const std::int32_t ex_job     = s_carry_job + warp_j_off + (s_job[tid] - j);

        if (e < experts) {
            offsets[e] = ex_off;
            for (int k = 0; k < j; ++k) {
                const std::int32_t jb  = ex_job + k;
                const std::int32_t rem = c - k * tile_n;
                job_experts[jb]        = e;
                job_starts[jb]         = ex_off + k * tile_n;
                job_counts[jb]         = rem < tile_n ? rem : tile_n;
            }
            if (c > 0) {
                atomicAdd(&s_active, 1);
                atomicMax(&s_max_load, c);
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_carry_off += s_warp_cnt[7];
            s_carry_job += s_warp_job[7];
        }
        __syncthreads();
    }

    if (tid == 0) {
        offsets[experts] = s_carry_off;
        meta[0]          = s_carry_job;
        meta[1]          = s_carry_off;
        meta[2]          = s_active;
        meta[3]          = s_max_load;
    }
}

__global__ void scatter_routes_kernel(const std::int32_t* __restrict__ route_ids,
                                      const float* __restrict__ route_weights,
                                      std::int32_t tokens, std::int32_t top_k,
                                      DeviceSubset subset, DeviceValidity validity,
                                      const std::int32_t* __restrict__ offsets,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ sorted_assign,
                                      std::int32_t* __restrict__ sorted_tokens,
                                      float* __restrict__ sorted_weights,
                                      std::int32_t* __restrict__ assign_to_packed) {
    const std::int32_t live  = validity.live_tokens(tokens);
    const std::int32_t total = live * top_k;
    for (int a = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); a < total;
         a += static_cast<int>(gridDim.x * blockDim.x)) {
        const std::int32_t t = a / top_k;
        if (!validity.column_valid(t)) {
            if (assign_to_packed) { assign_to_packed[a] = -1; }
            continue;
        }
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) {
            if (assign_to_packed) { assign_to_packed[a] = -1; }
            continue;
        }
        const int rank         = (offsets[e + 1] - offsets[e] == live) ? t : atomicAdd(&cursors[e], 1);
        const std::int32_t pos = offsets[e] + rank;
        sorted_assign[pos]     = a;
        sorted_tokens[pos]     = t;
        sorted_weights[pos]    = route_weights[a];
        if (assign_to_packed) { assign_to_packed[a] = pos; }
    }
    if (assign_to_packed) {
        const int full_a = tokens * top_k;
        for (int a = total + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); a < full_a;
             a += static_cast<int>(gridDim.x * blockDim.x)) {
            assign_to_packed[a] = -1;
        }
    }
}

__global__ void moe_group_single_block_kernel(const std::int32_t* route_ids,
                                              const float* route_weights, std::int32_t tokens,
                                              std::int32_t experts, std::int32_t top_k,
                                              std::int32_t tile_n, DeviceSubset subset,
                                              DeviceValidity validity, MoeHitCounter hit_counter,
                                              GroupedRoutingBuffers buf) {
    constexpr int kThreads = 256;
    extern __shared__ std::int32_t s_dyn[];
    std::int32_t* s_counts  = s_dyn;
    std::int32_t* s_offsets = s_counts + experts;
    std::int32_t* s_ranks   = s_offsets + experts;

    __shared__ std::int32_t s_cnt[kThreads];
    __shared__ std::int32_t s_job[kThreads];
    __shared__ std::int32_t s_warp_cnt[8];
    __shared__ std::int32_t s_warp_job[8];
    __shared__ std::int32_t s_carry_off;
    __shared__ std::int32_t s_carry_job;
    __shared__ std::int32_t s_active;
    __shared__ std::int32_t s_max_load;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < experts; e += kThreads) { s_counts[e] = 0; }
    if (tid == 0) {
        s_carry_off = 0;
        s_carry_job = 0;
        s_active    = 0;
        s_max_load  = 0;
    }
    __syncthreads();

    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    const std::int32_t live  = validity.live_tokens(tokens);
    const std::int32_t total = live * top_k;
    std::uint32_t* hits      = nullptr;
    if (hit_counter.base) {
        const std::uint32_t bank = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
        hits = hit_counter.base + static_cast<std::size_t>(bank) * hit_counter.bank_stride;
    }

    for (int a = tid; a < total; a += kThreads) {
        const std::int32_t t = a / top_k;
        std::int32_t rk      = -1;
        if (validity.column_valid(t)) {
            const std::int32_t e = route_ids[a];
            if (subset.valid_route(e)) {
                if (hits) { atomicAdd(&hits[e], 1U); }
                if (subset.selects_valid(e, t)) { rk = atomicAdd(&s_counts[e], 1); }
            }
        }
        s_ranks[a] = rk;
    }
    __syncthreads();

    for (int base = 0; base < experts; base += kThreads) {
        const int e          = base + tid;
        const std::int32_t c = (e < experts) ? s_counts[e] : 0;
        const std::int32_t j = (tile_n > 0) ? ((c + tile_n - 1) / tile_n) : 0;

        std::int32_t wc = c;
        std::int32_t wj = j;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, d);
            const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, wj, d);
            if (lane >= d) {
                wc += pc;
                wj += pj;
            }
        }
        s_cnt[tid] = wc;
        s_job[tid] = wj;
        if (lane == 31) {
            s_warp_cnt[warp] = wc;
            s_warp_job[warp] = wj;
        }
        __syncthreads();

        if (warp == 0) {
            std::int32_t vc = (lane < 8) ? s_warp_cnt[lane] : 0;
            std::int32_t vj = (lane < 8) ? s_warp_job[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, vc, d);
                const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, vj, d);
                if (lane >= d) {
                    vc += pc;
                    vj += pj;
                }
            }
            if (lane < 8) {
                s_warp_cnt[lane] = vc;
                s_warp_job[lane] = vj;
            }
        }
        __syncthreads();

        const std::int32_t warp_c_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const std::int32_t warp_j_off = (warp > 0) ? s_warp_job[warp - 1] : 0;
        const std::int32_t ex_off     = s_carry_off + warp_c_off + (s_cnt[tid] - c);
        const std::int32_t ex_job     = s_carry_job + warp_j_off + (s_job[tid] - j);

        if (e < experts) {
            s_offsets[e]   = ex_off;
            buf.counts[e]  = c;
            buf.offsets[e] = ex_off;
            for (int k = 0; k < j; ++k) {
                const std::int32_t jb  = ex_job + k;
                const std::int32_t rem = c - k * tile_n;
                buf.job_experts[jb]    = e;
                buf.job_starts[jb]     = ex_off + k * tile_n;
                buf.job_counts[jb]     = rem < tile_n ? rem : tile_n;
            }
            if (c > 0) {
                atomicAdd(&s_active, 1);
                atomicMax(&s_max_load, c);
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_carry_off += s_warp_cnt[7];
            s_carry_job += s_warp_job[7];
        }
        __syncthreads();
    }

    if (tid == 0) {
        buf.counts[experts]  = 0;
        buf.offsets[experts] = s_carry_off;
        buf.meta[0]          = s_carry_job;
        buf.meta[1]          = s_carry_off;
        buf.meta[2]          = s_active;
        buf.meta[3]          = s_max_load;
    }

    for (int a = tid; a < total; a += kThreads) {
        const std::int32_t rk = s_ranks[a];
        if (rk >= 0) {
            const std::int32_t e    = route_ids[a];
            const std::int32_t pos  = s_offsets[e] + (s_counts[e] == live ? a / top_k : rk);
            buf.sorted_assign[pos]  = a;
            buf.sorted_tokens[pos]  = a / top_k;
            buf.sorted_weights[pos] = route_weights[a];
            if (buf.assign_to_packed) { buf.assign_to_packed[a] = pos; }
        } else if (buf.assign_to_packed) {
            buf.assign_to_packed[a] = -1;
        }
    }
    if (buf.assign_to_packed) {
        const int full_a = tokens * top_k;
        for (int a = total + tid; a < full_a; a += kThreads) { buf.assign_to_packed[a] = -1; }
    }
}

} // namespace

void launch_moe_grouping(const std::int32_t* route_ids, const float* route_weights,
                         std::int32_t tokens, std::int32_t experts, std::int32_t top_k,
                         std::int32_t tile_n, DeviceSubset subset, DeviceValidity validity,
                         MoeHitCounter hit_counter, GroupedRoutingBuffers buf,
                         cudaStream_t stream) {
    constexpr int kThr         = 256;
    const std::int64_t total_a = static_cast<std::int64_t>(tokens) * top_k;
    const std::size_t dyn_smem =
        (static_cast<std::size_t>(experts) * 2U + static_cast<std::size_t>(total_a)) *
        sizeof(std::int32_t);
    if (experts > 0 && dyn_smem <= 40U * 1024U) {
        moe_group_single_block_kernel<<<1, kThr, dyn_smem, stream>>>(
            route_ids, route_weights, tokens, experts, top_k, tile_n, subset, validity,
            hit_counter, buf);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int clear_blocks = (experts + 1 + kThr - 1) / kThr;
    clear_counts_and_meta_kernel<<<clear_blocks, kThr, 0, stream>>>(buf.counts, buf.cursors,
                                                                    buf.meta, experts);
    CUDA_CHECK(cudaGetLastError());

    const int route_blocks = static_cast<int>(
        std::min<std::int64_t>((total_a + kThr - 1) / kThr, 65535));
    if (route_blocks > 0) {
        count_routes_kernel<<<route_blocks, kThr, 0, stream>>>(
            route_ids, tokens, top_k, subset, validity, hit_counter, buf.counts);
        CUDA_CHECK(cudaGetLastError());
    }

    scan_and_build_jobs_kernel<<<1, kThr, 0, stream>>>(buf.counts, buf.offsets, buf.job_experts,
                                                       buf.job_starts, buf.job_counts, buf.meta,
                                                       experts, tile_n);
    CUDA_CHECK(cudaGetLastError());

    if (route_blocks > 0) {
        scatter_routes_kernel<<<route_blocks, kThr, 0, stream>>>(
            route_ids, route_weights, tokens, top_k, subset, validity, buf.offsets, buf.cursors,
            buf.sorted_assign, buf.sorted_tokens, buf.sorted_weights, buf.assign_to_packed);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::v100::moe
