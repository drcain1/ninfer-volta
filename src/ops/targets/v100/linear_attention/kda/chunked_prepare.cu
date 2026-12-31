#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/linear_attention/core/ragged_index.cuh"
#include "targets/v100/linear_attention/kda/chunked.cuh"

#include <algorithm>
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>

namespace ninfer::ops::v100::linear_attn::kda_chunk {
namespace {

struct alignas(256) KdaPrepareShared {
    union {
        float q_f[kChunkSize][kHeadDim];
        half kr_t_h[kHeadDim * kChunkSize];
    } u;
    float k_f[kChunkSize][kHeadDim];
    float prefix[kChunkSize][kHeadDim];
    float last[kHeadDim];
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
    float mqk[kChunkSize * kChunkSize];
    std::uint32_t ok_bits[kChunkSize];
};

static_assert(sizeof(KdaPrepareShared) <= 32768);

template <auto Kernel>
void ensure_max_shared_carveout(int dev) {
    static std::atomic<std::uint64_t> configured_mask{0};
    const auto bit = static_cast<unsigned>(dev) < 64U ? (std::uint64_t{1} << dev) : 0U;
    if (bit != 0U && (configured_mask.load(std::memory_order_acquire) & bit) != 0U) { return; }
    static std::mutex mu;
    const std::lock_guard lock(mu);
    if (bit != 0U && (configured_mask.load(std::memory_order_relaxed) & bit) != 0U) { return; }
    (void)cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (bit != 0U) { configured_mask.fetch_or(bit, std::memory_order_release); }
}

__device__ __forceinline__ float half_warp_sum_16(float v, unsigned mask16) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask16, v, off, 16);
    }
    return v;
}

// Pure sm_70 KDA BT=16 chunk prepare kernel.
// Computes exact FP32 lower-triangular Gram matrices via exp2_approx_ftz(G[r,d] - G[c,d])
// (always in (0, 1], eliminating FP16 exp2(-G) overflow) and packs per-row pow2-scaled
// FP16 kd_h, qd_h, and pre-transposed kr_t_h for Volta HMMA.884 consumption.
template <bool Normalize, bool Ragged>
__global__ __launch_bounds__(256, 3) void kda_chunk_prepare_kernel(
    const __grid_constant__ KdaKernelArgs args, KdaChunk16* __restrict__ kda_ws,
    std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
    const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* ragged_header,
    const common::RaggedChunkEntry* ragged_entries) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane >> 4;
    const int slane = lane & 15;
    const int row   = tid >> 4;
    const int col   = slane << 3;
    const unsigned mask16 = (sub == 0) ? 0x0000ffffU : 0xffff0000U;

    const int head        = static_cast<int>(blockIdx.x);
    const int local_chunk = static_cast<int>(blockIdx.y + blockIdx.z * gridDim.y);
    if (local_chunk >= win_chunk_count) { return; }

    int tok_start = 0;
    int tok_len   = 0;
    if constexpr (Ragged) {
        const int total_chunks = ragged_header->total_chunks;
        const int global_chunk = win_chunk_begin + local_chunk;
        if (global_chunk >= total_chunks) { return; }
        const auto entry      = find_ragged_chunk_entry(ragged_entries, ragged_header->num_chunked,
                                                        global_chunk);
        const int local_start = (global_chunk - entry.first_chunk) * kChunkSize;
        const int seg_len     = cu_seqlens[entry.segment + 1] - entry.token_begin;
        tok_start             = entry.token_begin + local_start;
        tok_len               = min(kChunkSize, seg_len - local_start);
    } else {
        (void)cu_seqlens;
        (void)ragged_header;
        (void)ragged_entries;
        const int global_chunk = win_chunk_begin + local_chunk;
        tok_start              = global_chunk * kChunkSize;
        if (tok_start >= args.width) { return; }
        tok_len = min(kChunkSize, args.width - tok_start);
    }

    __shared__ KdaPrepareShared sm;

    KdaChunk16* dst_pkt =
        kda_ws + static_cast<std::int64_t>(head) * win_chunk_count + local_chunk;

    const int group = args.value_heads / args.qk_heads;
    const int qh    = head / group;

    const auto* q_p    = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_p    = static_cast<const __nv_bfloat16*>(args.k);
    const auto* g_p    = static_cast<const __nv_bfloat16*>(args.g);
    const auto* beta_p = static_cast<const __nv_bfloat16*>(args.beta);

    // 1. Load raw BF16 q, k, g and compute normalized q/k + log2(alpha).
    float q[8]{};
    float k[8]{};
    float log2_a[8]{};
    if (row < tok_len) {
        const std::int64_t tc = static_cast<std::int64_t>(tok_start + row);
        const std::int64_t qo = (tc * args.qk_heads + qh) * kHeadDim + col;
        const std::int64_t go = (tc * args.value_heads + head) * kHeadDim + col;
        const uint4 qp        = common::load_vec<uint4>(q_p + qo);
        const uint4 kp        = common::load_vec<uint4>(k_p + qo);
        const uint4 gp        = common::load_vec<uint4>(g_p + go);
        const auto* qb        = reinterpret_cast<const __nv_bfloat16*>(&qp);
        const auto* kb        = reinterpret_cast<const __nv_bfloat16*>(&kp);
        const auto* gb        = reinterpret_cast<const __nv_bfloat16*>(&gp);
        const float4 db0      = common::load_vec<float4>(args.dt_bias + head * kHeadDim + col);
        const float4 db1      = common::load_vec<float4>(args.dt_bias + head * kHeadDim + col + 4);
        const float db[8]{db0.x, db0.y, db0.z, db0.w, db1.x, db1.y, db1.z, db1.w};
        const float a_scale   = expf(args.a_log[head]);
        const float lb_log2e  = args.lower_bound * common::kLog2E;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i]      = __bfloat162float(qb[i]);
            k[i]      = __bfloat162float(kb[i]);
            log2_a[i] = lb_log2e * common::sigmoid(a_scale * (__bfloat162float(gb[i]) + db[i]));
        }
    }
    if constexpr (Normalize) {
        float qs = 0.0F, ks = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = half_warp_sum_16(qs, mask16);
        ks             = half_warp_sum_16(ks, mask16);
        const float qi = rsqrtf(qs + common::kLinearQkL2NormEps);
        const float ki = rsqrtf(ks + common::kLinearQkL2NormEps);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] *= qi;
            k[i] *= ki;
        }
    }

    common::store_vec(sm.u.q_f[row] + col, make_float4(q[0], q[1], q[2], q[3]));
    common::store_vec(sm.u.q_f[row] + col + 4, make_float4(q[4], q[5], q[6], q[7]));
    common::store_vec(sm.k_f[row] + col, make_float4(k[0], k[1], k[2], k[3]));
    common::store_vec(sm.k_f[row] + col + 4, make_float4(k[4], k[5], k[6], k[7]));
    common::store_vec(sm.prefix[row] + col, make_float4(log2_a[0], log2_a[1], log2_a[2], log2_a[3]));
    common::store_vec(sm.prefix[row] + col + 4,
                      make_float4(log2_a[4], log2_a[5], log2_a[6], log2_a[7]));
    if (tid < kChunkSize) {
        const std::int64_t bo =
            static_cast<std::int64_t>(tok_start + (tid < tok_len ? tid : 0)) * args.value_heads +
            head;
        sm.beta[tid] = (tid < tok_len) ? common::sigmoid(__bfloat162float(beta_p[bo])) : 0.0F;
    }
    sm.lower[tid] = 0.0F;
    sm.mqk[tid]   = 0.0F;
    __syncthreads();

    // 2. Prefix sum of log2_alpha along time + publish gamma.
    if (tid < kHeadDim) {
        float acc = 0.0F;
#pragma unroll
        for (int r = 0; r < kChunkSize; ++r) {
            acc += sm.prefix[r][tid];
            sm.prefix[r][tid] = acc;
        }
        sm.last[tid]       = acc;
        dst_pkt->gamma[tid] = common::exp2_approx_ftz(acc);
    }
    __syncthreads();

    // 3. Exact FP32 lower-triangular Gram (136 pairs balanced 8/9 across 16 half-warps).
    auto compute_row_range = [&](int r, int c_beg, int c_end) {
        if (r >= tok_len) { return; }
        const float4 qr0 = common::load_vec<float4>(sm.u.q_f[r] + col);
        const float4 qr1 = common::load_vec<float4>(sm.u.q_f[r] + col + 4);
        const float4 kr0 = common::load_vec<float4>(sm.k_f[r] + col);
        const float4 kr1 = common::load_vec<float4>(sm.k_f[r] + col + 4);
        const float4 gr0 = common::load_vec<float4>(sm.prefix[r] + col);
        const float4 gr1 = common::load_vec<float4>(sm.prefix[r] + col + 4);
        const float qr[8]{qr0.x, qr0.y, qr0.z, qr0.w, qr1.x, qr1.y, qr1.z, qr1.w};
        const float kr[8]{kr0.x, kr0.y, kr0.z, kr0.w, kr1.x, kr1.y, kr1.z, kr1.w};
        const float gr[8]{gr0.x, gr0.y, gr0.z, gr0.w, gr1.x, gr1.y, gr1.z, gr1.w};
        const float br = sm.beta[r];

        for (int c = c_beg; c <= c_end; ++c) {
            const float4 kc0 = common::load_vec<float4>(sm.k_f[c] + col);
            const float4 kc1 = common::load_vec<float4>(sm.k_f[c] + col + 4);
            const float4 gc0 = common::load_vec<float4>(sm.prefix[c] + col);
            const float4 gc1 = common::load_vec<float4>(sm.prefix[c] + col + 4);
            const float kc[8]{kc0.x, kc0.y, kc0.z, kc0.w, kc1.x, kc1.y, kc1.z, kc1.w};
            const float gc[8]{gc0.x, gc0.y, gc0.z, gc0.w, gc1.x, gc1.y, gc1.z, gc1.w};
            float kk = 0.0F;
            float qk = 0.0F;
            if (r == c) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { qk = fmaf(qr[i], kc[i], qk); }
                qk = half_warp_sum_16(qk, mask16);
                if (slane == 0) { sm.mqk[r * kChunkSize + c] = qk; }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float kw = kc[i] * common::exp2_approx_ftz(gr[i] - gc[i]);
                    kk             = fmaf(kr[i], kw, kk);
                    qk             = fmaf(qr[i], kw, qk);
                }
                kk = half_warp_sum_16(kk, mask16);
                qk = half_warp_sum_16(qk, mask16);
                if (slane == 0) {
                    sm.lower[r * kChunkSize + c] = br * kk;
                    sm.mqk[r * kChunkSize + c]   = qk;
                }
            }
        }
    };

    if (sub == 0) {
        compute_row_range(warp, 0, warp);
        if (warp < 7) { compute_row_range(15 - warp, 0, 6 - warp); }
    } else {
        compute_row_range(15 - warp, 7 - warp, 15 - warp);
    }
    __syncthreads();

    // 4. Exact FP32 triangular inversion solve = (I + L)^{-1} diag(beta) + publish mqk/solve.
    {
        float val = (slane == row) ? 1.0F : 0.0F;
        for (int j = row; j > 0; --j) {
            const float coeff = __shfl_sync(mask16, val, j, 16);
            val               = fmaf(-coeff, sm.lower[j * kChunkSize + slane], val);
        }
        dst_pkt->solve[row * kChunkSize + slane] = val * sm.beta[slane];
        dst_pkt->mqk[tid]                        = sm.mqk[tid];
    }

    // 5. Per-row pow2-scaled FP16 packing of kd_h and qd_h -> direct swizzled global store.
    const float4 p0 = common::load_vec<float4>(sm.prefix[row] + col);
    const float4 p1 = common::load_vec<float4>(sm.prefix[row] + col + 4);
    const float gp[8]{p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};

    float kd[8];
    float qd[8];
    float max_kd    = 0.0F;
    float max_qd    = 0.0F;
    unsigned bad_kd = 0U;
    unsigned bad_qd = 0U;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = common::exp2_approx_ftz(gp[i]);
        kd[i]         = k[i] * d;
        qd[i]         = q[i] * d;
        max_kd        = fmaxf(max_kd, fabsf(kd[i]));
        max_qd        = fmaxf(max_qd, fabsf(qd[i]));
        if (!isfinite(kd[i])) { bad_kd = 1U; }
        if (!isfinite(qd[i])) { bad_qd = 1U; }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        max_kd = fmaxf(max_kd, __shfl_xor_sync(mask16, max_kd, o, 16));
        max_qd = fmaxf(max_qd, __shfl_xor_sync(mask16, max_qd, o, 16));
        bad_kd |= __shfl_xor_sync(mask16, bad_kd, o, 16);
        bad_qd |= __shfl_xor_sync(mask16, bad_qd, o, 16);
    }

    float sc_kd, inv_kd, sc_qd, inv_qd;
    bool ok_kd = false;
    bool ok_qd = false;
    pow2_norm(max_kd, sc_kd, inv_kd, ok_kd);
    pow2_norm(max_qd, sc_qd, inv_qd, ok_qd);
    ok_kd = ok_kd && (bad_kd == 0U);
    ok_qd = ok_qd && (bad_qd == 0U);

    __align__(16) half2 kd_h2[4];
    __align__(16) half2 qd_h2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kd_h2[i] = __floats2half2_rn(kd[2 * i] * sc_kd, kd[2 * i + 1] * sc_kd);
        qd_h2[i] = __floats2half2_rn(qd[2 * i] * sc_qd, qd[2 * i + 1] * sc_qd);
    }
    const int sw_col = swiz_d128(row, col);
    common::store_vec(dst_pkt->kd_h + row * kHeadDim + sw_col,
                      *reinterpret_cast<const uint4*>(kd_h2));
    common::store_vec(dst_pkt->qd_h + row * kHeadDim + sw_col,
                      *reinterpret_cast<const uint4*>(qd_h2));
    if (slane == 0) {
        dst_pkt->kd_row_inv[row] = inv_kd;
        dst_pkt->qd_row_inv[row] = inv_qd;
        sm.ok_bits[row]          = (ok_kd ? 1U : 0U) | (ok_qd ? 2U : 0U);
    }
    __syncthreads(); // sm.u.q_f is now dead; safe to stage sm.u.kr_t_h.

    // 6. Per-column pow2-scaled FP16 packing + swizzled transpose of kr_t_h[128][16].
    const float4 l0 = common::load_vec<float4>(sm.last + col);
    const float4 l1 = common::load_vec<float4>(sm.last + col + 4);
    const float gl[8]{l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};

    float kr[8];
    float max_kr    = 0.0F;
    unsigned bad_kr = 0U;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kr[i]  = k[i] * common::exp2_approx_ftz(gl[i] - gp[i]);
        max_kr = fmaxf(max_kr, fabsf(kr[i]));
        if (!isfinite(kr[i])) { bad_kr = 1U; }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        max_kr = fmaxf(max_kr, __shfl_xor_sync(mask16, max_kr, o, 16));
        bad_kr |= __shfl_xor_sync(mask16, bad_kr, o, 16);
    }
    float sc_kr, inv_kr;
    bool ok_kr = false;
    pow2_norm(max_kr, sc_kr, inv_kr, ok_kr);
    ok_kr = ok_kr && (bad_kr == 0U);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d                               = col + i;
        sm.u.kr_t_h[d * kChunkSize + swiz_k16(d, row)] = __float2half_rn(kr[i] * sc_kr);
    }
    if (slane == 0) {
        dst_pkt->kr_col_inv[row] = inv_kr;
        sm.ok_bits[row] |= (ok_kr ? 4U : 0U);
    }
    __syncthreads();

    // 7. Coalesced 128-bit publish of kr_t_h (4096 B = 256 uint4) + combined ok_flags.
    reinterpret_cast<uint4*>(dst_pkt->kr_t_h)[tid] =
        reinterpret_cast<const uint4*>(sm.u.kr_t_h)[tid];
    if (tid == 0) {
        std::uint32_t all_ok = 7U;
#pragma unroll
        for (int r = 0; r < kChunkSize; ++r) { all_ok &= sm.ok_bits[r]; }
        dst_pkt->ok_flags = all_ok;
    }
}

} // namespace

void launch_kda_chunk_prepare_internal(const KdaKernelArgs& args, KdaChunk16* kda_ws,
                                       std::int32_t win_chunk_begin, std::int32_t win_chunk_count,
                                       bool ragged, const std::int32_t* cu_seqlens,
                                       const common::RaggedChunkHeader* ragged_header,
                                       const common::RaggedChunkEntry* ragged_entries, int dev,
                                       cudaStream_t stream) {
    if (win_chunk_count <= 0) { return; }
    const int gy = std::min(win_chunk_count, 65535);
    const int gz = common::div_up(win_chunk_count, gy);
    const dim3 grid(static_cast<unsigned>(args.value_heads), static_cast<unsigned>(gy),
                    static_cast<unsigned>(gz));

    const auto run = [&]<bool Norm, bool RaggedFlag>() {
        ensure_max_shared_carveout<kda_chunk_prepare_kernel<Norm, RaggedFlag>>(dev);
        kda_chunk_prepare_kernel<Norm, RaggedFlag><<<grid, 256, 0, stream>>>(
            args, kda_ws, win_chunk_begin, win_chunk_count, cu_seqlens, ragged_header,
            ragged_entries);
        CUDA_CHECK(cudaGetLastError());
    };

    if (ragged) {
        if (args.normalize_qk) run.template operator()<true, true>();
        else run.template operator()<false, true>();
    } else {
        if (args.normalize_qk) run.template operator()<true, false>();
        else run.template operator()<false, false>();
    }
}

} // namespace ninfer::ops::v100::linear_attn::kda_chunk
