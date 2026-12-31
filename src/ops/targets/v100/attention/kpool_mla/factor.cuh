#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/kpool_mla/arguments.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::v100_attn::kpool {

// Decode one factor element (BF16 or MXFP8 G32 UE8M0) at logical offset (head, row, col)
// where weights layout is always [64, 256, 512]:
//   Key=true  (U_K): row = k in [0..255], col = m in [0..511]
//   Key=false (U_V): row = m in [0..255], col = k in [0..511]
template <bool Key, bool Mxfp8>
__device__ __forceinline__ float load_factor_elem(const Arguments& a, int head, int m, int k) {
    const int row           = Key ? k : m;
    const int col           = Key ? m : k;
    const std::size_t off   = (static_cast<std::size_t>(head) * 256 + row) * 512 + col;
    if constexpr (Mxfp8) {
        const auto* codes = static_cast<const std::uint8_t*>(Key ? a.key_up : a.value_up);
        const auto* scs   = Key ? a.key_scales : a.value_scales;
        return v100::decode_e4m3_f32(codes[off]) * common::ue8m0_to_float(scs[off >> 5]);
    } else {
        const auto* w = static_cast<const __nv_bfloat16*>(Key ? a.key_up : a.value_up);
        return __bfloat162float(__ldg(w + off));
    }
}

// Fast bandwidth-bound GEMV path for narrow batches (width <= 4):
// 1 CTA = 4 warps = 128 threads, handles 4 output rows m0..m0+3 for 1 head across width queries.
template <bool Key, bool Mxfp8>
__launch_bounds__(128, 4) __global__
    void mla_factor_gemv_kernel(const __grid_constant__ Arguments a) {
    constexpr int Outputs   = Key ? 512 : 256;
    constexpr int Reduction = Key ? 256 : 512;
    const int head          = static_cast<int>(blockIdx.y);
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int m             = static_cast<int>(blockIdx.x) * 4 + warp;
    if (m >= Outputs) { return; }

    __shared__ float s_x[4][Reduction];
    __shared__ int s_live[4];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < a.width) { s_live[tid] = a.active(tid) ? 1 : 0; }
    __syncthreads();

    for (int q = 0; q < a.width; ++q) {
        if (!s_live[q]) { continue; }
        const __nv_bfloat16* src =
            Key ? (a.query + ((a.begin + q) * 64 + head) * 256)
                : (a.mapped + (static_cast<std::int64_t>(q) * 64 + head) * 512);
        for (int k = tid; k < Reduction; k += 128) { s_x[q][k] = __bfloat162float(__ldg(src + k)); }
    }
    __syncthreads();

    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int k = lane; k < Reduction; k += 32) {
        const float w = load_factor_elem<Key, Mxfp8>(a, head, m, k);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < a.width && s_live[q]) { acc[q] = fmaf(w, s_x[q][k], acc[q]); }
        }
    }
    for (int q = 0; q < a.width; ++q) {
        const float sum = common::warp_sum<32>(acc[q]);
        if (lane == 0) {
            if constexpr (Key) {
                if (s_live[q]) {
                    a.mapped[(static_cast<std::int64_t>(q) * 64 + head) * 512 + m] =
                        __float2bfloat16_rn(sum);
                }
            } else {
                a.out[((a.begin + q) * 64 + head) * 256 + m] =
                    s_live[q] ? __float2bfloat16_rn(sum) : __float2bfloat16_rn(0.0F);
            }
        }
    }
}

// Native Volta HMMA.884 GEMM path for verify/prefill (width >= 5):
//   M_TILE = 32 (4 warps x 8 output rows), Q_TILE = 32 (4 quadpairs x 8 queries), K_TILE = 32.
//   Exact per-K-tile Pow2Scale on W and X -> zero FP16 overflow/underflow, 5 KiB SMEM, zero spills!
template <bool Key, bool Mxfp8>
__launch_bounds__(128, 4) __global__
    void mla_factor_hmma_kernel(const __grid_constant__ Arguments a) {
    constexpr int Outputs   = Key ? 512 : 256;
    constexpr int Reduction = Key ? 256 : 512;
    constexpr int MTile     = 32;
    constexpr int QTile     = 32;
    constexpr int KTile     = 32;

    const int head      = static_cast<int>(blockIdx.y);
    const int m_tiles   = Outputs / MTile;
    const int q_block   = static_cast<int>(blockIdx.x) / m_tiles;
    const int m_block   = static_cast<int>(blockIdx.x) - q_block * m_tiles;
    const int m0        = m_block * MTile;
    const int q0        = q_block * QTile;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    __shared__ int s_live[QTile];
    const bool my_live = (tid < QTile) && a.active(q0 + tid);
    if (tid < QTile) { s_live[tid] = my_live ? 1 : 0; }
    if (!__syncthreads_or(my_live)) {
        if constexpr (!Key) {
            for (int i = tid; i < QTile * MTile; i += 128) {
                const int lq = i / MTile;
                const int lm = i - lq * MTile;
                if (q0 + lq < a.width) {
                    a.out[((a.begin + q0 + lq) * 64 + head) * 256 + m0 + lm] =
                        __float2bfloat16_rn(0.0F);
                }
            }
        }
        return;
    }

    __shared__ __align__(16) __half s_w[MTile * KTile];
    __shared__ __align__(16) __half s_x[QTile * KTile];
    __shared__ float s_w_amax[4];
    __shared__ float s_x_amax[4];

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int k_local  = qp * 8 + a_row;

    float acc[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

    for (int k0 = 0; k0 < Reduction; k0 += KTile) {
        // 1. Measure W & X tile amax in registers (8 elements per thread for 32x32=1024)
        float w_vals[8], x_vals[8];
        float lw_amax = 0.0F, lx_amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + j * 128;
            const int r   = idx >> 5;
            const int c   = idx & 31;
            const float wv = load_factor_elem<Key, Mxfp8>(a, head, m0 + r, k0 + c);
            w_vals[j]      = wv;
            lw_amax        = fmaxf(lw_amax, fabsf(wv));

            float xv = 0.0F;
            if (s_live[r]) {
                const __nv_bfloat16* src =
                    Key ? (a.query + ((a.begin + q0 + r) * 64 + head) * 256)
                        : (a.mapped + (static_cast<std::int64_t>(q0 + r) * 64 + head) * 512);
                xv = __bfloat162float(__ldg(src + k0 + c));
            }
            x_vals[j] = xv;
            lx_amax   = fmaxf(lx_amax, fabsf(xv));
        }
        lw_amax = common::warp_max<32>(lw_amax);
        lx_amax = common::warp_max<32>(lx_amax);
        if (lane == 0) {
            s_w_amax[warp] = lw_amax;
            s_x_amax[warp] = lx_amax;
        }
        __syncthreads();

        const float tw_amax = fmaxf(fmaxf(s_w_amax[0], s_w_amax[1]), fmaxf(s_w_amax[2], s_w_amax[3]));
        const float tx_amax = fmaxf(fmaxf(s_x_amax[0], s_x_amax[1]), fmaxf(s_x_amax[2], s_x_amax[3]));
        const Pow2Scale ws  = make_pow2_scale(tw_amax);
        const Pow2Scale xs  = make_pow2_scale(tx_amax);

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + j * 128;
            s_w[idx]      = __float2half_rn(w_vals[j] * ws.scale);
            s_x[idx]      = __float2half_rn(x_vals[j] * xs.scale);
        }
        __syncthreads();

        float tile_c[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        const __half* w_row_ptr = s_w + (warp * 8 + a_row) * KTile;
        const __half* x_row_ptr = s_x + k_local * KTile;
#pragma unroll
        for (int kk = 0; kk < KTile; kk += 4) {
            const uint2 wf = *reinterpret_cast<const uint2*>(w_row_ptr + kk);
            const uint2 xf = *reinterpret_cast<const uint2*>(x_row_ptr + kk);
            hmma_row_col(tile_c, wf.x, wf.y, xf.x, xf.y);
        }
        const float prod_inv = ws.inv * xs.inv;
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[i] = fmaf(tile_c[i], prod_inv, acc[i]); }
        __syncthreads();
    }

    // Store output: row = m0 + warp*8 + lane_row (+2 for i&2), col = q0 + qp*8 + (i&4) + (lane&2) + (i&1)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int lm = warp * 8 + lane_row + ((i & 2) ? 2 : 0);
        const int lq = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
        const int q  = q0 + lq;
        if (q >= a.width) { continue; }
        if constexpr (Key) {
            if (s_live[lq]) {
                a.mapped[(static_cast<std::int64_t>(q) * 64 + head) * 512 + m0 + lm] =
                    __float2bfloat16_rn(acc[i]);
            }
        } else {
            a.out[((a.begin + q) * 64 + head) * 256 + m0 + lm] =
                s_live[lq] ? __float2bfloat16_rn(acc[i]) : __float2bfloat16_rn(0.0F);
        }
    }
}

template <bool Key>
inline void launch_mla_factor(const Arguments& a, cudaStream_t stream) {
    constexpr int Outputs = Key ? 512 : 256;
    const bool mxfp8      = Key ? a.key_mxfp8 : a.value_mxfp8;
    if (a.width <= 4) {
        const dim3 grid(static_cast<unsigned>(Outputs / 4), 64U, 1U);
        if (mxfp8) { mla_factor_gemv_kernel<Key, true><<<grid, 128, 0, stream>>>(a); }
        else { mla_factor_gemv_kernel<Key, false><<<grid, 128, 0, stream>>>(a); }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>(((a.width + 31) / 32) * (Outputs / 32)), 64U, 1U);
    if (mxfp8) { mla_factor_hmma_kernel<Key, true><<<grid, 128, 0, stream>>>(a); }
    else { mla_factor_hmma_kernel<Key, false><<<grid, 128, 0, stream>>>(a); }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100_attn::kpool
