#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "targets/v100/moe/core/types.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::v100::moe {

#if defined(__CUDACC__)

// Accumulate g_acc[8] into c[8] with per-row scale `my_row_sc` (owned by each lane's weight row
// `w_r = wm*32 + qp*8 + r`) and per-token scale `s_tok_sc[32]` (indexed by `wn*8 + tok_in_warp`).
__device__ __forceinline__ void volta_hmma_accum_scaled(float (&c)[8], const float (&g_acc)[8],
                                                        float my_row_sc, const float* s_tok_sc,
                                                        int warp_n, int lane) noexcept {
    const int qp        = (lane >> 2) & 3;
    const int base_lane = qp * 4 + (lane & 2);
    const float s0      = __shfl_sync(0xffffffffu, my_row_sc, base_lane);
    const float s1      = __shfl_sync(0xffffffffu, my_row_sc, base_lane + 1);
    const float s4      = __shfl_sync(0xffffffffu, my_row_sc, base_lane + 16);
    const float s5      = __shfl_sync(0xffffffffu, my_row_sc, base_lane + 17);
    const int t0        = warp_n * 8 + (((lane & 16) ? 4 : 0) | (lane & 1));
    const int t1        = t0 | 2;
    const float inv0    = s_tok_sc ? s_tok_sc[t0] : 1.0F;
    const float inv1    = s_tok_sc ? s_tok_sc[t1] : 1.0F;
    c[0]                = fmaf(g_acc[0], s0 * inv0, c[0]);
    c[1]                = fmaf(g_acc[1], s1 * inv0, c[1]);
    c[4]                = fmaf(g_acc[4], s4 * inv0, c[4]);
    c[5]                = fmaf(g_acc[5], s5 * inv0, c[5]);
    c[2]                = fmaf(g_acc[2], s0 * inv1, c[2]);
    c[3]                = fmaf(g_acc[3], s1 * inv1, c[3]);
    c[6]                = fmaf(g_acc[6], s4 * inv1, c[6]);
    c[7]                = fmaf(g_acc[7], s5 * inv1, c[7]);
}

// Same, with uniform row scale `row_sc` (for BF16, NVFP4, FP8 Block128/64/Row).
__device__ __forceinline__ void volta_hmma_accum_tok_scaled(float (&c)[8], const float (&g_acc)[8],
                                                            float row_sc, const float* s_tok_sc,
                                                            int warp_n, int lane) noexcept {
    const int t0     = warp_n * 8 + (((lane & 16) ? 4 : 0) | (lane & 1));
    const int t1     = t0 | 2;
    const float inv0 = row_sc * (s_tok_sc ? s_tok_sc[t0] : 1.0F);
    const float inv1 = row_sc * (s_tok_sc ? s_tok_sc[t1] : 1.0F);
    c[0]             = fmaf(g_acc[0], inv0, c[0]);
    c[1]             = fmaf(g_acc[1], inv0, c[1]);
    c[4]             = fmaf(g_acc[4], inv0, c[4]);
    c[5]             = fmaf(g_acc[5], inv0, c[5]);
    c[2]             = fmaf(g_acc[2], inv1, c[2]);
    c[3]             = fmaf(g_acc[3], inv1, c[3]);
    c[6]             = fmaf(g_acc[6], inv1, c[6]);
    c[7]             = fmaf(g_acc[7], inv1, c[7]);
}

// Stage 32 tokens x up to 64 BF16 elements into sX[32][72] (half) with per-token-per-K64-tile
// exact power-of-2 scaling (256 threads = 32 tokens x 8 threads/token, 8 elems/thread).
// Handles arbitrary BF16 exponents from 2^-120 to 2^+120 with zero rounding loss; marks s_x_fb[tok]
// only on non-finite values or subnormal/extreme exponent spread > 22.
template <int Stride>
__device__ __forceinline__ void stage_bf16_32x64_scaled(
    const __nv_bfloat16* __restrict__ src_row_ptr, bool live, int k0, int k_dim,
    half (&sX)[32][Stride], float (&s_x_inv)[32], unsigned (&s_x_fb)[32], int tid) noexcept {
    const int tok = tid >> 3; // 0..31
    const int sub = tid & 7;  // 0..7 -> 8 elements each = 64 elements
    const int c0  = sub * 8;

    float v[8]{};
    float mx      = 0.0F;
    bool nonfin   = false;
    if (live && k0 + c0 < k_dim) {
        if (k0 + c0 + 8 <= k_dim) {
            const uint4 raw = common::load_vec<uint4>(src_row_ptr + k0 + c0);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        } else {
            for (int j = 0; j < 8 && k0 + c0 + j < k_dim; ++j) {
                v[j] = __bfloat162float(src_row_ptr[k0 + c0 + j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!isfinite(v[j])) { nonfin = true; }
            mx = fmaxf(mx, fabsf(v[j]));
        }
    }

    // 8-thread sub-warp reduction (group of 8 contiguous lanes in same warp!)
    unsigned nf_u = nonfin ? 1u : 0u;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mx   = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
        nf_u |= __shfl_xor_sync(0xffffffffu, nf_u, off, 8);
    }

    float scale     = 1.0F;
    float inv_scale = 0.0F;
    if (!live || nf_u != 0u || mx == 0.0F) {
        if (live && nf_u != 0u && sub == 0) { s_x_fb[tok] = 1u; }
        if (sub == 0) { s_x_inv[tok] = 0.0F; }
        *reinterpret_cast<uint4*>(&sX[tok][c0]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const int exp_max = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
    const int shift   = max(-120, min(120, 8 - exp_max));
    scale             = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    inv_scale         = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    if (sub == 0) { s_x_inv[tok] = inv_scale; }

    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __floats2half2_rn(v[2 * j] * scale, v[2 * j + 1] * scale);
    }
    *reinterpret_cast<uint4*>(&sX[tok][c0]) = *reinterpret_cast<const uint4*>(h);
}

// Same for FP32 source rows (e.g., mid_fp32 [I, T] -> down projection).
template <int Stride>
__device__ __forceinline__ void stage_fp32_32x64_scaled(
    const float* __restrict__ src_row_ptr, bool live, int k0, int k_dim, half (&sX)[32][Stride],
    float (&s_x_inv)[32], unsigned (&s_x_fb)[32], int tid) noexcept {
    const int tok = tid >> 3;
    const int sub = tid & 7;
    const int c0  = sub * 8;

    float v[8]{};
    float mx    = 0.0F;
    bool nonfin = false;
    if (live && k0 + c0 < k_dim) {
        if (k0 + c0 + 8 <= k_dim) {
            const float4 a = common::load_vec<float4>(src_row_ptr + k0 + c0);
            const float4 b = common::load_vec<float4>(src_row_ptr + k0 + c0 + 4);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
            for (int j = 0; j < 8 && k0 + c0 + j < k_dim; ++j) { v[j] = src_row_ptr[k0 + c0 + j]; }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!isfinite(v[j])) { nonfin = true; }
            mx = fmaxf(mx, fabsf(v[j]));
        }
    }

    unsigned nf_u = nonfin ? 1u : 0u;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mx   = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
        nf_u |= __shfl_xor_sync(0xffffffffu, nf_u, off, 8);
    }

    if (!live || nf_u != 0u || mx == 0.0F) {
        if (live && nf_u != 0u && sub == 0) { s_x_fb[tok] = 1u; }
        if (sub == 0) { s_x_inv[tok] = 0.0F; }
        *reinterpret_cast<uint4*>(&sX[tok][c0]) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
    const int shift       = max(-120, min(120, 8 - exp_max));
    const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    if (sub == 0) { s_x_inv[tok] = inv_scale; }

    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __floats2half2_rn(v[2 * j] * scale, v[2 * j + 1] * scale);
    }
    *reinterpret_cast<uint4*>(&sX[tok][c0]) = *reinterpret_cast<const uint4*>(h);
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::v100::moe
