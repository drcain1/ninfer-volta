#include "targets/v100/linear/internal.h"
#include "targets/v100/linear/weight_decode.cuh"
#include "targets/v100/primitives/cublas_ctx.h"
#include "targets/v100/primitives/volta_hmma.cuh"

#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::v100 {
namespace {

__device__ __forceinline__ float swiglu_f32_c(float g, float u, float clamp_limit) {
    if (clamp_limit > 0.0f) {
        g = fminf(g, clamp_limit);
        u = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

// Convert BF16 [K, T] -> exact power-of-2 row-scaled FP16 [K_pad, T_pad] (T_pad = round_up(T, 8)).
__global__ __launch_bounds__(128) void stage_bf16_x_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ src, int k, int k_pad, int tokens, int t_pad,
    half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_row  = dst + static_cast<std::int64_t>(tok) * k_pad;

    if (tok >= tokens) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0 && tok < t_pad) {
            shift_out[tok] = 0;
            fb_out[tok]    = 0u;
        }
        return;
    }

    __shared__ unsigned s_max[4];
    const auto* src_row = src + static_cast<std::int64_t>(tok) * k;

    unsigned max_u = 0u;
    const bool aligned8 =
        (k & 7) == 0 && (k_pad & 7) == 0 &&
        (reinterpret_cast<std::uintptr_t>(src_row) & 15u) == 0u;
    if (aligned8) {
        const auto* sv4 = reinterpret_cast<const uint4*>(src_row);
        const int vecs  = k >> 3;
        unsigned dummy  = 0x7fffu;
        for (int v = tid; v < vecs; v += 128) { update_bf16_extrema_u4(__ldg(&sv4[v]), max_u, dummy); }
    } else {
        for (int i = tid; i < k; i += 128) {
            const unsigned u = static_cast<unsigned>(
                *reinterpret_cast<const std::uint16_t*>(&src_row[i])) & 0x7fffu;
            max_u = max(max_u, u);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        max_u = max(max_u, __shfl_down_sync(0xffffffffu, max_u, d));
    }
    if (lane == 0) { s_max[warp] = max_u; }
    __syncthreads();

    const unsigned bmax = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
    int shift           = 0;
    unsigned fb         = 0u;
    compute_exact_bf16_row_shift(bmax, 0x7fffu, shift, fb);
    if (tid == 0) {
        shift_out[tok] = static_cast<std::int8_t>(shift);
        fb_out[tok]    = static_cast<std::uint8_t>(fb);
    }

    if (fb != 0u || bmax == 0u) {
        if (aligned8) {
            auto* dv4 = reinterpret_cast<uint4*>(dst_row);
            for (int v = tid; v < (k_pad >> 3); v += 128) { dv4[v] = make_uint4(0u, 0u, 0u, 0u); }
        } else {
            for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        }
    } else {
        const float scale = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        if (aligned8) {
            const auto* sv4 = reinterpret_cast<const uint4*>(src_row);
            auto* dv4       = reinterpret_cast<uint4*>(dst_row);
            const int vecs  = k >> 3;
            for (int v = tid; v < vecs; v += 128) {
                dv4[v] = scale_bf16_u4_to_fp16(__ldg(&sv4[v]), scale);
            }
            for (int v = vecs + tid; v < (k_pad >> 3); v += 128) {
                dv4[v] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (int i = tid; i < k; i += 128) {
                dst_row[i] = __float2half_rn(__bfloat162float(src_row[i]) * scale);
            }
            for (int i = k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        }
    }
}

// Fast specialized dequantize strip for BF16 weights -> exact power-of-2 row-scaled FP16.
__global__ __launch_bounds__(128) void stage_bf16_w_strip_kernel(
    const __nv_bfloat16* __restrict__ src, int row0, int rows_in_strip, int m_pad, int k, int k_pad,
    half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    const int lr   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_row  = dst + static_cast<std::int64_t>(lr) * k_pad;

    if (lr >= rows_in_strip) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0 && lr < m_pad) {
            shift_out[lr] = 0;
            fb_out[lr]    = 0u;
        }
        return;
    }

    __shared__ unsigned s_max[4];
    __shared__ unsigned s_min[4];
    const auto* src_row = src + static_cast<std::int64_t>(row0 + lr) * k;

    unsigned max_u  = 0u;
    unsigned min_nz = 0x7fffu;
    if ((k & 7) == 0 && (reinterpret_cast<std::uintptr_t>(src_row) & 15u) == 0u) {
        const auto* sv4 = reinterpret_cast<const uint4*>(src_row);
        const int vecs  = k >> 3;
        for (int v = tid; v < vecs; v += 128) { update_bf16_extrema_u4(__ldg(&sv4[v]), max_u, min_nz); }
    } else {
        for (int i = tid; i < k; i += 128) {
            const unsigned u = static_cast<unsigned>(
                *reinterpret_cast<const std::uint16_t*>(&src_row[i])) & 0x7fffu;
            max_u  = max(max_u, u);
            min_nz = min(min_nz, u ? u : 0x7fffu);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        max_u  = max(max_u, __shfl_down_sync(0xffffffffu, max_u, d));
        min_nz = min(min_nz, __shfl_down_sync(0xffffffffu, min_nz, d));
    }
    if (lane == 0) {
        s_max[warp] = max_u;
        s_min[warp] = min_nz;
    }
    __syncthreads();

    const unsigned bmax = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
    const unsigned bmin = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));
    int shift           = 0;
    unsigned fb         = 0u;
    compute_exact_bf16_row_shift(bmax, bmin, shift, fb);
    if (tid == 0) {
        shift_out[lr] = static_cast<std::int8_t>(shift);
        fb_out[lr]    = static_cast<std::uint8_t>(fb);
    }

    if (fb != 0u || bmax == 0u) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float scale = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        if ((k & 7) == 0 && (k_pad & 7) == 0 &&
            (reinterpret_cast<std::uintptr_t>(src_row) & 15u) == 0u) {
            const auto* sv4 = reinterpret_cast<const uint4*>(src_row);
            auto* dv4       = reinterpret_cast<uint4*>(dst_row);
            const int vecs  = k >> 3;
            for (int v = tid; v < vecs; v += 128) {
                dv4[v] = scale_bf16_u4_to_fp16(__ldg(&sv4[v]), scale);
            }
            for (int v = vecs + tid; v < (k_pad >> 3); v += 128) {
                dv4[v] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (int i = tid; i < k; i += 128) {
                dst_row[i] = __float2half_rn(__bfloat162float(src_row[i]) * scale);
            }
            for (int i = k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        }
    }
}

// Fast coalesced VoltaQpn FP8_E4M3FN_ROW_BF16 dequantizer -> 2^-8 scaled FP16 [rows_in_strip, k_pad].
// 1 CTA (256 threads = 8 warps) processes one 32-row VoltaQpn block: coalesced 512B reads ->
// 8 KiB SMEM transpose -> coalesced 128B row-major writes along k_pad.
__global__ __launch_bounds__(256, 4) void stage_fp8_row_volta_qpn_w_strip_kernel(
    const std::uint8_t* __restrict__ codes, int row0, int rows_in_strip, int k, int k_pad,
    half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    // 32 rows x 128 halves (8 groups of 16) = 8,192 B (padded +8 halves/row -> 8,704 B, bank-conflict-free)
    __shared__ __align__(16) half s_tile[32][128 + 8];

    const int tile_local = static_cast<int>(blockIdx.x);
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int r_in32     = volta_qpn_row_from_lane(lane);
    const int lr_base    = tile_local * 32;
    if (lr_base >= rows_in_strip) { return; }

    if (tid < 32 && lr_base + tid < rows_in_strip) {
        shift_out[lr_base + tid] = -8;
        fb_out[lr_base + tid]    = 0u;
    }

    const int tile_idx = (row0 >> 5) + tile_local;
    const int groups16 = k >> 4;
    const auto* src_u4 = reinterpret_cast<const uint4*>(codes) +
                         static_cast<std::int64_t>(tile_idx) * groups16 * 32 + lane;

    for (int g0 = 0; g0 < groups16; g0 += 8) {
        const int g = g0 + warp;
        if (g < groups16) {
            const uint4 cv = common::streaming_load(src_u4 + static_cast<std::int64_t>(g) * 32);
            __align__(16) half2 h[8];
            decode_fp8_quad_scaled(cv.x, h[0], h[1]);
            decode_fp8_quad_scaled(cv.y, h[2], h[3]);
            decode_fp8_quad_scaled(cv.z, h[4], h[5]);
            decode_fp8_quad_scaled(cv.w, h[6], h[7]);
            *reinterpret_cast<uint4*>(&s_tile[r_in32][warp * 16]) =
                *reinterpret_cast<const uint4*>(&h[0]);
            *reinterpret_cast<uint4*>(&s_tile[r_in32][warp * 16 + 8]) =
                *reinterpret_cast<const uint4*>(&h[4]);
        }
        __syncthreads();

        // Coalesced row-major writes: 32 rows x 16 uint4s/row = 512 uint4s (2 per thread).
        const int valid_g  = min(8, groups16 - g0);
        const int valid_v8 = valid_g * 2; // number of uint4 (8-half) vectors along K
        const int k_base   = g0 * 16;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 256 + tid;
            const int r   = idx >> 4; // 0..31
            const int c8  = idx & 15; // 0..15 (16 uint4s = 128 halves)
            if (c8 < valid_v8 && lr_base + r < rows_in_strip) {
                auto* dst_row =
                    reinterpret_cast<uint4*>(dst + static_cast<std::int64_t>(lr_base + r) * k_pad);
                dst_row[(k_base >> 3) + c8] = *reinterpret_cast<const uint4*>(&s_tile[r][c8 * 8]);
            }
        }
        __syncthreads();
    }

    if (k_pad > k) {
        const int k_v8   = k >> 3;
        const int pad_v8 = k_pad >> 3;
        for (int r = warp; r < 32 && lr_base + r < rows_in_strip; r += 8) {
            auto* dst_row =
                reinterpret_cast<uint4*>(dst + static_cast<std::int64_t>(lr_base + r) * k_pad);
            for (int v = k_v8 + lane; v < pad_v8; v += 32) {
                dst_row[v] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Unscaled FP8 E4M3FN -> FP16 * 2^-8 stager for misaligned VoltaQpn strips.
// Keeps scale_mode == 1 consistent so the epilogue multiplies by per-row BF16 scale exactly once.
__global__ __launch_bounds__(128) void stage_fp8_row_volta_qpn_generic_w_strip_kernel(
    const std::uint8_t* __restrict__ codes, int row0, int rows_in_strip, int m_pad, int k,
    int k_pad, half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    const int lr  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    auto* dst_row = dst + static_cast<std::int64_t>(lr) * k_pad;
    if (tid == 0 && lr < m_pad) {
        shift_out[lr] = -8;
        fb_out[lr]    = 0u;
    }
    if (lr >= rows_in_strip) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        return;
    }
    const int row = row0 + lr;
    for (int col = tid; col < k; col += 128) {
        const std::uint8_t code = codes[volta_qpn_fp8_code_offset(row, col, k)];
        dst_row[col]            = __float2half_rn(decode_e4m3_f32(code) * (1.0f / 256.0f));
    }
    for (int col = k + tid; col < k_pad; col += 128) { dst_row[col] = __ushort_as_half(0); }
}

// Fast specialized single-pass dequantizer for FP8_E4M3FN_ROW_BF16 codes -> 2^-8 scaled FP16.
// Zero extra pass: raw E4M3 codes decode bit-exactly into FP16*2^-8; row_scale*256 is applied in epilogue!
__global__ __launch_bounds__(128) void stage_fp8_row_w_strip_kernel(
    const std::uint8_t* __restrict__ codes, int row0, int rows_in_strip, int m_pad, int k,
    int k_pad, half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    const int lr  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    auto* dst_row = dst + static_cast<std::int64_t>(lr) * k_pad;
    if (tid == 0 && lr < m_pad) {
        shift_out[lr] = -8; // decode_fp8_quad_scaled scales by 2^-8
        fb_out[lr]    = 0u;
    }
    if (lr >= rows_in_strip) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        return;
    }
    const auto* src_row = codes + static_cast<std::int64_t>(row0 + lr) * k;
    if ((k & 15) == 0 && (k_pad & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(src_row) & 15u) == 0u) {
        const auto* sv4 = reinterpret_cast<const uint4*>(src_row);
        auto* dv4       = reinterpret_cast<uint4*>(dst_row);
        const int vecs  = k >> 4;
        for (int v = tid; v < vecs; v += 128) {
            const uint4 cv = common::streaming_load(&sv4[v]);
            __align__(16) half2 h[8];
            decode_fp8_quad_scaled(cv.x, h[0], h[1]);
            decode_fp8_quad_scaled(cv.y, h[2], h[3]);
            decode_fp8_quad_scaled(cv.z, h[4], h[5]);
            decode_fp8_quad_scaled(cv.w, h[6], h[7]);
            dv4[2 * v]     = *reinterpret_cast<const uint4*>(&h[0]);
            dv4[2 * v + 1] = *reinterpret_cast<const uint4*>(&h[4]);
        }
        for (int v = vecs * 2 + tid; v < (k_pad >> 3); v += 128) {
            dv4[v] = make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (int i = tid; i < k; i += 128) {
            dst_row[i] = __float2half_rn(decode_e4m3_f32(src_row[i]) * (1.0f / 256.0f));
        }
        for (int i = k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    }
}

// Fast single-pass vectorized dequantizer for NVFP4 / NVFP4_MUL -> FP16 [m_pad, k_pad].
// Every finite E2M1 * E4M3 product is in [2^-10, 2688], strictly normal FP16 with zero underflow/overflow.
// Tensor-level weight_scale (alpha) is folded into shift (if exact power-of-2) or applied in epilogue.
__global__ __launch_bounds__(128) void stage_nvfp4_w_strip_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales, int row0,
    int rows_in_strip, int m_pad, int k, int k_pad, half* __restrict__ dst,
    std::int8_t* __restrict__ shift_out, std::uint8_t* __restrict__ fb_out) {
    const int lr  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    auto* dst_row = dst + static_cast<std::int64_t>(lr) * k_pad;
    if (lr >= rows_in_strip) {
        if (tid == 0 && lr < m_pad) {
            shift_out[lr] = 0;
            fb_out[lr]    = 0u;
        }
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        return;
    }

    const int row        = row0 + lr;
    const int n_groups   = k >> 4;
    const auto* code_row = codes + static_cast<std::int64_t>(row) * (k >> 1);
    auto* dv4            = reinterpret_cast<uint4*>(dst_row);
    const half2 rebias   = __float2half2_rn(16384.0f);

    int local_nan = 0;
    for (int g = tid; g < n_groups; g += 128) {
        const std::uint8_t sb = scales[common::nvfp4_scale_byte_offset(row, g, k)];
        if ((sb & 0x7fu) == 0x7fu) {
            local_nan = 1;
            dv4[2 * g]     = make_uint4(0u, 0u, 0u, 0u);
            dv4[2 * g + 1] = make_uint4(0u, 0u, 0u, 0u);
            continue;
        }
        const half sc_h = __float2half_rn(decode_e4m3_f32(sb));
        const half2 sc2 = __halves2half2(sc_h, sc_h);
        const uint2 raw = common::load_vec<uint2>(reinterpret_cast<const uint2*>(code_row) + g);
        const unsigned words[2]{raw.x, raw.y};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const unsigned word = words[w];
            half2 p[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned bits =
                    ((word << (12 - 4 * j)) & 0x80008000u) |
                    (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
                p[j] = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&bits), rebias), sc2);
            }
            __align__(16) half2 lin[4];
            lin[0]         = __lows2half2(p[0], p[1]);
            lin[1]         = __lows2half2(p[2], p[3]);
            lin[2]         = __highs2half2(p[0], p[1]);
            lin[3]         = __highs2half2(p[2], p[3]);
            dv4[2 * g + w] = *reinterpret_cast<const uint4*>(lin);
        }
    }
    for (int v = n_groups * 2 + tid; v < (k_pad >> 3); v += 128) {
        dv4[v] = make_uint4(0u, 0u, 0u, 0u);
    }

    __shared__ int s_nan[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_nan |= __shfl_down_sync(0xffffffffu, local_nan, d);
    }
    if (lane == 0) { s_nan[warp] = local_nan; }
    __syncthreads();
    if (tid == 0) {
        shift_out[lr] = 0;
        fb_out[lr]    = static_cast<std::uint8_t>((s_nan[0] | s_nan[1] | s_nan[2] | s_nan[3]) != 0 ? 1u : 0u);
    }
}

// Generic quantized row-strip dequantizer (Q4/Q5/Q6/Q8/NVFP4/MXFP8/FP8_BLOCK/FP4_G256/INT8/INT4)
// -> power-of-2 row-scaled FP16 [m_pad, k_pad].
__global__ __launch_bounds__(128) void stage_quant_w_strip_kernel(
    WeightDevView w, int row0, int rows_in_strip, int m_pad, int k_pad, half* __restrict__ dst,
    std::int8_t* __restrict__ shift_out, std::uint8_t* __restrict__ fb_out) {
    const int lr   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_row  = dst + static_cast<std::int64_t>(lr) * k_pad;

    if (lr >= rows_in_strip) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0 && lr < m_pad) {
            shift_out[lr] = 0;
            fb_out[lr]    = 0u;
        }
        return;
    }

    const int row = row0 + lr;
    __shared__ float s_max[4];
    __shared__ int s_nf[4];

    float local_max = 0.0f;
    int local_nf    = 0;
    for (int col = tid; col < w.k; col += 128) {
        const float v = decode_weight_elem_f32(w, row, col);
        if (!isfinite(v)) {
            local_nf = 1;
        } else {
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, d));
        local_nf |= __shfl_down_sync(0xffffffffu, local_nf, d);
    }
    if (lane == 0) {
        s_max[warp] = local_max;
        s_nf[warp]  = local_nf;
    }
    __syncthreads();

    const float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const bool has_nf   = (s_nf[0] | s_nf[1] | s_nf[2] | s_nf[3]) != 0;
    int shift           = 0;
    std::uint8_t fb     = 0u;
    compute_f32_row_shift(row_max, has_nf, shift, fb);
    if (tid == 0) {
        shift_out[lr] = static_cast<std::int8_t>(shift);
        fb_out[lr]    = fb;
    }

    if (fb != 0u || row_max == 0.0f) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float scale = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        for (int col = tid; col < w.k; col += 128) {
            dst_row[col] = __float2half_rn(decode_weight_elem_f32(w, row, col) * scale);
        }
        for (int col = w.k + tid; col < k_pad; col += 128) { dst_row[col] = __ushort_as_half(0); }
    }
}

__device__ __forceinline__ float exact_dot_f64(const __nv_bfloat16* x_row, const WeightDevView& w,
                                               int row) {
    double sum = 0.0;
    for (int col = 0; col < w.k; ++col) {
        sum = fma(static_cast<double>(__bfloat162float(x_row[col])),
                  static_cast<double>(decode_weight_elem_f32(w, row, col)), sum);
    }
    return static_cast<float>(sum);
}

// Epilogue: FP32 c_f32[m_pad, t_pad] -> BF16 out[row0..row0+m_strip, t0..t0+t_strip] + bias + residual.
__global__ __launch_bounds__(256) void cublas_linear_epilogue_kernel(
    const float* __restrict__ c_f32, const std::int8_t* __restrict__ w_shift,
    const std::uint8_t* __restrict__ w_fb, const std::int8_t* __restrict__ x_shift,
    const std::uint8_t* __restrict__ x_fb, const __nv_bfloat16* __restrict__ x_orig,
    WeightDevView w, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out, int row0,
    int rows_in_strip, int m_pad, int t0, int t_in_strip, int scale_mode, float global_alpha) {
    // scale_mode: 0 = none, 1 = FP8_ROW per-row BF16 scale, 2 = global_alpha (NVFP4/NVFP4_MUL).
    if ((rows_in_strip & 3) == 0 && (row0 & 3) == 0 && (w.n & 3) == 0 && (m_pad & 3) == 0) {
        const int row_quads      = rows_in_strip >> 2;
        const std::int64_t total = static_cast<std::int64_t>(row_quads) * t_in_strip;
        for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
            const int lq  = static_cast<int>(idx % row_quads);
            const int lt  = static_cast<int>(idx / row_quads);
            const int lr  = lq << 2;
            const int row = row0 + lr;
            const int tok = t0 + lt;
            const std::uint8_t xfb = x_fb[lt];
            const int xsh          = static_cast<int>(x_shift[lt]);
            const unsigned wfb4    = *reinterpret_cast<const unsigned*>(&w_fb[lr]);
            float v[4];
            if (__builtin_expect(xfb == 0u && wfb4 == 0u, true)) {
                const float4 cv =
                    *reinterpret_cast<const float4*>(&c_f32[static_cast<std::int64_t>(lt) * m_pad + lr]);
                const float cf[4]{cv.x, cv.y, cv.z, cv.w};
                if (scale_mode == 1) {
                    const uint2 sv = *reinterpret_cast<const uint2*>(
                        static_cast<const __nv_bfloat16*>(w.scales) + row);
                    const float2 s0 = common::bf16x2_bits_to_float2(sv.x);
                    const float2 s1 = common::bf16x2_bits_to_float2(sv.y);
                    const float sc[4]{s0.x, s0.y, s1.x, s1.y};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = unscale_pow2(cf[j], -(static_cast<int>(w_shift[lr + j]) + xsh)) * sc[j];
                    }
                } else if (scale_mode == 2) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = unscale_pow2(cf[j], -(static_cast<int>(w_shift[lr + j]) + xsh)) * global_alpha;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v[j] = unscale_pow2(cf[j], -(static_cast<int>(w_shift[lr + j]) + xsh));
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (xfb == 0u && w_fb[lr + j] == 0u) {
                        const int sh = static_cast<int>(w_shift[lr + j]) + xsh;
                        float val = unscale_pow2(
                            c_f32[static_cast<std::int64_t>(lt) * m_pad + lr + j], -sh);
                        if (scale_mode == 1) {
                            val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row + j]);
                        } else if (scale_mode == 2) {
                            val *= global_alpha;
                        }
                        v[j] = val;
                    } else {
                        v[j] = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, row + j);
                    }
                }
            }
            if (bias != nullptr) {
                const uint2 bv  = *reinterpret_cast<const uint2*>(bias + row);
                const float2 b0 = common::bf16x2_bits_to_float2(bv.x);
                const float2 b1 = common::bf16x2_bits_to_float2(bv.y);
                v[0] += b0.x; v[1] += b0.y; v[2] += b1.x; v[3] += b1.y;
            }
            const std::int64_t out_idx = static_cast<std::int64_t>(tok) * w.n + row;
            if (residual != nullptr) {
                const uint2 rv  = *reinterpret_cast<const uint2*>(residual + out_idx);
                const float2 r0 = common::bf16x2_bits_to_float2(rv.x);
                const float2 r1 = common::bf16x2_bits_to_float2(rv.y);
                v[0] += r0.x; v[1] += r0.y; v[2] += r1.x; v[3] += r1.y;
            }
            *reinterpret_cast<uint2*>(out + out_idx) =
                make_uint2(common::pack_bf16x2(v[0], v[1]), common::pack_bf16x2(v[2], v[3]));
        }
        return;
    }

    const std::int64_t total = static_cast<std::int64_t>(rows_in_strip) * t_in_strip;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int lr  = static_cast<int>(idx % rows_in_strip);
        const int lt  = static_cast<int>(idx / rows_in_strip);
        const int row = row0 + lr;
        const int tok = t0 + lt;

        float val = 0.0f;
        if (__builtin_expect(w_fb[lr] == 0u && x_fb[lt] == 0u, true)) {
            const int total_shift = static_cast<int>(w_shift[lr]) + static_cast<int>(x_shift[lt]);
            val = unscale_pow2(c_f32[static_cast<std::int64_t>(lt) * m_pad + lr], -total_shift);
            if (scale_mode == 1) {
                val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
            } else if (scale_mode == 2) {
                val *= global_alpha;
            }
        } else {
            val = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, row);
        }

        if (bias != nullptr) { val += __bfloat162float(bias[row]); }
        const std::int64_t out_idx = static_cast<std::int64_t>(tok) * w.n + row;
        if (residual != nullptr) { val += __bfloat162float(residual[out_idx]); }
        out[out_idx] = __float2bfloat16_rn(val);
    }
}

struct SplitSliceDevC {
    __nv_bfloat16* dst;
    std::int32_t row_begin;
    std::int32_t rows;
    std::int32_t dst_row_offset;
    std::int32_t dst_col_stride;
};

struct SplitPlanDevC {
    SplitSliceDevC slices[common::kMaxLinearSplitSegments];
    std::int32_t num_slices;
};

inline SplitPlanDevC make_split_plan_dev_c(const common::LinearSplitPlan& plan) noexcept {
    SplitPlanDevC d{};
    d.num_slices = plan.count;
    for (std::int32_t i = 0; i < plan.count; ++i) {
        const auto& s              = plan.segments[static_cast<std::size_t>(i)];
        d.slices[i].dst            = static_cast<__nv_bfloat16*>(s.data);
        d.slices[i].row_begin      = s.parent_begin;
        d.slices[i].rows           = s.rows;
        d.slices[i].dst_row_offset = s.row_offset;
        d.slices[i].dst_col_stride = s.dst_ld;
    }
    return d;
}

__global__ __launch_bounds__(256) void cublas_split_epilogue_kernel(
    const float* __restrict__ c_f32, const std::int8_t* __restrict__ w_shift,
    const std::uint8_t* __restrict__ w_fb, const std::int8_t* __restrict__ x_shift,
    const std::uint8_t* __restrict__ x_fb, const __nv_bfloat16* __restrict__ x_orig,
    WeightDevView w, const __nv_bfloat16* __restrict__ bias, SplitPlanDevC split, int row0,
    int rows_in_strip, int m_pad, int t0, int t_in_strip, int scale_mode, float global_alpha) {
    if ((rows_in_strip & 3) == 0 && (m_pad & 3) == 0) {
        const int rows4           = rows_in_strip >> 2;
        const std::int64_t total4 = static_cast<std::int64_t>(rows4) * t_in_strip;
        for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total4; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
            const int lr4 = static_cast<int>(idx % rows4);
            const int lt  = static_cast<int>(idx / rows4);
            const int lr0 = lr4 << 2;
            const int r0  = row0 + lr0;
            const int tok = t0 + lt;

            const std::uint32_t wfb4 = *reinterpret_cast<const std::uint32_t*>(w_fb + lr0);
            if (__builtin_expect(wfb4 == 0u && x_fb[lt] == 0u, true)) {
                const float4 cv =
                    common::load_vec<float4>(c_f32 + static_cast<std::int64_t>(lt) * m_pad + lr0);
                const int xs              = static_cast<int>(x_shift[lt]);
                const std::uint32_t wsh4  = *reinterpret_cast<const std::uint32_t*>(w_shift + lr0);
                const int ws0             = static_cast<std::int8_t>(wsh4 & 0xffu);
                const int ws1             = static_cast<std::int8_t>((wsh4 >> 8) & 0xffu);
                const int ws2             = static_cast<std::int8_t>((wsh4 >> 16) & 0xffu);
                const int ws3             = static_cast<std::int8_t>((wsh4 >> 24) & 0xffu);
                float v[4]{
                    unscale_pow2(cv.x, -(ws0 + xs)),
                    unscale_pow2(cv.y, -(ws1 + xs)),
                    unscale_pow2(cv.z, -(ws2 + xs)),
                    unscale_pow2(cv.w, -(ws3 + xs)),
                };
                if (scale_mode == 1) {
                    const uint2 sc4 = common::load_vec<uint2>(
                        static_cast<const __nv_bfloat16*>(w.scales) + r0);
                    const float2 s01 = common::bf16x2_bits_to_float2(sc4.x);
                    const float2 s23 = common::bf16x2_bits_to_float2(sc4.y);
                    v[0] *= s01.x;
                    v[1] *= s01.y;
                    v[2] *= s23.x;
                    v[3] *= s23.y;
                } else if (scale_mode == 2) {
                    v[0] *= global_alpha;
                    v[1] *= global_alpha;
                    v[2] *= global_alpha;
                    v[3] *= global_alpha;
                }
                if (bias != nullptr) {
                    const uint2 b4   = common::load_vec<uint2>(bias + r0);
                    const float2 b01 = common::bf16x2_bits_to_float2(b4.x);
                    const float2 b23 = common::bf16x2_bits_to_float2(b4.y);
                    v[0] += b01.x;
                    v[1] += b01.y;
                    v[2] += b23.x;
                    v[3] += b23.y;
                }

                // Fast path: all 4 rows in the same slice and 8-byte aligned destination.
                bool written = false;
                for (int si = 0; si < split.num_slices; ++si) {
                    const auto& sl = split.slices[si];
                    if (r0 >= sl.row_begin && (r0 + 4) <= sl.row_begin + sl.rows) {
                        const int local_r0 = sl.dst_row_offset + (r0 - sl.row_begin);
                        auto* dst_ptr =
                            sl.dst + static_cast<std::int64_t>(tok) * sl.dst_col_stride + local_r0;
                        if ((reinterpret_cast<std::uintptr_t>(dst_ptr) & 7u) == 0u) {
                            __align__(8) __nv_bfloat16 out4[4]{
                                __float2bfloat16_rn(v[0]), __float2bfloat16_rn(v[1]),
                                __float2bfloat16_rn(v[2]), __float2bfloat16_rn(v[3])};
                            *reinterpret_cast<uint2*>(dst_ptr) =
                                *reinterpret_cast<const uint2*>(out4);
                        } else {
                            dst_ptr[0] = __float2bfloat16_rn(v[0]);
                            dst_ptr[1] = __float2bfloat16_rn(v[1]);
                            dst_ptr[2] = __float2bfloat16_rn(v[2]);
                            dst_ptr[3] = __float2bfloat16_rn(v[3]);
                        }
                        written = true;
                        break;
                    }
                }
                if (!written) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int row = r0 + j;
                        for (int si = 0; si < split.num_slices; ++si) {
                            const auto& sl = split.slices[si];
                            if (row >= sl.row_begin && row < sl.row_begin + sl.rows) {
                                const int local_row = sl.dst_row_offset + (row - sl.row_begin);
                                sl.dst[static_cast<std::int64_t>(tok) * sl.dst_col_stride +
                                       local_row] = __float2bfloat16_rn(v[j]);
                                break;
                            }
                        }
                    }
                }
                continue;
            }

            // Fallback path for any non-finite/extreme row or token.
            for (int j = 0; j < 4; ++j) {
                const int lr  = lr0 + j;
                const int row = r0 + j;
                float val     = 0.0f;
                if (w_fb[lr] == 0u && x_fb[lt] == 0u) {
                    const int total_shift = static_cast<int>(w_shift[lr]) + static_cast<int>(x_shift[lt]);
                    val = unscale_pow2(c_f32[static_cast<std::int64_t>(lt) * m_pad + lr],
                                       -total_shift);
                    if (scale_mode == 1) {
                        val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
                    } else if (scale_mode == 2) {
                        val *= global_alpha;
                    }
                } else {
                    val = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, row);
                }
                if (bias != nullptr) { val += __bfloat162float(bias[row]); }
                for (int si = 0; si < split.num_slices; ++si) {
                    const auto& sl = split.slices[si];
                    if (row >= sl.row_begin && row < sl.row_begin + sl.rows) {
                        const int local_row = sl.dst_row_offset + (row - sl.row_begin);
                        sl.dst[static_cast<std::int64_t>(tok) * sl.dst_col_stride + local_row] =
                            __float2bfloat16_rn(val);
                        break;
                    }
                }
            }
        }
        return;
    }

    const std::int64_t total = static_cast<std::int64_t>(rows_in_strip) * t_in_strip;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int lr  = static_cast<int>(idx % rows_in_strip);
        const int lt  = static_cast<int>(idx / rows_in_strip);
        const int row = row0 + lr;
        const int tok = t0 + lt;

        float val = 0.0f;
        if (__builtin_expect(w_fb[lr] == 0u && x_fb[lt] == 0u, true)) {
            const int total_shift = static_cast<int>(w_shift[lr]) + static_cast<int>(x_shift[lt]);
            val = unscale_pow2(c_f32[static_cast<std::int64_t>(lt) * m_pad + lr], -total_shift);
            if (scale_mode == 1) {
                val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
            } else if (scale_mode == 2) {
                val *= global_alpha;
            }
        } else {
            val = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, row);
        }
        if (bias != nullptr) { val += __bfloat162float(bias[row]); }

        for (int si = 0; si < split.num_slices; ++si) {
            const auto& sl = split.slices[si];
            if (row >= sl.row_begin && row < sl.row_begin + sl.rows) {
                const int local_row = sl.dst_row_offset + (row - sl.row_begin);
                sl.dst[static_cast<std::int64_t>(tok) * sl.dst_col_stride + local_row] =
                    __float2bfloat16_rn(val);
                break;
            }
        }
    }
}

__global__ __launch_bounds__(256) void cublas_swiglu_epilogue_kernel(
    const float* __restrict__ c_gate, const float* __restrict__ c_up,
    const std::int8_t* __restrict__ wg_shift, const std::uint8_t* __restrict__ wg_fb,
    const std::int8_t* __restrict__ wu_shift, const std::uint8_t* __restrict__ wu_fb,
    const std::int8_t* __restrict__ x_shift, const std::uint8_t* __restrict__ x_fb,
    const __nv_bfloat16* __restrict__ x_orig, WeightDevView w,
    const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out, int half_n, int r0,
    int rows_in_strip, int m_pad, int t0, int t_in_strip, float clamp_limit, int scale_mode,
    float global_alpha) {
    const std::int64_t total = static_cast<std::int64_t>(rows_in_strip) * t_in_strip;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int lr     = static_cast<int>(idx % rows_in_strip);
        const int lt     = static_cast<int>(idx / rows_in_strip);
        const int g_row  = r0 + lr;
        const int u_row  = half_n + g_row;
        const int tok    = t0 + lt;

        float g = 0.0f;
        if (__builtin_expect(wg_fb[lr] == 0u && x_fb[lt] == 0u, true)) {
            const int sh = static_cast<int>(wg_shift[lr]) + static_cast<int>(x_shift[lt]);
            g            = unscale_pow2(c_gate[static_cast<std::int64_t>(lt) * m_pad + lr], -sh);
            if (scale_mode == 1) {
                g *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[g_row]);
            } else if (scale_mode == 2) {
                g *= global_alpha;
            }
        } else {
            g = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, g_row);
        }

        float u = 0.0f;
        if (__builtin_expect(wu_fb[lr] == 0u && x_fb[lt] == 0u, true)) {
            const int sh = static_cast<int>(wu_shift[lr]) + static_cast<int>(x_shift[lt]);
            u            = unscale_pow2(c_up[static_cast<std::int64_t>(lt) * m_pad + lr], -sh);
            if (scale_mode == 1) {
                u *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[u_row]);
            } else if (scale_mode == 2) {
                u *= global_alpha;
            }
        } else {
            u = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, u_row);
        }

        if (bias != nullptr) {
            g += __bfloat162float(bias[g_row]);
            u += __bfloat162float(bias[u_row]);
        }
        out[static_cast<std::int64_t>(tok) * half_n + g_row] =
            __float2bfloat16_rn(swiglu_f32_c(g, u, clamp_limit));
    }
}

inline int cublas_weight_scale_mode(const Weight& w, float& global_alpha) noexcept {
    global_alpha = 1.0f;
    if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) { return 1; }
    if ((w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) && (w.k & 15) == 0 &&
        (reinterpret_cast<std::uintptr_t>(w.qdata) & 7u) == 0u) {
        const float a = (w.qtype == QType::NVFP4_MUL) ? w.weight_scale : (1.0f / w.weight_scale);
        if (std::isfinite(a)) {
            global_alpha = a;
            return 2;
        }
    }
    return 0;
}

void stage_weight_strip(const Weight& w, int row0, int rows_in_strip, int m_pad, int k_pad,
                        int scale_mode, half* w_fp16, std::int8_t* w_shift, std::uint8_t* w_fb,
                        cudaStream_t stream) {
    if (w.qtype == QType::BF16) {
        stage_bf16_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w.qdata), row0, rows_in_strip, m_pad, w.k, k_pad,
            w_fp16, w_shift, w_fb);
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        if (is_volta_qpn_weight(w) && (row0 & 31) == 0 && (rows_in_strip & 31) == 0 &&
            (w.k & 15) == 0 && (k_pad & 15) == 0) {
            stage_fp8_row_volta_qpn_w_strip_kernel<<<static_cast<unsigned>(rows_in_strip >> 5),
                                                     256, 0, stream>>>(
                static_cast<const std::uint8_t*>(w.qdata), row0, rows_in_strip, w.k, k_pad, w_fp16,
                w_shift, w_fb);
        } else if (is_volta_qpn_weight(w)) {
            stage_fp8_row_volta_qpn_generic_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0,
                                                             stream>>>(
                static_cast<const std::uint8_t*>(w.qdata), row0, rows_in_strip, m_pad, w.k, k_pad,
                w_fp16, w_shift, w_fb);
        } else {
            stage_fp8_row_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
                static_cast<const std::uint8_t*>(w.qdata), row0, rows_in_strip, m_pad, w.k, k_pad,
                w_fp16, w_shift, w_fb);
        }
    } else if (scale_mode == 2) {
        stage_nvfp4_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
            static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales),
            row0, rows_in_strip, m_pad, w.k, k_pad, w_fp16, w_shift, w_fb);
    } else {
        stage_quant_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
            make_weight_dev_view(w), row0, rows_in_strip, m_pad, k_pad, w_fp16, w_shift, w_fb);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Grouped Linear (BF16, FP8_ROW, MXFP8):
//   x: [K_g, G, T], w: [G, N_g, K_g], out: [N_g, G, T].
//   Small T <= 16: direct group-parallel warp GEMV (zero workspace).
//   Large T > 16:  dequantize X/W per group -> cublasGemmStridedBatchedEx FP16 Tensor Cores!
// ============================================================================
__global__ __launch_bounds__(128) void v100_grouped_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, WeightDevView w_flat, int groups, int n_g, int k_g,
    int tokens, __nv_bfloat16* __restrict__ out) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int g    = static_cast<int>(blockIdx.y);
    const int tok  = static_cast<int>(blockIdx.z);
    if (r >= n_g || g >= groups || tok >= tokens) { return; }

    const int flat_row = g * n_g + r;
    const auto* x_vec  = x + (static_cast<std::int64_t>(tok) * groups + g) * k_g;
    float acc          = 0.0f;
    for (int col = lane; col < k_g; col += 32) {
        acc = fmaf(decode_weight_elem_f32(w_flat, flat_row, col), __bfloat162float(x_vec[col]), acc);
    }
    acc = common::warp_reduce_sum(acc);
    if (lane == 0) {
        out[(static_cast<std::int64_t>(tok) * groups + g) * n_g + r] = __float2bfloat16_rn(acc);
    }
}

// Transpose X from [K_g, G, T] -> group-major FP16 [K_pad, T_pad, G] with per-(g, t) shift/fb.
__global__ __launch_bounds__(128) void stage_grouped_x_to_fp16_kernel(
    const __nv_bfloat16* __restrict__ x, int groups, int k_g, int k_pad, int tokens, int t_pad,
    half* __restrict__ dst, std::int8_t* __restrict__ shift_out,
    std::uint8_t* __restrict__ fb_out) {
    const int lt   = static_cast<int>(blockIdx.x);
    const int g    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::int64_t slot = static_cast<std::int64_t>(g) * t_pad + lt;
    auto* dst_row           = dst + slot * k_pad;

    if (lt >= tokens) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0) {
            shift_out[slot] = 0;
            fb_out[slot]    = 0u;
        }
        return;
    }

    __shared__ unsigned s_max[4];
    __shared__ unsigned s_min[4];
    const auto* src_row = x + (static_cast<std::int64_t>(lt) * groups + g) * k_g;
    unsigned max_u      = 0u;
    unsigned min_nz     = 0x7fffu;
    for (int i = tid; i < k_g; i += 128) {
        const unsigned u = static_cast<unsigned>(
            *reinterpret_cast<const std::uint16_t*>(&src_row[i])) & 0x7fffu;
        max_u  = max(max_u, u);
        min_nz = min(min_nz, u ? u : 0x7fffu);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        max_u  = max(max_u, __shfl_down_sync(0xffffffffu, max_u, d));
        min_nz = min(min_nz, __shfl_down_sync(0xffffffffu, min_nz, d));
    }
    if (lane == 0) {
        s_max[warp] = max_u;
        s_min[warp] = min_nz;
    }
    __syncthreads();

    const unsigned bmax = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
    const unsigned bmin = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));
    int shift           = 0;
    unsigned fb         = 0u;
    compute_exact_bf16_row_shift(bmax, bmin, shift, fb);
    if (tid == 0) {
        shift_out[slot] = static_cast<std::int8_t>(shift);
        fb_out[slot]    = static_cast<std::uint8_t>(fb);
    }

    if (fb != 0u || bmax == 0u) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float scale = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        for (int i = tid; i < k_g; i += 128) {
            dst_row[i] = __float2half_rn(__bfloat162float(src_row[i]) * scale);
        }
        for (int i = k_g + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    }
}

__global__ __launch_bounds__(256) void grouped_cublas_epilogue_kernel(
    const float* __restrict__ c_f32, const std::int8_t* __restrict__ w_shift,
    const std::uint8_t* __restrict__ w_fb, const std::int8_t* __restrict__ x_shift,
    const std::uint8_t* __restrict__ x_fb, const __nv_bfloat16* __restrict__ x_orig,
    WeightDevView w_flat, int groups, int n_g, int n_pad, int k_g, int t0, int t_in_strip,
    int t_pad, __nv_bfloat16* __restrict__ out, bool apply_fp8_row_scale) {
    const std::int64_t total = static_cast<std::int64_t>(groups) * n_g * t_in_strip;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int r   = static_cast<int>(idx % n_g);
        const int gt  = static_cast<int>(idx / n_g);
        const int g   = gt % groups;
        const int lt  = gt / groups;
        const int tok = t0 + lt;

        const std::int64_t w_idx = static_cast<std::int64_t>(g) * n_pad + r;
        const std::int64_t x_idx = static_cast<std::int64_t>(g) * t_pad + lt;
        const int flat_row       = g * n_g + r;

        float val = 0.0f;
        if (__builtin_expect(w_fb[w_idx] == 0u && x_fb[x_idx] == 0u, true)) {
            const int sh = static_cast<int>(w_shift[w_idx]) + static_cast<int>(x_shift[x_idx]);
            const std::int64_t c_idx =
                (static_cast<std::int64_t>(g) * t_pad + lt) * n_pad + r;
            val = unscale_pow2(c_f32[c_idx], -sh);
            if (apply_fp8_row_scale) {
                val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w_flat.scales)[flat_row]);
            }
        } else {
            val = exact_dot_f64(x_orig + (static_cast<std::int64_t>(tok) * groups + g) * k_g,
                                w_flat, flat_row);
        }
        out[(static_cast<std::int64_t>(tok) * groups + g) * n_g + r] = __float2bfloat16_rn(val);
    }
}

__global__ __launch_bounds__(128) void stage_grouped_w_to_fp16_kernel(
    WeightDevView w_flat, int groups, int n_g, int n_pad, int k_pad, half* __restrict__ dst,
    std::int8_t* __restrict__ shift_out, std::uint8_t* __restrict__ fb_out, bool is_fp8_row) {
    const int r    = static_cast<int>(blockIdx.x);
    const int g    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const std::int64_t slot = static_cast<std::int64_t>(g) * n_pad + r;
    auto* dst_row           = dst + slot * k_pad;

    if (r >= n_g) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        if (tid == 0) {
            shift_out[slot] = 0;
            fb_out[slot]    = 0u;
        }
        return;
    }

    const int flat_row = g * n_g + r;
    if (is_fp8_row) {
        if (tid == 0) {
            shift_out[slot] = -8;
            fb_out[slot]    = 0u;
        }
        const auto* src_row =
            static_cast<const std::uint8_t*>(w_flat.qdata) + static_cast<std::int64_t>(flat_row) * w_flat.k;
        for (int i = tid; i < w_flat.k; i += 128) {
            dst_row[i] = __float2half_rn(decode_e4m3_f32(src_row[i]) * (1.0f / 256.0f));
        }
        for (int i = w_flat.k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
        return;
    }

    __shared__ float s_max[4];
    __shared__ int s_nf[4];
    float local_max = 0.0f;
    int local_nf    = 0;
    for (int col = tid; col < w_flat.k; col += 128) {
        const float v = decode_weight_elem_f32(w_flat, flat_row, col);
        if (!isfinite(v)) {
            local_nf = 1;
        } else {
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, d));
        local_nf |= __shfl_down_sync(0xffffffffu, local_nf, d);
    }
    if (lane == 0) {
        s_max[warp] = local_max;
        s_nf[warp]  = local_nf;
    }
    __syncthreads();

    const float row_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const bool has_nf   = (s_nf[0] | s_nf[1] | s_nf[2] | s_nf[3]) != 0;
    int shift           = 0;
    std::uint8_t fb     = 0u;
    compute_f32_row_shift(row_max, has_nf, shift, fb);
    if (tid == 0) {
        shift_out[slot] = static_cast<std::int8_t>(shift);
        fb_out[slot]    = fb;
    }

    if (fb != 0u || row_max == 0.0f) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float scale = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        for (int col = tid; col < w_flat.k; col += 128) {
            dst_row[col] = __float2half_rn(decode_weight_elem_f32(w_flat, flat_row, col) * scale);
        }
        for (int col = w_flat.k + tid; col < k_pad; col += 128) { dst_row[col] = __ushort_as_half(0); }
    }
}

inline constexpr bool qtype_may_unpack_packet(QType qt) noexcept {
    return qt == QType::FP8_E4M3FN_ROW_BF16 || qt == QType::MXFP8 ||
           qt == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
           qt == QType::FP8_E4M3FN_BLOCK128X128_BF16 || qt == QType::NVFP4 ||
           qt == QType::NVFP4_MUL;
}

inline constexpr std::int32_t kSwigluRowStrip   = 256;
inline constexpr std::int32_t kSwigluTokenStrip = 256;
inline constexpr std::size_t kSwigluCublasWs    = 1ULL << 20;

struct CublasStripPlan {
    int m_strip;
    int t_strip;
    bool stage_all_x;
};

CublasStripPlan choose_cublas_strips(int n, int tokens, int k_pad, std::size_t avail_bytes) {
    const std::size_t k_p    = static_cast<std::size_t>(k_pad);
    const std::size_t t_all  = static_cast<std::size_t>(common::round_up(tokens, 8));
    auto needed = [&](int ms, int ts, bool all_x) -> std::size_t {
        const std::size_t mp = static_cast<std::size_t>(common::round_up(ms, 8));
        const std::size_t tp = static_cast<std::size_t>(common::round_up(ts, 8));
        const std::size_t xp = all_x ? t_all : tp;
        return common::align_up<256>(mp * k_p * sizeof(half)) +
               common::align_up<256>(xp * k_p * sizeof(half)) +
               common::align_up<256>(mp * tp * sizeof(float)) +
               common::align_up<256>(mp) * 2ULL + common::align_up<256>(xp) * 2ULL +
               common::align_up<256>(kCublasWorkspaceBytes) + 4096ULL;
    };
    struct Cand { int m; int t; bool all_x; };
    const Cand cands[] = {
        {std::min(n, 4096), std::min(tokens, 8192), true},
        {std::min(n, 4096), std::min(tokens, 4096), true},
        {std::min(n, 4096), std::min(tokens, 4096), false},
        {std::min(n, 2048), std::min(tokens, 4096), true},
        {std::min(n, 2048), std::min(tokens, 2048), true},
    };
    for (const auto& c : cands) {
        if (needed(c.m, c.t, c.all_x) <= avail_bytes) {
            return {c.m, c.t, c.all_x};
        }
    }
    return {std::min(n, kLinearRowStrip), std::min(tokens, kLinearTokenStrip), false};
}

} // namespace

std::size_t v100_linear_ws_bytes(QType qtype, QuantLayout, std::int32_t n, std::int32_t k,
                                 std::int32_t max_tokens) {
    // Reserve space for: opaque packet BF16 unpack (if packet-quantizable) + cuBLAS staging + 4 MiB WS.
    const std::size_t pkt_unpack =
        qtype_may_unpack_packet(qtype)
            ? common::align_up<256>(static_cast<std::size_t>(k) *
                                    static_cast<std::size_t>(max_tokens) * 2ULL)
            : 0ULL;
    const std::int32_t m_strip = std::min(n, kLinearRowStrip);
    const std::int32_t t_strip = std::min(max_tokens, kLinearTokenStrip);
    const std::size_t m_pad    = static_cast<std::size_t>(common::round_up(m_strip, 8));
    const std::size_t t_pad    = static_cast<std::size_t>(common::round_up(t_strip, 8));
    const std::size_t k_pad    = static_cast<std::size_t>(common::round_up(k, 8));
    const std::size_t gemm_ws =
        common::align_up<256>(m_pad * k_pad * sizeof(half)) +
        common::align_up<256>(t_pad * k_pad * sizeof(half)) +
        common::align_up<256>(m_pad * t_pad * sizeof(float)) +
        common::align_up<256>(m_pad) * 2ULL + common::align_up<256>(t_pad) * 2ULL +
        common::align_up<256>(kCublasWorkspaceBytes);
    return pkt_unpack + gemm_ws;
}

std::size_t v100_swiglu_ws_bytes(QType qtype, QuantLayout, std::int32_t gate_up_rows,
                                 std::int32_t k, std::int32_t max_tokens) {
    const std::int32_t half_n    = gate_up_rows / 2;
    const std::size_t pkt_unpack =
        qtype_may_unpack_packet(qtype)
            ? common::align_up<256>(static_cast<std::size_t>(k) *
                                    static_cast<std::size_t>(max_tokens) * 2ULL)
            : 0ULL;
    const std::int32_t m_strip = std::min(half_n, kSwigluRowStrip);
    const std::int32_t t_strip = std::min(max_tokens, kSwigluTokenStrip);
    const std::size_t m_pad    = static_cast<std::size_t>(common::round_up(m_strip, 8));
    const std::size_t t_pad    = static_cast<std::size_t>(common::round_up(t_strip, 8));
    const std::size_t k_pad    = static_cast<std::size_t>(common::round_up(k, 8));
    const std::size_t gemm_ws =
        common::align_up<256>(m_pad * k_pad * sizeof(half)) +
        common::align_up<256>(t_pad * k_pad * sizeof(half)) +
        common::align_up<256>(m_pad * t_pad * sizeof(float)) * 2ULL +
        common::align_up<256>(m_pad) * 4ULL + common::align_up<256>(t_pad) * 2ULL +
        common::align_up<256>(kSwigluCublasWs);
    return pkt_unpack + gemm_ws;
}

std::size_t v100_grouped_ws_bytes(QType, QuantLayout, std::int32_t groups,
                                  std::int32_t n_per_group, std::int32_t k_per_group,
                                  std::int32_t max_tokens) {
    const std::size_t pkt_unpack = common::align_up<256>(
        static_cast<std::size_t>(k_per_group) * static_cast<std::size_t>(groups) *
        static_cast<std::size_t>(max_tokens) * 2ULL);
    const std::int32_t t_strip = std::min(max_tokens, kLinearTokenStrip);
    const std::size_t n_pad    = static_cast<std::size_t>(common::round_up(n_per_group, 8));
    const std::size_t t_pad    = static_cast<std::size_t>(common::round_up(t_strip, 8));
    const std::size_t k_pad    = static_cast<std::size_t>(common::round_up(k_per_group, 8));
    const std::size_t g        = static_cast<std::size_t>(groups);
    const std::size_t gemm_ws =
        common::align_up<256>(g * n_pad * k_pad * sizeof(half)) +
        common::align_up<256>(g * t_pad * k_pad * sizeof(half)) +
        common::align_up<256>(g * n_pad * t_pad * sizeof(float)) +
        common::align_up<256>(g * n_pad) * 2ULL + common::align_up<256>(g * t_pad) * 2ULL +
        common::align_up<256>(kCublasWorkspaceBytes);
    return pkt_unpack + gemm_ws;
}

void launch_v100_cublas_linear(const Tensor& x, const Weight& w, Tensor& out,
                               const LinearEpilogue& epilogue, WorkspaceArena& workspace,
                               int device_id, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }

    auto scope            = workspace.scope();
    const int k_pad       = common::round_up(w.k, 8);
    const auto plan       = choose_cublas_strips(w.n, tokens, k_pad, workspace.remaining_bytes());
    const int m_strip_max = plan.m_strip;
    const int t_strip_max = plan.t_strip;
    const int m_pad_max   = common::round_up(m_strip_max, 8);
    const int t_pad_max   = common::round_up(t_strip_max, 8);
    const int x_pad_max   = plan.stage_all_x ? common::round_up(tokens, 8) : t_pad_max;

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(x_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* c_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float), 256ULL).data);
    auto* w_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* w_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* x_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(x_pad_max), 256ULL).data);
    auto* x_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(x_pad_max), 256ULL).data);
    void* cb_ws   = workspace.alloc_bytes(kCublasWorkspaceBytes, 256ULL).data;

    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data);
    const auto* b_ptr =
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
    const auto* r_ptr =
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
    auto* o_ptr            = static_cast<__nv_bfloat16*>(out.data);
    const WeightDevView wv = make_weight_dev_view(w);
    float global_alpha     = 1.0f;
    const int scale_mode   = cublas_weight_scale_mode(w, global_alpha);

    if (plan.stage_all_x) {
        stage_bf16_x_to_fp16_kernel<<<static_cast<unsigned>(x_pad_max), 128, 0, stream>>>(
            x_ptr, w.k, k_pad, tokens, x_pad_max, x_fp16, x_shift, x_fb);
        CUDA_CHECK(cudaGetLastError());

        for (int row0 = 0; row0 < w.n; row0 += m_strip_max) {
            const int m_cur = std::min(m_strip_max, w.n - row0);
            const int m_pad = common::round_up(m_cur, 8);
            stage_weight_strip(w, row0, m_cur, m_pad, k_pad, scale_mode, w_fp16, w_shift, w_fb,
                               stream);

            for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
                const int t_cur = std::min(t_strip_max, tokens - t0);
                const int t_pad = common::round_up(t_cur, 8);
                cublas_gemm_f16_tn(w_fp16, k_pad,
                                   x_fp16 + static_cast<std::int64_t>(t0) * k_pad, k_pad, c_f32,
                                   m_pad, m_pad, t_pad, k_pad, 1.0f, 0.0f, cb_ws,
                                   kCublasWorkspaceBytes, device_id, stream);

                const bool vec4 = (m_cur & 3) == 0 && (row0 & 3) == 0 && (w.n & 3) == 0 && (m_pad & 3) == 0;
                const std::int64_t elems = static_cast<std::int64_t>(vec4 ? (m_cur >> 2) : m_cur) * t_cur;
                const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
                cublas_linear_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                    c_f32, w_shift, w_fb, x_shift + t0, x_fb + t0, x_ptr, wv, b_ptr, r_ptr, o_ptr,
                    row0, m_cur, m_pad, t0, t_cur, scale_mode, global_alpha);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return;
    }

    for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
        const int t_cur = std::min(t_strip_max, tokens - t0);
        const int t_pad = common::round_up(t_cur, 8);
        stage_bf16_x_to_fp16_kernel<<<static_cast<unsigned>(t_pad), 128, 0, stream>>>(
            x_ptr + static_cast<std::int64_t>(t0) * w.k, w.k, k_pad, t_cur, t_pad, x_fp16, x_shift,
            x_fb);
        CUDA_CHECK(cudaGetLastError());

        for (int row0 = 0; row0 < w.n; row0 += m_strip_max) {
            const int m_cur = std::min(m_strip_max, w.n - row0);
            const int m_pad = common::round_up(m_cur, 8);
            stage_weight_strip(w, row0, m_cur, m_pad, k_pad, scale_mode, w_fp16, w_shift, w_fb,
                               stream);

            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, c_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kCublasWorkspaceBytes, device_id, stream);

            const bool vec4 = (m_cur & 3) == 0 && (row0 & 3) == 0 && (w.n & 3) == 0 && (m_pad & 3) == 0;
            const std::int64_t elems = static_cast<std::int64_t>(vec4 ? (m_cur >> 2) : m_cur) * t_cur;
            const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
            cublas_linear_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                c_f32, w_shift, w_fb, x_shift, x_fb, x_ptr, wv, b_ptr, r_ptr, o_ptr, row0, m_cur,
                m_pad, t0, t_cur, scale_mode, global_alpha);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void launch_v100_cublas_split(const Tensor& x, const Weight& w,
                              const common::LinearSplitPlan& plan, const Tensor* bias,
                              WorkspaceArena& workspace, int device_id, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }

    auto scope            = workspace.scope();
    const int k_pad       = common::round_up(w.k, 8);
    const auto splan      = choose_cublas_strips(w.n, tokens, k_pad, workspace.remaining_bytes());
    const int m_strip_max = splan.m_strip;
    const int t_strip_max = splan.t_strip;
    const int m_pad_max   = common::round_up(m_strip_max, 8);
    const int t_pad_max   = common::round_up(t_strip_max, 8);
    const int x_pad_max   = splan.stage_all_x ? common::round_up(tokens, 8) : t_pad_max;

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(x_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* c_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float), 256ULL).data);
    auto* w_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* w_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* x_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(x_pad_max), 256ULL).data);
    auto* x_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(x_pad_max), 256ULL).data);
    void* cb_ws   = workspace.alloc_bytes(kCublasWorkspaceBytes, 256ULL).data;

    const auto* x_ptr      = static_cast<const __nv_bfloat16*>(x.data);
    const auto* b_ptr      = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    const WeightDevView wv = make_weight_dev_view(w);
    const SplitPlanDevC sp = make_split_plan_dev_c(plan);
    float global_alpha     = 1.0f;
    const int scale_mode   = cublas_weight_scale_mode(w, global_alpha);

    if (splan.stage_all_x) {
        stage_bf16_x_to_fp16_kernel<<<static_cast<unsigned>(x_pad_max), 128, 0, stream>>>(
            x_ptr, w.k, k_pad, tokens, x_pad_max, x_fp16, x_shift, x_fb);
        CUDA_CHECK(cudaGetLastError());

        for (int row0 = 0; row0 < w.n; row0 += m_strip_max) {
            const int m_cur = std::min(m_strip_max, w.n - row0);
            const int m_pad = common::round_up(m_cur, 8);
            stage_weight_strip(w, row0, m_cur, m_pad, k_pad, scale_mode, w_fp16, w_shift, w_fb,
                               stream);

            for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
                const int t_cur = std::min(t_strip_max, tokens - t0);
                const int t_pad = common::round_up(t_cur, 8);
                cublas_gemm_f16_tn(w_fp16, k_pad,
                                   x_fp16 + static_cast<std::int64_t>(t0) * k_pad, k_pad, c_f32,
                                   m_pad, m_pad, t_pad, k_pad, 1.0f, 0.0f, cb_ws,
                                   kCublasWorkspaceBytes, device_id, stream);

                const std::int64_t elems = static_cast<std::int64_t>(m_cur) * t_cur;
                const std::int64_t work  = ((m_cur & 3) == 0 && (m_pad & 3) == 0) ? (elems >> 2) : elems;
                const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((work + 255) / 256, 65535));
                cublas_split_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                    c_f32, w_shift, w_fb, x_shift + t0, x_fb + t0, x_ptr, wv, b_ptr, sp, row0,
                    m_cur, m_pad, t0, t_cur, scale_mode, global_alpha);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        return;
    }

    for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
        const int t_cur = std::min(t_strip_max, tokens - t0);
        const int t_pad = common::round_up(t_cur, 8);
        stage_bf16_x_to_fp16_kernel<<<static_cast<unsigned>(t_pad), 128, 0, stream>>>(
            x_ptr + static_cast<std::int64_t>(t0) * w.k, w.k, k_pad, t_cur, t_pad, x_fp16, x_shift,
            x_fb);
        CUDA_CHECK(cudaGetLastError());

        for (int row0 = 0; row0 < w.n; row0 += m_strip_max) {
            const int m_cur = std::min(m_strip_max, w.n - row0);
            const int m_pad = common::round_up(m_cur, 8);
            stage_weight_strip(w, row0, m_cur, m_pad, k_pad, scale_mode, w_fp16, w_shift, w_fb,
                               stream);

            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, c_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kCublasWorkspaceBytes, device_id, stream);

            const std::int64_t elems = static_cast<std::int64_t>(m_cur) * t_cur;
            const std::int64_t work  = ((m_cur & 3) == 0 && (m_pad & 3) == 0) ? (elems >> 2) : elems;
            const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((work + 255) / 256, 65535));
            cublas_split_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                c_f32, w_shift, w_fb, x_shift, x_fb, x_ptr, wv, b_ptr, sp, row0, m_cur, m_pad, t0,
                t_cur, scale_mode, global_alpha);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void launch_v100_cublas_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out,
                               const Tensor* bias, float clamp_limit, WorkspaceArena& workspace,
                               int device_id, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }

    auto scope            = workspace.scope();
    const int half_n      = gate_up_w.n / 2;
    const int m_strip_max = std::min(half_n, kSwigluRowStrip);
    const int t_strip_max = std::min(tokens, kSwigluTokenStrip);
    const int m_pad_max   = common::round_up(m_strip_max, 8);
    const int t_pad_max   = common::round_up(t_strip_max, 8);
    const int k_pad       = common::round_up(gate_up_w.k, 8);

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* cg_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float), 256ULL).data);
    auto* cu_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float), 256ULL).data);
    auto* wg_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* wg_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* wu_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* wu_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* x_shift  = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    auto* x_fb     = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    void* cb_ws    = workspace.alloc_bytes(kSwigluCublasWs, 256ULL).data;

    const auto* x_ptr      = static_cast<const __nv_bfloat16*>(x.data);
    const auto* b_ptr      = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    auto* o_ptr            = static_cast<__nv_bfloat16*>(out.data);
    const WeightDevView wv = make_weight_dev_view(gate_up_w);
    float global_alpha     = 1.0f;
    const int scale_mode   = cublas_weight_scale_mode(gate_up_w, global_alpha);

    for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
        const int t_cur = std::min(t_strip_max, tokens - t0);
        const int t_pad = common::round_up(t_cur, 8);
        stage_bf16_x_to_fp16_kernel<<<static_cast<unsigned>(t_pad), 128, 0, stream>>>(
            x_ptr + static_cast<std::int64_t>(t0) * gate_up_w.k, gate_up_w.k, k_pad, t_cur, t_pad,
            x_fp16, x_shift, x_fb);
        CUDA_CHECK(cudaGetLastError());

        for (int r0 = 0; r0 < half_n; r0 += m_strip_max) {
            const int m_cur = std::min(m_strip_max, half_n - r0);
            const int m_pad = common::round_up(m_cur, 8);
            stage_weight_strip(gate_up_w, r0, m_cur, m_pad, k_pad, scale_mode, w_fp16, wg_shift,
                               wg_fb, stream);
            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, cg_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kSwigluCublasWs, device_id, stream);

            stage_weight_strip(gate_up_w, half_n + r0, m_cur, m_pad, k_pad, scale_mode, w_fp16,
                               wu_shift, wu_fb, stream);
            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, cu_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kSwigluCublasWs, device_id, stream);

            const std::int64_t elems = static_cast<std::int64_t>(m_cur) * t_cur;
            const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
            cublas_swiglu_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                cg_f32, cu_f32, wg_shift, wg_fb, wu_shift, wu_fb, x_shift, x_fb, x_ptr, wv, b_ptr,
                o_ptr, half_n, r0, m_cur, m_pad, t0, t_cur, clamp_limit, scale_mode, global_alpha);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void launch_v100_grouped_linear(const Tensor& x, const Weight& w, Tensor& out,
                                WorkspaceArena& workspace, int device_id, cudaStream_t stream) {
    const int groups = w.shape[0];
    const int n_g    = w.shape[1];
    const int k_g    = w.shape[2];
    const int tokens = x.ne[2];
    if (tokens <= 0) { return; }

    WeightDevView w_flat = make_weight_dev_view(w);
    w_flat.n             = groups * n_g;
    w_flat.k             = k_g;
    w_flat.padded_k      = k_g;

    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data);
    auto* o_ptr       = static_cast<__nv_bfloat16*>(out.data);

    if (tokens <= 16) {
        const dim3 grid(static_cast<unsigned>(common::div_up(n_g, 4)),
                        static_cast<unsigned>(groups), static_cast<unsigned>(tokens));
        v100_grouped_gemv_kernel<<<grid, 128, 0, stream>>>(x_ptr, w_flat, groups, n_g, k_g, tokens,
                                                           o_ptr);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto scope            = workspace.scope();
    const int t_strip_max = std::min(tokens, kLinearTokenStrip);
    const int n_pad       = common::round_up(n_g, 8);
    const int t_pad_max   = common::round_up(t_strip_max, 8);
    const int k_pad       = common::round_up(k_g, 8);
    const bool is_fp8_row = (w.qtype == QType::FP8_E4M3FN_ROW_BF16);

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * n_pad * k_pad * sizeof(half), 256ULL).data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * t_pad_max * k_pad * sizeof(half), 256ULL).data);
    auto* c_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * n_pad * t_pad_max * sizeof(float), 256ULL).data);
    auto* w_shift = reinterpret_cast<std::int8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * n_pad, 256ULL).data);
    auto* w_fb = reinterpret_cast<std::uint8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * n_pad, 256ULL).data);
    auto* x_shift = reinterpret_cast<std::int8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * t_pad_max, 256ULL).data);
    auto* x_fb = reinterpret_cast<std::uint8_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(groups) * t_pad_max, 256ULL).data);
    void* cb_ws = workspace.alloc_bytes(kCublasWorkspaceBytes, 256ULL).data;

    {
        const dim3 grid(static_cast<unsigned>(n_pad), static_cast<unsigned>(groups));
        stage_grouped_w_to_fp16_kernel<<<grid, 128, 0, stream>>>(
            w_flat, groups, n_g, n_pad, k_pad, w_fp16, w_shift, w_fb, is_fp8_row);
        CUDA_CHECK(cudaGetLastError());
    }

    const std::int64_t stride_a = static_cast<std::int64_t>(n_pad) * k_pad;
    for (int t0 = 0; t0 < tokens; t0 += t_strip_max) {
        const int t_cur = std::min(t_strip_max, tokens - t0);
        const int t_pad = common::round_up(t_cur, 8);
        const dim3 xgrid(static_cast<unsigned>(t_pad), static_cast<unsigned>(groups));
        stage_grouped_x_to_fp16_kernel<<<xgrid, 128, 0, stream>>>(
            x_ptr + static_cast<std::int64_t>(t0) * groups * k_g, groups, k_g, k_pad, t_cur, t_pad,
            x_fp16, x_shift, x_fb);
        CUDA_CHECK(cudaGetLastError());

        const std::int64_t stride_b = static_cast<std::int64_t>(t_pad) * k_pad;
        const std::int64_t stride_c = static_cast<std::int64_t>(n_pad) * t_pad;
        cublas_gemm_strided_batched_f16_tn(w_fp16, k_pad, stride_a, x_fp16, k_pad, stride_b, c_f32,
                                           n_pad, stride_c, n_pad, t_pad, k_pad, groups, 1.0f, 0.0f,
                                           cb_ws, kCublasWorkspaceBytes, device_id, stream);

        const std::int64_t elems = static_cast<std::int64_t>(groups) * n_g * t_cur;
        const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
        grouped_cublas_epilogue_kernel<<<blocks, 256, 0, stream>>>(
            c_f32, w_shift, w_fb, x_shift, x_fb, x_ptr, w_flat, groups, n_g, n_pad, k_g, t0, t_cur,
            t_pad, o_ptr, is_fp8_row);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::v100
