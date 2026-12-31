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
    __shared__ unsigned s_min[4];
    const auto* src_row = src + static_cast<std::int64_t>(tok) * k;

    unsigned max_u  = 0u;
    unsigned min_nz = 0x7fffu;
    for (int i = tid; i < k; i += 128) {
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
        shift_out[tok] = static_cast<std::int8_t>(shift);
        fb_out[tok]    = static_cast<std::uint8_t>(fb);
    }

    if (fb != 0u || bmax == 0u) {
        for (int i = tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
    } else {
        const float scale = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        for (int i = tid; i < k; i += 128) {
            dst_row[i] = __float2half_rn(__bfloat162float(src_row[i]) * scale);
        }
        for (int i = k + tid; i < k_pad; i += 128) { dst_row[i] = __ushort_as_half(0); }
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
    int rows_in_strip, int m_pad, int t0, int t_in_strip, bool apply_fp8_row_scale) {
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
            if (apply_fp8_row_scale) {
                val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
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
    int rows_in_strip, int m_pad, int t0, int t_in_strip, bool apply_fp8_row_scale) {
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
            if (apply_fp8_row_scale) {
                val *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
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
    int rows_in_strip, int m_pad, int t0, int t_in_strip, float clamp_limit,
    bool apply_fp8_row_scale) {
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
            if (apply_fp8_row_scale) {
                g *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[g_row]);
            }
        } else {
            g = exact_dot_f64(x_orig + static_cast<std::int64_t>(tok) * w.k, w, g_row);
        }

        float u = 0.0f;
        if (__builtin_expect(wu_fb[lr] == 0u && x_fb[lt] == 0u, true)) {
            const int sh = static_cast<int>(wu_shift[lr]) + static_cast<int>(x_shift[lt]);
            u            = unscale_pow2(c_up[static_cast<std::int64_t>(lt) * m_pad + lr], -sh);
            if (apply_fp8_row_scale) {
                u *= __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[u_row]);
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

void stage_weight_strip(const Weight& w, int row0, int rows_in_strip, int m_pad, int k_pad,
                        half* w_fp16, std::int8_t* w_shift, std::uint8_t* w_fb,
                        cudaStream_t stream) {
    if (w.qtype == QType::BF16) {
        stage_bf16_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(w.qdata), row0, rows_in_strip, m_pad, w.k, k_pad,
            w_fp16, w_shift, w_fb);
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        stage_fp8_row_w_strip_kernel<<<static_cast<unsigned>(m_pad), 128, 0, stream>>>(
            static_cast<const std::uint8_t*>(w.qdata), row0, rows_in_strip, m_pad, w.k, k_pad,
            w_fp16, w_shift, w_fb);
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

    auto scope             = workspace.scope();
    const int m_strip_max  = std::min(w.n, kLinearRowStrip);
    const int t_strip_max  = std::min(tokens, kLinearTokenStrip);
    const int m_pad_max    = common::round_up(m_strip_max, 8);
    const int t_pad_max    = common::round_up(t_strip_max, 8);
    const int k_pad        = common::round_up(w.k, 8);

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* c_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float), 256ULL).data);
    auto* w_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* w_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* x_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    auto* x_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    void* cb_ws   = workspace.alloc_bytes(kCublasWorkspaceBytes, 256ULL).data;

    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data);
    const auto* b_ptr =
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
    const auto* r_ptr =
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
    auto* o_ptr             = static_cast<__nv_bfloat16*>(out.data);
    const WeightDevView wv  = make_weight_dev_view(w);
    const bool apply_fp8_sc = (w.qtype == QType::FP8_E4M3FN_ROW_BF16);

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
            stage_weight_strip(w, row0, m_cur, m_pad, k_pad, w_fp16, w_shift, w_fb, stream);

            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, c_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kCublasWorkspaceBytes, device_id, stream);

            const std::int64_t elems = static_cast<std::int64_t>(m_cur) * t_cur;
            const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
            cublas_linear_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                c_f32, w_shift, w_fb, x_shift, x_fb, x_ptr, wv, b_ptr, r_ptr, o_ptr, row0, m_cur,
                m_pad, t0, t_cur, apply_fp8_sc);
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
    const int m_strip_max = std::min(w.n, kLinearRowStrip);
    const int t_strip_max = std::min(tokens, kLinearTokenStrip);
    const int m_pad_max   = common::round_up(m_strip_max, 8);
    const int t_pad_max   = common::round_up(t_strip_max, 8);
    const int k_pad       = common::round_up(w.k, 8);

    auto* w_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* x_fp16 = reinterpret_cast<half*>(
        workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max) * k_pad * sizeof(half), 256ULL).data);
    auto* c_f32 = reinterpret_cast<float*>(
        workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max) * t_pad_max * sizeof(float), 256ULL).data);
    auto* w_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* w_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(m_pad_max), 256ULL).data);
    auto* x_shift = reinterpret_cast<std::int8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    auto* x_fb    = reinterpret_cast<std::uint8_t*>(workspace.alloc_bytes(static_cast<std::size_t>(t_pad_max), 256ULL).data);
    void* cb_ws   = workspace.alloc_bytes(kCublasWorkspaceBytes, 256ULL).data;

    const auto* x_ptr      = static_cast<const __nv_bfloat16*>(x.data);
    const auto* b_ptr      = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    const WeightDevView wv = make_weight_dev_view(w);
    const SplitPlanDevC sp = make_split_plan_dev_c(plan);
    const bool apply_fp8   = (w.qtype == QType::FP8_E4M3FN_ROW_BF16);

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
            stage_weight_strip(w, row0, m_cur, m_pad, k_pad, w_fp16, w_shift, w_fb, stream);

            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, c_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kCublasWorkspaceBytes, device_id, stream);

            const std::int64_t elems = static_cast<std::int64_t>(m_cur) * t_cur;
            const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
            cublas_split_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                c_f32, w_shift, w_fb, x_shift, x_fb, x_ptr, wv, b_ptr, sp, row0, m_cur, m_pad, t0,
                t_cur, apply_fp8);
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
    const bool apply_fp8   = (gate_up_w.qtype == QType::FP8_E4M3FN_ROW_BF16);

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
            stage_weight_strip(gate_up_w, r0, m_cur, m_pad, k_pad, w_fp16, wg_shift, wg_fb, stream);
            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, cg_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kSwigluCublasWs, device_id, stream);

            stage_weight_strip(gate_up_w, half_n + r0, m_cur, m_pad, k_pad, w_fp16, wu_shift,
                               wu_fb, stream);
            cublas_gemm_f16_tn(w_fp16, k_pad, x_fp16, k_pad, cu_f32, m_pad, m_pad, t_pad, k_pad,
                               1.0f, 0.0f, cb_ws, kSwigluCublasWs, device_id, stream);

            const std::int64_t elems = static_cast<std::int64_t>(m_cur) * t_cur;
            const unsigned blocks    = static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
            cublas_swiglu_epilogue_kernel<<<blocks, 256, 0, stream>>>(
                cg_f32, cu_f32, wg_shift, wg_fb, wu_shift, wu_fb, x_shift, x_fb, x_ptr, wv, b_ptr,
                o_ptr, half_n, r0, m_cur, m_pad, t0, t_cur, clamp_limit, apply_fp8);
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
