#pragma once
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/kernels/volta/prepared_activation.cuh"
#include "ops/linear/kernels/volta/v100/predecoded_hmma.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "cutlass/gemm/device/gemm.h"
#include <algorithm>
#include <cublas_v2.h>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer {
void register_device_teardown_callback(void (*fn)(int device_id)) noexcept;
} // namespace ninfer

namespace ninfer::ops::detail {

template <class Operands>
__global__ void volta_decode_weight(Operands p, half* weights, float* weight_l2) {
    const int v = int(blockIdx.x) * 256 + threadIdx.x;
    if (v >= p.rows * (p.k / 8)) return;
    const int row = v / (p.k / 8), k = (v % (p.k / 8)) * 8;
    __align__(16) half result[8];
    float sq = 0.0f;
    if constexpr (std::is_same_v<Operands, Nvfp4A16Operands>) {
        const unsigned word = __ldg(
            reinterpret_cast<const unsigned*>(p.codes + std::int64_t(row) * (p.k / 2) + k / 2));
        const unsigned code = p.scales[volta_nvfp4_scale(row, k / 16, p.k)];
        const half2 sc      = volta_fp8_pair(code, code);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned bits =
                ((word << (12 - 4 * j)) & 0x80008000u) |
                (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            const half2 val = __hmul2(
                __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f)), sc);
            const float2 f = __half22float2(val);
            sq             = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            result[j]      = __low2half(val);
            result[j + 4]  = __high2half(val);
        }
    } else {
        const uint2 words =
            __ldg(reinterpret_cast<const uint2*>(p.codes + std::int64_t(row) * p.k + k));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half2 val = volta_fp8_pair(words.x >> (j * 8), words.y >> (j * 8));
            const float2 f  = __half22float2(val);
            sq              = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
            result[j]       = __low2half(val);
            result[j + 4]   = __high2half(val);
        }
    }
    reinterpret_cast<uint4*>(weights)[v] = *reinterpret_cast<const uint4*>(result);
    if (weight_l2) {
        if ((p.k & 255) == 0) {
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
            if ((threadIdx.x & 31) == 0) atomicAdd(weight_l2 + row, sq);
        } else {
            atomicAdd(weight_l2 + row, sq);
        }
    }
}

template <class Operands>
__global__ void volta_decode_packed_weight(Operands p, half* weights, float* weight_l2) {
    __shared__ __align__(16) half tile[32][136];
    __shared__ float sq_s[32][9];
    const int row_block = int(blockIdx.x) / (p.k / 128);
    const int k_block   = int(blockIdx.x) % (p.k / 128);
    const int i         = row_block * 32 * (p.k / 16) + (k_block * 8 + int(threadIdx.x) / 32) * 32 +
                  int(threadIdx.x) % 32;
    const int lane = i % 32, group = (i / 32) % (p.k / 16);
    const int row = i / (32 * (p.k / 16)) * 32 + (lane / 4 % 4) * 8 + lane % 4 + (lane / 16) * 4;
    __align__(16) half2 result[8];
    float sq = 0.0f;
    if constexpr (volta_nvfp4_v<Operands>) {
        const uint2 raw     = __ldg(reinterpret_cast<const uint2*>(p.codes + std::int64_t(i) * 8));
        const unsigned code = p.scales[i];
        const half2 scale   = volta_fp8_pair(code, code);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = j < 4 ? raw.x : raw.y;
            const int shift     = j % 4;
            const unsigned bits =
                ((word << (12 - 4 * shift)) & 0x80008000u) |
                (shift < 3 ? (word << (9 - 4 * shift)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            result[j] = __hmul2(
                __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f)), scale);
            const float2 f = __half22float2(result[j]);
            sq             = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    } else {
        const uint4 raw   = __ldg(reinterpret_cast<const uint4*>(p.codes + std::int64_t(i) * 16));
        const auto* words = reinterpret_cast<const unsigned*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            result[j] =
                volta_fp8_pair(words[j / 2] >> (j % 2 * 16), words[j / 2] >> (j % 2 * 16 + 8));
            const float2 f = __half22float2(result[j]);
            sq             = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    if (weight_l2) sq_s[row & 31][group & 7] = sq;
    auto* dst = reinterpret_cast<uint4*>(&tile[row % 32][(group % 8) * 16]);
    dst[0]    = reinterpret_cast<const uint4*>(result)[0];
    dst[1]    = reinterpret_cast<const uint4*>(result)[1];
    __syncthreads();
    if (weight_l2 && int(threadIdx.x) < 32) {
        const int r_out = row_block * 32 + int(threadIdx.x);
        if (r_out < p.rows) {
            float sum8 = 0.0f;
#pragma unroll
            for (int g = 0; g < 8; ++g) sum8 += sq_s[int(threadIdx.x)][g];
            atomicAdd(weight_l2 + r_out, sum8);
        }
    }
#pragma unroll
    for (int item = 0; item < 2; ++item) {
        const int linear = int(threadIdx.x) * 8 + item * 2048;
        const int r = linear / 128, c = linear % 128;
        *reinterpret_cast<uint4*>(weights + std::int64_t(row_block * 32 + r) * p.k + k_block * 128 +
                                  c) = *reinterpret_cast<const uint4*>(&tile[r][c]);
    }
}

template <int = 0>
__global__ void volta_zero_f32_kernel(float* __restrict__ dst, int count) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < count) dst[i] = 0.0f;
}

template <class Operands>
void launch_volta_decode_weight(Operands p, half* weight, float* weight_l2, cudaStream_t stream) {
    // Kernel-only reset (zero cudaMemsetAsync -> legal inside switchable DecodeGraphSection).
    if (weight_l2 && p.rows > 0)
        volta_zero_f32_kernel<<<(p.rows + 255) / 256, 256, 0, stream>>>(weight_l2, p.rows);
    if constexpr (volta_packed_v<Operands>)
        volta_decode_packed_weight<<<(p.rows * (p.k / 16) + 255) / 256, 256, 0, stream>>>(
            p, weight, weight_l2);
    else
        volta_decode_weight<<<(p.rows * (p.k / 8) + 255) / 256, 256, 0, stream>>>(p, weight,
                                                                                  weight_l2);
    CUDA_CHECK(cudaGetLastError());
}

template <class Operands>
__device__ __forceinline__ float volta_finish_value(Operands p, VoltaPreparedActivation prepared,
                                                    const half* __restrict__ weights,
                                                    const float* values, int row, int token,
                                                    int local_token) {
    const auto& tile = prepared.tiles[token];
    double value     = static_cast<double>(values[std::int64_t(local_token) * p.rows + row]) *
                   static_cast<double>(volta_inverse_scale(tile.scale));
    value = volta_correct_predecoded_f64(weights, p.k, row, 0, value, tile.residuals);
    return static_cast<float>(value * static_cast<double>(volta_weight_factor(p, row)));
}

// Exceptional rows keep full BF16 range in FP64. A warp cooperates on each dot product
// so a dense correction does not serialize the entire K dimension in one thread.
template <class Operands>
__device__ __forceinline__ float volta_fallback_dot(Operands p, int row, int token) {
    return volta_fallback_dot_f64(p, row, token);
}

template <class Operands>
__device__ __forceinline__ void volta_weight_factor8(Operands p, int row, float4& lo, float4& hi) {
    if constexpr (volta_nvfp4_v<Operands>) {
        lo = make_float4(p.alpha, p.alpha, p.alpha, p.alpha);
        hi = lo;
    } else {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p.scales + row));
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
        lo              = make_float4(f0.x, f0.y, f1.x, f1.y);
        hi              = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
}

// Vectorized 8-row x {1,2,4}-token FP32-output finisher for all aligned V100 projections,
// residual additions, and paired SwiGLU outputs (zero FP16 output quantization loss).
// Single unified warp-cooperative exact FP64 fallback block keeps fast-path SASS compact (< 4 KiB
// hot footprint inside Volta's 12 KiB L1 I-cache).
template <bool Paired, class Operands, class Output, class Epilogue>
__global__ __launch_bounds__(256, 2) void volta_finish_gemm_vec8(
    Operands p, VoltaPreparedActivation prepared, const half* __restrict__ weights,
    const float* __restrict__ values, const float* __restrict__ weight_l2, int tok_offset,
    int tok_count, int tok_step, float k_err_coeff, Output output, Epilogue epilogue) {
    const int rows       = Paired ? p.rows / 2 : p.rows;
    const int row        = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 8;
    const int local_t0   = int(blockIdx.y) * tok_step;
    const bool in_bounds = row < rows;

    float wfg[8]{};
    float wlg_s[8]{};
    float wfu[8]{};
    float wlu_s[8]{};
    if (in_bounds) {
        float4 wf0_lo{}, wf0_hi{};
        volta_weight_factor8(p, row, wf0_lo, wf0_hi);
        const float4 wl0_lo = __ldg(reinterpret_cast<const float4*>(weight_l2 + row));
        const float4 wl0_hi = __ldg(reinterpret_cast<const float4*>(weight_l2 + row + 4));
        wfg[0] = wf0_lo.x; wfg[1] = wf0_lo.y; wfg[2] = wf0_lo.z; wfg[3] = wf0_lo.w;
        wfg[4] = wf0_hi.x; wfg[5] = wf0_hi.y; wfg[6] = wf0_hi.z; wfg[7] = wf0_hi.w;
        const float wl0[8]{wl0_lo.x, wl0_lo.y, wl0_lo.z, wl0_lo.w,
                           wl0_hi.x, wl0_hi.y, wl0_hi.z, wl0_hi.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wls = sqrtf(wl0[j]) * fabsf(wfg[j]);
            wlg_s[j]        = (wl0[j] > 0.0f && wfg[j] != 0.0f && wls <= 0.0f)
                                  ? __uint_as_float(0x7f800000u)
                                  : wls;
        }
        if constexpr (Paired) {
            float4 wf1_lo{}, wf1_hi{};
            volta_weight_factor8(p, row + rows, wf1_lo, wf1_hi);
            const float4 wl1_lo = __ldg(reinterpret_cast<const float4*>(weight_l2 + row + rows));
            const float4 wl1_hi =
                __ldg(reinterpret_cast<const float4*>(weight_l2 + row + rows + 4));
            wfu[0] = wf1_lo.x; wfu[1] = wf1_lo.y; wfu[2] = wf1_lo.z; wfu[3] = wf1_lo.w;
            wfu[4] = wf1_hi.x; wfu[5] = wf1_hi.y; wfu[6] = wf1_hi.z; wfu[7] = wf1_hi.w;
            const float wl1[8]{wl1_lo.x, wl1_lo.y, wl1_lo.z, wl1_lo.w,
                               wl1_hi.x, wl1_hi.y, wl1_hi.z, wl1_hi.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float wls = sqrtf(wl1[j]) * fabsf(wfu[j]);
                wlu_s[j]        = (wl1[j] > 0.0f && wfu[j] != 0.0f && wls <= 0.0f)
                                      ? __uint_as_float(0x7f800000u)
                                      : wls;
            }
        }
    }

    __nv_bfloat16* seg_base = nullptr;
    std::int64_t seg_ld     = 0;
    int seg_row             = 0;
    int seg_tok_off         = 0;
    if constexpr (requires { output.resolve_segment(row, seg_base, seg_ld, seg_row, seg_tok_off); }) {
        if (in_bounds) output.resolve_segment(row, seg_base, seg_ld, seg_row, seg_tok_off);
    }

    auto scale_proj_fast = [](float raw_v, float inv, float wf, float err_scale, float wls,
                              float& out_v, float& out_e) {
        const float mid   = raw_v * inv;
        const unsigned mb = __float_as_uint(mid) & 0x7f800000u;
        const bool mid_ok = (mb != 0u && mb != 0x7f800000u) || (raw_v == 0.0f);
        out_v             = mid * wf;
        const float raw_e = fmaf(err_scale, wls, (2.0f * 5.9604645e-8f) * fabsf(out_v));
        const bool bad_e =
            !mid_ok || !isfinite(out_v) || !isfinite(raw_e) ||
            (wf != 0.0f &&
             ((raw_v != 0.0f && fabsf(out_v) < 1.18e-38f) ||
              (err_scale > 0.0f && wls > 0.0f && raw_e < 1.18e-38f)));
        out_e = bad_e ? __uint_as_float(0x7f800000u) : raw_e;
    };

#pragma unroll 1
    for (int dt = 0; dt < tok_step; ++dt) {
        const int local_t = local_t0 + dt;
        if (local_t >= tok_count) break;
        const int token   = tok_offset + local_t;
        const auto& tile  = prepared.tiles[token];
        const bool tok_fb = tile.fallback;
        unsigned bad_bits = 0u;
        unsigned bad_mask = 0u;

        if (__builtin_expect(!tok_fb, true)) {
            const bool dense_res  = (tile.residuals.count == 0xffffffffu);
            const bool sparse_res = (!dense_res && tile.residuals.count != 0u);
            const float err_scale = k_err_coeff * volta_tile_x_l2(tile) +
                                    (dense_res ? tile.residuals.value[0] : 0.0f);
            float out_y[8]{};
            float out_eb[8]{};
            if (in_bounds) {
                const float inv          = volta_inverse_scale(tile.scale);
                const std::int64_t gbase = std::int64_t(local_t) * p.rows + row;
                float g[8]{};
                float g_eb[8]{};
                if (__builtin_expect(!sparse_res, true)) {
                    const float4 v0 = __ldg(reinterpret_cast<const float4*>(values + gbase));
                    const float4 v1 = __ldg(reinterpret_cast<const float4*>(values + gbase + 4));
                    const float vv[8]{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        scale_proj_fast(vv[j], inv, wfg[j], err_scale, wlg_s[j], g[j], g_eb[j]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        g[j] = volta_finish_value(p, prepared, weights, values, row + j, token,
                                                  local_t);
                        const float raw_eb =
                            fmaf(err_scale, wlg_s[j], (2.0f * 5.9604645e-8f) * fabsf(g[j]));
                        g_eb[j] = volta_guard_proj_underflow(
                            g[j], values[gbase + j], wfg[j],
                            (err_scale > 0.0f && wlg_s[j] > 0.0f), raw_eb);
                    }
                }
                if constexpr (Paired) {
                    const std::int64_t ubase = std::int64_t(local_t) * p.rows + row + rows;
                    float u[8]{};
                    float u_eb[8]{};
                    if (__builtin_expect(!sparse_res, true)) {
                        const float4 u0 = __ldg(reinterpret_cast<const float4*>(values + ubase));
                        const float4 u1 =
                            __ldg(reinterpret_cast<const float4*>(values + ubase + 4));
                        const float uv[8]{u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            scale_proj_fast(uv[j], inv, wfu[j], err_scale, wlu_s[j], u[j], u_eb[j]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            u[j] = volta_finish_value(p, prepared, weights, values, row + j + rows,
                                                      token, local_t);
                            const float raw_eb =
                                fmaf(err_scale, wlu_s[j], (2.0f * 5.9604645e-8f) * fabsf(u[j]));
                            u_eb[j] = volta_guard_proj_underflow(
                                u[j], values[ubase + j], wfu[j],
                                (err_scale > 0.0f && wlu_s[j] > 0.0f), raw_eb);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        volta_swiglu_eval_err_fast(g[j], g_eb[j], u[j], u_eb[j], out_y[j],
                                                   out_eb[j]);
                    }
                } else if constexpr (std::is_same_v<Epilogue, LinearResidualAddEpilogue>) {
                    const auto* res_ptr = epilogue.residual.data +
                                          std::int64_t(token) * epilogue.residual.leading_dim +
                                          epilogue.residual.row_begin + row;
                    const uint4 cur = __ldg(reinterpret_cast<const uint4*>(res_ptr));
                    const float2 c0 = common::bf16x2_bits_to_float2(cur.x);
                    const float2 c1 = common::bf16x2_bits_to_float2(cur.y);
                    const float2 c2 = common::bf16x2_bits_to_float2(cur.z);
                    const float2 c3 = common::bf16x2_bits_to_float2(cur.w);
                    const float r[8]{c0.x, c0.y, c1.x, c1.y, c2.x, c2.y, c3.x, c3.y};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        out_y[j] = g[j] + r[j];
                        out_eb[j] =
                            g_eb[j] + (2.0f * 5.9604645e-8f) * (fabsf(g[j]) + fabsf(r[j]));
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        out_y[j]  = g[j];
                        out_eb[j] = g_eb[j];
                    }
                }
            }
            uint4 packed;
            bad_bits = volta_warp_vec8_bad_bits(in_bounds, out_y, out_eb, packed);
            if (in_bounds && __builtin_expect(bad_bits == 0u, true)) {
                if constexpr (!Paired &&
                              requires {
                                  output.resolve_segment(row, seg_base, seg_ld, seg_row,
                                                         seg_tok_off);
                              }) {
                    common::store_vec(
                        seg_base + std::int64_t(token + seg_tok_off) * seg_ld + seg_row, packed);
                } else {
                    common::store_vec(output.at(row, token), packed);
                }
            } else if (in_bounds) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((bad_bits & (1u << j)) == 0u) output.store(row + j, token, out_y[j]);
                }
            }
            bad_mask = __ballot_sync(0xffffffffu, in_bounds && bad_bits != 0u);
        } else {
            bad_bits = 0xffu;
            bad_mask = __ballot_sync(0xffffffffu, in_bounds);
        }

        if (__builtin_expect(bad_mask != 0u, false)) {
            while (bad_mask != 0u) {
                const int src_lane = __ffs(bad_mask) - 1;
                bad_mask &= bad_mask - 1u;
                const int src_row = __shfl_sync(0xffffffffu, row, src_lane);
                unsigned bits     = __shfl_sync(0xffffffffu, bad_bits, src_lane);
                while (bits != 0u) {
                    const int bi      = __ffs(bits) - 1;
                    bits &= bits - 1u;
                    const int fb_row  = src_row + bi;
                    const double ex_a = (!Paired && volta_epilogue_has_addend_v<Epilogue>)
                                            ? static_cast<double>(
                                                  volta_epilogue_addend(epilogue, fb_row, token))
                                            : 0.0;
                    if constexpr (Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                        const float sv = volta_fallback_swiglu_predecoded_f64(
                            p, weights, fb_row, fb_row + rows, token);
                        if ((threadIdx.x & 31) == 0) output.store(fb_row, token, sv);
                    } else if constexpr (Paired) {
                        const float gv =
                            volta_fallback_dot_predecoded_f64(p, weights, fb_row, token, 0.0);
                        const float uv = volta_fallback_dot_predecoded_f64(
                            p, weights, fb_row + rows, token, 0.0);
                        if ((threadIdx.x & 31) == 0)
                            epilogue.apply_pair(output, fb_row, token, gv, uv);
                    } else {
                        const float value =
                            volta_fallback_dot_predecoded_f64(p, weights, fb_row, token, ex_a);
                        if ((threadIdx.x & 31) == 0) {
                            if constexpr (volta_epilogue_has_addend_v<Epilogue>)
                                output.store(fb_row, token, value);
                            else
                                output.store(fb_row, token, epilogue.apply(fb_row, token, value));
                        }
                    }
                }
            }
        }
    }
}

template <bool Paired, class Operands, class Output, class Epilogue>
__global__ void volta_finish_gemm(Operands p, VoltaPreparedActivation prepared,
                                  const half* __restrict__ weights, const float* values,
                                  const float* __restrict__ weight_l2, int tok_offset,
                                  float k_err_coeff, Output output, Epilogue epilogue) {
    constexpr int Items = Paired ? 1 : 8;
    const int local_t   = blockIdx.y;
    const int token     = tok_offset + local_t;
    const int rows      = Paired ? p.rows / 2 : p.rows;
    const auto& tile    = prepared.tiles[token];
    if (tile.fallback) {
        for (int row = int(blockIdx.x) * (256 * Items) + threadIdx.x / 32;
             row < min(rows, int(blockIdx.x + 1) * (256 * Items)); row += 8) {
            const double ex_a = (!Paired && volta_epilogue_has_addend_v<Epilogue>)
                                    ? static_cast<double>(
                                          volta_epilogue_addend(epilogue, row, token))
                                    : 0.0;
            if constexpr (Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                const float sv =
                    volta_fallback_swiglu_predecoded_f64(p, weights, row, row + rows, token);
                if (threadIdx.x % 32 == 0) output.store(row, token, sv);
            } else if constexpr (Paired) {
                const float gv = volta_fallback_dot_predecoded_f64(p, weights, row, token, 0.0);
                const float uv =
                    volta_fallback_dot_predecoded_f64(p, weights, row + rows, token, 0.0);
                if (threadIdx.x % 32 == 0) epilogue.apply_pair(output, row, token, gv, uv);
            } else {
                const float value =
                    volta_fallback_dot_predecoded_f64(p, weights, row, token, ex_a);
                if (threadIdx.x % 32 == 0) {
                    if constexpr (volta_epilogue_has_addend_v<Epilogue>)
                        output.store(row, token, value);
                    else
                        output.store(row, token, epilogue.apply(row, token, value));
                }
            }
        }
        return;
    }
    const float inv          = volta_inverse_scale(tile.scale);
    const bool dense_res     = (tile.residuals.count == 0xffffffffu);
    const bool has_residuals = (!dense_res && tile.residuals.count != 0u);
    const float err_scale    = k_err_coeff * volta_tile_x_l2(tile) +
                               (dense_res ? tile.residuals.value[0] : 0.0f);
    const std::int64_t tbase = std::int64_t(local_t) * p.rows;
    for (int item = 0; item < Items; ++item) {
        const int row       = int(blockIdx.x) * (256 * Items) + threadIdx.x + item * 256;
        const bool in_range = row < rows;
        float value         = 0.f;
        float up            = 0.f;
        float final_y       = 0.f;
        float final_eb      = 0.f;
        if (in_range) {
            const float wf   = volta_weight_factor(p, row);
            const float rawv = values[tbase + row];
            if (has_residuals) {
                value = volta_finish_value(p, prepared, weights, values, row, token, local_t);
            } else {
                value = volta_apply_scales_safe(rawv, inv, wf);
            }
            const float wl_raw = __ldg(weight_l2 + row);
            const float wls    = sqrtf(wl_raw) * fabsf(wf);
            const float wls_g  = (wl_raw > 0.0f && wf != 0.0f && wls <= 0.0f)
                                     ? __uint_as_float(0x7f800000u)
                                     : wls;
            const float eb = volta_guard_proj_underflow(
                value, rawv, wf, (err_scale > 0.0f && wls_g > 0.0f),
                err_scale * wls_g + (2.0f * 5.9604645e-8f) * fabsf(value));
            if constexpr (Paired) {
                const float wfu   = volta_weight_factor(p, row + rows);
                const float rawvu = values[tbase + row + rows];
                if (has_residuals) {
                    up = volta_finish_value(p, prepared, weights, values, row + rows, token,
                                            local_t);
                } else {
                    up = volta_apply_scales_safe(rawvu, inv, wfu);
                }
                const float wlu_raw = __ldg(weight_l2 + row + rows);
                const float wlus    = sqrtf(wlu_raw) * fabsf(wfu);
                const float wlus_g  = (wlu_raw > 0.0f && wfu != 0.0f && wlus <= 0.0f)
                                          ? __uint_as_float(0x7f800000u)
                                          : wlus;
                const float ebu = volta_guard_proj_underflow(
                    up, rawvu, wfu, (err_scale > 0.0f && wlus_g > 0.0f),
                    err_scale * wlus_g + (2.0f * 5.9604645e-8f) * fabsf(up));
                volta_swiglu_eval_err(value, eb, up, ebu, final_y, final_eb);
            } else if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
                const float addend = volta_epilogue_addend(epilogue, row, token);
                final_y            = value + addend;
                final_eb = eb + (2.0f * 5.9604645e-8f) * (fabsf(value) + fabsf(addend));
            } else {
                final_y  = value;
                final_eb = eb;
            }
        }
        const bool bad    = volta_warp_needs_fb<32>(in_range, final_y, final_eb);
        unsigned bad_mask = __ballot_sync(0xffffffffu, in_range && bad);
        if (in_range && !bad) {
            if constexpr (Paired)
                epilogue.apply_pair(output, row, token, value, up);
            else if constexpr (volta_epilogue_has_addend_v<Epilogue>)
                output.store(row, token, final_y);
            else
                output.store(row, token, epilogue.apply(row, token, value));
        }
        if (__builtin_expect(bad_mask != 0u, false)) {
            while (bad_mask != 0u) {
                const int src_lane = __ffs(bad_mask) - 1;
                bad_mask &= bad_mask - 1u;
                const int fb_row  = __shfl_sync(0xffffffffu, row, src_lane);
                const double ex_a = (!Paired && volta_epilogue_has_addend_v<Epilogue>)
                                        ? static_cast<double>(
                                              volta_epilogue_addend(epilogue, fb_row, token))
                                        : 0.0;
                if constexpr (Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                    const float sv = volta_fallback_swiglu_predecoded_f64(
                        p, weights, fb_row, fb_row + rows, token);
                    if ((threadIdx.x & 31) == 0) output.store(fb_row, token, sv);
                } else if constexpr (Paired) {
                    const float gv =
                        volta_fallback_dot_predecoded_f64(p, weights, fb_row, token, 0.0);
                    const float uv =
                        volta_fallback_dot_predecoded_f64(p, weights, fb_row + rows, token, 0.0);
                    if ((threadIdx.x & 31) == 0) epilogue.apply_pair(output, fb_row, token, gv, uv);
                } else {
                    const float exact =
                        volta_fallback_dot_predecoded_f64(p, weights, fb_row, token, ex_a);
                    if ((threadIdx.x & 31) == 0) {
                        if constexpr (volta_epilogue_has_addend_v<Epilogue>)
                            output.store(fb_row, token, exact);
                        else
                            output.store(fb_row, token, epilogue.apply(fb_row, token, exact));
                    }
                }
            }
        }
    }
}

template <int TileN>
using VoltaGemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::RowMajor, cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm70,
    cutlass::gemm::GemmShape<128, TileN, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<8, 8, 4>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2>;

struct VoltaDeviceCublasSlot {
    std::mutex mu;
    cublasHandle_t handle = nullptr;
};

inline VoltaDeviceCublasSlot& volta_cublas_slot(int dev) {
    static VoltaDeviceCublasSlot slots[16];
    return slots[dev];
}

inline void volta_release_cublas_impl(int dev) {
    if (dev < 0 || dev >= 16) return;
    auto& slot = volta_cublas_slot(dev);
    std::lock_guard<std::mutex> lock(slot.mu);
    if (slot.handle) {
        int prev            = -1;
        const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
        if (!had_prev || prev != dev) {
            if (cudaSetDevice(dev) != cudaSuccess) return;
        }
        (void)cudaDeviceSynchronize();
        (void)cublasDestroy(slot.handle);
        slot.handle = nullptr;
        if (had_prev && prev != dev) (void)cudaSetDevice(prev);
    }
}

inline void volta_register_cublas_teardown_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        ::ninfer::register_device_teardown_callback(&volta_release_cublas_impl);
    });
}

inline bool volta_ensure_cublas_locked(VoltaDeviceCublasSlot& slot, cudaStream_t stream) {
    volta_register_cublas_teardown_once();
    if (!slot.handle) {
        if (cublasCreate(&slot.handle) != CUBLAS_STATUS_SUCCESS) {
            slot.handle = nullptr;
            return false;
        }
        (void)cublasSetMathMode(slot.handle, CUBLAS_TENSOR_OP_MATH);
    }
    if (cublasSetStream(slot.handle, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(slot.handle, nullptr, 0) != CUBLAS_STATUS_SUCCESS) {
        // Recover cleanly if a previous CUDA context on this device ordinal was reset.
        (void)cublasDestroy(slot.handle);
        slot.handle = nullptr;
        if (cublasCreate(&slot.handle) != CUBLAS_STATUS_SUCCESS) {
            slot.handle = nullptr;
            return false;
        }
        (void)cublasSetMathMode(slot.handle, CUBLAS_TENSOR_OP_MATH);
        if (cublasSetStream(slot.handle, stream) != CUBLAS_STATUS_SUCCESS ||
            cublasSetWorkspace(slot.handle, nullptr, 0) != CUBLAS_STATUS_SUCCESS) {
            (void)cublasDestroy(slot.handle);
            slot.handle = nullptr;
            return false;
        }
    }
    return true;
}

inline bool volta_cublas_prepare_impl(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    auto& slot = volta_cublas_slot(dev);
    std::lock_guard<std::mutex> lock(slot.mu);
    return volta_ensure_cublas_locked(slot, stream);
}

inline bool volta_cublas_gemm_tn_impl(const half* a, const half* b, void* c, cudaDataType_t c_type,
                                      int m, int n, int k, float alpha, cudaStream_t stream,
                                      int lda = -1, int ldb = -1, float beta = 0.0f) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
        return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    auto& slot = volta_cublas_slot(dev);
    std::lock_guard<std::mutex> lock(slot.mu);
    if (!volta_ensure_cublas_locked(slot, stream)) return false;

    const int lda_use = lda > 0 ? lda : k;
    const int ldb_use = ldb > 0 ? ldb : k;
    const cublasGemmAlgo_t algo =
        (c_type == CUDA_R_32F && lda_use == k && ldb_use == k && m == 12288 && n == 2048 &&
         k == 2048)
            ? CUBLAS_GEMM_ALGO13_TENSOR_OP
            : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    cublasStatus_t st = cublasGemmEx(slot.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a,
                                     CUDA_R_16F, lda_use, b, CUDA_R_16F, ldb_use, &beta, c, c_type,
                                     m, CUBLAS_COMPUTE_32F, algo);
    if (st != CUBLAS_STATUS_SUCCESS && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
        st = cublasGemmEx(slot.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F,
                          lda_use, b, CUDA_R_16F, ldb_use, &beta, c, c_type, m, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Volta cuBLAS GEMM failed: status " +
                                 std::to_string(static_cast<int>(st)));
    return true;
}

inline bool run_volta_cublas_f32(const half* weight, const half* acts, float* out_f32, int rows,
                                 int tokens, int k, cudaStream_t stream, int lda = -1,
                                 int ldb = -1, float beta = 0.0f) {
    return volta_cublas_gemm_tn_impl(weight, acts, out_f32, CUDA_R_32F, rows, tokens, k, 1.0f,
                                     stream, lda, ldb, beta);
}

template <bool Paired, class Operands, class Output, class Epilogue>
void launch_volta_prepared_gemm_predecoded(Operands p, Output output, Epilogue epilogue,
                                           VoltaPreparedActivation prepared, const half* weight,
                                           const float* weight_l2, float* values,
                                           cudaStream_t stream) {
    launch_volta_prepare_activation(p.x, p.k, p.tokens, prepared, stream);

    const int rows = Paired ? p.rows / 2 : p.rows;
    bool aligned8  = (rows & 7) == 0 && (p.rows & 7) == 0;
    if constexpr (requires { output.aligned8(); }) {
        aligned8 = aligned8 && output.aligned8();
    }
    if constexpr (!Paired && std::is_same_v<Epilogue, LinearResidualAddEpilogue>) {
        aligned8 = aligned8 && (epilogue.residual.leading_dim & 7) == 0 &&
                   (epilogue.residual.row_begin & 7) == 0;
    }
    constexpr bool can_vec8 =
        (std::is_same_v<Output, LinearBf16Output> &&
         ((Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) ||
          (!Paired && (std::is_same_v<Epilogue, LinearResidualAddEpilogue> ||
                       std::is_same_v<Epilogue, LinearIdentityEpilogue>)))) ||
        (!Paired && std::is_same_v<Epilogue, LinearIdentityEpilogue> &&
         requires { output.aligned8(); });

    const auto run_gemm_slice = [&](const half* w_ptr, const half* x_ptr, float* dst, int cur_m,
                                    int kc, int ld, float beta) {
        if (!run_volta_cublas_f32(w_ptr, x_ptr, dst, p.rows, cur_m, kc, stream, ld, ld, beta)) {
            const auto run_cutlass = [&]<int TileN>() {
                using Kernel = VoltaGemm<TileN>;
                typename Kernel::Arguments args{{cur_m, p.rows, kc},
                                                {reinterpret_cast<cutlass::half_t*>(
                                                     const_cast<half*>(x_ptr)),
                                                 ld},
                                                {reinterpret_cast<const cutlass::half_t*>(w_ptr),
                                                 ld},
                                                {dst, p.rows},
                                                {dst, p.rows},
                                                {1.f, beta},
                                                1};
                Kernel gemm;
                if (gemm(args, nullptr, stream) != cutlass::Status::kSuccess)
                    throw std::runtime_error("Volta CUTLASS GEMM launch failed");
            };
            if (p.rows >= 12288 || cur_m < 1024)
                run_cutlass.template operator()<128>();
            else
                run_cutlass.template operator()<256>();
        }
    };

    const auto finish_slice = [&](const float* vals, int tok_offset, int cur_m,
                                  float k_err_coeff) {
        if constexpr (can_vec8) {
            if (aligned8) {
                const int tok_step =
                    (rows <= 2048 && cur_m <= 256) ? 1 : ((cur_m >= 64 && rows > 2048) ? 4 : 2);
                const dim3 grid(static_cast<unsigned>((rows / 8 + 255) / 256),
                                static_cast<unsigned>((cur_m + tok_step - 1) / tok_step));
                volta_finish_gemm_vec8<Paired><<<grid, 256, 0, stream>>>(
                    p, prepared, weight, vals, weight_l2, tok_offset, cur_m, tok_step, k_err_coeff,
                    output, epilogue);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        constexpr int Items = Paired ? 1 : 8;
        volta_finish_gemm<Paired>
            <<<dim3((rows + 256 * Items - 1) / (256 * Items), cur_m), 256, 0, stream>>>(
                p, prepared, weight, vals, weight_l2, tok_offset, k_err_coeff, output, epilogue);
        CUDA_CHECK(cudaGetLastError());
    };

    // For K >= 256 (aligned), run a single-launch 2-level Volta HMMA.884 GEMM:
    // - Long-K narrow projections (n <= 2048 && k >= 4096, e.g. GDN out_proj 2048x4096 and QSA
    //   o_proj 2048x5120) use Fp64OuterSteps=4 (k=16 -> 32*6.02e-8 = 1.9264e-6, REG:168 3 CTAs/SM)
    //   to eliminate outer FP32 RN accumulation slack and prevent finish fallback spikes.
    // - All other aligned shapes use FlushTiles=1 (BK=32, 8 HMMA steps -> (64 + ceil(K/32))*6.02e-8).
    if (p.k >= 256 && (p.k & 7) == 0 && (p.rows & 3) == 0) {
        if (p.rows <= 2048 && p.k >= 4096 && p.k <= 16384) {
            launch_volta_2level_fp64_outer_k16_gemm_f32(prepared.values, weight, values, p.tokens,
                                                        p.rows, p.k, stream);
            finish_slice(values, 0, p.tokens,
                         static_cast<float>(volta_2level_fp64_outer_k16_err_coeff()));
            return;
        }
        launch_volta_2level_gemm_f32(prepared.values, weight, values, p.tokens, p.rows, p.k,
                                     stream);
        finish_slice(values, 0, p.tokens,
                     static_cast<float>(volta_2level_flush1_err_coeff(p.k)));
        return;
    }

    if (p.k >= 512) {
        const int k_chunk = 256;
        const int s_cnt   = (p.k + k_chunk - 1) / k_chunk;
        const float k_err_coeff =
            static_cast<float>(volta_hmma_chain_err_coeff((k_chunk + 3) / 4, s_cnt, 2));
        for (int s = 0; s < s_cnt; ++s) {
            const int k0 = s * k_chunk;
            const int kc = std::min(k_chunk, p.k - k0);
            run_gemm_slice(weight + k0, prepared.values + k0, values, p.tokens, kc, p.k,
                           s == 0 ? 0.0f : 1.0f);
        }
        finish_slice(values, 0, p.tokens, k_err_coeff);
        return;
    }

    run_gemm_slice(weight, prepared.values, values, p.tokens, p.k, p.k, 0.0f);
    const float k_err_coeff =
        static_cast<float>(volta_hmma_chain_err_coeff((p.k + 3) / 4, 2, 2));
    finish_slice(values, 0, p.tokens, k_err_coeff);
}

} // namespace ninfer::ops::detail
