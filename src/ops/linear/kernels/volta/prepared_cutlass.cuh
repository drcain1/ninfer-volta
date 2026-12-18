#pragma once
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/kernels/volta/prepared_activation.cuh"
#include "ops/linear/swiglu/paired_output.cuh"
#include "cutlass/gemm/device/gemm.h"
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
            if ((threadIdx.x & 31) == 0) {
                if (__builtin_expect(!isfinite(sq), false))
                    weight_l2[row] = sq;
                else
                    atomicAdd(weight_l2 + row, sq);
            }
        } else {
            if (__builtin_expect(!isfinite(sq), false))
                weight_l2[row] = sq;
            else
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
            if (__builtin_expect(!isfinite(sum8), false))
                weight_l2[r_out] = sum8;
            else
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

template <class Operands>
void launch_volta_decode_weight(Operands p, half* weight, float* weight_l2, cudaStream_t stream) {
    if (weight_l2)
        CUDA_CHECK(cudaMemsetAsync(weight_l2, 0, std::size_t(p.rows) * sizeof(float), stream));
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
                                                    const float* values, int row, int token) {
    const auto& tile = prepared.tiles[token];
    double value     = static_cast<double>(values[std::int64_t(token) * p.rows + row]) *
                   static_cast<double>(volta_inverse_scale(tile.scale));
    value = volta_correct_f64(p, row, 0, value, tile.residuals);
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

// Vectorized 8-row x {1,2}-token FP32-output finisher for all aligned V100 projections,
// residual additions, and paired SwiGLU outputs (zero FP16 output quantization loss).
template <bool Paired, class Operands, class Output, class Epilogue>
__global__ __launch_bounds__(128, Paired ? 2 : 4) void volta_finish_gemm_vec8(
    Operands p, VoltaPreparedActivation prepared, const half* __restrict__ weights,
    const float* __restrict__ values, const float* __restrict__ weight_l2, int tok_step,
    Output output, Epilogue epilogue) {
    const int rows       = Paired ? p.rows / 2 : p.rows;
    const int row        = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 8;
    const int t0         = int(blockIdx.y) * tok_step;
    const bool in_bounds = row < rows;

    float4 wf0_lo{}, wf0_hi{}, wf1_lo{}, wf1_hi{};
    float4 wl0_lo{}, wl0_hi{}, wl1_lo{}, wl1_hi{};
    if (in_bounds) {
        volta_weight_factor8(p, row, wf0_lo, wf0_hi);
        wl0_lo = __ldg(reinterpret_cast<const float4*>(weight_l2 + row));
        wl0_hi = __ldg(reinterpret_cast<const float4*>(weight_l2 + row + 4));
        if constexpr (Paired) {
            volta_weight_factor8(p, row + rows, wf1_lo, wf1_hi);
            wl1_lo = __ldg(reinterpret_cast<const float4*>(weight_l2 + row + rows));
            wl1_hi = __ldg(reinterpret_cast<const float4*>(weight_l2 + row + rows + 4));
        }
    }

    __nv_bfloat16* seg_base = nullptr;
    std::int64_t seg_ld     = 0;
    int seg_row             = 0;
    int seg_tok_off         = 0;
    if constexpr (requires { output.resolve_segment(row, seg_base, seg_ld, seg_row, seg_tok_off); }) {
        if (in_bounds) output.resolve_segment(row, seg_base, seg_ld, seg_row, seg_tok_off);
    }

    // Proven Higham Theorem 3.1 + Cauchy-Schwarz bound for any K/4-step Volta HMMA.884 order:
    // every partial sum satisfies |c_t| <= max(P, Q) = (L + |dot|) / 2 where L <= ||x||_2*||w||_2,
    // so |fl(dot) - dot| <= ((K/8) + 2) * u * (||x||_2 * ||w_row||_2 * |wf| + |dot|).
    const float k_err_coeff = static_cast<float>((p.k >> 3) + 2) * 6.02e-8f;

#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        if (dt >= tok_step) break;
        const int token = t0 + dt;
        if (token >= p.tokens) break;
        const auto& tile = prepared.tiles[token];
        if (__builtin_expect(tile.fallback, false)) {
            const int row_begin = int(blockIdx.x) * 1024;
            const int row_end   = min(rows, row_begin + 1024);
            for (int r = row_begin + int(threadIdx.x) / 32; r < row_end; r += 4) {
                const float value = volta_fallback_dot_predecoded_f64(p, weights, r, token);
                if constexpr (Paired) {
                    const float up = volta_fallback_dot_predecoded_f64(p, weights, r + rows, token);
                    if ((threadIdx.x & 31) == 0) epilogue.apply_pair(output, r, token, value, up);
                } else if ((threadIdx.x & 31) == 0) {
                    output.store(r, token, epilogue.apply(r, token, value));
                }
            }
            continue;
        }
        const float err_scale = k_err_coeff * volta_tile_x_l2(tile);
        unsigned bad_bits     = 0u;
        if (__builtin_expect(tile.residuals.count != 0, false)) {
            const float wfg[8]{wf0_lo.x, wf0_lo.y, wf0_lo.z, wf0_lo.w,
                               wf0_hi.x, wf0_hi.y, wf0_hi.z, wf0_hi.w};
            const float wlg[8]{wl0_lo.x, wl0_lo.y, wl0_lo.z, wl0_lo.w,
                               wl0_hi.x, wl0_hi.y, wl0_hi.z, wl0_hi.w};
            const float wfu[8]{wf1_lo.x, wf1_lo.y, wf1_lo.z, wf1_lo.w,
                               wf1_hi.x, wf1_hi.y, wf1_hi.z, wf1_hi.w};
            const float wlu[8]{wl1_lo.x, wl1_lo.y, wl1_lo.z, wl1_lo.w,
                               wl1_hi.x, wl1_hi.y, wl1_hi.z, wl1_hi.w};
            if (in_bounds) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float value = volta_finish_value(p, prepared, values, row + j, token);
                    const float eb =
                        err_scale * (sqrtf(wlg[j]) * fabsf(wfg[j])) + k_err_coeff * fabsf(value);
                    bool bad = !isfinite(value) || !isfinite(eb) ||
                               (value == 0.0f && eb > 0.0f) ||
                               (eb > 0.003f * fmaxf(fabsf(value), 1.0f));
                    if constexpr (Paired) {
                        const float up =
                            volta_finish_value(p, prepared, values, row + j + rows, token);
                        const float ebu =
                            err_scale * (sqrtf(wlu[j]) * fabsf(wfu[j])) + k_err_coeff * fabsf(up);
                        bad |= !isfinite(up) || !isfinite(ebu) ||
                               (up == 0.0f && ebu > 0.0f) ||
                               (ebu > 0.003f * fmaxf(fabsf(up), 1.0f));
                        if (bad)
                            bad_bits |= (1u << j);
                        else
                            epilogue.apply_pair(output, row + j, token, value, up);
                    } else {
                        if (bad)
                            bad_bits |= (1u << j);
                        else
                            output.store(row + j, token, epilogue.apply(row + j, token, value));
                    }
                }
            }
        } else {
            const float inv = volta_inverse_scale(tile.scale);
            float g[8]{};
            float u[8]{};
            if (in_bounds) {
                const std::int64_t base = std::int64_t(token) * p.rows + row;
                const float4 v0         = __ldg(reinterpret_cast<const float4*>(values + base));
                const float4 v1         = __ldg(reinterpret_cast<const float4*>(values + base + 4));
                const float vv[8]{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                const float wfg[8]{wf0_lo.x, wf0_lo.y, wf0_lo.z, wf0_lo.w,
                                   wf0_hi.x, wf0_hi.y, wf0_hi.z, wf0_hi.w};
                const float wlg[8]{wl0_lo.x, wl0_lo.y, wl0_lo.z, wl0_lo.w,
                                   wl0_hi.x, wl0_hi.y, wl0_hi.z, wl0_hi.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    g[j] = volta_apply_scales_safe(vv[j], inv, wfg[j]);
                    const float eb =
                        err_scale * (sqrtf(wlg[j]) * fabsf(wfg[j])) + k_err_coeff * fabsf(g[j]);
                    if (!isfinite(g[j]) || !isfinite(eb) || (g[j] == 0.0f && eb > 0.0f) ||
                        (eb > 0.003f * fmaxf(fabsf(g[j]), 1.0f)))
                        bad_bits |= (1u << j);
                }
                if constexpr (Paired) {
                    const float4 u0 = __ldg(reinterpret_cast<const float4*>(values + base + rows));
                    const float4 u1 =
                        __ldg(reinterpret_cast<const float4*>(values + base + rows + 4));
                    const float uv[8]{u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                    const float wfu[8]{wf1_lo.x, wf1_lo.y, wf1_lo.z, wf1_lo.w,
                                       wf1_hi.x, wf1_hi.y, wf1_hi.z, wf1_hi.w};
                    const float wlu[8]{wl1_lo.x, wl1_lo.y, wl1_lo.z, wl1_lo.w,
                                       wl1_hi.x, wl1_hi.y, wl1_hi.z, wl1_hi.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        u[j] = volta_apply_scales_safe(uv[j], inv, wfu[j]);
                        const float eb =
                            err_scale * (sqrtf(wlu[j]) * fabsf(wfu[j])) + k_err_coeff * fabsf(u[j]);
                        if (!isfinite(u[j]) || !isfinite(eb) || (u[j] == 0.0f && eb > 0.0f) ||
                            (eb > 0.003f * fmaxf(fabsf(u[j]), 1.0f)))
                            bad_bits |= (1u << j);
                    }
                }
            }

            if (in_bounds && __builtin_expect(bad_bits == 0u, true)) {
                uint4 packed;
                auto* out_h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
                if constexpr (Paired) {
                    const auto fast_silu = [](float v) -> float {
                        if (__builtin_expect(v > -87.0f && v < 88.0f, true)) {
                            return __fdividef(v, 1.0f + __expf(-v));
                        }
                        return common::silu(v);
                    };
                    out_h2[0] = common::bf16x2_rn(fast_silu(g[0]) * u[0], fast_silu(g[1]) * u[1]);
                    out_h2[1] = common::bf16x2_rn(fast_silu(g[2]) * u[2], fast_silu(g[3]) * u[3]);
                    out_h2[2] = common::bf16x2_rn(fast_silu(g[4]) * u[4], fast_silu(g[5]) * u[5]);
                    out_h2[3] = common::bf16x2_rn(fast_silu(g[6]) * u[6], fast_silu(g[7]) * u[7]);
                    common::store_vec(output.at(row, token), packed);
                } else if constexpr (std::is_same_v<Epilogue, LinearResidualAddEpilogue>) {
                    const auto* res_ptr = epilogue.residual.data +
                                          std::int64_t(token) * epilogue.residual.leading_dim +
                                          epilogue.residual.row_begin + row;
                    const uint4 cur = __ldg(reinterpret_cast<const uint4*>(res_ptr));
                    const float2 c0 = common::bf16x2_bits_to_float2(cur.x);
                    const float2 c1 = common::bf16x2_bits_to_float2(cur.y);
                    const float2 c2 = common::bf16x2_bits_to_float2(cur.z);
                    const float2 c3 = common::bf16x2_bits_to_float2(cur.w);
                    out_h2[0]       = common::bf16x2_rn(g[0] + c0.x, g[1] + c0.y);
                    out_h2[1]       = common::bf16x2_rn(g[2] + c1.x, g[3] + c1.y);
                    out_h2[2]       = common::bf16x2_rn(g[4] + c2.x, g[5] + c2.y);
                    out_h2[3]       = common::bf16x2_rn(g[6] + c3.x, g[7] + c3.y);
                    common::store_vec(output.at(row, token), packed);
                } else {
                    out_h2[0] = common::bf16x2_rn(g[0], g[1]);
                    out_h2[1] = common::bf16x2_rn(g[2], g[3]);
                    out_h2[2] = common::bf16x2_rn(g[4], g[5]);
                    out_h2[3] = common::bf16x2_rn(g[6], g[7]);
                    if constexpr (requires {
                                      output.resolve_segment(row, seg_base, seg_ld, seg_row,
                                                             seg_tok_off);
                                  }) {
                        common::store_vec(
                            seg_base + std::int64_t(token + seg_tok_off) * seg_ld + seg_row,
                            packed);
                    } else {
                        common::store_vec(output.at(row, token), packed);
                    }
                }
            } else if (in_bounds) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((bad_bits & (1u << j)) == 0u) {
                        if constexpr (Paired)
                            epilogue.apply_pair(output, row + j, token, g[j], u[j]);
                        else
                            output.store(row + j, token, epilogue.apply(row + j, token, g[j]));
                    }
                }
            }
        }
        unsigned bad_mask = __ballot_sync(0xffffffffu, in_bounds && bad_bits != 0u);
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
                    const float value = volta_fallback_dot_predecoded_f64(p, weights, fb_row, token);
                    if constexpr (Paired) {
                        const float up =
                            volta_fallback_dot_predecoded_f64(p, weights, fb_row + rows, token);
                        if ((threadIdx.x & 31) == 0)
                            epilogue.apply_pair(output, fb_row, token, value, up);
                    } else if ((threadIdx.x & 31) == 0) {
                        output.store(fb_row, token, epilogue.apply(fb_row, token, value));
                    }
                }
            }
        }
    }
}

template <bool Paired, class Operands, class Output, class Epilogue>
__global__ void volta_finish_gemm(Operands p, VoltaPreparedActivation prepared,
                                  const half* __restrict__ weights, const float* values,
                                  const float* __restrict__ weight_l2, Output output,
                                  Epilogue epilogue) {
    constexpr int Items     = Paired ? 1 : 8;
    const float k_err_coeff = static_cast<float>((p.k >> 3) + 2) * 6.02e-8f;
    const int token         = blockIdx.y;
    const int rows          = Paired ? p.rows / 2 : p.rows;
    const auto& tile        = prepared.tiles[token];
    if (tile.fallback) {
        for (int row = int(blockIdx.x) * (256 * Items) + threadIdx.x / 32;
             row < min(rows, int(blockIdx.x + 1) * (256 * Items)); row += 8) {
            const float value = volta_fallback_dot_predecoded_f64(p, weights, row, token);
            if constexpr (Paired) {
                const float up = volta_fallback_dot_predecoded_f64(p, weights, row + rows, token);
                if (threadIdx.x % 32 == 0) epilogue.apply_pair(output, row, token, value, up);
            } else if (threadIdx.x % 32 == 0)
                output.store(row, token, epilogue.apply(row, token, value));
        }
        return;
    }
    const float inv          = volta_inverse_scale(tile.scale);
    const bool has_residuals = tile.residuals.count != 0;
    const float err_scale    = k_err_coeff * volta_tile_x_l2(tile);
    const std::int64_t tbase = std::int64_t(token) * p.rows;
    for (int item = 0; item < Items; ++item) {
        const int row       = int(blockIdx.x) * (256 * Items) + threadIdx.x + item * 256;
        const bool in_range = row < rows;
        float value         = 0.f;
        float up            = 0.f;
        bool bad            = false;
        if (in_range) {
            const float wf = volta_weight_factor(p, row);
            if (has_residuals) {
                value = volta_finish_value(p, prepared, values, row, token);
            } else {
                value = volta_apply_scales_safe(values[tbase + row], inv, wf);
            }
            const float eb =
                err_scale * (sqrtf(__ldg(weight_l2 + row)) * fabsf(wf)) + k_err_coeff * fabsf(value);
            bad = !isfinite(value) || !isfinite(eb) || (value == 0.0f && eb > 0.0f) ||
                  (eb > 0.003f * fmaxf(fabsf(value), 1.0f));
            if constexpr (Paired) {
                const float wfu = volta_weight_factor(p, row + rows);
                if (has_residuals) {
                    up = volta_finish_value(p, prepared, values, row + rows, token);
                } else {
                    up = volta_apply_scales_safe(values[tbase + row + rows], inv, wfu);
                }
                const float ebu = err_scale * (sqrtf(__ldg(weight_l2 + row + rows)) * fabsf(wfu)) +
                                  k_err_coeff * fabsf(up);
                bad |= !isfinite(up) || !isfinite(ebu) || (up == 0.0f && ebu > 0.0f) ||
                       (ebu > 0.003f * fmaxf(fabsf(up), 1.0f));
            }
        }
        unsigned bad_mask = __ballot_sync(0xffffffffu, in_range && bad);
        if (in_range && !bad) {
            if constexpr (Paired)
                epilogue.apply_pair(output, row, token, value, up);
            else
                output.store(row, token, epilogue.apply(row, token, value));
        }
        if (__builtin_expect(bad_mask != 0u, false)) {
            while (bad_mask != 0u) {
                const int src_lane = __ffs(bad_mask) - 1;
                bad_mask &= bad_mask - 1u;
                const int fb_row  = __shfl_sync(0xffffffffu, row, src_lane);
                const float exact = volta_fallback_dot_predecoded_f64(p, weights, fb_row, token);
                if constexpr (Paired) {
                    const float exact_up =
                        volta_fallback_dot_predecoded_f64(p, weights, fb_row + rows, token);
                    if ((threadIdx.x & 31) == 0)
                        epilogue.apply_pair(output, fb_row, token, exact, exact_up);
                } else if ((threadIdx.x & 31) == 0) {
                    output.store(fb_row, token, epilogue.apply(fb_row, token, exact));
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
                                      int m, int n, int k, float alpha, cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)
        return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;

    auto& slot = volta_cublas_slot(dev);
    std::lock_guard<std::mutex> lock(slot.mu);
    if (!volta_ensure_cublas_locked(slot, stream)) return false;

    const float zero  = 0.0f;
    const cublasGemmAlgo_t algo =
        (c_type == CUDA_R_32F && m == 12288 && n == 2048 && k == 2048)
            ? CUBLAS_GEMM_ALGO13_TENSOR_OP
            : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    cublasStatus_t st = cublasGemmEx(slot.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a,
                                     CUDA_R_16F, k, b, CUDA_R_16F, k, &zero, c, c_type, m,
                                     CUBLAS_COMPUTE_32F, algo);
    if (st != CUBLAS_STATUS_SUCCESS && algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP) {
        st = cublasGemmEx(slot.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F, k,
                          b, CUDA_R_16F, k, &zero, c, c_type, m, CUBLAS_COMPUTE_32F,
                          CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Volta cuBLAS GEMM failed: status " +
                                 std::to_string(static_cast<int>(st)));
    return true;
}

inline bool run_volta_cublas_f32(const half* weight, const half* acts, float* out_f32, int rows,
                                 int tokens, int k, cudaStream_t stream) {
    return volta_cublas_gemm_tn_impl(weight, acts, out_f32, CUDA_R_32F, rows, tokens, k, 1.0f,
                                     stream);
}

template <bool Paired, class Operands, class Output, class Epilogue>
void launch_volta_prepared_gemm_predecoded(Operands p, Output output, Epilogue epilogue,
                                           VoltaPreparedActivation prepared, const half* weight,
                                           const float* weight_l2, float* values,
                                           cudaStream_t stream) {
    launch_volta_prepare_activation(p.x, p.k, p.tokens, prepared, stream);
    if (!run_volta_cublas_f32(weight, prepared.values, values, p.rows, p.tokens, p.k, stream)) {
        const auto run_cutlass = [&]<int TileN>() {
            using Kernel = VoltaGemm<TileN>;
            typename Kernel::Arguments args{
                {p.tokens, p.rows, p.k},
                {reinterpret_cast<cutlass::half_t*>(prepared.values), p.k},
                {reinterpret_cast<const cutlass::half_t*>(weight), p.k},
                {values, p.rows},
                {values, p.rows},
                {1.f, 0.f},
                1};
            Kernel gemm;
            if (gemm(args, nullptr, stream) != cutlass::Status::kSuccess)
                throw std::runtime_error("Volta CUTLASS GEMM launch failed");
        };
        if (p.rows >= 12288 || p.tokens < 1024)
            run_cutlass.template operator()<128>();
        else
            run_cutlass.template operator()<256>();
    }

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

    if constexpr (can_vec8) {
        if (aligned8) {
            const int tok_step = (rows <= 2048 && p.tokens <= 256) ? 1 : 2;
            const dim3 grid(static_cast<unsigned>((rows / 8 + 127) / 128),
                            static_cast<unsigned>((p.tokens + tok_step - 1) / tok_step));
            volta_finish_gemm_vec8<Paired><<<grid, 128, 0, stream>>>(
                p, prepared, weight, values, weight_l2, tok_step, output, epilogue);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    constexpr int Items = Paired ? 1 : 8;
    volta_finish_gemm<Paired>
        <<<dim3((rows + 256 * Items - 1) / (256 * Items), p.tokens), 256, 0, stream>>>(
            p, prepared, weight, values, weight_l2, output, epilogue);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
