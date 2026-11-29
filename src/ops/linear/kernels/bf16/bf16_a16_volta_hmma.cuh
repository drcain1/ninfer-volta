#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/bf16/bf16_operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

namespace v100_bf16_hmma {

__device__ __forceinline__ float inverse_pow2(float scale) {
    return __uint_as_float((254u - (__float_as_uint(scale) >> 23)) << 23);
}

__device__ __forceinline__ float activation_scale(const __nv_bfloat16* x, int count,
                                                  unsigned (&extrema)[8], bool& exact) {
    unsigned largest = 0u, smallest = 0x7fffu;
    for (int i = int(threadIdx.x) * 8; i < count; i += 128 * 8) {
        const uint4 packed = __ldg(reinterpret_cast<const uint4*>(x + i));
        const unsigned words[4]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
            largest  = max(largest, max(lo, hi));
            smallest = min(smallest, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
        }
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        largest  = max(largest, __shfl_down_sync(0xffffffffu, largest, delta));
        smallest = min(smallest, __shfl_down_sync(0xffffffffu, smallest, delta));
    }
    if ((threadIdx.x & 31) == 0) {
        extrema[threadIdx.x >> 5]       = largest;
        extrema[4 + (threadIdx.x >> 5)] = smallest;
    }
    __syncthreads();
    largest  = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    smallest = min(min(extrema[4], extrema[5]), min(extrema[6], extrema[7]));
    if (largest == 0u) {
        exact = true;
        return 1.0f;
    }
    const int exponent = min(120, max(-120, 15 - (int(largest >> 7) - 127)));
    exact = largest < 0x7f80u && smallest >= 128u && int(smallest >> 7) + exponent >= 110;
    return __uint_as_float(unsigned(exponent + 127) << 23);
}

struct ActivationResiduals {
    static constexpr unsigned kCapacity = 64;
    unsigned count, nonfinite;
    int index[kCapacity];
    float value[kCapacity];
};

__device__ __forceinline__ bool activation_residuals(const __nv_bfloat16* x, int count, float scale,
                                                     ActivationResiduals& residuals, bool exact) {
    if (threadIdx.x == 0) {
        residuals.count     = 0u;
        residuals.nonfinite = 0u;
    }
    __syncthreads();
    if (exact) return false;
    const float inverse = inverse_pow2(scale);
    for (int i = int(threadIdx.x); i < count; i += 128) {
        const float original = __bfloat162float(x[i]);
        if (!isfinite(original)) {
            atomicOr(&residuals.nonfinite, 1u);
        } else {
            const float represented = __half2float(__float2half_rn(original * scale)) * inverse;
            const float correction  = original - represented;
            if (correction != 0.0f) {
                const unsigned slot = atomicAdd(&residuals.count, 1u);
                if (slot < ActivationResiduals::kCapacity) {
                    residuals.index[slot] = i;
                    residuals.value[slot] = correction;
                }
            }
        }
    }
    __syncthreads();
    const bool fallback =
        residuals.nonfinite != 0u || residuals.count > ActivationResiduals::kCapacity;
    if (!fallback && threadIdx.x == 0) {
        for (unsigned i = 1; i < residuals.count; ++i) {
            const int idx   = residuals.index[i];
            const float val = residuals.value[i];
            unsigned j      = i;
            while (j && residuals.index[j - 1] > idx) {
                residuals.index[j] = residuals.index[j - 1];
                residuals.value[j] = residuals.value[j - 1];
                --j;
            }
            residuals.index[j] = idx;
            residuals.value[j] = val;
        }
    }
    __syncthreads();
    return fallback;
}

template <bool Paired>
__device__ __forceinline__ int qpn_row(int block_row, int local, int rows) {
    if constexpr (Paired)
        return block_row * 16 + (local & 15) + ((local >> 4) * (rows / 2));
    else
        return block_row * 32 + local;
}

__device__ __forceinline__ half2 bf16x2_to_half2(unsigned bits) {
    const float2 f = common::bf16x2_bits_to_float2(bits);
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ half2 bf16x2_scaled_to_half2(unsigned bits, float scale) {
    const float2 f = common::bf16x2_bits_to_float2(bits);
    return __floats2half2_rn(f.x * scale, f.y * scale);
}

__device__ __forceinline__ float dot_bf16_row_fp32(const __nv_bfloat16* x_row,
                                                   const __nv_bfloat16* w_row, int k) {
    float sum = 0.0f;
    int i     = 0;
    for (; i + 7 < k; i += 8) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + i));
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + i));
        const unsigned a[4]{xv.x, xv.y, xv.z, xv.w};
        const unsigned b[4]{wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = common::bf16x2_bits_to_float2(a[j]);
            const float2 bf = common::bf16x2_bits_to_float2(b[j]);
            sum             = fmaf(af.x, bf.x, sum);
            sum             = fmaf(af.y, bf.y, sum);
        }
    }
    for (; i < k; ++i) sum = fmaf(__bfloat162float(x_row[i]), __bfloat162float(w_row[i]), sum);
    return sum;
}

// ---------- Small-T (T = 2..16) 4-warp Split-K Volta HMMA.884 Kernel ----------

template <int Tiles, bool Paired, class Output, class Epilogue>
__global__ __launch_bounds__(128, Tiles == 1 ? 4 : 2) void bf16_volta_qpn_kernel(
    Bf16A16Operands p, Output output, Epilogue epilogue) {
    constexpr int TileCols = Tiles * 8;
    __shared__ float partial[4][TileCols * 32];
    __shared__ unsigned maxima[8];
    __shared__ ActivationResiduals residuals;
    __shared__ unsigned bad_row_mask;

    const int tid    = int(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int token0 = int(blockIdx.y) * TileCols;
    const int tokens = min(TileCols, p.tokens - token0);
    const auto* x    = p.x + std::int64_t(token0) * p.k;

    if (tid == 0) bad_row_mask = 0u;
    bool exact = false;
    const float act_scale = activation_scale(x, tokens * p.k, maxima, exact);
    const bool fallback =
        (p.k & 15) != 0 || activation_residuals(x, tokens * p.k, act_scale, residuals, exact);

    if (fallback) {
        for (int e = tid; e < tokens * 32; e += 128) {
            const int row = qpn_row<Paired>(int(blockIdx.x), e & 31, p.rows);
            float value   = 0.0f;
            if (row < p.rows) {
                value = dot_bf16_row_fp32(x + std::int64_t(e >> 5) * p.k,
                                          p.weight + std::int64_t(row) * p.k, p.k);
            }
            partial[0][e] = value;
        }
    } else {
        const int local_row  = qp * 8 + r;
        const int weight_row = qpn_row<Paired>(int(blockIdx.x), local_row, p.rows);
        const int safe_row   = min(weight_row, p.rows - 1);

        float c[Tiles][8]{};
        const int groups = p.k / 16;
        const int begin  = warp * (groups / 4);
        const int end    = warp == 3 ? groups : begin + (groups / 4);
        const auto* w_v  = reinterpret_cast<const uint4*>(p.weight + std::int64_t(safe_row) * p.k);
        const auto* x_v  = reinterpret_cast<const uint4*>(x);
        const int x_step = p.k / 8;

        unsigned w_max = 0u, w_min = 0x7fffu;
#pragma unroll 4
        for (int g = begin; g < end; ++g) {
            const uint4 w0 = __ldg(w_v + g * 2);
            const uint4 w1 = __ldg(w_v + g * 2 + 1);
            const unsigned ww[8]{w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            half2 b[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned lo = ww[j] & 0x7fffu, hi = (ww[j] >> 16) & 0x7fffu;
                w_max = max(w_max, max(lo, hi));
                w_min = min(w_min, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
                b[j]  = bf16x2_to_half2(ww[j]);
            }
            const auto* bv = reinterpret_cast<const unsigned*>(b);

#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok = t * 8 + r;
                uint4 x0{}, x1{};
                if (tok < tokens) {
                    const auto* src = x_v + std::int64_t(tok) * x_step + g * 2;
                    x0              = __ldg(src);
                    x1              = __ldg(src + 1);
                }
                const unsigned xw[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                half2 a[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) a[j] = bf16x2_scaled_to_half2(xw[j], act_scale);
                const auto* av = reinterpret_cast<const unsigned*>(a);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    volta_qpn_mma(c[t], av[j], av[j + 1], bv[j], bv[j + 1]);
                }
            }
        }

        const bool w_bad =
            (w_max >= 0x4780u) || (w_max != 0u && w_max < 0x3a80u) ||
            (act_scale < 0x1p-8f && w_min < 0x3380u && w_min != 0x7fffu);
        if (w_bad) atomicOr(&bad_row_mask, 1u << local_row);

#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                partial[warp][(t * 8 + tok_idx) * 32 + qp * 8 + col_idx] = c[t][i];
            }
        }
        __syncthreads();

        const float inv_scale = inverse_pow2(act_scale);
        const unsigned bad    = bad_row_mask;
        for (int e = tid; e < tokens * 32; e += 128) {
            const int local = e & 31;
            const int tok   = e >> 5;
            const int row   = qpn_row<Paired>(int(blockIdx.x), local, p.rows);
            if (row >= p.rows) {
                partial[0][e] = 0.0f;
            } else if (__builtin_expect((bad & (1u << local)) != 0u, false)) {
                partial[0][e] = dot_bf16_row_fp32(x + std::int64_t(tok) * p.k,
                                                  p.weight + std::int64_t(row) * p.k, p.k);
            } else {
                float val = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) val += partial[w][e];
                val *= inv_scale;
                if (__builtin_expect(residuals.count != 0u, false)) {
                    const int tok_begin = tok * p.k;
                    const auto* w_row   = p.weight + std::int64_t(row) * p.k;
                    for (unsigned ri = 0; ri < residuals.count; ++ri) {
                        const int k = residuals.index[ri] - tok_begin;
                        if (k >= 0 && k < p.k)
                            val = fmaf(residuals.value[ri], __bfloat162float(w_row[k]), val);
                    }
                }
                partial[0][e] = val;
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < tokens * 32; e += 128) {
        const int local = e & 31;
        const int token = token0 + (e >> 5);
        const int row   = qpn_row<Paired>(int(blockIdx.x), local, p.rows);
        if (row < p.rows) {
            if constexpr (Paired) {
                if (local < 16) {
                    epilogue.apply_pair(output, row, token, partial[0][e], partial[0][e + 16]);
                }
            } else {
                output.store(row, token, epilogue.apply(row, token, partial[0][e]));
            }
        }
    }
}

// ---------- Prefill (T >= 17) 2D Shared-Memory Volta HMMA.884 GEMM ----------
// Supported shapes:
//   (BM=64,  BN=32, BK=32): 128 threads (2x2 warps), each warp computes 32x16 (1x2 HMMA tiles)
//   (BM=128, BN=64, BK=32): 256 threads (2x4 warps), each warp computes 64x16 (2x2 HMMA tiles)
// Both shapes have EVERY thread load exactly 2 uint4s of W and 1 uint4 of X per BK=32 step,
// enabling register prefetching overlapped with Tensor Core HMMA.884 execution.

template <int BM, int BN, int BK, bool Paired, class Output, class Epilogue>
__global__ __launch_bounds__((BM == 128 ? 256 : 128), BM == 128 ? 2 : 4)
void bf16_volta_gemm_kernel(Bf16A16Operands p, Output output, Epilogue epilogue) {
    static_assert(BK == 32);
    static_assert((BM == 64 && BN == 32) || (BM == 128 && BN == 64));
    constexpr int kThreads    = BM == 128 ? 256 : 128;
    constexpr int kWarpTilesM = BM == 128 ? 2 : 1; // each tile = 32 rows
    constexpr int kWarpTilesN = 2;                 // each tile = 8 tokens -> 16 tokens/warp
    constexpr int kStride     = BK + 8;            // 40 halves = 80 bytes (16B aligned)
    constexpr int kStageElems = (BM + BN) * kStride;
    constexpr int kSmemBytes  = Paired
                                    ? (kStageElems * int(sizeof(half)) > BM * BN * int(sizeof(float))
                                           ? kStageElems * int(sizeof(half))
                                           : BM * BN * int(sizeof(float)))
                                    : kStageElems * int(sizeof(half));

    __shared__ __align__(16) unsigned char shared_raw[kSmemBytes];
    half* w_s = reinterpret_cast<half*>(shared_raw);
    half* x_s = w_s + BM * kStride;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    const int m0     = int(blockIdx.x) * BM;
    const int m0_h   = int(blockIdx.x) * (BM / 2);
    const int token0 = int(blockIdx.y) * BN;
    const int tokens = min(BN, p.tokens - token0);
    const int half_n = p.rows / 2;

    const auto map_weight_row = [&](int local_r) -> int {
        if constexpr (Paired) {
            return local_r < (BM / 2) ? (m0_h + local_r) : (m0_h + (local_r - BM / 2) + half_n);
        } else {
            return m0 + local_r;
        }
    };

    // Exact per-thread loader coordinates: 2 uint4s of W, 1 uint4 of X.
    const int w_row0 = tid / 4;
    const int w_k0   = (tid & 3) * 8;
    const int w_row1 = (tid + kThreads) / 4;
    const int w_k1   = ((tid + kThreads) & 3) * 8;
    const int x_tok  = tid / 4;
    const int x_k    = (tid & 3) * 8;

    const int g_w_row0 = map_weight_row(w_row0);
    const int g_w_row1 = map_weight_row(w_row1);
    const bool w_ok0   = Paired ? ((w_row0 < BM / 2 ? m0_h + w_row0 : m0_h + w_row0 - BM / 2) < half_n)
                                : (g_w_row0 < p.rows);
    const bool w_ok1   = Paired ? ((w_row1 < BM / 2 ? m0_h + w_row1 : m0_h + w_row1 - BM / 2) < half_n)
                                : (g_w_row1 < p.rows);
    const bool x_ok    = x_tok < tokens;

    const auto* w_ptr0 = w_ok0 ? (p.weight + std::int64_t(g_w_row0) * p.k) : nullptr;
    const auto* w_ptr1 = w_ok1 ? (p.weight + std::int64_t(g_w_row1) * p.k) : nullptr;
    const auto* x_ptr  = x_ok ? (p.x + std::int64_t(token0 + x_tok) * p.k) : nullptr;

    const int k_tiles = (p.k + BK - 1) / BK;
    unsigned bad_flag = 0u;
    unsigned max_w_u = 0u, max_x_u = 0u;

    const auto load_w = [&](const __nv_bfloat16* base, int k_off) -> uint4 {
        if (!base || k_off >= p.k) return uint4{0u, 0u, 0u, 0u};
        return __ldg(reinterpret_cast<const uint4*>(base + k_off));
    };
    const auto load_x = [&](const __nv_bfloat16* base, int k_off) -> uint4 {
        if (!base || k_off >= p.k) return uint4{0u, 0u, 0u, 0u};
        return __ldg(reinterpret_cast<const uint4*>(base + k_off));
    };

    const auto conv_store = [&](half* dst, uint4 raw, unsigned& max_u) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
            const unsigned mx = max(lo, hi);
            max_u             = max(max_u, mx);
            if (mx >= 0x4780u) bad_flag = 1u;
            h[j] = bf16x2_to_half2(words[j]);
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    };

    // Prefetch first K-tile into registers.
    uint4 rw0 = load_w(w_ptr0, w_k0);
    uint4 rw1 = load_w(w_ptr1, w_k1);
    uint4 rx0 = load_x(x_ptr, x_k);

    float c[kWarpTilesM][kWarpTilesN][8]{};

    for (int kt = 0; kt < k_tiles; ++kt) {
        conv_store(w_s + w_row0 * kStride + w_k0, rw0, max_w_u);
        conv_store(w_s + w_row1 * kStride + w_k1, rw1, max_w_u);
        conv_store(x_s + x_tok * kStride + x_k, rx0, max_x_u);
        __syncthreads();

        // Prefetch next K-tile while Tensor Cores execute on SMEM.
        if (kt + 1 < k_tiles) {
            const int next_k = (kt + 1) * BK;
            rw0              = load_w(w_ptr0, next_k + w_k0);
            rw1              = load_w(w_ptr1, next_k + w_k1);
            rx0              = load_x(x_ptr, next_k + x_k);
        }

#pragma unroll
        for (int k8 = 0; k8 < BK; k8 += 8) {
            uint4 bv[kWarpTilesM];
            uint4 av[kWarpTilesN];
#pragma unroll
            for (int mi = 0; mi < kWarpTilesM; ++mi) {
                const int wr = warp_m * (kWarpTilesM * 32) + mi * 32 + qp * 8 + r;
                bv[mi]       = *reinterpret_cast<const uint4*>(w_s + wr * kStride + k8);
            }
#pragma unroll
            for (int ni = 0; ni < kWarpTilesN; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                av[ni]       = *reinterpret_cast<const uint4*>(x_s + xr * kStride + k8);
            }
#pragma unroll
            for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kWarpTilesN; ++ni) {
                    volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                    volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                }
            }
        }
        __syncthreads();
    }

    // Check if the entire tile's weights or activations are tiny (underflow risk) or overflowed.
    const bool any_overflow = __syncthreads_or(bad_flag != 0u) != 0;
    const bool w_has_normal = __syncthreads_or(max_w_u >= 0x3a80u) != 0;
    const bool w_has_nz     = __syncthreads_or(max_w_u != 0u) != 0;
    const bool x_has_normal = __syncthreads_or(max_x_u >= 0x3a80u) != 0;
    const bool x_has_nz     = __syncthreads_or(max_x_u != 0u) != 0;
    const bool use_fp32     = any_overflow || (w_has_nz && !w_has_normal) || (x_has_nz && !x_has_normal);

    if (__builtin_expect(use_fp32, false)) {
        if constexpr (Paired) {
            for (int e = tid; e < tokens * (BM / 2); e += kThreads) {
                const int tok = e / (BM / 2);
                const int rl  = e % (BM / 2);
                const int row = m0_h + rl;
                if (row < half_n) {
                    const auto* xp = p.x + std::int64_t(token0 + tok) * p.k;
                    const float g  = dot_bf16_row_fp32(xp, p.weight + std::int64_t(row) * p.k, p.k);
                    const float u  = dot_bf16_row_fp32(
                        xp, p.weight + std::int64_t(row + half_n) * p.k, p.k);
                    epilogue.apply_pair(output, row, token0 + tok, g, u);
                }
            }
        } else {
            for (int e = tid; e < tokens * BM; e += kThreads) {
                const int tok = e / BM;
                const int rl  = e % BM;
                const int row = m0 + rl;
                if (row < p.rows) {
                    const float v = dot_bf16_row_fp32(p.x + std::int64_t(token0 + tok) * p.k,
                                                      p.weight + std::int64_t(row) * p.k, p.k);
                    output.store(row, token0 + tok, epilogue.apply(row, token0 + tok, v));
                }
            }
        }
        return;
    }

    if constexpr (Paired) {
        auto* out_s = reinterpret_cast<float*>(shared_raw);
#pragma unroll
        for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < kWarpTilesN; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * (kWarpTilesM * 32) + mi * 32 + qp * 8 + col_idx;
                    out_s[local_t * BM + local_r] = c[mi][ni][i];
                }
            }
        }
        __syncthreads();
        for (int e = tid; e < tokens * (BM / 2); e += kThreads) {
            const int tok = e / (BM / 2);
            const int rl  = e % (BM / 2);
            const int row = m0_h + rl;
            if (row < half_n) {
                const float g = out_s[tok * BM + rl];
                const float u = out_s[tok * BM + rl + BM / 2];
                epilogue.apply_pair(output, row, token0 + tok, g, u);
            }
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < kWarpTilesN; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * (kWarpTilesM * 32) + mi * 32 + qp * 8 + col_idx;
                    const int row     = m0 + local_r;
                    if (local_t < tokens && row < p.rows) {
                        const int tok = token0 + local_t;
                        output.store(row, tok, epilogue.apply(row, tok, c[mi][ni][i]));
                    }
                }
            }
        }
    }
}

} // namespace v100_bf16_hmma

template <bool Paired = false, class Output, class Epilogue>
void launch_bf16_volta_hmma(const Bf16A16Operands& p, Output output, Epilogue epilogue,
                            cudaStream_t stream) {
    if (p.k % 8 != 0) throw std::invalid_argument("BF16 Volta HMMA requires K divisible by 8");
    if (p.tokens <= 8) {
        const dim3 grid((p.rows + 31) / 32, (p.tokens + 7) / 8);
        v100_bf16_hmma::bf16_volta_qpn_kernel<1, Paired>
            <<<grid, 128, 0, stream>>>(p, output, epilogue);
    } else if (p.tokens <= 16) {
        const dim3 grid((p.rows + 31) / 32, (p.tokens + 15) / 16);
        v100_bf16_hmma::bf16_volta_qpn_kernel<2, Paired>
            <<<grid, 128, 0, stream>>>(p, output, epilogue);
    } else if (p.tokens <= 64 || p.rows < 128) {
        const dim3 grid((p.rows + 63) / 64, (p.tokens + 31) / 32);
        v100_bf16_hmma::bf16_volta_gemm_kernel<64, 32, 32, Paired>
            <<<grid, 128, 0, stream>>>(p, output, epilogue);
    } else {
        const dim3 grid((p.rows + 127) / 128, (p.tokens + 63) / 64);
        v100_bf16_hmma::bf16_volta_gemm_kernel<128, 64, 32, Paired>
            <<<grid, 256, 0, stream>>>(p, output, epilogue);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
