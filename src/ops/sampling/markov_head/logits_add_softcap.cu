#include "launch.h"

#include "core/platform.h"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/numeric/convert.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::markov {
namespace {

using Bf16 = __nv_bfloat16;

constexpr int kWarps   = 4;
constexpr int kThreads = 32 * kWarps;
constexpr int kRows    = 16 * kWarps;
static_assert(kRows == kLogitTile);

struct Problem {
    const Bf16* latent;
    const Bf16* weights;
    const Bf16* bias;
    const Bf16* base;
    const int* live;
    Bf16* out;
    int rank, batch, vocab, domain;
    float softcap;
    LogitTileResult* partials = nullptr;

    __device__ __host__ int tiles() const { return 1 + (domain - 1) / kRows; }
};

struct LogitPartial {
    float maximum, mass;
    int id;
};

__device__ __forceinline__ float softcap(float x, float cap) {
    return cap * tanhf(__fdiv_rn(x, cap));
}

__device__ __forceinline__ Bf16 finish(float dot, Bf16 bias, Bf16 base, float cap) {
    const auto delta = __float2bfloat16_rn(dot + __bfloat162float(bias));
    const auto sum   = __float2bfloat16_rn(__bfloat162float(base) + __bfloat162float(delta));
    return __float2bfloat16_rn(softcap(__bfloat162float(sum), cap));
}

#if !NINFER_TARGET_V100
__device__ __forceinline__ unsigned finish_pair(float lo, float hi, unsigned bias, unsigned base,
                                                float cap) {
    const auto delta = __floats2bfloat162_rn(lo + __uint_as_float(bias << 16),
                                             hi + __uint_as_float(bias & 0xffff0000U));
    const __nv_bfloat162_raw base_pair{static_cast<unsigned short>(base),
                                       static_cast<unsigned short>(base >> 16)};
    // BF16 addition has the same rounding boundary as FP32 addition followed by BF16 conversion.
    const auto sum = __bfloat1622float2(__hadd2(delta, __nv_bfloat162(base_pair)));
    const __nv_bfloat162_raw result =
        __floats2bfloat162_rn(softcap(sum.x, cap), softcap(sum.y, cap));
    return unsigned(result.x) | (unsigned(result.y) << 16);
}

__device__ __forceinline__ void store(const Problem& p, float4 dot, int b, int v, bool enabled) {
    const auto index = std::int64_t(b) * p.vocab + v;
    if (p.domain - v >= 4 && (index & 3) == 0) {
        uint2 result{};
        if (enabled) {
            const auto bias = common::load_vec<uint2>(p.bias + v);
            const auto base = common::load_vec<uint2>(p.base + index);
            result.x        = finish_pair(dot.x, dot.y, bias.x, base.x, p.softcap);
            result.y        = finish_pair(dot.z, dot.w, bias.y, base.y, p.softcap);
        }
        common::store_vec(p.out + index, result);
    } else {
        const float values[]{dot.x, dot.y, dot.z, dot.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (v + i < p.vocab) {
                Bf16 value = __float2bfloat16_rn(0.0f);
                if (enabled && v + i < p.domain)
                    value = finish(values[i], p.bias[v + i], p.base[index + i], p.softcap);
                p.out[index + i] = value;
            }
        }
    }
}

__device__ __forceinline__ LogitPartial reduce_quad(const Problem& p, float4 dot, int b, int v,
                                                    bool enabled) {
    const float absent = -CUDART_INF_F;
    float values[]{absent, absent, absent, absent};
    const auto index = std::int64_t(b) * p.vocab + v;
    if (enabled && p.domain - v >= 4 && (index & 3) == 0) {
        const auto bias = common::load_vec<uint2>(p.bias + v);
        const auto base = common::load_vec<uint2>(p.base + index);
        const auto a    = finish_pair(dot.x, dot.y, bias.x, base.x, p.softcap);
        const auto z    = finish_pair(dot.z, dot.w, bias.y, base.y, p.softcap);
        values[0]       = __uint_as_float(a << 16);
        values[1]       = __uint_as_float(a & 0xffff0000U);
        values[2]       = __uint_as_float(z << 16);
        values[3]       = __uint_as_float(z & 0xffff0000U);
    } else if (enabled) {
        const float dots[]{dot.x, dot.y, dot.z, dot.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (v + i < p.domain)
                values[i] =
                    __bfloat162float(finish(dots[i], p.bias[v + i], p.base[index + i], p.softcap));
    }
    float maximum = fmaxf(fmaxf(values[0], values[1]), fmaxf(values[2], values[3]));
    maximum       = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 8));
    maximum       = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 16));
    float mass    = 0.0f;
    int id        = INT_MAX;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (values[i] == absent) continue;
        mass += __expf(values[i] - maximum);
        if (values[i] == maximum) id = min(id, v + i);
    }
    mass += __shfl_xor_sync(0xffffffff, mass, 8);
    mass += __shfl_xor_sync(0xffffffff, mass, 16);
    id = min(id, __shfl_xor_sync(0xffffffff, id, 8));
    id = min(id, __shfl_xor_sync(0xffffffff, id, 16));
    return {maximum, mass, id};
}
#endif

__device__ __forceinline__ void merge(LogitPartial& a, LogitPartial b) {
    if (b.mass == 0.0f) return;
    if (a.maximum < b.maximum) {
        a = {b.maximum, fmaf(a.mass, __expf(a.maximum - b.maximum), b.mass), b.id};
    } else {
        a.mass = fmaf(b.mass, __expf(b.maximum - a.maximum), a.mass);
        if (a.maximum == b.maximum) a.id = min(a.id, b.id);
    }
}

#if NINFER_TARGET_V100

constexpr unsigned kFp16OverflowBf16  = 0x4780u;
constexpr unsigned kFp16NormalMinBf16 = 0x3880u;

__device__ __forceinline__ half2 bf16x2_to_half2(unsigned bits) {
    const float2 f = common::bf16x2_bits_to_float2(bits);
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ unsigned warp_max_u_width8(unsigned v) {
    v = max(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = max(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = max(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float dot_bf16_row_fp32(const Bf16* x_row, const Bf16* w_row, int rank) {
    float sum      = 0.0f;
    const auto* x4 = reinterpret_cast<const uint4*>(x_row);
    const auto* w4 = reinterpret_cast<const uint4*>(w_row);
    const int n8   = rank / 8;
    for (int i = 0; i < n8; ++i) {
        const uint4 xv = __ldg(x4 + i);
        const uint4 wv = __ldcs(w4 + i);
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
    return sum;
}

// Native V100 batch==1 GEMV: 8 consecutive lanes/row issuing coalesced 128B __ldcs loads.
// Zero weight SMEM staging; latent pre-converted to FP32 in SMEM when rank <= 1024.
template <bool Masked, bool Reduce>
__global__ __launch_bounds__(kThreads, 4) void v100_logits_gemv(const __grid_constant__ Problem p) {
    __shared__ __align__(16) float lat_f[1024];
    __shared__ float tile_vals[kRows];

    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int v0   = int(blockIdx.x) * kRows;

    if constexpr (Masked) {
        if (p.live[0] == 0) {
            if constexpr (!Reduce) {
                for (int i = tid; i < kRows; i += kThreads) {
                    if (v0 + i < p.vocab) p.out[v0 + i] = __float2bfloat16_rn(0.0f);
                }
            }
            return;
        }
    }
    if (v0 >= p.domain) {
        if constexpr (!Reduce) {
            for (int i = tid; i < kRows; i += kThreads) {
                if (v0 + i < p.vocab) p.out[v0 + i] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const int rank      = p.rank;
    const bool use_smem = rank <= 1024;
    if (use_smem) {
        for (int i = tid * 8; i < rank; i += kThreads * 8) {
            const uint4 lv  = __ldg(reinterpret_cast<const uint4*>(p.latent + i));
            const float2 f0 = common::bf16x2_bits_to_float2(lv.x);
            const float2 f1 = common::bf16x2_bits_to_float2(lv.y);
            const float2 f2 = common::bf16x2_bits_to_float2(lv.z);
            const float2 f3 = common::bf16x2_bits_to_float2(lv.w);
            *reinterpret_cast<float4*>(lat_f + i)     = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(lat_f + i + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
    }

    const int group = tid >> 3; // 0..15 (16 rows per pass x 4 passes = 64 rows)
    const int lane8 = tid & 7;  // 0..7  (8 lanes = 128B coalesced __ldcs per step)

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r = pass * 16 + group;
        const int v = v0 + r;
        float sum   = 0.0f;
        if (v < p.domain) {
            const Bf16* w_row = p.weights + std::int64_t(v) * rank;
            if (use_smem) {
                for (int k = lane8 * 8; k < rank; k += 64) {
                    const uint4 wv  = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
                    const float4 x0 = *reinterpret_cast<const float4*>(lat_f + k);
                    const float4 x1 = *reinterpret_cast<const float4*>(lat_f + k + 4);
                    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                    sum             = fmaf(x0.x, w0.x, sum);
                    sum             = fmaf(x0.y, w0.y, sum);
                    sum             = fmaf(x0.z, w1.x, sum);
                    sum             = fmaf(x0.w, w1.y, sum);
                    sum             = fmaf(x1.x, w2.x, sum);
                    sum             = fmaf(x1.y, w2.y, sum);
                    sum             = fmaf(x1.z, w3.x, sum);
                    sum             = fmaf(x1.w, w3.y, sum);
                }
            } else {
                for (int k = lane8 * 8; k < rank; k += 64) {
                    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(p.latent + k));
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
            }
        }
        sum = common::warp_reduce_sum<8>(sum);
        if (lane8 == 0) {
            if constexpr (Reduce) {
                tile_vals[r] = v < p.domain
                                   ? __bfloat162float(finish(sum, p.bias[v], p.base[v], p.softcap))
                                   : -CUDART_INF_F;
            } else if (v < p.vocab) {
                p.out[v] = v < p.domain ? finish(sum, p.bias[v], p.base[v], p.softcap)
                                        : __float2bfloat16_rn(0.0f);
            }
        }
    }

    if constexpr (Reduce) {
        __syncthreads();
        if (tid < 32) {
            const float val0    = tile_vals[lane];
            const float val1    = tile_vals[lane + 32];
            const float maximum = warp_max_f32(fmaxf(val0, val1));
            float mass          = 0.0f;
            int id              = INT_MAX;
            if (val0 != -CUDART_INF_F) {
                mass += __expf(val0 - maximum);
                if (val0 == maximum) id = min(id, v0 + lane);
            }
            if (val1 != -CUDART_INF_F) {
                mass += __expf(val1 - maximum);
                if (val1 == maximum) id = min(id, v0 + lane + 32);
            }
            mass = common::warp_reduce_sum(mass);
            id   = common::masked_warp_min(0xffffffffu, id);
            if (lane == 0) {
                const auto packed =
                    __float_as_uint(maximum) | static_cast<unsigned>(id - v0);
                p.partials[blockIdx.x] = {packed, mass};
            }
        }
    }
}

// Native V100 batch>=2 Volta HMMA.884 kernel:
// 4 warps = 2 row-halves (32+32=64 rows) x 2 K-splits (32+32=64 K), zero weight SMEM staging.
template <int Tiles, bool Masked, bool Reduce>
__global__ __launch_bounds__(kThreads, 4) void v100_logits_hmma(const __grid_constant__ Problem p) {
    constexpr int Columns  = Tiles * 8;
    constexpr int kChunkK  = 64;
    constexpr int kXStride = kChunkK + 8; // 72 halves = 144 bytes (16B aligned)

    __shared__ __align__(16) half act_s[Columns * kXStride];
    __shared__ float partial[2][Columns * kRows];
    __shared__ unsigned row_w_max[kRows];
    __shared__ unsigned live_mask_s;

    const int tid    = int(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 0: rows 0..31, 1: rows 32..63
    const int warp_k = warp >> 1; // 0: K+0..31, 1: K+32..63
    const int v0     = int(blockIdx.x) * kRows;
    const int rank   = p.rank;

    const int local_row = warp_m * 32 + qp * 8 + r;
    const int safe_v    = min(v0 + local_row, p.domain - 1);
    const Bf16* w_base  = p.weights + std::int64_t(safe_v) * rank;

    const auto load_w8 = [&](int k_off) -> uint4 {
        return k_off < rank ? __ldcs(reinterpret_cast<const uint4*>(w_base + k_off))
                            : uint4{0u, 0u, 0u, 0u};
    };

    for (std::int64_t start = std::int64_t(blockIdx.y) * Columns; start < p.batch;
         start += std::int64_t(gridDim.y) * Columns) {
        const int b0    = int(start);
        const int count = min(Columns, p.batch - b0);
        unsigned mask   = (1u << count) - 1u;
        if constexpr (Masked) {
            if (warp == 0) {
                const unsigned m = __ballot_sync(0xffffffffu, lane < count && p.live[b0 + lane]);
                if (lane == 0) live_mask_s = m;
            }
            __syncthreads();
            mask = live_mask_s;
        }

        if (mask == 0u || v0 >= p.domain) {
            if constexpr (!Reduce) {
                for (int i = tid; i < kRows * count; i += kThreads) {
                    const int v = v0 + (i & (kRows - 1));
                    if (v < p.vocab)
                        p.out[std::int64_t(b0 + (i >> 6)) * p.vocab + v] =
                            __float2bfloat16_rn(0.0f);
                }
            }
        } else {
            if (tid < kRows) row_w_max[tid] = 0u;
            float c[Tiles][8]{};
            unsigned bad_flag  = 0u;
            unsigned w_max     = 0u;
            unsigned b_max_reg = 0u;

            for (int k0 = 0; k0 < rank; k0 += kChunkK) {
                // Issue weight loads first so HBM latency overlaps latent staging.
                const int wk   = k0 + warp_k * 32;
                const uint4 w0 = load_w8(wk);
                const uint4 w1 = load_w8(wk + 8);
                const uint4 w2 = load_w8(wk + 16);
                const uint4 w3 = load_w8(wk + 24);

                // Stage Columns x 64 latent BF16 -> FP16 (Columns * 8 uint4s <= 128 threads).
                if (tid < Columns * 8) {
                    const int b  = tid >> 3;
                    const int kk = (tid & 7) * 8;
                    uint4 raw{0u, 0u, 0u, 0u};
                    const bool active_b = (mask & (1u << b)) != 0u;
                    if (active_b && k0 + kk < rank) {
                        raw = __ldg(reinterpret_cast<const uint4*>(
                            p.latent + std::int64_t(b0 + b) * rank + k0 + kk));
                    }
                    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
                    __align__(16) half2 h[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned lo = words[j] & 0x7fffu;
                        const unsigned hi = (words[j] >> 16) & 0x7fffu;
                        const unsigned mx = max(lo, hi);
                        if (active_b) {
                            b_max_reg = max(b_max_reg, mx);
                            if (mx >= kFp16OverflowBf16) bad_flag = 1u;
                        }
                        h[j] = bf16x2_to_half2(words[j]);
                    }
                    *reinterpret_cast<uint4*>(act_s + b * kXStride + kk) =
                        *reinterpret_cast<const uint4*>(h);
                }
                __syncthreads();

                const auto run_k16 = [&](uint4 wa, uint4 wb, int x_off) {
                    const unsigned ww[8]{wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                    half2 bv_h[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const unsigned lo = ww[j] & 0x7fffu;
                        const unsigned hi = (ww[j] >> 16) & 0x7fffu;
                        const unsigned mx = max(lo, hi);
                        w_max             = max(w_max, mx);
                        if (mx >= kFp16OverflowBf16) bad_flag = 1u;
                        bv_h[j] = bf16x2_to_half2(ww[j]);
                    }
                    const auto* bv = reinterpret_cast<const unsigned*>(bv_h);
#pragma unroll
                    for (int t = 0; t < Tiles; ++t) {
                        const int tok    = t * 8 + r;
                        const half* xsrc = act_s + tok * kXStride + x_off;
                        const uint4 a0   = *reinterpret_cast<const uint4*>(xsrc);
                        const uint4 a1   = *reinterpret_cast<const uint4*>(xsrc + 8);
                        detail::volta_qpn_mma(c[t], a0.x, a0.y, bv[0], bv[1]);
                        detail::volta_qpn_mma(c[t], a0.z, a0.w, bv[2], bv[3]);
                        detail::volta_qpn_mma(c[t], a1.x, a1.y, bv[4], bv[5]);
                        detail::volta_qpn_mma(c[t], a1.z, a1.w, bv[6], bv[7]);
                    }
                };

                run_k16(w0, w1, warp_k * 32);
                run_k16(w2, w3, warp_k * 32 + 16);
                if (k0 + kChunkK < rank) __syncthreads();
            }

            if (w_max != 0u) atomicMax(&row_w_max[local_row], w_max);
            const unsigned b_mx = warp_max_u_width8(b_max_reg);
            if (tid < Columns * 8) {
                const int b = tid >> 3;
                if ((mask & (1u << b)) && b_mx != 0u && b_mx < kFp16NormalMinBf16) bad_flag = 1u;
            }

#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    partial[warp_k][(t * 8 + tok_idx) * kRows + warp_m * 32 + qp * 8 + col_idx] =
                        c[t][i];
                }
            }

            const bool any_bad = __syncthreads_or(bad_flag != 0u) != 0;

            if constexpr (!Reduce) {
                for (int e = tid; e < count * kRows; e += kThreads) {
                    const int row_l = e & (kRows - 1);
                    const int b     = e >> 6;
                    const int v     = v0 + row_l;
                    if (v < p.vocab) {
                        const auto idx = std::int64_t(b0 + b) * p.vocab + v;
                        if ((mask & (1u << b)) && v < p.domain) {
                            const unsigned wm = row_w_max[row_l];
                            const bool use_fb = any_bad || (wm != 0u && wm < kFp16NormalMinBf16);
                            const float dot =
                                __builtin_expect(use_fb, false)
                                    ? dot_bf16_row_fp32(p.latent + std::int64_t(b0 + b) * rank,
                                                        p.weights + std::int64_t(v) * rank, rank)
                                    : (partial[0][e] + partial[1][e]);
                            p.out[idx] = finish(dot, p.bias[v], p.base[idx], p.softcap);
                        } else {
                            p.out[idx] = __float2bfloat16_rn(0.0f);
                        }
                    }
                }
            } else {
                for (int e = tid; e < count * kRows; e += kThreads) {
                    const int row_l = e & (kRows - 1);
                    const int b     = e >> 6;
                    const int v     = v0 + row_l;
                    if ((mask & (1u << b)) && v < p.domain) {
                        const unsigned wm = row_w_max[row_l];
                        const bool use_fb = any_bad || (wm != 0u && wm < kFp16NormalMinBf16);
                        const float dot =
                            __builtin_expect(use_fb, false)
                                ? dot_bf16_row_fp32(p.latent + std::int64_t(b0 + b) * rank,
                                                    p.weights + std::int64_t(v) * rank, rank)
                                : (partial[0][e] + partial[1][e]);
                        const auto idx = std::int64_t(b0 + b) * p.vocab + v;
                        partial[0][e] =
                            __bfloat162float(finish(dot, p.bias[v], p.base[idx], p.softcap));
                    } else {
                        partial[0][e] = -CUDART_INF_F;
                    }
                }
                __syncthreads();

                for (int b = warp; b < count; b += kWarps) {
                    if (!(mask & (1u << b))) continue;
                    const float val0    = partial[0][b * kRows + lane];
                    const float val1    = partial[0][b * kRows + lane + 32];
                    const float maximum = warp_max_f32(fmaxf(val0, val1));
                    float mass          = 0.0f;
                    int id              = INT_MAX;
                    if (val0 != -CUDART_INF_F) {
                        mass += __expf(val0 - maximum);
                        if (val0 == maximum) id = min(id, v0 + lane);
                    }
                    if (val1 != -CUDART_INF_F) {
                        mass += __expf(val1 - maximum);
                        if (val1 == maximum) id = min(id, v0 + lane + 32);
                    }
                    mass = common::warp_reduce_sum(mass);
                    id   = common::masked_warp_min(0xffffffffu, id);
                    if (lane == 0) {
                        const auto packed =
                            __float_as_uint(maximum) | static_cast<unsigned>(id - v0);
                        p.partials[std::int64_t(b0 + b) * p.tiles() + blockIdx.x] = {packed, mass};
                    }
                }
            }
        }
        if (start + std::int64_t(gridDim.y) * Columns < p.batch) __syncthreads();
    }
}

template <bool Reduce>
void launch(Problem p, cudaStream_t stream) {
    const unsigned grid_x = unsigned(Reduce ? p.tiles() : 1 + (p.vocab - 1) / kRows);
    if (p.batch == 1) {
        if (p.live)
            v100_logits_gemv<true, Reduce><<<grid_x, kThreads, 0, stream>>>(p);
        else
            v100_logits_gemv<false, Reduce><<<grid_x, kThreads, 0, stream>>>(p);
    } else if (p.batch <= 8) {
        const dim3 grid(grid_x, 1u);
        if (p.live)
            v100_logits_hmma<1, true, Reduce><<<grid, kThreads, 0, stream>>>(p);
        else
            v100_logits_hmma<1, false, Reduce><<<grid, kThreads, 0, stream>>>(p);
    } else {
        const dim3 grid(grid_x, unsigned(std::min(65535, 1 + (p.batch - 1) / 16)));
        if (p.live)
            v100_logits_hmma<2, true, Reduce><<<grid, kThreads, 0, stream>>>(p);
        else
            v100_logits_hmma<2, false, Reduce><<<grid, kThreads, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

#else

template <int Columns, int KTile, int FixedRank, bool Masked, bool Resident, bool Reduce>
__global__ void logits(const __grid_constant__ Problem p) {
    constexpr int kMmas    = Columns / 8;
    constexpr int kVectors = KTile / 8;
    __shared__ __align__(16) char storage[(kRows + Columns) * KTile * sizeof(Bf16)];
    __shared__ std::uint64_t live_mask;
    auto* tile        = reinterpret_cast<Bf16*>(storage);
    auto* activations = tile + kRows * KTile;
    static_assert(!Reduce || kWarps * sizeof(LogitPartial) <= KTile * sizeof(Bf16));
    // The epilogue can reuse the activation tile after the last MMA.
    auto* partials = reinterpret_cast<LogitPartial*>(activations);

    const int rank = FixedRank ? FixedRank : p.rank;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int v0        = blockIdx.x * kRows;
    const bool interior = p.domain - v0 >= kRows;
    const int a_row = warp * 16 + (lane & 15), a_col = (lane >> 4) * 8;
    const int b_row = lane & 7, b_col = (lane & 8) != 0 ? 8 : 0;
    const unsigned a_base = common::smem_addr(tile + a_row * KTile);
    const unsigned b_base = common::smem_addr(activations + b_row * KTile);

    const auto stage_weight = [&](int k0, int depth) {
        const auto copy = [&]<bool Full>() {
#pragma unroll
            for (int i = tid; i < kRows * kVectors; i += kThreads) {
                const int r = i / kVectors, k = (i % kVectors) * 8;
                const int v   = v0 + r;
                const bool ok = Full || (v < p.domain && k < depth);
                common::cp_async_zfill<16, Cache::cg>(
                    tile + r * KTile + common::swizzle_xor_64(r, k),
                    ok ? (p.weights + std::int64_t(v) * rank + k0 + k) : p.weights, ok ? 16 : 0);
            }
        };
        if (interior && depth == KTile)
            copy.template operator()<true>();
        else
            copy.template operator()<false>();
    };

    // With a resident rank tile, the same weights serve every batch tile owned by the CTA.
    if constexpr (Resident) {
        if (v0 < p.domain) {
            stage_weight(0, rank);
            common::cp_commit();
            common::cp_wait<0>();
            __syncthreads();
        }
    }

    for (std::int64_t start = std::int64_t(blockIdx.y) * Columns; start < p.batch;
         start += gridDim.y * Columns) {
        const int b0       = static_cast<int>(start);
        const int count    = min(Columns, p.batch - b0);
        std::uint64_t mask = count >= 64 ? ~0ULL : ((1ULL << count) - 1ULL);
        if constexpr (Masked) {
            if (warp == 0) {
                const unsigned lo = __ballot_sync(0xffffffff, lane < count && p.live[b0 + lane]);
                unsigned hi       = 0;
                if constexpr (Columns > 32) {
                    hi = __ballot_sync(0xffffffff, lane + 32 < count && p.live[b0 + lane + 32]);
                }
                if (lane == 0) live_mask = std::uint64_t(lo) | (std::uint64_t(hi) << 32);
            }
            __syncthreads();
            mask = live_mask;
        }
        if (mask == 0 || v0 >= p.domain) {
            if constexpr (!Reduce) {
                for (int i = tid; i < kRows * count; i += kThreads) {
                    const int v = v0 + i % kRows;
                    if (v < p.vocab)
                        p.out[std::int64_t(b0 + i / kRows) * p.vocab + v] =
                            __float2bfloat16_rn(0.0f);
                }
            }
        } else {
            float sum[kMmas][4]{};
            for (int k0 = 0; k0 < rank; k0 += KTile) {
                const int depth = min(KTile, rank - k0);
                if constexpr (!Resident) stage_weight(k0, depth);

#pragma unroll
                for (int i = tid; i < Columns * kVectors; i += kThreads) {
                    const int r = i / kVectors, k = (i % kVectors) * 8;
                    const bool load = (mask & (1ULL << r)) && k < depth;
                    // All vocabulary tiles reuse the same small batch of latent rows.
                    common::cp_async_zfill<16, Cache::ca>(
                        activations + r * KTile + common::swizzle_xor_64(r, k),
                        p.latent + (load ? std::int64_t(b0 + r) * rank + k0 + k : 0),
                        load ? 16 : 0);
                }
                common::cp_commit();
                common::cp_wait<0>();
                __syncthreads();

                // Each weight fragment feeds every batch fragment before the next K load.
#pragma unroll
                for (int k = 0; k < KTile; k += 16) {
                    unsigned a0, a1, a2, a3;
                    common::ldmatrix_x4(a0, a1, a2, a3,
                                        a_base + 2 * common::swizzle_xor_64(a_row, k + a_col));
#pragma unroll
                    for (int n = 0; n < kMmas; ++n) {
                        unsigned x0, x1;
                        common::ldmatrix_x2(x0, x1,
                                            b_base + n * 8 * KTile * sizeof(Bf16) +
                                                2 * common::swizzle_xor_64(b_row, k + b_col));
                        auto& c = sum[n];
                        common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, x0, x1);
                    }
                }
                if (k0 + KTile < rank) __syncthreads();
            }

            if constexpr (Reduce) __syncthreads();
#pragma unroll
            for (int n = 0; n < kMmas; ++n) {
                const auto quad =
                    common::mma_row_quad(make_float4(sum[n][0], sum[n][1], sum[n][2], sum[n][3]));
                const int b = n * 8 + quad.column;
                if constexpr (Reduce) {
                    const auto partial =
                        reduce_quad(p, quad.values, b0 + b, v0 + warp * 16 + quad.row,
                                    (mask & (1ULL << b)) != 0);
                    if (lane < 8) partials[warp * Columns + b] = partial;
                } else if (b < count) {
                    store(p, quad.values, b0 + b, v0 + warp * 16 + quad.row,
                          (mask & (1ULL << b)) != 0);
                }
            }
            if constexpr (Reduce) {
                __syncthreads();
                if (tid < count && (mask & (1ULL << tid))) {
                    auto partial = partials[tid];
#pragma unroll
                    for (int w = 1; w < kWarps; ++w) merge(partial, partials[w * Columns + tid]);
                    const auto packed =
                        __float_as_uint(partial.maximum) | static_cast<unsigned>(partial.id - v0);
                    p.partials[std::int64_t(b0 + tid) * p.tiles() + blockIdx.x] = {packed,
                                                                                   partial.mass};
                }
            }
        }
        if (start + gridDim.y * Columns < p.batch) __syncthreads();
    }
}

template <int Columns, int KTile, int FixedRank, bool Reduce, bool Resident = false>
void submit(Problem p, cudaStream_t stream) {
    const dim3 grid(Reduce ? p.tiles() : 1 + (p.vocab - 1) / kRows,
                    Resident ? 1 : std::min(65535, 1 + (p.batch - 1) / Columns));
    if (p.live)
        logits<Columns, KTile, FixedRank, true, Resident, Reduce><<<grid, kThreads, 0, stream>>>(p);
    else
        logits<Columns, KTile, FixedRank, false, Resident, Reduce>
            <<<grid, kThreads, 0, stream>>>(p);
}

template <bool Reduce>
void launch(Problem p, cudaStream_t stream) {
    const auto launch_columns = [&]<int Columns>() {
        if (p.rank == 256)
            submit<Columns, Columns == 8 ? 128 : 64, 256, Reduce>(p, stream);
        else if (Columns > 32 || p.rank <= 64)
            submit<Columns, 64, 0, Reduce>(p, stream);
        else
            submit<Columns, 128, 0, Reduce>(p, stream);
    };
    if (p.batch > 64 && p.rank <= 64)
        submit<32, 64, 0, Reduce, true>(p, stream);
    else if (p.batch > 64 && p.rank <= 128)
        submit<32, 128, 0, Reduce, true>(p, stream);
    else if (p.batch <= 8)
        launch_columns.template operator()<8>();
    else if (p.batch <= 16)
        launch_columns.template operator()<16>();
    else if (p.batch <= 24)
        launch_columns.template operator()<24>();
    else if (p.batch <= 32)
        launch_columns.template operator()<32>();
    else if (p.batch <= 48)
        launch_columns.template operator()<48>();
    else
        launch_columns.template operator()<64>();
    CUDA_CHECK(cudaGetLastError());
}
#endif

constexpr int kFinishThreads = 256;

__global__ void logits_argmax_finish(const LogitTileResult* partials, const int* live, int tiles,
                                     int domain, int* ids, float* probs) {
    const int row = blockIdx.x, tid = threadIdx.x;
    if (live && live[row] == 0) {
        if (tid == 0) {
            ids[row]   = 0;
            probs[row] = __fdiv_rn(1.0f, static_cast<float>(domain));
        }
        return;
    }
    LogitPartial local{-CUDART_INF_F, 0.0f, INT_MAX};
    for (int i = tid; i < tiles; i += kFinishThreads) {
        const auto partial = partials[std::int64_t(row) * tiles + i];
        const auto key     = partial.maximum_and_offset;
        const auto id      = i * kRows + static_cast<int>(key & 0xffffU);
        merge(local, {__uint_as_float(key & 0xffff0000U), partial.mass, id});
    }

    const float maximum = common::block_max_broadcast<kFinishThreads>(local.maximum);
    const int id        = local.maximum == maximum ? local.id : INT_MAX;
    const auto warp_id  = common::masked_warp_min(0xffffffff, id);
    const float mass    = local.mass * __expf(local.maximum - maximum);
    __shared__ int warp_ids[kFinishThreads / 32];
    __shared__ float warp_masses[kFinishThreads / 32];
    const auto sum = common::warp_reduce_sum(mass);
    if (tid % 32 == 0) {
        warp_ids[tid / 32]    = warp_id;
        warp_masses[tid / 32] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        const bool valid  = tid < kFinishThreads / 32;
        const auto winner = common::masked_warp_min(0xffffffff, valid ? warp_ids[tid] : INT_MAX);
        const auto total  = common::warp_reduce_sum(valid ? warp_masses[tid] : 0.0f);
        if (tid == 0) {
            ids[row]   = winner;
            probs[row] = __fdiv_rn(1.0f, total);
        }
    }
}

Problem make_problem(const Tensor& latent, const Weight& weight, const Tensor& bias,
                     const Tensor& base, int domain, float softcap, const Tensor& live) {
    return {static_cast<const Bf16*>(latent.data),
            static_cast<const Bf16*>(weight.qdata),
            static_cast<const Bf16*>(bias.data),
            static_cast<const Bf16*>(base.data),
            static_cast<const int*>(live.data),
            nullptr,
            latent.ne[0],
            latent.ne[1],
            weight.n,
            domain,
            softcap};
}
} // namespace

void launch_logits(const Tensor& latent, const Weight& weight, const Tensor& bias,
                   const Tensor& base, int domain, float softcap, const Tensor& live,
                   Tensor& output, CudaExecutionView execution) {
    auto p = make_problem(latent, weight, bias, base, domain, softcap, live);
    p.out  = static_cast<Bf16*>(output.data);
    launch<false>(p, execution.stream());
}

void launch_logits_argmax(const Tensor& latent, const Weight& weight, const Tensor& bias,
                          const Tensor& base, int domain, float softcap, const Tensor& live,
                          Tensor& ids, Tensor& probabilities, LogitTileResult* partials,
                          CudaExecutionView execution) {
    auto p            = make_problem(latent, weight, bias, base, domain, softcap, live);
    p.partials        = partials;
    const auto stream = execution.stream();
    launch<true>(p, stream);
    logits_argmax_finish<<<p.batch, kFinishThreads, 0, stream>>>(
        partials, p.live, p.tiles(), domain, static_cast<int*>(ids.data),
        static_cast<float*>(probabilities.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::markov
