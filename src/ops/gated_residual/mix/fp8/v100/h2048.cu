#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {

constexpr int kWidth   = 2048;
constexpr int kStreams = hc::kStreams; // 4
constexpr int kTotal   = kWidth * kStreams; // 8192
constexpr int kRank    = 256;
constexpr int kChunk   = 512;
constexpr int kDownSplitSmall = 16;

// Branchless E4M3 quad decode -> 2 half2 scaled by 2^-8 (exact for all finite E4M3 codes,
// including subnormals; 2^8 factor restored once in each kernel's FP32 epilogue).
__device__ __forceinline__ void fp8_u32_to_half2x2(unsigned word, half2& h0, half2& h1) {
    const unsigned p0 = __byte_perm(word, word, 0x0110);
    const unsigned p1 = __byte_perm(word, word, 0x2332);
    const unsigned v0 = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    const unsigned v1 = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    h0                = *reinterpret_cast<const half2*>(&v0);
    h1                = *reinterpret_cast<const half2*>(&v1);
}

__device__ __forceinline__ float inverse_pow2(float scale) {
    return __uint_as_float((254u - (__float_as_uint(scale) >> 23)) << 23);
}

__device__ __forceinline__ float dot_fp8_bf16_k16(float sum, uint4 codes, uint4 x0, uint4 x1) {
    const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 h0, h1;
        fp8_u32_to_half2x2(cw[i], h0, h1);
        const float2 w0 = __half22float2(h0);
        const float2 w1 = __half22float2(h1);
        const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
        const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
        sum             = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, sum));
        sum             = fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sum));
    }
    return sum;
}

// Convert BF16 [K, count] -> contiguous FP16 [K, count] with per-token pow2 dynamic scale + fallback flag.
template <int K>
__global__ __launch_bounds__(128) void prepare_bf16_to_fp16_linear(
    const __nv_bfloat16* __restrict__ src, half* __restrict__ dst_raw, float* __restrict__ scales,
    std::uint8_t* __restrict__ fallback, int count) {
    const int tok = int(blockIdx.x);
    if (tok >= count) return;
    const int tid = int(threadIdx.x);
    const auto* x = src + std::int64_t(tok) * K;

    unsigned largest = 0u;
    for (int i = tid * 8; i < K; i += 128 * 8) {
        const uint4 packed = __ldg(reinterpret_cast<const uint4*>(x + i));
        const unsigned words[4]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
            largest = max(largest, max(lo, hi));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    }
    __shared__ unsigned extrema[4];
    if ((tid & 31) == 0) extrema[tid >> 5] = largest;
    __syncthreads();
    largest = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));

    float scale = 1.0f;
    bool fb     = false;
    if (largest >= 0x7f80u) {
        fb = true;
    } else if (largest != 0u) {
        const int exp_max = int(largest >> 7) - 127;
        // HMMA.884 multiplies FP16*FP16 into FP32; scaling max(|x|) up to ~2^15 preserves 32+ bits of
        // dynamic range without overflow (max FP8 weight = 448, product <= 3e7 << FP32 max).
        const int shift = min(120, max(-120, 15 - exp_max));
        scale           = __uint_as_float(unsigned(shift + 127) << 23);
        if (exp_max + shift > 15 || exp_max + shift < -10) fb = true;
    }
    if (tid == 0) {
        scales[tok]   = scale;
        fallback[tok] = fb ? 1u : 0u;
    }
    if (fb) return;

    auto* dst = reinterpret_cast<uint4*>(dst_raw + std::int64_t(tok) * K);
    for (int i = tid; i < K / 8; i += 128) {
        const uint4 p = __ldg(reinterpret_cast<const uint4*>(x + i * 8));
        __align__(16) half2 h[4];
        const unsigned w[4]{p.x, p.y, p.z, p.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = common::bf16x2_bits_to_float2(w[j]);
            h[j]           = __floats2half2_rn(f.x * scale, f.y * scale);
        }
        dst[i] = *reinterpret_cast<const uint4*>(h);
    }
}

// Compute all 4 BF16 injection dots in a single pass over z[8192, M].
__global__ __launch_bounds__(256) void hc_inject_v100_kernel(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ out_j, int count) {
    const int tok = int(blockIdx.x);
    if (tok >= count) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* zx = z + std::int64_t(tok) * kTotal;

    float dots[kStreams]{};
    for (int i = tid * 8; i < kTotal; i += 256 * 8) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(zx + i));
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(w_inj + s * kTotal + i));
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            dots[s] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[s]));
            dots[s] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[s]));
            dots[s] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[s]));
            dots[s] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[s]));
        }
    }
    __shared__ float sums[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float v = common::warp_reduce_sum(dots[s]);
        if (lane == 0) sums[s][warp] = v;
    }
    __syncthreads();
    if (tid < kStreams) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[tid][w];
        out_j[std::int64_t(tok) * kStreams + tid] = 2.0f * common::sigmoid(total * 0.25f);
    }
}

// ---------- Down M <= 2: 100%-coalesced 128B __ldcs GEMV (256 CTAs x 256 threads) ----------
__global__ __launch_bounds__(256, 2) void hc_down_gemv_v100_kernel(
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out_u, int count) {
    const int row   = int(blockIdx.x); // 0..255
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const bool has2 = count > 1;
    const auto* w_row = codes + std::int64_t(row) * kTotal;

    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int iter = 0; iter < kTotal / (256 * 16); ++iter) { // 2 exact iterations
        const int k    = (iter * 256 + tid) * 16;
        const uint4 w  = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(z + k));
        const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(z + k + 8));
        s0             = dot_fp8_bf16_k16(s0, w, a0, a1);
        if (has2) {
            const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(z + kTotal + k));
            const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(z + kTotal + k + 8));
            s1             = dot_fp8_bf16_k16(s1, w, b0, b1);
        }
    }
    __shared__ float sm[2][8];
    s0 = common::warp_reduce_sum(s0);
    if (has2) s1 = common::warp_reduce_sum(s1);
    if (lane == 0) {
        sm[0][warp] = s0;
        if (has2) sm[1][warp] = s1;
    }
    __syncthreads();
    if (tid == 0) {
        const float sc = __bfloat162float(scales[row]) * 256.0f;
        float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum0 += sm[0][w];
            if (has2) sum1 += sm[1][w];
        }
        out_u[row] = __float2bfloat16_rn(common::silu(sum0 * sc * 0.25f));
        if (has2) out_u[kRank + row] = __float2bfloat16_rn(common::silu(sum1 * sc * 0.25f));
    }
}

// ---------- Down 3 <= M <= 16: Coalesced 64B Split-K Volta HMMA.884 with __ldcs weights ----------
template <int Tiles>
__global__ __launch_bounds__(128, 4) void hc_down_hmma_small_v100_kernel(
    const half* __restrict__ z_fp16, const std::uint8_t* __restrict__ codes,
    float* __restrict__ partials, int count) {
    constexpr int kSplitK = kDownSplitSmall; // 16 -> 512 K per block -> 128 CTAs on 80 SMs
    constexpr int kBlockK = kTotal / kSplitK; // 512
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kBlockK / kBK; // 4
    constexpr int kTileN  = Tiles * 8;

    const int row_block = int(blockIdx.x); // 0..7 (32 rows each)
    const int k_split   = int(blockIdx.y); // 0..15
    const int tid       = int(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int load_row  = tid >> 2; // 0..31
    const int load_col  = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    union alignas(16) {
        half w_s[32 * kStride];      // 8,704 B
        float sm[4][kTileN * 32];    // 4,096 B or 8,192 B
    } __shared__ smem;

    const int g_load_row = row_block * 32 + load_row;
    const int k_block0   = k_split * kBlockK;
    const auto* w_row    = codes + std::int64_t(g_load_row) * kTotal + k_block0;
    const auto* x_h2     = reinterpret_cast<const uint4*>(z_fp16);
    const int wr         = qp * 8 + r;

    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    uint4 cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    float c[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int x_vec0 = (k_block0 + kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok = t * 8 + r;
                const uint4 av =
                    tok < count ? __ldg(x_h2 + std::int64_t(tok) * (kTotal / 8) + x_vec0 + s)
                                : uint4{};
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.sm[warp][(t * 8 + tok_idx) * 32 + qp * 8 + col_idx] = c[t][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < count * 32; e += 128) {
        const int tok = e >> 5;
        const int rr  = e & 31;
        const float v = smem.sm[0][e] + smem.sm[1][e] + smem.sm[2][e] + smem.sm[3][e];
        partials[(std::int64_t(k_split) * count + tok) * kRank + row_block * 32 + rr] = v;
    }
}

__global__ __launch_bounds__(256) void hc_down_reduce_v100_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ z_bf16,
    float* __restrict__ scales_io, std::uint8_t* __restrict__ fb_io,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_u, half* __restrict__ out_u_fp16, int count, int splits) {
    const int tok = int(blockIdx.x);
    const int row = int(threadIdx.x); // 0..255
    if (tok >= count) return;
    float acc = 0.0f;
    if (__builtin_expect(fb_io[tok] != 0u, false)) {
        const auto* zx = z_bf16 + std::int64_t(tok) * kTotal;
        const auto* wr = codes + std::int64_t(row) * kTotal;
        for (int k = 0; k < kTotal; k += 16) {
            const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
            acc            = dot_fp8_bf16_k16(acc, w, a0, a1);
        }
        acc *= __bfloat162float(scales[row]) * 256.0f;
    } else {
        for (int s = 0; s < splits; ++s)
            acc += partials[(std::int64_t(s) * count + tok) * kRank + row];
        acc = (acc * inverse_pow2(scales_io[tok])) * (__bfloat162float(scales[row]) * 256.0f);
    }
    const __nv_bfloat16 u_bf = __float2bfloat16_rn(common::silu(acc * 0.25f));
    out_u[std::int64_t(tok) * kRank + row] = u_bf;

    // Fused prepare_bf16_to_fp16 for u[256]: eliminates a separate kernel launch + global reload.
    unsigned largest = unsigned(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    __shared__ unsigned wmax[8];
    if ((row & 31) == 0) wmax[row >> 5] = largest;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, wmax[w]);

    float u_scale = 1.0f;
    bool u_fb     = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 15 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        if (exp_max + shift > 15 || exp_max + shift < -10) u_fb = true;
    }
    if (row == 0) {
        scales_io[tok] = u_scale;
        fb_io[tok]     = u_fb ? 1u : 0u;
    }
    if (!u_fb) {
        out_u_fp16[std::int64_t(tok) * kRank + row] =
            __float2half_rn(__bfloat162float(u_bf) * u_scale);
    }
}

// ---------- Down M > 16: 2D SMEM-Staged Volta HMMA.884 (BM=64, BN=64, BK=64) ----------
template <bool SplitK>
__global__ __launch_bounds__(256, 2) void hc_down_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ z_bf16, const half* __restrict__ z_fp16,
    const float* __restrict__ z_scale, const std::uint8_t* __restrict__ z_fb,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    float* __restrict__ partials, __nv_bfloat16* __restrict__ out_u, int count, int num_splits) {
    constexpr int kBM     = 64;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8; // 72 halves (16B aligned)
    constexpr int kTotalTiles = kTotal / kBK; // 128

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 9,216 B
            half x_s[kBN * kStride]; // 9,216 B
        } stage;
        float out_s[kBN * kBM]; // 16,384 B
    } __shared__ smem;
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int row0   = int(blockIdx.x) * kBM; // 0..192
    const int tok0   = int(blockIdx.y) * kBN;
    const int split  = SplitK ? int(blockIdx.z) : 0;
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 2 row warps (32 rows each)
    const int warp_n = warp >> 1; // 4 token warps (16 tokens each)

    if constexpr (!SplitK) {
        if (tid < kBN) {
            if (tid < live_n) {
                s_inv_scale[tid] = inverse_pow2(z_scale[tok0 + tid]);
                s_fb[tid]        = z_fb[tok0 + tid];
            } else {
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
    }

    const int w_r   = tid >> 2; // 0..63
    const int w_c16 = tid & 3;  // 0..3 (16 FP8 bytes each -> 64 elements/row)
    const int x_t0  = tid >> 3; // 0..31
    const int x_k8  = tid & 7;  // 0..7 (8 halves each -> 64 elements/tok)
    const int x_t1  = (tid + 256) >> 3; // 32..63

    const int tiles_per_split = kTotalTiles / num_splits;
    const int kt_begin        = split * tiles_per_split;
    const int kt_end          = kt_begin + tiles_per_split;

    const auto* w_row_ptr = codes + std::int64_t(row0 + w_r) * kTotal;
    const auto* x_h2      = reinterpret_cast<const uint4*>(z_fp16);
    const auto* x_ptr0    = x_t0 < live_n ? (x_h2 + std::int64_t(tok0 + x_t0) * (kTotal / 8)) : nullptr;
    const auto* x_ptr1    = x_t1 < live_n ? (x_h2 + std::int64_t(tok0 + x_t1) * (kTotal / 8)) : nullptr;

    uint4 rw  = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + kt_begin * kBK + w_c16 * 16));
    uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + kt_begin * 8 + x_k8) : uint4{};
    uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + kt_begin * 8 + x_k8) : uint4{};

    float c[2][8]{};
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(smem.stage.w_s + w_r * kStride + w_c16 * 16) =
            *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(smem.stage.w_s + w_r * kStride + w_c16 * 16 + 8) =
            *reinterpret_cast<const uint4*>(h1);
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) = rx0;
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) = rx1;
        __syncthreads();

        if (kt + 1 < kt_end) {
            const int nkb = (kt + 1) * kBK;
            const int nkv = (kt + 1) * 8;
            rw            = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + nkb + w_c16 * 16));
            rx0           = x_ptr0 ? __ldg(x_ptr0 + nkv + x_k8) : uint4{};
            rx1           = x_ptr1 ? __ldg(x_ptr1 + nkv + x_k8) : uint4{};
        }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            const int wr  = warp_m * 32 + qp * 8 + r;
            const uint4 b = *reinterpret_cast<const uint4*>(smem.stage.w_s + wr * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr  = warp_n * 16 + ni * 8 + r;
                const uint4 a = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                volta_qpn_mma(c[ni], a.x, a.y, b.x, b.y);
                volta_qpn_mma(c[ni], a.z, a.w, b.z, b.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int local_t = warp_n * 16 + ni * 8 + tok_idx;
            const int local_r = warp_m * 32 + qp * 8 + col_idx;
            smem.out_s[local_t * kBM + local_r] = c[ni][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < live_n * kBM; e += 256) {
        const int col   = e >> 6;
        const int rr    = e & 63;
        const int g_row = row0 + rr;
        const int g_tok = tok0 + col;
        if constexpr (SplitK) {
            partials[(std::int64_t(split) * count + g_tok) * kRank + g_row] = smem.out_s[e];
        } else {
            float val = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const auto* zx = z_bf16 + std::int64_t(g_tok) * kTotal;
                const auto* wr = codes + std::int64_t(g_row) * kTotal;
                for (int k = 0; k < kTotal; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                    val            = dot_fp8_bf16_k16(val, w, a0, a1);
                }
                val *= __bfloat162float(scales[g_row]) * 256.0f;
            } else {
                val = (smem.out_s[e] * s_inv_scale[col]) *
                      (__bfloat162float(scales[g_row]) * 256.0f);
            }
            out_u[std::int64_t(g_tok) * kRank + g_row] =
                __float2bfloat16_rn(common::silu(val * 0.25f));
        }
    }
}

// ---------- Up + Mix M <= 2: Coalesced 256B single-pass __ldcs GEMV (256 CTAs x 128 threads) ----------
__global__ __launch_bounds__(128, 4) void hc_up_gemv_v100_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    __shared__ uint4 u_s[2][kRank / 8]; // 1,024 B
    const int tid   = int(threadIdx.x);
    const bool has2 = count > 1;
    if (tid < kRank / 8) {
        u_s[0][tid] = __ldg(reinterpret_cast<const uint4*>(u + tid * 8));
        if (has2) u_s[1][tid] = __ldg(reinterpret_cast<const uint4*>(u + kRank + tid * 8));
    }
    __syncthreads();

    // 8 output features per CTA, 16 lanes per feature (16 x 16B = 256B = entire row in 1 read).
    const int feat_in = tid >> 4; // 0..7
    const int sub     = tid & 15; // 0..15
    const int feat    = int(blockIdx.x) * 8 + feat_in;
    const int k       = sub * 16;
    const uint4 a0    = u_s[0][sub * 2];
    const uint4 a1    = u_s[0][sub * 2 + 1];
    const uint4 b0    = has2 ? u_s[1][sub * 2] : uint4{};
    const uint4 b1    = has2 ? u_s[1][sub * 2 + 1] : uint4{};

    float out0 = 0.0f, out1 = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int w_row   = s * kWidth + feat;
        const uint4 w     = __ldcs(reinterpret_cast<const uint4*>(codes + std::int64_t(w_row) * kRank + k));
        float d0          = dot_fp8_bf16_k16(0.0f, w, a0, a1);
        float d1          = has2 ? dot_fp8_bf16_k16(0.0f, w, b0, b1) : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off, 16);
            if (has2) d1 += __shfl_xor_sync(0xffffffffu, d1, off, 16);
        }
        if (sub == 0) {
            const float sc = __bfloat162float(scales[w_row]) * 256.0f;
            out0           = fmaf(common::sigmoid(d0 * sc), __bfloat162float(z[w_row]), out0);
            if (has2)
                out1 = fmaf(common::sigmoid(d1 * sc), __bfloat162float(z[kTotal + w_row]), out1);
        }
    }
    if (sub == 0) {
        out_x[feat] = __float2bfloat16_rn(out0 * 0.25f);
        if (has2) out_x[kWidth + feat] = __float2bfloat16_rn(out1 * 0.25f);
    }
}

// ---------- Up + Mix 3 <= M <= 16: Coalesced 64B Native Volta HMMA.884 (256 CTAs x 128 threads) ----------
template <int Tiles>
__global__ __launch_bounds__(128, 4) void hc_up_hmma_small_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2
    // Each CTA computes 8 output features x 4 streams = 32 rows.
    // Quadpair qp = 0..3 is the stream index; r = 0..7 is the feature offset!
    __shared__ uint4 u_s[kTileN][kRank / 8]; // 4KB (Tiles=1) or 8KB (Tiles=2)
    union alignas(16) {
        half w_s[32 * kStride];      // 8,704 B
        float sm[4][kTileN * 32];    // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0    = int(blockIdx.x) * 8;
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31: stream = load_row >> 3, feat = load_row & 7
    const int load_col = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    if (tid < kTileN) {
        if (tid < count) {
            s_inv[tid] = inverse_pow2(u_scale[tid]);
            s_fb[tid]  = u_fb[tid];
        } else {
            s_inv[tid] = 0.0f;
            s_fb[tid]  = 0u;
        }
    }
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    for (int i = tid; i < kTileN * (kRank / 8); i += 128) {
        const int t = i / (kRank / 8);
        const int k = i % (kRank / 8);
        u_s[t][k]   = t < count ? __ldg(u_h2 + std::int64_t(t) * (kRank / 8) + k) : uint4{};
    }

    const int g_load_row = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row    = codes + std::int64_t(g_load_row) * kRank;
    const int wr         = qp * 8 + r;

    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    uint4 cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    float c[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int u_vec0 = (kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const uint4 av = u_s[t * 8 + r][u_vec0 + s];
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.sm[warp][(t * 8 + tok_idx) * 32 + qp * 8 + col_idx] = c[t][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < count * 8; e += 128) {
        const int tok = e >> 3;
        const int ff  = e & 7;
        const int d   = feat0 + ff;
        float sum     = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(s_fb[tok] != 0u, false)) {
                const auto* ub = u_bf16 + std::int64_t(tok) * kRank;
                const auto* wr_p = codes + std::int64_t(w_r) * kRank;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot *= __bfloat162float(scales[w_r]) * 256.0f;
            } else {
                const int idx = tok * 32 + s * 8 + ff;
                dot = (smem.sm[0][idx] + smem.sm[1][idx] + smem.sm[2][idx] + smem.sm[3][idx]) *
                      s_inv[tok] * (__bfloat162float(scales[w_r]) * 256.0f);
            }
            const float zv = __bfloat162float(z[std::int64_t(tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
        }
        out_x[std::int64_t(tok) * kWidth + d] = __float2bfloat16_rn(sum * 0.25f);
    }
}

// ---------- Up + Mix M > 16: 2D SMEM-Staged Volta HMMA.884 (BM=128 = 4x32, BN=64, BK=64) ----------
__global__ __launch_bounds__(256, 2) void hc_up_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kF      = 32; // 32 output features per CTA x 4 streams = 128 rows
    constexpr int kBM     = kF * kStreams; // 128
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8; // 72 halves
    constexpr int kTiles  = kRank / kBK; // 4

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B
    } __shared__ smem;
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int feat0  = int(blockIdx.x) * kF; // 0..2016
    const int tok0   = int(blockIdx.y) * kBN;
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 0: streams 0..1 (rows 0..63), 1: streams 2..3 (rows 64..127)
    const int warp_n = warp >> 1;

    if (tid < kBN) {
        if (tid < live_n) {
            s_inv_scale[tid] = inverse_pow2(u_scale[tok0 + tid]);
            s_fb[tid]        = u_fb[tok0 + tid];
        } else {
            s_inv_scale[tid] = 0.0f;
            s_fb[tid]        = 0u;
        }
    }

    // 256 threads load 128 rows x 64 FP8 bytes = 512 uint4 (2 uint4 per thread).
    const int w_r0  = tid >> 2;        // 0..63
    const int w_r1  = (tid >> 2) + 64; // 64..127
    const int w_c16 = tid & 3;         // 0..3
    const int gw0   = (w_r0 / kF) * kWidth + feat0 + (w_r0 % kF);
    const int gw1   = (w_r1 / kF) * kWidth + feat0 + (w_r1 % kF);
    const auto* wp0 = codes + std::int64_t(gw0) * kRank;
    const auto* wp1 = codes + std::int64_t(gw1) * kRank;

    const int x_t0   = tid >> 3;
    const int x_k8   = tid & 7;
    const int x_t1   = (tid + 256) >> 3;
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    const auto* xp0  = x_t0 < live_n ? (u_h2 + std::int64_t(tok0 + x_t0) * (kRank / 8)) : nullptr;
    const auto* xp1  = x_t1 < live_n ? (u_h2 + std::int64_t(tok0 + x_t1) * (kRank / 8)) : nullptr;

    uint4 rw0 = __ldg(reinterpret_cast<const uint4*>(wp0 + w_c16 * 16));
    uint4 rw1 = __ldg(reinterpret_cast<const uint4*>(wp1 + w_c16 * 16));
    uint4 rx0 = xp0 ? __ldg(xp0 + x_k8) : uint4{};
    uint4 rx1 = xp1 ? __ldg(xp1 + x_k8) : uint4{};

    const auto decode_row_to_smem = [&](int sr, uint4 rw) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(smem.stage.w_s + sr * kStride + w_c16 * 16) =
            *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(smem.stage.w_s + sr * kStride + w_c16 * 16 + 8) =
            *reinterpret_cast<const uint4*>(h1);
    };

    float c[2][2][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_row_to_smem(w_r0, rw0);
        decode_row_to_smem(w_r1, rw1);
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) = rx0;
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) = rx1;
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nkb = (kt + 1) * kBK;
            const int nkv = (kt + 1) * 8;
            rw0           = __ldg(reinterpret_cast<const uint4*>(wp0 + nkb + w_c16 * 16));
            rw1           = __ldg(reinterpret_cast<const uint4*>(wp1 + nkb + w_c16 * 16));
            rx0           = xp0 ? __ldg(xp0 + nkv + x_k8) : uint4{};
            rx1           = xp1 ? __ldg(xp1 + nkv + x_k8) : uint4{};
        }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            uint4 bv[2], av[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int wr = warp_m * 64 + mi * 32 + qp * 8 + r;
                bv[mi]       = *reinterpret_cast<const uint4*>(smem.stage.w_s + wr * kStride + k8);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                av[ni]       = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                    volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < live_n * kF; e += 256) {
        const int col   = e >> 5;
        const int ff    = e & 31;
        const int d     = feat0 + ff;
        const int g_tok = tok0 + col;
        float sum       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const auto* ub = u_bf16 + std::int64_t(g_tok) * kRank;
                const auto* wr = codes + std::int64_t(w_r) * kRank;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot *= __bfloat162float(scales[w_r]) * 256.0f;
            } else {
                dot = (smem.out_s[col * kBM + s * kF + ff] * s_inv_scale[col]) *
                      (__bfloat162float(scales[w_r]) * 256.0f);
            }
            const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
        }
        out_x[std::int64_t(g_tok) * kWidth + d] = __float2bfloat16_rn(sum * 0.25f);
    }
}

struct V100Scratch {
    __nv_bfloat16* u;
    half* z_fp16;
    half* u_fp16;
    float* scales;
    std::uint8_t* fb;
    float* partials;
};

template <class Arena>
V100Scratch allocate_v100(Arena& arena, int tokens) {
    const int n = std::min(tokens, kChunk);
    V100Scratch s{};
    s.u = static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {kRank, n}, 256).data);
    if (n > 2) {
        s.z_fp16 = static_cast<half*>(arena.alloc(DType::FP16, {kTotal, n}, 256).data);
        s.u_fp16 = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
        s.scales = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
        s.fb     = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
        const int splits = n <= 16 ? kDownSplitSmall : n <= 128 ? 8 : 4;
        s.partials =
            static_cast<float*>(arena.alloc(DType::FP32, {kRank, n, splits}, 256).data);
    }
    return s;
}

std::size_t capacity_v100_h2048(LinearPolicy, LinearPolicy, bool, int first, int last) {
    const auto bytes = [](int m) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_v100(layout, m);
        return layout.peak_bytes(1);
    };
    std::size_t peak = bytes(std::min(last, kChunk));
    for (int edge : {16, 128, 256}) {
        if (first <= edge && edge < last) peak = std::max(peak, bytes(edge));
    }
    if (last > kChunk) peak = std::max(peak, bytes(kChunk));
    return peak;
}

void launch_v100_h2048(Weights w, const Tensor& z, Tensor& out, Tensor* j, Workspace workspace,
                       CudaExecutionView e) {
    const auto stream = e.stream();
    const int total_m = z.ne[2];
    const auto mem    = workspace.reserve(capacity_v100_h2048(w.down.policy, w.up.policy,
                                                              j != nullptr, total_m, total_m));
    MemoryArena local(mem);

    const auto* z_base   = static_cast<const __nv_bfloat16*>(z.data);
    auto* x_base         = static_cast<__nv_bfloat16*>(out.data);
    float* j_base        = j ? static_cast<float*>(j->data) : nullptr;
    const auto* w_inj    = w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
    const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
    const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
    const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
    const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);

    for (int offset = 0; offset < total_m; offset += kChunk) {
        const int m     = std::min(kChunk, total_m - offset);
        auto chunk_scope = local.scope();
        const auto s     = allocate_v100(local, m);
        const auto* z_in = z_base + std::int64_t(offset) * kTotal;
        auto* x_out      = x_base + std::int64_t(offset) * kWidth;
        float* j_out     = j_base ? (j_base + std::int64_t(offset) * kStreams) : nullptr;

        if (j_out) {
            hc_inject_v100_kernel<<<m, 256, 0, stream>>>(z_in, w_inj, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        }

        if (m <= 2) {
            hc_down_gemv_v100_kernel<<<kRank, 256, 0, stream>>>(z_in, dn_codes, dn_sc, s.u, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_gemv_v100_kernel<<<kWidth / 8, 128, 0, stream>>>(s.u, z_in, up_codes, up_sc,
                                                                   x_out, m);
            CUDA_CHECK(cudaGetLastError());
            continue;
        }

        prepare_bf16_to_fp16_linear<kTotal>
            <<<m, 128, 0, stream>>>(z_in, s.z_fp16, s.scales, s.fb, m);
        CUDA_CHECK(cudaGetLastError());

        if (m <= 8) {
            hc_down_hmma_small_v100_kernel<1>
                <<<dim3(kRank / 32, kDownSplitSmall), 128, 0, stream>>>(s.z_fp16, dn_codes,
                                                                        s.partials, m);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(s.partials, z_in, s.scales, s.fb,
                                                                dn_codes, dn_sc, s.u, s.u_fp16, m,
                                                                kDownSplitSmall);
            CUDA_CHECK(cudaGetLastError());
        } else if (m <= 16) {
            hc_down_hmma_small_v100_kernel<2>
                <<<dim3(kRank / 32, kDownSplitSmall), 128, 0, stream>>>(s.z_fp16, dn_codes,
                                                                        s.partials, m);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(s.partials, z_in, s.scales, s.fb,
                                                                dn_codes, dn_sc, s.u, s.u_fp16, m,
                                                                kDownSplitSmall);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const int splits = m <= 128 ? 8 : 4;
            const dim3 grid(kRank / 64, common::div_up(m, 64), splits);
            hc_down_prefill_v100_kernel<true><<<grid, 256, 0, stream>>>(
                z_in, s.z_fp16, s.scales, s.fb, dn_codes, dn_sc, s.partials, s.u, m, splits);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
                s.partials, z_in, s.scales, s.fb, dn_codes, dn_sc, s.u, s.u_fp16, m, splits);
            CUDA_CHECK(cudaGetLastError());
        }

        if (m <= 8) {
            hc_up_hmma_small_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, z_in, up_codes, up_sc, x_out, m);
        } else if (m <= 16) {
            hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, z_in, up_codes, up_sc, x_out, m);
        } else {
            hc_up_prefill_v100_kernel<<<dim3(kWidth / 32, common::div_up(m, 64)), 256, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, z_in, up_codes, up_sc, x_out, m);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

constexpr Implementation kV100Implementations[] = {
    {kWidth, kRank, capacity_v100_h2048, launch_v100_h2048, nullptr},
};

} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    for (const auto& entry : kV100Implementations) {
        const int total = entry.width * hc::kStreams;
        if (down.n == entry.rank && down.k == total && up.n == total && up.k == entry.rank)
            return entry;
    }
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry");
}

} // namespace ninfer::ops::detail::hc::mix::fp8
