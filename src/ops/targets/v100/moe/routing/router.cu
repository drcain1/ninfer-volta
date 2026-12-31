#include "targets/v100/moe/routing/launch.h"

#include "cuda_bridge.h"
#include "common/moe/operands.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/volta_tile.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <type_traits>

namespace ninfer::ops::v100::moe {
namespace {

struct RoutingBias {
    const float* text        = nullptr;
    const float* image       = nullptr;
    const std::uint8_t* mask = nullptr;

    __device__ __forceinline__ const float* operator()(int t) const noexcept {
        return (mask && image && mask[t] != 0U) ? image : text;
    }
};

__device__ __forceinline__ float sqrt_softplus(float logit, float temperature) noexcept {
    return sqrtf(fmaxf(common::softplus(logit / temperature), 0.0F));
}

__device__ __forceinline__ float safe_sigmoid(float x) noexcept {
    if (x >= 0.0F) { return 1.0F / (1.0F + expf(-x)); }
    const float ex = expf(x);
    return ex / (1.0F + ex);
}

__device__ __forceinline__ float fast_safe_sigmoid(float x) noexcept {
    if (x >= 0.0F) { return 1.0F / (1.0F + __expf(-x)); }
    const float ex = __expf(x);
    return ex / (1.0F + ex);
}

template <MoeRoutingKind Kind>
__device__ __forceinline__ float route_score(float logit, float temperature) noexcept {
    if constexpr (Kind == MoeRoutingKind::TopKSqrtSoftplus) {
        return sqrt_softplus(logit, temperature);
    }
    return safe_sigmoid(logit);
}

__device__ __forceinline__ float weight_multiplier(float sum, float scale, float epsilon,
                                                   bool normalize) noexcept {
    return normalize ? (sum > 0.0F ? scale / (sum + epsilon) : 0.0F) : scale;
}

__device__ __forceinline__ float dot8_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b) noexcept {
    const uint4 av  = common::load_vec<uint4>(a);
    const uint4 bv  = common::load_vec<uint4>(b);
    const float2 a0 = common::bf16x2_bits_to_float2(av.x);
    const float2 a1 = common::bf16x2_bits_to_float2(av.y);
    const float2 a2 = common::bf16x2_bits_to_float2(av.z);
    const float2 a3 = common::bf16x2_bits_to_float2(av.w);
    const float2 b0 = common::bf16x2_bits_to_float2(bv.x);
    const float2 b1 = common::bf16x2_bits_to_float2(bv.y);
    const float2 b2 = common::bf16x2_bits_to_float2(bv.z);
    const float2 b3 = common::bf16x2_bits_to_float2(bv.w);
    float s         = fmaf(a0.x, b0.x, 0.0F);
    s               = fmaf(a0.y, b0.y, s);
    s               = fmaf(a1.x, b1.x, s);
    s               = fmaf(a1.y, b1.y, s);
    s               = fmaf(a2.x, b2.x, s);
    s               = fmaf(a2.y, b2.y, s);
    s               = fmaf(a3.x, b3.x, s);
    return fmaf(a3.y, b3.y, s);
}

struct DenseTokens {
    __device__ __forceinline__ bool is_valid(int t, int cap) const noexcept { return t < cap; }
};

template <int N>
__device__ __forceinline__ void warp_reduce_sum_interleaved(float (&a)[N]) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            a[i] += __shfl_down_sync(0xffffffffU, a[i], off);
        }
    }
}

// Lean BF16x8 -> FP16x8 conversion with a single max-magnitude tracker catching NaN, Inf,
// overflow (> 16384 -> > 0x46800000u), and all-tiny/subnormal rows (< 2^-14 -> < 0x38800000u).
__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_lean(uint4 raw, unsigned& max_u) noexcept {
    const unsigned w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
    const unsigned l0 = w0 << 16, h0 = w0 & 0xffff0000U;
    const unsigned l1 = w1 << 16, h1 = w1 & 0xffff0000U;
    const unsigned l2 = w2 << 16, h2 = w2 & 0xffff0000U;
    const unsigned l3 = w3 << 16, h3 = w3 & 0xffff0000U;
    max_u             = max(max_u, max(l0 & 0x7fff0000U, h0 & 0x7fff0000U));
    max_u             = max(max_u, max(l1 & 0x7fff0000U, h1 & 0x7fff0000U));
    max_u             = max(max_u, max(l2 & 0x7fff0000U, h2 & 0x7fff0000U));
    max_u             = max(max_u, max(l3 & 0x7fff0000U, h3 & 0x7fff0000U));
    __align__(16) half2 h[4];
    h[0] = __floats2half2_rn(__uint_as_float(l0), __uint_as_float(h0));
    h[1] = __floats2half2_rn(__uint_as_float(l1), __uint_as_float(h1));
    h[2] = __floats2half2_rn(__uint_as_float(l2), __uint_as_float(h2));
    h[3] = __floats2half2_rn(__uint_as_float(l3), __uint_as_float(h3));
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ bool fp16_row_needs_fallback(unsigned mw, unsigned mx) noexcept {
    return (mw > 0x46800000U) || (mx > 0x46800000U) || (mw != 0U && mw < 0x38800000U) ||
           (mx != 0U && mx < 0x38800000U);
}

// Stage 1 Fast H=2048 Small-T (1 <= T <= 8): single K-tile, zero loop, interleaved warp reduction.
template <int MaxT, class Mask>
__global__ __launch_bounds__(256) void router_tile_h2048_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t padded_rows,
    std::int32_t tokens, Mask mask) {
    static_assert(MaxT == 1 || MaxT == 4 || MaxT == 8);
    constexpr int kH     = 2048;
    constexpr int kWarps = 8;
    __shared__ float s_part[kWarps][MaxT];

    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= ctrl_rows) { return; }
    if constexpr (MaxT == 1) {
        if (!mask.is_valid(0, 1)) { return; }
    }

    const uint4 wv =
        common::load_vec<uint4>(control + static_cast<std::int64_t>(row) * kH + tid * 8);
    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);

    auto dot_tok = [&](int t) -> float {
        const uint4 xv =
            common::load_vec<uint4>(x + static_cast<std::int64_t>(t) * kH + tid * 8);
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
        float s         = fmaf(w0.x, x0.x, 0.0F);
        s               = fmaf(w0.y, x0.y, s);
        s               = fmaf(w1.x, x1.x, s);
        s               = fmaf(w1.y, x1.y, s);
        s               = fmaf(w2.x, x2.x, s);
        s               = fmaf(w2.y, x2.y, s);
        s               = fmaf(w3.x, x3.x, s);
        return fmaf(w3.y, x3.y, s);
    };

    if constexpr (MaxT == 1) {
        const float sum = common::warp_reduce_sum(dot_tok(0));
        if (lane == 0) { s_part[warp][0] = sum; }
        __syncthreads();
        if (warp == 0) {
            const float v = common::warp_reduce_sum<kWarps>(lane < kWarps ? s_part[lane][0] : 0.0F);
            if (lane == 0) { scores[row] = v; }
        }
        return;
    } else if constexpr (MaxT == 4) {
        float acc[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            acc[t] = (t < tokens && mask.is_valid(t, tokens)) ? dot_tok(t) : 0.0F;
        }
        warp_reduce_sum_interleaved(acc);
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < 4; ++t) { s_part[warp][t] = acc[t]; }
        }
    } else {
        for (int t0 = 0; t0 < tokens; t0 += 4) {
            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + j;
                acc[j]      = (t < tokens && mask.is_valid(t, tokens)) ? dot_tok(t) : 0.0F;
            }
            warp_reduce_sum_interleaved(acc);
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (t0 + j < MaxT) { s_part[warp][t0 + j] = acc[j]; }
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0 && lane < tokens) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { s += s_part[w][lane]; }
        scores[static_cast<std::int64_t>(lane) * padded_rows + row] = s;
    }
}

// Stage 1 Thin-T Coalesced Volta HMMA.884 (BM=16, BK=128, BN in {16, 32}, SplitK in {4, 8}).
template <int BN, int SplitK, class Mask>
__global__ __launch_bounds__(256, 4) void router_hmma_bm16_bk128_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t padded_rows,
    std::int32_t hidden, std::int32_t tokens, Mask mask) {
    static_assert(BN == 16 || BN == 32);
    static_assert(SplitK == 4 || SplitK == 8);
    constexpr int kBM      = 16;
    constexpr int kBK      = 128;
    constexpr int kStride  = kBK + 8;
    constexpr int kWarps   = 8;
    constexpr int kWarpN   = (BN == 32) ? 2 : 1;
    constexpr int kWarpK   = kWarps / kWarpN;
    constexpr int kSlices  = kWarpK;
    constexpr int kSliceU4 = (kBK / kSlices) / 8;

    union SharedBuf {
        struct {
            __align__(16) half sW[kBM][kStride];
            __align__(16) half sX[BN][kStride];
        } tiles;
        float s_acc[kSlices][BN][kBM + 1];
    };
    __shared__ SharedBuf smem;
    __shared__ unsigned s_max_w[kBM];
    __shared__ unsigned s_max_x[BN];
    __shared__ std::uint8_t s_x_live[BN];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int qp_m   = qp & 1;
    const int qp_n   = qp >> 1;
    const int warp_n = (kWarpN == 2) ? (warp >> 2) : 0;
    const int warp_k = (kWarpN == 2) ? (warp & 3) : warp;

    const int row0 = static_cast<int>(blockIdx.x) * kBM;
    const int sk   = static_cast<int>(blockIdx.y);
    const int tok0 = static_cast<int>(blockIdx.z) * BN;

    if (tid < BN) {
        const int gt  = tok0 + tid;
        s_x_live[tid] = (gt < tokens && mask.is_valid(gt, tokens)) ? 1U : 0U;
    }
    __syncthreads();

    const int k_per_sk = hidden / SplitK;
    const int k_begin  = sk * k_per_sk;
    const int k_end    = k_begin + k_per_sk;

    const int ld_r    = tid >> 4;
    const int ld_k8   = tid & 15;
    const int gr_ld   = row0 + ld_r;
    const bool w_live = (gr_ld < ctrl_rows);
    const __nv_bfloat16* wptr =
        w_live ? (control + static_cast<std::int64_t>(gr_ld) * hidden + ld_k8 * 8) : nullptr;
    const bool x_live0 = (s_x_live[ld_r] != 0U);
    const __nv_bfloat16* xptr0 =
        x_live0 ? (x + static_cast<std::int64_t>(tok0 + ld_r) * hidden + ld_k8 * 8) : nullptr;
    const bool x_live1 = (BN == 32) && (s_x_live[16 + ld_r] != 0U);
    const __nv_bfloat16* xptr1 =
        x_live1 ? (x + static_cast<std::int64_t>(tok0 + 16 + ld_r) * hidden + ld_k8 * 8) : nullptr;

    unsigned w_max = 0U, x_max0 = 0U, x_max1 = 0U;
    const int smem_k0 = warp_k * (kSliceU4 * 8);
    const int w_r     = qp_m * 8 + r;
    const int x_r     = warp_n * 16 + qp_n * 8 + r;
    float c[8]{};

    for (int k0 = k_begin; k0 < k_end; k0 += kBK) {
        uint4 hw = make_uint4(0U, 0U, 0U, 0U);
        if (w_live) { hw = bf16_u4_to_fp16_u4_lean(common::load_vec<uint4>(wptr + k0), w_max); }
        *reinterpret_cast<uint4*>(&smem.tiles.sW[ld_r][ld_k8 * 8]) = hw;

        uint4 hx0 = make_uint4(0U, 0U, 0U, 0U);
        if (x_live0) { hx0 = bf16_u4_to_fp16_u4_lean(common::load_vec<uint4>(xptr0 + k0), x_max0); }
        *reinterpret_cast<uint4*>(&smem.tiles.sX[ld_r][ld_k8 * 8]) = hx0;

        if constexpr (BN == 32) {
            uint4 hx1 = make_uint4(0U, 0U, 0U, 0U);
            if (x_live1) {
                hx1 = bf16_u4_to_fp16_u4_lean(common::load_vec<uint4>(xptr1 + k0), x_max1);
            }
            *reinterpret_cast<uint4*>(&smem.tiles.sX[16 + ld_r][ld_k8 * 8]) = hx1;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < kSliceU4; ++u) {
            const int sk_off = smem_k0 + u * 8;
            const uint4 bv   = *reinterpret_cast<const uint4*>(&smem.tiles.sW[w_r][sk_off]);
            const uint4 av   = *reinterpret_cast<const uint4*>(&smem.tiles.sX[x_r][sk_off]);
            volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
            volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
        }
        __syncthreads();
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        w_max  = max(w_max, __shfl_xor_sync(0xffffffffU, w_max, off, 16));
        x_max0 = max(x_max0, __shfl_xor_sync(0xffffffffU, x_max0, off, 16));
        if constexpr (BN == 32) {
            x_max1 = max(x_max1, __shfl_xor_sync(0xffffffffU, x_max1, off, 16));
        }
    }
    if (ld_k8 == 0) {
        s_max_w[ld_r] = w_max;
        s_max_x[ld_r] = x_max0;
        if constexpr (BN == 32) { s_max_x[16 + ld_r] = x_max1; }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tl = warp_n * 16 + qp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int rl = qp_m * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
        smem.s_acc[warp_k][tl][rl] = c[i];
    }
    __syncthreads();

    const int total_out = BN * kBM;
    float* dst_base     = scores + static_cast<std::int64_t>(sk) * tokens * padded_rows;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int tl = idx >> 4;
        const int rl = idx & 15;
        const int gt = tok0 + tl;
        const int gr = row0 + rl;
        if (gt < tokens && gr < ctrl_rows) {
            float val = 0.0F;
            if (s_x_live[tl] != 0U) {
                if (__builtin_expect(fp16_row_needs_fallback(s_max_w[rl], s_max_x[tl]), false)) {
                    const auto* wr = control + static_cast<std::int64_t>(gr) * hidden;
                    const auto* xr = x + static_cast<std::int64_t>(gt) * hidden;
                    for (int k = k_begin; k < k_end; k += 8) { val += dot8_bf16(wr + k, xr + k); }
                } else {
#pragma unroll
                    for (int s = 0; s < kSlices; ++s) { val += smem.s_acc[s][tl][rl]; }
                }
            }
            dst_base[static_cast<std::int64_t>(gt) * padded_rows + gr] = val;
        }
    }
}

// Stage 1 Thin-T Coalesced Volta HMMA.884 (BM=8, BK=256, BN=16, SplitK in {2, 4}) for tight scratch.
template <int SplitK, class Mask>
__global__ __launch_bounds__(256, 3) void router_hmma_bm8_bk256_bn16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t padded_rows,
    std::int32_t hidden, std::int32_t tokens, Mask mask) {
    static_assert(SplitK == 2 || SplitK == 4);
    constexpr int kBM      = 8;
    constexpr int kBN      = 16;
    constexpr int kBK      = 256;
    constexpr int kStride  = kBK + 8;
    constexpr int kWarps   = 8;
    constexpr int kQpK     = 2;
    constexpr int kSlices  = kWarps * kQpK;
    constexpr int kSliceU4 = (kBK / kSlices) / 8;

    union SharedBuf {
        struct {
            __align__(16) half sW[kBM][kStride];
            __align__(16) half sX[kBN][kStride];
        } tiles;
        float s_acc[kSlices][kBN][kBM + 1];
    };
    __shared__ SharedBuf smem;
    __shared__ unsigned s_max_w[kBM];
    __shared__ unsigned s_max_x[kBN];
    __shared__ std::uint8_t s_x_live[kBN];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane >> 4) << 2);
    const int qp_n = qp & 1;
    const int qp_k = qp >> 1;

    const int row0 = static_cast<int>(blockIdx.x) * kBM;
    const int sk   = static_cast<int>(blockIdx.y);
    const int tok0 = static_cast<int>(blockIdx.z) * kBN;

    if (tid < kBN) {
        const int gt  = tok0 + tid;
        s_x_live[tid] = (gt < tokens && mask.is_valid(gt, tokens)) ? 1U : 0U;
    }
    __syncthreads();

    const int k_per_sk = hidden / SplitK;
    const int k_begin  = sk * k_per_sk;
    const int k_end    = k_begin + k_per_sk;

    const int ld_r    = warp;
    const int ld_k8   = lane;
    const int gr_ld   = row0 + ld_r;
    const bool w_live = (gr_ld < ctrl_rows);
    const __nv_bfloat16* wptr =
        w_live ? (control + static_cast<std::int64_t>(gr_ld) * hidden + ld_k8 * 8) : nullptr;
    const bool x_live0 = (s_x_live[ld_r] != 0U);
    const bool x_live1 = (s_x_live[8 + ld_r] != 0U);
    const __nv_bfloat16* xptr0 =
        x_live0 ? (x + static_cast<std::int64_t>(tok0 + ld_r) * hidden + ld_k8 * 8) : nullptr;
    const __nv_bfloat16* xptr1 =
        x_live1 ? (x + static_cast<std::int64_t>(tok0 + 8 + ld_r) * hidden + ld_k8 * 8) : nullptr;

    unsigned w_max = 0U, x_max0 = 0U, x_max1 = 0U;
    const int slice   = warp * kQpK + qp_k;
    const int smem_k0 = slice * (kSliceU4 * 8);
    const int x_r     = qp_n * 8 + r;
    float c[8]{};

    for (int k0 = k_begin; k0 < k_end; k0 += kBK) {
        uint4 hw = make_uint4(0U, 0U, 0U, 0U);
        if (w_live) { hw = bf16_u4_to_fp16_u4_lean(common::load_vec<uint4>(wptr + k0), w_max); }
        *reinterpret_cast<uint4*>(&smem.tiles.sW[ld_r][ld_k8 * 8]) = hw;

        uint4 hx0 = make_uint4(0U, 0U, 0U, 0U);
        if (x_live0) { hx0 = bf16_u4_to_fp16_u4_lean(common::load_vec<uint4>(xptr0 + k0), x_max0); }
        *reinterpret_cast<uint4*>(&smem.tiles.sX[ld_r][ld_k8 * 8]) = hx0;

        uint4 hx1 = make_uint4(0U, 0U, 0U, 0U);
        if (x_live1) { hx1 = bf16_u4_to_fp16_u4_lean(common::load_vec<uint4>(xptr1 + k0), x_max1); }
        *reinterpret_cast<uint4*>(&smem.tiles.sX[8 + ld_r][ld_k8 * 8]) = hx1;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < kSliceU4; ++u) {
            const int sk_off = smem_k0 + u * 8;
            const uint4 bv   = *reinterpret_cast<const uint4*>(&smem.tiles.sW[r][sk_off]);
            const uint4 av   = *reinterpret_cast<const uint4*>(&smem.tiles.sX[x_r][sk_off]);
            volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
            volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
        }
        __syncthreads();
    }

    w_max  = common::warp_reduce_max_u32(w_max);
    x_max0 = common::warp_reduce_max_u32(x_max0);
    x_max1 = common::warp_reduce_max_u32(x_max1);
    if (lane == 0) {
        s_max_w[ld_r]     = w_max;
        s_max_x[ld_r]     = x_max0;
        s_max_x[8 + ld_r] = x_max1;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tl = qp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int rl = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        smem.s_acc[slice][tl][rl] = c[i];
    }
    __syncthreads();

    constexpr int kTotalOut = kBN * kBM;
    float* dst_base         = scores + static_cast<std::int64_t>(sk) * tokens * padded_rows;
    if (tid < kTotalOut) {
        const int tl = tid >> 3;
        const int rl = tid & 7;
        const int gt = tok0 + tl;
        const int gr = row0 + rl;
        if (gt < tokens && gr < ctrl_rows) {
            float val = 0.0F;
            if (s_x_live[tl] != 0U) {
                if (__builtin_expect(fp16_row_needs_fallback(s_max_w[rl], s_max_x[tl]), false)) {
                    const auto* wr = control + static_cast<std::int64_t>(gr) * hidden;
                    const auto* xr = x + static_cast<std::int64_t>(gt) * hidden;
                    for (int k = k_begin; k < k_end; k += 8) { val += dot8_bf16(wr + k, xr + k); }
                } else {
#pragma unroll
                    for (int s = 0; s < kSlices; ++s) { val += smem.s_acc[s][tl][rl]; }
                }
            }
            dst_base[static_cast<std::int64_t>(gt) * padded_rows + gr] = val;
        }
    }
}

// Stage 1A: General T == 1 Router GEMV (1 CTA = 8 warps per control row, arbitrary hidden).
template <class Mask>
__global__ __launch_bounds__(256) void router_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t hidden, Mask mask) {
    constexpr int kWarps = 8;
    __shared__ float s_part[kWarps];

    const int row  = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (row >= ctrl_rows || !mask.is_valid(0, 1)) { return; }

    const __nv_bfloat16* wrow = control + static_cast<std::int64_t>(row) * hidden;
    float sum                 = 0.0F;
    for (int k = static_cast<int>(threadIdx.x) * 8; k < hidden; k += 256 * 8) {
        sum += dot8_bf16(wrow + k, x + k);
    }
    sum = common::warp_reduce_sum(sum);
    if (lane == 0) { s_part[warp] = sum; }
    __syncthreads();
    if (warp == 0) {
        const float v = common::warp_reduce_sum<kWarps>(lane < kWarps ? s_part[lane] : 0.0F);
        if (lane == 0) { scores[row] = v; }
    }
}

// Stage 1B: General Small-batch Token-Tile Router (reads each control row once across MaxT tokens).
template <int MaxT, class Mask>
__global__ __launch_bounds__(256, 3) void router_token_tile_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t padded_rows,
    std::int32_t hidden, std::int32_t tokens, Mask mask) {
    constexpr int kWarps = 8;
    __shared__ float s_part[kWarps][MaxT];

    const int row   = static_cast<int>(blockIdx.x);
    const int t0    = static_cast<int>(blockIdx.y) * MaxT;
    const int t_cnt = min(MaxT, tokens - t0);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    if (row >= ctrl_rows || t_cnt <= 0) { return; }

    const __nv_bfloat16* wrow = control + static_cast<std::int64_t>(row) * hidden;
    unsigned live_mask        = 0U;
    float acc[MaxT];
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (t < t_cnt && mask.is_valid(t0 + t, tokens)) { live_mask |= (1U << t); }
        acc[t] = 0.0F;
    }

    for (int k = static_cast<int>(threadIdx.x) * 8; k < hidden; k += 256 * 8) {
        const uint4 wv = common::load_vec<uint4>(wrow + k);
        if constexpr (MaxT <= 4) {
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if (live_mask & (1U << t)) {
                    const uint4 xv = common::load_vec<uint4>(
                        x + static_cast<std::int64_t>(t0 + t) * hidden + k);
                    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                    float s         = acc[t];
                    s               = fmaf(w0.x, x0.x, s);
                    s               = fmaf(w0.y, x0.y, s);
                    s               = fmaf(w1.x, x1.x, s);
                    s               = fmaf(w1.y, x1.y, s);
                    s               = fmaf(w2.x, x2.x, s);
                    s               = fmaf(w2.y, x2.y, s);
                    s               = fmaf(w3.x, x3.x, s);
                    s               = fmaf(w3.y, x3.y, s);
                    acc[t]          = s;
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if (live_mask & (1U << t)) {
                    const uint4 xv = common::load_vec<uint4>(
                        x + static_cast<std::int64_t>(t0 + t) * hidden + k);
                    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                    float s         = acc[t];
                    s               = fmaf(w0.x, x0.x, s);
                    s               = fmaf(w0.y, x0.y, s);
                    s               = fmaf(w1.x, x1.x, s);
                    s               = fmaf(w1.y, x1.y, s);
                    s               = fmaf(w2.x, x2.x, s);
                    s               = fmaf(w2.y, x2.y, s);
                    s               = fmaf(w3.x, x3.x, s);
                    s               = fmaf(w3.y, x3.y, s);
                    acc[t]          = s;
                }
            }
        }
    }
    warp_reduce_sum_interleaved(acc);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MaxT; ++t) { s_part[warp][t] = acc[t]; }
    }
    __syncthreads();
    if (warp == 0 && lane < t_cnt) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { s += s_part[w][lane]; }
        scores[static_cast<std::int64_t>(t0 + lane) * padded_rows + row] = s;
    }
}

// Stage 1C: Native Volta HMMA.884 Prefill Router GEMM (BM=64, BN=64, BK=64, 256 threads = 8 warps).
__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_fast(uint4 raw, bool& fb) noexcept {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0xffffu;
        const unsigned hi = words[j] >> 16;
        if ((lo & 0x7fffu) > 0x4680u || (hi & 0x7fffu) > 0x4680u) { fb = true; }
        h[j] = __floats2half2_rn(__uint_as_float(lo << 16), __uint_as_float(hi << 16));
    }
    return *reinterpret_cast<const uint4*>(h);
}

template <class Mask>
__global__ __launch_bounds__(256, 3) void router_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ control,
    float* __restrict__ scores, std::int32_t ctrl_rows, std::int32_t padded_rows,
    std::int32_t hidden, std::int32_t tokens, Mask mask) {
    constexpr int kBM     = 64;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[kBN][kStride];
    __shared__ unsigned s_w_fb[kBM];
    __shared__ unsigned s_x_fb[kBN];
    __shared__ std::uint8_t s_x_live[kBN];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    const int row0   = static_cast<int>(blockIdx.x) * kBM;
    const int token0 = static_cast<int>(blockIdx.y) * kBN;

    if (tid < kBM) { s_w_fb[tid] = 0u; }
    if (tid < kBN) {
        s_x_fb[tid]   = 0u;
        const int tok = token0 + tid;
        s_x_live[tid] = (tok < tokens && mask.is_valid(tok, tokens)) ? 1u : 0u;
    }
    __syncthreads();

    const int w_r  = warp_m * 32 + qp * 8 + r;
    const int x_r0 = warp_n * 16 + r;
    const int x_r1 = x_r0 + 8;

    const int row_a = tid >> 3;
    const int row_b = (tid + 256) >> 3;
    const int k8_c  = tid & 7;

    const int gr0      = row0 + row_a;
    const int gr1      = row0 + row_b;
    const bool w_live0 = (gr0 < ctrl_rows);
    const bool w_live1 = (gr1 < ctrl_rows);
    const bool x_live0 = (s_x_live[row_a] != 0u);
    const bool x_live1 = (s_x_live[row_b] != 0u);
    const auto* w_ptr0 =
        w_live0 ? (control + static_cast<std::int64_t>(gr0) * hidden + k8_c * 8) : nullptr;
    const auto* w_ptr1 =
        w_live1 ? (control + static_cast<std::int64_t>(gr1) * hidden + k8_c * 8) : nullptr;
    const auto* x_ptr0 =
        x_live0 ? (x + static_cast<std::int64_t>(token0 + row_a) * hidden + k8_c * 8) : nullptr;
    const auto* x_ptr1 =
        x_live1 ? (x + static_cast<std::int64_t>(token0 + row_b) * hidden + k8_c * 8) : nullptr;

    unsigned w_fb0 = 0u, w_fb1 = 0u, x_fb0 = 0u, x_fb1 = 0u;
    float c0[8]{};
    float c1[8]{};
    const int k_tiles = hidden / kBK;
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt * kBK;

        {
            uint4 hv0 = make_uint4(0u, 0u, 0u, 0u);
            if (w_live0) {
                bool fb = false;
                hv0     = bf16_u4_to_fp16_u4_fast(common::load_vec<uint4>(w_ptr0 + k0), fb);
                w_fb0 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&sW[row_a][k8_c * 8]) = hv0;
        }
        {
            uint4 hv1 = make_uint4(0u, 0u, 0u, 0u);
            if (w_live1) {
                bool fb = false;
                hv1     = bf16_u4_to_fp16_u4_fast(common::load_vec<uint4>(w_ptr1 + k0), fb);
                w_fb1 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&sW[row_b][k8_c * 8]) = hv1;
        }
        {
            uint4 hx0 = make_uint4(0u, 0u, 0u, 0u);
            if (x_live0) {
                bool fb = false;
                hx0     = bf16_u4_to_fp16_u4_fast(common::load_vec<uint4>(x_ptr0 + k0), fb);
                x_fb0 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&sX[row_a][k8_c * 8]) = hx0;
        }
        {
            uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
            if (x_live1) {
                bool fb = false;
                hx1     = bf16_u4_to_fp16_u4_fast(common::load_vec<uint4>(x_ptr1 + k0), fb);
                x_fb1 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&sX[row_b][k8_c * 8]) = hx1;
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 bv  = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&sX[x_r0][s * 8]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&sX[x_r1][s * 8]);
            volta_qpn_mma(c0, av0.x, av0.y, bv.x, bv.y);
            volta_qpn_mma(c1, av1.x, av1.y, bv.x, bv.y);
            volta_qpn_mma(c0, av0.z, av0.w, bv.z, bv.w);
            volta_qpn_mma(c1, av1.z, av1.w, bv.z, bv.w);
        }
        __syncthreads();
    }

    if (w_fb0) { atomicOr(&s_w_fb[row_a], 1u); }
    if (w_fb1) { atomicOr(&s_w_fb[row_b], 1u); }
    if (x_fb0) { atomicOr(&s_x_fb[row_a], 1u); }
    if (x_fb1) { atomicOr(&s_x_fb[row_b], 1u); }
    __syncthreads();

    auto write_tile = [&](int nt, const float (&c)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local =
                warp_n * 16 + nt * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const int tok       = token0 + tok_local;
            const int row       = row0 + row_local;
            if (tok < tokens && row < ctrl_rows) {
                float val = c[i];
                if (__builtin_expect((s_w_fb[row_local] | s_x_fb[tok_local]) != 0u, false)) {
                    if (s_x_live[tok_local] != 0u) {
                        const auto* wrow = control + static_cast<std::int64_t>(row) * hidden;
                        const auto* xrow = x + static_cast<std::int64_t>(tok) * hidden;
                        float exact      = 0.0F;
                        for (int k = 0; k < hidden; k += 8) { exact += dot8_bf16(wrow + k, xrow + k); }
                        val = exact;
                    } else {
                        val = 0.0F;
                    }
                }
                scores[static_cast<std::int64_t>(tok) * padded_rows + row] = val;
            }
        }
    };
    write_tile(0, c0);
    write_tile(1, c1);
}

// Fast 5-step parallel warp argmax with exact tie-break by lower global expert ID.
__device__ __forceinline__ void warp_argmax_tiebreak(float& val, int& id) noexcept {
    if (id == INT_MAX || isnan(val)) {
        val = -CUDART_INF_F;
        id  = INT_MAX;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffU, val, offset);
        const int oi   = __shfl_xor_sync(0xffffffffU, id, offset);
        if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id  = oi;
        }
    }
}

// 14-shuffle 32-bit float network computing the exact 8th largest of 32 per-lane maxima.
__device__ __forceinline__ float warp_top8_threshold_f32(float v, int lane) noexcept {
#pragma unroll
    for (int span = 2; span <= 8; span <<= 1) {
#pragma unroll
        for (int stride = span >> 1; stride > 0; stride >>= 1) {
            const float peer = __shfl_xor_sync(0xffffffffU, v, stride);
            const bool high  = ((lane & span) == 0) == ((lane & stride) == 0);
            v                = high ? fmaxf(v, peer) : fminf(v, peer);
        }
    }
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 8));
    {
        const bool desc = ((lane & 16) == 0);
#pragma unroll
        for (int stride = 4; stride > 0; stride >>= 1) {
            const float peer = __shfl_xor_sync(0xffffffffU, v, stride);
            const bool high  = desc == ((lane & stride) == 0);
            v                = high ? fmaxf(v, peer) : fminf(v, peer);
        }
    }
    v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 16));
#pragma unroll
    for (int stride = 4; stride > 0; stride >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffU, v, stride));
    }
    return __shfl_sync(0xffffffffU, v, 0);
}

// Stage 2 Fast Path: Zero-Shuffle Rank-Sort TopKSoftmax for E=256, K=8 with SplitK in {1, 2, 4, 8}.
template <int SplitK, int WarpsPerCta, bool HasSharedGate, bool Renorm, class Mask>
__global__ __launch_bounds__(WarpsPerCta * 32, (WarpsPerCta == 1) ? 1 : 2) void
topk_softmax_256_k8_ranksort_kernel(const float* __restrict__ scores,
                                    std::int32_t* __restrict__ out_ids,
                                    float* __restrict__ out_weights,
                                    float* __restrict__ out_shared_gate, std::int32_t padded_rows,
                                    std::int32_t tokens, Mask mask) {
    __shared__ float s_val[WarpsPerCta][32];
    __shared__ int s_id[WarpsPerCta][32];
    __shared__ float s_out_val[WarpsPerCta][8];
    __shared__ int s_out_id[WarpsPerCta][8];

    const int warp = (WarpsPerCta == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (t >= tokens) { return; }

    auto* dst_ids = out_ids + static_cast<std::int64_t>(t) * 8;
    auto* dst_wts = out_weights + static_cast<std::int64_t>(t) * 8;

    if (!mask.is_valid(t, tokens)) {
        if (lane < 8) {
            dst_ids[lane] = -1;
            dst_wts[lane] = 0.0F;
        }
        if constexpr (HasSharedGate) {
            if (lane == 0 && out_shared_gate) { out_shared_gate[t] = 0.0F; }
        }
        return;
    }

    const std::int64_t sk_stride = static_cast<std::int64_t>(tokens) * padded_rows;
    const float* row0            = scores + static_cast<std::int64_t>(t) * padded_rows;

    float sh_logit = 0.0F;
    if constexpr (HasSharedGate) {
        if (lane == 8) {
#pragma unroll
            for (int sk = 0; sk < SplitK; ++sk) { sh_logit += row0[sk * sk_stride + 256]; }
        }
    }

    float4 a = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 b = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int sk = 0; sk < SplitK; ++sk) {
        const float* r  = row0 + sk * sk_stride;
        const float4 pa = *reinterpret_cast<const float4*>(r + lane * 4);
        const float4 pb = *reinterpret_cast<const float4*>(r + 128 + lane * 4);
        a.x += pa.x;
        a.y += pa.y;
        a.z += pa.z;
        a.w += pa.w;
        b.x += pb.x;
        b.y += pb.y;
        b.z += pb.z;
        b.w += pb.w;
    }
    float v[8]{
        isfinite(a.x) ? a.x : -CUDART_INF_F, isfinite(a.y) ? a.y : -CUDART_INF_F,
        isfinite(a.z) ? a.z : -CUDART_INF_F, isfinite(a.w) ? a.w : -CUDART_INF_F,
        isfinite(b.x) ? b.x : -CUDART_INF_F, isfinite(b.y) ? b.y : -CUDART_INF_F,
        isfinite(b.z) ? b.z : -CUDART_INF_F, isfinite(b.w) ? b.w : -CUDART_INF_F,
    };

    const float lmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                             fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    const float tau  = warp_top8_threshold_f32(lmax, lane);

    const bool finite_tau = isfinite(tau);
    int cnt               = 0;
    if (finite_tau ? (lmax >= tau) : isfinite(lmax)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            cnt += (finite_tau ? (v[i] >= tau) : isfinite(v[i])) ? 1 : 0;
        }
    }

    int pos   = 0;
    int total = 0;
    if (__builtin_expect(__ballot_sync(0xffffffffU, cnt > 1) == 0U, true)) {
        const unsigned m1 = __ballot_sync(0xffffffffU, cnt == 1);
        total             = __popc(m1);
        pos               = __popc(m1 & ((1U << lane) - 1U));
    } else {
        int prefix = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffU, prefix, off);
            if (lane >= off) { prefix += prev; }
        }
        total = __shfl_sync(0xffffffffU, prefix, 31);
        pos   = prefix - cnt;
    }

    int my_sel_id    = -1;
    float my_sel_val = 0.0F;

    if (__builtin_expect(total <= 32, true)) {
        if (total == 0) {
            if constexpr (HasSharedGate) {
                if (lane == 8 && out_shared_gate) { out_shared_gate[t] = 0.0F; }
            }
            if (lane < 8) {
                dst_ids[lane] = -1;
                dst_wts[lane] = 0.0F;
            }
            return;
        }
        if (__builtin_expect(total < 8, false) && lane < 8) {
            s_out_id[warp][lane]  = -1;
            s_out_val[warp][lane] = -CUDART_INF_F;
        }
        if (cnt > 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (finite_tau ? (v[i] >= tau) : isfinite(v[i])) {
                    s_val[warp][pos] = v[i];
                    s_id[warp][pos]  = ((i & 4) ? 128 : 0) + lane * 4 + (i & 3);
                    ++pos;
                }
            }
        }
        __syncwarp();
        if (lane < total) {
            const float my_v = s_val[warp][lane];
            const int my_id  = s_id[warp][lane];
            int rank         = 0;
#pragma unroll 4
            for (int j = 0; j < total; ++j) {
                const float ov = s_val[warp][j];
                const int oi   = s_id[warp][j];
                rank += (ov > my_v || (ov == my_v && oi < my_id)) ? 1 : 0;
            }
            if (rank < 8) {
                s_out_val[warp][rank] = my_v;
                s_out_id[warp][rank]  = my_id;
            }
        }
        __syncwarp();
        if (lane < 8) {
            my_sel_id  = s_out_id[warp][lane];
            my_sel_val = s_out_val[warp][lane];
        }
    } else {
        float rv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { rv[i] = v[i]; }
        for (int k = 0; k < 8; ++k) {
            float bv     = -CUDART_INF_F;
            int bid      = INT_MAX;
            const int b0 = lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (rv[i] > bv) {
                    bv  = rv[i];
                    bid = b0 + i;
                }
            }
            const int b1 = 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (rv[4 + i] > bv) {
                    bv  = rv[4 + i];
                    bid = b1 + i;
                }
            }
            float wv = bv;
            int wid  = bid;
            warp_argmax_tiebreak(wv, wid);
            if (wid == INT_MAX) { break; }
            if (lane == k) {
                my_sel_id  = wid;
                my_sel_val = wv;
            }
            if (wid == bid) {
                const int slot = ((wid >> 7) << 2) | (wid & 3);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == slot) { rv[i] = -CUDART_INF_F; }
                }
            }
        }
    }

    const int first_id = __shfl_sync(0xffffffffU, my_sel_id, 0);
    const float m      = __shfl_sync(0xffffffffU, my_sel_val, 0);

    float ex = 0.0F;
    if (first_id >= 0) {
        if (lane == 0) {
            ex = 1.0F;
        } else if (lane < 8 && my_sel_id >= 0) {
            ex = __expf(my_sel_val - m);
        }
    }
    if constexpr (HasSharedGate) {
        if (lane == 8 && out_shared_gate) {
            out_shared_gate[t] =
                (first_id >= 0 && isfinite(sh_logit)) ? fast_safe_sigmoid(sh_logit) : 0.0F;
        }
    }

    float denom = 0.0F;
    if constexpr (Renorm) {
        denom = __shfl_sync(0xffffffffU, common::warp_reduce_sum<8>(ex), 0);
    } else {
        float lsum = 0.0F;
        if (first_id >= 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (isfinite(v[i])) { lsum += __expf(v[i] - m); }
            }
        }
        denom = __shfl_sync(0xffffffffU, common::warp_reduce_sum(lsum), 0);
    }

    if (lane < 8) {
        dst_ids[lane] = (first_id >= 0) ? my_sel_id : -1;
        dst_wts[lane] =
            (first_id >= 0 && my_sel_id >= 0 && denom > 0.0F) ? __fdividef(ex, denom) : 0.0F;
    }
}

// Stage 2 General: Warp-per-token TopK selection covering all 4 policies, arbitrary E, K, and validity.
template <MoeRoutingKind Kind, int RegCap, int WarpsPerCta, bool Mixed>
__global__ __launch_bounds__(WarpsPerCta * 32, 2) void topk_select_warp_kernel(
    const float* __restrict__ scores, RoutingBias bias, float temperature,
    std::int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate, std::int32_t experts, std::int32_t padded_rows,
    std::int32_t top_k, std::int32_t tokens, bool has_shared_gate, bool renormalize,
    float scaling_factor, float eps, std::int32_t num_groups, std::int32_t top_k_groups,
    DeviceValidity validity) {
    const int warp = (WarpsPerCta == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (t >= tokens) { return; }

    auto* dst_ids = out_ids + static_cast<std::int64_t>(t) * top_k;
    auto* dst_wts = out_weights + static_cast<std::int64_t>(t) * top_k;

    if (!validity.is_valid(t, tokens)) {
        for (int k = lane; k < top_k; k += 32) {
            dst_ids[k] = -1;
            dst_wts[k] = 0.0F;
        }
        if (lane == 0 && has_shared_gate && out_shared_gate) { out_shared_gate[t] = 0.0F; }
        return;
    }

    const float* correction_bias = Mixed ? bias(t) : bias.text;
    const bool normalize =
        (Kind != MoeRoutingKind::TopKSqrtSoftplus) || (renormalize && top_k > 1);
    const float* row = scores + static_cast<std::int64_t>(t) * padded_rows;

    constexpr bool kUseReg = (RegCap > 0);
    constexpr int kRegCap  = kUseReg ? RegCap : 1;
    float r_score[kRegCap];
    float r_raw[kRegCap];

    std::uint32_t active_grp_mask = 0xFFFFFFFFU;
    if constexpr (Kind == MoeRoutingKind::GroupLimitedTopK) {
        const int gsize = experts / num_groups;
        if (num_groups <= 32) {
            float gscore = -CUDART_INF_F;
            bool gvalid  = false;
            if (lane < num_groups) {
                const int g0 = lane * gsize;
                float m1 = -CUDART_INF_F, m2 = -CUDART_INF_F;
                for (int i = 0; i < gsize; ++i) {
                    const int e       = g0 + i;
                    const float logit = row[e];
                    const float score =
                        safe_sigmoid(logit) + (correction_bias ? correction_bias[e] : 0.0F);
                    const float s = (isfinite(logit) && isfinite(score)) ? score : -CUDART_INF_F;
                    if (s > -CUDART_INF_F) {
                        gvalid = true;
                        m2     = fmaxf(m2, fminf(m1, s));
                        m1     = fmaxf(m1, s);
                    }
                }
                if (gvalid) { gscore = m1 + (m2 > -CUDART_INF_F ? m2 : 0.0F); }
            }
            active_grp_mask = 0U;
            for (int kg = 0; kg < top_k_groups; ++kg) {
                const bool elig = (lane < num_groups) && gvalid && !(active_grp_mask & (1U << lane));
                float bv        = elig ? gscore : -CUDART_INF_F;
                int bi          = elig ? lane : INT_MAX;
                warp_argmax_tiebreak(bv, bi);
                if (bi >= 0 && bi < num_groups) { active_grp_mask |= (1U << bi); }
            }
        }
    }

    if constexpr (kUseReg) {
        const int gsize = (Kind == MoeRoutingKind::GroupLimitedTopK) ? (experts / num_groups) : 1;
#pragma unroll
        for (int i = 0; i < kRegCap; ++i) {
            const int e = i * 32 + lane;
            if (e < experts) {
                const float l = row[e];
                if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
                    r_raw[i]   = isfinite(l) ? l : -CUDART_INF_F;
                    r_score[i] = r_raw[i];
                } else {
                    const float raw = route_score<Kind>(l, temperature);
                    r_raw[i]        = isfinite(l) ? raw : 0.0F;
                    float sc        = raw + (correction_bias ? correction_bias[e] : 0.0F);
                    if constexpr (Kind == MoeRoutingKind::GroupLimitedTopK) {
                        if (num_groups <= 32) {
                            const int g = e / gsize;
                            if (!(active_grp_mask & (1U << g))) { sc = -CUDART_INF_F; }
                        }
                    }
                    r_score[i] = (isfinite(l) && isfinite(sc)) ? sc : -CUDART_INF_F;
                }
            } else {
                r_raw[i]   = -CUDART_INF_F;
                r_score[i] = -CUDART_INF_F;
            }
        }
    }

    int my_sel_id    = -1;
    float my_sel_raw = 0.0F;

    if constexpr (!kUseReg) {
        for (int j = lane; j < top_k; j += 32) {
            dst_ids[j] = -1;
            dst_wts[j] = 0.0F;
        }
        __syncwarp();
    }

    for (int k = 0; k < top_k; ++k) {
        float best_v = -CUDART_INF_F;
        int best_id  = INT_MAX;

        if constexpr (kUseReg) {
#pragma unroll
            for (int i = 0; i < kRegCap; ++i) {
                const int e    = i * 32 + lane;
                const float sc = r_score[i];
                if (sc > best_v) {
                    best_v  = sc;
                    best_id = e;
                }
            }
        } else {
            const int gsize =
                (Kind == MoeRoutingKind::GroupLimitedTopK) ? (experts / num_groups) : 1;
            for (int e = lane; e < experts; e += 32) {
                bool taken = false;
                for (int p = 0; p < k; ++p) {
                    if (dst_ids[p] == e) {
                        taken = true;
                        break;
                    }
                }
                if (taken) { continue; }
                const float l = row[e];
                if (!isfinite(l)) { continue; }
                float sc = l;
                if constexpr (Kind != MoeRoutingKind::TopKSoftmax) {
                    const float raw = route_score<Kind>(l, temperature);
                    sc              = raw + (correction_bias ? correction_bias[e] : 0.0F);
                    if constexpr (Kind == MoeRoutingKind::GroupLimitedTopK) {
                        if (num_groups <= 32 && !(active_grp_mask & (1U << (e / gsize)))) {
                            continue;
                        }
                    }
                }
                if (isfinite(sc) && sc > best_v) {
                    best_v  = sc;
                    best_id = e;
                }
            }
        }

        float win_v = best_v;
        int win_id  = best_id;
        warp_argmax_tiebreak(win_v, win_id);

        if (win_id == INT_MAX) { break; }

        float win_raw = win_v;
        if constexpr (kUseReg) {
            const int w_slot = win_id >> 5;
            const bool owns  = (lane == (win_id & 31));
            if (owns) {
#pragma unroll
                for (int i = 0; i < kRegCap; ++i) {
                    if (i == w_slot) {
                        if constexpr (Kind != MoeRoutingKind::TopKSoftmax) { win_raw = r_raw[i]; }
                        r_score[i] = -CUDART_INF_F;
                    }
                }
            }
            if constexpr (Kind != MoeRoutingKind::TopKSoftmax) {
                win_raw = __shfl_sync(0xFFFFFFFFU, win_raw, win_id & 31);
            }
        } else {
            const float l = row[win_id];
            win_raw = (Kind == MoeRoutingKind::TopKSoftmax) ? l : route_score<Kind>(l, temperature);
            if (lane == 0) {
                dst_ids[k] = win_id;
                dst_wts[k] = win_raw;
            }
            __syncwarp();
        }

        if (lane == k) {
            my_sel_id  = win_id;
            my_sel_raw = win_raw;
        }
    }

    if (lane == 0 && has_shared_gate && out_shared_gate) {
        const float sl     = row[experts];
        out_shared_gate[t] = (my_sel_id >= 0 && isfinite(sl)) ? safe_sigmoid(sl) : 0.0F;
    }

    if constexpr (!kUseReg) {
        const int first_id = __shfl_sync(0xFFFFFFFFU, my_sel_id, 0);
        if (first_id < 0) { return; }
        const float m = __shfl_sync(0xFFFFFFFFU, my_sel_raw, 0);
        float sum     = 0.0F;
        if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
            if (!renormalize) {
                for (int e = lane; e < experts; e += 32) {
                    if (isfinite(row[e])) { sum += expf(row[e] - m); }
                }
            } else {
                for (int j = lane; j < top_k; j += 32) {
                    if (dst_ids[j] < 0) { break; }
                    sum += expf(dst_wts[j] - m);
                }
            }
        } else {
            for (int j = lane; j < top_k; j += 32) {
                if (dst_ids[j] < 0) { break; }
                sum += dst_wts[j];
            }
        }
        sum = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(sum), 0);
        for (int j = lane; j < top_k; j += 32) {
            if (dst_ids[j] < 0) { break; }
            if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
                dst_wts[j] = (sum > 0.0F) ? (expf(dst_wts[j] - m) / sum) : 0.0F;
            } else {
                dst_wts[j] *= weight_multiplier(sum, scaling_factor, eps, normalize);
            }
        }
        return;
    }

    if constexpr (Kind == MoeRoutingKind::TopKSoftmax) {
        const int first_id = __shfl_sync(0xFFFFFFFFU, my_sel_id, 0);
        if (first_id < 0) {
            if (lane < top_k) {
                dst_ids[lane] = -1;
                dst_wts[lane] = 0.0F;
            }
            return;
        }
        const float m = __shfl_sync(0xFFFFFFFFU, my_sel_raw, 0);
        if (renormalize) {
            const float ex    = (my_sel_id >= 0) ? expf(my_sel_raw - m) : 0.0F;
            const float denom = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(ex), 0);
            if (lane < top_k) {
                dst_ids[lane] = my_sel_id;
                dst_wts[lane] = (my_sel_id >= 0 && denom > 0.0F) ? (ex / denom) : 0.0F;
            }
        } else {
            float lsum = 0.0F;
#pragma unroll
            for (int i = 0; i < kRegCap; ++i) {
                if (isfinite(r_raw[i])) { lsum += expf(r_raw[i] - m); }
            }
            const float denom = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(lsum), 0);
            if (lane < top_k) {
                dst_ids[lane] = my_sel_id;
                dst_wts[lane] =
                    (my_sel_id >= 0 && denom > 0.0F) ? (expf(my_sel_raw - m) / denom) : 0.0F;
            }
        }
    } else {
        const float sum = __shfl_sync(
            0xFFFFFFFFU, common::warp_reduce_sum((lane < top_k && my_sel_id >= 0) ? my_sel_raw : 0.0F),
            0);
        const float inv = weight_multiplier(sum, scaling_factor, eps, normalize);
        if (lane < top_k) {
            dst_ids[lane] = my_sel_id;
            dst_wts[lane] = (my_sel_id >= 0) ? (my_sel_raw * inv) : 0.0F;
        }
    }
}

// Stage 2b: General GroupLimitedTopK warp kernel for num_groups > 32 using dynamic SMEM bitmask.
template <int WarpsPerCta, bool Mixed>
__global__ __launch_bounds__(WarpsPerCta * 32, 2) void topk_select_warp_large_groups_kernel(
    const float* __restrict__ scores, RoutingBias bias, std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights, float* __restrict__ out_shared_gate, std::int32_t experts,
    std::int32_t padded_rows, std::int32_t top_k, std::int32_t tokens, bool has_shared_gate,
    float scaling_factor, float eps, std::int32_t num_groups, std::int32_t top_k_groups,
    std::int32_t mask_words, DeviceValidity validity) {
    extern __shared__ std::uint32_t s_grp_masks[];
    const int warp = (WarpsPerCta == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * WarpsPerCta + warp;
    if (t >= tokens) { return; }

    auto* dst_ids = out_ids + static_cast<std::int64_t>(t) * top_k;
    auto* dst_wts = out_weights + static_cast<std::int64_t>(t) * top_k;

    if (!validity.is_valid(t, tokens)) {
        for (int k = lane; k < top_k; k += 32) {
            dst_ids[k] = -1;
            dst_wts[k] = 0.0F;
        }
        if (lane == 0 && has_shared_gate && out_shared_gate) { out_shared_gate[t] = 0.0F; }
        return;
    }

    const float* correction_bias = Mixed ? bias(t) : bias.text;
    const float* row             = scores + static_cast<std::int64_t>(t) * padded_rows;
    std::uint32_t* my_mask       = s_grp_masks + warp * mask_words;
    for (int w = lane; w < mask_words; w += 32) { my_mask[w] = 0U; }
    __syncwarp();

    const int gsize = experts / num_groups;
    for (int kg = 0; kg < top_k_groups; ++kg) {
        float bv = -CUDART_INF_F;
        int bi   = INT_MAX;
        for (int g = lane; g < num_groups; g += 32) {
            if (my_mask[g >> 5] & (1U << (g & 31))) { continue; }
            const int g0 = g * gsize;
            float m1 = -CUDART_INF_F, m2 = -CUDART_INF_F;
            bool gvalid = false;
            for (int i = 0; i < gsize; ++i) {
                const int e       = g0 + i;
                const float logit = row[e];
                const float score =
                    safe_sigmoid(logit) + (correction_bias ? correction_bias[e] : 0.0F);
                const float s = (isfinite(logit) && isfinite(score)) ? score : -CUDART_INF_F;
                if (s > -CUDART_INF_F) {
                    gvalid = true;
                    m2     = fmaxf(m2, fminf(m1, s));
                    m1     = fmaxf(m1, s);
                }
            }
            if (gvalid) {
                const float gs = m1 + (m2 > -CUDART_INF_F ? m2 : 0.0F);
                if (gs > bv || (gs == bv && g < bi)) {
                    bv = gs;
                    bi = g;
                }
            }
        }
        warp_argmax_tiebreak(bv, bi);
        if (lane == 0 && bi >= 0 && bi < num_groups) { my_mask[bi >> 5] |= (1U << (bi & 31)); }
        __syncwarp();
    }

    for (int j = lane; j < top_k; j += 32) {
        dst_ids[j] = -1;
        dst_wts[j] = 0.0F;
    }
    __syncwarp();

    int first_id = -1;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -CUDART_INF_F;
        int best_id  = INT_MAX;
        for (int e = lane; e < experts; e += 32) {
            const int g = e / gsize;
            if (!(my_mask[g >> 5] & (1U << (g & 31)))) { continue; }
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (dst_ids[p] == e) {
                    taken = true;
                    break;
                }
            }
            if (taken) { continue; }
            const float l = row[e];
            if (!isfinite(l)) { continue; }
            const float raw = safe_sigmoid(l);
            const float sc  = raw + (correction_bias ? correction_bias[e] : 0.0F);
            if (isfinite(sc) && (sc > best_v || (sc == best_v && e < best_id))) {
                best_v  = sc;
                best_id = e;
            }
        }
        float win_v = best_v;
        int win_id  = best_id;
        warp_argmax_tiebreak(win_v, win_id);
        if (win_id == INT_MAX) { break; }
        if (k == 0) { first_id = win_id; }
        const float win_raw = safe_sigmoid(row[win_id]);
        if (lane == 0) {
            dst_ids[k] = win_id;
            dst_wts[k] = win_raw;
        }
        __syncwarp();
    }

    if (lane == 0 && has_shared_gate && out_shared_gate) {
        const float sl     = row[experts];
        out_shared_gate[t] = (first_id >= 0 && isfinite(sl)) ? safe_sigmoid(sl) : 0.0F;
    }

    if (first_id < 0) { return; }
    float sum = 0.0F;
    for (int j = lane; j < top_k; j += 32) {
        if (dst_ids[j] < 0) { break; }
        sum += dst_wts[j];
    }
    sum            = __shfl_sync(0xFFFFFFFFU, common::warp_reduce_sum(sum), 0);
    const float wm = weight_multiplier(sum, scaling_factor, eps, true);
    for (int j = lane; j < top_k; j += 32) {
        if (dst_ids[j] < 0) { break; }
        dst_wts[j] *= wm;
    }
}

template <int SplitK, class Mask>
void launch_topk_256_k8_ranksort(const float* scores, std::int32_t* out_ids, float* out_weights,
                                 float* out_shared_gate, std::int32_t padded_rows,
                                 std::int32_t tokens, bool has_shared_gate, bool renormalize,
                                 Mask mask, cudaStream_t stream) {
    auto dispatch_flags = [&]<int Wpc>() {
        const unsigned blocks = static_cast<unsigned>((tokens + Wpc - 1) / Wpc);
        const unsigned th     = static_cast<unsigned>(Wpc * 32);
        if (has_shared_gate) {
            if (renormalize) {
                topk_softmax_256_k8_ranksort_kernel<SplitK, Wpc, true, true, Mask>
                    <<<blocks, th, 0, stream>>>(scores, out_ids, out_weights, out_shared_gate,
                                                padded_rows, tokens, mask);
            } else {
                topk_softmax_256_k8_ranksort_kernel<SplitK, Wpc, true, false, Mask>
                    <<<blocks, th, 0, stream>>>(scores, out_ids, out_weights, out_shared_gate,
                                                padded_rows, tokens, mask);
            }
        } else {
            if (renormalize) {
                topk_softmax_256_k8_ranksort_kernel<SplitK, Wpc, false, true, Mask>
                    <<<blocks, th, 0, stream>>>(scores, out_ids, out_weights, out_shared_gate,
                                                padded_rows, tokens, mask);
            } else {
                topk_softmax_256_k8_ranksort_kernel<SplitK, Wpc, false, false, Mask>
                    <<<blocks, th, 0, stream>>>(scores, out_ids, out_weights, out_shared_gate,
                                                padded_rows, tokens, mask);
            }
        }
    };
    if constexpr (SplitK == 1) {
        if (tokens <= 32) {
            dispatch_flags.template operator()<1>();
        } else {
            dispatch_flags.template operator()<4>();
        }
    } else {
        dispatch_flags.template operator()<1>();
    }
}

template <bool Mixed>
void dispatch_routes(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                     const __nv_bfloat16* control, RoutingBias bias, std::int32_t* out_ids,
                     float* out_weights, float* out_shared_gate, DeviceValidity validity,
                     float* scratch_scores, cudaStream_t stream, std::int32_t max_split_k) {
    const std::int32_t ctrl_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    const std::int32_t padded_rows =
        static_cast<std::int32_t>(common::moe_align_up(static_cast<std::size_t>(ctrl_rows), 16));
    const bool fast_softmax_256_k8 =
        (spec.kind == MoeRoutingKind::TopKSoftmax && spec.experts == 256 && spec.top_k == 8);
    const bool has_validity = (validity.valid_columns != nullptr || validity.active_limit != nullptr);

    std::int32_t used_split_k = 1;

    auto launch_scores = [&](auto mask) {
        if (tokens <= 8 && spec.hidden == 2048) {
            if (tokens == 1) {
                router_tile_h2048_kernel<1><<<static_cast<unsigned>(ctrl_rows), 256, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, tokens, mask);
            } else if (tokens <= 4) {
                router_tile_h2048_kernel<4><<<static_cast<unsigned>(ctrl_rows), 256, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, tokens, mask);
            } else {
                router_tile_h2048_kernel<8><<<static_cast<unsigned>(ctrl_rows), 256, 0, stream>>>(
                    x, control, scratch_scores, ctrl_rows, padded_rows, tokens, mask);
            }
            return;
        }
        if (fast_softmax_256_k8 && tokens >= 9 && tokens <= 64) {
            if (tokens <= 16) {
                if (max_split_k >= 8 && (spec.hidden % (8 * 128)) == 0) {
                    const dim3 grid(static_cast<unsigned>((ctrl_rows + 15) / 16), 8U, 1U);
                    router_hmma_bm16_bk128_kernel<16, 8><<<grid, 256, 0, stream>>>(
                        x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens,
                        mask);
                    used_split_k = 8;
                    return;
                }
                if (max_split_k >= 4 && (spec.hidden % (4 * 256)) == 0) {
                    const dim3 grid(static_cast<unsigned>((ctrl_rows + 7) / 8), 4U, 1U);
                    router_hmma_bm8_bk256_bn16_kernel<4><<<grid, 256, 0, stream>>>(
                        x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens,
                        mask);
                    used_split_k = 4;
                    return;
                }
                if (max_split_k >= 2 && (spec.hidden % (2 * 256)) == 0) {
                    const dim3 grid(static_cast<unsigned>((ctrl_rows + 7) / 8), 2U, 1U);
                    router_hmma_bm8_bk256_bn16_kernel<2><<<grid, 256, 0, stream>>>(
                        x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens,
                        mask);
                    used_split_k = 2;
                    return;
                }
            } else {
                const unsigned n_blocks = static_cast<unsigned>((tokens + 31) / 32);
                if (max_split_k >= 8 && tokens <= 32 && (spec.hidden % (8 * 128)) == 0) {
                    const dim3 grid(static_cast<unsigned>((ctrl_rows + 15) / 16), 8U, 1U);
                    router_hmma_bm16_bk128_kernel<32, 8><<<grid, 256, 0, stream>>>(
                        x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens,
                        mask);
                    used_split_k = 8;
                    return;
                }
                if (max_split_k >= 4 && (spec.hidden % (4 * 128)) == 0) {
                    const dim3 grid(static_cast<unsigned>((ctrl_rows + 15) / 16), 4U, n_blocks);
                    router_hmma_bm16_bk128_kernel<32, 4><<<grid, 256, 0, stream>>>(
                        x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens,
                        mask);
                    used_split_k = 4;
                    return;
                }
                if (max_split_k >= 2 && (spec.hidden % (2 * 256)) == 0) {
                    const dim3 grid(static_cast<unsigned>((ctrl_rows + 7) / 8), 2U,
                                    static_cast<unsigned>((tokens + 15) / 16));
                    router_hmma_bm8_bk256_bn16_kernel<2><<<grid, 256, 0, stream>>>(
                        x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens,
                        mask);
                    used_split_k = 2;
                    return;
                }
            }
        }
        if (tokens == 1) {
            router_gemv_t1_kernel<<<static_cast<unsigned>(ctrl_rows), 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, spec.hidden, mask);
        } else if (tokens <= 4) {
            router_token_tile_kernel<4><<<static_cast<unsigned>(ctrl_rows), 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
        } else if (tokens <= 64 || (spec.hidden % 64) != 0) {
            const dim3 grid(static_cast<unsigned>(ctrl_rows),
                            static_cast<unsigned>((tokens + 7) / 8));
            router_token_tile_kernel<8><<<grid, 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
        } else {
            const dim3 grid(static_cast<unsigned>((ctrl_rows + 63) / 64),
                            static_cast<unsigned>((tokens + 63) / 64));
            router_hmma_kernel<<<grid, 256, 0, stream>>>(
                x, control, scratch_scores, ctrl_rows, padded_rows, spec.hidden, tokens, mask);
        }
    };

    if (has_validity) {
        launch_scores(validity);
    } else {
        launch_scores(DenseTokens{});
    }
    CUDA_CHECK(cudaGetLastError());

    if (fast_softmax_256_k8) {
        auto launch_fast_s2 = [&](auto mask) {
            switch (used_split_k) {
            case 8:
                launch_topk_256_k8_ranksort<8>(scratch_scores, out_ids, out_weights, out_shared_gate,
                                               padded_rows, tokens, spec.has_shared_gate,
                                               spec.renormalize, mask, stream);
                break;
            case 4:
                launch_topk_256_k8_ranksort<4>(scratch_scores, out_ids, out_weights, out_shared_gate,
                                               padded_rows, tokens, spec.has_shared_gate,
                                               spec.renormalize, mask, stream);
                break;
            case 2:
                launch_topk_256_k8_ranksort<2>(scratch_scores, out_ids, out_weights, out_shared_gate,
                                               padded_rows, tokens, spec.has_shared_gate,
                                               spec.renormalize, mask, stream);
                break;
            default:
                launch_topk_256_k8_ranksort<1>(scratch_scores, out_ids, out_weights, out_shared_gate,
                                               padded_rows, tokens, spec.has_shared_gate,
                                               spec.renormalize, mask, stream);
                break;
            }
        };
        if (has_validity) {
            launch_fast_s2(validity);
        } else {
            launch_fast_s2(DenseTokens{});
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    auto launch_topk = [&]<MoeRoutingKind K>() {
        auto go = [&]<int RegCap>() {
            if (tokens <= 16) {
                topk_select_warp_kernel<K, RegCap, 1, Mixed>
                    <<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
                        scratch_scores, bias, spec.gate_temperature, out_ids, out_weights,
                        out_shared_gate, spec.experts, padded_rows, spec.top_k, tokens,
                        spec.has_shared_gate, spec.renormalize, spec.scaling_factor,
                        spec.normalization_epsilon, spec.num_groups, spec.top_k_groups, validity);
            } else {
                const unsigned blocks = static_cast<unsigned>((tokens + 3) / 4);
                topk_select_warp_kernel<K, RegCap, 4, Mixed><<<blocks, 128, 0, stream>>>(
                    scratch_scores, bias, spec.gate_temperature, out_ids, out_weights,
                    out_shared_gate, spec.experts, padded_rows, spec.top_k, tokens,
                    spec.has_shared_gate, spec.renormalize, spec.scaling_factor,
                    spec.normalization_epsilon, spec.num_groups, spec.top_k_groups, validity);
            }
        };
        if (spec.top_k > 32 || spec.experts > 512) {
            go.template operator()<0>();
        } else if (spec.experts <= 256) {
            go.template operator()<8>();
        } else {
            go.template operator()<16>();
        }
    };

    switch (spec.kind) {
    case MoeRoutingKind::TopKSoftmax:
        launch_topk.template operator()<MoeRoutingKind::TopKSoftmax>();
        break;
    case MoeRoutingKind::TopKSigmoid:
        launch_topk.template operator()<MoeRoutingKind::TopKSigmoid>();
        break;
    case MoeRoutingKind::GroupLimitedTopK:
        if (spec.num_groups > 32) {
            const std::int32_t mask_words = (spec.num_groups + 31) / 32;
            const std::size_t smem_1 =
                static_cast<std::size_t>(mask_words) * sizeof(std::uint32_t);
            constexpr std::size_t kMaxDefaultSmem = 48U * 1024U;
            if (smem_1 > kMaxDefaultSmem) {
                throw std::invalid_argument(
                    "v100 router: GroupLimitedTopK num_groups exceeds shared memory mask limit");
            }
            if (tokens <= 16 || 4U * smem_1 > kMaxDefaultSmem) {
                topk_select_warp_large_groups_kernel<1, Mixed>
                    <<<static_cast<unsigned>(tokens), 32, smem_1, stream>>>(
                        scratch_scores, bias, out_ids, out_weights, out_shared_gate, spec.experts,
                        padded_rows, spec.top_k, tokens, spec.has_shared_gate, spec.scaling_factor,
                        spec.normalization_epsilon, spec.num_groups, spec.top_k_groups, mask_words,
                        validity);
            } else {
                const unsigned blocks = static_cast<unsigned>((tokens + 3) / 4);
                topk_select_warp_large_groups_kernel<4, Mixed>
                    <<<blocks, 128, 4U * smem_1, stream>>>(
                        scratch_scores, bias, out_ids, out_weights, out_shared_gate, spec.experts,
                        padded_rows, spec.top_k, tokens, spec.has_shared_gate, spec.scaling_factor,
                        spec.normalization_epsilon, spec.num_groups, spec.top_k_groups, mask_words,
                        validity);
            }
        } else {
            launch_topk.template operator()<MoeRoutingKind::GroupLimitedTopK>();
        }
        break;
    case MoeRoutingKind::TopKSqrtSoftplus:
        launch_topk.template operator()<MoeRoutingKind::TopKSqrtSoftplus>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_route_tokens(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                         const MoeRoutingInputs& weights, std::int32_t* out_ids,
                         float* out_weights, float* out_shared_gate, DeviceValidity validity,
                         float* scratch_scores, cudaStream_t stream, std::int32_t max_split_k) {
    const auto* control = static_cast<const __nv_bfloat16*>(
        weights.control.qdata ? weights.control.qdata : weights.control.payload);
    const RoutingBias bias{
        weights.correction_bias.data ? static_cast<const float*>(weights.correction_bias.data)
                                     : nullptr,
        weights.correction_bias_vl.data ? static_cast<const float*>(weights.correction_bias_vl.data)
                                        : nullptr,
        weights.image_token_mask.data
            ? static_cast<const std::uint8_t*>(weights.image_token_mask.data)
            : nullptr,
    };
    const bool mixed = (bias.image != nullptr && bias.mask != nullptr);
    if (mixed) {
        dispatch_routes<true>(x, tokens, spec, control, bias, out_ids, out_weights, out_shared_gate,
                              validity, scratch_scores, stream, max_split_k);
    } else {
        dispatch_routes<false>(x, tokens, spec, control, bias, out_ids, out_weights,
                               out_shared_gate, validity, scratch_scores, stream, max_split_k);
    }
}

} // namespace ninfer::ops::v100::moe
