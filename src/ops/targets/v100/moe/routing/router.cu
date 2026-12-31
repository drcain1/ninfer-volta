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

// Stage 1A: Ultra-low-latency T == 1 Router GEMV (1 CTA = 8 warps per control row).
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

// Stage 1B: Small-batch Token-Tile Router (reads each control row once across MaxT tokens).
template <int MaxT, class Mask>
__global__ __launch_bounds__(256) void router_token_tile_kernel(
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
        const uint4 wv  = common::load_vec<uint4>(wrow + k);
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
    }
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        const float s = common::warp_reduce_sum(acc[t]);
        if (lane == 0) { s_part[warp][t] = s; }
    }
    __syncthreads();
    if (warp == 0 && lane < t_cnt) {
        float s = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { s += s_part[w][lane]; }
        scores[static_cast<std::int64_t>(t0 + lane) * padded_rows + row] = s;
    }
}

// Stage 1C: Native Volta HMMA.884 Router GEMM (BM=64, BN=64, BK=64, 256 threads = 8 warps).
// Uses direct BF16->FP16 conversion with fast non-finite/overflow fallback only (zero fallback on
// normal LLM activations, exact FP32 fallback on NaN/Inf or |v| > 16384).
__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_fast(uint4 raw, bool& fb) noexcept {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0xffffu;
        const unsigned hi = words[j] >> 16;
        // Fallback only on NaN/Inf or magnitude > 16384 (BF16 abs > 0x4680 -> risk of FP16 overflow).
        // Subnormal/small values (< 2^-14) round cleanly to FP16 subnormal or 0 (< 6e-8 error).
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
    constexpr int kStride = kBK + 8; // 72 halves: 16B aligned, bank-conflict-free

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
    const int warp_m = warp & 1;  // 0: rows 0..31, 1: rows 32..63
    const int warp_n = warp >> 1; // 0..3: tokens 0..15, 16..31, 32..47, 48..63 (2 N-tiles/warp!)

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

    const int row_a = tid >> 3;         // 0..31
    const int row_b = (tid + 256) >> 3; // 32..63
    const int k8_c  = tid & 7;          // 0..7

    const int gr0        = row0 + row_a;
    const int gr1        = row0 + row_b;
    const bool w_live0   = (gr0 < ctrl_rows);
    const bool w_live1   = (gr1 < ctrl_rows);
    const bool x_live0   = (s_x_live[row_a] != 0u);
    const bool x_live1   = (s_x_live[row_b] != 0u);
    const auto* w_ptr0   = w_live0 ? (control + static_cast<std::int64_t>(gr0) * hidden + k8_c * 8) : nullptr;
    const auto* w_ptr1   = w_live1 ? (control + static_cast<std::int64_t>(gr1) * hidden + k8_c * 8) : nullptr;
    const auto* x_ptr0   = x_live0 ? (x + static_cast<std::int64_t>(token0 + row_a) * hidden + k8_c * 8) : nullptr;
    const auto* x_ptr1   = x_live1 ? (x + static_cast<std::int64_t>(token0 + row_b) * hidden + k8_c * 8) : nullptr;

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

    // Reduce fallback flags once after K-loop (zero atomicOr inside hot loop!)
    if (w_fb0) { atomicOr(&s_w_fb[row_a], 1u); }
    if (w_fb1) { atomicOr(&s_w_fb[row_b], 1u); }
    if (x_fb0) { atomicOr(&s_x_fb[row_a], 1u); }
    if (x_fb1) { atomicOr(&s_x_fb[row_b], 1u); }
    __syncthreads();

    auto write_tile = [&](int nt, const float (&c)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 16 + nt * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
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

// Warp-level argmax with deterministic tie-break by lower global expert ID (SM70-clean).
__device__ __forceinline__ void warp_argmax_tiebreak(float& val, int& id) noexcept {
    const unsigned key  = (id == INT_MAX) ? 0U : common::ordered_score_bits(val);
    const unsigned best = common::warp_reduce_max_u32(key);
    id                  = common::warp_reduce_min_s32((key == best && id != INT_MAX) ? id : INT_MAX);
    val = (id == INT_MAX) ? -CUDART_INF_F : __shfl_sync(0xffffffffU, val, id & 31);
}

// Stage 2: Warp-per-token TopK selection covering all 4 policies, arbitrary E, K, and validity.
template <MoeRoutingKind Kind, int RegCap, int WarpsPerCta, bool Mixed>
__global__ __launch_bounds__(WarpsPerCta * 32) void topk_select_warp_kernel(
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
            win_raw       = (Kind == MoeRoutingKind::TopKSoftmax) ? l : route_score<Kind>(l, temperature);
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
__global__ __launch_bounds__(WarpsPerCta * 32) void topk_select_warp_large_groups_kernel(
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

template <bool Mixed>
void dispatch_routes(const __nv_bfloat16* x, std::int32_t tokens, const MoeRoutingSpec& spec,
                     const __nv_bfloat16* control, RoutingBias bias, std::int32_t* out_ids,
                     float* out_weights, float* out_shared_gate, DeviceValidity validity,
                     float* scratch_scores, cudaStream_t stream) {
    const std::int32_t ctrl_rows =
        spec.experts + ((spec.kind == MoeRoutingKind::TopKSoftmax && spec.has_shared_gate) ? 1 : 0);
    const std::int32_t padded_rows =
        static_cast<std::int32_t>(common::moe_align_up(static_cast<std::size_t>(ctrl_rows), 16));

    auto launch_scores = [&](auto mask) {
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

    if (validity.valid_columns || validity.active_limit) {
        launch_scores(validity);
    } else {
        launch_scores(DenseTokens{});
    }
    CUDA_CHECK(cudaGetLastError());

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
                         float* scratch_scores, cudaStream_t stream) {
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
                              validity, scratch_scores, stream);
    } else {
        dispatch_routes<false>(x, tokens, spec, control, bias, out_ids, out_weights,
                               out_shared_gate, validity, scratch_scores, stream);
    }
}

} // namespace ninfer::ops::v100::moe
