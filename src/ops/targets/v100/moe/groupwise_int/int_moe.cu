#include "targets/v100/moe/groupwise_int/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/moe/core/volta_tile.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::v100::moe {
namespace {

enum class IntMode : int {
    Q4 = 0,
    Q5 = 1,
    Q6 = 2,
    Q8 = 3,
};

[[nodiscard]] IntMode classify_int_mode(QType qt) {
    switch (qt) {
    case QType::Q4_G64_FP16:
        return IntMode::Q4;
    case QType::Q5_G64_FP16:
        return IntMode::Q5;
    case QType::Q6_G64_FP16:
        return IntMode::Q6;
    case QType::Q8_G32_FP16:
        return IntMode::Q8;
    default:
        throw std::invalid_argument("v100 int moe: unsupported groupwise INT QType");
    }
}

template <class Fn>
void dispatch_int_mode(IntMode mode, Fn&& fn) {
    switch (mode) {
    case IntMode::Q4:
        fn.template operator()<IntMode::Q4>();
        return;
    case IntMode::Q5:
        fn.template operator()<IntMode::Q5>();
        return;
    case IntMode::Q6:
        fn.template operator()<IntMode::Q6>();
        return;
    case IntMode::Q8:
        fn.template operator()<IntMode::Q8>();
        return;
    }
}

// RowSplit storage pads columns to multiples of 128 (weight_view.cpp).
template <IntMode Mode>
__device__ __forceinline__ int int_row_stride_groups(int k_dim) noexcept {
    const int padded_k = (k_dim + 127) & ~127;
    if constexpr (Mode == IntMode::Q8) {
        return padded_k >> 5;
    } else {
        return padded_k >> 6;
    }
}

template <IntMode Mode>
__device__ __forceinline__ void decode_int8_unscaled_and_scale(
    const ResolvedExpertMatrix& mat, int row, int k0, int stride_g, float (&w)[8],
    float& scale_out) noexcept {
    if constexpr (Mode == IntMode::Q4) {
        const int g           = k0 >> 6;
        const int lane_in_g   = (k0 & 63) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * stride_g + g;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(mat.codes + gi * 32 + lane_in_g * 4);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(mat.scales + gi * 2);
        common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w);
        scale_out = __half2float(__ushort_as_half(sb));
    } else if constexpr (Mode == IntMode::Q5) {
        const int g           = k0 >> 6;
        const int lane_in_g   = (k0 & 63) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * stride_g + g;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(mat.codes + gi * 32 + lane_in_g * 4);
        const std::uint8_t hb  = static_cast<std::uint8_t>(mat.high[gi * 8 + lane_in_g]);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(mat.scales + gi * 2);
        common::Q5SimtDecodeAtom::decode_eight_unscaled(packed, hb, w);
        scale_out = __half2float(__ushort_as_half(sb));
    } else if constexpr (Mode == IntMode::Q6) {
        const int g           = k0 >> 6;
        const int lane_in_g   = (k0 & 63) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * stride_g + g;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(mat.codes + gi * 32 + lane_in_g * 4);
        const std::uint16_t hb =
            *reinterpret_cast<const std::uint16_t*>(mat.high + gi * 16 + lane_in_g * 2);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(mat.scales + gi * 2);
        common::Q6SimtDecodeAtom::decode_eight_unscaled(packed, hb, w);
        scale_out = __half2float(__ushort_as_half(sb));
    } else {
        const int g           = k0 >> 5;
        const int lane_in_g   = (k0 & 31) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * stride_g + g;
        const uint2 raw =
            *reinterpret_cast<const uint2*>(mat.codes + gi * 32 + lane_in_g * 8);
        const auto* c          = reinterpret_cast<const std::int8_t*>(&raw);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(mat.scales + gi * 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) { w[j] = static_cast<float>(c[j]); }
        scale_out = __half2float(__ushort_as_half(sb));
    }
}

// ============================================================================
// Small-T Direct-Route Groupwise INT Decode (T <= 8)
// ============================================================================
template <IntMode Mode, class Act>
__global__ __launch_bounds__(128, 8) void int_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t j = static_cast<std::int32_t>(blockIdx.y);
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || j >= top_k || !validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }

    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = 0.0F; }
        return;
    }

    const int stride_g      = int_row_stride_groups<Mode>(hidden);
    const std::int32_t urow = row + intermediate;
    const auto* xt          = x + static_cast<std::int64_t>(t) * hidden;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (int k = lane * 8; k < hidden; k += 256) {
        const uint4 raw_x = common::load_vec<uint4>(xt + k);
        const float2 x0   = common::bf16x2_bits_to_float2(raw_x.x);
        const float2 x1   = common::bf16x2_bits_to_float2(raw_x.y);
        const float2 x2   = common::bf16x2_bits_to_float2(raw_x.z);
        const float2 x3   = common::bf16x2_bits_to_float2(raw_x.w);
        const float xv[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};

        float gw[8], uw[8];
        float gs = 0.0F, us = 0.0F;
        decode_int8_unscaled_and_scale<Mode>(mat, row, k, stride_g, gw, gs);
        decode_int8_unscaled_and_scale<Mode>(mat, urow, k, stride_g, uw, us);

        float dg = 0.0F;
        float du = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dg = fmaf(gw[i], xv[i], dg);
            du = fmaf(uw[i], xv[i], du);
        }
        g_acc = fmaf(gs, dg, g_acc);
        u_acc = fmaf(us, du, u_acc);
    }

    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = act(g_acc, u_acc); }
}

template <IntMode Mode, int kWarps, int Rows>
__global__ __launch_bounds__(kWarps * 32, 3) void int_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (static_cast<int>(threadIdx.x) < Rows) {
            const std::int32_t hr = row0 + static_cast<std::int32_t>(threadIdx.x);
            if (hr < hidden) {
                store_inactive(static_cast<std::int64_t>(t) * hidden + hr, residual, out, out_dtype,
                               epilogue);
            }
        }
        return;
    }

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int valid_rows = min(Rows, hidden - row0);
    const int stride_g   = int_row_stride_groups<Mode>(intermediate);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = 0.0F; }
    }

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }

        const float* mt   = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff = route_weights[a];

        float acc[Rows]{};
        for (int k = lane * 8; k < intermediate; k += 256) {
            const float4 m0   = common::load_vec<float4>(mt + k);
            const float4 m1   = common::load_vec<float4>(mt + k + 4);
            const float xv[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (r < valid_rows) {
                    float dw[8];
                    float ds = 0.0F;
                    decode_int8_unscaled_and_scale<Mode>(mat, row0 + r, k, stride_g, dw, ds);
                    float d = 0.0F;
#pragma unroll
                    for (int i = 0; i < 8; ++i) { d = fmaf(dw[i], xv[i], d); }
                    acc[r] = fmaf(ds, d, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float dot = common::warp_reduce_sum(acc[r]);
            if (lane == 0) { s_partial[warp][r] += dot * coeff; }
        }
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < Rows) {
        const std::int32_t hr = row0 + static_cast<std::int32_t>(threadIdx.x);
        if (hr < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            store_epilogue_elem(static_cast<std::int64_t>(t) * hidden + hr, sum, shared_out,
                                shared_coeff, t, residual, out, out_dtype, epilogue);
        }
    }
}

// ============================================================================
// Grouped Volta HMMA.884 Groupwise INT (BK = 32 -> 1 exact scale per row & per token!)
// ============================================================================
template <IntMode Mode, int Stride>
__device__ __forceinline__ void stage_int_w_64x32(
    const ResolvedExpertMatrix& mat, int row0_lo, int row0_hi, int lim_lo, int lim_hi, int k0,
    int k_dim, int stride_g, half (&sW)[64][Stride], float (&s_w_sc)[64], int tid) noexcept {
    const int lr    = tid >> 2; // 0..63
    const int sub   = tid & 3;  // 0..3 -> 8 elems each = 32 elems
    const int c0    = sub * 8;
    const int gr    = (lr < 32) ? (row0_lo + lr) : (row0_hi + (lr - 32));
    const int limit = (lr < 32) ? lim_lo : lim_hi;
    if (gr < limit && k0 + c0 < k_dim) {
        float w[8];
        float sc = 0.0F;
        decode_int8_unscaled_and_scale<Mode>(mat, gr, k0 + c0, stride_g, w, sc);
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { h[j] = __floats2half2_rn(w[2 * j], w[2 * j + 1]); }
        *reinterpret_cast<uint4*>(&sW[lr][c0]) = *reinterpret_cast<const uint4*>(h);
        if (sub == 0) { s_w_sc[lr] = sc; }
    } else {
        *reinterpret_cast<uint4*>(&sW[lr][c0]) = make_uint4(0u, 0u, 0u, 0u);
        if (sub == 0) { s_w_sc[lr] = 0.0F; }
    }
}

template <int Stride>
__device__ __forceinline__ void stage_int_bf16_32x32_scaled(
    const __nv_bfloat16* __restrict__ src_row_ptr, bool live, int k0, int k_dim,
    half (&sX)[32][Stride], float (&s_x_inv)[32], int tid) noexcept {
    const int tok = tid >> 3;
    const int sub = tid & 7;
    const int c0  = sub * 4;

    float v[4]{};
    float mx = 0.0F;
    if (live && k0 + c0 < k_dim) {
        const uint2 raw = common::load_vec<uint2>(src_row_ptr + k0 + c0);
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
    }
    if (!live || mx == 0.0F || !isfinite(mx)) {
        if (sub == 0) { s_x_inv[tok] = 0.0F; }
        *reinterpret_cast<uint2*>(&sX[tok][c0]) = make_uint2(0u, 0u);
        return;
    }
    const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
    const int shift       = max(-120, min(120, 8 - exp_max));
    const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
    if (sub == 0) { s_x_inv[tok] = inv_scale; }
    __align__(8) half2 h[2];
    h[0]                                    = __floats2half2_rn(v[0] * scale, v[1] * scale);
    h[1]                                    = __floats2half2_rn(v[2] * scale, v[3] * scale);
    *reinterpret_cast<uint2*>(&sX[tok][c0]) = *reinterpret_cast<const uint2*>(h);
}

template <IntMode Mode, class Act>
__global__ __launch_bounds__(256, 4) void int_grouped_gate_up_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    GroupedRoutingBuffers grp, Act act, __nv_bfloat16* __restrict__ mid_bf16, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[32][kStride];
        } st;
        float out[32][kBM];
    } __shared__ smem;
    __shared__ float s_w_sc[kBM];
    __shared__ float s_x_inv[32];
    __shared__ std::int32_t s_tok[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (intermediate + 31) / 32;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;
    const int stride_g  = int_row_stride_groups<Mode>(hidden);

    const int w_r   = warp_m * 32 + qp * 8 + r;
    const int x_r   = warp_n * 8 + r;
    const int x_tok = tid >> 3;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * 32;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(gu_bank, expert);

        if (tid < 32) { s_tok[tid] = (tid < count) ? grp.sorted_tokens[p0 + tid] : -1; }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 32; idx += 256) {
                const int tl  = idx >> 5;
                const int rl  = idx & 31;
                const int row = row0 + rl;
                if (row < intermediate) {
                    mid_bf16[static_cast<std::int64_t>(p0 + tl) * intermediate + row] =
                        __float2bfloat16_rn(0.0F);
                }
            }
            __syncthreads();
            continue;
        }

        const int my_tok = s_tok[x_tok];
        const __nv_bfloat16* x_row_ptr =
            (my_tok >= 0) ? (x + static_cast<std::int64_t>(my_tok) * hidden) : nullptr;

        float c[8]{};
        for (int k0 = 0; k0 < hidden; k0 += kBK) {
            stage_int_w_64x32<Mode>(mat, row0, row0 + intermediate, intermediate, 2 * intermediate,
                                    k0, hidden, stride_g, smem.st.w, s_w_sc, tid);
            stage_int_bf16_32x32_scaled(x_row_ptr, my_tok >= 0, k0, hidden, smem.st.x, s_x_inv,
                                        tid);
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&smem.st.x[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_scaled(c, g_acc, s_w_sc[w_r], s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local            = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local            = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            smem.out[tok_local][row_local] = c[i];
        }
        __syncthreads();

        for (int idx = tid; idx < count * 32; idx += 256) {
            const int tl  = idx >> 5;
            const int rl  = idx & 31;
            const int row = row0 + rl;
            if (row < intermediate) {
                const float val = act(smem.out[tl][rl], smem.out[tl][rl + 32]);
                mid_bf16[static_cast<std::int64_t>(p0 + tl) * intermediate + row] =
                    __float2bfloat16_rn(val);
            }
        }
        __syncthreads();
    }
}

template <IntMode Mode>
__global__ __launch_bounds__(256, 4) void int_grouped_down_hmma_kernel(
    const __nv_bfloat16* __restrict__ mid_bf16, ExpertMatrixDeviceView dn_bank,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[32][kStride];
    __shared__ float s_w_sc[kBM];
    __shared__ float s_x_inv[32];
    __shared__ std::int32_t s_tok[32];
    __shared__ float s_wt[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (hidden + kBM - 1) / kBM;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;
    const int stride_g  = int_row_stride_groups<Mode>(intermediate);

    const int w_r   = warp_m * 32 + qp * 8 + r;
    const int x_r   = warp_n * 8 + r;
    const int x_tok = tid >> 3;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * kBM;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(dn_bank, expert);
        if (!mat.valid) { continue; }

        if (tid < 32) {
            if (tid < count) {
                s_tok[tid] = grp.sorted_tokens[p0 + tid];
                s_wt[tid]  = grp.sorted_weights[p0 + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid]  = 0.0F;
            }
        }
        __syncthreads();

        const __nv_bfloat16* mp =
            (x_tok < count) ? (mid_bf16 + static_cast<std::int64_t>(p0 + x_tok) * intermediate)
                            : nullptr;
        float c[8]{};
        for (int k0 = 0; k0 < intermediate; k0 += kBK) {
            stage_int_w_64x32<Mode>(mat, row0, row0 + 32, hidden, hidden, k0, intermediate,
                                    stride_g, sW, s_w_sc, tid);
            stage_int_bf16_32x32_scaled(mp, x_tok < count, k0, intermediate, sX, s_x_inv, tid);
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&sX[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_scaled(c, g_acc, s_w_sc[w_r], s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const int row       = row0 + row_local;
            if (tok_local < count && row < hidden) {
                atomicAdd(routed_sum + static_cast<std::int64_t>(s_tok[tok_local]) * hidden + row,
                          c[i] * s_wt[tok_local]);
            }
        }
        __syncthreads();
    }
}

} // namespace

void launch_int_routed_moe(const __nv_bfloat16* x, std::int32_t tokens, const RoutedMoeSpec& spec,
                           const ExpertBankDeviceView& bank, const std::int32_t* route_ids,
                           const float* route_weights, DeviceSubset subset, DeviceValidity validity,
                           MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                           const float* shared_coeff, const void* residual, void* out,
                           DType out_dtype, MoeEpilogue epilogue, const IntMoeScratch& sc,
                           cudaEvent_t shared_ready, cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const IntMode gu_m   = classify_int_mode(spec.ffn.gate_up_qtype);
    const IntMode dn_m   = classify_int_mode(spec.ffn.down_qtype);

    if (tokens <= 8) {
        const dim3 gu_grid(static_cast<unsigned>((I + 3) / 4), static_cast<unsigned>(spec.top_k),
                           static_cast<unsigned>(tokens));
        dispatch_int_mode(gu_m, [&]<IntMode M>() {
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                int_direct_gate_up_kernel<M><<<gu_grid, 128, 0, stream>>>(
                    x, bank.gate_up, route_ids, subset, validity, hit_counter, act, sc.mid_fp32, H,
                    I, tokens, spec.top_k);
            });
        });
        CUDA_CHECK(cudaGetLastError());

        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        const dim3 dn_grid(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(tokens));
        dispatch_int_mode(dn_m, [&]<IntMode M>() {
            int_direct_down_fused_kernel<M, 8, 4><<<dn_grid, 256, 0, stream>>>(
                sc.mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, spec.top_k);
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int kTileN = 32;
    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, kTileN, subset,
                        validity, hit_counter, sc.grp, stream);
    launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

    const std::int64_t max_jobs =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / kTileN + spec.experts + 16;
    const unsigned gu_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * ((I + 31) / 32), 2048));
    const unsigned dn_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * ((H + 63) / 64), 2048));

    dispatch_int_mode(gu_m, [&]<IntMode M>() {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            int_grouped_gate_up_hmma_kernel<M><<<gu_blocks, 256, 0, stream>>>(
                x, bank.gate_up, sc.grp, act, sc.mid_bf16, H, I);
        });
    });
    CUDA_CHECK(cudaGetLastError());

    dispatch_int_mode(dn_m, [&]<IntMode M>() {
        int_grouped_down_hmma_kernel<M><<<dn_blocks, 256, 0, stream>>>(
            sc.mid_bf16, bank.down, sc.grp, sc.routed_sum, H, I);
    });
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, H, tokens, stream);
}

} // namespace ninfer::ops::v100::moe
