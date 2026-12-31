#include "targets/v100/moe/shared/launch.h"

#include "cuda_bridge.h"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/csf32.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/volta_tile.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>

#include <stdexcept>

namespace ninfer::ops::v100::moe {
namespace {

struct SharedWeightView {
    QType qtype           = QType::BF16;
    QuantLayout layout    = QuantLayout::Contiguous;
    const std::byte* codes  = nullptr;
    const std::byte* high   = nullptr;
    const std::byte* scales = nullptr;
    float weight_scale      = 1.0F;
    Csf32ScaleView csf{};
    std::int32_t n        = 0;
    std::int32_t k        = 0;
    std::int32_t stride_g = 0; // for RowSplit Q4/Q5/Q6/Q8: aligned(k, 128) / group_size
};

SharedWeightView make_shared_weight_view(const Weight& w) noexcept {
    SharedWeightView v{};
    v.qtype        = w.qtype;
    v.layout       = w.layout;
    v.codes        = static_cast<const std::byte*>(w.qdata ? w.qdata : w.payload);
    v.high         = static_cast<const std::byte*>(w.qhigh);
    v.scales       = static_cast<const std::byte*>(w.scales);
    v.weight_scale = w.weight_scale;
    v.csf          = w.csf;
    v.n            = w.n;
    v.k            = w.k;
    const int padk = (w.k + 127) & ~127;
    if (w.qtype == QType::Q8_G32_FP16) {
        v.stride_g = padk >> 5;
    } else if (w.qtype == QType::Q4_G64_FP16 || w.qtype == QType::Q5_G64_FP16 ||
               w.qtype == QType::Q6_G64_FP16) {
        v.stride_g = padk >> 6;
    }
    return v;
}

// Decode 8 contiguous weight elements at (row, k0..k0+7) into float w_out[8].
// Used by both Small-T multi-token GEMV and HMMA.884 tile stager (fast specialized per format).
__device__ __forceinline__ void decode_shared_w8_f32(const SharedWeightView& w, int row, int k0,
                                                     float (&out)[8]) noexcept {
    const int k = w.k;
    switch (w.qtype) {
    case QType::BF16: {
        const auto* p   = reinterpret_cast<const __nv_bfloat16*>(w.codes) +
                          static_cast<std::int64_t>(row) * k + k0;
        const uint4 raw = common::load_vec<uint4>(p);
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
        return;
    }
    case QType::FP8_E4M3FN_ROW_BF16: {
        const auto* cp  = reinterpret_cast<const std::uint8_t*>(w.codes) +
                          static_cast<std::int64_t>(row) * k + k0;
        const float sc  = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w.scales)[row]) * 256.0F;
        const uint2 raw = common::load_vec<uint2>(cp);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x * sc; out[1] = f0.y * sc; out[2] = f1.x * sc; out[3] = f1.y * sc;
        out[4] = f2.x * sc; out[5] = f2.y * sc; out[6] = f3.x * sc; out[7] = f3.y * sc;
        return;
    }
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: {
        const auto* cp  = reinterpret_cast<const std::uint8_t*>(w.codes) +
                          static_cast<std::int64_t>(row) * k + k0;
        const int kb    = (k + 127) >> 7;
        const float sc  = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                              w.scales)[static_cast<std::int64_t>(row >> 7) * kb + (k0 >> 7)]) *
                          256.0F;
        const uint2 raw = common::load_vec<uint2>(cp);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x * sc; out[1] = f0.y * sc; out[2] = f1.x * sc; out[3] = f1.y * sc;
        out[4] = f2.x * sc; out[5] = f2.y * sc; out[6] = f3.x * sc; out[7] = f3.y * sc;
        return;
    }
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: {
        const auto* cp = reinterpret_cast<const std::uint8_t*>(w.codes) +
                         static_cast<std::int64_t>(row) * k + k0;
        const int kb   = (k + 127) >> 7;
        const float sc = reinterpret_cast<const float*>(
                             w.scales)[static_cast<std::int64_t>(row >> 7) * kb + (k0 >> 7)] *
                         256.0F;
        const uint2 raw = common::load_vec<uint2>(cp);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x * sc; out[1] = f0.y * sc; out[2] = f1.x * sc; out[3] = f1.y * sc;
        out[4] = f2.x * sc; out[5] = f2.y * sc; out[6] = f3.x * sc; out[7] = f3.y * sc;
        return;
    }
    case QType::FP8_E4M3FN_BLOCK64X64_BF16: {
        const auto* cp  = reinterpret_cast<const std::uint8_t*>(w.codes) +
                          static_cast<std::int64_t>(row) * k + k0;
        const int kb    = (k + 63) >> 6;
        const float sc  = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                              w.scales)[static_cast<std::int64_t>(row >> 6) * kb + (k0 >> 6)]) *
                          256.0F;
        const uint2 raw = common::load_vec<uint2>(cp);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x * sc; out[1] = f0.y * sc; out[2] = f1.x * sc; out[3] = f1.y * sc;
        out[4] = f2.x * sc; out[5] = f2.y * sc; out[6] = f3.x * sc; out[7] = f3.y * sc;
        return;
    }
    case QType::MXFP8: {
        const auto* cp = reinterpret_cast<const std::uint8_t*>(w.codes) +
                         static_cast<std::int64_t>(row) * k + k0;
        const int grps = k >> 5;
        const std::uint8_t sb =
            static_cast<std::uint8_t>(w.scales[static_cast<std::int64_t>(row) * grps + (k0 >> 5)]);
        const float sc  = common::ue8m0_to_float(sb) * 256.0F;
        const uint2 raw = common::load_vec<uint2>(cp);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x * sc; out[1] = f0.y * sc; out[2] = f1.x * sc; out[3] = f1.y * sc;
        out[4] = f2.x * sc; out[5] = f2.y * sc; out[6] = f3.x * sc; out[7] = f3.y * sc;
        return;
    }
    case QType::NVFP4:
    case QType::NVFP4_MUL: {
        const unsigned word = *reinterpret_cast<const unsigned*>(
            w.codes + static_cast<std::int64_t>(row) * (k >> 1) + (k0 >> 1));
        const int grp = k0 >> 4;
        const std::uint8_t sb =
            (w.layout == QuantLayout::Csf32)
                ? common::csf32_dev::decode_single_scale(w.csf, static_cast<unsigned>(row),
                                                         static_cast<unsigned>(grp))
                : static_cast<std::uint8_t>(
                      w.scales[common::nvfp4_scale_byte_offset(row, grp, k)]);
        const half2 sc2 = v100_fp8_pair_to_half2(sb, sb);
        half2 h[4];
        v100_nvfp4_word_to_half2x4_linear(word, sc2, h);
        const float alpha =
            (w.qtype == QType::NVFP4_MUL) ? w.weight_scale : (1.0F / w.weight_scale);
        const float2 f0 = __half22float2(h[0]);
        const float2 f1 = __half22float2(h[1]);
        const float2 f2 = __half22float2(h[2]);
        const float2 f3 = __half22float2(h[3]);
        out[0] = f0.x * alpha; out[1] = f0.y * alpha; out[2] = f1.x * alpha; out[3] = f1.y * alpha;
        out[4] = f2.x * alpha; out[5] = f2.y * alpha; out[6] = f3.x * alpha; out[7] = f3.y * alpha;
        return;
    }
    case QType::Q4_G64_FP16: {
        const int g           = k0 >> 6;
        const int lane_in_g   = (k0 & 63) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * w.stride_g + g;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(w.codes + gi * 32 + lane_in_g * 4);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(w.scales + gi * 2);
        common::Q4SimtDecodeAtom::decode_eight(packed, sb, out);
        return;
    }
    case QType::Q5_G64_FP16: {
        const int g           = k0 >> 6;
        const int lane_in_g   = (k0 & 63) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * w.stride_g + g;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(w.codes + gi * 32 + lane_in_g * 4);
        const std::uint8_t hb  = static_cast<std::uint8_t>(w.high[gi * 8 + lane_in_g]);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(w.scales + gi * 2);
        common::Q5SimtDecodeAtom::decode_eight(packed, hb, sb, out);
        return;
    }
    case QType::Q6_G64_FP16: {
        const int g           = k0 >> 6;
        const int lane_in_g   = (k0 & 63) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * w.stride_g + g;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(w.codes + gi * 32 + lane_in_g * 4);
        const std::uint16_t hb =
            *reinterpret_cast<const std::uint16_t*>(w.high + gi * 16 + lane_in_g * 2);
        const std::uint16_t sb = *reinterpret_cast<const std::uint16_t*>(w.scales + gi * 2);
        common::Q6SimtDecodeAtom::decode_eight(packed, hb, sb, out);
        return;
    }
    case QType::Q8_G32_FP16: {
        const int g           = k0 >> 5;
        const int lane_in_g   = (k0 & 31) >> 3;
        const std::int64_t gi = static_cast<std::int64_t>(row) * w.stride_g + g;
        const float sc        = __half2float(
            __ushort_as_half(*reinterpret_cast<const std::uint16_t*>(w.scales + gi * 2)));
        const uint2 raw = *reinterpret_cast<const uint2*>(w.codes + gi * 32 + lane_in_g * 8);
        const auto* c   = reinterpret_cast<const std::int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) { out[j] = static_cast<float>(c[j]) * sc; }
        return;
    }
    default: {
#pragma unroll
        for (int j = 0; j < 8; ++j) { out[j] = 0.0F; }
        return;
    }
    }
}

// ============================================================================
// Small-T (T <= 8) Streaming Warp-Per-Row Shared GateUp + Activation and Down
// Reads each weight row ONCE across all T tokens in registers (2 rows/CTA = 64 threads).
// ============================================================================
template <int MaxT, class Act>
__global__ __launch_bounds__(64, 8) void shared_gate_up_small_t_kernel(
    const __nv_bfloat16* __restrict__ x, SharedWeightView gu_w, DeviceValidity validity, Act act,
    float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 2 + warp;
    if (row >= intermediate) { return; }

    bool live[MaxT];
    float g_acc[MaxT];
    float u_acc[MaxT];
    bool any_live = false;
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        live[t]  = (t < tokens) && validity.is_valid(t, tokens);
        any_live = any_live || live[t];
        g_acc[t] = 0.0F;
        u_acc[t] = 0.0F;
    }
    if (!any_live) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if (t < tokens) { mid_fp32[static_cast<std::int64_t>(t) * intermediate + row] = 0.0F; }
            }
        }
        return;
    }

    const int urow = row + intermediate;
    for (int k0 = lane * 8; k0 < hidden; k0 += 256) {
        float gw[8], uw[8];
        decode_shared_w8_f32(gu_w, row, k0, gw);
        decode_shared_w8_f32(gu_w, urow, k0, uw);
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (live[t]) {
                const uint4 xv  = common::load_vec<uint4>(x + static_cast<std::int64_t>(t) * hidden + k0);
                const float2 f0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 f1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 f2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 f3 = common::bf16x2_bits_to_float2(xv.w);
                g_acc[t] = fmaf(gw[0], f0.x, fmaf(gw[1], f0.y, g_acc[t]));
                g_acc[t] = fmaf(gw[2], f1.x, fmaf(gw[3], f1.y, g_acc[t]));
                g_acc[t] = fmaf(gw[4], f2.x, fmaf(gw[5], f2.y, g_acc[t]));
                g_acc[t] = fmaf(gw[6], f3.x, fmaf(gw[7], f3.y, g_acc[t]));
                u_acc[t] = fmaf(uw[0], f0.x, fmaf(uw[1], f0.y, u_acc[t]));
                u_acc[t] = fmaf(uw[2], f1.x, fmaf(uw[3], f1.y, u_acc[t]));
                u_acc[t] = fmaf(uw[4], f2.x, fmaf(uw[5], f2.y, u_acc[t]));
                u_acc[t] = fmaf(uw[6], f3.x, fmaf(uw[7], f3.y, u_acc[t]));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (t < tokens) {
            const float g = common::warp_reduce_sum(g_acc[t]);
            const float u = common::warp_reduce_sum(u_acc[t]);
            if (lane == 0) {
                mid_fp32[static_cast<std::int64_t>(t) * intermediate + row] =
                    live[t] ? act(g, u) : 0.0F;
            }
        }
    }
}

template <int MaxT>
__global__ __launch_bounds__(64, 8) void shared_down_small_t_kernel(
    const float* __restrict__ mid_fp32, SharedWeightView dn_w, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 2 + warp;
    if (row >= hidden) { return; }

    bool live[MaxT];
    float acc[MaxT];
    bool any_live = false;
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        live[t]  = (t < tokens) && validity.is_valid(t, tokens);
        any_live = any_live || live[t];
        acc[t]   = 0.0F;
    }
    if (!any_live) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MaxT; ++t) {
                if (t < tokens) {
                    shared_out[static_cast<std::int64_t>(t) * hidden + row] =
                        __float2bfloat16_rn(0.0F);
                }
            }
        }
        return;
    }

    for (int k0 = lane * 8; k0 < intermediate; k0 += 256) {
        float dw[8];
        decode_shared_w8_f32(dn_w, row, k0, dw);
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
            if (live[t]) {
                const float* mp = mid_fp32 + static_cast<std::int64_t>(t) * intermediate + k0;
                const float4 a  = common::load_vec<float4>(mp);
                const float4 b  = common::load_vec<float4>(mp + 4);
                acc[t] = fmaf(dw[0], a.x, fmaf(dw[1], a.y, acc[t]));
                acc[t] = fmaf(dw[2], a.z, fmaf(dw[3], a.w, acc[t]));
                acc[t] = fmaf(dw[4], b.x, fmaf(dw[5], b.y, acc[t]));
                acc[t] = fmaf(dw[6], b.z, fmaf(dw[7], b.w, acc[t]));
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
        if (t < tokens) {
            const float s = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                shared_out[static_cast<std::int64_t>(t) * hidden + row] =
                    __float2bfloat16_rn(live[t] ? s : 0.0F);
            }
        }
    }
}

// ============================================================================
// Medium/Large-T (T > 8) Volta HMMA.884 Tensor Core Shared GateUp & Down
// BM=64 (32 gate + 32 up for GateUp; 64 rows for Down), BN=32 tokens, BK=64.
// Per-row & per-token power-of-2 scaling per K64 tile guarantees zero FP16
// overflow/underflow for every weight format and arbitrary activation range.
// ============================================================================
template <int Stride>
__device__ __forceinline__ void stage_shared_w_64x64_scaled(
    const SharedWeightView& w, int row0_lo, int row0_hi, int max_rows_lo, int max_rows_hi, int k0,
    half (&sW)[64][Stride], float (&s_w_inv)[64], int tid) noexcept {
    // 256 threads: 2 phases of 32 rows x 8 threads/row (each thread decodes 8 elements -> 64 elems)
    const int sub = tid & 7;
    const int c0  = sub * 8;
#pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        const int lr    = phase * 32 + (tid >> 3);
        const int gr    = (phase == 0) ? (row0_lo + (tid >> 3)) : (row0_hi + (tid >> 3));
        const int limit = (phase == 0) ? max_rows_lo : max_rows_hi;
        float v[8]{};
        float mx = 0.0F;
        if (gr < limit && k0 + c0 < w.k) {
            decode_shared_w8_f32(w, gr, k0 + c0, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (k0 + c0 + j >= w.k) { v[j] = 0.0F; }
                mx = fmaxf(mx, fabsf(v[j]));
            }
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
        }
        if (mx == 0.0F || !isfinite(mx)) {
            if (sub == 0) { s_w_inv[lr] = 0.0F; }
            *reinterpret_cast<uint4*>(&sW[lr][c0]) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
            const int shift       = max(-120, min(120, 8 - exp_max));
            const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
            const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
            if (sub == 0) { s_w_inv[lr] = inv_scale; }
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = __floats2half2_rn(v[2 * j] * scale, v[2 * j + 1] * scale);
            }
            *reinterpret_cast<uint4*>(&sW[lr][c0]) = *reinterpret_cast<const uint4*>(h);
        }
    }
}

template <class Act>
__global__ __launch_bounds__(256, 3) void shared_gate_up_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, SharedWeightView gu_w, DeviceValidity validity, Act act,
    float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kBM     = 64; // 32 gate (rows 0..31) + 32 up (rows 32..63)
    constexpr int kBN     = 32;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[kBN][kStride];
        } st;
        float out[kBN][kBM]; // 8,192 B
    } __shared__ smem;
    __shared__ float s_w_inv[kBM];
    __shared__ float s_x_inv[kBN];
    __shared__ unsigned s_x_fb[kBN];
    __shared__ std::uint8_t s_live[kBN];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;  // 0: gate (0..31), 1: up (32..63)
    const int warp_n = warp >> 1; // 0..3: tokens 0..7, 8..15, 16..23, 24..31

    const int row0   = static_cast<int>(blockIdx.x) * 32;
    const int token0 = static_cast<int>(blockIdx.y) * kBN;

    if (tid < kBN) {
        const int tok = token0 + tid;
        s_live[tid]   = (tok < tokens && validity.is_valid(tok, tokens)) ? 1u : 0u;
        s_x_fb[tid]   = 0u;
    }
    __syncthreads();

    const int w_r = warp_m * 32 + qp * 8 + r;
    const int x_r = warp_n * 8 + r;

    float c[8]{};
    const int x_tok = tid >> 3;
    const auto* x_row_ptr =
        (s_live[x_tok] != 0u) ? (x + static_cast<std::int64_t>(token0 + x_tok) * hidden) : nullptr;

    for (int k0 = 0; k0 < hidden; k0 += kBK) {
        stage_shared_w_64x64_scaled(gu_w, row0, row0 + intermediate, intermediate, 2 * intermediate,
                                    k0, smem.st.w, s_w_inv, tid);
        stage_bf16_32x64_scaled(x_row_ptr, s_live[x_tok] != 0u, k0, hidden, smem.st.x, s_x_inv,
                                s_x_fb, tid);
        __syncthreads();

        float g_acc[8]{};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 av = *reinterpret_cast<const uint4*>(&smem.st.x[x_r][s * 8]);
            const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
            volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
            volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
        }
        volta_hmma_accum_scaled(c, g_acc, s_w_inv[w_r], s_x_inv, warp_n, lane);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_local           = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int row_local           = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
        smem.out[tok_local][row_local] = c[i];
    }
    __syncthreads();

    for (int idx = tid; idx < kBN * 32; idx += 256) {
        const int tl  = idx >> 5;
        const int rl  = idx & 31;
        const int tok = token0 + tl;
        const int row = row0 + rl;
        if (tok < tokens && row < intermediate) {
            float val = 0.0F;
            if (s_live[tl] != 0u) {
                val = act(smem.out[tl][rl], smem.out[tl][rl + 32]);
            }
            mid_fp32[static_cast<std::int64_t>(tok) * intermediate + row] = val;
        }
    }
}

__global__ __launch_bounds__(256, 3) void shared_down_hmma_kernel(
    const float* __restrict__ mid_fp32, SharedWeightView dn_w, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kBM     = 64;
    constexpr int kBN     = 32;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[kBN][kStride];
    __shared__ float s_w_inv[kBM];
    __shared__ float s_x_inv[kBN];
    __shared__ unsigned s_x_fb[kBN];
    __shared__ std::uint8_t s_live[kBN];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    const int row0   = static_cast<int>(blockIdx.x) * kBM;
    const int token0 = static_cast<int>(blockIdx.y) * kBN;

    if (tid < kBN) {
        const int tok = token0 + tid;
        s_live[tid]   = (tok < tokens && validity.is_valid(tok, tokens)) ? 1u : 0u;
        s_x_fb[tid]   = 0u;
    }
    __syncthreads();

    const int w_r = warp_m * 32 + qp * 8 + r;
    const int x_r = warp_n * 8 + r;

    float c[8]{};
    const int x_tok = tid >> 3;
    const float* m_row_ptr =
        (s_live[x_tok] != 0u) ? (mid_fp32 + static_cast<std::int64_t>(token0 + x_tok) * intermediate)
                              : nullptr;

    for (int k0 = 0; k0 < intermediate; k0 += kBK) {
        stage_shared_w_64x64_scaled(dn_w, row0, row0 + 32, hidden, hidden, k0, sW, s_w_inv, tid);
        stage_fp32_32x64_scaled(m_row_ptr, s_live[x_tok] != 0u, k0, intermediate, sX, s_x_inv,
                                s_x_fb, tid);
        __syncthreads();

        float g_acc[8]{};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 av = *reinterpret_cast<const uint4*>(&sX[x_r][s * 8]);
            const uint4 bv = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
            volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
            volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
        }
        volta_hmma_accum_scaled(c, g_acc, s_w_inv[w_r], s_x_inv, warp_n, lane);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
        const int tok       = token0 + tok_local;
        const int row       = row0 + row_local;
        if (tok < tokens && row < hidden) {
            const float val = (s_live[tok_local] != 0u) ? c[i] : 0.0F;
            shared_out[static_cast<std::int64_t>(tok) * hidden + row] = __float2bfloat16_rn(val);
        }
    }
}

} // namespace

void launch_v100_shared_expert(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                               const MoeFfnSpec& ffn, const SharedExpertWeights& weights,
                               DeviceValidity validity, float* mid_fp32,
                               __nv_bfloat16* shared_out, cudaStream_t stream) {
    const auto gu_w = make_shared_weight_view(weights.gate_up);
    const auto dn_w = make_shared_weight_view(weights.down);
    const std::int32_t H = ffn.hidden;
    const std::int32_t I = ffn.intermediate;

    if (tokens <= 8) {
        auto launch_small = [&]<int MaxT>() {
            const unsigned gu_blocks = static_cast<unsigned>((I + 1) / 2);
            const unsigned dn_blocks = static_cast<unsigned>((H + 1) / 2);
            dispatch_moe_activation(ffn.activation, [&](auto act) {
                shared_gate_up_small_t_kernel<MaxT><<<gu_blocks, 64, 0, stream>>>(
                    x_bf16, gu_w, validity, act, mid_fp32, H, I, tokens);
            });
            CUDA_CHECK(cudaGetLastError());
            shared_down_small_t_kernel<MaxT><<<dn_blocks, 64, 0, stream>>>(
                mid_fp32, dn_w, validity, shared_out, H, I, tokens);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens == 1) {
            launch_small.template operator()<1>();
        } else if (tokens <= 4) {
            launch_small.template operator()<4>();
        } else {
            launch_small.template operator()<8>();
        }
        return;
    }

    const dim3 gu_grid(static_cast<unsigned>((I + 31) / 32),
                       static_cast<unsigned>((tokens + 31) / 32));
    dispatch_moe_activation(ffn.activation, [&](auto act) {
        shared_gate_up_hmma_kernel<<<gu_grid, 256, 0, stream>>>(
            x_bf16, gu_w, validity, act, mid_fp32, H, I, tokens);
    });
    CUDA_CHECK(cudaGetLastError());

    const dim3 dn_grid(static_cast<unsigned>((H + 63) / 64),
                       static_cast<unsigned>((tokens + 31) / 32));
    shared_down_hmma_kernel<<<dn_grid, 256, 0, stream>>>(
        mid_fp32, dn_w, validity, shared_out, H, I, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100::moe
