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
#include "targets/v100/primitives/volta_qpn_meta.h"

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
    std::int32_t n            = 0;
    std::int32_t k            = 0;
    std::int32_t stride_g     = 0; // for RowSplit Q4/Q5/Q6/Q8: aligned(k, 128) / group_size
    std::uint32_t storage_tag = 0U;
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
    v.storage_tag  = w.prepared.storage_tag;
    const int padk = (w.padded_shape[1] > 0) ? w.padded_shape[1] : ((w.k + 127) & ~127);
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
        const auto* base = reinterpret_cast<const std::uint8_t*>(w.codes);
        const auto* cp   = (w.storage_tag == kV100VoltaQpnTag)
                               ? (base + volta_qpn_fp8_code_offset(row, k0, k))
                               : (base + static_cast<std::int64_t>(row) * k + k0);
        const float sc   = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w.scales)[row]) * 256.0F;
        const uint2 raw  = common::load_vec<uint2>(cp);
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
        const int g         = k0 >> 6;
        const int lane_in_g = (k0 & 63) >> 3;
        std::uint32_t packed;
        std::uint16_t sb;
        if (w.storage_tag == kV100VoltaQpnTag) {
            const std::int64_t boff = volta_qpn_q4_code_byte_offset(row, k0, w.stride_g);
            packed                  = *reinterpret_cast<const std::uint32_t*>(w.codes + boff);
            sb                      = *reinterpret_cast<const std::uint16_t*>(
                w.scales + volta_qpn_q4_scale_index(row, g, w.stride_g) * 2);
        } else {
            const std::int64_t gi = static_cast<std::int64_t>(row) * w.stride_g + g;
            packed                = *reinterpret_cast<const std::uint32_t*>(w.codes + gi * 32 +
                                                                            lane_in_g * 4);
            sb                    = *reinterpret_cast<const std::uint16_t*>(w.scales + gi * 2);
        }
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
        const int g = k0 >> 5;
        if (w.storage_tag == kV100VoltaQpnTag) {
            const float sc = __half2float(__ushort_as_half(
                reinterpret_cast<const std::uint16_t*>(
                    w.scales)[volta_qpn_q8_scale_index(row, g, w.stride_g)]));
            const std::int64_t boff = volta_qpn_q8_code_byte_offset(row, k0, w.stride_g);
            const uint2 raw         = *reinterpret_cast<const uint2*>(w.codes + boff);
            const auto* c           = reinterpret_cast<const std::int8_t*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) { out[j] = static_cast<float>(c[j]) * sc; }
            return;
        }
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

// ============================================================================
// Specialized Fast FP8_E4M3FN_ROW_BF16 Shared Expert Kernels for Volta sm_70
// - T == 1: 4-warp streaming 16B __ldcs GEMV, single post-reduction row scale
// - 2 <= T <= 8: Native HMMA.884 with 2-way intra-warp qp-split + warp Split-K
// - T > 8: Native HMMA.884 BM=64, BN=64, BK=64 (2 N-tiles/warp), direct FP8
//          2^-8 decode with single epilogue row-scale multiply
// ============================================================================
__device__ __forceinline__ uint4 fp8_u2_to_fp16_u4_scaled(uint2 raw) noexcept {
    __align__(16) half2 h[4];
    decode_fp8_quad_scaled(raw.x, h[0], h[1]);
    decode_fp8_quad_scaled(raw.y, h[2], h[3]);
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ uint4 shared_bf16_u4_to_fp16_u4_fast(uint4 raw, bool& fb) noexcept {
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

__device__ __forceinline__ uint4 shared_fp32_f4x2_to_fp16_u4_fast(float4 a, float4 b,
                                                                  bool& fb) noexcept {
    const float v[8]{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = v[2 * j];
        const float v1 = v[2 * j + 1];
        if (!isfinite(v0) || fabsf(v0) > 16384.0F || !isfinite(v1) || fabsf(v1) > 16384.0F) {
            fb = true;
        }
        h[j] = __floats2half2_rn(v0, v1);
    }
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ float exact_dot_fp8_bf16(const std::uint8_t* codes, int row,
                                                    float row_scale, const __nv_bfloat16* x_row,
                                                    int K, bool prepacked) noexcept {
    float acc = 0.0F;
    for (int k = 0; k < K; k += 8) {
        const std::int64_t off = prepacked ? volta_qpn_fp8_code_offset(row, k, K)
                                           : (static_cast<std::int64_t>(row) * K + k);
        const uint2 raw = common::load_vec<uint2>(codes + off);
        const uint4 xv  = common::load_vec<uint4>(x_row + k);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 w0 = __half22float2(h0);
        const float2 w1 = __half22float2(h1);
        const float2 w2 = __half22float2(h2);
        const float2 w3 = __half22float2(h3);
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
        acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
        acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc));
        acc = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc));
    }
    return acc * row_scale;
}

__device__ __forceinline__ float exact_dot_fp8_fp32(const std::uint8_t* codes, int row,
                                                    float row_scale, const float* x_row, int K,
                                                    bool prepacked) noexcept {
    float acc = 0.0F;
    for (int k = 0; k < K; k += 8) {
        const std::int64_t off = prepacked ? volta_qpn_fp8_code_offset(row, k, K)
                                           : (static_cast<std::int64_t>(row) * K + k);
        const uint2 raw = common::load_vec<uint2>(codes + off);
        const float4 a  = common::load_vec<float4>(x_row + k);
        const float4 b  = common::load_vec<float4>(x_row + k + 4);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(raw.x, h0, h1);
        decode_fp8_quad_scaled(raw.y, h2, h3);
        const float2 w0 = __half22float2(h0);
        const float2 w1 = __half22float2(h1);
        const float2 w2 = __half22float2(h2);
        const float2 w3 = __half22float2(h3);
        acc = fmaf(w0.x, a.x, fmaf(w0.y, a.y, acc));
        acc = fmaf(w1.x, a.z, fmaf(w1.y, a.w, acc));
        acc = fmaf(w2.x, b.x, fmaf(w2.y, b.y, acc));
        acc = fmaf(w3.x, b.z, fmaf(w3.y, b.w, acc));
    }
    return acc * row_scale;
}

template <bool Prepacked>
__device__ __forceinline__ uint4 load_fp8_16_elem(const std::uint8_t* codes, int row, int k_off,
                                                  int K) noexcept {
    if constexpr (Prepacked) {
        const int tile     = row >> 5;
        const int qpn_lane = volta_qpn_lane_from_row(row);
        const int g        = k_off >> 4;
        const int groups16 = K >> 4;
        return __ldcs(reinterpret_cast<const uint4*>(codes) +
                      (static_cast<std::int64_t>(tile) * groups16 + g) * 32 + qpn_lane);
    } else {
        return __ldcs(reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(row) * K +
                                                     k_off));
    }
}

__device__ __forceinline__ void fp8_dot16_bf16(uint4 w_raw, const __nv_bfloat16* x_ptr,
                                               float& acc) noexcept {
    const uint4 xv0 = common::load_vec<uint4>(x_ptr);
    const uint4 xv1 = common::load_vec<uint4>(x_ptr + 8);
    half2 h0, h1, h2, h3;
    decode_fp8_quad_scaled(w_raw.x, h0, h1);
    decode_fp8_quad_scaled(w_raw.y, h2, h3);
    float2 w0 = __half22float2(h0);
    float2 w1 = __half22float2(h1);
    float2 w2 = __half22float2(h2);
    float2 w3 = __half22float2(h3);
    float2 x0 = common::bf16x2_bits_to_float2(xv0.x);
    float2 x1 = common::bf16x2_bits_to_float2(xv0.y);
    float2 x2 = common::bf16x2_bits_to_float2(xv0.z);
    float2 x3 = common::bf16x2_bits_to_float2(xv0.w);
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
    acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
    acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc));
    acc = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc));

    decode_fp8_quad_scaled(w_raw.z, h0, h1);
    decode_fp8_quad_scaled(w_raw.w, h2, h3);
    w0 = __half22float2(h0);
    w1 = __half22float2(h1);
    w2 = __half22float2(h2);
    w3 = __half22float2(h3);
    x0 = common::bf16x2_bits_to_float2(xv1.x);
    x1 = common::bf16x2_bits_to_float2(xv1.y);
    x2 = common::bf16x2_bits_to_float2(xv1.z);
    x3 = common::bf16x2_bits_to_float2(xv1.w);
    acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
    acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
    acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc));
    acc = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc));
}

template <bool Prepacked, class Act>
__global__ __launch_bounds__(128, 6) void shared_gate_up_fp8_t1_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity, Act act,
    float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate) {
    if constexpr (Prepacked) {
        // 1 CTA = 4 warps Split-K over 32 gate + 32 up rows (100% coalesced 512B VoltaQpn loads).
        __shared__ float s_g[4][32];
        __shared__ float s_u[4][32];
        const int tid    = static_cast<int>(threadIdx.x);
        const int warp   = tid >> 5;
        const int lane   = tid & 31;
        const int tile   = static_cast<int>(blockIdx.x);
        const int row0   = tile * 32;
        if (row0 >= intermediate) { return; }
        if (!validity.is_valid(0, 1)) {
            if (tid < 32 && row0 + tid < intermediate) { mid_fp32[row0 + tid] = 0.0F; }
            return;
        }
        const int r_in32   = volta_qpn_row_from_lane(lane);
        const int groups16 = hidden >> 4;
        const int base_g   = groups16 >> 2;
        const int rem_g    = groups16 & 3;
        const int g0       = warp * base_g + (warp < rem_g ? warp : rem_g);
        const int gend     = g0 + base_g + (warp < rem_g ? 1 : 0);
        const auto* g_base = reinterpret_cast<const uint4*>(codes) +
                             static_cast<std::int64_t>(tile) * groups16 * 32 + lane;
        const auto* u_base =
            reinterpret_cast<const uint4*>(codes) +
            static_cast<std::int64_t>(tile + (intermediate >> 5)) * groups16 * 32 + lane;

        float g_acc = 0.0F;
        float u_acc = 0.0F;
        for (int g = g0; g < gend; ++g) {
            const uint4 gw = __ldcs(g_base + static_cast<std::int64_t>(g) * 32);
            const uint4 uw = __ldcs(u_base + static_cast<std::int64_t>(g) * 32);
            fp8_dot16_bf16(gw, x + g * 16, g_acc);
            fp8_dot16_bf16(uw, x + g * 16, u_acc);
        }
        s_g[warp][r_in32] = g_acc;
        s_u[warp][r_in32] = u_acc;
        __syncthreads();
        if (tid < 32 && row0 + tid < intermediate) {
            const int row  = row0 + tid;
            const float g  = (s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid]) *
                             (__bfloat162float(scales[row]) * 256.0F);
            const float u  = (s_u[0][tid] + s_u[1][tid] + s_u[2][tid] + s_u[3][tid]) *
                             (__bfloat162float(scales[row + intermediate]) * 256.0F);
            mid_fp32[row]  = act(g, u);
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }
    if (!validity.is_valid(0, 1)) {
        if (lane == 0) { mid_fp32[row] = 0.0F; }
        return;
    }

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (int k0 = lane * 16; k0 < hidden; k0 += 512) {
        const uint4 gw = load_fp8_16_elem<false>(codes, row, k0, hidden);
        const uint4 uw = load_fp8_16_elem<false>(codes, row + intermediate, k0, hidden);
        fp8_dot16_bf16(gw, x + k0, g_acc);
        fp8_dot16_bf16(uw, x + k0, u_acc);
    }
    const float g = common::warp_reduce_sum(g_acc);
    const float u = common::warp_reduce_sum(u_acc);
    if (lane == 0) {
        const float gs = __bfloat162float(scales[row]) * 256.0F;
        const float us = __bfloat162float(scales[row + intermediate]) * 256.0F;
        mid_fp32[row]  = act(g * gs, u * us);
    }
}

template <bool Prepacked>
__global__ __launch_bounds__(128, 6) void shared_down_fp8_t1_kernel(
    const float* __restrict__ mid_fp32, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate) {
    if constexpr (Prepacked) {
        __shared__ float s_acc[4][32];
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int tile = static_cast<int>(blockIdx.x);
        const int row0 = tile * 32;
        if (row0 >= hidden) { return; }
        if (!validity.is_valid(0, 1)) {
            if (tid < 32 && row0 + tid < hidden) {
                shared_out[row0 + tid] = __float2bfloat16_rn(0.0F);
            }
            return;
        }
        const int r_in32   = volta_qpn_row_from_lane(lane);
        const int groups16 = intermediate >> 4;
        const int base_g   = groups16 >> 2;
        const int rem_g    = groups16 & 3;
        const int g0       = warp * base_g + (warp < rem_g ? warp : rem_g);
        const int gend     = g0 + base_g + (warp < rem_g ? 1 : 0);
        const auto* w_base = reinterpret_cast<const uint4*>(codes) +
                             static_cast<std::int64_t>(tile) * groups16 * 32 + lane;

        float acc = 0.0F;
        for (int g = g0; g < gend; ++g) {
            const uint4 w_raw = __ldcs(w_base + static_cast<std::int64_t>(g) * 32);
            const int k0      = g * 16;
            const float4 a0   = common::load_vec<float4>(mid_fp32 + k0);
            const float4 a1   = common::load_vec<float4>(mid_fp32 + k0 + 4);
            const float4 a2   = common::load_vec<float4>(mid_fp32 + k0 + 8);
            const float4 a3   = common::load_vec<float4>(mid_fp32 + k0 + 12);
            half2 h0, h1, h2, h3;
            decode_fp8_quad_scaled(w_raw.x, h0, h1);
            decode_fp8_quad_scaled(w_raw.y, h2, h3);
            float2 w0 = __half22float2(h0);
            float2 w1 = __half22float2(h1);
            float2 w2 = __half22float2(h2);
            float2 w3 = __half22float2(h3);
            acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, acc));
            acc = fmaf(w1.x, a0.z, fmaf(w1.y, a0.w, acc));
            acc = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, acc));
            acc = fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, acc));

            decode_fp8_quad_scaled(w_raw.z, h0, h1);
            decode_fp8_quad_scaled(w_raw.w, h2, h3);
            w0 = __half22float2(h0);
            w1 = __half22float2(h1);
            w2 = __half22float2(h2);
            w3 = __half22float2(h3);
            acc = fmaf(w0.x, a2.x, fmaf(w0.y, a2.y, acc));
            acc = fmaf(w1.x, a2.z, fmaf(w1.y, a2.w, acc));
            acc = fmaf(w2.x, a3.x, fmaf(w2.y, a3.y, acc));
            acc = fmaf(w3.x, a3.z, fmaf(w3.y, a3.w, acc));
        }
        s_acc[warp][r_in32] = acc;
        __syncthreads();
        if (tid < 32 && row0 + tid < hidden) {
            const int row  = row0 + tid;
            const float s  = (s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid]) *
                             (__bfloat162float(scales[row]) * 256.0F);
            shared_out[row] = __float2bfloat16_rn(s);
        }
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= hidden) { return; }
    if (!validity.is_valid(0, 1)) {
        if (lane == 0) { shared_out[row] = __float2bfloat16_rn(0.0F); }
        return;
    }

    float acc = 0.0F;
    for (int k0 = lane * 16; k0 < intermediate; k0 += 512) {
        const uint4 w_raw = load_fp8_16_elem<false>(codes, row, k0, intermediate);
        const float4 a0   = common::load_vec<float4>(mid_fp32 + k0);
        const float4 a1   = common::load_vec<float4>(mid_fp32 + k0 + 4);
        const float4 a2   = common::load_vec<float4>(mid_fp32 + k0 + 8);
        const float4 a3   = common::load_vec<float4>(mid_fp32 + k0 + 12);
        half2 h0, h1, h2, h3;
        decode_fp8_quad_scaled(w_raw.x, h0, h1);
        decode_fp8_quad_scaled(w_raw.y, h2, h3);
        float2 w0 = __half22float2(h0);
        float2 w1 = __half22float2(h1);
        float2 w2 = __half22float2(h2);
        float2 w3 = __half22float2(h3);
        acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, acc));
        acc = fmaf(w1.x, a0.z, fmaf(w1.y, a0.w, acc));
        acc = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, acc));
        acc = fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, acc));

        decode_fp8_quad_scaled(w_raw.z, h0, h1);
        decode_fp8_quad_scaled(w_raw.w, h2, h3);
        w0 = __half22float2(h0);
        w1 = __half22float2(h1);
        w2 = __half22float2(h2);
        w3 = __half22float2(h3);
        acc = fmaf(w0.x, a2.x, fmaf(w0.y, a2.y, acc));
        acc = fmaf(w1.x, a2.z, fmaf(w1.y, a2.w, acc));
        acc = fmaf(w2.x, a3.x, fmaf(w2.y, a3.y, acc));
        acc = fmaf(w3.x, a3.z, fmaf(w3.y, a3.w, acc));
    }
    const float s = common::warp_reduce_sum(acc);
    if (lane == 0) {
        const float sc  = __bfloat162float(scales[row]) * 256.0F;
        shared_out[row] = __float2bfloat16_rn(s * sc);
    }
}

template <bool Prepacked, class Act>
__global__ __launch_bounds__(256, 2) void shared_gate_up_fp8_t8_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity, Act act,
    float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kWarps  = 8;
    constexpr int kChunkK = 1024;
    constexpr int kStride = kChunkK + 8;

    __shared__ __align__(16) half sX[8][kStride];
    __shared__ float s_red[kWarps][2][8][9];
    __shared__ unsigned s_x_fb[8];
    __shared__ std::uint8_t s_live[8];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int qp_split = qp >> 1;
    const int is_up    = qp & 1;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int row0     = static_cast<int>(blockIdx.x) * 8;
    const int tok0     = static_cast<int>(blockIdx.y) * 8;
    const int t_cnt    = min(8, tokens - tok0);
    if (t_cnt <= 0) { return; }

    if (tid < 8) {
        const int gt = tok0 + tid;
        s_live[tid]  = (tid < t_cnt && validity.is_valid(gt, tokens)) ? 1u : 0u;
        s_x_fb[tid]  = 0u;
    }
    __syncthreads();

    const int my_row    = row0 + r + (is_up ? intermediate : 0);
    const bool row_live = (row0 + r) < intermediate;

    unsigned x_fb_mask = 0u;
    float c[8]{};

    auto mma_fp8_u4 = [&](uint4 w_raw, int k_loc) {
        const uint4 ax0 = *reinterpret_cast<const uint4*>(&sX[r][k_loc]);
        const uint4 ax1 = *reinterpret_cast<const uint4*>(&sX[r][k_loc + 8]);
        half2 b0, b1, b2, b3;
        decode_fp8_quad_scaled(w_raw.x, b0, b1);
        volta_qpn_mma(c, ax0.x, ax0.y, *reinterpret_cast<const unsigned*>(&b0),
                      *reinterpret_cast<const unsigned*>(&b1));
        decode_fp8_quad_scaled(w_raw.y, b2, b3);
        volta_qpn_mma(c, ax0.z, ax0.w, *reinterpret_cast<const unsigned*>(&b2),
                      *reinterpret_cast<const unsigned*>(&b3));
        decode_fp8_quad_scaled(w_raw.z, b0, b1);
        volta_qpn_mma(c, ax1.x, ax1.y, *reinterpret_cast<const unsigned*>(&b0),
                      *reinterpret_cast<const unsigned*>(&b1));
        decode_fp8_quad_scaled(w_raw.w, b2, b3);
        volta_qpn_mma(c, ax1.z, ax1.w, *reinterpret_cast<const unsigned*>(&b2),
                      *reinterpret_cast<const unsigned*>(&b3));
    };

    for (int k0 = 0; k0 < hidden; k0 += kChunkK) {
        const int chunk_len  = min(kChunkK, hidden - k0);
        const int chunk_vecs = chunk_len >> 3;
        for (int idx = tid; idx < 8 * chunk_vecs; idx += 256) {
            const int xt = idx / chunk_vecs;
            const int xk = (idx - xt * chunk_vecs) << 3;
            uint4 hx     = make_uint4(0u, 0u, 0u, 0u);
            if (s_live[xt] != 0u) {
                bool fb = false;
                hx      = shared_bf16_u4_to_fp16_u4_fast(
                    common::load_vec<uint4>(x + static_cast<std::int64_t>(tok0 + xt) * hidden + k0 +
                                            xk),
                    fb);
                if (fb) { x_fb_mask |= (1u << xt); }
            }
            *reinterpret_cast<uint4*>(&sX[xt][xk]) = hx;
        }
        __syncthreads();

        const int k_base = warp * 128 + qp_split * 16;
        if (k_base < chunk_len) {
            uint4 cur = row_live
                            ? load_fp8_16_elem<Prepacked>(codes, my_row, k0 + k_base, hidden)
                            : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kl_cur = k_base + s * 32;
                const int kl_nxt = kl_cur + 32;
                uint4 nxt        = make_uint4(0u, 0u, 0u, 0u);
                if (s < 3 && kl_nxt < chunk_len && row_live) {
                    nxt = load_fp8_16_elem<Prepacked>(codes, my_row, k0 + kl_nxt, hidden);
                }
                if (kl_cur < chunk_len) { mma_fp8_u4(cur, kl_cur); }
                cur = nxt;
            }
        }
        if (k0 + kChunkK < hidden) { __syncthreads(); }
    }

    if (x_fb_mask) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (x_fb_mask & (1u << t)) { atomicOr(&s_x_fb[t], 1u); }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) { c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8); }

    if (qp_split == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_in_8  = ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            s_red[warp][is_up][tok_local][row_in_8] = c[i];
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int tl  = tid >> 3;
        const int rl  = tid & 7;
        const int row = row0 + rl;
        if (tl < t_cnt && row < intermediate) {
            const int gt = tok0 + tl;
            float val    = 0.0F;
            if (s_live[tl] != 0u) {
                const float gs = __bfloat162float(scales[row]) * 256.0F;
                const float us = __bfloat162float(scales[row + intermediate]) * 256.0F;
                float g, u;
                if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                    const auto* xr = x + static_cast<std::int64_t>(gt) * hidden;
                    g = exact_dot_fp8_bf16(codes, row, gs, xr, hidden, Prepacked);
                    u = exact_dot_fp8_bf16(codes, row + intermediate, us, xr, hidden, Prepacked);
                } else {
                    float gsum = 0.0F, usum = 0.0F;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) {
                        gsum += s_red[w][0][tl][rl];
                        usum += s_red[w][1][tl][rl];
                    }
                    g = gsum * gs;
                    u = usum * us;
                }
                val = act(g, u);
            }
            mid_fp32[static_cast<std::int64_t>(gt) * intermediate + row] = val;
        }
    }
}

template <bool Prepacked>
__global__ __launch_bounds__(128, 4) void shared_down_fp8_t8_hmma_kernel(
    const float* __restrict__ mid_fp32, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kWarps  = 4;
    constexpr int kChunkK = 512;
    constexpr int kStride = kChunkK + 8;

    __shared__ __align__(16) half sX[8][kStride];
    __shared__ float s_red[kWarps][8][17];
    __shared__ unsigned s_x_fb[8];
    __shared__ std::uint8_t s_live[8];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int qp_split = qp >> 1;
    const int row_grp  = qp & 1;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int row0     = static_cast<int>(blockIdx.x) * 16;
    const int tok0     = static_cast<int>(blockIdx.y) * 8;
    const int t_cnt    = min(8, tokens - tok0);
    if (t_cnt <= 0) { return; }

    if (tid < 8) {
        const int gt = tok0 + tid;
        s_live[tid]  = (tid < t_cnt && validity.is_valid(gt, tokens)) ? 1u : 0u;
        s_x_fb[tid]  = 0u;
    }
    __syncthreads();

    const int my_row    = row0 + row_grp * 8 + r;
    const bool row_live = my_row < hidden;

    unsigned x_fb_mask = 0u;
    float c[8]{};

    auto mma_fp8_u4 = [&](uint4 w_raw, int k_loc) {
        const uint4 ax0 = *reinterpret_cast<const uint4*>(&sX[r][k_loc]);
        const uint4 ax1 = *reinterpret_cast<const uint4*>(&sX[r][k_loc + 8]);
        half2 b0, b1, b2, b3;
        decode_fp8_quad_scaled(w_raw.x, b0, b1);
        volta_qpn_mma(c, ax0.x, ax0.y, *reinterpret_cast<const unsigned*>(&b0),
                      *reinterpret_cast<const unsigned*>(&b1));
        decode_fp8_quad_scaled(w_raw.y, b2, b3);
        volta_qpn_mma(c, ax0.z, ax0.w, *reinterpret_cast<const unsigned*>(&b2),
                      *reinterpret_cast<const unsigned*>(&b3));
        decode_fp8_quad_scaled(w_raw.z, b0, b1);
        volta_qpn_mma(c, ax1.x, ax1.y, *reinterpret_cast<const unsigned*>(&b0),
                      *reinterpret_cast<const unsigned*>(&b1));
        decode_fp8_quad_scaled(w_raw.w, b2, b3);
        volta_qpn_mma(c, ax1.z, ax1.w, *reinterpret_cast<const unsigned*>(&b2),
                      *reinterpret_cast<const unsigned*>(&b3));
    };

    for (int k0 = 0; k0 < intermediate; k0 += kChunkK) {
        const int chunk_len  = min(kChunkK, intermediate - k0);
        const int chunk_vecs = chunk_len >> 3;
        for (int idx = tid; idx < 8 * chunk_vecs; idx += 128) {
            const int xt = idx / chunk_vecs;
            const int xk = (idx - xt * chunk_vecs) << 3;
            uint4 hx     = make_uint4(0u, 0u, 0u, 0u);
            if (s_live[xt] != 0u) {
                bool fb            = false;
                const float* m_ptr =
                    mid_fp32 + static_cast<std::int64_t>(tok0 + xt) * intermediate + k0 + xk;
                const float4 a     = common::load_vec<float4>(m_ptr);
                const float4 b     = common::load_vec<float4>(m_ptr + 4);
                hx                 = shared_fp32_f4x2_to_fp16_u4_fast(a, b, fb);
                if (fb) { x_fb_mask |= (1u << xt); }
            }
            *reinterpret_cast<uint4*>(&sX[xt][xk]) = hx;
        }
        __syncthreads();

        const int k_base = warp * 128 + qp_split * 16;
        if (k_base < chunk_len) {
            uint4 cur = row_live
                            ? load_fp8_16_elem<Prepacked>(codes, my_row, k0 + k_base, intermediate)
                            : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kl_cur = k_base + s * 32;
                const int kl_nxt = kl_cur + 32;
                uint4 nxt        = make_uint4(0u, 0u, 0u, 0u);
                if (s < 3 && kl_nxt < chunk_len && row_live) {
                    nxt = load_fp8_16_elem<Prepacked>(codes, my_row, k0 + kl_nxt, intermediate);
                }
                if (kl_cur < chunk_len) { mma_fp8_u4(cur, kl_cur); }
                cur = nxt;
            }
        }
        if (k0 + kChunkK < intermediate) { __syncthreads(); }
    }

    if (x_fb_mask) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (x_fb_mask & (1u << t)) { atomicOr(&s_x_fb[t], 1u); }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) { c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8); }

    if (qp_split == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = row_grp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            s_red[warp][tok_local][row_local] = c[i];
        }
    }
    __syncthreads();

    const int tl  = tid >> 4;
    const int rl  = tid & 15;
    const int row = row0 + rl;
    if (tl < t_cnt && row < hidden) {
        const int gt = tok0 + tl;
        float val    = 0.0F;
        if (s_live[tl] != 0u) {
            const float sc = __bfloat162float(scales[row]) * 256.0F;
            if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                val = exact_dot_fp8_fp32(
                    codes, row, sc, mid_fp32 + static_cast<std::int64_t>(gt) * intermediate,
                    intermediate, Prepacked);
            } else {
                val = (s_red[0][tl][rl] + s_red[1][tl][rl] + s_red[2][tl][rl] + s_red[3][tl][rl]) *
                      sc;
            }
        }
        shared_out[static_cast<std::int64_t>(gt) * hidden + row] = __float2bfloat16_rn(val);
    }
}

__device__ __forceinline__ uint4 shared_bf16_u4_to_fp16_u4_track(uint4 raw,
                                                                 unsigned& max_abs) noexcept {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0xffffu;
        const unsigned hi = words[j] >> 16;
        max_abs           = max(max_abs, max(lo & 0x7fffu, hi & 0x7fffu));
        h[j]              = __floats2half2_rn(__uint_as_float(lo << 16), __uint_as_float(hi << 16));
    }
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ uint4 shared_fp32_f4x2_to_fp16_u4_track(float4 a, float4 b,
                                                                   unsigned& max_u) noexcept {
    const float v[8]{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v0 = v[2 * j];
        const float v1 = v[2 * j + 1];
        max_u          = max(max_u, max(__float_as_uint(v0) & 0x7fffffffu,
                                        __float_as_uint(v1) & 0x7fffffffu));
        h[j]           = __floats2half2_rn(v0, v1);
    }
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ void shared_mma_fp8_u4(float (&c)[8], uint4 w_raw, uint4 ax0,
                                                  uint4 ax1) noexcept {
    half2 b0, b1, b2, b3;
    decode_fp8_quad_scaled(w_raw.x, b0, b1);
    volta_qpn_mma(c, ax0.x, ax0.y, *reinterpret_cast<const unsigned*>(&b0),
                  *reinterpret_cast<const unsigned*>(&b1));
    decode_fp8_quad_scaled(w_raw.y, b2, b3);
    volta_qpn_mma(c, ax0.z, ax0.w, *reinterpret_cast<const unsigned*>(&b2),
                  *reinterpret_cast<const unsigned*>(&b3));
    decode_fp8_quad_scaled(w_raw.z, b0, b1);
    volta_qpn_mma(c, ax1.x, ax1.y, *reinterpret_cast<const unsigned*>(&b0),
                  *reinterpret_cast<const unsigned*>(&b1));
    decode_fp8_quad_scaled(w_raw.w, b2, b3);
    volta_qpn_mma(c, ax1.z, ax1.w, *reinterpret_cast<const unsigned*>(&b2),
                  *reinterpret_cast<const unsigned*>(&b3));
}

template <class Act>
__global__ __launch_bounds__(256, 2) void shared_gate_up_fp8_coalesced_t8_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity, Act act,
    float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kWarps   = 8;
    constexpr int kBK      = 512;
    constexpr int kWStride = kBK + 16;
    constexpr int kXStride = kBK + 8;

    union alignas(16) {
        struct {
            std::uint8_t w[16][kWStride];
            half x[8][kXStride];
        } st;
        float partial[kWarps][2][8][9];
    } __shared__ smem;
    __shared__ std::uint8_t s_live[8];
    __shared__ std::uint8_t s_x_fb[8];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int qp_split = qp >> 1;
    const int is_up    = qp & 1;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int row0     = static_cast<int>(blockIdx.x) * 8;
    const int tok0     = static_cast<int>(blockIdx.y) * 8;
    const int t_cnt    = min(8, tokens - tok0);
    if (t_cnt <= 0) { return; }

    if (tid < 8) {
        const int gt = tok0 + tid;
        s_live[tid]  = (tid < t_cnt && validity.is_valid(gt, tokens)) ? 1u : 0u;
        s_x_fb[tid]  = 0u;
    }
    __syncthreads();

    const bool any_live = (s_live[0] | s_live[1] | s_live[2] | s_live[3] | s_live[4] | s_live[5] |
                           s_live[6] | s_live[7]) != 0u;
    if (!any_live) {
        if (tid < 64) {
            const int tl  = tid >> 3;
            const int rl  = tid & 7;
            const int row = row0 + rl;
            if (tl < t_cnt && row < intermediate) {
                mid_fp32[static_cast<std::int64_t>(tok0 + tl) * intermediate + row] = 0.0F;
            }
        }
        return;
    }

    const auto* gp    = codes + static_cast<std::int64_t>(row0 + warp) * hidden;
    const auto* up    = codes + static_cast<std::int64_t>(row0 + warp + intermediate) * hidden;
    const bool x_live = (s_live[warp] != 0u);
    const auto* x_row = x_live ? (x + static_cast<std::int64_t>(tok0 + warp) * hidden) : nullptr;
    const int w_r     = is_up * 8 + r;

    unsigned lane_max = 0u;
    float c[8]{};

    const bool w_ok0 = (lane << 4) < min(kBK, hidden);
    uint4 gcur       = w_ok0 ? __ldcs(reinterpret_cast<const uint4*>(gp) + lane)
                             : make_uint4(0u, 0u, 0u, 0u);
    uint4 ucur       = w_ok0 ? __ldcs(reinterpret_cast<const uint4*>(up) + lane)
                             : make_uint4(0u, 0u, 0u, 0u);

    for (int k0 = 0; k0 < hidden; k0 += kBK) {
        const int chunk_len = min(kBK, hidden - k0);
        uint4 hx0           = make_uint4(0u, 0u, 0u, 0u);
        uint4 hx1           = make_uint4(0u, 0u, 0u, 0u);
        if (x_live) {
            const auto* x_u4 = reinterpret_cast<const uint4*>(x_row + k0);
            if (__builtin_expect(chunk_len == kBK, true)) {
                const uint4 rv0 = __ldg(x_u4 + lane);
                const uint4 rv1 = __ldg(x_u4 + lane + 32);
                hx0             = shared_bf16_u4_to_fp16_u4_track(rv0, lane_max);
                hx1             = shared_bf16_u4_to_fp16_u4_track(rv1, lane_max);
            } else {
                if ((lane << 3) < chunk_len) {
                    hx0 = shared_bf16_u4_to_fp16_u4_track(__ldg(x_u4 + lane), lane_max);
                }
                if (((lane + 32) << 3) < chunk_len) {
                    hx1 = shared_bf16_u4_to_fp16_u4_track(__ldg(x_u4 + lane + 32), lane_max);
                }
            }
        }
        *reinterpret_cast<uint4*>(&smem.st.x[warp][lane << 3])        = hx0;
        *reinterpret_cast<uint4*>(&smem.st.x[warp][(lane + 32) << 3]) = hx1;
        *reinterpret_cast<uint4*>(&smem.st.w[warp][lane << 4])        = gcur;
        *reinterpret_cast<uint4*>(&smem.st.w[warp + 8][lane << 4])    = ucur;
        __syncthreads();

        uint4 gnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 unxt = make_uint4(0u, 0u, 0u, 0u);
        if (k0 + kBK < hidden) {
            if ((lane << 4) < min(kBK, hidden - (k0 + kBK))) {
                gnxt = __ldcs(reinterpret_cast<const uint4*>(gp + k0 + kBK) + lane);
                unxt = __ldcs(reinterpret_cast<const uint4*>(up + k0 + kBK) + lane);
            }
        }

        const int wk = warp * 64 + qp_split * 32;
#pragma unroll
        for (int s = 0; s < 32; s += 16) {
            const uint4 wr  = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][wk + s]);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(&smem.st.x[r][wk + s]);
            const uint4 ax1 = *reinterpret_cast<const uint4*>(&smem.st.x[r][wk + s + 8]);
            shared_mma_fp8_u4(c, wr, ax0, ax1);
        }
        __syncthreads();
        gcur = gnxt;
        ucur = unxt;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lane_max = max(lane_max, __shfl_down_sync(0xffffffffu, lane_max, off));
    }
    if (lane == 0) {
        s_x_fb[warp] = (lane_max > 0x4680u || (lane_max != 0u && lane_max < 0x3980u)) ? 1u : 0u;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) { c[i] += __shfl_xor_sync(0xffffffffu, c[i], 8); }
    if (qp_split == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tl = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int rl = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.partial[warp][is_up][tl][rl] = c[i];
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int tl  = tid >> 3;
        const int rl  = tid & 7;
        const int row = row0 + rl;
        if (tl < t_cnt && row < intermediate) {
            const int gt = tok0 + tl;
            float val    = 0.0F;
            if (s_live[tl] != 0u) {
                const float gs = __bfloat162float(scales[row]) * 256.0F;
                const float us = __bfloat162float(scales[row + intermediate]) * 256.0F;
                float g, u;
                if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                    const auto* xr = x + static_cast<std::int64_t>(gt) * hidden;
                    g              = exact_dot_fp8_bf16(codes, row, gs, xr, hidden, false);
                    u = exact_dot_fp8_bf16(codes, row + intermediate, us, xr, hidden, false);
                } else {
                    float gsum = 0.0F, usum = 0.0F;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) {
                        gsum += smem.partial[w][0][tl][rl];
                        usum += smem.partial[w][1][tl][rl];
                    }
                    g = gsum * gs;
                    u = usum * us;
                }
                val = act(g, u);
            }
            mid_fp32[static_cast<std::int64_t>(gt) * intermediate + row] = val;
        }
    }
}

__global__ __launch_bounds__(256, 1) void shared_down_fp8_coalesced_t8_hmma_kernel(
    const float* __restrict__ mid_fp32, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kWarps   = 8;
    constexpr int kBK      = 512;
    constexpr int kWStride = kBK + 16;
    constexpr int kXStride = kBK + 8;

    union alignas(16) {
        struct {
            std::uint8_t w[32][kWStride];
            half x[8][kXStride];
        } st;
        float partial[kWarps][8 * 32];
    } __shared__ smem;
    __shared__ std::uint8_t s_live[8];
    __shared__ std::uint8_t s_x_fb[8];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int qp    = (lane >> 2) & 3;
    const int r     = (lane & 3) + ((lane >> 4) << 2);
    const int row0  = static_cast<int>(blockIdx.x) * 32;
    const int tok0  = static_cast<int>(blockIdx.y) * 8;
    const int t_cnt = min(8, tokens - tok0);
    if (t_cnt <= 0) { return; }

    if (tid < 8) {
        const int gt = tok0 + tid;
        s_live[tid]  = (tid < t_cnt && validity.is_valid(gt, tokens)) ? 1u : 0u;
        s_x_fb[tid]  = 0u;
    }
    __syncthreads();

    const bool any_live = (s_live[0] | s_live[1] | s_live[2] | s_live[3] | s_live[4] | s_live[5] |
                           s_live[6] | s_live[7]) != 0u;
    if (!any_live) {
        for (int e = tid; e < t_cnt * 32; e += 256) {
            const int tl  = e >> 5;
            const int rl  = e & 31;
            const int row = row0 + rl;
            if (row < hidden) {
                shared_out[static_cast<std::int64_t>(tok0 + tl) * hidden + row] =
                    __float2bfloat16_rn(0.0F);
            }
        }
        return;
    }

    const int w_r    = qp * 8 + r;
    unsigned lane_mu = 0u;
    float c[8]{};

    for (int k0 = 0; k0 < intermediate; k0 += kBK) {
        const int chunk_len = min(kBK, intermediate - k0);
        const bool full_k   = (chunk_len == kBK);
        uint4 wv[4];
        if (__builtin_expect(full_k, true)) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int gr = row0 + p * 8 + warp;
                wv[p]        = __ldcs(reinterpret_cast<const uint4*>(
                                          codes + static_cast<std::int64_t>(gr) * intermediate + k0) +
                                      lane);
            }
        } else {
            const bool k_ok = (lane << 4) < chunk_len;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int gr = row0 + p * 8 + warp;
                wv[p]        = k_ok ? __ldcs(reinterpret_cast<const uint4*>(
                                                 codes + static_cast<std::int64_t>(gr) * intermediate + k0) +
                                             lane)
                                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        uint4 hx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
        if (s_live[warp] != 0u) {
            const auto* m_f4 = reinterpret_cast<const float4*>(
                mid_fp32 + static_cast<std::int64_t>(tok0 + warp) * intermediate + k0);
            if (__builtin_expect(full_k, true)) {
                const float4 a0 = __ldg(m_f4 + (lane << 1));
                const float4 b0 = __ldg(m_f4 + (lane << 1) + 1);
                const float4 a1 = __ldg(m_f4 + ((lane + 32) << 1));
                const float4 b1 = __ldg(m_f4 + ((lane + 32) << 1) + 1);
                hx0             = shared_fp32_f4x2_to_fp16_u4_track(a0, b0, lane_mu);
                hx1             = shared_fp32_f4x2_to_fp16_u4_track(a1, b1, lane_mu);
            } else {
                if ((lane << 3) < chunk_len) {
                    hx0 = shared_fp32_f4x2_to_fp16_u4_track(__ldg(m_f4 + (lane << 1)),
                                                            __ldg(m_f4 + (lane << 1) + 1), lane_mu);
                }
                if (((lane + 32) << 3) < chunk_len) {
                    const int v = lane + 32;
                    hx1         = shared_fp32_f4x2_to_fp16_u4_track(__ldg(m_f4 + (v << 1)),
                                                                    __ldg(m_f4 + (v << 1) + 1),
                                                                    lane_mu);
                }
            }
        }
        *reinterpret_cast<uint4*>(&smem.st.x[warp][lane << 3])        = hx0;
        *reinterpret_cast<uint4*>(&smem.st.x[warp][(lane + 32) << 3]) = hx1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<uint4*>(&smem.st.w[p * 8 + warp][lane << 4]) = wv[p];
        }
        __syncthreads();

        const int wk0 = warp * 64;
#pragma unroll
        for (int s = 0; s < 64; s += 16) {
            const uint4 wr  = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][wk0 + s]);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(&smem.st.x[r][wk0 + s]);
            const uint4 ax1 = *reinterpret_cast<const uint4*>(&smem.st.x[r][wk0 + s + 8]);
            shared_mma_fp8_u4(c, wr, ax0, ax1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lane_mu = max(lane_mu, __shfl_down_sync(0xffffffffu, lane_mu, off));
    }
    if (lane == 0) {
        s_x_fb[warp] =
            (lane_mu > 0x46800000u || (lane_mu != 0u && lane_mu < 0x39800000u)) ? 1u : 0u;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_l = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        smem.partial[warp][tok_l * 32 + volta_qpn_partial_col(tok_l, qp * 8 + col)] = c[i];
    }
    __syncthreads();

    for (int e = tid; e < t_cnt * 32; e += 256) {
        const int tl  = e >> 5;
        const int rl  = e & 31;
        const int row = row0 + rl;
        if (row < hidden) {
            const int gt = tok0 + tl;
            float val    = 0.0F;
            if (s_live[tl] != 0u) {
                const float sc = __bfloat162float(scales[row]) * 256.0F;
                if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                    val = exact_dot_fp8_fp32(
                        codes, row, sc, mid_fp32 + static_cast<std::int64_t>(gt) * intermediate,
                        intermediate, false);
                } else {
                    const int pe = tl * 32 + volta_qpn_partial_col(tl, rl);
                    float sum    = 0.0F;
#pragma unroll
                    for (int w = 0; w < kWarps; ++w) { sum += smem.partial[w][pe]; }
                    val = sum * sc;
                }
            }
            shared_out[static_cast<std::int64_t>(gt) * hidden + row] = __float2bfloat16_rn(val);
        }
    }
}

__global__ __launch_bounds__(256, 2) void shared_down_fp8_coalesced_bm64_t8_hmma_kernel(
    const float* __restrict__ mid_fp32, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kBK      = 256;
    constexpr int kWStride = kBK + 16;
    constexpr int kXStride = kBK + 8;

    union alignas(16) {
        struct {
            std::uint8_t w[64][kWStride];
            half x[8][kXStride];
        } st;
        float partial[4][2][8 * 32];
    } __shared__ smem;
    __shared__ std::uint8_t s_live[8];
    __shared__ std::uint8_t s_x_fb[8];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int qp    = (lane >> 2) & 3;
    const int r     = (lane & 3) + ((lane >> 4) << 2);
    const int row0  = static_cast<int>(blockIdx.x) * 64;
    const int tok0  = static_cast<int>(blockIdx.y) * 8;
    const int t_cnt = min(8, tokens - tok0);
    if (t_cnt <= 0) { return; }

    if (tid < 8) {
        const int gt = tok0 + tid;
        s_live[tid]  = (tid < t_cnt && validity.is_valid(gt, tokens)) ? 1u : 0u;
        s_x_fb[tid]  = 0u;
    }
    __syncthreads();

    const bool any_live = (s_live[0] | s_live[1] | s_live[2] | s_live[3] | s_live[4] | s_live[5] |
                           s_live[6] | s_live[7]) != 0u;
    if (!any_live) {
        for (int e = tid; e < t_cnt * 64; e += 256) {
            const int tl  = e >> 6;
            const int rl  = e & 63;
            const int row = row0 + rl;
            if (row < hidden) {
                shared_out[static_cast<std::int64_t>(tok0 + tl) * hidden + row] =
                    __float2bfloat16_rn(0.0F);
            }
        }
        return;
    }

    const int w_grp   = warp >> 2;
    const int w_k     = warp & 3;
    const int w_r     = w_grp * 32 + qp * 8 + r;
    const int wr0     = tid >> 4;
    const int w_k_off = (tid & 15) << 4;
    unsigned lane_mu  = 0u;
    float c[8]{};

    const bool k_ok0 = w_k_off < min(kBK, intermediate);
    uint4 wc[4];
    if (__builtin_expect(k_ok0, true)) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int gr = row0 + p * 16 + wr0;
            wc[p]        = __ldcs(reinterpret_cast<const uint4*>(
                codes + static_cast<std::int64_t>(gr) * intermediate + w_k_off));
        }
    } else {
#pragma unroll
        for (int p = 0; p < 4; ++p) { wc[p] = make_uint4(0u, 0u, 0u, 0u); }
    }

    for (int k0 = 0; k0 < intermediate; k0 += kBK) {
        const int chunk_len = min(kBK, intermediate - k0);
        uint4 hx            = make_uint4(0u, 0u, 0u, 0u);
        if (s_live[warp] != 0u && (lane << 3) < chunk_len) {
            const float* mp =
                mid_fp32 + static_cast<std::int64_t>(tok0 + warp) * intermediate + k0 + (lane << 3);
            const float4 a = __ldg(reinterpret_cast<const float4*>(mp));
            const float4 b = __ldg(reinterpret_cast<const float4*>(mp + 4));
            hx             = shared_fp32_f4x2_to_fp16_u4_track(a, b, lane_mu);
        }
        *reinterpret_cast<uint4*>(&smem.st.x[warp][lane << 3]) = hx;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            *reinterpret_cast<uint4*>(&smem.st.w[p * 16 + wr0][w_k_off]) = wc[p];
        }
        __syncthreads();

        uint4 wn[4];
        if (k0 + kBK < intermediate) {
            const bool k_okn = w_k_off < min(kBK, intermediate - (k0 + kBK));
            if (__builtin_expect(k_okn, true)) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int gr = row0 + p * 16 + wr0;
                    wn[p]        = __ldcs(reinterpret_cast<const uint4*>(
                        codes + static_cast<std::int64_t>(gr) * intermediate + k0 + kBK + w_k_off));
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) { wn[p] = make_uint4(0u, 0u, 0u, 0u); }
            }
        }

        const int wk0 = w_k * 64;
#pragma unroll
        for (int s = 0; s < 64; s += 16) {
            const uint4 wr  = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][wk0 + s]);
            const uint4 ax0 = *reinterpret_cast<const uint4*>(&smem.st.x[r][wk0 + s]);
            const uint4 ax1 = *reinterpret_cast<const uint4*>(&smem.st.x[r][wk0 + s + 8]);
            shared_mma_fp8_u4(c, wr, ax0, ax1);
        }
        __syncthreads();
        if (k0 + kBK < intermediate) {
#pragma unroll
            for (int p = 0; p < 4; ++p) { wc[p] = wn[p]; }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lane_mu = max(lane_mu, __shfl_down_sync(0xffffffffu, lane_mu, off));
    }
    if (lane == 0) {
        s_x_fb[warp] =
            (lane_mu > 0x46800000u || (lane_mu != 0u && lane_mu < 0x39800000u)) ? 1u : 0u;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_l = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        smem.partial[w_k][w_grp][tok_l * 32 + volta_qpn_partial_col(tok_l, qp * 8 + col)] = c[i];
    }
    __syncthreads();

    for (int e = tid; e < t_cnt * 64; e += 256) {
        const int tl  = e >> 6;
        const int rl  = e & 63;
        const int grp = rl >> 5;
        const int r32 = rl & 31;
        const int row = row0 + rl;
        if (row < hidden) {
            const int gt = tok0 + tl;
            float val    = 0.0F;
            if (s_live[tl] != 0u) {
                const float sc = __bfloat162float(scales[row]) * 256.0F;
                if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                    val = exact_dot_fp8_fp32(
                        codes, row, sc, mid_fp32 + static_cast<std::int64_t>(gt) * intermediate,
                        intermediate, false);
                } else {
                    const int pe    = tl * 32 + volta_qpn_partial_col(tl, r32);
                    const float sum = smem.partial[0][grp][pe] + smem.partial[1][grp][pe] +
                                      smem.partial[2][grp][pe] + smem.partial[3][grp][pe];
                    val = sum * sc;
                }
            }
            shared_out[static_cast<std::int64_t>(gt) * hidden + row] = __float2bfloat16_rn(val);
        }
    }
}

template <bool Prepacked, class Act>
__global__ __launch_bounds__(256, 3) void shared_gate_up_fp8_prefill_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity, Act act,
    float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kBM     = 64;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[kBN][kStride];
        } st;
        float out[kBN][kBM];
    } __shared__ smem;
    __shared__ float s_scale[kBM];
    __shared__ unsigned s_x_fb[kBN];
    __shared__ std::uint8_t s_live[kBN];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    const int row0   = static_cast<int>(blockIdx.x) * 32;
    const int token0 = static_cast<int>(blockIdx.y) * kBN;

    if (tid < kBN) {
        const int tok = token0 + tid;
        s_live[tid]   = (tok < tokens && validity.is_valid(tok, tokens)) ? 1u : 0u;
        s_x_fb[tid]   = 0u;
    }
    if (tid < 32) {
        const int gr        = row0 + tid;
        s_scale[tid]        = (gr < intermediate) ? (__bfloat162float(scales[gr]) * 256.0F) : 0.0F;
        s_scale[tid + 32]   = (gr < intermediate)
                                  ? (__bfloat162float(scales[gr + intermediate]) * 256.0F)
                                  : 0.0F;
    }
    __syncthreads();

    const int w_r   = warp_m * 32 + qp * 8 + r;
    const int x_r0  = warp_n * 16 + r;
    const int x_r1  = x_r0 + 8;

    const int row_a = tid >> 3;
    const int row_b = (tid + 256) >> 3;
    const int k8_c  = tid & 7;

    const int gr0      = row0 + row_a;
    const bool w_live0 = (gr0 < intermediate);
    const bool x_live0 = (s_live[row_a] != 0u);
    const bool x_live1 = (s_live[row_b] != 0u);

    const auto* wg_ptr =
        w_live0 ? (codes + static_cast<std::int64_t>(gr0) * hidden + k8_c * 8) : nullptr;
    const auto* wu_ptr =
        w_live0 ? (codes + static_cast<std::int64_t>(gr0 + intermediate) * hidden + k8_c * 8)
                : nullptr;
    const auto* x_ptr0 =
        x_live0 ? (x + static_cast<std::int64_t>(token0 + row_a) * hidden + k8_c * 8) : nullptr;
    const auto* x_ptr1 =
        x_live1 ? (x + static_cast<std::int64_t>(token0 + row_b) * hidden + k8_c * 8) : nullptr;

    unsigned x_fb0 = 0u, x_fb1 = 0u;
    float c0[8]{};
    float c1[8]{};
    const int k_tiles = hidden / kBK;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt * kBK;
        if constexpr (Prepacked) {
            const int g_sub    = warp & 3;
            const int is_up_w  = warp >> 2;
            const int r_in32   = volta_qpn_row_from_lane(lane);
            const int dst_row  = is_up_w * 32 + r_in32;
            const int tile_idx = (row0 + is_up_w * intermediate) >> 5;
            const int groups16 = hidden >> 4;
            const int g        = (k0 >> 4) + g_sub;
            uint4 cv           = make_uint4(0u, 0u, 0u, 0u);
            if (row0 + r_in32 < intermediate) {
                cv = __ldcs(reinterpret_cast<const uint4*>(codes) +
                            (static_cast<std::int64_t>(tile_idx) * groups16 + g) * 32 + lane);
            }
            __align__(16) half2 h[8];
            decode_fp8_quad_scaled(cv.x, h[0], h[1]);
            decode_fp8_quad_scaled(cv.y, h[2], h[3]);
            decode_fp8_quad_scaled(cv.z, h[4], h[5]);
            decode_fp8_quad_scaled(cv.w, h[6], h[7]);
            *reinterpret_cast<uint4*>(&smem.st.w[dst_row][g_sub * 16])     = *reinterpret_cast<const uint4*>(&h[0]);
            *reinterpret_cast<uint4*>(&smem.st.w[dst_row][g_sub * 16 + 8]) = *reinterpret_cast<const uint4*>(&h[4]);
        } else {
            uint4 hw0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 hw1 = make_uint4(0u, 0u, 0u, 0u);
            if (w_live0) {
                hw0 = fp8_u2_to_fp16_u4_scaled(common::load_vec<uint2>(wg_ptr + k0));
                hw1 = fp8_u2_to_fp16_u4_scaled(common::load_vec<uint2>(wu_ptr + k0));
            }
            *reinterpret_cast<uint4*>(&smem.st.w[row_a][k8_c * 8]) = hw0;
            *reinterpret_cast<uint4*>(&smem.st.w[row_b][k8_c * 8]) = hw1;
        }
        {
            uint4 hx0 = make_uint4(0u, 0u, 0u, 0u);
            if (x_live0) {
                bool fb = false;
                hx0     = shared_bf16_u4_to_fp16_u4_fast(common::load_vec<uint4>(x_ptr0 + k0), fb);
                x_fb0 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&smem.st.x[row_a][k8_c * 8]) = hx0;
        }
        {
            uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
            if (x_live1) {
                bool fb = false;
                hx1     = shared_bf16_u4_to_fp16_u4_fast(common::load_vec<uint4>(x_ptr1 + k0), fb);
                x_fb1 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&smem.st.x[row_b][k8_c * 8]) = hx1;
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.st.x[x_r0][s * 8]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.st.x[x_r1][s * 8]);
            volta_qpn_mma(c0, av0.x, av0.y, bv.x, bv.y);
            volta_qpn_mma(c1, av1.x, av1.y, bv.x, bv.y);
            volta_qpn_mma(c0, av0.z, av0.w, bv.z, bv.w);
            volta_qpn_mma(c1, av1.z, av1.w, bv.z, bv.w);
        }
        __syncthreads();
    }

    if (x_fb0) { atomicOr(&s_x_fb[row_a], 1u); }
    if (x_fb1) { atomicOr(&s_x_fb[row_b], 1u); }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tl0 = warp_n * 16 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int rl  = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
        smem.out[tl0][rl]     = c0[i];
        smem.out[tl0 + 8][rl] = c1[i];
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
                float g, u;
                if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                    const auto* xr = x + static_cast<std::int64_t>(tok) * hidden;
                    g = exact_dot_fp8_bf16(codes, row, s_scale[rl], xr, hidden, Prepacked);
                    u = exact_dot_fp8_bf16(codes, row + intermediate, s_scale[rl + 32], xr, hidden,
                                           Prepacked);
                } else {
                    g = smem.out[tl][rl] * s_scale[rl];
                    u = smem.out[tl][rl + 32] * s_scale[rl + 32];
                }
                val = act(g, u);
            }
            mid_fp32[static_cast<std::int64_t>(tok) * intermediate + row] = val;
        }
    }
}

template <bool Prepacked>
__global__ __launch_bounds__(256, 3) void shared_down_fp8_prefill_hmma_kernel(
    const float* __restrict__ mid_fp32, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, DeviceValidity validity,
    __nv_bfloat16* __restrict__ shared_out, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    constexpr int kBM     = 64;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[kBN][kStride];
        } st;
        float out[kBN][kBM];
    } __shared__ smem;
    __shared__ float s_scale[kBM];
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
        const int gr  = row0 + tid;
        s_scale[tid]  = (gr < hidden) ? (__bfloat162float(scales[gr]) * 256.0F) : 0.0F;
    }
    __syncthreads();

    const int w_r   = warp_m * 32 + qp * 8 + r;
    const int x_r0  = warp_n * 16 + r;
    const int x_r1  = x_r0 + 8;

    const int row_a = tid >> 3;
    const int row_b = (tid + 256) >> 3;
    const int k8_c  = tid & 7;

    const int gr0      = row0 + row_a;
    const int gr1      = row0 + row_b;
    const bool w_live0 = (gr0 < hidden);
    const bool w_live1 = (gr1 < hidden);
    const bool x_live0 = (s_live[row_a] != 0u);
    const bool x_live1 = (s_live[row_b] != 0u);

    const auto* w_ptr0 =
        w_live0 ? (codes + static_cast<std::int64_t>(gr0) * intermediate + k8_c * 8) : nullptr;
    const auto* w_ptr1 =
        w_live1 ? (codes + static_cast<std::int64_t>(gr1) * intermediate + k8_c * 8) : nullptr;
    const float* m_ptr0 =
        x_live0 ? (mid_fp32 + static_cast<std::int64_t>(token0 + row_a) * intermediate + k8_c * 8)
                : nullptr;
    const float* m_ptr1 =
        x_live1 ? (mid_fp32 + static_cast<std::int64_t>(token0 + row_b) * intermediate + k8_c * 8)
                : nullptr;

    unsigned x_fb0 = 0u, x_fb1 = 0u;
    float c0[8]{};
    float c1[8]{};
    const int k_tiles = intermediate / kBK;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt * kBK;
        if constexpr (Prepacked) {
            const int g_sub    = warp & 3;
            const int hi_tile  = warp >> 2;
            const int r_in32   = volta_qpn_row_from_lane(lane);
            const int dst_row  = hi_tile * 32 + r_in32;
            const int tile_idx = (row0 + hi_tile * 32) >> 5;
            const int groups16 = intermediate >> 4;
            const int g        = (k0 >> 4) + g_sub;
            uint4 cv           = make_uint4(0u, 0u, 0u, 0u);
            if (row0 + dst_row < hidden) {
                cv = __ldcs(reinterpret_cast<const uint4*>(codes) +
                            (static_cast<std::int64_t>(tile_idx) * groups16 + g) * 32 + lane);
            }
            __align__(16) half2 h[8];
            decode_fp8_quad_scaled(cv.x, h[0], h[1]);
            decode_fp8_quad_scaled(cv.y, h[2], h[3]);
            decode_fp8_quad_scaled(cv.z, h[4], h[5]);
            decode_fp8_quad_scaled(cv.w, h[6], h[7]);
            *reinterpret_cast<uint4*>(&smem.st.w[dst_row][g_sub * 16])     = *reinterpret_cast<const uint4*>(&h[0]);
            *reinterpret_cast<uint4*>(&smem.st.w[dst_row][g_sub * 16 + 8]) = *reinterpret_cast<const uint4*>(&h[4]);
        } else {
            {
                uint4 hw0 = make_uint4(0u, 0u, 0u, 0u);
                if (w_live0) {
                    hw0 = fp8_u2_to_fp16_u4_scaled(common::load_vec<uint2>(w_ptr0 + k0));
                }
                *reinterpret_cast<uint4*>(&smem.st.w[row_a][k8_c * 8]) = hw0;
            }
            {
                uint4 hw1 = make_uint4(0u, 0u, 0u, 0u);
                if (w_live1) {
                    hw1 = fp8_u2_to_fp16_u4_scaled(common::load_vec<uint2>(w_ptr1 + k0));
                }
                *reinterpret_cast<uint4*>(&smem.st.w[row_b][k8_c * 8]) = hw1;
            }
        }
        {
            uint4 hx0 = make_uint4(0u, 0u, 0u, 0u);
            if (x_live0) {
                bool fb        = false;
                const float4 a = common::load_vec<float4>(m_ptr0 + k0);
                const float4 b = common::load_vec<float4>(m_ptr0 + k0 + 4);
                hx0            = shared_fp32_f4x2_to_fp16_u4_fast(a, b, fb);
                x_fb0 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&smem.st.x[row_a][k8_c * 8]) = hx0;
        }
        {
            uint4 hx1 = make_uint4(0u, 0u, 0u, 0u);
            if (x_live1) {
                bool fb        = false;
                const float4 a = common::load_vec<float4>(m_ptr1 + k0);
                const float4 b = common::load_vec<float4>(m_ptr1 + k0 + 4);
                hx1            = shared_fp32_f4x2_to_fp16_u4_fast(a, b, fb);
                x_fb1 |= static_cast<unsigned>(fb);
            }
            *reinterpret_cast<uint4*>(&smem.st.x[row_b][k8_c * 8]) = hx1;
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const uint4 bv  = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.st.x[x_r0][s * 8]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.st.x[x_r1][s * 8]);
            volta_qpn_mma(c0, av0.x, av0.y, bv.x, bv.y);
            volta_qpn_mma(c1, av1.x, av1.y, bv.x, bv.y);
            volta_qpn_mma(c0, av0.z, av0.w, bv.z, bv.w);
            volta_qpn_mma(c1, av1.z, av1.w, bv.z, bv.w);
        }
        __syncthreads();
    }

    if (x_fb0) { atomicOr(&s_x_fb[row_a], 1u); }
    if (x_fb1) { atomicOr(&s_x_fb[row_b], 1u); }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tl0 = warp_n * 16 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
        const int rl  = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
        smem.out[tl0][rl]     = c0[i];
        smem.out[tl0 + 8][rl] = c1[i];
    }
    __syncthreads();

    // Coalesced 16B (8 BF16) vector stores: 64 tokens x 8 row-groups = 512 vec8 stores
    for (int idx = tid; idx < kBN * 8; idx += 256) {
        const int tl  = idx >> 3;
        const int rl0 = (idx & 7) * 8;
        const int tok = token0 + tl;
        const int r0  = row0 + rl0;
        if (tok < tokens && r0 + 8 <= hidden) {
            __align__(16) __nv_bfloat16 out8[8];
            if (s_live[tl] == 0u) {
                *reinterpret_cast<uint4*>(out8) = make_uint4(0u, 0u, 0u, 0u);
            } else if (__builtin_expect(s_x_fb[tl] != 0u, false)) {
                const float* mr = mid_fp32 + static_cast<std::int64_t>(tok) * intermediate;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = exact_dot_fp8_fp32(codes, r0 + j, s_scale[rl0 + j], mr,
                                                       intermediate, Prepacked);
                    out8[j]       = __float2bfloat16_rn(v);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out8[j] = __float2bfloat16_rn(smem.out[tl][rl0 + j] * s_scale[rl0 + j]);
                }
            }
            *reinterpret_cast<uint4*>(shared_out + static_cast<std::int64_t>(tok) * hidden + r0) =
                *reinterpret_cast<const uint4*>(out8);
        }
    }
}

} // namespace

void validate_shared_qtype(QType qt, const char* role) {
    switch (qt) {
    case QType::BF16:
    case QType::FP8_E4M3FN_ROW_BF16:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK64X64_BF16:
    case QType::MXFP8:
    case QType::NVFP4:
    case QType::NVFP4_MUL:
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::Q8_G32_FP16: return;
    default:
        throw std::invalid_argument(std::string("v100 shared expert: unsupported ") + role +
                                    " weight qtype");
    }
}

void launch_v100_shared_expert(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                               const MoeFfnSpec& ffn, const SharedExpertWeights& weights,
                               DeviceValidity validity, float* mid_fp32,
                               __nv_bfloat16* shared_out, cudaStream_t stream) {
    validate_shared_qtype(weights.gate_up.qtype, "gate_up");
    validate_shared_qtype(weights.down.qtype, "down");
    const auto gu_w = make_shared_weight_view(weights.gate_up);
    const auto dn_w = make_shared_weight_view(weights.down);
    const std::int32_t H = ffn.hidden;
    const std::int32_t I = ffn.intermediate;

    const bool pre_gu      = is_volta_qpn_weight(weights.gate_up);
    const bool pre_dn      = is_volta_qpn_weight(weights.down);
    const bool fast_fp8_gu = (weights.gate_up.qtype == QType::FP8_E4M3FN_ROW_BF16) &&
                             (weights.gate_up.prepared.storage_tag == 0U || pre_gu) &&
                             ((H % 64) == 0) && ((I % 64) == 0);
    const bool fast_fp8_dn = (weights.down.qtype == QType::FP8_E4M3FN_ROW_BF16) &&
                             (weights.down.prepared.storage_tag == 0U || pre_dn) &&
                             ((H % 64) == 0) && ((I % 64) == 0);

    if (fast_fp8_gu && fast_fp8_dn) {
        const auto* gu_codes  = reinterpret_cast<const std::uint8_t*>(gu_w.codes);
        const auto* gu_scales = reinterpret_cast<const __nv_bfloat16*>(gu_w.scales);
        const auto* dn_codes  = reinterpret_cast<const std::uint8_t*>(dn_w.codes);
        const auto* dn_scales = reinterpret_cast<const __nv_bfloat16*>(dn_w.scales);
        auto launch_gu = [&]<bool Pre>() {
            if (tokens == 1) {
                const unsigned gu_blocks =
                    Pre ? static_cast<unsigned>((I + 31) / 32) : static_cast<unsigned>((I + 3) / 4);
                dispatch_moe_activation(ffn.activation, [&](auto act) {
                    shared_gate_up_fp8_t1_kernel<Pre><<<gu_blocks, 128, 0, stream>>>(
                        x_bf16, gu_codes, gu_scales, validity, act, mid_fp32, H, I);
                });
            } else if (tokens <= 64) {
                const dim3 gu_grid(static_cast<unsigned>((I + 7) / 8),
                                   static_cast<unsigned>((tokens + 7) / 8));
                dispatch_moe_activation(ffn.activation, [&](auto act) {
                    if constexpr (Pre) {
                        shared_gate_up_fp8_t8_hmma_kernel<true><<<gu_grid, 256, 0, stream>>>(
                            x_bf16, gu_codes, gu_scales, validity, act, mid_fp32, H, I, tokens);
                    } else {
                        shared_gate_up_fp8_coalesced_t8_hmma_kernel<<<gu_grid, 256, 0, stream>>>(
                            x_bf16, gu_codes, gu_scales, validity, act, mid_fp32, H, I, tokens);
                    }
                });
            } else {
                const dim3 gu_grid(static_cast<unsigned>((I + 31) / 32),
                                   static_cast<unsigned>((tokens + 63) / 64));
                dispatch_moe_activation(ffn.activation, [&](auto act) {
                    shared_gate_up_fp8_prefill_hmma_kernel<Pre><<<gu_grid, 256, 0, stream>>>(
                        x_bf16, gu_codes, gu_scales, validity, act, mid_fp32, H, I, tokens);
                });
            }
            CUDA_CHECK(cudaGetLastError());
        };
        auto launch_dn = [&]<bool Pre>() {
            if (tokens == 1) {
                const unsigned dn_blocks =
                    Pre ? static_cast<unsigned>((H + 31) / 32) : static_cast<unsigned>((H + 3) / 4);
                shared_down_fp8_t1_kernel<Pre><<<dn_blocks, 128, 0, stream>>>(
                    mid_fp32, dn_codes, dn_scales, validity, shared_out, H, I);
            } else if (tokens <= 64) {
                if constexpr (Pre) {
                    const dim3 dn_grid(static_cast<unsigned>((H + 15) / 16),
                                       static_cast<unsigned>((tokens + 7) / 8));
                    shared_down_fp8_t8_hmma_kernel<true><<<dn_grid, 128, 0, stream>>>(
                        mid_fp32, dn_codes, dn_scales, validity, shared_out, H, I, tokens);
                } else if (tokens <= 8) {
                    const dim3 dn_grid(static_cast<unsigned>((H + 31) / 32), 1U);
                    shared_down_fp8_coalesced_t8_hmma_kernel<<<dn_grid, 256, 0, stream>>>(
                        mid_fp32, dn_codes, dn_scales, validity, shared_out, H, I, tokens);
                } else {
                    const dim3 dn_grid(static_cast<unsigned>((H + 63) / 64),
                                       static_cast<unsigned>((tokens + 7) / 8));
                    shared_down_fp8_coalesced_bm64_t8_hmma_kernel<<<dn_grid, 256, 0, stream>>>(
                        mid_fp32, dn_codes, dn_scales, validity, shared_out, H, I, tokens);
                }
            } else {
                const dim3 dn_grid(static_cast<unsigned>((H + 63) / 64),
                                   static_cast<unsigned>((tokens + 63) / 64));
                shared_down_fp8_prefill_hmma_kernel<Pre><<<dn_grid, 256, 0, stream>>>(
                    mid_fp32, dn_codes, dn_scales, validity, shared_out, H, I, tokens);
            }
            CUDA_CHECK(cudaGetLastError());
        };
        if (pre_gu) { launch_gu.template operator()<true>(); }
        else { launch_gu.template operator()<false>(); }
        if (pre_dn) { launch_dn.template operator()<true>(); }
        else { launch_dn.template operator()<false>(); }
        return;
    }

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
