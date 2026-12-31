#pragma once

#include "ninfer/core/weight.h"
#include "common/numeric/math.h"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"
#include "targets/v100/primitives/volta_qpn_meta.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::v100 {

struct WeightDevView {
    QType qtype                = QType::BF16;
    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t padded_k      = 0;
    float weight_scale         = 1.0F;
    std::uint32_t storage_tag  = 0U;
};

inline WeightDevView make_weight_dev_view(const Weight& w) noexcept {
    WeightDevView v{};
    v.qtype        = w.qtype;
    v.qdata        = w.qdata;
    v.qhigh        = w.qhigh;
    v.scales       = w.scales;
    v.n            = w.n;
    v.k            = w.k;
    v.padded_k     = w.padded_shape[1] > 0 ? w.padded_shape[1] : w.k;
    v.weight_scale = w.weight_scale;
    v.storage_tag  = w.prepared.storage_tag;
    return v;
}

// Decode a single weight element (row, col) to FP32 for exact fallback and generic paths.
__device__ __forceinline__ float decode_weight_elem_f32(const WeightDevView& w, int row, int col) {
    const int k = w.k;
    switch (w.qtype) {
    case QType::BF16: {
        const auto* p = static_cast<const __nv_bfloat16*>(w.qdata);
        return __bfloat162float(p[static_cast<std::int64_t>(row) * k + col]);
    }
    case QType::Q8_G32_FP16: {
        const int pad_k  = w.padded_k > 0 ? w.padded_k : ((k + 31) & ~31);
        const int groups = pad_k >> 5;
        const int g      = col >> 5;
        if (w.storage_tag == kV100VoltaQpnTag) {
            const float sc = __half2float(
                static_cast<const __half*>(w.scales)[volta_qpn_q8_scale_index(row, g, groups)]);
            const auto q = static_cast<const std::int8_t*>(
                w.qdata)[volta_qpn_q8_code_byte_offset(row, col, groups)];
            return static_cast<float>(q) * sc;
        }
        const std::int64_t gi = static_cast<std::int64_t>(row) * groups + g;
        const float sc = __half2float(static_cast<const __half*>(w.scales)[gi]);
        const auto q   = static_cast<const std::int8_t*>(w.qdata)[gi * 32 + (col & 31)];
        return static_cast<float>(q) * sc;
    }
    case QType::Q4_G64_FP16: {
        const int pad_k  = w.padded_k > 0 ? w.padded_k : ((k + 63) & ~63);
        const int groups = pad_k >> 6;
        const int g      = col >> 6;
        const int j      = col & 63;
        if (w.storage_tag == kV100VoltaQpnTag) {
            const float sc = __half2float(
                static_cast<const __half*>(w.scales)[volta_qpn_q4_scale_index(row, g, groups)]);
            const std::uint8_t byte = static_cast<const std::uint8_t*>(
                w.qdata)[volta_qpn_q4_code_byte_offset(row, col, groups)];
            const unsigned nib = (j & 1) ? (byte >> 4) : (byte & 0x0fu);
            const int q        = static_cast<int>(nib ^ 0x08u) - 8;
            return static_cast<float>(q) * sc;
        }
        const std::int64_t gi = static_cast<std::int64_t>(row) * groups + g;
        const float sc = __half2float(static_cast<const __half*>(w.scales)[gi]);
        const std::uint8_t byte = static_cast<const std::uint8_t*>(w.qdata)[gi * 32 + (j >> 1)];
        const unsigned nib      = (j & 1) ? (byte >> 4) : (byte & 0x0fu);
        const int q             = static_cast<int>(nib ^ 0x08u) - 8;
        return static_cast<float>(q) * sc;
    }
    case QType::Q5_G64_FP16: {
        const int pad_k  = w.padded_k > 0 ? w.padded_k : ((k + 63) & ~63);
        const int groups = pad_k >> 6;
        const int g      = col >> 6;
        const int j      = col & 63;
        const std::int64_t gi = static_cast<std::int64_t>(row) * groups + g;
        const float sc = __half2float(static_cast<const __half*>(w.scales)[gi]);
        const std::uint8_t byte = static_cast<const std::uint8_t*>(w.qdata)[gi * 32 + (j >> 1)];
        const unsigned lo       = (j & 1) ? (byte >> 4) : (byte & 0x0fu);
        const std::uint8_t hb   = static_cast<const std::uint8_t*>(w.qhigh)[gi * 8 + (j >> 3)];
        const unsigned hi       = (hb >> (j & 7)) & 1u;
        const int q             = static_cast<int>((lo | (hi << 4)) ^ 0x10u) - 16;
        return static_cast<float>(q) * sc;
    }
    case QType::Q6_G64_FP16: {
        const int pad_k  = w.padded_k > 0 ? w.padded_k : ((k + 63) & ~63);
        const int groups = pad_k >> 6;
        const int g      = col >> 6;
        const int j      = col & 63;
        const std::int64_t gi = static_cast<std::int64_t>(row) * groups + g;
        const float sc = __half2float(static_cast<const __half*>(w.scales)[gi]);
        const std::uint8_t byte = static_cast<const std::uint8_t*>(w.qdata)[gi * 32 + (j >> 1)];
        const unsigned lo       = (j & 1) ? (byte >> 4) : (byte & 0x0fu);
        const std::uint8_t hb   = static_cast<const std::uint8_t*>(w.qhigh)[gi * 16 + (j >> 2)];
        const unsigned hi       = (hb >> ((j & 3) * 2)) & 3u;
        const int q             = static_cast<int>((lo | (hi << 4)) ^ 0x20u) - 32;
        return static_cast<float>(q) * sc;
    }
    case QType::FP8_E4M3FN_ROW_BF16: {
        const std::int64_t off = (w.storage_tag == kV100VoltaQpnTag)
                                     ? volta_qpn_fp8_code_offset(row, col, k)
                                     : (static_cast<std::int64_t>(row) * k + col);
        const std::uint8_t code = static_cast<const std::uint8_t*>(w.qdata)[off];
        const float sc = __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
        return decode_e4m3_f32(code) * sc;
    }
    case QType::FP8_E4M3FN_BLOCK128X128_FP32: {
        const std::uint8_t code =
            static_cast<const std::uint8_t*>(w.qdata)[static_cast<std::int64_t>(row) * k + col];
        const int k_blks = (k + 127) >> 7;
        const std::int64_t si =
            static_cast<std::int64_t>(row >> 7) * k_blks + (col >> 7);
        const float sc = static_cast<const float*>(w.scales)[si];
        return decode_e4m3_f32(code) * sc;
    }
    case QType::FP8_E4M3FN_BLOCK128X128_BF16: {
        const std::uint8_t code =
            static_cast<const std::uint8_t*>(w.qdata)[static_cast<std::int64_t>(row) * k + col];
        const int k_blks = (k + 127) >> 7;
        const std::int64_t si =
            static_cast<std::int64_t>(row >> 7) * k_blks + (col >> 7);
        const float sc = __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[si]);
        return decode_e4m3_f32(code) * sc;
    }
    case QType::MXFP8: {
        const std::uint8_t code =
            static_cast<const std::uint8_t*>(w.qdata)[static_cast<std::int64_t>(row) * k + col];
        const int groups = k >> 5;
        const std::uint8_t sb =
            static_cast<const std::uint8_t*>(w.scales)[static_cast<std::int64_t>(row) * groups +
                                                       (col >> 5)];
        return decode_e4m3_f32(code) * common::ue8m0_to_float(sb);
    }
    case QType::NVFP4:
    case QType::NVFP4_MUL: {
        const std::uint8_t byte = static_cast<const std::uint8_t*>(
            w.qdata)[static_cast<std::int64_t>(row) * (k >> 1) + (col >> 1)];
        const unsigned nib    = (col & 1) ? (byte >> 4) : (byte & 0x0fu);
        const int grp         = col >> 4;
        const std::int64_t so = common::nvfp4_scale_byte_offset(row, grp, k);
        const float sc        = decode_e4m3_f32(static_cast<const std::uint8_t*>(w.scales)[so]);
        const float alpha     = (w.qtype == QType::NVFP4_MUL) ? w.weight_scale : (1.0f / w.weight_scale);
        return decode_e2m1_nibble_f32(nib) * sc * alpha;
    }
    case QType::FP4_E2M1_G256_FP32: {
        const std::uint8_t byte = static_cast<const std::uint8_t*>(
            w.qdata)[static_cast<std::int64_t>(row) * (k >> 1) + (col >> 1)];
        const unsigned nib = (col & 1) ? (byte >> 4) : (byte & 0x0fu);
        const int groups   = k >> 8;
        const float sc     = static_cast<const float*>(
            w.scales)[static_cast<std::int64_t>(row) * groups + (col >> 8)];
        return decode_e2m1_nibble_f32(nib) * sc;
    }
    case QType::INT8_ROW_FP32: {
        const auto q =
            static_cast<const std::int8_t*>(w.qdata)[static_cast<std::int64_t>(row) * k + col];
        const float sc = static_cast<const float*>(w.scales)[row];
        return static_cast<float>(q) * sc;
    }
    case QType::INT4_ROW_FP32: {
        const std::uint8_t byte = static_cast<const std::uint8_t*>(
            w.qdata)[static_cast<std::int64_t>(row) * (k >> 1) + (col >> 1)];
        const unsigned nib = (col & 1) ? (byte >> 4) : (byte & 0x0fu);
        const int q        = static_cast<int>(nib ^ 0x08u) - 8;
        const float sc     = static_cast<const float*>(w.scales)[row];
        return static_cast<float>(q) * sc;
    }
    default: return 0.0f;
    }
}

// High-bandwidth vectorized row-strip weight dequantizer -> FP16 [m_strip, k_pad] + per-row shift/fb.
// Each CTA (128 threads) handles one row of W.
__device__ __forceinline__ void compute_f32_row_shift(float max_abs, bool has_nonfinite, int& shift,
                                                      std::uint8_t& fb) {
    if (has_nonfinite) {
        shift = 0;
        fb    = 1u;
        return;
    }
    if (max_abs == 0.0f) {
        shift = 0;
        fb    = 0u;
        return;
    }
    const unsigned bits = __float_as_uint(max_abs);
    const int exp_max   = static_cast<int>((bits >> 23) & 0xffu) - 127;
    // Place max_abs near 2^8 = 256 so FP16 has 8 bits headroom below 65504 and 22 bits above subnormal.
    shift = max(-120, min(120, 8 - exp_max));
    fb    = 0u;
}

} // namespace ninfer::ops::v100
