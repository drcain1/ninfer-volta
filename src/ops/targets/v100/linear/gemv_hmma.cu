#include "targets/v100/linear/internal.h"
#include "targets/v100/linear/weight_decode.cuh"

#include "cuda_bridge.h"
#include "common/linear/split_plan.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::v100 {
namespace {

__device__ __forceinline__ float swiglu_f32(float g, float u, float clamp_limit) {
    if (clamp_limit > 0.0f) {
        g = fminf(g, clamp_limit);
        u = fminf(fmaxf(u, -clamp_limit), clamp_limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

// ============================================================================
// High-bandwidth multi-token streaming warp GEMV (reads each weight row ONCE
// across MT tokens in registers). 128 threads = 4 warps/CTA = 4 rows/CTA.
// Covers all 14 weight formats with specialized fast paths for BF16, FP8_ROW,
// Q4_G64_FP16, Q8_G32_FP16, NVFP4/NVFP4_MUL, MXFP8, FP8_BLOCK128, Q5/Q6.
// ============================================================================
template <QType QT, int MT>
__device__ __forceinline__ void warp_dot_weight_mt(const WeightDevView& w, int row,
                                                   const __nv_bfloat16* const (&x_ptrs)[MT],
                                                   int active_mt, int lane, float (&acc)[MT]) {
#pragma unroll
    for (int t = 0; t < MT; ++t) { acc[t] = 0.0f; }
    const int k = w.k;

    if constexpr (QT == QType::BF16) {
        const auto* w_row = static_cast<const __nv_bfloat16*>(w.qdata) +
                            static_cast<std::int64_t>(row) * k;
        if ((k & 7) == 0 && (reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u) {
            const int vecs  = k >> 3;
            const auto* wv4 = reinterpret_cast<const uint4*>(w_row);
            for (int v = lane; v < vecs; v += 32) {
                const uint4 wv     = common::streaming_load(&wv4[v]);
                const float2 fw0   = common::bf16x2_bits_to_float2(wv.x);
                const float2 fw1   = common::bf16x2_bits_to_float2(wv.y);
                const float2 fw2   = common::bf16x2_bits_to_float2(wv.z);
                const float2 fw3   = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) {
                        const uint4 xv   = common::load_ldg<uint4>(
                            reinterpret_cast<const uint4*>(x_ptrs[t]) + v);
                        const float2 fx0 = common::bf16x2_bits_to_float2(xv.x);
                        const float2 fx1 = common::bf16x2_bits_to_float2(xv.y);
                        const float2 fx2 = common::bf16x2_bits_to_float2(xv.z);
                        const float2 fx3 = common::bf16x2_bits_to_float2(xv.w);
                        acc[t] = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, acc[t]));
                        acc[t] = fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y, acc[t]));
                        acc[t] = fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y, acc[t]));
                        acc[t] = fmaf(fw3.x, fx3.x, fmaf(fw3.y, fx3.y, acc[t]));
                    }
                }
            }
        } else {
            for (int i = lane; i < k; i += 32) {
                const float wf = __bfloat162float(w_row[i]);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) { acc[t] = fmaf(wf, __bfloat162float(x_ptrs[t][i]), acc[t]); }
                }
            }
        }
    } else if constexpr (QT == QType::FP8_E4M3FN_ROW_BF16) {
        const float rsc = __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
        if (w.storage_tag == kV100VoltaQpnTag && (k & 15) == 0) {
            const int groups16 = k >> 4;
            const int qpn_lane = volta_qpn_lane_from_row(row);
            const auto* tile_u4 =
                reinterpret_cast<const uint4*>(w.qdata) +
                static_cast<std::int64_t>(row >> 5) * groups16 * 32 + qpn_lane;
            for (int v = lane; v < groups16; v += 32) {
                const uint4 cv = common::streaming_load(tile_u4 + static_cast<std::int64_t>(v) * 32);
                half2 hw[8];
                decode_fp8_quad_scaled(cv.x, hw[0], hw[1]);
                decode_fp8_quad_scaled(cv.y, hw[2], hw[3]);
                decode_fp8_quad_scaled(cv.z, hw[4], hw[5]);
                decode_fp8_quad_scaled(cv.w, hw[6], hw[7]);
                float2 fw[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { fw[i] = __half22float2(hw[i]); }
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) {
                        const auto* xp  = reinterpret_cast<const uint4*>(x_ptrs[t]) + (v << 1);
                        const uint4 xv0 = common::load_ldg<uint4>(xp);
                        const uint4 xv1 = common::load_ldg<uint4>(xp + 1);
                        const unsigned xb[8]{xv0.x, xv0.y, xv0.z, xv0.w,
                                             xv1.x, xv1.y, xv1.z, xv1.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 fx = common::bf16x2_bits_to_float2(xb[i]);
                            acc[t]          = fmaf(fw[i].x, fx.x, fmaf(fw[i].y, fx.y, acc[t]));
                        }
                    }
                }
            }
            const float eff = rsc * 256.0f;
#pragma unroll
            for (int t = 0; t < MT; ++t) { acc[t] *= eff; }
        } else {
            const auto* c_row = static_cast<const std::uint8_t*>(w.qdata) +
                                static_cast<std::int64_t>(row) * k;
            if ((k & 15) == 0 && (reinterpret_cast<std::uintptr_t>(c_row) & 15u) == 0u) {
                const int vecs16 = k >> 4;
                const auto* cv4  = reinterpret_cast<const uint4*>(c_row);
                for (int v = lane; v < vecs16; v += 32) {
                    const uint4 cv = common::streaming_load(&cv4[v]);
                    half2 hw[8];
                    decode_fp8_quad_scaled(cv.x, hw[0], hw[1]);
                    decode_fp8_quad_scaled(cv.y, hw[2], hw[3]);
                    decode_fp8_quad_scaled(cv.z, hw[4], hw[5]);
                    decode_fp8_quad_scaled(cv.w, hw[6], hw[7]);
                    float2 fw[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) { fw[i] = __half22float2(hw[i]); }
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < active_mt) {
                            const auto* xp  = reinterpret_cast<const uint4*>(x_ptrs[t]) + (v << 1);
                            const uint4 xv0 = common::load_ldg<uint4>(xp);
                            const uint4 xv1 = common::load_ldg<uint4>(xp + 1);
                            const unsigned xb[8]{xv0.x, xv0.y, xv0.z, xv0.w,
                                                 xv1.x, xv1.y, xv1.z, xv1.w};
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float2 fx = common::bf16x2_bits_to_float2(xb[i]);
                                acc[t] = fmaf(fw[i].x, fx.x, fmaf(fw[i].y, fx.y, acc[t]));
                            }
                        }
                    }
                }
                const float eff = rsc * 256.0f;
#pragma unroll
                for (int t = 0; t < MT; ++t) { acc[t] *= eff; }
            } else {
                for (int i = lane; i < k; i += 32) {
                    const float wf = decode_e4m3_f32(c_row[i]) * rsc;
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < active_mt) {
                            acc[t] = fmaf(wf, __bfloat162float(x_ptrs[t][i]), acc[t]);
                        }
                    }
                }
            }
        }
    } else if constexpr (QT == QType::Q4_G64_FP16) {
        const int pad_k         = w.padded_k > 0 ? w.padded_k : ((k + 63) & ~63);
        const int stride_groups = pad_k >> 6;
        const int active_groups = k >> 6;
        if (w.storage_tag == kV100VoltaQpnTag && (k & 63) == 0) {
            const int qpn_lane = volta_qpn_lane_from_row(row);
            const auto* c_tile = reinterpret_cast<const uint4*>(w.qdata) +
                                 static_cast<std::int64_t>(row >> 5) * stride_groups * 64 + qpn_lane;
            const auto* s_tile = static_cast<const __half*>(w.scales) +
                                 static_cast<std::int64_t>(row >> 5) * stride_groups * 32 + qpn_lane;
            for (int g = lane; g < active_groups; g += 32) {
                const float sc  = __half2float(__ldg(s_tile + static_cast<std::int64_t>(g) * 32));
                const uint4 c0  = common::streaming_load(c_tile + static_cast<std::int64_t>(g) * 64);
                const uint4 c1  = common::streaming_load(c_tile + static_cast<std::int64_t>(g) * 64 + 32);
                const unsigned words[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                const int kbase = g * 64;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) {
                        float gsum     = 0.0f;
                        const auto* xp = reinterpret_cast<const uint4*>(x_ptrs[t] + kbase);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint4 xv    = common::load_ldg<uint4>(xp + j);
                            const float2 f0   = common::bf16x2_bits_to_float2(xv.x);
                            const float2 f1   = common::bf16x2_bits_to_float2(xv.y);
                            const float2 f2   = common::bf16x2_bits_to_float2(xv.z);
                            const float2 f3   = common::bf16x2_bits_to_float2(xv.w);
                            const unsigned p4 = words[j] ^ 0x88888888u;
                            gsum = fmaf(q4_nibble_f32(p4 << 19), f0.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 15), f0.y, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 11), f1.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 7), f1.y, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 3), f2.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 >> 1), f2.y, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 >> 5), f3.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 >> 9), f3.y, gsum);
                        }
                        acc[t] = fmaf(gsum, sc, acc[t]);
                    }
                }
            }
        } else if ((k & 63) == 0) {
            const auto* c_row = static_cast<const std::uint8_t*>(w.qdata) +
                                static_cast<std::int64_t>(row) * stride_groups * 32;
            const auto* s_row =
                static_cast<const __half*>(w.scales) + static_cast<std::int64_t>(row) * stride_groups;
            for (int g = lane; g < active_groups; g += 32) {
                const float sc  = __half2float(__ldg(&s_row[g]));
                const auto* cp  = reinterpret_cast<const uint4*>(c_row + g * 32);
                const uint4 c0  = common::streaming_load(cp);
                const uint4 c1  = common::streaming_load(cp + 1);
                const unsigned words[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                const int kbase = g * 64;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) {
                        float gsum     = 0.0f;
                        const auto* xp = reinterpret_cast<const uint4*>(x_ptrs[t] + kbase);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint4 xv    = common::load_ldg<uint4>(xp + j);
                            const float2 f0   = common::bf16x2_bits_to_float2(xv.x);
                            const float2 f1   = common::bf16x2_bits_to_float2(xv.y);
                            const float2 f2   = common::bf16x2_bits_to_float2(xv.z);
                            const float2 f3   = common::bf16x2_bits_to_float2(xv.w);
                            const unsigned p4 = words[j] ^ 0x88888888u;
                            gsum = fmaf(q4_nibble_f32(p4 << 19), f0.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 15), f0.y, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 11), f1.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 7), f1.y, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 << 3), f2.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 >> 1), f2.y, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 >> 5), f3.x, gsum);
                            gsum = fmaf(q4_nibble_f32(p4 >> 9), f3.y, gsum);
                        }
                        acc[t] = fmaf(gsum, sc, acc[t]);
                    }
                }
            }
        } else {
            for (int i = lane; i < k; i += 32) {
                const float wf = decode_weight_elem_f32(w, row, i);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) { acc[t] = fmaf(wf, __bfloat162float(x_ptrs[t][i]), acc[t]); }
                }
            }
        }
    } else if constexpr (QT == QType::NVFP4 || QT == QType::NVFP4_MUL) {
        const int groups  = k >> 4;
        const float alpha = (QT == QType::NVFP4_MUL) ? w.weight_scale : (1.0f / w.weight_scale);
        const auto* c_row = static_cast<const std::uint8_t*>(w.qdata) +
                            static_cast<std::int64_t>(row) * (k >> 1);
        const auto* scales = static_cast<const std::uint8_t*>(w.scales);
        for (int g = lane; g < groups; g += 32) {
            const float sc =
                decode_e4m3_f32(__ldg(&scales[common::nvfp4_scale_byte_offset(row, g, k)])) * alpha;
            const uint2 packed = common::load_ldg<uint2>(
                reinterpret_cast<const uint2*>(c_row + g * 8));
            const unsigned ws[2]{packed.x, packed.y};
            float wf[16];
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const unsigned word = ws[wi];
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const std::uint8_t b = static_cast<std::uint8_t>((word >> (bi * 8)) & 0xffu);
                    const float2 f2      = decode_e2m1_byte_f32x2(b);
                    wf[wi * 8 + bi * 2]     = f2.x;
                    wf[wi * 8 + bi * 2 + 1] = f2.y;
                }
            }
            const int kbase = g * 16;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < active_mt) {
                    const auto* xp  = reinterpret_cast<const uint4*>(x_ptrs[t] + kbase);
                    const uint4 xv0 = common::load_ldg<uint4>(xp);
                    const uint4 xv1 = common::load_ldg<uint4>(xp + 1);
                    const unsigned xb[8]{xv0.x, xv0.y, xv0.z, xv0.w,
                                         xv1.x, xv1.y, xv1.z, xv1.w};
                    float gsum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float2 fx = common::bf16x2_bits_to_float2(xb[i]);
                        gsum = fmaf(wf[2 * i], fx.x, fmaf(wf[2 * i + 1], fx.y, gsum));
                    }
                    acc[t] = fmaf(gsum, sc, acc[t]);
                }
            }
        }
    } else if constexpr (QT == QType::Q8_G32_FP16) {
        const int pad_k         = w.padded_k > 0 ? w.padded_k : ((k + 31) & ~31);
        const int stride_groups = pad_k >> 5;
        const int active_groups = k >> 5;
        if ((k & 31) == 0) {
            const bool is_qpn   = (w.storage_tag == kV100VoltaQpnTag);
            const int qpn_lane  = volta_qpn_lane_from_row(row);
            const auto* c_tile  = reinterpret_cast<const uint4*>(w.qdata) +
                                  static_cast<std::int64_t>(row >> 5) * stride_groups * 64 + qpn_lane;
            const auto* s_tile  = static_cast<const __half*>(w.scales) +
                                  static_cast<std::int64_t>(row >> 5) * stride_groups * 32 + qpn_lane;
            const auto* c_row =
                static_cast<const std::int8_t*>(w.qdata) + static_cast<std::int64_t>(row) * pad_k;
            const auto* s_row =
                static_cast<const __half*>(w.scales) + static_cast<std::int64_t>(row) * stride_groups;
            for (int g = lane; g < active_groups; g += 32) {
                float sc;
                uint4 c0, c1;
                if (is_qpn) {
                    sc = __half2float(__ldg(s_tile + static_cast<std::int64_t>(g) * 32));
                    c0 = common::streaming_load(c_tile + static_cast<std::int64_t>(g) * 64);
                    c1 = common::streaming_load(c_tile + static_cast<std::int64_t>(g) * 64 + 32);
                } else {
                    sc             = __half2float(__ldg(&s_row[g]));
                    const auto* cp = reinterpret_cast<const uint4*>(c_row + g * 32);
                    c0             = common::streaming_load(cp);
                    c1             = common::streaming_load(cp + 1);
                }
                const unsigned ws[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
                const int kbase = g * 32;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) {
                        float gsum     = 0.0f;
                        const auto* xp = reinterpret_cast<const uint4*>(x_ptrs[t] + kbase);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 xv = common::load_ldg<uint4>(xp + j);
                            const unsigned xb[4]{xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                const unsigned cw = ws[j * 2 + p];
                                const float2 f0   = common::bf16x2_bits_to_float2(xb[p * 2]);
                                const float2 f1   = common::bf16x2_bits_to_float2(xb[p * 2 + 1]);
                                gsum = fmaf(static_cast<float>(static_cast<std::int8_t>(cw & 0xffu)),
                                            f0.x, gsum);
                                gsum = fmaf(
                                    static_cast<float>(static_cast<std::int8_t>((cw >> 8) & 0xffu)),
                                    f0.y, gsum);
                                gsum = fmaf(
                                    static_cast<float>(static_cast<std::int8_t>((cw >> 16) & 0xffu)),
                                    f1.x, gsum);
                                gsum = fmaf(
                                    static_cast<float>(static_cast<std::int8_t>(cw >> 24)), f1.y,
                                    gsum);
                            }
                        }
                        acc[t] = fmaf(gsum, sc, acc[t]);
                    }
                }
            }
        } else {
            for (int i = lane; i < k; i += 32) {
                const float wf = decode_weight_elem_f32(w, row, i);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    if (t < active_mt) { acc[t] = fmaf(wf, __bfloat162float(x_ptrs[t][i]), acc[t]); }
                }
            }
        }
    } else if constexpr (QT == QType::MXFP8) {
        const int groups  = k >> 5;
        const auto* c_row = static_cast<const std::uint8_t*>(w.qdata) +
                            static_cast<std::int64_t>(row) * k;
        const auto* s_row = static_cast<const std::uint8_t*>(w.scales) +
                            static_cast<std::int64_t>(row) * groups;
        for (int g = lane; g < groups; g += 32) {
            const float sc = common::ue8m0_to_float(__ldg(&s_row[g])) * 256.0f;
            const auto* cp = reinterpret_cast<const uint4*>(c_row + g * 32);
            const uint4 c0 = common::streaming_load(cp);
            const uint4 c1 = common::streaming_load(cp + 1);
            const unsigned ws[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const int kbase = g * 32;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < active_mt) {
                    float gsum     = 0.0f;
                    const auto* xp = reinterpret_cast<const uint4*>(x_ptrs[t] + kbase);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 xv = common::load_ldg<uint4>(xp + j);
                        half2 h0, h1, h2, h3;
                        decode_fp8_quad_scaled(ws[2 * j], h0, h1);
                        decode_fp8_quad_scaled(ws[2 * j + 1], h2, h3);
                        const float2 fw0 = __half22float2(h0), fw1 = __half22float2(h1);
                        const float2 fw2 = __half22float2(h2), fw3 = __half22float2(h3);
                        const float2 fx0 = common::bf16x2_bits_to_float2(xv.x);
                        const float2 fx1 = common::bf16x2_bits_to_float2(xv.y);
                        const float2 fx2 = common::bf16x2_bits_to_float2(xv.z);
                        const float2 fx3 = common::bf16x2_bits_to_float2(xv.w);
                        gsum = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, gsum));
                        gsum = fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y, gsum));
                        gsum = fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y, gsum));
                        gsum = fmaf(fw3.x, fx3.x, fmaf(fw3.y, fx3.y, gsum));
                    }
                    acc[t] = fmaf(gsum, sc, acc[t]);
                }
            }
        }
    } else {
        // Generic exact streaming warp dot for Q5, Q6, FP8_BLOCK, FP4_G256, INT8_ROW, INT4_ROW.
        for (int i = lane; i < k; i += 32) {
            const float wf = decode_weight_elem_f32(w, row, i);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < active_mt) { acc[t] = fmaf(wf, __bfloat162float(x_ptrs[t][i]), acc[t]); }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) { acc[t] = common::warp_reduce_sum(acc[t]); }
}

template <QType QT, int MT>
__global__ __launch_bounds__(128) void v100_gemv_linear_kernel(
    const __nv_bfloat16* __restrict__ x, WeightDevView w, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out, int tokens) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0   = static_cast<int>(blockIdx.y) * MT;
    if (row >= w.n || t0 >= tokens) { return; }

    const int active_mt = min(MT, tokens - t0);
    const __nv_bfloat16* x_ptrs[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        x_ptrs[t] = (t < active_mt) ? (x + static_cast<std::int64_t>(t0 + t) * w.k) : nullptr;
    }

    float acc[MT];
    warp_dot_weight_mt<QT, MT>(w, row, x_ptrs, active_mt, lane, acc);

    if (lane == 0) {
        const float b = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < active_mt) {
                const std::int64_t idx = static_cast<std::int64_t>(t0 + t) * w.n + row;
                float v                = acc[t] + b;
                if (residual != nullptr) { v += __bfloat162float(residual[idx]); }
                out[idx] = __float2bfloat16_rn(v);
            }
        }
    }
}

struct SplitSliceDev {
    __nv_bfloat16* dst;
    std::int32_t row_begin;
    std::int32_t rows;
    std::int32_t dst_row_offset;
    std::int32_t dst_col_stride; // elements per token column
};

struct SplitPlanDev {
    SplitSliceDev slices[common::kMaxLinearSplitSegments];
    std::int32_t num_slices;
};

inline SplitPlanDev make_split_plan_dev(const common::LinearSplitPlan& plan) noexcept {
    SplitPlanDev d{};
    d.num_slices = plan.count;
    for (std::int32_t i = 0; i < plan.count; ++i) {
        const auto& s              = plan.segments[static_cast<std::size_t>(i)];
        d.slices[i].dst            = static_cast<__nv_bfloat16*>(s.data);
        d.slices[i].row_begin      = s.parent_begin;
        d.slices[i].rows           = s.rows;
        d.slices[i].dst_row_offset = s.row_offset;
        d.slices[i].dst_col_stride = s.dst_ld;
    }
    return d;
}

template <QType QT, int MT>
__global__ __launch_bounds__(128) void v100_gemv_split_kernel(
    const __nv_bfloat16* __restrict__ x, WeightDevView w, const __nv_bfloat16* __restrict__ bias,
    SplitPlanDev split, int tokens) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0   = static_cast<int>(blockIdx.y) * MT;
    if (row >= w.n || t0 >= tokens) { return; }

    const int active_mt = min(MT, tokens - t0);
    const __nv_bfloat16* x_ptrs[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        x_ptrs[t] = (t < active_mt) ? (x + static_cast<std::int64_t>(t0 + t) * w.k) : nullptr;
    }

    float acc[MT];
    warp_dot_weight_mt<QT, MT>(w, row, x_ptrs, active_mt, lane, acc);

    if (lane == 0) {
        const float b = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
        __nv_bfloat16* dst_ptr = nullptr;
        int dst_ld             = 0;
        int local_row          = 0;
        for (int si = 0; si < split.num_slices; ++si) {
            if (row >= split.slices[si].row_begin &&
                row < split.slices[si].row_begin + split.slices[si].rows) {
                dst_ptr   = split.slices[si].dst;
                dst_ld    = split.slices[si].dst_col_stride;
                local_row = split.slices[si].dst_row_offset + (row - split.slices[si].row_begin);
                break;
            }
        }
        if (dst_ptr != nullptr) {
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < active_mt) {
                    dst_ptr[static_cast<std::int64_t>(t0 + t) * dst_ld + local_row] =
                        __float2bfloat16_rn(acc[t] + b);
                }
            }
        }
    }
}

template <QType QT, int MT>
__global__ __launch_bounds__(128) void v100_gemv_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x, WeightDevView w, const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out, int half_n, int tokens, float clamp_limit) {
    __shared__ float s_g[4][MT];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t0   = static_cast<int>(blockIdx.y) * MT;
    if (row >= half_n || t0 >= tokens) { return; }

    const int active_mt = min(MT, tokens - t0);
    const __nv_bfloat16* x_ptrs[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        x_ptrs[t] = (t < active_mt) ? (x + static_cast<std::int64_t>(t0 + t) * w.k) : nullptr;
    }

    float acc[MT];
    warp_dot_weight_mt<QT, MT>(w, row, x_ptrs, active_mt, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MT; ++t) { s_g[warp][t] = acc[t]; }
    }
    warp_dot_weight_mt<QT, MT>(w, row + half_n, x_ptrs, active_mt, lane, acc);

    if (lane == 0) {
        const float bg = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
        const float bu = (bias != nullptr) ? __bfloat162float(bias[row + half_n]) : 0.0f;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < active_mt) {
                const float val = swiglu_f32(s_g[warp][t] + bg, acc[t] + bu, clamp_limit);
                out[static_cast<std::int64_t>(t0 + t) * half_n + row] = __float2bfloat16_rn(val);
            }
        }
    }
}

// ============================================================================
// Wave 3 Volta sm_70 HMMA.884 + VoltaQpn Linear/Split/SwiGlu Engine
// ============================================================================
enum class OutKind : int { Linear = 0, Split = 1, Swiglu = 2 };

struct LinearOutDev {
    __nv_bfloat16* out;
    const __nv_bfloat16* bias;
    const __nv_bfloat16* residual;
    int n;

    __device__ __forceinline__ void store(int row, int tok, float val) const noexcept {
        if (bias != nullptr) { val += __bfloat162float(bias[row]); }
        const std::int64_t idx = static_cast<std::int64_t>(tok) * n + row;
        if (residual != nullptr) { val += __bfloat162float(residual[idx]); }
        out[idx] = __float2bfloat16_rn(val);
    }
};

struct SplitOutDev {
    SplitPlanDev split;
    const __nv_bfloat16* bias;
    int n;

    __device__ __forceinline__ void store(int row, int tok, float val) const noexcept {
        if (bias != nullptr) { val += __bfloat162float(bias[row]); }
        for (int si = 0; si < split.num_slices; ++si) {
            const auto& sl = split.slices[si];
            if (row >= sl.row_begin && row < sl.row_begin + sl.rows) {
                const int local_row = sl.dst_row_offset + (row - sl.row_begin);
                sl.dst[static_cast<std::int64_t>(tok) * sl.dst_col_stride + local_row] =
                    __float2bfloat16_rn(val);
                return;
            }
        }
    }
};

struct SwigluOutDev {
    __nv_bfloat16* out;
    const __nv_bfloat16* bias;
    int half_n;
    float clamp_limit;

    __device__ __forceinline__ void store_pair(int row, int tok, float g, float u) const noexcept {
        if (bias != nullptr) {
            g += __bfloat162float(bias[row]);
            u += __bfloat162float(bias[row + half_n]);
        }
        out[static_cast<std::int64_t>(tok) * half_n + row] =
            __float2bfloat16_rn(swiglu_f32(g, u, clamp_limit));
    }
};

__device__ __forceinline__ unsigned fp8_word_nan_bits(unsigned word) noexcept {
    return (word & 0x7f7f7f7fu) + 0x01010101u;
}

__device__ __forceinline__ void decode_fp8_u4_track_nan(uint4 cw, half2 (&b)[8],
                                                        unsigned& nan_acc) noexcept {
    decode_fp8_quad_scaled(cw.x, b[0], b[1]);
    decode_fp8_quad_scaled(cw.y, b[2], b[3]);
    decode_fp8_quad_scaled(cw.z, b[4], b[5]);
    decode_fp8_quad_scaled(cw.w, b[6], b[7]);
    nan_acc |= fp8_word_nan_bits(cw.x) | fp8_word_nan_bits(cw.y) | fp8_word_nan_bits(cw.z) |
               fp8_word_nan_bits(cw.w);
}

template <int Tiles>
__device__ __forceinline__ void propagate_fp8_nan(unsigned nan_acc, int lane, int qp,
                                                  float (&c)[Tiles][8]) noexcept {
    const unsigned nan_lanes = __ballot_sync(0xffffffffu, (nan_acc & 0x80808080u) != 0u);
    if (__builtin_expect(nan_lanes != 0u, false)) {
        const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int owner_lane = (qp << 2) | (col & 3) | ((col & 4) << 2);
            if ((nan_lanes & (1u << owner_lane)) != 0u) {
#pragma unroll
                for (int t = 0; t < Tiles; ++t) { c[t][i] = qnan; }
            }
        }
    }
}

__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_track(uint4 raw, unsigned& max_abs) noexcept {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 dst[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned lo = w & 0x7fffu;
        const unsigned hi = (w >> 16) & 0x7fffu;
        max_abs           = max(max_abs, max(lo, hi));
        const float2 fv   = common::bf16x2_bits_to_float2(w);
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    return *reinterpret_cast<const uint4*>(dst);
}

__global__ __launch_bounds__(128) void v100_gemv_stage_x_fp16_kernel(
    const __nv_bfloat16* __restrict__ x, half* __restrict__ x_fp16,
    std::uint8_t* __restrict__ x_fb, int k, int tokens) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8   = k >> 3;
    const auto* src_u4 =
        reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k);
    auto* dst_u4 =
        reinterpret_cast<uint4*>(x_fp16 + static_cast<std::int64_t>(tok) * k);

    unsigned mx = 0u;
    for (int idx = tid; idx < k8; idx += 128) {
        dst_u4[idx] = bf16_u4_to_fp16_u4_track(__ldg(src_u4 + idx), mx);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) { mx = max(mx, __shfl_down_sync(0xffffffffu, mx, d)); }
    __shared__ unsigned s_mx[4];
    if (lane == 0) { s_mx[warp] = mx; }
    __syncthreads();
    if (tid == 0) {
        const unsigned m = max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3]));
        x_fb[tok]        = ((m >= 0x4700u) || (m != 0u && m < 0x3d80u)) ? 1u : 0u;
    }
}

__device__ __forceinline__ void fp8_t1_accum_word(unsigned cw_word, unsigned x0, unsigned x1,
                                                  float& acc, unsigned& nan_acc) noexcept {
    half2 h0, h1;
    decode_fp8_quad_scaled(cw_word, h0, h1);
    nan_acc |= fp8_word_nan_bits(cw_word);
    const float2 w0 = __half22float2(h0);
    const float2 w1 = __half22float2(h1);
    const float2 f0 = common::bf16x2_bits_to_float2(x0);
    const float2 f1 = common::bf16x2_bits_to_float2(x1);
    acc             = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, acc));
    acc             = fmaf(w1.x, f1.x, fmaf(w1.y, f1.y, acc));
}

__device__ __forceinline__ float exact_dot_fp8_warp(const __nv_bfloat16* xt,
                                                    const std::uint8_t* codes, float row_scale,
                                                    int row, int k, int lane,
                                                    bool prepacked) noexcept {
    float val = 0.0f;
    for (int col = lane; col < k; col += 32) {
        const std::int64_t off = prepacked ? volta_qpn_fp8_code_offset(row, col, k)
                                           : (static_cast<std::int64_t>(row) * k + col);
        val = fmaf(__bfloat162float(xt[col]), decode_e4m3_f32(codes[off]), val);
    }
    val = common::warp_reduce_sum(val);
    return val * row_scale;
}

template <bool Paired>
__device__ __forceinline__ int qpn_logical_row(int local, int rows) noexcept {
    if constexpr (Paired) {
        return static_cast<int>(blockIdx.x) * 16 + (local & 15) +
               ((local >= 16) ? (rows >> 1) : 0);
    } else {
        return static_cast<int>(blockIdx.x) * 32 + local;
    }
}

// ============================================================================
// 1. Coalesced T == 1 VoltaQpn FP8 GEMV (512B warp loads, L1 x broadcast, FP32 accum)
// ============================================================================
template <int Warps, OutKind Kind, class OutDev>
__global__ __launch_bounds__(Warps * 32, (32 / Warps) > 0 ? (32 / Warps) : 1) void
volta_qpn_fp8_gemv_t1_kernel(const __nv_bfloat16* __restrict__ x,
                             const std::uint8_t* __restrict__ codes,
                             const __nv_bfloat16* __restrict__ scales, OutDev out, int rows,
                             int k) {
    constexpr bool kPaired = (Kind == OutKind::Swiglu);
    __shared__ float s_part[Warps][32];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r_in32 = volta_qpn_row_from_lane(lane);
    const int groups = k >> 4;

    const int src_tile =
        kPaired ? (((qp >= 2) ? (rows >> 6) : 0) + (static_cast<int>(blockIdx.x) >> 1))
                : static_cast<int>(blockIdx.x);
    const int src_lane =
        kPaired ? ((lane & ~12) | ((((static_cast<int>(blockIdx.x) & 1) << 1) | (qp & 1)) << 2))
                : lane;

    const int base_g = groups / Warps;
    const int rem_g  = groups % Warps;
    const int begin  = warp * base_g + (warp < rem_g ? warp : rem_g);
    const int end    = begin + base_g + (warp < rem_g ? 1 : 0);

    const auto* cp = reinterpret_cast<const uint4*>(codes) +
                     static_cast<std::int64_t>(src_tile) * groups * 32 +
                     static_cast<std::int64_t>(begin) * 32 + src_lane;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x);

    float acc           = 0.0f;
    unsigned weight_nan = 0u;

    auto accum_g = [&](int g, uint4 cw) {
        const uint4 x0 = __ldg(x_u4 + g * 2);
        const uint4 x1 = __ldg(x_u4 + g * 2 + 1);
        fp8_t1_accum_word(cw.x, x0.x, x0.y, acc, weight_nan);
        fp8_t1_accum_word(cw.y, x0.z, x0.w, acc, weight_nan);
        fp8_t1_accum_word(cw.z, x1.x, x1.y, acc, weight_nan);
        fp8_t1_accum_word(cw.w, x1.z, x1.w, acc, weight_nan);
    };

    if (begin < end) {
        uint4 cur = __ldcs(cp);
        cp += 32;
        for (int g = begin; g < end; ++g) {
            uint4 nxt{};
            if (g + 1 < end) {
                nxt = __ldcs(cp);
                cp += 32;
            }
            accum_g(g, cur);
            cur = nxt;
        }
    }

    if (__builtin_expect((weight_nan & 0x80808080u) != 0u, false)) {
        acc = __int_as_float(0x7fc00000);
    }
    s_part[warp][r_in32] = acc;
    __syncthreads();

    if constexpr (kPaired) {
        if (tid < 16) {
            const int row = static_cast<int>(blockIdx.x) * 16 + tid;
            if (row < (rows >> 1)) {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    gv += s_part[w][tid];
                    uv += s_part[w][tid + 16];
                }
                gv *= 256.0f * __bfloat162float(scales[row]);
                uv *= 256.0f * __bfloat162float(scales[row + (rows >> 1)]);
                out.store_pair(row, 0, gv, uv);
            }
        }
    } else {
        if (tid < 32) {
            const int row = static_cast<int>(blockIdx.x) * 32 + tid;
            if (row < rows) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) { v += s_part[w][tid]; }
                v *= 256.0f * __bfloat162float(scales[row]);
                out.store(row, 0, v);
            }
        }
    }
}

// Split-K=5 T == 1 VoltaQpn FP8 GEMV for narrow-N wide-K (N<=2048, K>=4096):
// 64 x 5 = 320 CTAs = exact 4 CTAs/SM across all 80 V100 SMs (40 KiB partials in L2!).
template <int Warps, int SplitK>
__global__ __launch_bounds__(Warps * 32, (32 / Warps) > 0 ? (32 / Warps) : 1) void
volta_qpn_fp8_gemv_t1_splitk_kernel(const __nv_bfloat16* __restrict__ x,
                                    const std::uint8_t* __restrict__ codes,
                                    float* __restrict__ partials, int rows, int k) {
    __shared__ float s_part[Warps][32];
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int r_in32      = volta_qpn_row_from_lane(lane);
    const int split       = static_cast<int>(blockIdx.z);
    const int groups      = k >> 4;
    const int total_warps = SplitK * Warps;
    const int global_warp = split * Warps + warp;
    const int base_g      = groups / total_warps;
    const int rem_g       = groups % total_warps;
    const int begin       = global_warp * base_g + (global_warp < rem_g ? global_warp : rem_g);
    const int end         = begin + base_g + (global_warp < rem_g ? 1 : 0);

    const auto* cp = reinterpret_cast<const uint4*>(codes) +
                     static_cast<std::int64_t>(blockIdx.x) * groups * 32 +
                     static_cast<std::int64_t>(begin) * 32 + lane;
    const auto* x_u4    = reinterpret_cast<const uint4*>(x);
    float acc           = 0.0f;
    unsigned weight_nan = 0u;

    auto accum_g = [&](int g, uint4 cw) {
        const uint4 x0 = __ldg(x_u4 + g * 2);
        const uint4 x1 = __ldg(x_u4 + g * 2 + 1);
        fp8_t1_accum_word(cw.x, x0.x, x0.y, acc, weight_nan);
        fp8_t1_accum_word(cw.y, x0.z, x0.w, acc, weight_nan);
        fp8_t1_accum_word(cw.z, x1.x, x1.y, acc, weight_nan);
        fp8_t1_accum_word(cw.w, x1.z, x1.w, acc, weight_nan);
    };

    if (begin < end) {
        uint4 cur = __ldcs(cp);
        cp += 32;
        for (int g = begin; g < end; ++g) {
            uint4 nxt{};
            if (g + 1 < end) {
                nxt = __ldcs(cp);
                cp += 32;
            }
            accum_g(g, cur);
            cur = nxt;
        }
    }
    if (__builtin_expect((weight_nan & 0x80808080u) != 0u, false)) {
        acc = __int_as_float(0x7fc00000);
    }
    s_part[warp][r_in32] = acc;
    __syncthreads();
    if (tid < 32) {
        const int row = static_cast<int>(blockIdx.x) * 32 + tid;
        if (row < rows) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { v += s_part[w][tid]; }
            partials[static_cast<std::int64_t>(split) * rows + row] = v;
        }
    }
}

template <int SplitK>
__global__ __launch_bounds__(128, 4) void volta_qpn_fp8_gemv_t1_splitk_reduce(
    const __nv_bfloat16* __restrict__ scales, const float* __restrict__ partials, LinearOutDev out,
    int rows) {
    const int row = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (row >= rows) { return; }
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < SplitK; ++s) { v += partials[static_cast<std::int64_t>(s) * rows + row]; }
    v *= 256.0f * __bfloat162float(scales[row]);
    out.store(row, 0, v);
}

// ============================================================================
// 2. Pipelined Volta Direct QPN FP8 HMMA.884 (2 <= T <= 16, Linear/Split/SwiGlu)
// Zero barriers inside K-loop; 2x software-pipelined uint4 __ldcs loads;
// zero-bank-conflict partial reduction; exact SWAR NaN + per-token FP32 fallback.
// ============================================================================
template <int Tiles, int Warps, bool Prepacked, bool UseStagedX, OutKind Kind, class OutDev>
__global__ __launch_bounds__(Warps * 32,
                             (Tiles == 1 && Warps == 4)
                                 ? 6
                                 : ((16 / Warps) > 0 ? (16 / Warps) : 1)) void
volta_direct_qpn_fp8_kernel(const __nv_bfloat16* __restrict__ x_all,
                            const half* __restrict__ x_fp16_all,
                            const std::uint8_t* __restrict__ x_fb_all,
                            const std::uint8_t* __restrict__ codes,
                            const __nv_bfloat16* __restrict__ scales, OutDev out, int rows, int k,
                            int total_tokens) {
    constexpr bool kPaired = (Kind == OutKind::Swiglu);
    constexpr int kThreads = Warps * 32;
    __shared__ float partial[Warps][Tiles * 8 * 32];
    __shared__ unsigned s_max[Warps][Tiles * 8];
    __shared__ std::uint8_t s_tok_fb[Tiles * 8];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int token0 = static_cast<int>(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, total_tokens - token0);
    if (tokens <= 0) { return; }
    const auto* x      = x_all + static_cast<std::int64_t>(token0) * k;
    const auto* x_fp16 = UseStagedX ? (x_fp16_all + static_cast<std::int64_t>(token0) * k) : nullptr;

    bool thread_fb = false;
    {
        const int weight_row = qpn_logical_row<kPaired>(qp * 8 + r, rows);
        const int safe_row   = min(weight_row, rows - 1);
        float c[Tiles][8]{};
        unsigned tok_max[Tiles]{};

        const int chunks = k >> 4;
        const int base_c = chunks / Warps;
        const int rem_c  = chunks % Warps;
        const int begin  = warp * base_c + (warp < rem_c ? warp : rem_c);
        const int end    = begin + base_c + (warp < rem_c ? 1 : 0);

        auto consume_act = [&](int group, const half2 (&b)[8]) {
            const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                uint4 raw[2]{};
                const int tok = tile * 8 + r;
                if (tok < tokens) {
                    if constexpr (UseStagedX) {
                        const auto* src = x_fp16 + static_cast<std::int64_t>(tok) * k + group * 16;
                        raw[0]          = __ldg(reinterpret_cast<const uint4*>(src));
                        raw[1]          = __ldg(reinterpret_cast<const uint4*>(src + 8));
                    } else {
                        const auto* src = x + static_cast<std::int64_t>(tok) * k + group * 16;
                        raw[0]          = bf16_u4_to_fp16_u4_track(
                            __ldg(reinterpret_cast<const uint4*>(src)), tok_max[tile]);
                        raw[1]          = bf16_u4_to_fp16_u4_track(
                            __ldg(reinterpret_cast<const uint4*>(src + 8)), tok_max[tile]);
                    }
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    volta_qpn_mma(c[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
                }
            }
        };

        unsigned weight_nan = 0u;
        if constexpr (Prepacked) {
            const int src_tile =
                kPaired ? (((qp >= 2) ? (rows >> 6) : 0) + (static_cast<int>(blockIdx.x) >> 1))
                        : static_cast<int>(blockIdx.x);
            const int src_lane =
                kPaired ? ((lane & ~12) |
                           ((((static_cast<int>(blockIdx.x) & 1) << 1) | (qp & 1)) << 2))
                        : lane;
            const auto* cp = reinterpret_cast<const uint4*>(codes) +
                             static_cast<std::int64_t>(src_tile) * chunks * 32 +
                             static_cast<std::int64_t>(begin) * 32 + src_lane;
            int cb = begin;
            if (cb + 2 <= end) {
                uint4 cur0 = __ldcs(cp);
                uint4 cur1 = __ldcs(cp + 32);
                cp += 64;
                for (; cb + 4 <= end; cb += 2) {
                    const uint4 nxt0 = __ldcs(cp);
                    const uint4 nxt1 = __ldcs(cp + 32);
                    cp += 64;
                    half2 b0[8], b1[8];
                    decode_fp8_u4_track_nan(cur0, b0, weight_nan);
                    consume_act(cb, b0);
                    decode_fp8_u4_track_nan(cur1, b1, weight_nan);
                    consume_act(cb + 1, b1);
                    cur0 = nxt0;
                    cur1 = nxt1;
                }
                {
                    half2 b0[8], b1[8];
                    decode_fp8_u4_track_nan(cur0, b0, weight_nan);
                    consume_act(cb, b0);
                    decode_fp8_u4_track_nan(cur1, b1, weight_nan);
                    consume_act(cb + 1, b1);
                }
                cb += 2;
            }
            for (; cb < end; ++cb) {
                half2 b[8];
                decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
                consume_act(cb, b);
                cp += 32;
            }
        } else {
            const auto* cp =
                reinterpret_cast<const uint4*>(codes + static_cast<std::int64_t>(safe_row) * k) +
                begin;
            int cb = begin;
            if (cb + 2 <= end) {
                uint4 cur0 = __ldcs(cp);
                uint4 cur1 = __ldcs(cp + 1);
                cp += 2;
                for (; cb + 4 <= end; cb += 2) {
                    const uint4 nxt0 = __ldcs(cp);
                    const uint4 nxt1 = __ldcs(cp + 1);
                    cp += 2;
                    half2 b0[8], b1[8];
                    decode_fp8_u4_track_nan(cur0, b0, weight_nan);
                    consume_act(cb, b0);
                    decode_fp8_u4_track_nan(cur1, b1, weight_nan);
                    consume_act(cb + 1, b1);
                    cur0 = nxt0;
                    cur1 = nxt1;
                }
                {
                    half2 b0[8], b1[8];
                    decode_fp8_u4_track_nan(cur0, b0, weight_nan);
                    consume_act(cb, b0);
                    decode_fp8_u4_track_nan(cur1, b1, weight_nan);
                    consume_act(cb + 1, b1);
                }
                cb += 2;
            }
            for (; cb < end; ++cb) {
                half2 b[8];
                decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
                consume_act(cb, b);
                cp += 1;
            }
        }
        propagate_fp8_nan<Tiles>(weight_nan, lane, qp, c);

#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok  = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col  = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ltok = tile * 8 + tok;
                partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] = c[tile][i];
            }
            if constexpr (!UseStagedX) {
                if (qp == 0) { s_max[warp][tile * 8 + r] = tok_max[tile]; }
            }
        }
        __syncthreads();

        if (tid < tokens) {
            bool fb = false;
            if constexpr (UseStagedX) {
                fb = (x_fb_all[token0 + tid] != 0u);
            } else {
                unsigned mx = 0u;
#pragma unroll
                for (int w = 0; w < Warps; ++w) { mx = max(mx, s_max[w][tid]); }
                fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            }
            s_tok_fb[tid] = fb ? 1u : 0u;
            if (fb) { thread_fb = true; }
        }
        for (int e = tid; e < tokens * 32; e += kThreads) {
            const int ltok  = e >> 5;
            const int local = e & 31;
            const int pe    = ltok * 32 + volta_qpn_partial_col(ltok, local);
            float val       = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { val += partial[w][pe]; }
            const int row = qpn_logical_row<kPaired>(local, rows);
            partial[0][pe] =
                (row < rows) ? (val * 256.0f * __bfloat162float(scales[row])) : 0.0f;
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < tokens * 32; e += Warps) {
            const int ltok = e >> 5;
            if (!s_tok_fb[ltok]) { continue; }
            const int local = e & 31;
            const int row   = qpn_logical_row<kPaired>(local, rows);
            float val       = 0.0f;
            if (row < rows) {
                val = exact_dot_fp8_warp(x + static_cast<std::int64_t>(ltok) * k, codes,
                                         __bfloat162float(scales[row]), row, k, lane, Prepacked);
            }
            if (lane == 0) { partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = val; }
        }
        __syncthreads();
    }

    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int tok   = token0 + ltok;
        const int row   = qpn_logical_row<kPaired>(local, rows);
        if constexpr (kPaired) {
            if (local < 16 && row < (rows >> 1)) {
                out.store_pair(row, tok,
                               partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                               partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
            }
        } else {
            if (row < rows) {
                out.store(row, tok, partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
            }
        }
    }
}

// ============================================================================
// 3. Split-K=5 VoltaQpn FP8 HMMA for narrow-N, wide-K (N <= 2048, K >= 4096, T <= 8)
// 64 x 5 = 320 CTAs = exact 4 CTAs/SM across all 80 V100 SMs; consumes staged FP16 x.
// ============================================================================
template <int Warps, int SplitK>
__global__ __launch_bounds__(Warps * 32, (32 / Warps) > 0 ? (32 / Warps) : 1) void
volta_direct_qpn_fp8_splitk_kernel(const half* __restrict__ x_fp16,
                                   const std::uint8_t* __restrict__ codes,
                                   float* __restrict__ partials, int rows, int k, int tokens) {
    constexpr int kThreads = Warps * 32;
    __shared__ float partial[Warps][8 * 32];

    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int qp    = (lane >> 2) & 3;
    const int r     = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int split = static_cast<int>(blockIdx.z);

    float c[8]{};

    const int chunks      = k >> 4;
    const int total_warps = SplitK * Warps;
    const int global_warp = split * Warps + warp;
    const int base_c      = chunks / total_warps;
    const int rem_c       = chunks % total_warps;
    const int begin       = global_warp * base_c + (global_warp < rem_c ? global_warp : rem_c);
    const int end         = begin + base_c + (global_warp < rem_c ? 1 : 0);

    auto consume_fp16 = [&](int group, const half2 (&b)[8]) {
        const auto* bv = reinterpret_cast<const unsigned*>(b);
        uint4 raw[2]{};
        if (r < tokens) {
            const auto* src = x_fp16 + static_cast<std::int64_t>(r) * k + group * 16;
            raw[0]          = __ldg(reinterpret_cast<const uint4*>(src));
            raw[1]          = __ldg(reinterpret_cast<const uint4*>(src + 8));
        }
        const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
        for (int j = 0; j < 8; j += 2) { volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]); }
    };

    const auto* cp = reinterpret_cast<const uint4*>(codes) +
                     static_cast<std::int64_t>(blockIdx.x) * chunks * 32 +
                     static_cast<std::int64_t>(begin) * 32 + lane;
    unsigned weight_nan = 0u;
    int cb              = begin;
    if (cb + 2 <= end) {
        uint4 cur0 = __ldcs(cp);
        uint4 cur1 = __ldcs(cp + 32);
        cp += 64;
        for (; cb + 4 <= end; cb += 2) {
            const uint4 nxt0 = __ldcs(cp);
            const uint4 nxt1 = __ldcs(cp + 32);
            cp += 64;
            half2 b0[8], b1[8];
            decode_fp8_u4_track_nan(cur0, b0, weight_nan);
            consume_fp16(cb, b0);
            decode_fp8_u4_track_nan(cur1, b1, weight_nan);
            consume_fp16(cb + 1, b1);
            cur0 = nxt0;
            cur1 = nxt1;
        }
        {
            half2 b0[8], b1[8];
            decode_fp8_u4_track_nan(cur0, b0, weight_nan);
            consume_fp16(cb, b0);
            decode_fp8_u4_track_nan(cur1, b1, weight_nan);
            consume_fp16(cb + 1, b1);
        }
        cb += 2;
    }
    for (; cb < end; ++cb) {
        half2 b[8];
        decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
        consume_fp16(cb, b);
        cp += 32;
    }
    const unsigned nan_lanes = __ballot_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u);
    if (__builtin_expect(nan_lanes != 0u, false)) {
        const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int owner_lane = (qp << 2) | (col & 3) | ((col & 4) << 2);
            if ((nan_lanes & (1u << owner_lane)) != 0u) { c[i] = qnan; }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        partial[warp][tok * 32 + volta_qpn_partial_col(tok, qp * 8 + col)] = c[i];
    }
    __syncthreads();

    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int local = e & 31;
        const int tok   = e >> 5;
        const int row   = static_cast<int>(blockIdx.x) * 32 + local;
        if (row < rows) {
            const int pe = tok * 32 + volta_qpn_partial_col(tok, local);
            float val    = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { val += partial[w][pe]; }
            partials[(static_cast<std::int64_t>(split) * tokens + tok) * rows + row] = val;
        }
    }
}

template <int SplitK>
__global__ __launch_bounds__(128, 4) void volta_direct_qpn_fp8_splitk_reduce(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ x_fb,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    const float* __restrict__ partials, LinearOutDev out, int rows, int k, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y) * 4 + (tid >> 5);
    if (tok >= tokens) { return; }
    const int local = tid & 31;
    const int row   = static_cast<int>(blockIdx.x) * 32 + local;
    if (row >= rows) { return; }

    float val = 0.0f;
    if (__builtin_expect(x_fb[tok] != 0u, false)) {
        const auto* xt = x + static_cast<std::int64_t>(tok) * k;
        for (int col = 0; col < k; ++col) {
            val = fmaf(__bfloat162float(xt[col]),
                       decode_e4m3_f32(codes[volta_qpn_fp8_code_offset(row, col, k)]), val);
        }
        val *= __bfloat162float(scales[row]);
    } else {
#pragma unroll
        for (int s = 0; s < SplitK; ++s) {
            val += partials[(static_cast<std::int64_t>(s) * tokens + tok) * rows + row];
        }
        val *= 256.0f * __bfloat162float(scales[row]);
    }
    out.store(row, tok, val);
}

// ============================================================================
// 4. Thin-M (17 <= T <= 32, N >= 2048) Single-Pass VoltaQpn FP8 HMMA.884
// Reads VoltaQpn weights 1x across all <=32 tokens using L2-hot staged FP16 x.
// ============================================================================
template <bool UseStagedX, class OutDev>
__global__ __launch_bounds__(128, 6) void volta_thin_qpn_fp8_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const half* __restrict__ x_fp16,
    const std::uint8_t* __restrict__ x_fb_all, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, OutDev out, int rows, int k, int tokens) {
    __shared__ uint4 w_s[4][2][32]; // 4 KiB bank-conflict-free
    __shared__ std::uint8_t s_tok_fb[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int warp_tok0 = warp * 8;
    const int row0      = static_cast<int>(blockIdx.x) * 32;

    const int chunks    = k >> 4;
    const int k_blocks  = (chunks + 3) >> 2;
    const auto* cp_base = reinterpret_cast<const uint4*>(codes) +
                          static_cast<std::int64_t>(blockIdx.x) * chunks * 32 + lane;

    float acc[8]{};
    unsigned tok_max    = 0u;
    unsigned weight_nan = 0u;

    uint4 cw = make_uint4(0u, 0u, 0u, 0u);
    if (warp < chunks) { cw = __ldcs(cp_base + static_cast<std::int64_t>(warp) * 32); }

    const int tok = warp_tok0 + r;
    const bool tok_live = (tok < tokens);

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int load_g = kb * 4 + warp;
        if (load_g < chunks) {
            half2 b[8];
            decode_fp8_u4_track_nan(cw, b, weight_nan);
            const auto* bu4    = reinterpret_cast<const uint4*>(b);
            w_s[warp][0][lane] = bu4[0];
            w_s[warp][1][lane] = bu4[1];
        }
        __syncthreads();

        const int next_g = (kb + 1) * 4 + warp;
        if (next_g < chunks) { cw = __ldcs(cp_base + static_cast<std::int64_t>(next_g) * 32); }

#pragma unroll
        for (int c_idx = 0; c_idx < 4; ++c_idx) {
            const int group = kb * 4 + c_idx;
            if (group >= chunks) { break; }
            const uint4 bw0      = w_s[c_idx][0][lane];
            const uint4 bw1      = w_s[c_idx][1][lane];
            const unsigned bv[8]{bw0.x, bw0.y, bw0.z, bw0.w, bw1.x, bw1.y, bw1.z, bw1.w};
            uint4 raw[2]{};
            if (tok_live) {
                if constexpr (UseStagedX) {
                    const auto* src = x_fp16 + static_cast<std::int64_t>(tok) * k + group * 16;
                    raw[0]          = __ldg(reinterpret_cast<const uint4*>(src));
                    raw[1]          = __ldg(reinterpret_cast<const uint4*>(src + 8));
                } else {
                    const auto* src = x + static_cast<std::int64_t>(tok) * k + group * 16;
                    raw[0] = bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(src)), tok_max);
                    raw[1] = bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(src + 8)), tok_max);
                }
            }
            const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
            for (int j = 0; j < 8; j += 2) { volta_qpn_mma(acc, av[j], av[j + 1], bv[j], bv[j + 1]); }
        }
        if (kb + 1 < k_blocks) { __syncthreads(); }
    }

    // Reduce NaN flags across all 4 warps since each warp decoded 1/4 of K.
    __shared__ unsigned s_nan[4];
    const unsigned wn_warp = __ballot_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u);
    if (lane == 0) { s_nan[warp] = wn_warp; }
    __syncthreads();
    const unsigned nan_lanes = s_nan[0] | s_nan[1] | s_nan[2] | s_nan[3];
    if (__builtin_expect(nan_lanes != 0u, false)) {
        const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int owner_lane = (qp << 2) | (col & 3) | ((col & 4) << 2);
            if ((nan_lanes & (1u << owner_lane)) != 0u) { acc[i] = qnan; }
        }
    }

    bool fb_r = false;
    if (tok_live) {
        if constexpr (UseStagedX) {
            fb_r = (x_fb_all[tok] != 0u);
        } else {
            fb_r = (tok_max >= 0x4700u) || (tok_max != 0u && tok_max < 0x3d80u);
        }
    }
    if (qp == 0) { s_tok_fb[warp_tok0 + r] = fb_r ? 1u : 0u; }
    __syncwarp();
    const bool warp_has_fb = __any_sync(0xffffffffu, fb_r) != 0;

    const int out_rows[4]{
        row0 + qp * 8 + (lane & 2) + 0,
        row0 + qp * 8 + (lane & 2) + 1,
        row0 + qp * 8 + (lane & 2) + 4,
        row0 + qp * 8 + (lane & 2) + 5,
    };
    float wf[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        wf[ri] = (out_rows[ri] < rows) ? (__bfloat162float(scales[out_rows[ri]]) * 256.0f) : 0.0f;
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_in_tile = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int otok        = warp_tok0 + tok_in_tile;
        const int ri          = ((i >> 2) << 1) | (i & 1);
        const int row         = out_rows[ri];
        if (otok < tokens && s_tok_fb[otok] == 0u && row < rows) {
            out.store(row, otok, acc[i] * wf[ri]);
        }
    }

    if (__builtin_expect(warp_has_fb, false)) {
        const int warp_tokens = min(8, max(0, tokens - warp_tok0));
        for (int lt = 0; lt < warp_tokens; ++lt) {
            const int otok = warp_tok0 + lt;
            if (!s_tok_fb[otok]) { continue; }
            for (int local = 0; local < 32; ++local) {
                const int row = row0 + local;
                if (row >= rows) { continue; }
                const float val = exact_dot_fp8_warp(x + static_cast<std::int64_t>(otok) * k, codes,
                                                     __bfloat162float(scales[row]), row, k, lane,
                                                     true);
                if (lane == 0) { out.store(row, otok, val); }
            }
        }
    }
}

// ============================================================================
// 4b. Thin-M (17 <= T <= 32) Single-Pass Volta Q8_G32_FP16 HMMA.884
// Supports Linear, Split, AND SwiGLU (Prepacked VoltaQpn or Raw) for C=4 DFlash2 draft!
// ============================================================================
template <bool Prepacked, bool UseStagedX, OutKind Kind, class OutDev>
__global__ __launch_bounds__(128, 4) void volta_thin_qpn_q8_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const half* __restrict__ x_fp16,
    const std::uint8_t* __restrict__ x_fb_all, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, OutDev out, int rows, int k, int padded_k,
    int tokens) {
    constexpr bool kPaired = (Kind == OutKind::Swiglu);
    constexpr int kGroupK  = 32;
    union alignas(16) {
        struct {
            uint4 w_s[4][4][32]; // 8 KiB bank-conflict-free (4 groups x 4 u4 x 32 lanes)
            float w_sc[4][32];   // 512 B per-group FP32 scales (avoids FP16 scale*code overflow)
        } q;
        float cs[4][8 * 32]; // 4 KiB SwiGLU pair staging
    } __shared__ smem;
    __shared__ std::uint8_t s_tok_fb[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int warp_tok0 = warp * 8;
    const int groups    = k >> 5;
    const int padded_g  = padded_k >> 5;
    const int k_blocks  = (groups + 3) >> 2;

    const int col  = qpn_logical_row<kPaired>(qp * 8 + r, rows);
    const bool good = kPaired ? ((qp < 2) ? (col < (rows >> 1)) : (col < rows)) : (col < rows);
    const int src_tile =
        kPaired ? (((qp >= 2) ? (rows >> 6) : 0) + (static_cast<int>(blockIdx.x) >> 1))
                : static_cast<int>(blockIdx.x);
    const int src_lane =
        kPaired ? ((lane & ~12) | ((((static_cast<int>(blockIdx.x) & 1) << 1) | (qp & 1)) << 2))
                : lane;
    const auto* c_pre = reinterpret_cast<const uint4*>(codes) +
                        static_cast<std::int64_t>(src_tile) * padded_g * 64 + src_lane;
    const auto* s_pre = scales + static_cast<std::int64_t>(src_tile) * padded_g * 32 + src_lane;
    const auto* crow  = codes + static_cast<std::int64_t>(good ? col : 0) * padded_k;
    const auto* srow  = scales + static_cast<std::int64_t>(good ? col : 0) * padded_g;

    auto load_q8 = [&](int g, uint4& c0, uint4& c1, std::uint16_t& sc_b) {
        if constexpr (Prepacked) {
            c0   = __ldcs(c_pre + static_cast<std::int64_t>(g) * 64);
            c1   = __ldcs(c_pre + static_cast<std::int64_t>(g) * 64 + 32);
            sc_b = __ldcs(s_pre + static_cast<std::int64_t>(g) * 32);
        } else if (good) {
            const std::uint8_t* q = crow + static_cast<std::int64_t>(g) * kGroupK;
            c0                    = __ldcs(reinterpret_cast<const uint4*>(q));
            c1                    = __ldcs(reinterpret_cast<const uint4*>(q + 16));
            sc_b                  = __ldg(&srow[g]);
        } else {
            c0   = make_uint4(0u, 0u, 0u, 0u);
            c1   = make_uint4(0u, 0u, 0u, 0u);
            sc_b = 0u;
        }
    };

    const half2 hbias   = __half2half2(__ushort_as_half(0x6480)); // 1152.0f
    const int tok       = warp_tok0 + r;
    const bool tok_live = (tok < tokens);

    float acc[8]{};
    unsigned tok_max = 0u;

    uint4 c0{}, c1{};
    std::uint16_t sc_b = 0u;
    if (warp < groups) { load_q8(warp, c0, c1, sc_b); }

    const int base_l = lane & 0x0e;
    for (int kb = 0; kb < k_blocks; ++kb) {
        const int load_g = kb * 4 + warp;
        if (load_g < groups) {
            smem.q.w_sc[warp][lane] = __half2float(__ushort_as_half(sc_b));
            const unsigned ws[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned w0 = ws[2 * u] ^ 0x80808080u;
                const unsigned w1 = ws[2 * u + 1] ^ 0x80808080u;
                __align__(16) half2 bv_h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned src  = (j < 2) ? w0 : w1;
                    const unsigned bits = __byte_perm(src, 0x64646464u, (j & 1) ? 0x4342u : 0x4140u);
                    bv_h[j] = __hsub2(*reinterpret_cast<const half2*>(&bits), hbias);
                }
                smem.q.w_s[warp][u][lane] = *reinterpret_cast<const uint4*>(bv_h);
            }
        }
        __syncthreads();

        const int next_g = (kb + 1) * 4 + warp;
        if (next_g < groups) { load_q8(next_g, c0, c1, sc_b); }

#pragma unroll
        for (int g_idx = 0; g_idx < 4; ++g_idx) {
            const int g = kb * 4 + g_idx;
            if (g >= groups) { break; }
            float gc[8]{};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 bw   = smem.q.w_s[g_idx][u][lane];
                const auto* bv   = reinterpret_cast<const unsigned*>(&bw);
                const int kbase  = g * kGroupK + u * 8;
                uint4 a_u4{};
                if (tok_live) {
                    if constexpr (UseStagedX) {
                        a_u4 = __ldg(reinterpret_cast<const uint4*>(
                            x_fp16 + static_cast<std::int64_t>(tok) * k + kbase));
                    } else {
                        a_u4 = bf16_u4_to_fp16_u4_track(
                            __ldg(reinterpret_cast<const uint4*>(
                                x + static_cast<std::int64_t>(tok) * k + kbase)),
                            tok_max);
                    }
                }
                const auto* av = reinterpret_cast<const unsigned*>(&a_u4);
                volta_qpn_mma(gc, av[0], av[1], bv[0], bv[1]);
                volta_qpn_mma(gc, av[2], av[3], bv[2], bv[3]);
            }
            const float s0 = smem.q.w_sc[g_idx][base_l];
            const float s1 = smem.q.w_sc[g_idx][base_l | 1];
            const float s4 = smem.q.w_sc[g_idx][base_l | 16];
            const float s5 = smem.q.w_sc[g_idx][base_l | 17];
            acc[0] = fmaf(gc[0], s0, acc[0]);
            acc[1] = fmaf(gc[1], s1, acc[1]);
            acc[2] = fmaf(gc[2], s0, acc[2]);
            acc[3] = fmaf(gc[3], s1, acc[3]);
            acc[4] = fmaf(gc[4], s4, acc[4]);
            acc[5] = fmaf(gc[5], s5, acc[5]);
            acc[6] = fmaf(gc[6], s4, acc[6]);
            acc[7] = fmaf(gc[7], s5, acc[7]);
        }
        if (kb + 1 < k_blocks) { __syncthreads(); }
    }

    bool fb_r = false;
    if (tok_live) {
        if constexpr (UseStagedX) {
            fb_r = (x_fb_all[tok] != 0u);
        } else {
            fb_r = (tok_max >= 0x4700u) || (tok_max != 0u && tok_max < 0x3d80u);
        }
    }
    if (qp == 0) { s_tok_fb[warp_tok0 + r] = fb_r ? 1u : 0u; }
    __syncwarp();
    const bool warp_has_fb = __any_sync(0xffffffffu, fb_r) != 0;

    if constexpr (kPaired) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ltok = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + cl)] = acc[i];
        }
        __syncwarp();
        const int warp_tokens = min(8, max(0, tokens - warp_tok0));
        if (__builtin_expect(warp_has_fb, false)) {
            for (int ltok = 0; ltok < warp_tokens; ++ltok) {
                const int otok = warp_tok0 + ltok;
                if (!s_tok_fb[otok]) { continue; }
                const auto* xt = x + static_cast<std::int64_t>(otok) * k;
                for (int local = 0; local < 32; ++local) {
                    const int row = qpn_logical_row<true>(local, rows);
                    float val     = 0.0f;
                    if (row < rows) {
                        if constexpr (Prepacked) {
                            for (int ci = lane; ci < k; ci += 32) {
                                const float sc = __half2float(__ushort_as_half(
                                    scales[volta_qpn_q8_scale_index(row, ci >> 5, padded_g)]));
                                const auto q = reinterpret_cast<const std::int8_t*>(
                                    codes)[volta_qpn_q8_code_byte_offset(row, ci, padded_g)];
                                val = fmaf(__bfloat162float(xt[ci]), static_cast<float>(q) * sc,
                                           val);
                            }
                        } else {
                            const auto* qr = reinterpret_cast<const std::int8_t*>(
                                codes + static_cast<std::int64_t>(row) * padded_k);
                            const auto* sr = scales + static_cast<std::int64_t>(row) * padded_g;
                            for (int ci = lane; ci < k; ci += 32) {
                                const float sc = __half2float(__ushort_as_half(sr[ci >> 5]));
                                val = fmaf(__bfloat162float(xt[ci]),
                                           static_cast<float>(qr[ci]) * sc, val);
                            }
                        }
                        val = common::warp_reduce_sum(val);
                    }
                    if (lane == 0) {
                        smem.cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, local)] = val;
                    }
                }
            }
            __syncwarp();
        }
        for (int e = lane; e < warp_tokens * 16; e += 32) {
            const int ltok  = e >> 4;
            const int local = e & 15;
            const int row   = qpn_logical_row<true>(local, rows);
            if (row < (rows >> 1)) {
                out.store_pair(row, warp_tok0 + ltok,
                               smem.cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                               smem.cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
            }
        }
    } else {
        const int row0 = static_cast<int>(blockIdx.x) * 32;
        const int out_rows[4]{
            row0 + qp * 8 + (lane & 2) + 0,
            row0 + qp * 8 + (lane & 2) + 1,
            row0 + qp * 8 + (lane & 2) + 4,
            row0 + qp * 8 + (lane & 2) + 5,
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_in_tile = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int otok        = warp_tok0 + tok_in_tile;
            const int ri          = ((i >> 2) << 1) | (i & 1);
            const int row         = out_rows[ri];
            if (otok < tokens && s_tok_fb[otok] == 0u && row < rows) {
                out.store(row, otok, acc[i]);
            }
        }
        if (__builtin_expect(warp_has_fb, false)) {
            const int warp_tokens = min(8, max(0, tokens - warp_tok0));
            for (int lt = 0; lt < warp_tokens; ++lt) {
                const int otok = warp_tok0 + lt;
                if (!s_tok_fb[otok]) { continue; }
                const auto* xt = x + static_cast<std::int64_t>(otok) * k;
                for (int local = 0; local < 32; ++local) {
                    const int row = row0 + local;
                    if (row >= rows) { continue; }
                    float val = 0.0f;
                    if constexpr (Prepacked) {
                        for (int ci = lane; ci < k; ci += 32) {
                            const float sc = __half2float(__ushort_as_half(
                                scales[volta_qpn_q8_scale_index(row, ci >> 5, padded_g)]));
                            const auto q = reinterpret_cast<const std::int8_t*>(
                                codes)[volta_qpn_q8_code_byte_offset(row, ci, padded_g)];
                            val = fmaf(__bfloat162float(xt[ci]), static_cast<float>(q) * sc, val);
                        }
                    } else {
                        const auto* qr = reinterpret_cast<const std::int8_t*>(
                            codes + static_cast<std::int64_t>(row) * padded_k);
                        const auto* sr = scales + static_cast<std::int64_t>(row) * padded_g;
                        for (int ci = lane; ci < k; ci += 32) {
                            const float sc = __half2float(__ushort_as_half(sr[ci >> 5]));
                            val = fmaf(__bfloat162float(xt[ci]), static_cast<float>(qr[ci]) * sc,
                                       val);
                        }
                    }
                    val = common::warp_reduce_sum(val);
                    if (lane == 0) { out.store(row, otok, val); }
                }
            }
        }
    }
}

// ============================================================================
// 5. Native Volta Q8_G32_FP16 HMMA.884 (2 <= T <= 16, Prepacked & Raw, Staged FP16 x)
// Plus Split-K=5 for narrow-N wide-K DFlash2 projections (o_proj, down_proj, fc).
// ============================================================================
template <int Tiles, int SplitK, bool Prepacked, bool UseStagedX, OutKind Kind, class OutDev>
__global__ __launch_bounds__(SplitK * 32, (32 / SplitK / Tiles) > 0 ? (32 / SplitK / Tiles) : 1)
void volta_q8_hmma_kernel(const __nv_bfloat16* __restrict__ x_all,
                          const half* __restrict__ x_fp16_all,
                          const std::uint8_t* __restrict__ x_fb_all,
                          const std::uint8_t* __restrict__ codes,
                          const std::uint16_t* __restrict__ scales, OutDev out, int rows, int k,
                          int padded_k, int total_tokens) {
    constexpr bool kPaired = (Kind == OutKind::Swiglu);
    constexpr int kGroupK  = 32;
    constexpr int kThreads = SplitK * 32;

    __shared__ float cs[SplitK][Tiles * 8 * 32];
    __shared__ unsigned s_max[SplitK][Tiles * 8];
    __shared__ std::uint8_t s_tok_fb[Tiles * 8];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int token0 = static_cast<int>(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, total_tokens - token0);
    if (tokens <= 0) { return; }
    const auto* x      = x_all + static_cast<std::int64_t>(token0) * k;
    const auto* x_fp16 = UseStagedX ? (x_fp16_all + static_cast<std::int64_t>(token0) * k) : nullptr;

    const int col      = qpn_logical_row<kPaired>(qp * 8 + r, rows);
    const bool good    = kPaired ? ((qp < 2) ? (col < (rows >> 1)) : (col < rows)) : (col < rows);
    const int groups   = k >> 5;
    const int padded_g = padded_k >> 5;
    const int base_g   = groups / SplitK;
    const int rem_g    = groups % SplitK;
    const int g0       = warp * base_g + (warp < rem_g ? warp : rem_g);
    const int gend     = g0 + base_g + (warp < rem_g ? 1 : 0);

    const int src_tile =
        kPaired ? (((qp >= 2) ? (rows >> 6) : 0) + (static_cast<int>(blockIdx.x) >> 1))
                : static_cast<int>(blockIdx.x);
    const int src_lane =
        kPaired ? ((lane & ~12) | ((((static_cast<int>(blockIdx.x) & 1) << 1) | (qp & 1)) << 2))
                : lane;
    const auto* c_pre = reinterpret_cast<const uint4*>(codes) +
                        static_cast<std::int64_t>(src_tile) * padded_g * 64 + src_lane;
    const auto* s_pre =
        scales + static_cast<std::int64_t>(src_tile) * padded_g * 32 + src_lane;
    const std::uint8_t* crow =
        codes + static_cast<std::int64_t>(good ? col : 0) * padded_k;
    const std::uint16_t* srow =
        scales + static_cast<std::int64_t>(good ? col : 0) * padded_g;

    auto load_q8 = [&](int g, uint4& c0, uint4& c1, std::uint16_t& sc_b) {
        if constexpr (Prepacked) {
            c0   = __ldcs(c_pre + static_cast<std::int64_t>(g) * 64);
            c1   = __ldcs(c_pre + static_cast<std::int64_t>(g) * 64 + 32);
            sc_b = __ldcs(s_pre + static_cast<std::int64_t>(g) * 32);
        } else if (good) {
            const std::uint8_t* q = crow + static_cast<std::int64_t>(g) * kGroupK;
            c0                    = __ldcs(reinterpret_cast<const uint4*>(q));
            c1                    = __ldcs(reinterpret_cast<const uint4*>(q + 16));
            sc_b                  = __ldg(&srow[g]);
        } else {
            c0   = make_uint4(0u, 0u, 0u, 0u);
            c1   = make_uint4(0u, 0u, 0u, 0u);
            sc_b = 0u;
        }
    };

    float c[Tiles][8]{};
    unsigned tok_max[Tiles]{};
    const half2 hbias = __half2half2(__ushort_as_half(0x6480)); // 1152.0f

    if (g0 < gend) {
        const int base_l = lane & 0x0e;
        uint4 c0, c1;
        std::uint16_t sc_b;
        load_q8(g0, c0, c1, sc_b);
        for (int g = g0; g < gend; ++g) {
            uint4 nc0{}, nc1{};
            std::uint16_t nsc = 0u;
            if (g + 1 < gend) { load_q8(g + 1, nc0, nc1, nsc); }

            float gc[Tiles][8]{};
            const unsigned ws[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned w0 = ws[2 * u] ^ 0x80808080u;
                const unsigned w1 = ws[2 * u + 1] ^ 0x80808080u;
                half2 bv_h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned src  = (j < 2) ? w0 : w1;
                    const unsigned bits = __byte_perm(src, 0x64646464u, (j & 1) ? 0x4342u : 0x4140u);
                    bv_h[j] = __hsub2(*reinterpret_cast<const half2*>(&bits), hbias);
                }
                const auto* bv  = reinterpret_cast<const unsigned*>(bv_h);
                const int kbase = g * kGroupK + u * 8;
#pragma unroll
                for (int tile = 0; tile < Tiles; ++tile) {
                    const int tok = tile * 8 + r;
                    uint4 a_u4{};
                    if (tok < tokens) {
                        if constexpr (UseStagedX) {
                            a_u4 = __ldg(reinterpret_cast<const uint4*>(
                                x_fp16 + static_cast<std::int64_t>(tok) * k + kbase));
                        } else {
                            a_u4 = bf16_u4_to_fp16_u4_track(
                                __ldg(reinterpret_cast<const uint4*>(
                                    x + static_cast<std::int64_t>(tok) * k + kbase)),
                                tok_max[tile]);
                        }
                    }
                    const auto* av = reinterpret_cast<const unsigned*>(&a_u4);
                    volta_qpn_mma(gc[tile], av[0], av[1], bv[0], bv[1]);
                    volta_qpn_mma(gc[tile], av[2], av[3], bv[2], bv[3]);
                }
            }
            const float sc_f = __half2float(__ushort_as_half(sc_b));
            const float s0   = __shfl_sync(0xffffffffu, sc_f, base_l);
            const float s1   = __shfl_sync(0xffffffffu, sc_f, base_l | 1);
            const float s4   = __shfl_sync(0xffffffffu, sc_f, base_l | 16);
            const float s5   = __shfl_sync(0xffffffffu, sc_f, base_l | 17);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                c[tile][0] = fmaf(gc[tile][0], s0, c[tile][0]);
                c[tile][1] = fmaf(gc[tile][1], s1, c[tile][1]);
                c[tile][2] = fmaf(gc[tile][2], s0, c[tile][2]);
                c[tile][3] = fmaf(gc[tile][3], s1, c[tile][3]);
                c[tile][4] = fmaf(gc[tile][4], s4, c[tile][4]);
                c[tile][5] = fmaf(gc[tile][5], s5, c[tile][5]);
                c[tile][6] = fmaf(gc[tile][6], s4, c[tile][6]);
                c[tile][7] = fmaf(gc[tile][7], s5, c[tile][7]);
            }
            c0   = nc0;
            c1   = nc1;
            sc_b = nsc;
        }
    }

#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok  = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok = tile * 8 + tok;
            cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + cl)] = c[tile][i];
        }
        if constexpr (!UseStagedX) {
            if (qp == 0) { s_max[warp][tile * 8 + r] = tok_max[tile]; }
        }
    }
    __syncthreads();

    bool thread_fb = false;
    if (tid < tokens) {
        bool fb = false;
        if constexpr (UseStagedX) {
            fb = (x_fb_all[token0 + tid] != 0u);
        } else {
            unsigned mx = 0u;
#pragma unroll
            for (int w = 0; w < SplitK; ++w) { mx = max(mx, s_max[w][tid]); }
            fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
        }
        s_tok_fb[tid] = fb ? 1u : 0u;
        if (fb) { thread_fb = true; }
    }
    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int pe    = ltok * 32 + volta_qpn_partial_col(ltok, local);
        float val       = 0.0f;
#pragma unroll
        for (int w = 0; w < SplitK; ++w) { val += cs[w][pe]; }
        cs[0][pe] = val;
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < tokens * 32; e += SplitK) {
            const int ltok = e >> 5;
            if (!s_tok_fb[ltok]) { continue; }
            const int local = e & 31;
            const int row   = qpn_logical_row<kPaired>(local, rows);
            float val       = 0.0f;
            if (row < rows) {
                const auto* xt = x + static_cast<std::int64_t>(ltok) * k;
                if constexpr (Prepacked) {
                    for (int col_i = lane; col_i < k; col_i += 32) {
                        const float sc = __half2float(__ushort_as_half(
                            scales[volta_qpn_q8_scale_index(row, col_i >> 5, padded_g)]));
                        const auto q = reinterpret_cast<const std::int8_t*>(
                            codes)[volta_qpn_q8_code_byte_offset(row, col_i, padded_g)];
                        val = fmaf(__bfloat162float(xt[col_i]), static_cast<float>(q) * sc, val);
                    }
                } else {
                    const auto* qr = reinterpret_cast<const std::int8_t*>(
                        codes + static_cast<std::int64_t>(row) * padded_k);
                    const auto* sr = scales + static_cast<std::int64_t>(row) * padded_g;
                    for (int col_i = lane; col_i < k; col_i += 32) {
                        const float sc = __half2float(__ushort_as_half(sr[col_i >> 5]));
                        val = fmaf(__bfloat162float(xt[col_i]), static_cast<float>(qr[col_i]) * sc,
                                   val);
                    }
                }
                val = common::warp_reduce_sum(val);
            }
            if (lane == 0) { cs[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = val; }
        }
        __syncthreads();
    }

    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int tok   = token0 + ltok;
        const int row   = qpn_logical_row<kPaired>(local, rows);
        if constexpr (kPaired) {
            if (local < 16 && row < (rows >> 1)) {
                out.store_pair(row, tok,
                               cs[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                               cs[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
            }
        } else {
            if (row < rows) {
                out.store(row, tok, cs[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
            }
        }
    }
}

template <int Warps, int SplitK>
__global__ __launch_bounds__(Warps * 32, (32 / Warps) > 0 ? (32 / Warps) : 1) void
volta_q8_hmma_splitk_kernel(const half* __restrict__ x_fp16,
                            const std::uint8_t* __restrict__ codes,
                            const std::uint16_t* __restrict__ scales, float* __restrict__ partials,
                            int rows, int k, int padded_k, int tokens) {
    constexpr int kThreads = Warps * 32;
    __shared__ float cs[Warps][8 * 32];

    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int split       = static_cast<int>(blockIdx.z);
    const int groups      = k >> 5;
    const int padded_g    = padded_k >> 5;
    const int total_warps = SplitK * Warps;
    const int global_warp = split * Warps + warp;
    const int base_g      = groups / total_warps;
    const int rem_g       = groups % total_warps;
    const int g0          = global_warp * base_g + (global_warp < rem_g ? global_warp : rem_g);
    const int gend        = g0 + base_g + (global_warp < rem_g ? 1 : 0);

    const auto* c_pre = reinterpret_cast<const uint4*>(codes) +
                        static_cast<std::int64_t>(blockIdx.x) * padded_g * 64 + lane;
    const auto* s_pre =
        scales + static_cast<std::int64_t>(blockIdx.x) * padded_g * 32 + lane;
    const half2 hbias = __half2half2(__ushort_as_half(0x6480)); // 1152.0f

    float c[8]{};
    if (g0 < gend) {
        const int base_l = lane & 0x0e;
        for (int g = g0; g < gend; ++g) {
            const uint4 c0          = __ldcs(c_pre + static_cast<std::int64_t>(g) * 64);
            const uint4 c1          = __ldcs(c_pre + static_cast<std::int64_t>(g) * 64 + 32);
            const std::uint16_t scb = __ldcs(s_pre + static_cast<std::int64_t>(g) * 32);
            float gc[8]{};
            const unsigned ws[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned w0 = ws[2 * u] ^ 0x80808080u;
                const unsigned w1 = ws[2 * u + 1] ^ 0x80808080u;
                half2 bv_h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned src  = (j < 2) ? w0 : w1;
                    const unsigned bits = __byte_perm(src, 0x64646464u, (j & 1) ? 0x4342u : 0x4140u);
                    bv_h[j] = __hsub2(*reinterpret_cast<const half2*>(&bits), hbias);
                }
                const auto* bv   = reinterpret_cast<const unsigned*>(bv_h);
                const uint4 a_u4 = (r < tokens)
                                       ? __ldg(reinterpret_cast<const uint4*>(
                                             x_fp16 + static_cast<std::int64_t>(r) * k + g * 32 +
                                             u * 8))
                                       : make_uint4(0u, 0u, 0u, 0u);
                const auto* av = reinterpret_cast<const unsigned*>(&a_u4);
                volta_qpn_mma(gc, av[0], av[1], bv[0], bv[1]);
                volta_qpn_mma(gc, av[2], av[3], bv[2], bv[3]);
            }
            const float sc_f = __half2float(__ushort_as_half(scb));
            const float s0   = __shfl_sync(0xffffffffu, sc_f, base_l);
            const float s1   = __shfl_sync(0xffffffffu, sc_f, base_l | 1);
            const float s4   = __shfl_sync(0xffffffffu, sc_f, base_l | 16);
            const float s5   = __shfl_sync(0xffffffffu, sc_f, base_l | 17);
            c[0] = fmaf(gc[0], s0, c[0]);
            c[1] = fmaf(gc[1], s1, c[1]);
            c[2] = fmaf(gc[2], s0, c[2]);
            c[3] = fmaf(gc[3], s1, c[3]);
            c[4] = fmaf(gc[4], s4, c[4]);
            c[5] = fmaf(gc[5], s5, c[5]);
            c[6] = fmaf(gc[6], s4, c[6]);
            c[7] = fmaf(gc[7], s5, c[7]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int cl  = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        cs[warp][tok * 32 + volta_qpn_partial_col(tok, qp * 8 + cl)] = c[i];
    }
    __syncthreads();

    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int local = e & 31;
        const int tok   = e >> 5;
        const int row   = static_cast<int>(blockIdx.x) * 32 + local;
        if (row < rows) {
            const int pe = tok * 32 + volta_qpn_partial_col(tok, local);
            float val    = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) { val += cs[w][pe]; }
            partials[(static_cast<std::int64_t>(split) * tokens + tok) * rows + row] = val;
        }
    }
}

template <int SplitK>
__global__ __launch_bounds__(128, 4) void volta_q8_hmma_splitk_reduce(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ x_fb,
    const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const float* __restrict__ partials, LinearOutDev out, int rows, int k, int padded_k,
    int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y) * 4 + (tid >> 5);
    if (tok >= tokens) { return; }
    const int local = tid & 31;
    const int row   = static_cast<int>(blockIdx.x) * 32 + local;
    if (row >= rows) { return; }

    float val = 0.0f;
    if (__builtin_expect(x_fb[tok] != 0u, false)) {
        const int padded_g = padded_k >> 5;
        const auto* xt     = x + static_cast<std::int64_t>(tok) * k;
        for (int col = 0; col < k; ++col) {
            const float sc = __half2float(__ushort_as_half(
                scales[volta_qpn_q8_scale_index(row, col >> 5, padded_g)]));
            const auto q = reinterpret_cast<const std::int8_t*>(
                codes)[volta_qpn_q8_code_byte_offset(row, col, padded_g)];
            val = fmaf(__bfloat162float(xt[col]), static_cast<float>(q) * sc, val);
        }
    } else {
#pragma unroll
        for (int s = 0; s < SplitK; ++s) {
            val += partials[(static_cast<std::int64_t>(s) * tokens + tok) * rows + row];
        }
    }
    out.store(row, tok, val);
}

// ============================================================================
// 6. Native Volta Q4_G64_FP16 HMMA.884 (2 <= T <= 16, Prepacked & Raw)
// Uses exact unscaled Q4 HMMA + FP32 group-scale via 4 warp shuffles (zero scale*q overflow).
// ============================================================================
template <int Tiles, bool Prepacked>
__global__ __launch_bounds__(128, Tiles == 1 ? 8 : 4) void volta_q4_hmma_linear_kernel(
    const __nv_bfloat16* __restrict__ x_all, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, LinearOutDev out, int rows, int k, int padded_groups,
    int total_tokens) {
    constexpr int kSplitK = 4;
    __shared__ float cs[kSplitK][Tiles * 8 * 32];
    __shared__ unsigned s_max[kSplitK][Tiles * 8];
    __shared__ std::uint8_t s_tok_fb[Tiles * 8];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row0   = static_cast<int>(blockIdx.x) * 32;
    const int row    = row0 + qp * 8 + r;
    const bool good  = (row < rows);
    const int token0 = static_cast<int>(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, total_tokens - token0);
    if (tokens <= 0) { return; }
    const auto* x = x_all + static_cast<std::int64_t>(token0) * k;

    const int k_groups = k >> 6;
    const int base_g   = k_groups >> 2;
    const int rem_g    = k_groups & 3;
    const int g0       = warp * base_g + (warp < rem_g ? warp : rem_g);
    const int gend     = g0 + base_g + (warp < rem_g ? 1 : 0);
    const half2 hbias  = __half2half2(__ushort_as_half(0x6408)); // 1032.0f

    const auto* codes_pre = reinterpret_cast<const uint4*>(codes) +
                            static_cast<std::int64_t>(blockIdx.x) * padded_groups * 64 + lane;
    const std::uint16_t* scales_pre =
        scales + static_cast<std::int64_t>(blockIdx.x) * padded_groups * 32 + lane;
    const auto* c_row = codes + static_cast<std::int64_t>(good ? row : 0) * padded_groups * 32;
    const auto* s_row = scales + static_cast<std::int64_t>(good ? row : 0) * padded_groups;

    float c[Tiles][8]{};
    unsigned tok_max[Tiles]{};
    const int base_l = lane & 0x0e;

    for (int g = g0; g < gend; ++g) {
        uint4 cw0{}, cw1{};
        std::uint16_t sc0 = 0u;
        if constexpr (Prepacked) {
            cw0 = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64);
            cw1 = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64 + 32);
            sc0 = good ? __ldcs(scales_pre + static_cast<std::int64_t>(g) * 32) : 0u;
        } else if (good) {
            const auto* cp = reinterpret_cast<const uint4*>(c_row + static_cast<std::int64_t>(g) * 32);
            cw0            = __ldcs(cp);
            cw1            = __ldcs(cp + 1);
            sc0            = __ldg(&s_row[g]);
        }

        float gc[Tiles][8]{};
        const unsigned words[8]{cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const unsigned p4 = words[wi] ^ 0x88888888u;
            half2 b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned byte = (p4 >> (8 * j)) & 0xffu;
                const unsigned bits = ((byte & 0x0fu) | ((byte & 0xf0u) << 12)) | 0x64006400u;
                b[j]                = __hsub2(*reinterpret_cast<const half2*>(&bits), hbias);
            }
            const auto* bv  = reinterpret_cast<const unsigned*>(b);
            const int kbase = g * 64 + wi * 8;
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const int tok = tile * 8 + r;
                uint4 a_u4{};
                if (tok < tokens) {
                    a_u4 = bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(tok) * k + kbase)),
                        tok_max[tile]);
                }
                const auto* av = reinterpret_cast<const unsigned*>(&a_u4);
                volta_qpn_mma(gc[tile], av[0], av[1], bv[0], bv[1]);
                volta_qpn_mma(gc[tile], av[2], av[3], bv[2], bv[3]);
            }
        }
        const float sc_f = __half2float(__ushort_as_half(sc0));
        const float s0   = __shfl_sync(0xffffffffu, sc_f, base_l);
        const float s1   = __shfl_sync(0xffffffffu, sc_f, base_l | 1);
        const float s4   = __shfl_sync(0xffffffffu, sc_f, base_l | 16);
        const float s5   = __shfl_sync(0xffffffffu, sc_f, base_l | 17);
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            c[tile][0] = fmaf(gc[tile][0], s0, c[tile][0]);
            c[tile][1] = fmaf(gc[tile][1], s1, c[tile][1]);
            c[tile][2] = fmaf(gc[tile][2], s0, c[tile][2]);
            c[tile][3] = fmaf(gc[tile][3], s1, c[tile][3]);
            c[tile][4] = fmaf(gc[tile][4], s4, c[tile][4]);
            c[tile][5] = fmaf(gc[tile][5], s5, c[tile][5]);
            c[tile][6] = fmaf(gc[tile][6], s4, c[tile][6]);
            c[tile][7] = fmaf(gc[tile][7], s5, c[tile][7]);
        }
    }

#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok  = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok = tile * 8 + tok;
            cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + cl)] = c[tile][i];
        }
        if (qp == 0) { s_max[warp][tile * 8 + r] = tok_max[tile]; }
    }
    __syncthreads();

    bool thread_fb = false;
    if (tid < tokens) {
        unsigned mx = 0u;
#pragma unroll
        for (int w = 0; w < kSplitK; ++w) { mx = max(mx, s_max[w][tid]); }
        const bool fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
        s_tok_fb[tid] = fb ? 1u : 0u;
        if (fb) { thread_fb = true; }
    }
    for (int e = tid; e < tokens * 32; e += 128) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int pe    = ltok * 32 + volta_qpn_partial_col(ltok, local);
        cs[0][pe]       = cs[0][pe] + cs[1][pe] + cs[2][pe] + cs[3][pe];
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < tokens * 32; e += kSplitK) {
            const int ltok = e >> 5;
            if (!s_tok_fb[ltok]) { continue; }
            const int local = e & 31;
            const int r_out = row0 + local;
            float val       = 0.0f;
            if (r_out < rows) {
                const auto* xt = x + static_cast<std::int64_t>(ltok) * k;
                for (int col = lane; col < k; col += 32) {
                    const int g    = col >> 6;
                    const int j    = col & 63;
                    const float sc = Prepacked
                                         ? __half2float(__ushort_as_half(
                                               scales[volta_qpn_q4_scale_index(r_out, g, padded_groups)]))
                                         : __half2float(__ushort_as_half(
                                               scales[static_cast<std::int64_t>(r_out) * padded_groups + g]));
                    const std::uint8_t byte =
                        Prepacked ? codes[volta_qpn_q4_code_byte_offset(r_out, col, padded_groups)]
                                  : codes[(static_cast<std::int64_t>(r_out) * padded_groups + g) * 32 + (j >> 1)];
                    const unsigned nib = (j & 1) ? (byte >> 4) : (byte & 0x0fu);
                    const int q        = static_cast<int>(nib ^ 0x08u) - 8;
                    val                = fmaf(__bfloat162float(xt[col]), static_cast<float>(q) * sc, val);
                }
                val = common::warp_reduce_sum(val);
            }
            if (lane == 0) { cs[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = val; }
        }
        __syncthreads();
    }

    for (int e = tid; e < tokens * 32; e += 128) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int r_out = row0 + local;
        if (r_out < rows) {
            out.store(r_out, token0 + ltok, cs[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
        }
    }
}

template <OutKind Kind, class OutDev>
bool try_launch_fp8_hmma_common(const Tensor& x, const Weight& w, OutDev out, int tokens,
                                WorkspaceArena* ws, cudaStream_t stream) {
    if (w.qtype != QType::FP8_E4M3FN_ROW_BF16 || (w.k % 64) != 0) { return false; }
    constexpr bool kPaired = (Kind == OutKind::Swiglu);
    const bool is_qpn      = is_volta_qpn_weight(w);
    if (is_qpn && ((kPaired && ((w.n % 64) != 0)) || ((w.n % 32) != 0) || ((w.k % 128) != 0))) {
        return false;
    }
    const bool prepacked = is_qpn;
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const __nv_bfloat16*>(w.scales);

    if (tokens == 1 && prepacked) {
        if constexpr (Kind == OutKind::Linear) {
            if (w.n <= 2048 && w.k >= 4096 && ws != nullptr) {
                constexpr int kSplitK        = 5;
                const std::size_t part_bytes = common::align_up<256>(
                    static_cast<std::size_t>(kSplitK) * static_cast<std::size_t>(w.n) *
                    sizeof(float));
                if (ws->remaining_bytes() >= part_bytes + 256ULL) {
                    auto scope  = ws->scope();
                    auto* parts = reinterpret_cast<float*>(ws->alloc_bytes(part_bytes, 256ULL).data);
                    const dim3 grid(static_cast<unsigned>(w.n / 32), 1u,
                                    static_cast<unsigned>(kSplitK));
                    volta_qpn_fp8_gemv_t1_splitk_kernel<4, kSplitK>
                        <<<grid, 128, 0, stream>>>(xp, codes, parts, w.n, w.k);
                    CUDA_CHECK(cudaGetLastError());
                    volta_qpn_fp8_gemv_t1_splitk_reduce<kSplitK>
                        <<<static_cast<unsigned>(common::div_up(w.n, 128)), 128, 0, stream>>>(
                            scales, parts, out, w.n);
                    CUDA_CHECK(cudaGetLastError());
                    return true;
                }
            }
        }
        const unsigned grid = static_cast<unsigned>(w.n / 32);
        if (w.n <= 4096) {
            volta_qpn_fp8_gemv_t1_kernel<8, Kind><<<grid, 256, 0, stream>>>(
                xp, codes, scales, out, w.n, w.k);
        } else {
            volta_qpn_fp8_gemv_t1_kernel<4, Kind><<<grid, 128, 0, stream>>>(
                xp, codes, scales, out, w.n, w.k);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (tokens < 2) { return false; }

    // Stage BF16 activations once into L2-hot FP16 + per-token fb flags when workspace allows.
    const std::size_t x_fp16_bytes =
        common::align_up<256>(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.k) *
                              sizeof(half));
    const std::size_t x_fb_bytes = common::align_up<256>(static_cast<std::size_t>(tokens));

    // Narrow-N, wide-K Split-K=5 on Linear (e.g. 2048x4096 qsa_out / gdn_out at T=2..8).
    if constexpr (Kind == OutKind::Linear) {
        if (prepacked && tokens <= 8 && w.n <= 2048 && w.k >= 4096 && ws != nullptr) {
            constexpr int kSplitK        = 5;
            const std::size_t part_bytes = common::align_up<256>(
                static_cast<std::size_t>(kSplitK) * static_cast<std::size_t>(tokens) *
                static_cast<std::size_t>(w.n) * sizeof(float));
            if (ws->remaining_bytes() >= part_bytes + x_fp16_bytes + x_fb_bytes + 256ULL) {
                auto scope     = ws->scope();
                auto* x_fp16   = reinterpret_cast<half*>(ws->alloc_bytes(x_fp16_bytes, 256ULL).data);
                auto* x_fb     = reinterpret_cast<std::uint8_t*>(ws->alloc_bytes(x_fb_bytes, 256ULL).data);
                auto* parts    = reinterpret_cast<float*>(ws->alloc_bytes(part_bytes, 256ULL).data);
                v100_gemv_stage_x_fp16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
                    xp, x_fp16, x_fb, w.k, tokens);
                CUDA_CHECK(cudaGetLastError());
                const dim3 grid(static_cast<unsigned>(w.n / 32), 1u, static_cast<unsigned>(kSplitK));
                volta_direct_qpn_fp8_splitk_kernel<8, kSplitK><<<grid, 256, 0, stream>>>(
                    x_fp16, codes, parts, w.n, w.k, tokens);
                CUDA_CHECK(cudaGetLastError());
                const dim3 rgrid(static_cast<unsigned>(w.n / 32),
                                 static_cast<unsigned>(common::div_up(tokens, 4)));
                volta_direct_qpn_fp8_splitk_reduce<kSplitK><<<rgrid, 128, 0, stream>>>(
                    xp, x_fb, codes, scales, parts, out, w.n, w.k, tokens);
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
        }
    }

    // Thin-M 17 <= T <= 32 single-pass weight read on VoltaQpn matrices (C=4 DFlash2).
    if constexpr (!kPaired) {
        if (prepacked && tokens > 16 && tokens <= 32 && w.n >= 2048) {
            const dim3 grid(static_cast<unsigned>(w.n / 32), 1u);
            const bool can_stage = (ws != nullptr) &&
                                   (ws->remaining_bytes() >= x_fp16_bytes + x_fb_bytes + 256ULL);
            if (can_stage) {
                auto scope   = ws->scope();
                auto* x_fp16 = reinterpret_cast<half*>(ws->alloc_bytes(x_fp16_bytes, 256ULL).data);
                auto* x_fb   = reinterpret_cast<std::uint8_t*>(ws->alloc_bytes(x_fb_bytes, 256ULL).data);
                v100_gemv_stage_x_fp16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
                    xp, x_fp16, x_fb, w.k, tokens);
                CUDA_CHECK(cudaGetLastError());
                volta_thin_qpn_fp8_hmma_kernel<true><<<grid, 128, 0, stream>>>(
                    xp, x_fp16, x_fb, codes, scales, out, w.n, w.k, tokens);
            } else {
                volta_thin_qpn_fp8_hmma_kernel<false><<<grid, 128, 0, stream>>>(
                    xp, nullptr, nullptr, codes, scales, out, w.n, w.k, tokens);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }

    if (tokens > 16) { return false; }

    const bool stage_x = (ws != nullptr) && (w.n >= 2048) &&
                         (ws->remaining_bytes() >= x_fp16_bytes + x_fb_bytes + 256ULL);
    auto launch_direct = [&]<bool Pre, bool Staged>(const half* xh, const std::uint8_t* xfb) {
        const unsigned gx = static_cast<unsigned>(common::div_up(w.n, 32));
        if (tokens <= 8) {
            if (w.n <= 4096 && w.k >= 1024) {
                volta_direct_qpn_fp8_kernel<1, 8, Pre, Staged, Kind>
                    <<<dim3(gx, 1u), 256, 0, stream>>>(xp, xh, xfb, codes, scales, out, w.n, w.k,
                                                       tokens);
            } else {
                volta_direct_qpn_fp8_kernel<1, 4, Pre, Staged, Kind>
                    <<<dim3(gx, 1u), 128, 0, stream>>>(xp, xh, xfb, codes, scales, out, w.n, w.k,
                                                       tokens);
            }
        } else {
            volta_direct_qpn_fp8_kernel<2, 4, Pre, Staged, Kind><<<dim3(gx, 1u), 128, 0, stream>>>(
                xp, xh, xfb, codes, scales, out, w.n, w.k, tokens);
        }
    };
    if (stage_x) {
        auto scope   = ws->scope();
        auto* x_fp16 = reinterpret_cast<half*>(ws->alloc_bytes(x_fp16_bytes, 256ULL).data);
        auto* x_fb   = reinterpret_cast<std::uint8_t*>(ws->alloc_bytes(x_fb_bytes, 256ULL).data);
        v100_gemv_stage_x_fp16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
            xp, x_fp16, x_fb, w.k, tokens);
        CUDA_CHECK(cudaGetLastError());
        if (prepacked) { launch_direct.template operator()<true, true>(x_fp16, x_fb); }
        else { launch_direct.template operator()<false, true>(x_fp16, x_fb); }
    } else {
        if (prepacked) { launch_direct.template operator()<true, false>(nullptr, nullptr); }
        else { launch_direct.template operator()<false, false>(nullptr, nullptr); }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <OutKind Kind, class OutDev>
bool try_launch_q8_hmma_common(const Tensor& x, const Weight& w, OutDev out, int tokens,
                               WorkspaceArena* ws, cudaStream_t stream) {
    if (w.qtype != QType::Q8_G32_FP16 || tokens < 2 || tokens > 32 || (w.k % 64) != 0) {
        return false;
    }
    constexpr bool kPaired = (Kind == OutKind::Swiglu);
    const bool is_qpn      = is_volta_qpn_weight(w);
    if (is_qpn && ((kPaired && ((w.n % 64) != 0)) || ((w.n % 32) != 0))) {
        return false;
    }
    const bool prepacked = is_qpn;
    const auto* xp     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    const int pad_k    = w.padded_shape[1] > 0 ? w.padded_shape[1] : common::round_up(w.k, 32);

    const std::size_t x_fp16_bytes =
        common::align_up<256>(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(w.k) *
                              sizeof(half));
    const std::size_t x_fb_bytes = common::align_up<256>(static_cast<std::size_t>(tokens));

    if (tokens > 16) {
        const unsigned gx = static_cast<unsigned>(common::div_up(w.n, 32));
        const bool can_stage =
            (ws != nullptr) && (ws->remaining_bytes() >= x_fp16_bytes + x_fb_bytes + 256ULL);
        auto launch_thin = [&]<bool Pre, bool Staged>(const half* xh, const std::uint8_t* xfb) {
            volta_thin_qpn_q8_hmma_kernel<Pre, Staged, Kind><<<dim3(gx, 1u), 128, 0, stream>>>(
                xp, xh, xfb, codes, scales, out, w.n, w.k, pad_k, tokens);
        };
        if (can_stage) {
            auto scope   = ws->scope();
            auto* x_fp16 = reinterpret_cast<half*>(ws->alloc_bytes(x_fp16_bytes, 256ULL).data);
            auto* x_fb   = reinterpret_cast<std::uint8_t*>(ws->alloc_bytes(x_fb_bytes, 256ULL).data);
            v100_gemv_stage_x_fp16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
                xp, x_fp16, x_fb, w.k, tokens);
            CUDA_CHECK(cudaGetLastError());
            if (prepacked) { launch_thin.template operator()<true, true>(x_fp16, x_fb); }
            else { launch_thin.template operator()<false, true>(x_fp16, x_fb); }
        } else {
            if (prepacked) { launch_thin.template operator()<true, false>(nullptr, nullptr); }
            else { launch_thin.template operator()<false, false>(nullptr, nullptr); }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Narrow-N, wide-K Split-K=5 on Linear (e.g. DFlash2 o_proj 2048x4096, down 2048x6144, fc 2048x10240).
    if constexpr (Kind == OutKind::Linear) {
        if (prepacked && tokens <= 8 && w.n <= 2048 && w.k >= 4096 && ws != nullptr) {
            constexpr int kSplitK        = 5;
            const std::size_t part_bytes = common::align_up<256>(
                static_cast<std::size_t>(kSplitK) * static_cast<std::size_t>(tokens) *
                static_cast<std::size_t>(w.n) * sizeof(float));
            if (ws->remaining_bytes() >= part_bytes + x_fp16_bytes + x_fb_bytes + 256ULL) {
                auto scope   = ws->scope();
                auto* x_fp16 = reinterpret_cast<half*>(ws->alloc_bytes(x_fp16_bytes, 256ULL).data);
                auto* x_fb   = reinterpret_cast<std::uint8_t*>(ws->alloc_bytes(x_fb_bytes, 256ULL).data);
                auto* parts  = reinterpret_cast<float*>(ws->alloc_bytes(part_bytes, 256ULL).data);
                v100_gemv_stage_x_fp16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
                    xp, x_fp16, x_fb, w.k, tokens);
                CUDA_CHECK(cudaGetLastError());
                const dim3 grid(static_cast<unsigned>(w.n / 32), 1u, static_cast<unsigned>(kSplitK));
                volta_q8_hmma_splitk_kernel<8, kSplitK><<<grid, 256, 0, stream>>>(
                    x_fp16, codes, scales, parts, w.n, w.k, pad_k, tokens);
                CUDA_CHECK(cudaGetLastError());
                const dim3 rgrid(static_cast<unsigned>(w.n / 32),
                                 static_cast<unsigned>(common::div_up(tokens, 4)));
                volta_q8_hmma_splitk_reduce<kSplitK><<<rgrid, 128, 0, stream>>>(
                    xp, x_fb, codes, scales, parts, out, w.n, w.k, pad_k, tokens);
                CUDA_CHECK(cudaGetLastError());
                return true;
            }
        }
    }

    const unsigned gx  = static_cast<unsigned>(common::div_up(w.n, 32));
    const bool stage_x = (ws != nullptr) && (w.n >= 2048) &&
                         (ws->remaining_bytes() >= x_fp16_bytes + x_fb_bytes + 256ULL);
    auto launch_q8 = [&]<bool Pre, bool Staged>(const half* xh, const std::uint8_t* xfb) {
        if (tokens <= 8) {
            if (w.n <= 8192) {
                volta_q8_hmma_kernel<1, 8, Pre, Staged, Kind><<<dim3(gx, 1u), 256, 0, stream>>>(
                    xp, xh, xfb, codes, scales, out, w.n, w.k, pad_k, tokens);
            } else {
                volta_q8_hmma_kernel<1, 4, Pre, Staged, Kind><<<dim3(gx, 1u), 128, 0, stream>>>(
                    xp, xh, xfb, codes, scales, out, w.n, w.k, pad_k, tokens);
            }
        } else {
            volta_q8_hmma_kernel<2, 4, Pre, Staged, Kind><<<dim3(gx, 1u), 128, 0, stream>>>(
                xp, xh, xfb, codes, scales, out, w.n, w.k, pad_k, tokens);
        }
    };
    if (stage_x) {
        auto scope   = ws->scope();
        auto* x_fp16 = reinterpret_cast<half*>(ws->alloc_bytes(x_fp16_bytes, 256ULL).data);
        auto* x_fb   = reinterpret_cast<std::uint8_t*>(ws->alloc_bytes(x_fb_bytes, 256ULL).data);
        v100_gemv_stage_x_fp16_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
            xp, x_fp16, x_fb, w.k, tokens);
        CUDA_CHECK(cudaGetLastError());
        if (prepacked) { launch_q8.template operator()<true, true>(x_fp16, x_fb); }
        else { launch_q8.template operator()<false, true>(x_fp16, x_fb); }
    } else {
        if (prepacked) { launch_q8.template operator()<true, false>(nullptr, nullptr); }
        else { launch_q8.template operator()<false, false>(nullptr, nullptr); }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <class LaunchFn>
bool dispatch_qtype(QType qt, LaunchFn&& fn) {
    switch (qt) {
    case QType::BF16: fn.template operator()<QType::BF16>(); return true;
    case QType::FP8_E4M3FN_ROW_BF16: fn.template operator()<QType::FP8_E4M3FN_ROW_BF16>(); return true;
    case QType::Q4_G64_FP16: fn.template operator()<QType::Q4_G64_FP16>(); return true;
    case QType::Q5_G64_FP16: fn.template operator()<QType::Q5_G64_FP16>(); return true;
    case QType::Q6_G64_FP16: fn.template operator()<QType::Q6_G64_FP16>(); return true;
    case QType::Q8_G32_FP16: fn.template operator()<QType::Q8_G32_FP16>(); return true;
    case QType::NVFP4: fn.template operator()<QType::NVFP4>(); return true;
    case QType::NVFP4_MUL: fn.template operator()<QType::NVFP4_MUL>(); return true;
    case QType::MXFP8: fn.template operator()<QType::MXFP8>(); return true;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
        fn.template operator()<QType::FP8_E4M3FN_BLOCK128X128_FP32>();
        return true;
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        fn.template operator()<QType::FP8_E4M3FN_BLOCK128X128_BF16>();
        return true;
    case QType::FP4_E2M1_G256_FP32:
        fn.template operator()<QType::FP4_E2M1_G256_FP32>();
        return true;
    case QType::INT8_ROW_FP32: fn.template operator()<QType::INT8_ROW_FP32>(); return true;
    case QType::INT4_ROW_FP32: fn.template operator()<QType::INT4_ROW_FP32>(); return true;
    default: return false;
    }
}

} // namespace

bool try_launch_v100_decode_linear(const Tensor& x, const Weight& w, Tensor& out,
                                   const LinearEpilogue& epilogue, WorkspaceArena& workspace, int,
                                   cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return true; }

    const LinearOutDev out_dev{
        static_cast<__nv_bfloat16*>(out.data),
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr,
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr,
        w.n,
    };

    if (try_launch_fp8_hmma_common<OutKind::Linear>(x, w, out_dev, tokens, &workspace, stream)) {
        return true;
    }
    if (try_launch_q8_hmma_common<OutKind::Linear>(x, w, out_dev, tokens, &workspace, stream)) {
        return true;
    }
    if (w.qtype == QType::Q4_G64_FP16 && tokens >= 2 && tokens <= 16 && (w.k % 64) == 0) {
        const bool is_qpn = is_volta_qpn_weight(w);
        if (!is_qpn || ((w.n % 32) == 0)) {
        const auto* xp  = static_cast<const __nv_bfloat16*>(x.data);
        const int pad_k = w.padded_shape[1] > 0 ? w.padded_shape[1] : common::round_up(w.k, 64);
        const bool pre  = is_qpn;
        const unsigned gx = static_cast<unsigned>(common::div_up(w.n, 32));
        auto launch_q4 = [&]<bool Pre>() {
            if (tokens <= 8) {
                volta_q4_hmma_linear_kernel<1, Pre><<<dim3(gx, 1u), 128, 0, stream>>>(
                    xp, static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const std::uint16_t*>(w.scales), out_dev, w.n, w.k, pad_k / 64,
                    tokens);
            } else {
                volta_q4_hmma_linear_kernel<2, Pre><<<dim3(gx, 1u), 128, 0, stream>>>(
                    xp, static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const std::uint16_t*>(w.scales), out_dev, w.n, w.k, pad_k / 64,
                    tokens);
            }
        };
        if (pre) { launch_q4.template operator()<true>(); }
        else { launch_q4.template operator()<false>(); }
        CUDA_CHECK(cudaGetLastError());
        return true;
        }
    }

    if (tokens > 16) { return false; }

    const WeightDevView wv = make_weight_dev_view(w);
    const auto* xp         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* bp =
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
    const auto* rp =
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
    auto* op = static_cast<__nv_bfloat16*>(out.data);

    const bool ok = dispatch_qtype(w.qtype, [&]<QType QT>() {
        if (tokens == 1) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_linear_kernel<QT, 1><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        } else if (tokens <= 2) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_linear_kernel<QT, 2><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        } else if (tokens <= 4) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_linear_kernel<QT, 4><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        } else {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)),
                            static_cast<unsigned>(common::div_up(tokens, 8)));
            v100_gemv_linear_kernel<QT, 8><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        }
    });
    if (ok) { CUDA_CHECK(cudaGetLastError()); }
    return ok;
}

void launch_v100_direct_gemv_linear(const Tensor& x, const Weight& w, Tensor& out,
                                    const LinearEpilogue& epilogue, int, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }
    const WeightDevView wv = make_weight_dev_view(w);
    const auto* xp         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* bp =
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
    const auto* rp =
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
    auto* op = static_cast<__nv_bfloat16*>(out.data);

    const bool ok = dispatch_qtype(w.qtype, [&]<QType QT>() {
        if (tokens == 1) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_linear_kernel<QT, 1><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        } else if (tokens <= 2) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_linear_kernel<QT, 2><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        } else if (tokens <= 4) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_linear_kernel<QT, 4><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        } else {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)),
                            static_cast<unsigned>(common::div_up(tokens, 8)));
            v100_gemv_linear_kernel<QT, 8><<<grid, 128, 0, stream>>>(xp, wv, bp, rp, op, tokens);
        }
    });
    if (ok) { CUDA_CHECK(cudaGetLastError()); }
}

void launch_v100_direct_gemv_split(const Tensor& x, const Weight& w,
                                   const common::LinearSplitPlan& plan, const Tensor* bias, int,
                                   cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }
    const WeightDevView wv = make_weight_dev_view(w);
    const SplitPlanDev spd = make_split_plan_dev(plan);
    const auto* xp         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* bp         = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;

    const bool ok = dispatch_qtype(w.qtype, [&]<QType QT>() {
        if (tokens == 1) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_split_kernel<QT, 1><<<grid, 128, 0, stream>>>(xp, wv, bp, spd, tokens);
        } else if (tokens <= 2) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_split_kernel<QT, 2><<<grid, 128, 0, stream>>>(xp, wv, bp, spd, tokens);
        } else if (tokens <= 4) {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u);
            v100_gemv_split_kernel<QT, 4><<<grid, 128, 0, stream>>>(xp, wv, bp, spd, tokens);
        } else {
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)),
                            static_cast<unsigned>(common::div_up(tokens, 8)));
            v100_gemv_split_kernel<QT, 8><<<grid, 128, 0, stream>>>(xp, wv, bp, spd, tokens);
        }
    });
    if (ok) { CUDA_CHECK(cudaGetLastError()); }
}

bool try_launch_v100_decode_split(const Tensor& x, const Weight& w,
                                  const common::LinearSplitPlan& plan, const Tensor* bias,
                                  WorkspaceArena& workspace, int device_id, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return true; }
    const SplitOutDev out_dev{
        make_split_plan_dev(plan),
        bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
        w.n,
    };
    if (try_launch_fp8_hmma_common<OutKind::Split>(x, w, out_dev, tokens, &workspace, stream)) {
        return true;
    }
    if (try_launch_q8_hmma_common<OutKind::Split>(x, w, out_dev, tokens, &workspace, stream)) {
        return true;
    }
    if (tokens > 16) { return false; }
    launch_v100_direct_gemv_split(x, w, plan, bias, device_id, stream);
    return true;
}

void launch_v100_direct_gemv_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out,
                                    const Tensor* bias, float clamp_limit, int,
                                    cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }
    const int half_n       = gate_up_w.n / 2;
    const WeightDevView wv = make_weight_dev_view(gate_up_w);
    const auto* xp         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* bp         = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    auto* op               = static_cast<__nv_bfloat16*>(out.data);

    const bool ok = dispatch_qtype(gate_up_w.qtype, [&]<QType QT>() {
        if (tokens == 1) {
            const dim3 grid(static_cast<unsigned>(common::div_up(half_n, 4)), 1u);
            v100_gemv_swiglu_kernel<QT, 1>
                <<<grid, 128, 0, stream>>>(xp, wv, bp, op, half_n, tokens, clamp_limit);
        } else if (tokens <= 2) {
            const dim3 grid(static_cast<unsigned>(common::div_up(half_n, 4)), 1u);
            v100_gemv_swiglu_kernel<QT, 2>
                <<<grid, 128, 0, stream>>>(xp, wv, bp, op, half_n, tokens, clamp_limit);
        } else if (tokens <= 4) {
            const dim3 grid(static_cast<unsigned>(common::div_up(half_n, 4)), 1u);
            v100_gemv_swiglu_kernel<QT, 4>
                <<<grid, 128, 0, stream>>>(xp, wv, bp, op, half_n, tokens, clamp_limit);
        } else {
            const dim3 grid(static_cast<unsigned>(common::div_up(half_n, 4)),
                            static_cast<unsigned>(common::div_up(tokens, 8)));
            v100_gemv_swiglu_kernel<QT, 8>
                <<<grid, 128, 0, stream>>>(xp, wv, bp, op, half_n, tokens, clamp_limit);
        }
    });
    if (ok) { CUDA_CHECK(cudaGetLastError()); }
}

bool try_launch_v100_decode_swiglu(const Tensor& x, const Weight& gate_up_w, Tensor& out,
                                   const Tensor* bias, float clamp_limit,
                                   WorkspaceArena& workspace, int device_id, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return true; }
    const SwigluOutDev out_dev{
        static_cast<__nv_bfloat16*>(out.data),
        bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr,
        gate_up_w.n / 2,
        clamp_limit,
    };
    if (try_launch_fp8_hmma_common<OutKind::Swiglu>(x, gate_up_w, out_dev, tokens, &workspace,
                                                    stream)) {
        return true;
    }
    if (try_launch_q8_hmma_common<OutKind::Swiglu>(x, gate_up_w, out_dev, tokens, &workspace,
                                                   stream)) {
        return true;
    }
    if (tokens > 16) { return false; }
    launch_v100_direct_gemv_swiglu(x, gate_up_w, out, bias, clamp_limit, device_id, stream);
    return true;
}

template <int TT>
__global__ __launch_bounds__(128) void v100_splitk_partial_kernel(
    const __nv_bfloat16* __restrict__ x, WeightDevView w, float* __restrict__ partials,
    int tokens, int splits) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok0 = static_cast<int>(blockIdx.y) * TT;
    const int sp   = static_cast<int>(blockIdx.z);
    if (row >= w.n || tok0 >= tokens || sp >= splits) { return; }

    const int k_per_split = (w.k + splits - 1) / splits;
    const int k_begin     = sp * k_per_split;
    const int k_end       = min(w.k, k_begin + k_per_split);

    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) { acc[t] = 0.0f; }

    for (int col = k_begin + lane; col < k_end; col += 32) {
        const float wv = decode_weight_elem_f32(w, row, col);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int tok = tok0 + t;
            if (tok < tokens) {
                acc[t] = fmaf(wv, __bfloat162float(__ldg(x + static_cast<std::int64_t>(tok) * w.k + col)),
                              acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TT; ++t) {
        acc[t] = common::warp_sum(acc[t]);
        const int tok = tok0 + t;
        if (lane == 0 && tok < tokens) {
            const std::int64_t idx =
                (static_cast<std::int64_t>(sp) * tokens + tok) * w.n + row;
            partials[idx] = acc[t];
        }
    }
}

__global__ __launch_bounds__(256) void v100_splitk_reduce_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out,
    int n, int tokens, int splits) {
    const std::int64_t total = static_cast<std::int64_t>(n) * tokens;
    const std::int64_t stride = total;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        float sum = 0.0f;
        for (int sp = 0; sp < splits; ++sp) { sum += partials[sp * stride + idx]; }
        const int row = static_cast<int>(idx % n);
        if (bias) { sum += __bfloat162float(bias[row]); }
        if (residual) { sum += __bfloat162float(residual[idx]); }
        out[idx] = __float2bfloat16_rn(sum);
    }
}

void launch_v100_splitk_linear(const Tensor& x, const Weight& w, Tensor& out,
                               const LinearEpilogue& epilogue, std::int32_t splits,
                               WorkspaceArena& workspace, int, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return; }
    const int eff_splits = std::max<int>(1, std::min<int>(splits, w.k));
    const std::size_t part_bytes =
        static_cast<std::size_t>(w.n) * static_cast<std::size_t>(tokens) *
        static_cast<std::size_t>(eff_splits) * sizeof(float);
    auto scope = workspace.scope();
    auto* partials = reinterpret_cast<float*>(workspace.alloc_bytes(part_bytes, 16ULL).data);

    const WeightDevView wv = make_weight_dev_view(w);
    const auto* xp         = static_cast<const __nv_bfloat16*>(x.data);
    const auto* bp =
        epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
    const auto* rp =
        epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
    auto* op = static_cast<__nv_bfloat16*>(out.data);

    if (tokens == 1) {
        const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u,
                        static_cast<unsigned>(eff_splits));
        v100_splitk_partial_kernel<1><<<grid, 128, 0, stream>>>(xp, wv, partials, tokens, eff_splits);
    } else if (tokens <= 4) {
        const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)), 1u,
                        static_cast<unsigned>(eff_splits));
        v100_splitk_partial_kernel<4><<<grid, 128, 0, stream>>>(xp, wv, partials, tokens, eff_splits);
    } else {
        const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 4)),
                        static_cast<unsigned>(common::div_up(tokens, 8)),
                        static_cast<unsigned>(eff_splits));
        v100_splitk_partial_kernel<8><<<grid, 128, 0, stream>>>(xp, wv, partials, tokens, eff_splits);
    }
    CUDA_CHECK(cudaGetLastError());

    const std::int64_t total = static_cast<std::int64_t>(w.n) * tokens;
    const unsigned rblocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    v100_splitk_reduce_kernel<<<rblocks, 256, 0, stream>>>(partials, bp, rp, op, w.n, tokens,
                                                           eff_splits);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100
