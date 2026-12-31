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
        const auto* c_row = static_cast<const std::uint8_t*>(w.qdata) +
                            static_cast<std::int64_t>(row) * k;
        const float rsc = __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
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
                            acc[t]          = fmaf(fw[i].x, fx.x, fmaf(fw[i].y, fx.y, acc[t]));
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
                    if (t < active_mt) { acc[t] = fmaf(wf, __bfloat162float(x_ptrs[t][i]), acc[t]); }
                }
            }
        }
    } else if constexpr (QT == QType::Q4_G64_FP16) {
        const int pad_k         = w.padded_k > 0 ? w.padded_k : ((k + 63) & ~63);
        const int stride_groups = pad_k >> 6;
        const int active_groups = k >> 6;
        const auto* c_row =
            static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row) * stride_groups * 32;
        const auto* s_row =
            static_cast<const __half*>(w.scales) + static_cast<std::int64_t>(row) * stride_groups;
        if ((k & 63) == 0) {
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
                        float gsum       = 0.0f;
                        const auto* xp   = reinterpret_cast<const uint4*>(x_ptrs[t] + kbase);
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
        const auto* c_row =
            static_cast<const std::int8_t*>(w.qdata) + static_cast<std::int64_t>(row) * pad_k;
        const auto* s_row =
            static_cast<const __half*>(w.scales) + static_cast<std::int64_t>(row) * stride_groups;
        if ((k & 31) == 0) {
            for (int g = lane; g < active_groups; g += 32) {
                const float sc = __half2float(__ldg(&s_row[g]));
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
// Native Volta HMMA.884 QuadPair kernel for Thin-M (T = 5..32) on FP8_ROW and Q4_G64.
// Each CTA (4 warps = 128 threads, Split-K=4) computes 32 output rows x TileCols (8 or 16)
// directly on Volta FP16 Tensor Cores with zero weight-dequant HBM roundtrip!
// ============================================================================
template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 8 : 4) void v100_hmma_fp8_row_linear_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ scales, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out, int n, int k,
    int tokens) {
    constexpr int kRowsTile = 8;
    constexpr int kTileCols = Tiles * kRowsTile;
    constexpr int kColsCta  = 32;
    constexpr int kSplitK   = 4;
    constexpr int kChunkK   = 64; // 4 warps * 16 K per warp per chunk

    __shared__ __align__(16) half x_s[kTileCols * (kChunkK + 8)];
    __shared__ float cs[kSplitK][kTileCols][kColsCta];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row0   = static_cast<int>(blockIdx.x) * kColsCta;
    const int row    = row0 + qp * 8 + r;
    const bool good  = row < n;
    const int tok0   = static_cast<int>(blockIdx.y) * kTileCols;
    const int t_cnt  = min(kTileCols, tokens - tok0);
    if (t_cnt <= 0) { return; }

    const auto* c_row = codes + static_cast<std::int64_t>(good ? row : 0) * k;
    float c[Tiles][8]{};

    const int num_chunks = k / kChunkK;
    for (int ch = 0; ch < num_chunks; ++ch) {
        const int k0 = ch * kChunkK;
        // Issue weight load first to overlap HBM latency with X staging.
        const uint4 cw =
            good ? common::streaming_load(reinterpret_cast<const uint4*>(c_row + k0 + warp * 16))
                 : make_uint4(0u, 0u, 0u, 0u);

        // Cooperatively stage [kTileCols, 64] BF16 -> FP16 into SMEM.
        constexpr int kVecsPerRow = kChunkK / 8; // 8
        constexpr int kTotalVecs  = kTileCols * kVecsPerRow;
        for (int item = tid; item < kTotalVecs; item += 128) {
            const int lt = item / kVecsPerRow;
            const int kk = (item % kVecsPerRow) * 8;
            uint4 raw{0u, 0u, 0u, 0u};
            if (lt < t_cnt) {
                raw = common::load_ldg<uint4>(
                    reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok0 + lt) * k +
                                                   k0 + kk));
            }
            const unsigned ws[4]{raw.x, raw.y, raw.z, raw.w};
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = common::bf16x2_bits_to_float2(ws[j]);
                h[j]           = __floats2half2_rn(f.x, f.y);
            }
            *reinterpret_cast<uint4*>(x_s + lt * (kChunkK + 8) + kk) =
                *reinterpret_cast<const uint4*>(h);
        }
        __syncthreads();

        half2 b[8];
        decode_fp8_quad_scaled(cw.x, b[0], b[1]);
        decode_fp8_quad_scaled(cw.y, b[2], b[3]);
        decode_fp8_quad_scaled(cw.z, b[4], b[5]);
        decode_fp8_quad_scaled(cw.w, b[6], b[7]);
        const auto* bv = reinterpret_cast<const unsigned*>(b);

#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int lt     = t * 8 + r;
            const half* xsrc = x_s + lt * (kChunkK + 8) + warp * 16;
            const uint4 a0   = *reinterpret_cast<const uint4*>(xsrc);
            const uint4 a1   = *reinterpret_cast<const uint4*>(xsrc + 8);
            volta_qpn_mma(c[t], a0.x, a0.y, bv[0], bv[1]);
            volta_qpn_mma(c[t], a0.z, a0.w, bv[2], bv[3]);
            volta_qpn_mma(c[t], a1.x, a1.y, bv[4], bv[5]);
            volta_qpn_mma(c[t], a1.z, a1.w, bv[6], bv[7]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lt = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            cs[warp][t * 8 + lt][qp * 8 + cl] = c[t][i];
        }
    }
    __syncthreads();

    const int out_row = row0 + lane;
    if (out_row < n) {
        const float sc = __bfloat162float(scales[out_row]) * 256.0f;
        const float bv = (bias != nullptr) ? __bfloat162float(bias[out_row]) : 0.0f;
        for (int lt = warp; lt < t_cnt; lt += kSplitK) {
            const float sum = (cs[0][lt][lane] + cs[1][lt][lane] + cs[2][lt][lane] +
                               cs[3][lt][lane]) *
                                  sc +
                              bv;
            const std::int64_t idx = static_cast<std::int64_t>(tok0 + lt) * n + out_row;
            const float res        = (residual != nullptr) ? __bfloat162float(residual[idx]) : 0.0f;
            out[idx]               = __float2bfloat16_rn(sum + res);
        }
    }
}

template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 8 : 4) void v100_hmma_q4_linear_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const __half* __restrict__ scales, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out, int n, int k,
    int padded_groups, int tokens) {
    constexpr int kRowsTile = 8;
    constexpr int kTileCols = Tiles * kRowsTile;
    constexpr int kColsCta  = 32;
    constexpr int kSplitK   = 4;
    constexpr int kChunkK   = 256; // 4 warps * 64 K (1 Q4 group/warp/chunk)

    __shared__ __align__(16) half x_s[kTileCols * (kChunkK + 8)];
    __shared__ float cs[kSplitK][kTileCols][kColsCta];

    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int qp    = (lane >> 2) & 3;
    const int r     = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row0  = static_cast<int>(blockIdx.x) * kColsCta;
    const int row   = row0 + qp * 8 + r;
    const bool good = row < n;
    const int tok0  = static_cast<int>(blockIdx.y) * kTileCols;
    const int t_cnt = min(kTileCols, tokens - tok0);
    if (t_cnt <= 0) { return; }

    const auto* c_row = codes + static_cast<std::int64_t>(good ? row : 0) * padded_groups * 32;
    const auto* s_row = scales + static_cast<std::int64_t>(good ? row : 0) * padded_groups;
    const half2 hbias = __half2half2(__ushort_as_half(0x6408)); // 1032.0f

    float c[Tiles][8]{};
    const int num_chunks = (k + kChunkK - 1) / kChunkK;
    for (int ch = 0; ch < num_chunks; ++ch) {
        const int k0 = ch * kChunkK;
        const int g  = ch * 4 + warp;
        uint4 c0{0u, 0u, 0u, 0u}, c1{0u, 0u, 0u, 0u};
        half sc_h = __ushort_as_half(0);
        if (good && g * 64 < k) {
            const auto* cp = reinterpret_cast<const uint4*>(c_row + g * 32);
            c0             = common::streaming_load(cp);
            c1             = common::streaming_load(cp + 1);
            sc_h           = __ldg(&s_row[g]);
        }

        constexpr int kVecsPerRow = kChunkK / 8; // 32
        constexpr int kTotalVecs  = kTileCols * kVecsPerRow;
        for (int item = tid; item < kTotalVecs; item += 128) {
            const int lt = item / kVecsPerRow;
            const int kk = (item % kVecsPerRow) * 8;
            uint4 raw{0u, 0u, 0u, 0u};
            if (lt < t_cnt && k0 + kk < k) {
                raw = common::load_ldg<uint4>(
                    reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok0 + lt) * k +
                                                   k0 + kk));
            }
            const unsigned ws[4]{raw.x, raw.y, raw.z, raw.w};
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = common::bf16x2_bits_to_float2(ws[j]);
                h[j]           = __floats2half2_rn(f.x, f.y);
            }
            *reinterpret_cast<uint4*>(x_s + lt * (kChunkK + 8) + kk) =
                *reinterpret_cast<const uint4*>(h);
        }
        __syncthreads();

        if (g * 64 < k) {
            const half2 sc2 = __half2half2(sc_h);
            const unsigned words[8]{c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const unsigned p4 = words[wi] ^ 0x88888888u;
                half2 b[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned byte = (p4 >> (8 * j)) & 0xffu;
                    const unsigned bits = ((byte & 0x0fu) | ((byte & 0xf0u) << 12)) | 0x64006400u;
                    b[j] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), hbias), sc2);
                }
                const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                for (int t = 0; t < Tiles; ++t) {
                    const int lt     = t * 8 + r;
                    const half* xsrc = x_s + lt * (kChunkK + 8) + warp * 64 + wi * 8;
                    const uint4 av   = *reinterpret_cast<const uint4*>(xsrc);
                    volta_qpn_mma(c[t], av.x, av.y, bv[0], bv[1]);
                    volta_qpn_mma(c[t], av.z, av.w, bv[2], bv[3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lt = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            cs[warp][t * 8 + lt][qp * 8 + cl] = c[t][i];
        }
    }
    __syncthreads();

    const int out_row = row0 + lane;
    if (out_row < n) {
        const float bv = (bias != nullptr) ? __bfloat162float(bias[out_row]) : 0.0f;
        for (int lt = warp; lt < t_cnt; lt += kSplitK) {
            const float sum =
                cs[0][lt][lane] + cs[1][lt][lane] + cs[2][lt][lane] + cs[3][lt][lane] + bv;
            const std::int64_t idx = static_cast<std::int64_t>(tok0 + lt) * n + out_row;
            const float res        = (residual != nullptr) ? __bfloat162float(residual[idx]) : 0.0f;
            out[idx]               = __float2bfloat16_rn(sum + res);
        }
    }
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
                                   const LinearEpilogue& epilogue, WorkspaceArena&, int,
                                   cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 0) { return true; }

    // Thin-M Volta HMMA.884 fast path for FP8_ROW (T=5..32) and Q4_G64 (T=5..32).
    if (tokens >= 5 && tokens <= 32) {
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16 && (w.k % 64) == 0) {
            const auto* xp  = static_cast<const __nv_bfloat16*>(x.data);
            const auto* bp  = epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
            const auto* rp  = epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
            auto* op        = static_cast<__nv_bfloat16*>(out.data);
            const int tiles = (tokens <= 8) ? 1 : 2;
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 32)),
                            static_cast<unsigned>(common::div_up(tokens, tiles * 8)));
            if (tiles == 1) {
                v100_hmma_fp8_row_linear_kernel<1><<<grid, 128, 0, stream>>>(
                    xp, static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const __nv_bfloat16*>(w.scales), bp, rp, op, w.n, w.k, tokens);
            } else {
                v100_hmma_fp8_row_linear_kernel<2><<<grid, 128, 0, stream>>>(
                    xp, static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const __nv_bfloat16*>(w.scales), bp, rp, op, w.n, w.k, tokens);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (w.qtype == QType::Q4_G64_FP16 && (w.k % 64) == 0) {
            const auto* xp  = static_cast<const __nv_bfloat16*>(x.data);
            const auto* bp  = epilogue.bias ? static_cast<const __nv_bfloat16*>(epilogue.bias->data) : nullptr;
            const auto* rp  = epilogue.residual ? static_cast<const __nv_bfloat16*>(epilogue.residual->data) : nullptr;
            auto* op        = static_cast<__nv_bfloat16*>(out.data);
            const int pad_k = w.padded_shape[1] > 0 ? w.padded_shape[1] : common::round_up(w.k, 64);
            const int tiles = (tokens <= 8) ? 1 : 2;
            const dim3 grid(static_cast<unsigned>(common::div_up(w.n, 32)),
                            static_cast<unsigned>(common::div_up(tokens, tiles * 8)));
            if (tiles == 1) {
                v100_hmma_q4_linear_kernel<1><<<grid, 128, 0, stream>>>(
                    xp, static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const __half*>(w.scales), bp, rp, op, w.n, w.k, pad_k / 64, tokens);
            } else {
                v100_hmma_q4_linear_kernel<2><<<grid, 128, 0, stream>>>(
                    xp, static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const __half*>(w.scales), bp, rp, op, w.n, w.k, pad_k / 64, tokens);
            }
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
                                  WorkspaceArena&, int device_id, cudaStream_t stream) {
    if (x.ne[1] > 16) { return false; }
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
                                   const Tensor* bias, float clamp_limit, WorkspaceArena&,
                                   int device_id, cudaStream_t stream) {
    if (x.ne[1] > 16) { return false; }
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
