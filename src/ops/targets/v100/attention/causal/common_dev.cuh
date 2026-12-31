#pragma once

#include "common/attention/partition.h"
#include "ninfer/core/device.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/causal/launch.h"
#include "targets/v100/attention/core/kv_codec.cuh"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/split_pool_dev.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {

__device__ __forceinline__ int causal_seq_valid(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].seq_len; }
    if (args.valid == nullptr) { return args.width; }
    const int v = args.valid[b];
    return v < 0 ? 0 : (v > args.width ? args.width : v);
}

__device__ __forceinline__ int causal_seq_q_start(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].q_start; }
    return b * args.width;
}

__device__ __forceinline__ int causal_seq_visible_tiles(const CausalBatchedLaunchArgs& args,
                                                        int b) {
    const int v = causal_seq_valid(args, b);
    if (v <= 0) { return 0; }
    const std::int32_t* p = args.pos + static_cast<std::int64_t>(causal_seq_q_start(args, b));
    const int p_first     = p[0];
    const int p_last      = p[v - 1];
    const int k_begin =
        (args.mod.sliding_window > 0U && p_first + 1 > static_cast<int>(args.mod.sliding_window))
            ? ((p_first + 1 - static_cast<int>(args.mod.sliding_window)) &
               ~(args.split.key_tile - 1))
            : 0;
    const int visible = max(0, (p_last + 1) - k_begin);
    return (visible + args.split.key_tile - 1) / args.split.key_tile;
}

__device__ __forceinline__ std::int64_t causal_partial_row(int slot, int tok, int q_head, int width,
                                                           int q_heads) {
    return (static_cast<std::int64_t>(slot) * width + tok) * q_heads + q_head;
}

template <int D, int Br>
__device__ __forceinline__ void clear_tiled_query_tail(const CausalBatchedLaunchArgs& args, int q0,
                                                       int live, int q_head, int split) {
    if (!args.valid || split || q0 + Br <= live) { return; }
    const int stop = min(args.width, q0 + Br);
    for (int tok = max(live, q0) + (static_cast<int>(threadIdx.x) >> 5); tok < stop;
         tok += static_cast<int>(blockDim.x) >> 5) {
        const auto row = static_cast<std::int64_t>(tok) * args.geom.query_heads + q_head;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        for (int d = lane * 8; d < D; d += 32 * 8) {
            common::store_vec(args.out + row * D + d, make_uint4(0U, 0U, 0U, 0U));
        }
        if (lane == 0 && args.mod.lse_out) { args.mod.lse_out[row] = -CUDART_INF_F; }
    }
}

// Decode one K row from any of the 6 codecs into XOR-swizzled FP16 SMEM [D] + per-row inv scale.
// Returns s_k_inv = -1.0f if page_ptr == nullptr (masked out).
template <int D, common::KvCodecKind Codec>
__device__ __forceinline__ void stage_causal_k_row_warp(
    const std::uint8_t* __restrict__ page_ptr, const PagedKvDeviceDesc& paged, int kv_head,
    std::uint32_t tip, int kr, int lane, __half* __restrict__ dst_row, float* __restrict__ dst_inv) {
    static_assert(D == 128 || D == 256);
    const int sw = (kr & 3) | ((kr >> 1) & 4);
    if (page_ptr == nullptr) {
        if (lane == 0) { *dst_inv = -1.0F; }
#pragma unroll
        for (int c = 0; c < D / 32; ++c) {
            const int d     = c * 32 + lane;
            const int dst_d = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
            dst_row[dst_d]  = __ushort_as_half(0);
        }
        return;
    }

    const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
    const std::uint8_t* data = page_ptr + paged.k_data_off;
    const std::uint8_t* scs  = page_ptr + paged.k_scale_off;

    if constexpr (Codec == common::KvCodecKind::Bf16F16 ||
                  Codec == common::KvCodecKind::Bf16Bf16) {
        const auto* k_row = reinterpret_cast<const __nv_bfloat16*>(data) + srow * D;
        float kv[D / 32];
        float amax = 0.0F;
#pragma unroll
        for (int c = 0; c < D / 32; ++c) {
            const float x = __bfloat162float(k_row[c * 32 + lane]);
            kv[c]         = x;
            amax          = fmaxf(amax, fabsf(x));
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { *dst_inv = ps.inv; }
#pragma unroll
        for (int c = 0; c < D / 32; ++c) {
            const int d     = c * 32 + lane;
            const int dst_d = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
            dst_row[dst_d]  = __float2half_rn(kv[c] * ps.scale);
        }
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        const auto* codes = reinterpret_cast<const std::int8_t*>(data) + srow * D;
        const auto* gscs  = reinterpret_cast<const __half*>(scs) + srow * (D / 64);
        float max_sc      = 0.0F;
#pragma unroll
        for (int g = 0; g < D / 64; ++g) { max_sc = fmaxf(max_sc, fabsf(__half2float(gscs[g]))); }
        const bool need_scale = (max_sc > 512.0F);
        const Pow2Scale ps    = need_scale ? make_pow2_scale(max_sc * 128.0F) : Pow2Scale{1.0F, 1.0F};
        if (lane == 0) { *dst_inv = ps.inv; }
        if (!need_scale) {
            // Fast Volta INT8x16 -> FP16 path: 16 threads process 256 elements (or 8 for D=128)
            if (lane < D / 16) {
                const int col16 = lane;
                const uint4 raw = common::load_vec<uint4>(codes + col16 * 16);
                uint4 lo, hi;
                dequant_int8_16_f16(raw, gscs[col16 >> 2], lo, hi);
                const int blk   = col16 >> 2;
                const int sub_a = (col16 & 3) * 2;
                const int sub_b = sub_a + 1;
                common::store_vec(dst_row + (blk << 6) + ((sub_a ^ sw) << 3), lo);
                common::store_vec(dst_row + (blk << 6) + ((sub_b ^ sw) << 3), hi);
            }
        } else {
#pragma unroll
            for (int c = 0; c < D / 32; ++c) {
                const int d     = c * 32 + lane;
                const float x   = static_cast<float>(codes[d]) * __half2float(gscs[d >> 6]);
                const int dst_d = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
                dst_row[dst_d]  = __float2half_rn(x * ps.scale);
            }
        }
    } else if constexpr (Codec == common::KvCodecKind::Fp8G128 ||
                         Codec == common::KvCodecKind::K8V4) {
        const auto* codes = data + srow * D;
        const auto* gscs  = scs + srow * (D / 128);
        const std::uint8_t sc0 = gscs[0];
        const std::uint8_t sc1 = (D == 256) ? gscs[1] : sc0;
        const std::uint8_t smx = sc0 > sc1 ? sc0 : sc1;
        if (lane == 0) { *dst_inv = common::ue8m0_to_float(smx); }
        // Each thread in [0, D/16) decodes 16 FP8 bytes -> 2x uint4 scaled by 2^(sc_g - smx)
        if (lane < D / 16) {
            const int col16        = lane;
            const std::uint8_t scg = (D == 256 && col16 >= 8) ? sc1 : sc0;
            const int eff_delta    = static_cast<int>(scg) - static_cast<int>(smx) + 8; // <= 8
            const uint4 raw        = common::load_vec<uint4>(codes + col16 * 16);
            unsigned h[8];
            fp8_u32_to_half2_u32(raw.x, h[0], h[1]);
            fp8_u32_to_half2_u32(raw.y, h[2], h[3]);
            fp8_u32_to_half2_u32(raw.z, h[4], h[5]);
            fp8_u32_to_half2_u32(raw.w, h[6], h[7]);
            const __half f =
                (eff_delta >= -24)
                    ? __float2half_rn(__uint_as_float(static_cast<unsigned>(eff_delta + 127) << 23))
                    : __ushort_as_half(0);
            const __half2 f2 = __halves2half2(f, f);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), f2);
                h[j]             = *reinterpret_cast<const unsigned*>(&hv);
            }
            const int blk   = col16 >> 2;
            const int sub_a = (col16 & 3) * 2;
            const int sub_b = sub_a + 1;
            common::store_vec(dst_row + (blk << 6) + ((sub_a ^ sw) << 3),
                              make_uint4(h[0], h[1], h[2], h[3]));
            common::store_vec(dst_row + (blk << 6) + ((sub_b ^ sw) << 3),
                              make_uint4(h[4], h[5], h[6], h[7]));
        }
    } else {
        // Nvfp4G16: max finite magnitude 6 * 448 = 2688 << 65504 -> exact in FP16 with inv=1.0
        const auto* codes = data + srow * (D / 2);
        const auto* gscs  = scs + srow * (D / 16);
        if (lane == 0) { *dst_inv = 1.0F; }
        if (lane < D / 16) {
            const int col16  = lane;
            const uint2 raw  = common::load_vec<uint2>(codes + col16 * 8);
            uint4 lo, hi;
            dequant_nvfp4_16_f16(raw, gscs[col16], lo, hi);
            const int blk   = col16 >> 2;
            const int sub_a = (col16 & 3) * 2;
            const int sub_b = sub_a + 1;
            common::store_vec(dst_row + (blk << 6) + ((sub_a ^ sw) << 3), lo);
            common::store_vec(dst_row + (blk << 6) + ((sub_b ^ sw) << 3), hi);
        }
    }
}

// Measure amax of one V row for dynamic V-tile scaling (returns 0 for null page).
template <int D, common::KvCodecKind Codec>
__device__ __forceinline__ float measure_causal_v_row_amax_warp(
    const std::uint8_t* __restrict__ page_ptr, const PagedKvDeviceDesc& paged, int kv_head,
    std::uint32_t tip, int lane) {
    if (page_ptr == nullptr) { return 0.0F; }
    const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
    const std::uint8_t* data = page_ptr + paged.v_data_off;
    const std::uint8_t* scs  = page_ptr + paged.v_scale_off;

    if constexpr (Codec == common::KvCodecKind::Bf16F16) {
        return 0.0F; // Already FP16!
    } else if constexpr (Codec == common::KvCodecKind::Bf16Bf16) {
        const auto* v_row = reinterpret_cast<const __nv_bfloat16*>(data) + srow * D;
        float amax        = 0.0F;
#pragma unroll
        for (int c = 0; c < D / 32; ++c) {
            amax = fmaxf(amax, fabsf(__bfloat162float(v_row[c * 32 + lane])));
        }
        return amax;
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        const auto* gscs = reinterpret_cast<const __half*>(scs) + srow * (D / 64);
        float amax       = 0.0F;
        if (lane < D / 64) { amax = fabsf(__half2float(gscs[lane])) * 128.0F; }
        return amax;
    } else if constexpr (Codec == common::KvCodecKind::Fp8G128) {
        const auto* gscs = scs + srow * (D / 128);
        float amax       = 0.0F;
        if (lane < D / 128) { amax = common::ue8m0_to_float(gscs[lane]) * 448.0F; }
        return amax;
    } else {
        // Nvfp4G16 / K8V4 V is NVFP4 -> max magnitude <= 2688, always fits FP16!
        return 0.0F;
    }
}

// Decode one V row from any of the 6 codecs into Volta V-swizzled FP16 SMEM [D].
template <int D, common::KvCodecKind Codec>
__device__ __forceinline__ void stage_causal_v_row_warp(
    const std::uint8_t* __restrict__ page_ptr, const PagedKvDeviceDesc& paged, int kv_head,
    std::uint32_t tip, int vr, int lane, float v_scale, std::uint32_t dst_row_u32) {
    static_assert(D == 128 || D == 256);
    const std::uint32_t sw_u4 = (vr & 2) ? 64U : 0U;
    const bool odd_r          = (vr & 1) != 0;

    auto store16 = [&](int vc8, uint4 v) {
        const uint4 vs = odd_r ? make_uint4(v.z, v.w, v.x, v.y) : v;
        sts128(dst_row_u32 + ((static_cast<std::uint32_t>(vc8) * 16U) ^ sw_u4), vs);
    };

    if (page_ptr == nullptr) {
        if (lane < D / 8) { store16(lane, make_uint4(0U, 0U, 0U, 0U)); }
        return;
    }

    const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
    const std::uint8_t* data = page_ptr + paged.v_data_off;
    const std::uint8_t* scs  = page_ptr + paged.v_scale_off;

    if constexpr (Codec == common::KvCodecKind::Bf16F16) {
        const auto* v_row = reinterpret_cast<const __half*>(data) + srow * D;
        if (lane < D / 8) {
            const uint4 raw = common::load_vec<uint4>(v_row + lane * 8);
            if (v_scale == 1.0F) {
                store16(lane, raw);
            } else {
                const float2 a    = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 b    = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                const float2 c    = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
                const float2 e    = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
                const unsigned h0 = common::pack_f16x2(a.x * v_scale, a.y * v_scale);
                const unsigned h1 = common::pack_f16x2(b.x * v_scale, b.y * v_scale);
                const unsigned h2 = common::pack_f16x2(c.x * v_scale, c.y * v_scale);
                const unsigned h3 = common::pack_f16x2(e.x * v_scale, e.y * v_scale);
                store16(lane, make_uint4(h0, h1, h2, h3));
            }
        }
    } else if constexpr (Codec == common::KvCodecKind::Bf16Bf16) {
        const auto* v_row = reinterpret_cast<const __nv_bfloat16*>(data) + srow * D;
        if (lane < D / 8) {
            const uint4 raw   = common::load_vec<uint4>(v_row + lane * 8);
            const float2 a    = common::bf16x2_bits_to_float2(raw.x);
            const float2 b    = common::bf16x2_bits_to_float2(raw.y);
            const float2 c    = common::bf16x2_bits_to_float2(raw.z);
            const float2 e    = common::bf16x2_bits_to_float2(raw.w);
            const unsigned h0 = common::pack_f16x2(a.x * v_scale, a.y * v_scale);
            const unsigned h1 = common::pack_f16x2(b.x * v_scale, b.y * v_scale);
            const unsigned h2 = common::pack_f16x2(c.x * v_scale, c.y * v_scale);
            const unsigned h3 = common::pack_f16x2(e.x * v_scale, e.y * v_scale);
            store16(lane, make_uint4(h0, h1, h2, h3));
        }
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        const auto* codes = reinterpret_cast<const std::int8_t*>(data) + srow * D;
        const auto* gscs  = reinterpret_cast<const __half*>(scs) + srow * (D / 64);
        if (lane < D / 16) {
            const int col16 = lane;
            const uint4 raw = common::load_vec<uint4>(codes + col16 * 16);
            const __half sc = __float2half_rn(__half2float(gscs[col16 >> 2]) * v_scale);
            uint4 lo, hi;
            dequant_int8_16_f16(raw, sc, lo, hi);
            store16(col16 * 2, lo);
            store16(col16 * 2 + 1, hi);
        }
    } else if constexpr (Codec == common::KvCodecKind::Fp8G128) {
        const auto* codes = data + srow * D;
        const auto* gscs  = scs + srow * (D / 128);
        if (lane < D / 16) {
            const int col16     = lane;
            const uint4 raw     = common::load_vec<uint4>(codes + col16 * 16);
            const float eff_sc  = common::ue8m0_to_float(gscs[col16 >> 3]) * v_scale * 256.0F;
            unsigned h[8];
            fp8_u32_to_half2_u32(raw.x, h[0], h[1]);
            fp8_u32_to_half2_u32(raw.y, h[2], h[3]);
            fp8_u32_to_half2_u32(raw.z, h[4], h[5]);
            fp8_u32_to_half2_u32(raw.w, h[6], h[7]);
            if (eff_sc >= 0x1p-14F && eff_sc <= 32768.0F) {
                const __half s   = __float2half_rn(eff_sc);
                const __half2 s2 = __halves2half2(s, s);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
                    h[j]             = *reinterpret_cast<const unsigned*>(&hv);
                }
            } else {
                const float g_sc = common::ue8m0_to_float(gscs[col16 >> 3]) * v_scale;
                const auto* b    = reinterpret_cast<const std::uint8_t*>(&raw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h[j] = common::pack_f16x2(v100::decode_e4m3_f32(b[2 * j]) * g_sc,
                                              v100::decode_e4m3_f32(b[2 * j + 1]) * g_sc);
                }
            }
            store16(col16 * 2, make_uint4(h[0], h[1], h[2], h[3]));
            store16(col16 * 2 + 1, make_uint4(h[4], h[5], h[6], h[7]));
        }
    } else {
        // Nvfp4G16 / K8V4 V is NVFP4
        const auto* codes = data + srow * (D / 2);
        const auto* gscs  = scs + srow * (D / 16);
        if (lane < D / 16) {
            const int col16 = lane;
            const uint2 raw = common::load_vec<uint2>(codes + col16 * 8);
            if (v_scale == 1.0F) {
                uint4 lo, hi;
                dequant_nvfp4_16_f16(raw, gscs[col16], lo, hi);
                store16(col16 * 2, lo);
                store16(col16 * 2 + 1, hi);
            } else {
                const float sc      = v100::decode_e4m3_f32(gscs[col16]) * v_scale;
                const unsigned w[2] = {raw.x, raw.y};
                unsigned h[8];
#pragma unroll
                for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                    for (int bi = 0; bi < 4; ++bi) {
                        const std::uint8_t byte =
                            static_cast<std::uint8_t>((w[wi] >> (bi * 8)) & 0xffU);
                        const float2 f = v100::decode_e2m1_byte_f32x2(byte);
                        h[wi * 4 + bi] = common::pack_f16x2(f.x * sc, f.y * sc);
                    }
                }
                store16(col16 * 2, make_uint4(h[0], h[1], h[2], h[3]));
                store16(col16 * 2 + 1, make_uint4(h[4], h[5], h[6], h[7]));
            }
        }
    }
}

} // namespace ninfer::ops::v100_attn
