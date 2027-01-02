#pragma once

#include "common/attention/operands.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/hadamard.cuh"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::v100_attn {

__device__ __forceinline__ std::uint32_t encode_fp8_e4m3_rn(float v) {
    const std::uint32_t u     = __float_as_uint(v);
    const std::uint32_t sign  = (u >> 24) & 0x80U;
    const std::uint32_t mag   = u & 0x7fffffffU;
    const std::uint32_t exp_m = mag - (120U << 23);
    const std::uint32_t lsb   = (exp_m >> 20) & 1U;
    const std::uint32_t norm  = (exp_m + 0x7ffffU + lsb) >> 20;
    const std::uint32_t sub   = __float2uint_rn(__uint_as_float(mag) * 512.0F);
    std::uint32_t code        = (mag < 0x3c800000U) ? sub : norm;
    code                      = (mag >= 0x43e00000U) ? 0x7eU : code;
    return (mag > 0x7f800000U) ? 0x7fU : (sign | code);
}

template <bool Fp8Only = false>
__device__ __forceinline__ void kv_write_plane_d256_regs_warp(
    float (&vals)[8], std::uint8_t* __restrict__ page_ptr, std::size_t data_off,
    std::size_t scale_off, context::KvQuantFormat quant, bool store_as_f16, bool hadamard,
    int kv_head, std::uint32_t tok_in_page, std::uint32_t block_tokens, int lane) {
    const std::size_t slot_row = static_cast<std::size_t>(kv_head) * block_tokens + tok_in_page;
    std::uint8_t* data_base    = page_ptr + data_off;
    std::uint8_t* scale_base =
        (Fp8Only || quant != context::KvQuantFormat::None) ? (page_ptr + scale_off) : nullptr;

    if (hadamard) { hadamard_d256_warp_contiguous(vals, lane); }

    if (Fp8Only || quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8, 16));
        const auto sc    = common::fp8_ue8m0_scale(amax);
        const float inv  = sc.inverse_scale;
        std::uint32_t w0 = 0U;
        std::uint32_t w1 = 0U;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w0 |= encode_fp8_e4m3_rn(vals[i] * inv) << (8 * i);
            w1 |= encode_fp8_e4m3_rn(vals[i + 4] * inv) << (8 * i);
        }
        common::store_vec(data_base + slot_row * 256 + lane * 8, make_uint2(w0, w1));
        if ((lane & 15) == 0 && scale_base) { scale_base[slot_row * 2 + (lane >> 4)] = sc.scale; }
        return;
    }

    if constexpr (!Fp8Only) {
        if (quant == context::KvQuantFormat::None) {
            if (store_as_f16) {
                auto* dst = reinterpret_cast<__half*>(data_base) + slot_row * 256 + lane * 8;
                common::store_vec(dst, make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                                  common::pack_f16x2(vals[2], vals[3]),
                                                  common::pack_f16x2(vals[4], vals[5]),
                                                  common::pack_f16x2(vals[6], vals[7])));
            } else {
                auto* dst = reinterpret_cast<__nv_bfloat16*>(data_base) + slot_row * 256 + lane * 8;
                common::store_vec(dst, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                  common::pack_bf16x2(vals[2], vals[3]),
                                                  common::pack_bf16x2(vals[4], vals[5]),
                                                  common::pack_bf16x2(vals[6], vals[7])));
            }
            return;
        }
        if (quant == context::KvQuantFormat::Int8Group64F16) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 8));
            const auto sc    = common::int8_fp16_scale(amax);
            std::uint32_t w0 = 0U;
            std::uint32_t w1 = 0U;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w0 |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                          common::int8_quant_code(vals[i], sc.inverse_scale)))
                      << (8 * i);
                w1 |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(
                          common::int8_quant_code(vals[i + 4], sc.inverse_scale)))
                      << (8 * i);
            }
            common::store_vec(reinterpret_cast<std::int8_t*>(data_base) + slot_row * 256 + lane * 8,
                              make_uint2(w0, w1));
            if ((lane & 7) == 0 && scale_base) {
                reinterpret_cast<__half*>(scale_base)[slot_row * 4 + (lane >> 3)] = sc.scale;
            }
            return;
        }
        if (quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax                  = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 2));
            const std::uint8_t sc = common::nvfp4_activation_scale(amax, 1.0F);
            std::uint32_t packed  = 0;
            if (sc != 0) {
                const float ds = v100::decode_e4m3_f32(sc);
                const std::uint8_t b0 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[0], ds), __fdiv_rn(vals[1], ds));
                const std::uint8_t b1 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[2], ds), __fdiv_rn(vals[3], ds));
                const std::uint8_t b2 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[4], ds), __fdiv_rn(vals[5], ds));
                const std::uint8_t b3 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[6], ds), __fdiv_rn(vals[7], ds));
                packed = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 8) |
                         (static_cast<std::uint32_t>(b2) << 16) |
                         (static_cast<std::uint32_t>(b3) << 24);
            }
            reinterpret_cast<std::uint32_t*>(data_base + slot_row * 128)[lane] = packed;
            if ((lane & 1) == 0 && scale_base) {
                scale_base[slot_row * 16 + (lane >> 1)] = sc;
            }
        }
    }
}

// Encode & store ONE head row (BF16[D]) into one physical page plane (bit-exact with kv_cache.cu).
// Uses branchless FP32 E2M1 RN-even encoding for Nvfp4Group16Ue4m3 (zero FP64 fallback / zero spill).
__device__ __forceinline__ void kv_write_plane_warp(
    const __nv_bfloat16* __restrict__ src_row, std::uint8_t* __restrict__ page_ptr,
    std::size_t data_off, std::size_t scale_off, context::KvQuantFormat quant, bool store_as_f16,
    bool hadamard, int d, int kv_head, std::uint32_t tok_in_page, std::uint32_t block_tokens,
    int lane) {
    const std::size_t slot_row = static_cast<std::size_t>(kv_head) * block_tokens + tok_in_page;
    std::uint8_t* data_base    = page_ptr + data_off;
    std::uint8_t* scale_base =
        (quant != context::KvQuantFormat::None) ? (page_ptr + scale_off) : nullptr;

    if (d == 256) {
        float vals[8];
        const uint4 raw = common::load_vec<uint4>(src_row + lane * 8);
        const float2 a  = common::bf16x2_bits_to_float2(raw.x);
        const float2 b  = common::bf16x2_bits_to_float2(raw.y);
        const float2 c  = common::bf16x2_bits_to_float2(raw.z);
        const float2 e  = common::bf16x2_bits_to_float2(raw.w);
        vals[0]         = a.x;
        vals[1]         = a.y;
        vals[2]         = b.x;
        vals[3]         = b.y;
        vals[4]         = c.x;
        vals[5]         = c.y;
        vals[6]         = e.x;
        vals[7]         = e.y;
        if (hadamard) { hadamard_d256_warp_contiguous(vals, lane); }

        if (quant == context::KvQuantFormat::None) {
            if (store_as_f16) {
                auto* dst = reinterpret_cast<__half*>(data_base) + slot_row * 256 + lane * 8;
                common::store_vec(dst, make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                                  common::pack_f16x2(vals[2], vals[3]),
                                                  common::pack_f16x2(vals[4], vals[5]),
                                                  common::pack_f16x2(vals[6], vals[7])));
            } else {
                auto* dst = reinterpret_cast<__nv_bfloat16*>(data_base) + slot_row * 256 + lane * 8;
                if (!hadamard) {
                    common::store_vec(dst, raw);
                } else {
                    common::store_vec(dst, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                      common::pack_bf16x2(vals[2], vals[3]),
                                                      common::pack_bf16x2(vals[4], vals[5]),
                                                      common::pack_bf16x2(vals[6], vals[7])));
                }
            }
            return;
        }
        if (quant == context::KvQuantFormat::Int8Group64F16) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 8));
            const auto sc = common::int8_fp16_scale(amax);
            std::int8_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { q[i] = common::int8_quant_code(vals[i], sc.inverse_scale); }
            common::store_vec(reinterpret_cast<std::int8_t*>(data_base) + slot_row * 256 + lane * 8,
                              *reinterpret_cast<const uint2*>(q));
            if ((lane & 7) == 0 && scale_base) {
                reinterpret_cast<__half*>(scale_base)[slot_row * 4 + (lane >> 3)] = sc.scale;
            }
            return;
        }
        if (quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8, 16));
            const auto sc = common::fp8_ue8m0_scale(amax);
            unsigned q[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                q[p] = common::fp8_quant_code2(vals[2 * p], vals[2 * p + 1], sc.inverse_scale);
            }
            common::store_vec(data_base + slot_row * 256 + lane * 8,
                              make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16)));
            if ((lane & 15) == 0 && scale_base) {
                scale_base[slot_row * 2 + (lane >> 4)] = sc.scale;
            }
            return;
        }
        if (quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
            amax                  = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 2));
            const std::uint8_t sc = common::nvfp4_activation_scale(amax, 1.0F);
            std::uint32_t packed  = 0;
            if (sc != 0) {
                const float ds = v100::decode_e4m3_f32(sc);
                const std::uint8_t b0 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[0], ds), __fdiv_rn(vals[1], ds));
                const std::uint8_t b1 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[2], ds), __fdiv_rn(vals[3], ds));
                const std::uint8_t b2 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[4], ds), __fdiv_rn(vals[5], ds));
                const std::uint8_t b3 =
                    encode_fp4_e2m1x2_rn(__fdiv_rn(vals[6], ds), __fdiv_rn(vals[7], ds));
                packed = static_cast<std::uint32_t>(b0) | (static_cast<std::uint32_t>(b1) << 8) |
                         (static_cast<std::uint32_t>(b2) << 16) |
                         (static_cast<std::uint32_t>(b3) << 24);
            }
            reinterpret_cast<std::uint32_t*>(data_base + slot_row * 128)[lane] = packed;
            if ((lane & 1) == 0 && scale_base) {
                scale_base[slot_row * 16 + (lane >> 1)] = sc;
            }
            return;
        }
    }

    // General D path
    if (quant == context::KvQuantFormat::None) {
        if (store_as_f16) {
            auto* dst = reinterpret_cast<__half*>(data_base) + slot_row * d;
            for (int i = lane; i < d; i += 32) {
                dst[i] = __float2half_rn(__bfloat162float(src_row[i]));
            }
        } else {
            auto* dst = reinterpret_cast<__nv_bfloat16*>(data_base) + slot_row * d;
            for (int i = lane; i < d; i += 32) { dst[i] = src_row[i]; }
        }
        return;
    }
    if (quant == context::KvQuantFormat::Int8Group64F16) {
        const int groups = d / 64;
        auto* dst        = reinterpret_cast<std::int8_t*>(data_base) + slot_row * d;
        auto* sc_dst     = reinterpret_cast<__half*>(scale_base) + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            const float x0 = __bfloat162float(src_row[g * 64 + lane]);
            const float x1 = __bfloat162float(src_row[g * 64 + lane + 32]);
            float amax     = common::warp_max(fmaxf(fabsf(x0), fabsf(x1)));
            amax           = __shfl_sync(0xffffffffU, amax, 0);
            const auto sc  = common::int8_fp16_scale(amax);
            dst[g * 64 + lane]      = common::int8_quant_code(x0, sc.inverse_scale);
            dst[g * 64 + lane + 32] = common::int8_quant_code(x1, sc.inverse_scale);
            if (lane == 0 && scale_base) { sc_dst[g] = sc.scale; }
        }
        return;
    }
    if (quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        const int groups = d / 128;
        auto* dst        = data_base + slot_row * d;
        auto* sc_dst     = scale_base + slot_row * groups;
        for (int g = 0; g < groups; ++g) {
            float x[4];
            float amax = 0.0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = __bfloat162float(src_row[g * 128 + lane * 4 + k]);
                amax = fmaxf(amax, fabsf(x[k]));
            }
            amax              = __shfl_sync(0xffffffffU, common::warp_max(amax), 0);
            const auto sc     = common::fp8_ue8m0_scale(amax);
            const unsigned p0 = common::fp8_quant_code2(x[0], x[1], sc.inverse_scale);
            const unsigned p1 = common::fp8_quant_code2(x[2], x[3], sc.inverse_scale);
            reinterpret_cast<std::uint32_t*>(dst + g * 128)[lane] = p0 | (p1 << 16);
            if (lane == 0 && scale_base) { sc_dst[g] = sc.scale; }
        }
        return;
    }
    if (quant == context::KvQuantFormat::Nvfp4Group16Ue4m3) {
        const int groups = d / 16;
        auto* dst        = data_base + slot_row * (d / 2);
        auto* sc_dst     = scale_base + slot_row * groups;
        for (int g = 0; g < groups; g += 2) {
            const int gg   = g + (lane >> 4);
            const int elem = lane & 15;
            const float x  = (gg < groups) ? __bfloat162float(src_row[gg * 16 + elem]) : 0.0F;
            float amax     = fabsf(x);
            amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1, 16));
            amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 2, 16));
            amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 4, 16));
            amax           = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 8, 16));
            const std::uint8_t sc = common::nvfp4_activation_scale(amax, 1.0F);
            const float mate      = __shfl_xor_sync(0xffffffffU, x, 1, 16);
            if ((elem & 1) == 0 && gg < groups) {
                if (sc != 0) {
                    const float ds = v100::decode_e4m3_f32(sc);
                    dst[gg * 8 + (elem >> 1)] =
                        encode_fp4_e2m1x2_rn(__fdiv_rn(x, ds), __fdiv_rn(mate, ds));
                } else {
                    dst[gg * 8 + (elem >> 1)] = 0;
                }
            }
            if (elem == 0 && gg < groups && scale_base) { sc_dst[gg] = sc; }
        }
    }
}

// Decode ONE cached head vector into FP32 registers (c=0..7, d=c*32+lane) across all 6 codecs.
__device__ __forceinline__ void kv_load_decoded_warp(
    const std::uint8_t* __restrict__ page_ptr, std::size_t data_off, std::size_t scale_off,
    context::KvQuantFormat quant, bool v_is_f16, int d, int kv_head, std::uint32_t tok_in_page,
    std::uint32_t block_tokens, int lane, float (&out)[8]) {
    const std::size_t slot_row = static_cast<std::size_t>(kv_head) * block_tokens + tok_in_page;
    const std::uint8_t* data   = page_ptr + data_off;
    const std::uint8_t* scales = page_ptr + scale_off;
    if (quant == context::KvQuantFormat::None) {
        const auto* base = reinterpret_cast<const std::uint16_t*>(data) + slot_row * d;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int idx = c * 32 + lane;
            if (idx < d) {
                out[c] = v_is_f16 ? __half2float(__ushort_as_half(base[idx]))
                                  : __bfloat162float(__ushort_as_bfloat16(base[idx]));
            } else {
                out[c] = 0.0F;
            }
        }
        return;
    }
    if (quant == context::KvQuantFormat::Int8Group64F16) {
        const auto* codes = reinterpret_cast<const std::int8_t*>(data) + slot_row * d;
        const auto* scs   = reinterpret_cast<const __half*>(scales) + slot_row * (d / 64);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int idx = c * 32 + lane;
            if (idx < d) {
                out[c] = static_cast<float>(codes[idx]) * __half2float(scs[idx >> 6]);
            } else {
                out[c] = 0.0F;
            }
        }
        return;
    }
    if (quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        const auto* codes = data + slot_row * d;
        const auto* scs   = scales + slot_row * (d / 128);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int idx = c * 32 + lane;
            if (idx < d) {
                out[c] = v100::decode_e4m3_f32(codes[idx]) * common::ue8m0_to_float(scs[idx >> 7]);
            } else {
                out[c] = 0.0F;
            }
        }
        return;
    }
    // Nvfp4Group16Ue4m3
    const auto* codes = data + slot_row * (d / 2);
    const auto* scs   = scales + slot_row * (d / 16);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int idx = c * 32 + lane;
        if (idx < d) {
            const std::uint8_t byte = codes[idx >> 1];
            const unsigned nib      = (idx & 1) ? static_cast<unsigned>(byte >> 4)
                                                : static_cast<unsigned>(byte & 0x0FU);
            out[c] = v100::decode_e2m1_nibble_f32(nib) * v100::decode_e4m3_f32(scs[idx >> 4]);
        } else {
            out[c] = 0.0F;
        }
    }
}

} // namespace ninfer::ops::v100_attn
