#include "targets/v100/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace ninfer::ops::v100::moe {
namespace {

__device__ __forceinline__ bool is_normal_f32(float x) noexcept {
    const unsigned exp = __float_as_uint(x) & 0x7f800000u;
    return exp != 0u && exp != 0x7f800000u;
}

__device__ __forceinline__ float inverse_pow2(float scale) noexcept {
    const unsigned bits = __float_as_uint(scale);
    return __uint_as_float((254u << 23) - bits);
}

__device__ __forceinline__ float v100_silu_mul_safe(float g, float u) noexcept {
    if (__builtin_expect(g > -87.0f && g < 88.0f, true)) {
        const float p = __fdividef(g, 1.0f + __expf(-g)) * u;
        if (__builtin_expect(!is_normal_f32(p) && g != 0.0f && u != 0.0f, false)) {
            return __int_as_float(0x7f800000);
        }
        return p;
    }
    if (g <= -87.0f && u != 0.0f) { return __int_as_float(0x7f800000); }
    const float p = common::silu(g) * u;
    if (__builtin_expect(!is_normal_f32(p) && g != 0.0f && u != 0.0f, false)) {
        return __int_as_float(0x7f800000);
    }
    return p;
}

__device__ __forceinline__ float eval_act_fast_safe(const MoeActivationSpec& spec, float g,
                                                    float u) noexcept {
    if (__builtin_expect(spec.kind == MoeActivationKind::SwiGlu, true)) {
        return v100_silu_mul_safe(g, u);
    }
    return eval_moe_activation(spec, g, u);
}

__device__ __forceinline__ double silu_f64(double x) noexcept {
    return x >= 0.0 ? x / (1.0 + exp(-x)) : (x * exp(x)) / (1.0 + exp(x));
}

__device__ __forceinline__ double eval_act_f64(const MoeActivationSpec& spec, double g,
                                               double u) noexcept {
    if (spec.kind == MoeActivationKind::SwiGlu) { return silu_f64(g) * u; }
    if (spec.kind == MoeActivationKind::ClampedSwiGlu) {
        const double lim = static_cast<double>(spec.clamp_limit);
        const double cg  = g < lim ? g : lim;
        const double cu  = u < -lim ? -lim : (u > lim ? lim : u);
        return silu_f64(cg) * cu;
    }
    if (spec.kind == MoeActivationKind::Relu2) {
        const double r = g > 0.0 ? g : 0.0;
        return (r * r) * u;
    }
    return static_cast<double>(eval_moe_activation(spec, static_cast<float>(g), static_cast<float>(u)));
}

__device__ __forceinline__ bool try_hoist_gu_scale(float inv, float mscale, bool is_mul,
                                                   float& out_f) noexcept {
    const float f = is_mul ? (inv * mscale) : (inv / mscale);
    out_f         = f;
    return is_normal_f32(inv) && is_normal_f32(mscale) && is_normal_f32(f);
}

__device__ __forceinline__ bool try_hoist_dn_scale(float inv, float cval, float mscale, bool is_mul,
                                                   float& out_f) noexcept {
    if (cval == 0.0f) {
        out_f = 0.0f;
        return is_normal_f32(inv) && is_normal_f32(mscale);
    }
    const float prod = inv * cval;
    const float f    = is_mul ? (prod * mscale) : (prod / mscale);
    out_f            = f;
    return is_normal_f32(inv) && is_normal_f32(cval) && is_normal_f32(mscale) &&
           is_normal_f32(prod) && is_normal_f32(f);
}

__device__ __forceinline__ float scale_gu_val(float val, float inv_scale, float mscale,
                                              bool is_mul) noexcept {
    float f;
    float res;
    if (__builtin_expect(try_hoist_gu_scale(inv_scale, mscale, is_mul, f), true)) {
        res = val * f;
    } else {
        const double d = static_cast<double>(val) * static_cast<double>(inv_scale);
        res            = static_cast<float>(is_mul ? (d * static_cast<double>(mscale))
                                                   : (d / static_cast<double>(mscale)));
    }
    if (__builtin_expect(!is_normal_f32(res) && val != 0.0f, false)) {
        return __int_as_float(0x7f800000);
    }
    return res;
}

__device__ __forceinline__ float scale_dn_val(float val, float inv_scale, float mscale, float coeff,
                                              bool is_mul) noexcept {
    float f;
    if (__builtin_expect(try_hoist_dn_scale(inv_scale, coeff, mscale, is_mul, f), true)) {
        return val * f;
    }
    const double d =
        static_cast<double>(val) * static_cast<double>(inv_scale) * static_cast<double>(coeff);
    return static_cast<float>(is_mul ? (d * static_cast<double>(mscale))
                                     : (d / static_cast<double>(mscale)));
}

__device__ __forceinline__ float dot_bf16_k16_perm(float sum, unsigned word0, unsigned word1,
                                                   std::uint8_t scale_code, uint4 x0,
                                                   uint4 x1) noexcept {
    const half2 sc = v100_fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    v100_nvfp4_word_to_half2x4(word0, sc, w0);
    v100_nvfp4_word_to_half2x4(word1, sc, w1);

    const float2 a0 = common::bf16x2_bits_to_float2(x0.x);
    const float2 a1 = common::bf16x2_bits_to_float2(x0.y);
    const float2 a2 = common::bf16x2_bits_to_float2(x0.z);
    const float2 a3 = common::bf16x2_bits_to_float2(x0.w);
    {
        const float2 p0 = __half22float2(w0[0]);
        const float2 p1 = __half22float2(w0[1]);
        const float2 p2 = __half22float2(w0[2]);
        const float2 p3 = __half22float2(w0[3]);
        sum             = fmaf(a0.x, p0.x, fmaf(a2.x, p0.y, sum));
        sum             = fmaf(a0.y, p1.x, fmaf(a2.y, p1.y, sum));
        sum             = fmaf(a1.x, p2.x, fmaf(a3.x, p2.y, sum));
        sum             = fmaf(a1.y, p3.x, fmaf(a3.y, p3.y, sum));
    }
    const float2 b0 = common::bf16x2_bits_to_float2(x1.x);
    const float2 b1 = common::bf16x2_bits_to_float2(x1.y);
    const float2 b2 = common::bf16x2_bits_to_float2(x1.z);
    const float2 b3 = common::bf16x2_bits_to_float2(x1.w);
    {
        const float2 p0 = __half22float2(w1[0]);
        const float2 p1 = __half22float2(w1[1]);
        const float2 p2 = __half22float2(w1[2]);
        const float2 p3 = __half22float2(w1[3]);
        sum             = fmaf(b0.x, p0.x, fmaf(b2.x, p0.y, sum));
        sum             = fmaf(b0.y, p1.x, fmaf(b2.y, p1.y, sum));
        sum             = fmaf(b1.x, p2.x, fmaf(b3.x, p2.y, sum));
        sum             = fmaf(b1.y, p3.x, fmaf(b3.y, p3.y, sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_fp32_k16_perm(float sum, uint2 packed, std::uint8_t scale_code,
                                                   const float4 (&x)[4]) noexcept {
    const half2 sc = v100_fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    v100_nvfp4_word_to_half2x4(packed.x, sc, w0);
    v100_nvfp4_word_to_half2x4(packed.y, sc, w1);
    {
        const float2 p0 = __half22float2(w0[0]);
        const float2 p1 = __half22float2(w0[1]);
        const float2 p2 = __half22float2(w0[2]);
        const float2 p3 = __half22float2(w0[3]);
        sum             = fmaf(x[0].x, p0.x, fmaf(x[1].x, p0.y, sum));
        sum             = fmaf(x[0].y, p1.x, fmaf(x[1].y, p1.y, sum));
        sum             = fmaf(x[0].z, p2.x, fmaf(x[1].z, p2.y, sum));
        sum             = fmaf(x[0].w, p3.x, fmaf(x[1].w, p3.y, sum));
    }
    {
        const float2 p0 = __half22float2(w1[0]);
        const float2 p1 = __half22float2(w1[1]);
        const float2 p2 = __half22float2(w1[2]);
        const float2 p3 = __half22float2(w1[3]);
        sum             = fmaf(x[2].x, p0.x, fmaf(x[3].x, p0.y, sum));
        sum             = fmaf(x[2].y, p1.x, fmaf(x[3].y, p1.y, sum));
        sum             = fmaf(x[2].z, p2.x, fmaf(x[3].z, p2.y, sum));
        sum             = fmaf(x[2].w, p3.x, fmaf(x[3].w, p3.y, sum));
    }
    return sum;
}

__device__ __forceinline__ double dot_bf16_k16_f64(double sum, unsigned w0_word, unsigned w1_word,
                                                   std::uint8_t scale_code, uint4 x0,
                                                   uint4 x1) noexcept {
    const half2 sc = v100_fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    v100_nvfp4_word_to_half2x4(w0_word, sc, w0);
    v100_nvfp4_word_to_half2x4(w1_word, sc, w1);
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p0 = __half22float2(w0[j]);
        const float2 p1 = __half22float2(w1[j]);
        sum = fma(static_cast<double>(__bfloat162float(b0[j])), static_cast<double>(p0.x),
                  fma(static_cast<double>(__bfloat162float(b0[j + 4])), static_cast<double>(p0.y),
                      sum));
        sum = fma(static_cast<double>(__bfloat162float(b1[j])), static_cast<double>(p1.x),
                  fma(static_cast<double>(__bfloat162float(b1[j + 4])), static_cast<double>(p1.y),
                      sum));
    }
    return sum;
}

__device__ __forceinline__ double dot_fp64_k16_f64(double sum, uint2 packed,
                                                   std::uint8_t scale_code,
                                                   const double* x) noexcept {
    const half2 sc = v100_fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    v100_nvfp4_word_to_half2x4(packed.x, sc, w0);
    v100_nvfp4_word_to_half2x4(packed.y, sc, w1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p0 = __half22float2(w0[j]);
        const float2 p1 = __half22float2(w1[j]);
        sum             = fma(x[j], static_cast<double>(p0.x),
                              fma(x[j + 4], static_cast<double>(p0.y), sum));
        sum             = fma(x[j + 8], static_cast<double>(p1.x),
                              fma(x[j + 12], static_cast<double>(p1.y), sum));
    }
    return sum;
}

__device__ __forceinline__ int v100_moe_w_row(int row) noexcept {
    return (row & ~12) | ((row & 4) << 1) | ((row & 8) >> 1);
}

__device__ __forceinline__ int v100_moe_pcol64(int tok, int col) noexcept {
    return col ^ (tok & 5);
}

__device__ __forceinline__ half2 v100_fp8_u16_to_half2_x64(std::uint16_t sc16) noexcept {
    const unsigned lo     = sc16 & 255u;
    const unsigned hi     = (sc16 >> 8) & 255u;
    const unsigned packed = lo | (hi << 16);
    unsigned bits         = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    if ((lo & 127u) == 127u) { bits |= 0x7fffu; }
    if ((hi & 127u) == 127u) { bits |= 0x7fff0000u; }
    return __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.0f));
}

__device__ __forceinline__ float2 v100_fp8_u16_to_f32x2_x16384(std::uint16_t sc16) noexcept {
    const unsigned lo     = sc16 & 255u;
    const unsigned hi     = (sc16 >> 8) & 255u;
    const unsigned packed = lo | (hi << 16);
    unsigned bits         = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    if ((lo & 127u) == 127u) { bits |= 0x7fffu; }
    if ((hi & 127u) == 127u) { bits |= 0x7fff0000u; }
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(&bits));
    return make_float2(f.x * 4194304.0f, f.y * 4194304.0f);
}

__device__ __forceinline__ void decode_nvfp4_k32_to_smem_x256inv(half* dst, uint4 w4,
                                                                 std::uint16_t sc16) noexcept {
    const half2 sc01 = v100_fp8_u16_to_half2_x64(sc16);
    const half2 sc0  = __low2half2(sc01);
    const half2 sc1  = __high2half2(sc01);
    __align__(16) half2 h[4];
    auto dec_word = [&](unsigned word, half2 sc, half* out) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned bits =
                ((word << (12 - 4 * j)) & 0x80008000u) |
                (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            h[j] = __hmul2(*reinterpret_cast<const half2*>(&bits), sc);
        }
        *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(h);
    };
    dec_word(w4.x, sc0, dst);
    dec_word(w4.y, sc0, dst + 8);
    dec_word(w4.z, sc1, dst + 16);
    dec_word(w4.w, sc1, dst + 24);
}

__device__ __forceinline__ void decode_nvfp4_k32_to_smem_x256inv_swiz(uint4* row_u4, int load_col,
                                                                      int row_key, uint4 w4,
                                                                      std::uint16_t sc16) noexcept {
    const half2 sc01 = v100_fp8_u16_to_half2_x64(sc16);
    const half2 sc0  = __low2half2(sc01);
    const half2 sc1  = __high2half2(sc01);
    const int mask   = (load_col & 2) ^ row_key;
    const int base_c = (load_col * 4) ^ (mask & 4);
    const int m01    = mask & 3;
    __align__(16) half2 h[4];
    auto dec_word = [&](unsigned word, half2 sc, int j_idx) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned bits =
                ((word << (12 - 4 * j)) & 0x80008000u) |
                (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
            h[j] = __hmul2(*reinterpret_cast<const half2*>(&bits), sc);
        }
        row_u4[base_c + (j_idx ^ m01)] = *reinterpret_cast<const uint4*>(h);
    };
    dec_word(w4.x, sc0, 0);
    dec_word(w4.y, sc0, 1);
    dec_word(w4.z, sc1, 2);
    dec_word(w4.w, sc1, 3);
}

__device__ __forceinline__ void dot_pair_f32_from_bf16_k32_perm(
    uint4 gw, std::uint16_t gs16, uint4 uw, std::uint16_t us16, const uint4* sx, float& gout,
    float& uout) noexcept {
    const float2 gsc = v100_fp8_u16_to_f32x2_x16384(gs16);
    const float2 usc = v100_fp8_u16_to_f32x2_x16384(us16);
    auto d16 = [&](unsigned gw0, unsigned gw1, unsigned uw0, unsigned uw1, uint4 xa, uint4 xb,
                   float& g, float& u) {
        const unsigned* ha = reinterpret_cast<const unsigned*>(&xa);
        const unsigned* hb = reinterpret_cast<const unsigned*>(&xb);
        float gs0 = 0.0f, gs1 = 0.0f, us0 = 0.0f, us1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ax    = __uint_as_float(ha[j] << 16);
            const float ay    = __uint_as_float(ha[j] & 0xffff0000u);
            const unsigned gb = ((gw0 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (gw0 << (9 - 4 * j)) & 0x0e000e00u
                                       : (gw0 >> 3) & 0x0e000e00u);
            const unsigned ub = ((uw0 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (uw0 << (9 - 4 * j)) & 0x0e000e00u
                                       : (uw0 >> 3) & 0x0e000e00u);
            const float2 gf   = __half22float2(*reinterpret_cast<const half2*>(&gb));
            const float2 uf   = __half22float2(*reinterpret_cast<const half2*>(&ub));
            gs0               = fmaf(ax, gf.x, gs0);
            gs1               = fmaf(ay, gf.y, gs1);
            us0               = fmaf(ax, uf.x, us0);
            us1               = fmaf(ay, uf.y, us1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float ax    = __uint_as_float(hb[j] << 16);
            const float ay    = __uint_as_float(hb[j] & 0xffff0000u);
            const unsigned gb = ((gw1 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (gw1 << (9 - 4 * j)) & 0x0e000e00u
                                       : (gw1 >> 3) & 0x0e000e00u);
            const unsigned ub = ((uw1 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (uw1 << (9 - 4 * j)) & 0x0e000e00u
                                       : (uw1 >> 3) & 0x0e000e00u);
            const float2 gf   = __half22float2(*reinterpret_cast<const half2*>(&gb));
            const float2 uf   = __half22float2(*reinterpret_cast<const half2*>(&ub));
            gs0               = fmaf(ax, gf.x, gs0);
            gs1               = fmaf(ay, gf.y, gs1);
            us0               = fmaf(ax, uf.x, us0);
            us1               = fmaf(ay, uf.y, us1);
        }
        g = gs0 + gs1;
        u = us0 + us1;
    };
    float g0, u0, g1, u1;
    d16(gw.x, gw.y, uw.x, uw.y, sx[0], sx[1], g0, u0);
    d16(gw.z, gw.w, uw.z, uw.w, sx[2], sx[3], g1, u1);
    gout = fmaf(g0, gsc.x, g1 * gsc.y);
    uout = fmaf(u0, usc.x, u1 * usc.y);
}

__device__ __forceinline__ void dot_pair_f32_from_fp16_k32_perm(
    uint4 gw, std::uint16_t gs16, uint4 uw, std::uint16_t us16, const uint4* sx, float& gout,
    float& uout) noexcept {
    const float2 gsc = v100_fp8_u16_to_f32x2_x16384(gs16);
    const float2 usc = v100_fp8_u16_to_f32x2_x16384(us16);
    auto d16 = [&](unsigned gw0, unsigned gw1, unsigned uw0, unsigned uw1, uint4 xa, uint4 xb,
                   float& g, float& u) {
        const half2* ha = reinterpret_cast<const half2*>(&xa);
        const half2* hb = reinterpret_cast<const half2*>(&xb);
        float gs0 = 0.0f, gs1 = 0.0f, us0 = 0.0f, us1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af   = __half22float2(ha[j]);
            const unsigned gb = ((gw0 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (gw0 << (9 - 4 * j)) & 0x0e000e00u
                                       : (gw0 >> 3) & 0x0e000e00u);
            const unsigned ub = ((uw0 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (uw0 << (9 - 4 * j)) & 0x0e000e00u
                                       : (uw0 >> 3) & 0x0e000e00u);
            const float2 gf   = __half22float2(*reinterpret_cast<const half2*>(&gb));
            const float2 uf   = __half22float2(*reinterpret_cast<const half2*>(&ub));
            gs0               = fmaf(af.x, gf.x, gs0);
            gs1               = fmaf(af.y, gf.y, gs1);
            us0               = fmaf(af.x, uf.x, us0);
            us1               = fmaf(af.y, uf.y, us1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af   = __half22float2(hb[j]);
            const unsigned gb = ((gw1 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (gw1 << (9 - 4 * j)) & 0x0e000e00u
                                       : (gw1 >> 3) & 0x0e000e00u);
            const unsigned ub = ((uw1 << (12 - 4 * j)) & 0x80008000u) |
                                (j < 3 ? (uw1 << (9 - 4 * j)) & 0x0e000e00u
                                       : (uw1 >> 3) & 0x0e000e00u);
            const float2 gf   = __half22float2(*reinterpret_cast<const half2*>(&gb));
            const float2 uf   = __half22float2(*reinterpret_cast<const half2*>(&ub));
            gs0               = fmaf(af.x, gf.x, gs0);
            gs1               = fmaf(af.y, gf.y, gs1);
            us0               = fmaf(af.x, uf.x, us0);
            us1               = fmaf(af.y, uf.y, us1);
        }
        g = gs0 + gs1;
        u = us0 + us1;
    };
    float g0, u0, g1, u1;
    d16(gw.x, gw.y, uw.x, uw.y, sx[0], sx[1], g0, u0);
    d16(gw.z, gw.w, uw.z, uw.w, sx[2], sx[3], g1, u1);
    gout = fmaf(g0, gsc.x, g1 * gsc.y);
    uout = fmaf(u0, usc.x, u1 * usc.y);
}

__device__ __forceinline__ float dot_f32_from_fp16_k16_perm(unsigned w0, unsigned w1, uint4 xa,
                                                            uint4 xb) noexcept {
    const half2* ha = reinterpret_cast<const half2*>(&xa);
    const half2* hb = reinterpret_cast<const half2*>(&xb);
    float s0        = 0.0f;
    float s1        = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bw =
            ((w0 << (12 - 4 * j)) & 0x80008000u) |
            (j < 3 ? (w0 << (9 - 4 * j)) & 0x0e000e00u : (w0 >> 3) & 0x0e000e00u);
        const float2 af = __half22float2(ha[j]);
        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&bw));
        s0              = fmaf(af.x, wf.x, s0);
        s1              = fmaf(af.y, wf.y, s1);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bw =
            ((w1 << (12 - 4 * j)) & 0x80008000u) |
            (j < 3 ? (w1 << (9 - 4 * j)) & 0x0e000e00u : (w1 >> 3) & 0x0e000e00u);
        const float2 af = __half22float2(hb[j]);
        const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&bw));
        s0              = fmaf(af.x, wf.x, s0);
        s1              = fmaf(af.y, wf.y, s1);
    }
    return s0 + s1;
}

__device__ __forceinline__ float dot_f32_from_fp16_k32_perm(uint4 w, std::uint16_t sc16,
                                                            uint4 xa0, uint4 xa1, uint4 xb0,
                                                            uint4 xb1) noexcept {
    const float2 sc = v100_fp8_u16_to_f32x2_x16384(sc16);
    return fmaf(dot_f32_from_fp16_k16_perm(w.x, w.y, xa0, xa1), sc.x,
                dot_f32_from_fp16_k16_perm(w.z, w.w, xb0, xb1) * sc.y);
}

__device__ __forceinline__ void mma_nvfp4_word_x256inv(float (&acc)[8], unsigned word, half2 sc,
                                                       uint4 av) noexcept {
    const unsigned b0 = ((word << 12) & 0x80008000u) | ((word << 9) & 0x0e000e00u);
    const unsigned b1 = ((word << 8) & 0x80008000u) | ((word << 5) & 0x0e000e00u);
    const unsigned b2 = ((word << 4) & 0x80008000u) | ((word << 1) & 0x0e000e00u);
    const unsigned b3 = (word & 0x80008000u) | ((word >> 3) & 0x0e000e00u);
    const half2 h0    = __hmul2(*reinterpret_cast<const half2*>(&b0), sc);
    const half2 h1    = __hmul2(*reinterpret_cast<const half2*>(&b1), sc);
    const half2 h2    = __hmul2(*reinterpret_cast<const half2*>(&b2), sc);
    const half2 h3    = __hmul2(*reinterpret_cast<const half2*>(&b3), sc);
    volta_qpn_mma(acc, av.x, av.y, *reinterpret_cast<const unsigned*>(&h0),
                  *reinterpret_cast<const unsigned*>(&h1));
    volta_qpn_mma(acc, av.z, av.w, *reinterpret_cast<const unsigned*>(&h2),
                  *reinterpret_cast<const unsigned*>(&h3));
}

__device__ __forceinline__ float inverse_pow2_x256(float scale) noexcept {
    const unsigned bits = __float_as_uint(scale);
    return __uint_as_float((262u << 23) - bits);
}

__device__ __forceinline__ void decode_nvfp4_k32_to_smem(half* dst, uint4 w4,
                                                         std::uint16_t sc16) noexcept {
    const half2 sc0 = v100_fp8_pair_to_half2(sc16 & 255u, sc16 & 255u);
    const half2 sc1 = v100_fp8_pair_to_half2((sc16 >> 8) & 255u, (sc16 >> 8) & 255u);
    __align__(16) half2 h[4];
    v100_nvfp4_word_to_half2x4(w4.x, sc0, h);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    v100_nvfp4_word_to_half2x4(w4.y, sc0, h);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h);
    v100_nvfp4_word_to_half2x4(w4.z, sc1, h);
    *reinterpret_cast<uint4*>(dst + 16) = *reinterpret_cast<const uint4*>(h);
    v100_nvfp4_word_to_half2x4(w4.w, sc1, h);
    *reinterpret_cast<uint4*>(dst + 24) = *reinterpret_cast<const uint4*>(h);
}

// Product range flags for exact power-of-2 prescaled FP16 intermediate emission.
constexpr float kProdScale             = 8.0f;
constexpr float kProdInvScale          = 0.125f;
constexpr unsigned kProdMaxFallback    = 0x45800000u; // 4096.0f
constexpr unsigned kProdMinMaxFallback = 0x3d800000u; // 2^-4
constexpr unsigned kProdMinSafeSmall   = 0x37000000u; // 2^-17
constexpr unsigned kProdFlagNormal     = 1u;
constexpr unsigned kProdFlagMidSmall   = 2u;
constexpr unsigned kProdFlagTiny       = 4u;
constexpr unsigned kProdFlagHard       = 8u;

__device__ __forceinline__ bool prod_flags_need_fallback(unsigned flags, float coeff, float mscale,
                                                         bool is_mul) noexcept {
    if (__builtin_expect((flags & kProdFlagHard) != 0u, false)) { return true; }
    if (__builtin_expect((flags & kProdFlagNormal) == 0u &&
                             (flags & (kProdFlagMidSmall | kProdFlagTiny)) != 0u,
                         false)) {
        return true;
    }
    if (__builtin_expect((flags & kProdFlagTiny) != 0u, false)) {
        const float ac = fabsf(coeff);
        const float am = fabsf(mscale);
        if (!isfinite(ac) || !isfinite(am)) { return true; }
        if (is_mul ? (ac * am > 0.25f) : (ac > 0.25f * am)) { return true; }
    }
    return false;
}

__device__ __forceinline__ unsigned prod_elem_track(float v, unsigned flags) noexcept {
    const unsigned u = __float_as_uint(v) & 0x7fffffffu;
    if (u == 0u) { return flags; }
    if (u >= kProdMaxFallback) { return flags | kProdFlagHard; }
    if (u >= kProdMinMaxFallback) { return flags | kProdFlagNormal; }
    if (u >= kProdMinSafeSmall) { return flags | kProdFlagMidSmall; }
    return flags | kProdFlagTiny;
}

__device__ __forceinline__ void store_prod_fp16_k8_and_max(
    std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max, int packed, int r0,
    int intermediate, float4 o0, float4 o1, int lane) noexcept {
    __align__(16) half2 h[4]{
        __floats2half2_rn(o0.x * kProdScale, o1.x * kProdScale),
        __floats2half2_rn(o0.y * kProdScale, o1.y * kProdScale),
        __floats2half2_rn(o0.z * kProdScale, o1.z * kProdScale),
        __floats2half2_rn(o0.w * kProdScale, o1.w * kProdScale)};
    *reinterpret_cast<uint4*>(product_fp16 + static_cast<std::int64_t>(packed) * intermediate +
                              r0) = *reinterpret_cast<const uint4*>(h);
    unsigned flags = 0u;
    flags          = prod_elem_track(o0.x, flags);
    flags          = prod_elem_track(o0.y, flags);
    flags          = prod_elem_track(o0.z, flags);
    flags          = prod_elem_track(o0.w, flags);
    flags          = prod_elem_track(o1.x, flags);
    flags          = prod_elem_track(o1.y, flags);
    flags          = prod_elem_track(o1.z, flags);
    flags          = prod_elem_track(o1.w, flags);
    const unsigned gmask = 0xffu << (lane & 24);
    flags |= __shfl_down_sync(gmask, flags, 4, 8);
    flags |= __shfl_down_sync(gmask, flags, 2, 8);
    flags |= __shfl_down_sync(gmask, flags, 1, 8);
    if ((lane & 7) == 0 && flags != 0u) { atomicOr(prod_max + packed, flags); }
}

template <bool SingleToken, int RowsPerWarp>
__global__ __launch_bounds__(256, 4) void vector_gate_small_t_h2048_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_up_bank,
    const std::int32_t* __restrict__ ids, int tokens, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, MoeActivationSpec act_spec, bool is_mul,
    float* __restrict__ activation) {
    constexpr int H           = 2048;
    constexpr int I           = 512;
    constexpr int K           = 8;
    constexpr int kRowsPerCta = 8 * RowsPerWarp;
    constexpr int kCtasPer128 = 128 / kRowsPerCta;
    constexpr int x_vectors   = H / 8;

    observe_route_tokens(ids, SingleToken ? 1 : tokens, K, validity, hit_counter);
    const int tok = SingleToken ? 0 : static_cast<int>(blockIdx.z);
    if (!validity.is_valid(tok, SingleToken ? 1 : tokens)) { return; }

    const int route  = static_cast<int>(blockIdx.y);
    const int assign = SingleToken ? route : (tok * K + route);
    const int expert = ids[assign];
    if (!subset.valid_route(expert)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + expert, 1U);
    }
    if (!subset.selects_valid(expert, tok)) { return; }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int blk128 = static_cast<int>(blockIdx.x) / kCtasPer128;
    const int sub    = (static_cast<int>(blockIdx.x) % kCtasPer128) * (2 * RowsPerWarp);
    auto row_of      = [&](int ri) {
        return blk128 * 128 + (sub + ri * 2 + (warp >> 2)) + (warp & 3) * 32;
    };

    const auto mat = resolve_expert_matrix(gate_up_bank, expert);
    if (!mat.valid) {
        if (lane == 0) {
#pragma unroll
            for (int ri = 0; ri < RowsPerWarp; ++ri) {
                activation[assign * I + row_of(ri)] = 0.0f;
            }
        }
        return;
    }

    const int r0            = row_of(0);
    const auto* g_code0     = mat.codes + static_cast<std::int64_t>(r0) * (H / 2) + lane * 16;
    const auto* u_code0     = g_code0 + static_cast<std::int64_t>(I) * (H / 2);
    const auto* g_sc0       = mat.scales + common::nvfp4_scale_byte_offset(r0, lane * 2, H);
    const auto* u_sc0       = mat.scales + common::nvfp4_scale_byte_offset(r0 + I, lane * 2, H);
    uint4 gw_c              = __ldcs(reinterpret_cast<const uint4*>(g_code0));
    std::uint16_t gs_c      = __ldg(reinterpret_cast<const std::uint16_t*>(g_sc0));
    uint4 uw_c              = __ldcs(reinterpret_cast<const uint4*>(u_code0));
    std::uint16_t us_c      = __ldg(reinterpret_cast<const std::uint16_t*>(u_sc0));

    __shared__ uint4 s_x[x_vectors];
    bool elem_fb = false;
    {
        const uint4 raw_x = __ldg(
            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * H) + tid);
        const unsigned ws[4]{raw_x.x, raw_x.y, raw_x.z, raw_x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = ws[j] & 0x7fffu;
            const unsigned hi = (ws[j] >> 16) & 0x7fffu;
            elem_fb |= (lo >= 0x6f80u) || (lo > 0u && lo < 0x0b00u);
            elem_fb |= (hi >= 0x6f80u) || (hi > 0u && hi < 0x0b00u);
        }
        s_x[tid] = make_uint4((ws[0] & 0xffffu) | ((ws[2] & 0xffffu) << 16),
                              (ws[0] >> 16) | (ws[2] & 0xffff0000u),
                              (ws[1] & 0xffffu) | ((ws[3] & 0xffffu) << 16),
                              (ws[1] >> 16) | (ws[3] & 0xffff0000u));
    }
    float hoisted_f = 0.0f;
    const bool use_hoisted =
        try_hoist_gu_scale(1.0f, mat.matrix_scale, is_mul, hoisted_f);
    const bool any_fb = (__syncthreads_or(elem_fb ? 1 : 0) != 0) || !use_hoisted;

    if (__builtin_expect(!any_fb, true)) {
        const int g2_1 = 32 + lane;

#pragma unroll 1
        for (int ri = 0; ri < RowsPerWarp; ++ri) {
            constexpr int kRowCodeStep  = 2 * (H / 2);
            constexpr int kRowScaleStep = static_cast<int>(
                common::nvfp4_scale_byte_offset(2, 0, H) - common::nvfp4_scale_byte_offset(0, 0, H));
            constexpr int kHalfCodeOff  = 32 * 16;
            constexpr int kHalfScaleOff = static_cast<int>(
                common::nvfp4_scale_byte_offset(0, 64, H) - common::nvfp4_scale_byte_offset(0, 0, H));
            const uint4 gw_n            = __ldcs(reinterpret_cast<const uint4*>(
                g_code0 + ri * kRowCodeStep + kHalfCodeOff));
            const std::uint16_t gs_n    = __ldg(reinterpret_cast<const std::uint16_t*>(
                g_sc0 + ri * kRowScaleStep + kHalfScaleOff));
            const uint4 uw_n            = __ldcs(reinterpret_cast<const uint4*>(
                u_code0 + ri * kRowCodeStep + kHalfCodeOff));
            const std::uint16_t us_n    = __ldg(reinterpret_cast<const std::uint16_t*>(
                u_sc0 + ri * kRowScaleStep + kHalfScaleOff));

            float gate, up;
            dot_pair_f32_from_bf16_k32_perm(gw_c, gs_c, uw_c, us_c, &s_x[lane * 4], gate, up);
            if constexpr (RowsPerWarp > 1) {
                if (ri + 1 < RowsPerWarp) {
                    gw_c = __ldcs(reinterpret_cast<const uint4*>(
                        g_code0 + (ri + 1) * kRowCodeStep));
                    gs_c = __ldg(reinterpret_cast<const std::uint16_t*>(
                        g_sc0 + (ri + 1) * kRowScaleStep));
                    uw_c = __ldcs(reinterpret_cast<const uint4*>(
                        u_code0 + (ri + 1) * kRowCodeStep));
                    us_c = __ldg(reinterpret_cast<const std::uint16_t*>(
                        u_sc0 + (ri + 1) * kRowScaleStep));
                }
            }
            float g1, u1;
            dot_pair_f32_from_bf16_k32_perm(gw_n, gs_n, uw_n, us_n, &s_x[g2_1 * 4], g1, u1);
            gate = common::warp_reduce_sum(gate + g1);
            up   = common::warp_reduce_sum(up + u1);
            if (lane == 0) {
                float gs = gate * hoisted_f;
                float us = up * hoisted_f;
                if (__builtin_expect(!is_normal_f32(gs) && gate != 0.0f, false)) {
                    gs = __int_as_float(0x7f800000);
                }
                if (__builtin_expect(!is_normal_f32(us) && up != 0.0f, false)) {
                    us = __int_as_float(0x7f800000);
                }
                activation[assign * I + r0 + ri * 2] = eval_moe_activation(act_spec, gs, us);
            }
        }
    } else {
        const uint4* x_vec =
            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * H);
#pragma unroll 1
        for (int ri = 0; ri < RowsPerWarp; ++ri) {
            const int row     = row_of(ri);
            const auto* g_row = mat.codes + static_cast<std::int64_t>(row) * (H / 2);
            const auto* u_row = mat.codes + static_cast<std::int64_t>(row + I) * (H / 2);
            float gate = 0.0f, up = 0.0f;
#pragma unroll 1
            for (int g = lane; g < 128; g += 32) {
                const uint4 a0 = __ldg(x_vec + g * 2 + 0);
                const uint4 a1 = __ldg(x_vec + g * 2 + 1);
                const uint2 gw = __ldcs(reinterpret_cast<const uint2*>(g_row + g * 8));
                const std::uint8_t gs = __ldg(reinterpret_cast<const std::uint8_t*>(
                    mat.scales + common::nvfp4_scale_byte_offset(row, g, H)));
                const uint2 uw = __ldcs(reinterpret_cast<const uint2*>(u_row + g * 8));
                const std::uint8_t us = __ldg(reinterpret_cast<const std::uint8_t*>(
                    mat.scales + common::nvfp4_scale_byte_offset(row + I, g, H)));
                gate = dot_bf16_k16_perm(gate, gw.x, gw.y, gs, a0, a1);
                up   = dot_bf16_k16_perm(up, uw.x, uw.y, us, a0, a1);
            }
            gate = common::warp_reduce_sum(gate);
            up   = common::warp_reduce_sum(up);
            if (lane == 0) {
                gate = scale_gu_val(gate, 1.0f, mat.matrix_scale, is_mul);
                up   = scale_gu_val(up, 1.0f, mat.matrix_scale, is_mul);
                activation[assign * I + row] = eval_moe_activation(act_spec, gate, up);
            }
        }
    }
}

template <bool SingleToken, int Steps>
__global__ __launch_bounds__(256, 3) void vector_down_small_t_i512_k8_kernel(
    const float* __restrict__ activation, ExpertMatrixDeviceView down_bank,
    const std::int32_t* __restrict__ ids, const float* __restrict__ coefficients, int tokens,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, bool is_mul) {
    constexpr int H     = 2048;
    constexpr int I     = 512;
    constexpr int K     = 8;
    constexpr int kRows = 8 * Steps;

    const int tok          = SingleToken ? 0 : static_cast<int>(blockIdx.y);
    const int ctas_per_128 = 128 / kRows;
    const int blk128       = static_cast<int>(blockIdx.x) / ctas_per_128;
    const int sub          = static_cast<int>(blockIdx.x) % ctas_per_128;
    const int base_r0      = sub * (kRows / 4);
    auto row_of            = [&](int st, int h, int q) {
        return blk128 * 128 + (base_r0 + st * 2 + h) + q * 32;
    };

    if (!validity.is_valid(tok, SingleToken ? 1 : tokens)) {
        const int idx = static_cast<int>(threadIdx.x);
        if (idx < kRows) {
            const int row = row_of(idx >> 3, (idx >> 2) & 1, idx & 3);
            const std::int64_t out_idx = static_cast<std::int64_t>(tok) * H + row;
            store_inactive(out_idx, residual, out, out_dtype, epilogue);
        }
        return;
    }

    __shared__ float values[K][kRows];
    const int route          = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int hw             = lane >> 4;
    const int lane16         = lane & 15;
    const unsigned half_mask = hw ? 0xffff0000u : 0x0000ffffu;
    const int assign         = SingleToken ? route : (tok * K + route);

    const int expert = ids[assign];
    if (subset.selects(expert, tok)) {
        const auto mat = resolve_expert_matrix(down_bank, expert);
        if (mat.valid) {
            const float* xp = activation + assign * I + lane16 * 32;
            const float4 f0 = __ldg(reinterpret_cast<const float4*>(xp));
            const float4 f1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            const float4 f2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
            const float4 f3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(xp + 16));
            const float4 f5 = __ldg(reinterpret_cast<const float4*>(xp + 20));
            const float4 f6 = __ldg(reinterpret_cast<const float4*>(xp + 24));
            const float4 f7 = __ldg(reinterpret_cast<const float4*>(xp + 28));

            const int r0_base      = row_of(0, hw, 0);
            const auto* code_base  = mat.codes + static_cast<std::int64_t>(r0_base) * (I / 2) +
                                     lane16 * 16;
            const auto* scale_base = mat.scales +
                                     common::nvfp4_scale_byte_offset(r0_base, lane16 * 2, I);

            auto amax4 = [](float4 v) {
                return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            };
            const float m = fmaxf(fmaxf(fmaxf(amax4(f0), amax4(f1)), fmaxf(amax4(f2), amax4(f3))),
                                  fmaxf(fmaxf(amax4(f4), amax4(f5)), fmaxf(amax4(f6), amax4(f7))));
            const int exp_m =
                (m > 0.0f) ? (static_cast<int>((__float_as_uint(m) >> 23) & 0xffu) - 127) : 0;
            const bool lane_fb = !isfinite(m) || (m > 0.0f && (exp_m < -110 || exp_m > 110));
            const float coeff  = coefficients[assign];
            float hoisted_f    = 0.0f;
            const bool use_hoisted =
                try_hoist_dn_scale(1.0f, coeff, mat.matrix_scale, is_mul, hoisted_f);
            const bool fast_ok =
                (__ballot_sync(half_mask, lane_fb ? 1 : 0) == 0u) && use_hoisted;

            if (__builtin_expect(fast_ok, true)) {
                const std::byte* code_ptr  = code_base;
                const std::byte* scale_ptr = scale_base;
                uint4 wc0 = __ldcs(reinterpret_cast<const uint4*>(code_ptr));
                std::uint16_t sc0 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr));
                uint4 wc1 = __ldcs(reinterpret_cast<const uint4*>(code_ptr + 32 * (I / 2)));
                std::uint16_t sc1 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 4));

                const int sh      = (m > 0.0f) ? (13 - exp_m) : 0;
                const float sc_a  = __uint_as_float(static_cast<unsigned>(sh + 127) << 23);
                const float inv_a = __uint_as_float(static_cast<unsigned>(127 - sh) << 23);
                auto pack_perm    = [&](float4 lo, float4 hi) {
                    __align__(16) half2 h[4]{
                        __floats2half2_rn(lo.x * sc_a, hi.x * sc_a),
                        __floats2half2_rn(lo.y * sc_a, hi.y * sc_a),
                        __floats2half2_rn(lo.z * sc_a, hi.z * sc_a),
                        __floats2half2_rn(lo.w * sc_a, hi.w * sc_a)};
                    return *reinterpret_cast<const uint4*>(h);
                };
                const uint4 a0 = pack_perm(f0, f1);
                const uint4 a1 = pack_perm(f2, f3);
                const uint4 a2 = pack_perm(f4, f5);
                const uint4 a3 = pack_perm(f6, f7);

#pragma unroll 1
                for (int st = 0; st < Steps; ++st) {
                    const uint4 w2 =
                        __ldcs(reinterpret_cast<const uint4*>(code_ptr + 64 * (I / 2)));
                    const std::uint16_t s2 =
                        __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 8));
                    const uint4 w3 =
                        __ldcs(reinterpret_cast<const uint4*>(code_ptr + 96 * (I / 2)));
                    const std::uint16_t s3 =
                        __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 12));

                    float v0 = dot_f32_from_fp16_k32_perm(wc0, sc0, a0, a1, a2, a3) * inv_a;
                    float v1 = dot_f32_from_fp16_k32_perm(wc1, sc1, a0, a1, a2, a3) * inv_a;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        v0 += __shfl_xor_sync(half_mask, v0, off, 16);
                        v1 += __shfl_xor_sync(half_mask, v1, off, 16);
                    }
                    if (lane16 == 0) {
                        values[route][st * 8 + hw * 4 + 0] = v0 * hoisted_f;
                        values[route][st * 8 + hw * 4 + 1] = v1 * hoisted_f;
                    }

                    code_ptr += 2 * (I / 2);
                    scale_ptr += 32;
                    if (st + 1 < Steps) {
                        wc0 = __ldcs(reinterpret_cast<const uint4*>(code_ptr));
                        sc0 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr));
                        wc1 = __ldcs(reinterpret_cast<const uint4*>(code_ptr + 32 * (I / 2)));
                        sc1 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 4));
                    }

                    v0 = dot_f32_from_fp16_k32_perm(w2, s2, a0, a1, a2, a3) * inv_a;
                    v1 = dot_f32_from_fp16_k32_perm(w3, s3, a0, a1, a2, a3) * inv_a;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        v0 += __shfl_xor_sync(half_mask, v0, off, 16);
                        v1 += __shfl_xor_sync(half_mask, v1, off, 16);
                    }
                    if (lane16 == 0) {
                        values[route][st * 8 + hw * 4 + 2] = v0 * hoisted_f;
                        values[route][st * 8 + hw * 4 + 3] = v1 * hoisted_f;
                    }
                }
            } else {
#pragma unroll 1
                for (int r_idx = 0; r_idx < 4 * Steps; ++r_idx) {
                    const int st  = r_idx >> 2;
                    const int q   = r_idx & 3;
                    const int row = row_of(st, hw, q);
                    const uint4 wc = __ldcs(reinterpret_cast<const uint4*>(
                        mat.codes + static_cast<std::int64_t>(row) * (I / 2) + lane16 * 16));
                    const std::uint16_t sc = __ldg(reinterpret_cast<const std::uint16_t*>(
                        mat.scales + common::nvfp4_scale_byte_offset(row, lane16 * 2, I)));
                    float v = 0.0f;
                    {
                        const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp)),
                                            __ldg(reinterpret_cast<const float4*>(xp + 4)),
                                            __ldg(reinterpret_cast<const float4*>(xp + 8)),
                                            __ldg(reinterpret_cast<const float4*>(xp + 12))};
                        v = dot_fp32_k16_perm(v, make_uint2(wc.x, wc.y), sc & 255u, src);
                    }
                    {
                        const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp + 16)),
                                            __ldg(reinterpret_cast<const float4*>(xp + 20)),
                                            __ldg(reinterpret_cast<const float4*>(xp + 24)),
                                            __ldg(reinterpret_cast<const float4*>(xp + 28))};
                        v = dot_fp32_k16_perm(v, make_uint2(wc.z, wc.w), (sc >> 8) & 255u, src);
                    }
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        v += __shfl_xor_sync(half_mask, v, off, 16);
                    }
                    if (lane16 == 0) {
                        values[route][st * 8 + hw * 4 + q] =
                            scale_dn_val(v, 1.0f, mat.matrix_scale, coeff, is_mul);
                    }
                }
            }
        } else if (lane16 == 0) {
#pragma unroll
            for (int st = 0; st < Steps; ++st) {
#pragma unroll
                for (int q = 0; q < 4; ++q) { values[route][st * 8 + hw * 4 + q] = 0.0f; }
            }
        }
    } else if (lane16 == 0) {
#pragma unroll
        for (int st = 0; st < Steps; ++st) {
#pragma unroll
            for (int q = 0; q < 4; ++q) { values[route][st * 8 + hw * 4 + q] = 0.0f; }
        }
    }
    __syncthreads();

    const int idx = static_cast<int>(threadIdx.x);
    if (idx < kRows) {
        const int row              = row_of(idx >> 3, (idx >> 2) & 1, idx & 3);
        const std::int64_t out_idx = static_cast<std::int64_t>(tok) * H + row;
        float result               = 0.0f;
#pragma unroll
        for (int j = 0; j < K; ++j) { result += values[j][idx]; }
        store_epilogue_elem(out_idx, result, shared_out, shared_coeff, tok, residual, out,
                            out_dtype, epilogue);
    }
}

__global__ __launch_bounds__(256, 4) void prepare_and_group_v100_kernel(
    const __nv_bfloat16* __restrict__ x, const std::int32_t* __restrict__ route_ids,
    const float* __restrict__ route_weights, std::int32_t hidden, std::int32_t tokens,
    std::int32_t experts, std::int32_t top_k, std::int32_t tile_n, DeviceSubset subset,
    DeviceValidity validity, MoeHitCounter hit_counter, GroupedRoutingBuffers buf,
    std::uint16_t* __restrict__ x_fp16, float* __restrict__ x_scale,
    std::uint8_t* __restrict__ x_fallback, unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, float* __restrict__ routed_sum) {
    constexpr int kThreads = 256;
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    __shared__ std::int32_t s_cnt[kThreads];
    __shared__ std::int32_t s_job[kThreads];
    __shared__ std::int32_t s_warp_cnt[8];
    __shared__ std::int32_t s_warp_job[8];
    __shared__ std::int32_t s_warp_act[8];
    __shared__ std::int32_t s_warp_max[8];
    __shared__ std::int32_t s_carry_off;
    __shared__ std::int32_t s_carry_job;
    __shared__ std::int32_t s_active;
    __shared__ std::int32_t s_max_load;

    if (blockIdx.x == 0) {
        extern __shared__ std::int32_t s_dyn[];
        std::int32_t* s_counts  = s_dyn;
        std::int32_t* s_offsets = s_counts + experts;
        std::int32_t* s_ranks   = s_offsets + experts;

        for (int e = tid; e < experts; e += kThreads) { s_counts[e] = 0; }
        if (tid == 0 && experts > kThreads) {
            s_carry_off = 0;
            s_carry_job = 0;
            s_active    = 0;
            s_max_load  = 0;
        }
        __syncthreads();

        observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
        const std::int32_t live  = validity.live_tokens(tokens);
        const std::int32_t total = live * top_k;
        std::uint32_t* hits      = nullptr;
        if (hit_counter.base) {
            const std::uint32_t bank = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
            hits = hit_counter.base + static_cast<std::size_t>(bank) * hit_counter.bank_stride;
        }

        for (int a = tid; a < total; a += kThreads) {
            const std::int32_t t = a / top_k;
            std::int32_t rk      = -1;
            if (validity.column_valid(t)) {
                const std::int32_t e = route_ids[a];
                if (subset.valid_route(e)) {
                    if (hits) { atomicAdd(&hits[e], 1U); }
                    if (subset.selects_valid(e, t)) { rk = atomicAdd(&s_counts[e], 1); }
                }
            }
            s_ranks[a] = rk;
        }
        __syncthreads();

        if (experts <= kThreads) {
            const std::int32_t c = (tid < experts) ? s_counts[tid] : 0;
            const std::int32_t j = (tile_n > 0) ? ((c + tile_n - 1) / tile_n) : 0;

            std::int32_t wc = c;
            std::int32_t wj = j;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, d);
                const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, wj, d);
                if (lane >= d) {
                    wc += pc;
                    wj += pj;
                }
            }
            const int w_active = __popc(__ballot_sync(0xFFFFFFFFU, c > 0));
            std::int32_t w_max = c;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                w_max = max(w_max, __shfl_xor_sync(0xFFFFFFFFU, w_max, d));
            }
            s_cnt[tid] = wc;
            s_job[tid] = wj;
            if (lane == 31) {
                s_warp_cnt[warp] = wc;
                s_warp_job[warp] = wj;
                s_warp_act[warp] = w_active;
                s_warp_max[warp] = w_max;
            }
            __syncthreads();

            if (warp == 0) {
                std::int32_t vc = (lane < 8) ? s_warp_cnt[lane] : 0;
                std::int32_t vj = (lane < 8) ? s_warp_job[lane] : 0;
                std::int32_t va = (lane < 8) ? s_warp_act[lane] : 0;
                std::int32_t vm = (lane < 8) ? s_warp_max[lane] : 0;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, vc, d);
                    const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, vj, d);
                    if (lane >= d) {
                        vc += pc;
                        vj += pj;
                    }
                    va += __shfl_down_sync(0xFFFFFFFFU, va, d, 8);
                    vm = max(vm, __shfl_down_sync(0xFFFFFFFFU, vm, d, 8));
                }
                const std::int32_t tot_c = __shfl_sync(0xFFFFFFFFU, vc, 7);
                const std::int32_t tot_j = __shfl_sync(0xFFFFFFFFU, vj, 7);
                if (lane < 8) {
                    s_warp_cnt[lane] = vc;
                    s_warp_job[lane] = vj;
                }
                if (lane == 0) {
                    buf.counts[experts]  = 0;
                    buf.offsets[experts] = tot_c;
                    buf.meta[0]          = tot_j;
                    buf.meta[1]          = tot_c;
                    buf.meta[2]          = va;
                    buf.meta[3]          = vm;
                }
            }
            __syncthreads();

            const std::int32_t ex_off =
                ((warp > 0) ? s_warp_cnt[warp - 1] : 0) + (s_cnt[tid] - c);
            const std::int32_t ex_job =
                ((warp > 0) ? s_warp_job[warp - 1] : 0) + (s_job[tid] - j);
            if (tid < experts) {
                s_offsets[tid]   = ex_off;
                buf.counts[tid]  = c;
                buf.offsets[tid] = ex_off;
                for (int k = 0; k < j; ++k) {
                    const std::int32_t jb  = ex_job + k;
                    const std::int32_t rem = c - k * tile_n;
                    buf.job_experts[jb]    = tid;
                    buf.job_starts[jb]     = ex_off + k * tile_n;
                    buf.job_counts[jb]     = rem < tile_n ? rem : tile_n;
                }
            }
            __syncthreads();
        } else {
            for (int base = 0; base < experts; base += kThreads) {
                const int e          = base + tid;
                const std::int32_t c = (e < experts) ? s_counts[e] : 0;
                const std::int32_t j = (tile_n > 0) ? ((c + tile_n - 1) / tile_n) : 0;

                std::int32_t wc = c;
                std::int32_t wj = j;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, d);
                    const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, wj, d);
                    if (lane >= d) {
                        wc += pc;
                        wj += pj;
                    }
                }
                s_cnt[tid] = wc;
                s_job[tid] = wj;
                if (lane == 31) {
                    s_warp_cnt[warp] = wc;
                    s_warp_job[warp] = wj;
                }
                __syncthreads();

                if (warp == 0) {
                    std::int32_t vc = (lane < 8) ? s_warp_cnt[lane] : 0;
                    std::int32_t vj = (lane < 8) ? s_warp_job[lane] : 0;
#pragma unroll
                    for (int d = 1; d < 8; d <<= 1) {
                        const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, vc, d);
                        const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, vj, d);
                        if (lane >= d) {
                            vc += pc;
                            vj += pj;
                        }
                    }
                    if (lane < 8) {
                        s_warp_cnt[lane] = vc;
                        s_warp_job[lane] = vj;
                    }
                }
                __syncthreads();

                const std::int32_t warp_c_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
                const std::int32_t warp_j_off = (warp > 0) ? s_warp_job[warp - 1] : 0;
                const std::int32_t ex_off     = s_carry_off + warp_c_off + (s_cnt[tid] - c);
                const std::int32_t ex_job     = s_carry_job + warp_j_off + (s_job[tid] - j);

                if (e < experts) {
                    s_offsets[e]   = ex_off;
                    buf.counts[e]  = c;
                    buf.offsets[e] = ex_off;
                    for (int k = 0; k < j; ++k) {
                        const std::int32_t jb  = ex_job + k;
                        const std::int32_t rem = c - k * tile_n;
                        buf.job_experts[jb]    = e;
                        buf.job_starts[jb]     = ex_off + k * tile_n;
                        buf.job_counts[jb]     = rem < tile_n ? rem : tile_n;
                    }
                }
                const int w_active = __popc(__ballot_sync(0xFFFFFFFFU, c > 0));
                std::int32_t w_max = c;
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    w_max = max(w_max, __shfl_xor_sync(0xFFFFFFFFU, w_max, d));
                }
                if (lane == 0) {
                    if (w_active > 0) { atomicAdd(&s_active, w_active); }
                    if (w_max > 0) { atomicMax(&s_max_load, w_max); }
                }
                __syncthreads();

                if (tid == 0) {
                    s_carry_off += s_warp_cnt[7];
                    s_carry_job += s_warp_job[7];
                }
                __syncthreads();
            }

            if (tid == 0) {
                buf.counts[experts]  = 0;
                buf.offsets[experts] = s_carry_off;
                buf.meta[0]          = s_carry_job;
                buf.meta[1]          = s_carry_off;
                buf.meta[2]          = s_active;
                buf.meta[3]          = s_max_load;
            }
        }

        for (int a = tid; a < total; a += kThreads) {
            const std::int32_t rk = s_ranks[a];
            if (rk >= 0) {
                const std::int32_t e    = route_ids[a];
                const std::int32_t pos  = s_offsets[e] + (s_counts[e] == live ? a / top_k : rk);
                buf.sorted_assign[pos]  = a;
                buf.sorted_tokens[pos]  = a / top_k;
                buf.sorted_weights[pos] = route_weights[a];
                if (buf.assign_to_packed) { buf.assign_to_packed[a] = pos; }
            } else if (buf.assign_to_packed) {
                buf.assign_to_packed[a] = -1;
            }
        }
        if (buf.assign_to_packed) {
            const int full_a = tokens * top_k;
            for (int a = total + tid; a < full_a; a += kThreads) { buf.assign_to_packed[a] = -1; }
        }
        return;
    }

    const int tok         = static_cast<int>(blockIdx.x) - 1;
    const int assignments = tokens * top_k;
    if (tok == 0 && tid == 0 && any_fb != nullptr) { *any_fb = 0u; }
    if (prod_max != nullptr) {
        const int gid    = tok * kThreads + tid;
        const int stride = tokens * kThreads;
        for (int a = gid; a < assignments; a += stride) { prod_max[a] = 0u; }
    }
    if (routed_sum != nullptr) {
        auto* r4        = reinterpret_cast<float4*>(routed_sum + static_cast<std::int64_t>(tok) * hidden);
        const int vec4s = hidden >> 2;
        for (int v = tid; v < vec4s; v += kThreads) {
            r4[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    if (!validity.is_valid(tok, tokens)) {
        if (tid == 0) {
            x_scale[tok]    = 1.0f;
            x_fallback[tok] = 0u;
        }
        return;
    }

    const auto* row = x + static_cast<std::int64_t>(tok) * hidden;
    const int vecs  = hidden >> 3;
    if (vecs == kThreads) {
        const uint4 pv   = __ldg(reinterpret_cast<const uint4*>(row) + tid);
        unsigned largest = 0u;
        unsigned dummy   = 0x7fffu;
        update_bf16_extrema_u4(pv, largest, dummy);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, d));
        }
        if (lane == 0) { s_warp_cnt[warp] = static_cast<std::int32_t>(largest); }
        __syncthreads();
        largest =
            max(max(max(static_cast<unsigned>(s_warp_cnt[0]), static_cast<unsigned>(s_warp_cnt[1])),
                    max(static_cast<unsigned>(s_warp_cnt[2]), static_cast<unsigned>(s_warp_cnt[3]))),
                max(max(static_cast<unsigned>(s_warp_cnt[4]), static_cast<unsigned>(s_warp_cnt[5])),
                    max(static_cast<unsigned>(s_warp_cnt[6]), static_cast<unsigned>(s_warp_cnt[7]))));

        int shift   = 0;
        unsigned fb = 0u;
        compute_exact_bf16_row_shift(largest, 0x7fffu, shift, fb);
        const float scale = (fb != 0u || largest == 0u)
                                ? 1.0f
                                : __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        if (tid == 0) {
            x_scale[tok]    = scale;
            x_fallback[tok] = static_cast<std::uint8_t>(fb);
        }
        if (fb != 0u) { return; }

        auto* dst = reinterpret_cast<uint4*>(x_fp16 + static_cast<std::int64_t>(tok) * hidden);
        if (largest == 0u) {
            dst[tid] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const auto* bf = reinterpret_cast<const __nv_bfloat16*>(&pv);
        __align__(16) half2 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = __floats2half2_rn(__bfloat162float(bf[j]) * scale,
                                     __bfloat162float(bf[j + 4]) * scale);
        }
        dst[tid] = *reinterpret_cast<const uint4*>(o);
        return;
    }

    unsigned largest = 0u;
    for (int v = tid; v < vecs; v += kThreads) {
        const uint4 pv = __ldg(reinterpret_cast<const uint4*>(row) + v);
        unsigned dummy = 0x7fffu;
        update_bf16_extrema_u4(pv, largest, dummy);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, d));
    }
    if (lane == 0) { s_warp_cnt[warp] = static_cast<std::int32_t>(largest); }
    __syncthreads();
    largest = max(max(max(static_cast<unsigned>(s_warp_cnt[0]), static_cast<unsigned>(s_warp_cnt[1])),
                      max(static_cast<unsigned>(s_warp_cnt[2]), static_cast<unsigned>(s_warp_cnt[3]))),
                  max(max(static_cast<unsigned>(s_warp_cnt[4]), static_cast<unsigned>(s_warp_cnt[5])),
                      max(static_cast<unsigned>(s_warp_cnt[6]), static_cast<unsigned>(s_warp_cnt[7]))));

    int shift   = 0;
    unsigned fb = 0u;
    compute_exact_bf16_row_shift(largest, 0x7fffu, shift, fb);
    const float scale = (fb != 0u || largest == 0u)
                            ? 1.0f
                            : __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    if (tid == 0) {
        x_scale[tok]    = scale;
        x_fallback[tok] = static_cast<std::uint8_t>(fb);
    }
    if (fb != 0u) { return; }

    auto* dst = reinterpret_cast<uint4*>(x_fp16 + static_cast<std::int64_t>(tok) * hidden);
    if (largest == 0u) {
        for (int v = tid; v < vecs; v += kThreads) { dst[v] = make_uint4(0u, 0u, 0u, 0u); }
        return;
    }
    for (int v = tid; v < vecs; v += kThreads) {
        const uint4 pv = __ldg(reinterpret_cast<const uint4*>(row) + v);
        const auto* bf = reinterpret_cast<const __nv_bfloat16*>(&pv);
        __align__(16) half2 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = __floats2half2_rn(__bfloat162float(bf[j]) * scale,
                                     __bfloat162float(bf[j + 4]) * scale);
        }
        dst[v] = *reinterpret_cast<const uint4*>(o);
    }
}

__global__ __launch_bounds__(128) void prepare_bf16_to_fp16_k8_kernel(
    const __nv_bfloat16* __restrict__ x, int hidden, int tokens, DeviceValidity validity,
    std::uint16_t* __restrict__ x_fp16, float* __restrict__ x_scale,
    std::uint8_t* __restrict__ x_fallback, unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, int assignments) {
    const int tok  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tok == 0 && tid == 0 && any_fb != nullptr) { *any_fb = 0u; }
    if (prod_max != nullptr) {
        const int gid    = tok * 128 + tid;
        const int stride = static_cast<int>(gridDim.x) * 128;
        for (int a = gid; a < assignments; a += stride) { prod_max[a] = 0u; }
    }

    if (tok >= tokens) { return; }
    if (!validity.is_valid(tok, tokens)) {
        if (tid == 0) {
            x_scale[tok]    = 1.0f;
            x_fallback[tok] = 0u;
        }
        return;
    }

    const auto* row = x + static_cast<std::int64_t>(tok) * hidden;
    const int vecs  = hidden >> 3; // H % 128 == 0 -> multiple of 16
    unsigned largest = 0u;
    for (int v = tid; v < vecs; v += 128) {
        const uint4 pv   = __ldg(reinterpret_cast<const uint4*>(row) + v);
        unsigned dummy   = 0x7fffu;
        update_bf16_extrema_u4(pv, largest, dummy);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_xor_sync(0xffffffffu, largest, d));
    }
    __shared__ unsigned s_max[4];
    if (lane == 0) { s_max[warp] = largest; }
    __syncthreads();
    largest = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));

    int shift   = 0;
    unsigned fb = 0u;
    compute_exact_bf16_row_shift(largest, 0x7fffu, shift, fb);
    const float scale = (fb != 0u || largest == 0u)
                            ? 1.0f
                            : __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
    if (tid == 0) {
        x_scale[tok]    = scale;
        x_fallback[tok] = static_cast<std::uint8_t>(fb);
    }
    if (fb != 0u) { return; }

    auto* dst = reinterpret_cast<uint4*>(x_fp16 + static_cast<std::int64_t>(tok) * hidden);
    if (largest == 0u) {
        for (int v = tid; v < vecs; v += 128) { dst[v] = make_uint4(0u, 0u, 0u, 0u); }
        return;
    }
    for (int v = tid; v < vecs; v += 128) {
        const uint4 pv  = __ldg(reinterpret_cast<const uint4*>(row) + v);
        const auto* bf  = reinterpret_cast<const __nv_bfloat16*>(&pv);
        __align__(16) half2 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = __floats2half2_rn(__bfloat162float(bf[j]) * scale,
                                     __bfloat162float(bf[j + 4]) * scale);
        }
        dst[v] = *reinterpret_cast<const uint4*>(o);
    }
}

__global__ __launch_bounds__(128, 4) void grouped_gate_up_decode_v100(
    const std::uint16_t* __restrict__ x_fp16, const float* __restrict__ x_scale,
    const std::uint8_t* __restrict__ x_fallback, ExpertMatrixDeviceView bank,
    GroupedRoutingBuffers grp, MoeActivationSpec act_spec, bool is_mul, int hidden,
    int intermediate, std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max) {
    constexpr int TileCols = 8;
    constexpr int kBM      = 64;
    constexpr int kBK      = 128;
    constexpr int kStride  = kBK + 8; // 136 halves
    const int row_tiles    = intermediate >> 5;
    const int k_tiles      = hidden >> 7;
    const int x_stride     = hidden >> 3;
    const int total_work   = grp.meta[0] * row_tiles;

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31
    const int load_col = tid & 3;  // 0..3
    const int xt       = tid >> 4;
    const int xk       = tid & 15;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride];
            half x_s[TileCols * kStride];
        } stg;
        float partial[4][TileCols * kBM];
    } __shared__ smem;
    __shared__ int s_tokens[TileCols];
    __shared__ int s_packed[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const auto* x_h2      = reinterpret_cast<const uint4*>(x_fp16);
    const int wr          = qp * 8 + r;
    const int phys_load_g = v100_moe_w_row(load_row) ^ (load_col << 1);
    const int phys_load_u = (v100_moe_w_row(load_row) + 32) ^ (load_col << 1);
    const int phys_wr_g   = v100_moe_w_row(wr) ^ (warp << 1);
    const int phys_wr_u   = (v100_moe_w_row(wr) + 32) ^ (warp << 1);

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = work / row_tiles;
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);

        if (tid < TileCols) {
            if (tid < count) {
                const int packed       = p0 + tid;
                const int tok          = grp.sorted_tokens[packed];
                const std::uint8_t xfb = x_fallback[tok];
                float hoisted_f        = 0.0f;
                const bool ok =
                    (xfb == 0u) && mat.valid &&
                    try_hoist_gu_scale(inverse_pow2_x256(x_scale[tok]), mat.matrix_scale, is_mul,
                                       hoisted_f);
                s_packed[tid]    = packed;
                s_tokens[tid]    = tok;
                s_inv_scale[tid] = hoisted_f;
                s_fb[tid]        = ok ? 0u : 1u;
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 4; idx += 128) {
                const int col = idx >> 2;
                const int k8  = (idx & 3) * 8;
                *reinterpret_cast<uint4*>(product_fp16 +
                                          static_cast<std::int64_t>(s_packed[col]) * intermediate +
                                          row_tile * 32 + k8) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            continue;
        }

        const int g_row      = row_tile * 32 + load_row;
        const int u_row      = g_row + intermediate;
        const auto* wg_row   = mat.codes + static_cast<std::int64_t>(g_row) * (hidden >> 1);
        const auto* wu_row   = mat.codes + static_cast<std::int64_t>(u_row) * (hidden >> 1);
        const auto* sg_base  = mat.scales + common::nvfp4_scale_byte_offset(g_row, load_col * 2, hidden);
        const auto* su_base  = mat.scales + common::nvfp4_scale_byte_offset(u_row, load_col * 2, hidden);
        const uint4* x_stage = (xt < count && !s_fb[xt])
                                   ? (x_h2 + static_cast<std::int64_t>(s_tokens[xt]) * x_stride)
                                   : nullptr;

        uint4 rwg         = __ldcs(reinterpret_cast<const uint4*>(wg_row + (load_col * 2) * 8));
        std::uint16_t rsg = __ldg(reinterpret_cast<const std::uint16_t*>(sg_base));
        uint4 rwu         = __ldcs(reinterpret_cast<const uint4*>(wu_row + (load_col * 2) * 8));
        std::uint16_t rsu = __ldg(reinterpret_cast<const std::uint16_t*>(su_base));
        uint4 rx          = x_stage ? __ldg(x_stage + xk) : uint4{};

        float cg[8]{};
        float cu[8]{};
        for (int kt = 0; kt < k_tiles; ++kt) {
            decode_nvfp4_k32_to_smem_x256inv(smem.stg.w_s + phys_load_g * kStride + load_col * 32,
                                             rwg, rsg);
            decode_nvfp4_k32_to_smem_x256inv(smem.stg.w_s + phys_load_u * kStride + load_col * 32,
                                             rwu, rsu);
            *reinterpret_cast<uint4*>(smem.stg.x_s + xt * kStride + xk * 8) = rx;
            __syncthreads();

            if (kt + 1 < k_tiles) {
                const int off_c = ((kt + 1) * 8 + load_col * 2) * 8;
                const int off_s = (kt + 1) * 1024;
                rwg             = __ldcs(reinterpret_cast<const uint4*>(wg_row + off_c));
                rsg             = __ldg(reinterpret_cast<const std::uint16_t*>(sg_base + off_s));
                rwu             = __ldcs(reinterpret_cast<const uint4*>(wu_row + off_c));
                rsu             = __ldg(reinterpret_cast<const std::uint16_t*>(su_base + off_s));
                rx              = x_stage ? __ldg(x_stage + (kt + 1) * 16 + xk) : uint4{};
            }

            const int k_base = warp * 32;
            const half* wg_s = smem.stg.w_s + phys_wr_g * kStride + k_base;
            const half* wu_s = smem.stg.w_s + phys_wr_u * kStride + k_base;
            const half* xr_s = smem.stg.x_s + r * kStride + k_base;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 bvg = *reinterpret_cast<const uint4*>(wg_s + s * 8);
                const uint4 bvu = *reinterpret_cast<const uint4*>(wu_s + s * 8);
                const uint4 av  = *reinterpret_cast<const uint4*>(xr_s + s * 8);
                volta_qpn_mma(cg, av.x, av.y, bvg.x, bvg.y);
                volta_qpn_mma(cu, av.x, av.y, bvu.x, bvu.y);
                volta_qpn_mma(cg, av.z, av.w, bvg.z, bvg.w);
                volta_qpn_mma(cu, av.z, av.w, bvu.z, bvu.w);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ci      = qp * 8 + col_idx;
            smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci)]      = cg[i];
            smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci + 32)] = cu[i];
        }
        __syncthreads();

        for (int e = tid; e < count * 32; e += 128) {
            const int col    = e >> 5;
            const int row_in = e & 31;
            const int packed = s_packed[col];
            bool need_fb     = (s_fb[col] != 0u);
            float prod_val   = 0.0f;
            if (__builtin_expect(!need_fb, true)) {
                const int gate_e = col * kBM + v100_moe_pcol64(col, row_in);
                const int up_e   = col * kBM + v100_moe_pcol64(col, row_in + 32);
                float raw_g = 0.0f, raw_u = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    raw_g += smem.partial[w][gate_e];
                    raw_u += smem.partial[w][up_e];
                }
                const float sc_f = s_inv_scale[col];
                const float gv   = raw_g * sc_f;
                const float uv   = raw_u * sc_f;
                if (__builtin_expect((!is_normal_f32(gv) && raw_g != 0.0f) ||
                                         (!is_normal_f32(uv) && raw_u != 0.0f),
                                     false)) {
                    need_fb = true;
                } else {
                    prod_val = eval_act_fast_safe(act_spec, gv, uv);
                    if (!isfinite(prod_val)) { need_fb = true; }
                }
            }
            const unsigned gmask = 0xffu << (lane & 24);
            const float partner  = __shfl_down_sync(gmask, prod_val, 4, 8);
            if ((row_in & 4) == 0) {
                const int pair_idx = row_tile * 16 + ((row_in >> 3) * 4) + (row_in & 3);
                reinterpret_cast<half2*>(
                    product_fp16)[static_cast<std::int64_t>(packed) * (intermediate >> 1) +
                                  pair_idx] =
                    __floats2half2_rn(prod_val * kProdScale, partner * kProdScale);
            }
            unsigned flags = need_fb ? kProdFlagHard : prod_elem_track(prod_val, 0u);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                flags |= __shfl_down_sync(0xffffffffu, flags, off, 32);
            }
            if (lane == 0 && flags != 0u) { atomicOr(prod_max + packed, flags); }
        }
        __syncthreads();
    }
}

template <bool FullK128>
__global__ __launch_bounds__(128, 5) void grouped_down_decode_v100(
    const std::uint16_t* __restrict__ prod_fp16, const unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, GroupedRoutingBuffers grp,
    bool is_mul, int hidden, int intermediate, float* __restrict__ det_contrib,
    float* __restrict__ routed_sum) {
    constexpr int TileCols           = 8;
    constexpr int kBM                = 64;
    constexpr int kBK                = 128;
    constexpr int kAStride           = kBK + 8;
    constexpr float kProdInvScale256 = kProdInvScale * 256.0f;
    const int row_tiles              = hidden >> 6;
    const int k_tiles                = FullK128 ? (intermediate >> 7) : ((intermediate + 127) >> 7);
    const int a_stride               = intermediate >> 3;
    const int total_work             = grp.meta[0] * row_tiles;

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2;
    const int load_col = tid & 3;
    const int at       = tid >> 4;
    const int ak       = tid & 15;

    union alignas(16) {
        struct {
            uint4 w_s[kBM][16];
            half a_s[TileCols * kAStride];
        } stg;
        float partial[4][TileCols * kBM];
    } __shared__ smem;
    __shared__ int s_packed[TileCols];
    __shared__ int s_assign[TileCols];
    __shared__ int s_tokens[TileCols];
    __shared__ float s_coeff[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const auto* a_h2  = reinterpret_cast<const uint4*>(prod_fp16);
    const int wr      = qp * 8 + r;
    const int load_rk = (load_row & 3) | ((load_row & 8) >> 1);
    const int wr_rk   = (wr & 3) | ((wr & 8) >> 1);
    const int wr_mask = (warp & 2) ^ wr_rk;
    const int wr_bc   = (warp * 4) ^ (wr_mask & 4);
    const int wr_m01  = wr_mask & 3;

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = work / row_tiles;
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);
        if (!mat.valid) {
            if (det_contrib != nullptr) {
                for (int e = tid; e < count * kBM; e += 128) {
                    const int col    = e >> 6;
                    const int row_in = e & 63;
                    det_contrib[static_cast<std::int64_t>(grp.sorted_assign[p0 + col]) * hidden +
                                row_tile * kBM + row_in] = 0.0f;
                }
            }
            continue;
        }

        if (tid < TileCols) {
            if (tid < count) {
                const int packed  = p0 + tid;
                const unsigned fl = prod_max[packed];
                const float cval  = grp.sorted_weights[packed];
                float hoisted_f   = 0.0f;
                const bool ok =
                    try_hoist_dn_scale(kProdInvScale256, cval, mat.matrix_scale, is_mul, hoisted_f);
                const bool fb =
                    !ok || prod_flags_need_fallback(fl, cval, mat.matrix_scale, is_mul);
                if (__builtin_expect(fb, false)) { atomicExch(any_fb, 1u); }
                s_packed[tid] = packed;
                s_assign[tid] = grp.sorted_assign[packed];
                s_tokens[tid] = grp.sorted_tokens[packed];
                s_coeff[tid]  = hoisted_f;
                s_fb[tid]     = fb ? 1u : 0u;
            } else {
                s_packed[tid] = -1;
                s_assign[tid] = 0;
                s_tokens[tid] = 0;
                s_coeff[tid]  = 0.0f;
                s_fb[tid]     = 0u;
            }
        }
        __syncthreads();

        const int r0        = row_tile * kBM + load_row;
        const auto* w0_row  = mat.codes + static_cast<std::int64_t>(r0) * (intermediate >> 1);
        const std::int64_t w1_delta = static_cast<std::int64_t>(32) * (intermediate >> 1);
        const auto* s0_base =
            mat.scales + common::nvfp4_scale_byte_offset(r0, load_col * 2, intermediate);
        const uint4* a_stage = (at < count && !s_fb[at])
                                   ? (a_h2 + static_cast<std::int64_t>(s_packed[at]) * a_stride)
                                   : nullptr;

        auto load_step = [&](int kt, uint4& rw0, std::uint16_t& rs0, uint4& rw1, std::uint16_t& rs1,
                             uint4& ra) {
            constexpr int kKtScaleStep = static_cast<int>(
                common::nvfp4_scale_byte_offset(0, 8, 128) -
                common::nvfp4_scale_byte_offset(0, 0, 128));
            constexpr int kRow32ScaleOff = static_cast<int>(
                common::nvfp4_scale_byte_offset(32, 0, 128) -
                common::nvfp4_scale_byte_offset(0, 0, 128));
            const int g0 = kt * 8 + load_col * 2;
            if constexpr (FullK128) {
                const int oc = g0 * 8;
                const int os = kt * kKtScaleStep;
                rw0          = __ldcs(reinterpret_cast<const uint4*>(w0_row + oc));
                rs0          = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + os));
                rw1          = __ldcs(reinterpret_cast<const uint4*>(w0_row + w1_delta + oc));
                rs1          = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + os + kRow32ScaleOff));
                ra           = a_stage ? __ldg(a_stage + kt * 16 + ak) : uint4{};
            } else {
                const bool w_ok = (g0 < (intermediate >> 4));
                if (w_ok) {
                    const int oc = g0 * 8;
                    const int os = kt * kKtScaleStep;
                    rw0          = __ldcs(reinterpret_cast<const uint4*>(w0_row + oc));
                    rs0          = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + os));
                    rw1          = __ldcs(reinterpret_cast<const uint4*>(w0_row + w1_delta + oc));
                    rs1          = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + os + kRow32ScaleOff));
                } else {
                    rw0 = uint4{};
                    rs0 = 0u;
                    rw1 = uint4{};
                    rs1 = 0u;
                }
                const int a_idx = kt * 16 + ak;
                ra              = (a_stage && a_idx < a_stride) ? __ldg(a_stage + a_idx) : uint4{};
            }
        };

        uint4 rw0, rw1, ra;
        std::uint16_t rs0, rs1;
        load_step(0, rw0, rs0, rw1, rs1, ra);

        float c0[8]{};
        float c1[8]{};
        for (int kt = 0; kt < k_tiles; ++kt) {
            decode_nvfp4_k32_to_smem_x256inv_swiz(smem.stg.w_s[load_row], load_col, load_rk, rw0,
                                                  rs0);
            decode_nvfp4_k32_to_smem_x256inv_swiz(smem.stg.w_s[load_row + 32], load_col, load_rk,
                                                  rw1, rs1);
            *reinterpret_cast<uint4*>(smem.stg.a_s + at * kAStride + ak * 8) = ra;
            __syncthreads();

            if (kt + 1 < k_tiles) { load_step(kt + 1, rw0, rs0, rw1, rs1, ra); }

            const uint4* w0_s = smem.stg.w_s[wr] + wr_bc;
            const uint4* w1_s = smem.stg.w_s[wr + 32] + wr_bc;
            const half* ar_s  = smem.stg.a_s + r * kAStride + warp * 32;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 bv0 = w0_s[s ^ wr_m01];
                const uint4 bv1 = w1_s[s ^ wr_m01];
                const uint4 av  = *reinterpret_cast<const uint4*>(ar_s + s * 8);
                volta_qpn_mma(c0, av.x, av.y, bv0.x, bv0.y);
                volta_qpn_mma(c1, av.x, av.y, bv1.x, bv1.y);
                volta_qpn_mma(c0, av.z, av.w, bv0.z, bv0.w);
                volta_qpn_mma(c1, av.z, av.w, bv1.z, bv1.w);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ci      = qp * 8 + col_idx;
            smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci)]      = c0[i];
            smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci + 32)] = c1[i];
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 128) {
            const int col = e >> 6;
            if (__builtin_expect(s_fb[col] != 0u, false)) { continue; }
            const int row_in = e & 63;
            const int out_r  = row_tile * kBM + row_in;
            const int pe     = col * kBM + v100_moe_pcol64(col, row_in);
            const float sum  = smem.partial[0][pe] + smem.partial[1][pe] + smem.partial[2][pe] +
                              smem.partial[3][pe];
            const float val = sum * s_coeff[col];
            if (det_contrib != nullptr) {
                det_contrib[static_cast<std::int64_t>(s_assign[col]) * hidden + out_r] = val;
            } else {
                atomicAdd(routed_sum + static_cast<std::int64_t>(s_tokens[col]) * hidden + out_r,
                          val);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 3) void grouped_gate_up_decode_k256_v100(
    const std::uint16_t* __restrict__ x_fp16, const float* __restrict__ x_scale,
    const std::uint8_t* __restrict__ x_fallback, ExpertMatrixDeviceView bank,
    GroupedRoutingBuffers grp, MoeActivationSpec act_spec, bool is_mul, int hidden,
    int intermediate, std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max) {
    constexpr int TileCols = 8;
    constexpr int kBM      = 64;
    constexpr int kBK      = 256;
    constexpr int kAStride = kBK + 8;
    const int row_tiles    = intermediate >> 5;
    const int work         = static_cast<int>(blockIdx.x);
    if (work >= grp.meta[0] * row_tiles) { return; }

    const int job      = work / row_tiles;
    const int row_tile = work % row_tiles;
    const int expert   = grp.job_experts[job];
    const int p0       = grp.job_starts[job];
    const int count    = grp.job_counts[job];
    const auto mat     = resolve_expert_matrix(bank, expert);

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int blk128 = row_tile >> 2;
    const int sub    = (row_tile & 3) * 8;

    if (!mat.valid) {
        if (tid < count * 4) {
            const int col    = tid >> 2;
            const int q      = tid & 3;
            const int r_base = blk128 * 128 + sub + q * 32;
            *reinterpret_cast<uint4*>(product_fp16 +
                                      static_cast<std::int64_t>(p0 + col) * intermediate +
                                      r_base) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    union alignas(16) {
        struct {
            uint4 w_raw[2][8][32];
            std::uint16_t s_raw[2][8][34];
            half x_s[TileCols * kAStride];
        } stg;
        float partial[8][TileCols * kBM];
        struct {
            uint4 x_u4[256];
            float out_pv[32];
        } c1;
    } __shared__ smem;

    const auto* x_h2 = reinterpret_cast<const uint4*>(x_fp16);

    if (count == 1 && hidden == 2048) {
        const int tok          = grp.sorted_tokens[p0];
        const std::uint8_t xfb = x_fallback[tok];
        float hf               = 0.0f;
        const bool ok =
            (xfb == 0u) && try_hoist_gu_scale(inverse_pow2(x_scale[tok]), mat.matrix_scale, is_mul, hf);
        if (__builtin_expect(!ok, false)) {
            if (tid == 0) { atomicOr(prod_max + p0, kProdFlagHard); }
            return;
        }
        smem.c1.x_u4[tid]   = __ldg(x_h2 + static_cast<std::int64_t>(tok) * 256 + tid);
        const int r0        = blk128 * 128 + sub + warp;
        const auto* g_code0 = mat.codes + static_cast<std::int64_t>(r0) * 1024 + lane * 16;
        const auto* u_code0 = g_code0 + static_cast<std::int64_t>(intermediate) * 1024;
        const auto* g_sc0   = mat.scales + common::nvfp4_scale_byte_offset(r0, lane * 2, 2048);
        const auto* u_sc0 =
            mat.scales + common::nvfp4_scale_byte_offset(r0 + intermediate, lane * 2, 2048);

        uint4 gw_c         = __ldcs(reinterpret_cast<const uint4*>(g_code0));
        std::uint16_t gs_c = __ldg(reinterpret_cast<const std::uint16_t*>(g_sc0));
        uint4 uw_c         = __ldcs(reinterpret_cast<const uint4*>(u_code0));
        std::uint16_t us_c = __ldg(reinterpret_cast<const std::uint16_t*>(u_sc0));
        __syncthreads();

        constexpr int kRow32CodeStep  = 32 * 1024;
        constexpr int kRow32ScaleStep = 4;
        constexpr int kHalfCodeOff    = 32 * 16;
        constexpr int kHalfScaleOff =
            static_cast<int>(common::nvfp4_scale_byte_offset(0, 64, 2048) -
                             common::nvfp4_scale_byte_offset(0, 0, 2048));
        const int g2_1 = 32 + lane;
#pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            const uint4 gw_n         = __ldcs(reinterpret_cast<const uint4*>(
                g_code0 + ri * kRow32CodeStep + kHalfCodeOff));
            const std::uint16_t gs_n = __ldg(reinterpret_cast<const std::uint16_t*>(
                g_sc0 + ri * kRow32ScaleStep + kHalfScaleOff));
            const uint4 uw_n         = __ldcs(reinterpret_cast<const uint4*>(
                u_code0 + ri * kRow32CodeStep + kHalfCodeOff));
            const std::uint16_t us_n = __ldg(reinterpret_cast<const std::uint16_t*>(
                u_sc0 + ri * kRow32ScaleStep + kHalfScaleOff));

            float gate, up;
            dot_pair_f32_from_fp16_k32_perm(gw_c, gs_c, uw_c, us_c, &smem.c1.x_u4[lane * 4], gate,
                                            up);
            if (ri + 1 < 4) {
                gw_c = __ldcs(reinterpret_cast<const uint4*>(g_code0 + (ri + 1) * kRow32CodeStep));
                gs_c = __ldg(reinterpret_cast<const std::uint16_t*>(
                    g_sc0 + (ri + 1) * kRow32ScaleStep));
                uw_c = __ldcs(reinterpret_cast<const uint4*>(u_code0 + (ri + 1) * kRow32CodeStep));
                us_c = __ldg(reinterpret_cast<const std::uint16_t*>(
                    u_sc0 + (ri + 1) * kRow32ScaleStep));
            }
            float g1, u1;
            dot_pair_f32_from_fp16_k32_perm(gw_n, gs_n, uw_n, us_n, &smem.c1.x_u4[g2_1 * 4], g1,
                                            u1);
            gate = common::warp_reduce_sum(gate + g1);
            up   = common::warp_reduce_sum(up + u1);
            if (lane == 0) {
                const float gv = gate * hf;
                const float uv = up * hf;
                float pv       = eval_act_fast_safe(act_spec, gv, uv);
                if (__builtin_expect((!is_normal_f32(gv) && gate != 0.0f) ||
                                         (!is_normal_f32(uv) && up != 0.0f) || !isfinite(pv),
                                     false)) {
                    pv = __int_as_float(0x7f800000);
                }
                smem.c1.out_pv[ri * 8 + warp] = pv;
            }
        }
        __syncthreads();
        if (tid < 32) {
            const float pv       = smem.c1.out_pv[tid];
            const unsigned gmask = 0xffu << (lane & 24);
            const float partner  = __shfl_down_sync(gmask, pv, 4, 8);
            if ((tid & 4) == 0) {
                const int real_r   = blk128 * 128 + sub + (tid & 7) + (tid >> 3) * 32;
                const int pair_idx = ((real_r >> 3) * 4) + (real_r & 3);
                reinterpret_cast<half2*>(
                    product_fp16)[static_cast<std::int64_t>(p0) * (intermediate >> 1) +
                                  pair_idx] =
                    __floats2half2_rn(pv * kProdScale, partner * kProdScale);
            }
            unsigned flags = isfinite(pv) ? prod_elem_track(pv, 0u) : kProdFlagHard;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                flags |= __shfl_down_sync(0xffffffffu, flags, off, 32);
            }
            if (tid == 0 && flags != 0u) { atomicOr(prod_max + p0, flags); }
        }
        return;
    }

    __shared__ int s_tokens[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    if (tid < TileCols) {
        if (tid < count) {
            const int packed       = p0 + tid;
            const int tok          = grp.sorted_tokens[packed];
            const std::uint8_t xfb = x_fallback[tok];
            float hf               = 0.0f;
            const bool ok          = (xfb == 0u) &&
                            try_hoist_gu_scale(inverse_pow2_x256(x_scale[tok]), mat.matrix_scale,
                                               is_mul, hf);
            s_tokens[tid]    = tok;
            s_inv_scale[tid] = hf;
            s_fb[tid]        = ok ? 0u : 1u;
        } else {
            s_tokens[tid]    = 0;
            s_inv_scale[tid] = 0.0f;
            s_fb[tid]        = 0u;
        }
    }
    __syncthreads();

    const int k_tiles  = hidden >> 8;
    const int x_stride = hidden >> 3;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int wr       = qp * 8 + r;
    const int load_row = tid >> 3;
    const int load_col = tid & 7;
    const int xt       = tid >> 5;
    const int xk       = tid & 31;

    const int g_row      = blk128 * 128 + sub + (load_row & 7) + (load_row >> 3) * 32;
    const int u_row      = g_row + intermediate;
    const auto* wg_row   = mat.codes + static_cast<std::int64_t>(g_row) * (hidden >> 1);
    const auto* wu_row   = mat.codes + static_cast<std::int64_t>(u_row) * (hidden >> 1);
    const auto* sg_base  = mat.scales + common::nvfp4_scale_byte_offset(g_row, load_col * 2, hidden);
    const auto* su_base  = mat.scales + common::nvfp4_scale_byte_offset(u_row, load_col * 2, hidden);
    const uint4* x_stage = (xt < count && !s_fb[xt])
                               ? (x_h2 + static_cast<std::int64_t>(s_tokens[xt]) * x_stride)
                               : nullptr;

    uint4 rwg         = __ldcs(reinterpret_cast<const uint4*>(wg_row + load_col * 16));
    std::uint16_t rsg = __ldg(reinterpret_cast<const std::uint16_t*>(sg_base));
    uint4 rwu         = __ldcs(reinterpret_cast<const uint4*>(wu_row + load_col * 16));
    std::uint16_t rsu = __ldg(reinterpret_cast<const std::uint16_t*>(su_base));
    uint4 rx          = x_stage ? __ldg(x_stage + xk) : uint4{};

    float cg[8]{};
    float cu[8]{};
#pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        smem.stg.w_raw[0][load_col][load_row ^ load_col] = rwg;
        smem.stg.s_raw[0][load_col][load_row]            = rsg;
        smem.stg.w_raw[1][load_col][load_row ^ load_col] = rwu;
        smem.stg.s_raw[1][load_col][load_row]            = rsu;
        *reinterpret_cast<uint4*>(smem.stg.x_s + xt * kAStride + xk * 8) = rx;
        __syncthreads();

        if (kt + 1 < k_tiles) {
            const int off_c = (kt + 1) * 128 + load_col * 16;
            const int off_s = (kt + 1) * 2048;
            rwg             = __ldcs(reinterpret_cast<const uint4*>(wg_row + off_c));
            rsg             = __ldg(reinterpret_cast<const std::uint16_t*>(sg_base + off_s));
            rwu             = __ldcs(reinterpret_cast<const uint4*>(wu_row + off_c));
            rsu             = __ldg(reinterpret_cast<const std::uint16_t*>(su_base + off_s));
            rx              = x_stage ? __ldg(x_stage + (kt + 1) * 32 + xk) : uint4{};
        }

        const uint4 wg         = smem.stg.w_raw[0][warp][wr ^ warp];
        const std::uint16_t sg = smem.stg.s_raw[0][warp][wr];
        const uint4 wu         = smem.stg.w_raw[1][warp][wr ^ warp];
        const std::uint16_t su = smem.stg.s_raw[1][warp][wr];
        const half2 gsc01      = v100_fp8_u16_to_half2_x64(sg);
        const half2 usc01      = v100_fp8_u16_to_half2_x64(su);
        const half2 gsc0 = __low2half2(gsc01), gsc1 = __high2half2(gsc01);
        const half2 usc0 = __low2half2(usc01), usc1 = __high2half2(usc01);

        const half* xr_s = smem.stg.x_s + r * kAStride + warp * 32;
        const uint4 av0  = *reinterpret_cast<const uint4*>(xr_s + 0);
        const uint4 av1  = *reinterpret_cast<const uint4*>(xr_s + 8);
        const uint4 av2  = *reinterpret_cast<const uint4*>(xr_s + 16);
        const uint4 av3  = *reinterpret_cast<const uint4*>(xr_s + 24);
        mma_nvfp4_word_x256inv(cg, wg.x, gsc0, av0);
        mma_nvfp4_word_x256inv(cu, wu.x, usc0, av0);
        mma_nvfp4_word_x256inv(cg, wg.y, gsc0, av1);
        mma_nvfp4_word_x256inv(cu, wu.y, usc0, av1);
        mma_nvfp4_word_x256inv(cg, wg.z, gsc1, av2);
        mma_nvfp4_word_x256inv(cu, wu.z, usc1, av2);
        mma_nvfp4_word_x256inv(cg, wg.w, gsc1, av3);
        mma_nvfp4_word_x256inv(cu, wu.w, usc1, av3);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        const int ci      = qp * 8 + col_idx;
        smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci)]      = cg[i];
        smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci + 32)] = cu[i];
    }
    __syncthreads();

    if (tid < count * 32) {
        const int col    = tid >> 5;
        const int row_in = tid & 31;
        const int packed = p0 + col;
        bool need_fb     = (s_fb[col] != 0u);
        float pv         = 0.0f;
        if (__builtin_expect(!need_fb, true)) {
            const int gate_e = col * kBM + v100_moe_pcol64(col, row_in);
            const int up_e   = col * kBM + v100_moe_pcol64(col, row_in + 32);
            float raw_g = 0.0f, raw_u = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                raw_g += smem.partial[w][gate_e];
                raw_u += smem.partial[w][up_e];
            }
            const float sc_f = s_inv_scale[col];
            const float gv   = raw_g * sc_f;
            const float uv   = raw_u * sc_f;
            if (__builtin_expect((!is_normal_f32(gv) && raw_g != 0.0f) ||
                                     (!is_normal_f32(uv) && raw_u != 0.0f),
                                 false)) {
                need_fb = true;
            } else {
                pv = eval_act_fast_safe(act_spec, gv, uv);
                if (!isfinite(pv)) { need_fb = true; }
            }
        }
        const unsigned gmask = 0xffu << (lane & 24);
        const float partner  = __shfl_down_sync(gmask, pv, 4, 8);
        if ((row_in & 4) == 0) {
            const int real_r   = blk128 * 128 + sub + (row_in & 7) + (row_in >> 3) * 32;
            const int pair_idx = ((real_r >> 3) * 4) + (row_in & 3);
            reinterpret_cast<half2*>(
                product_fp16)[static_cast<std::int64_t>(packed) * (intermediate >> 1) + pair_idx] =
                __floats2half2_rn(pv * kProdScale, partner * kProdScale);
        }
        unsigned flags = need_fb ? kProdFlagHard : prod_elem_track(pv, 0u);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            flags |= __shfl_down_sync(0xffffffffu, flags, off, 32);
        }
        if (lane == 0 && flags != 0u) { atomicOr(prod_max + packed, flags); }
    }
}

__global__ __launch_bounds__(256, 3) void grouped_down_decode_k256_v100(
    const std::uint16_t* __restrict__ prod_fp16, unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, GroupedRoutingBuffers grp,
    bool is_mul, int hidden, int intermediate, float* __restrict__ det_contrib,
    float* __restrict__ routed_sum) {
    constexpr int TileCols           = 8;
    constexpr int kBM                = 64;
    constexpr int kBK                = 256;
    constexpr int kAStride           = kBK + 8;
    constexpr float kProdInvScale256 = kProdInvScale * 256.0f;
    const int row_tiles              = hidden >> 7;
    const int work                   = static_cast<int>(blockIdx.x);
    if (work >= grp.meta[0] * row_tiles) { return; }

    const int job      = work / row_tiles;
    const int row_tile = work % row_tiles;
    const int expert   = grp.job_experts[job];
    const int p0       = grp.job_starts[job];
    const int count    = grp.job_counts[job];
    const auto mat     = resolve_expert_matrix(bank, expert);
    const int tid      = static_cast<int>(threadIdx.x);

    if (!mat.valid) {
        if (det_contrib != nullptr) {
            for (int e = tid; e < count * 128; e += 256) {
                const int col    = e >> 7;
                const int row_in = e & 127;
                det_contrib[static_cast<std::int64_t>(grp.sorted_assign[p0 + col]) * hidden +
                            row_tile * 128 + row_in] = 0.0f;
            }
        }
        return;
    }

    const auto* a_h2 = reinterpret_cast<const uint4*>(prod_fp16);

    if (count == 1 && intermediate == 512) {
        const unsigned fl = prod_max[p0];
        const float cval  = grp.sorted_weights[p0];
        float hf          = 0.0f;
        const bool ok     = try_hoist_dn_scale(kProdInvScale, cval, mat.matrix_scale, is_mul, hf);
        const bool fb     = !ok || prod_flags_need_fallback(fl, cval, mat.matrix_scale, is_mul);
        if (__builtin_expect(fb, false)) {
            if (tid == 0) {
                if (!ok) { atomicOr(prod_max + p0, kProdFlagHard); }
                atomicExch(any_fb, 1u);
            }
            return;
        }
        const int hw_id          = tid >> 4;
        const int lane16         = tid & 15;
        const unsigned half_mask = (hw_id & 1) ? 0xffff0000u : 0x0000ffffu;
        const int dst_row =
            (det_contrib != nullptr) ? grp.sorted_assign[p0] : grp.sorted_tokens[p0];

        const uint4* ap = a_h2 + static_cast<std::int64_t>(p0) * 64 + lane16 * 4;
        const uint4 a0  = __ldg(ap + 0);
        const uint4 a1  = __ldg(ap + 1);
        const uint4 a2  = __ldg(ap + 2);
        const uint4 a3  = __ldg(ap + 3);

        const int r0_base     = row_tile * 128 + hw_id * 2;
        const auto* code_ptr  = mat.codes + static_cast<std::int64_t>(r0_base) * 256 + lane16 * 16;
        const auto* scale_ptr = mat.scales + common::nvfp4_scale_byte_offset(r0_base, lane16 * 2, 512);

        uint4 wc0         = __ldcs(reinterpret_cast<const uint4*>(code_ptr));
        std::uint16_t sc0 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr));
        uint4 wc1         = __ldcs(reinterpret_cast<const uint4*>(code_ptr + 32 * 256));
        std::uint16_t sc1 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 4));

        float* dst_base = ((det_contrib != nullptr) ? det_contrib : routed_sum) +
                          static_cast<std::int64_t>(dst_row) * hidden + r0_base;
#pragma unroll 1
        for (int st = 0; st < 2; ++st) {
            const uint4 w2         = __ldcs(reinterpret_cast<const uint4*>(code_ptr + 64 * 256));
            const std::uint16_t s2 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 8));
            const uint4 w3         = __ldcs(reinterpret_cast<const uint4*>(code_ptr + 96 * 256));
            const std::uint16_t s3 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 12));

            float v0 = dot_f32_from_fp16_k32_perm(wc0, sc0, a0, a1, a2, a3);
            float v1 = dot_f32_from_fp16_k32_perm(wc1, sc1, a0, a1, a2, a3);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(half_mask, v0, off, 16);
                v1 += __shfl_xor_sync(half_mask, v1, off, 16);
            }
            if (lane16 == 0) {
                if (det_contrib != nullptr) {
                    dst_base[st + 0]  = v0 * hf;
                    dst_base[st + 32] = v1 * hf;
                } else {
                    atomicAdd(dst_base + st + 0, v0 * hf);
                    atomicAdd(dst_base + st + 32, v1 * hf);
                }
            }

            code_ptr += 256;
            scale_ptr += 16;
            if (st == 0) {
                wc0 = __ldcs(reinterpret_cast<const uint4*>(code_ptr));
                sc0 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr));
                wc1 = __ldcs(reinterpret_cast<const uint4*>(code_ptr + 32 * 256));
                sc1 = __ldg(reinterpret_cast<const std::uint16_t*>(scale_ptr + 4));
            }

            v0 = dot_f32_from_fp16_k32_perm(w2, s2, a0, a1, a2, a3);
            v1 = dot_f32_from_fp16_k32_perm(w3, s3, a0, a1, a2, a3);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(half_mask, v0, off, 16);
                v1 += __shfl_xor_sync(half_mask, v1, off, 16);
            }
            if (lane16 == 0) {
                if (det_contrib != nullptr) {
                    dst_base[st + 64] = v0 * hf;
                    dst_base[st + 96] = v1 * hf;
                } else {
                    atomicAdd(dst_base + st + 64, v0 * hf);
                    atomicAdd(dst_base + st + 96, v1 * hf);
                }
            }
        }
        return;
    }

    union alignas(16) {
        struct {
            uint4 w_raw[2][8][32];
            std::uint16_t s_raw[2][8][34];
            half a_s[TileCols * kAStride];
        } stg;
        float partial[8][TileCols * kBM];
    } __shared__ smem;
    __shared__ int s_dst[TileCols];
    __shared__ float s_coeff[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    if (tid < TileCols) {
        if (tid < count) {
            const int packed  = p0 + tid;
            const unsigned fl = prod_max[packed];
            const float cval  = grp.sorted_weights[packed];
            float hf          = 0.0f;
            const bool ok     = try_hoist_dn_scale(kProdInvScale256, cval, mat.matrix_scale, is_mul, hf);
            const bool fb     = !ok || prod_flags_need_fallback(fl, cval, mat.matrix_scale, is_mul);
            if (__builtin_expect(fb, false)) {
                if (!ok) { atomicOr(prod_max + packed, kProdFlagHard); }
                atomicExch(any_fb, 1u);
            }
            s_dst[tid] =
                (det_contrib != nullptr) ? grp.sorted_assign[packed] : grp.sorted_tokens[packed];
            s_coeff[tid] = hf;
            s_fb[tid]    = fb ? 1u : 0u;
        } else {
            s_dst[tid]   = 0;
            s_coeff[tid] = 0.0f;
            s_fb[tid]    = 0u;
        }
    }
    __syncthreads();

    const int k_tiles  = intermediate >> 8;
    const int a_stride = intermediate >> 3;
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int wr       = qp * 8 + r;
    const int load_row = tid >> 3;
    const int load_col = tid & 7;
    const int at       = tid >> 5;
    const int ak       = tid & 31;

    const uint4* a_stage = (at < count && !s_fb[at])
                               ? (a_h2 + static_cast<std::int64_t>(p0 + at) * a_stride)
                               : nullptr;

#pragma unroll 1
    for (int sub_t = 0; sub_t < 2; ++sub_t) {
        const int r0 = row_tile * 128 + sub_t * 16 + (load_row & 15) + (load_row >> 4) * 64;
        const auto* w0_row          = mat.codes + static_cast<std::int64_t>(r0) * (intermediate >> 1);
        const std::int64_t w1_delta = static_cast<std::int64_t>(32) * (intermediate >> 1);
        const auto* s0_base =
            mat.scales + common::nvfp4_scale_byte_offset(r0, load_col * 2, intermediate);

        uint4 rw0         = __ldcs(reinterpret_cast<const uint4*>(w0_row + load_col * 16));
        std::uint16_t rs0 = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base));
        uint4 rw1         = __ldcs(reinterpret_cast<const uint4*>(w0_row + w1_delta + load_col * 16));
        std::uint16_t rs1 = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + 4));
        uint4 ra          = a_stage ? __ldg(a_stage + ak) : uint4{};

        float c0[8]{};
        float c1[8]{};
#pragma unroll 1
        for (int kt = 0; kt < k_tiles; ++kt) {
            smem.stg.w_raw[0][load_col][load_row ^ load_col] = rw0;
            smem.stg.s_raw[0][load_col][load_row]            = rs0;
            smem.stg.w_raw[1][load_col][load_row ^ load_col] = rw1;
            smem.stg.s_raw[1][load_col][load_row]            = rs1;
            *reinterpret_cast<uint4*>(smem.stg.a_s + at * kAStride + ak * 8) = ra;
            __syncthreads();

            if (kt + 1 < k_tiles) {
                const int oc = (kt + 1) * 128 + load_col * 16;
                const int os = (kt + 1) * 2048;
                rw0          = __ldcs(reinterpret_cast<const uint4*>(w0_row + oc));
                rs0          = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + os));
                rw1          = __ldcs(reinterpret_cast<const uint4*>(w0_row + w1_delta + oc));
                rs1          = __ldg(reinterpret_cast<const std::uint16_t*>(s0_base + os + 4));
                ra           = a_stage ? __ldg(a_stage + (kt + 1) * 32 + ak) : uint4{};
            }

            const uint4 w0         = smem.stg.w_raw[0][warp][wr ^ warp];
            const std::uint16_t s0 = smem.stg.s_raw[0][warp][wr];
            const uint4 w1         = smem.stg.w_raw[1][warp][wr ^ warp];
            const std::uint16_t s1 = smem.stg.s_raw[1][warp][wr];
            const half2 sc0_01     = v100_fp8_u16_to_half2_x64(s0);
            const half2 sc1_01     = v100_fp8_u16_to_half2_x64(s1);
            const half2 sc0a = __low2half2(sc0_01), sc0b = __high2half2(sc0_01);
            const half2 sc1a = __low2half2(sc1_01), sc1b = __high2half2(sc1_01);

            const half* ar_s = smem.stg.a_s + r * kAStride + warp * 32;
            const uint4 av0  = *reinterpret_cast<const uint4*>(ar_s + 0);
            const uint4 av1  = *reinterpret_cast<const uint4*>(ar_s + 8);
            const uint4 av2  = *reinterpret_cast<const uint4*>(ar_s + 16);
            const uint4 av3  = *reinterpret_cast<const uint4*>(ar_s + 24);
            mma_nvfp4_word_x256inv(c0, w0.x, sc0a, av0);
            mma_nvfp4_word_x256inv(c1, w1.x, sc1a, av0);
            mma_nvfp4_word_x256inv(c0, w0.y, sc0a, av1);
            mma_nvfp4_word_x256inv(c1, w1.y, sc1a, av1);
            mma_nvfp4_word_x256inv(c0, w0.z, sc0b, av2);
            mma_nvfp4_word_x256inv(c1, w1.z, sc1b, av2);
            mma_nvfp4_word_x256inv(c0, w0.w, sc0b, av3);
            mma_nvfp4_word_x256inv(c1, w1.w, sc1b, av3);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ci      = qp * 8 + col_idx;
            smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci)]      = c0[i];
            smem.partial[warp][tok_idx * kBM + v100_moe_pcol64(tok_idx, ci + 32)] = c1[i];
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 6;
            if (__builtin_expect(s_fb[col] != 0u, false)) { continue; }
            const int row_in = e & 63;
            const int r32    = row_in & 31;
            const int out_r =
                row_tile * 128 + sub_t * 16 + (r32 & 15) + (r32 >> 4) * 64 + ((row_in >> 5) * 32);
            const int pe = col * kBM + v100_moe_pcol64(col, row_in);
            float sum    = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { sum += smem.partial[w][pe]; }
            const float val = sum * s_coeff[col];
            if (det_contrib != nullptr) {
                det_contrib[static_cast<std::int64_t>(s_dst[col]) * hidden + out_r] = val;
            } else {
                atomicAdd(routed_sum + static_cast<std::int64_t>(s_dst[col]) * hidden + out_r, val);
            }
        }
        if (sub_t == 0) { __syncthreads(); }
    }
}

// ============================================================================
// 4. Mid-Batch Prefill (65 <= T <= 512): Double-Buffered BM=128, BN=32, BK=64
// ============================================================================
__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_bn32_v100(
    const std::uint16_t* __restrict__ x_fp16, const float* __restrict__ x_scale,
    const std::uint8_t* __restrict__ x_fallback, ExpertMatrixDeviceView bank,
    GroupedRoutingBuffers grp, MoeActivationSpec act_spec, bool is_mul, int hidden,
    int intermediate, std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max) {
    constexpr int kBM     = 128;
    constexpr int kBN     = 32;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;
    const int row_tiles   = intermediate >> 6;
    const int k_tiles     = hidden >> 6;
    const int x_stride    = hidden >> 3;

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 36,864 B
            half x_s[2][kBN * kStride]; //  9,216 B
        } stage;                        // 46,080 B (2 CTAs/SM in 96 KiB)
        float out_s[kBN * kBM];         // 16,384 B
    } __shared__ smem;
    __shared__ int s_tokens[kBN];
    __shared__ int s_packed[kBN];
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_work = grp.meta[0] * row_tiles;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 3;
    const int warp_n     = warp >> 2;

    const int w_row      = tid >> 1;
    const int w_half     = tid & 1;
    const int xt         = tid >> 3;
    const int xk         = tid & 7;
    const auto* x_h2     = reinterpret_cast<const uint4*>(x_fp16);
    const int phys_w_row = v100_moe_w_row(w_row);
    const int phys_wr    = v100_moe_w_row(warp_m * 32 + qp * 8 + r);
    const int xr0        = warp_n * 16 + r;
    const int xr1        = warp_n * 16 + 8 + r;

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = work / row_tiles;
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = p0 + tid;
                const int tok    = grp.sorted_tokens[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = tok;
                s_inv_scale[tid] = inverse_pow2(x_scale[tok]);
                s_fb[tid]        = x_fallback[tok];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 8; idx += 256) {
                const int col    = idx >> 3;
                const int k8     = (idx & 7) * 8;
                *reinterpret_cast<uint4*>(product_fp16 +
                                          static_cast<std::int64_t>(s_packed[col]) * intermediate +
                                          row_tile * 64 + k8) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            continue;
        }

        const int g_w_row =
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + intermediate);
        const auto* w_code_row = mat.codes + static_cast<std::int64_t>(g_w_row) * (hidden >> 1);
        const auto* x_ptr =
            (xt < count && !s_fb[xt]) ? (x_h2 + static_cast<std::int64_t>(s_tokens[xt]) * x_stride)
                                      : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                mat.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, hidden)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx = x_ptr ? __ldg(x_ptr + xk) : uint4{};
        decode_nvfp4_k32_to_smem(smem.stage.w_s[0] + phys_w_row * kStride + w_half * 32, rw, rs);
        *reinterpret_cast<uint4*>(smem.stage.x_s[0] + xt * kStride + xk * 8) = rx;
        __syncthreads();

        float c[2][8]{};
        int cur = 0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int nxt = cur ^ 1;
            if (kt + 1 < k_tiles) {
                load_w(kt + 1, rw, rs);
                rx = x_ptr ? __ldg(x_ptr + (kt + 1) * 8 + xk) : uint4{};
            }

            const half* ws = smem.stage.w_s[cur];
            const half* xs = smem.stage.x_s[cur];
#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                const uint4 bv  = *reinterpret_cast<const uint4*>(ws + phys_wr * kStride + k8);
                const uint4 av0 = *reinterpret_cast<const uint4*>(xs + xr0 * kStride + k8);
                const uint4 av1 = *reinterpret_cast<const uint4*>(xs + xr1 * kStride + k8);
                volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
                volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
                volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
                volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
            }

            if (kt + 1 < k_tiles) {
                decode_nvfp4_k32_to_smem(smem.stage.w_s[nxt] + phys_w_row * kStride + w_half * 32,
                                         rw, rs);
                *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + xt * kStride + xk * 8) = rx;
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[ni][i];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < count * 8; idx += 256) {
            const int col    = idx >> 3;
            const int k8     = (idx & 7) * 8;
            const int r0     = row_tile * 64 + k8;
            const int packed = s_packed[col];
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                if ((lane & 7) == 0) { atomicOr(prod_max + packed, kProdFlagHard); }
                continue;
            }
            const float* col_s = smem.out_s + col * kBM + k8;
            const float4 g0    = *reinterpret_cast<const float4*>(col_s);
            const float4 g1    = *reinterpret_cast<const float4*>(col_s + 4);
            const float4 u0    = *reinterpret_cast<const float4*>(col_s + 64);
            const float4 u1    = *reinterpret_cast<const float4*>(col_s + 68);
            const float inv    = s_inv_scale[col];
            const float ms     = mat.matrix_scale;
            float f;
            float4 o0, o1;
            if (__builtin_expect(try_hoist_gu_scale(inv, ms, is_mul, f), true)) {
                o0 = make_float4(eval_act_fast_safe(act_spec, g0.x * f, u0.x * f),
                                 eval_act_fast_safe(act_spec, g0.y * f, u0.y * f),
                                 eval_act_fast_safe(act_spec, g0.z * f, u0.z * f),
                                 eval_act_fast_safe(act_spec, g0.w * f, u0.w * f));
                o1 = make_float4(eval_act_fast_safe(act_spec, g1.x * f, u1.x * f),
                                 eval_act_fast_safe(act_spec, g1.y * f, u1.y * f),
                                 eval_act_fast_safe(act_spec, g1.z * f, u1.z * f),
                                 eval_act_fast_safe(act_spec, g1.w * f, u1.w * f));
            } else {
                o0 = make_float4(eval_act_fast_safe(act_spec, scale_gu_val(g0.x, inv, ms, is_mul),
                                                    scale_gu_val(u0.x, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.y, inv, ms, is_mul),
                                                    scale_gu_val(u0.y, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.z, inv, ms, is_mul),
                                                    scale_gu_val(u0.z, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.w, inv, ms, is_mul),
                                                    scale_gu_val(u0.w, inv, ms, is_mul)));
                o1 = make_float4(eval_act_fast_safe(act_spec, scale_gu_val(g1.x, inv, ms, is_mul),
                                                    scale_gu_val(u1.x, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.y, inv, ms, is_mul),
                                                    scale_gu_val(u1.y, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.z, inv, ms, is_mul),
                                                    scale_gu_val(u1.z, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.w, inv, ms, is_mul),
                                                    scale_gu_val(u1.w, inv, ms, is_mul)));
            }
            store_prod_fp16_k8_and_max(product_fp16, prod_max, packed, r0, intermediate, o0, o1,
                                       lane);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_bn32_v100(
    const std::uint16_t* __restrict__ prod_fp16, const unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, GroupedRoutingBuffers grp,
    bool is_mul, int hidden, int intermediate, float* __restrict__ routed_sum) {
    constexpr int kBM     = 128;
    constexpr int kBN     = 32;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;
    const int row_tiles   = hidden >> 7;
    const int k_tiles     = intermediate >> 6;
    const int a_stride    = intermediate >> 3;

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 36,864 B
            half x_s[2][kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 16,384 B
    } __shared__ smem;
    __shared__ int s_packed[kBN];
    __shared__ int s_tokens[kBN];
    __shared__ float s_coeff[kBN];
    __shared__ float s_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_work = grp.meta[0] * row_tiles;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 3;
    const int warp_n     = warp >> 2;

    const int w_row      = tid >> 1;
    const int w_half     = tid & 1;
    const int xt         = tid >> 3;
    const int xk         = tid & 7;
    const auto* a_h2     = reinterpret_cast<const uint4*>(prod_fp16);
    const int phys_w_row = v100_moe_w_row(w_row);
    const int phys_wr    = v100_moe_w_row(warp_m * 32 + qp * 8 + r);
    const int xr0        = warp_n * 16 + r;
    const int xr1        = warp_n * 16 + 8 + r;

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = work / row_tiles;
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);
        if (!mat.valid) { continue; }

        if (tid < kBN) {
            if (tid < count) {
                const int packed = p0 + tid;
                s_packed[tid]    = packed;
                s_tokens[tid]    = grp.sorted_tokens[packed];
                const float cval = grp.sorted_weights[packed];
                float f;
                std::uint8_t fb =
                    prod_flags_need_fallback(prod_max[packed], cval, mat.matrix_scale, is_mul) ? 1u
                                                                                               : 0u;
                if (__builtin_expect(fb != 0u, false)) { atomicExch(any_fb, 1u); }
                if (!try_hoist_dn_scale(kProdInvScale, cval, mat.matrix_scale, is_mul, f)) {
                    fb |= 2u;
                }
                s_coeff[tid] = cval;
                s_scale[tid] = f;
                s_fb[tid]    = fb;
            } else {
                s_packed[tid] = -1;
                s_tokens[tid] = 0;
                s_coeff[tid]  = 0.0f;
                s_scale[tid]  = 0.0f;
                s_fb[tid]     = 0u;
            }
        }
        __syncthreads();

        const int g_w_row = row_tile * kBM + w_row;
        const auto* w_code_row =
            mat.codes + static_cast<std::int64_t>(g_w_row) * (intermediate >> 1);
        const auto* x_ptr = (xt < count && !(s_fb[xt] & 1u))
                                ? (a_h2 + static_cast<std::int64_t>(s_packed[xt]) * a_stride)
                                : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                mat.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, intermediate)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx = x_ptr ? __ldg(x_ptr + xk) : uint4{};
        decode_nvfp4_k32_to_smem(smem.stage.w_s[0] + phys_w_row * kStride + w_half * 32, rw, rs);
        *reinterpret_cast<uint4*>(smem.stage.x_s[0] + xt * kStride + xk * 8) = rx;
        __syncthreads();

        float c[2][8]{};
        int cur = 0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            const int nxt = cur ^ 1;
            if (kt + 1 < k_tiles) {
                load_w(kt + 1, rw, rs);
                rx = x_ptr ? __ldg(x_ptr + (kt + 1) * 8 + xk) : uint4{};
            }

            const half* ws = smem.stage.w_s[cur];
            const half* xs = smem.stage.x_s[cur];
#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                const uint4 bv  = *reinterpret_cast<const uint4*>(ws + phys_wr * kStride + k8);
                const uint4 av0 = *reinterpret_cast<const uint4*>(xs + xr0 * kStride + k8);
                const uint4 av1 = *reinterpret_cast<const uint4*>(xs + xr1 * kStride + k8);
                volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
                volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
                volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
                volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
            }

            if (kt + 1 < k_tiles) {
                decode_nvfp4_k32_to_smem(smem.stage.w_s[nxt] + phys_w_row * kStride + w_half * 32,
                                         rw, rs);
                *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + xt * kStride + xk * 8) = rx;
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[ni][i];
            }
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 7;
            if (__builtin_expect((s_fb[col] & 1u) != 0u, false)) { continue; }
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            const float val =
                __builtin_expect((s_fb[col] & 2u) != 0u, false)
                    ? scale_dn_val(smem.out_s[e], kProdInvScale, mat.matrix_scale, s_coeff[col],
                                   is_mul)
                    : (smem.out_s[e] * s_scale[col]);
            atomicAdd(routed_sum + static_cast<std::int64_t>(s_tokens[col]) * hidden + out_r, val);
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Large-Batch Prefill (T > 512 + rs128 tail): BM=128, BN=64, BK=64 (2 CTAs/SM)
//    Reads jobs [job_offset .. job_offset + num_jobs - 1].
// ============================================================================
__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_bn64_v100(
    const std::uint16_t* __restrict__ x_fp16, const float* __restrict__ x_scale,
    const std::uint8_t* __restrict__ x_fallback, ExpertMatrixDeviceView bank,
    GroupedRoutingBuffers grp, int job_offset_idx, int job_count_idx, MoeActivationSpec act_spec,
    bool is_mul, int hidden, int intermediate, std::uint16_t* __restrict__ product_fp16,
    unsigned* __restrict__ prod_max) {
    constexpr int kBM     = 128;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;
    const int row_tiles   = intermediate >> 6;
    const int k_tiles     = hidden >> 6;
    const int x_stride    = hidden >> 3;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B (2 CTAs/SM in 96 KiB)
    } __shared__ smem;
    __shared__ int s_tokens[kBN];
    __shared__ int s_packed[kBN];
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int job_base   = (job_offset_idx >= 0) ? grp.meta[job_offset_idx] : 0;
    const int total_jobs = grp.meta[job_count_idx];
    const int total_work = total_jobs * row_tiles;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 1;
    const int warp_n     = warp >> 1;

    const int w_row      = tid >> 1;
    const int w_half     = tid & 1;
    const int xt0 = tid >> 3, xk0 = tid & 7;
    const int xt1 = (tid + 256) >> 3, xk1 = (tid + 256) & 7;
    const auto* x_h2     = reinterpret_cast<const uint4*>(x_fp16);
    const int phys_w_row = v100_moe_w_row(w_row);
    const int phys_wr0   = v100_moe_w_row(warp_m * 64 + qp * 8 + r);
    const int phys_wr1   = v100_moe_w_row(warp_m * 64 + 32 + qp * 8 + r);

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = job_base + (work / row_tiles);
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = p0 + tid;
                const int tok    = grp.sorted_tokens[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = tok;
                s_inv_scale[tid] = inverse_pow2(x_scale[tok]);
                s_fb[tid]        = x_fallback[tok];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 8; idx += 256) {
                const int col = idx >> 3;
                const int k8  = (idx & 7) * 8;
                *reinterpret_cast<uint4*>(product_fp16 +
                                          static_cast<std::int64_t>(s_packed[col]) * intermediate +
                                          row_tile * 64 + k8) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            continue;
        }

        const int g_w_row =
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + intermediate);
        const auto* w_code_row = mat.codes + static_cast<std::int64_t>(g_w_row) * (hidden >> 1);
        const auto* x_ptr0 = (xt0 < count && !s_fb[xt0])
                                 ? (x_h2 + static_cast<std::int64_t>(s_tokens[xt0]) * x_stride)
                                 : nullptr;
        const auto* x_ptr1 = (xt1 < count && !s_fb[xt1])
                                 ? (x_h2 + static_cast<std::int64_t>(s_tokens[xt1]) * x_stride)
                                 : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                mat.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, hidden)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + xk0) : uint4{};
        uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + xk1) : uint4{};

        float c[2][2][8]{};
        for (int kt = 0; kt < k_tiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.stage.w_s + phys_w_row * kStride + w_half * 32, rw, rs);
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt0 * kStride + xk0 * 8) = rx0;
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt1 * kStride + xk1 * 8) = rx1;
            __syncthreads();

            if (kt + 1 < k_tiles) {
                load_w(kt + 1, rw, rs);
                const int nk = (kt + 1) * 8;
                rx0          = x_ptr0 ? __ldg(x_ptr0 + nk + xk0) : uint4{};
                rx1          = x_ptr1 ? __ldg(x_ptr1 + nk + xk1) : uint4{};
            }

            const half* ws0 = smem.stage.w_s + phys_wr0 * kStride;
            const half* ws1 = smem.stage.w_s + phys_wr1 * kStride;
            const half* xs0 = smem.stage.x_s + (warp_n * 16 + r) * kStride;
            const half* xs1 = smem.stage.x_s + (warp_n * 16 + 8 + r) * kStride;
            uint4 bv[2][2], av[2][2];
            bv[0][0] = *reinterpret_cast<const uint4*>(ws0);
            bv[0][1] = *reinterpret_cast<const uint4*>(ws1);
            av[0][0] = *reinterpret_cast<const uint4*>(xs0);
            av[0][1] = *reinterpret_cast<const uint4*>(xs1);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int ci = s & 1;
                const int ni = ci ^ 1;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int n_i = 0; n_i < 2; ++n_i) {
                        volta_qpn_mma(c[mi][n_i], av[ci][n_i].x, av[ci][n_i].y, bv[ci][mi].x,
                                      bv[ci][mi].y);
                    }
                }
                if (s + 1 < 8) {
                    const int off = (s + 1) * 8;
                    bv[ni][0]     = *reinterpret_cast<const uint4*>(ws0 + off);
                    bv[ni][1]     = *reinterpret_cast<const uint4*>(ws1 + off);
                    av[ni][0]     = *reinterpret_cast<const uint4*>(xs0 + off);
                    av[ni][1]     = *reinterpret_cast<const uint4*>(xs1 + off);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int n_i = 0; n_i < 2; ++n_i) {
                        volta_qpn_mma(c[mi][n_i], av[ci][n_i].z, av[ci][n_i].w, bv[ci][mi].z,
                                      bv[ci][mi].w);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                    smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < count * 8; idx += 256) {
            const int col    = idx >> 3;
            const int k8     = (idx & 7) * 8;
            const int r0     = row_tile * 64 + k8;
            const int packed = s_packed[col];
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                if ((lane & 7) == 0) { atomicOr(prod_max + packed, kProdFlagHard); }
                continue;
            }
            const float* col_s = smem.out_s + col * kBM + k8;
            const float4 g0    = *reinterpret_cast<const float4*>(col_s);
            const float4 g1    = *reinterpret_cast<const float4*>(col_s + 4);
            const float4 u0    = *reinterpret_cast<const float4*>(col_s + 64);
            const float4 u1    = *reinterpret_cast<const float4*>(col_s + 68);
            const float inv    = s_inv_scale[col];
            const float ms     = mat.matrix_scale;
            float f;
            float4 o0, o1;
            if (__builtin_expect(try_hoist_gu_scale(inv, ms, is_mul, f), true)) {
                o0 = make_float4(eval_act_fast_safe(act_spec, g0.x * f, u0.x * f),
                                 eval_act_fast_safe(act_spec, g0.y * f, u0.y * f),
                                 eval_act_fast_safe(act_spec, g0.z * f, u0.z * f),
                                 eval_act_fast_safe(act_spec, g0.w * f, u0.w * f));
                o1 = make_float4(eval_act_fast_safe(act_spec, g1.x * f, u1.x * f),
                                 eval_act_fast_safe(act_spec, g1.y * f, u1.y * f),
                                 eval_act_fast_safe(act_spec, g1.z * f, u1.z * f),
                                 eval_act_fast_safe(act_spec, g1.w * f, u1.w * f));
            } else {
                o0 = make_float4(eval_act_fast_safe(act_spec, scale_gu_val(g0.x, inv, ms, is_mul),
                                                    scale_gu_val(u0.x, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.y, inv, ms, is_mul),
                                                    scale_gu_val(u0.y, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.z, inv, ms, is_mul),
                                                    scale_gu_val(u0.z, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.w, inv, ms, is_mul),
                                                    scale_gu_val(u0.w, inv, ms, is_mul)));
                o1 = make_float4(eval_act_fast_safe(act_spec, scale_gu_val(g1.x, inv, ms, is_mul),
                                                    scale_gu_val(u1.x, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.y, inv, ms, is_mul),
                                                    scale_gu_val(u1.y, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.z, inv, ms, is_mul),
                                                    scale_gu_val(u1.z, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.w, inv, ms, is_mul),
                                                    scale_gu_val(u1.w, inv, ms, is_mul)));
            }
            store_prod_fp16_k8_and_max(product_fp16, prod_max, packed, r0, intermediate, o0, o1,
                                       lane);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_bn64_v100(
    const std::uint16_t* __restrict__ prod_fp16, const unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, GroupedRoutingBuffers grp,
    int job_offset_idx, int job_count_idx, bool is_mul, int hidden, int intermediate,
    float* __restrict__ routed_sum) {
    constexpr int kBM     = 128;
    constexpr int kBN     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;
    const int row_tiles   = hidden >> 7;
    const int k_tiles     = intermediate >> 6;
    const int a_stride    = intermediate >> 3;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B
    } __shared__ smem;
    __shared__ int s_packed[kBN];
    __shared__ int s_tokens[kBN];
    __shared__ float s_coeff[kBN];
    __shared__ float s_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int job_base   = (job_offset_idx >= 0) ? grp.meta[job_offset_idx] : 0;
    const int total_jobs = grp.meta[job_count_idx];
    const int total_work = total_jobs * row_tiles;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 1;
    const int warp_n     = warp >> 1;

    const int w_row      = tid >> 1;
    const int w_half     = tid & 1;
    const int xt0 = tid >> 3, xk0 = tid & 7;
    const int xt1 = (tid + 256) >> 3, xk1 = (tid + 256) & 7;
    const auto* a_h2     = reinterpret_cast<const uint4*>(prod_fp16);
    const int phys_w_row = v100_moe_w_row(w_row);
    const int phys_wr0   = v100_moe_w_row(warp_m * 64 + qp * 8 + r);
    const int phys_wr1   = v100_moe_w_row(warp_m * 64 + 32 + qp * 8 + r);

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = job_base + (work / row_tiles);
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);
        if (!mat.valid) { continue; }

        if (tid < kBN) {
            if (tid < count) {
                const int packed = p0 + tid;
                s_packed[tid]    = packed;
                s_tokens[tid]    = grp.sorted_tokens[packed];
                const float cval = grp.sorted_weights[packed];
                float f;
                std::uint8_t fb =
                    prod_flags_need_fallback(prod_max[packed], cval, mat.matrix_scale, is_mul) ? 1u
                                                                                               : 0u;
                if (__builtin_expect(fb != 0u, false)) { atomicExch(any_fb, 1u); }
                if (!try_hoist_dn_scale(kProdInvScale, cval, mat.matrix_scale, is_mul, f)) {
                    fb |= 2u;
                }
                s_coeff[tid] = cval;
                s_scale[tid] = f;
                s_fb[tid]    = fb;
            } else {
                s_packed[tid] = -1;
                s_tokens[tid] = 0;
                s_coeff[tid]  = 0.0f;
                s_scale[tid]  = 0.0f;
                s_fb[tid]     = 0u;
            }
        }
        __syncthreads();

        const int g_w_row = row_tile * kBM + w_row;
        const auto* w_code_row =
            mat.codes + static_cast<std::int64_t>(g_w_row) * (intermediate >> 1);
        const auto* x_ptr0 = (xt0 < count && !(s_fb[xt0] & 1u))
                                 ? (a_h2 + static_cast<std::int64_t>(s_packed[xt0]) * a_stride)
                                 : nullptr;
        const auto* x_ptr1 = (xt1 < count && !(s_fb[xt1] & 1u))
                                 ? (a_h2 + static_cast<std::int64_t>(s_packed[xt1]) * a_stride)
                                 : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                mat.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, intermediate)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + xk0) : uint4{};
        uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + xk1) : uint4{};

        float c[2][2][8]{};
        for (int kt = 0; kt < k_tiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.stage.w_s + phys_w_row * kStride + w_half * 32, rw, rs);
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt0 * kStride + xk0 * 8) = rx0;
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt1 * kStride + xk1 * 8) = rx1;
            __syncthreads();

            if (kt + 1 < k_tiles) {
                load_w(kt + 1, rw, rs);
                const int nk = (kt + 1) * 8;
                rx0          = x_ptr0 ? __ldg(x_ptr0 + nk + xk0) : uint4{};
                rx1          = x_ptr1 ? __ldg(x_ptr1 + nk + xk1) : uint4{};
            }

            const half* ws0 = smem.stage.w_s + phys_wr0 * kStride;
            const half* ws1 = smem.stage.w_s + phys_wr1 * kStride;
            const half* xs0 = smem.stage.x_s + (warp_n * 16 + r) * kStride;
            const half* xs1 = smem.stage.x_s + (warp_n * 16 + 8 + r) * kStride;
            uint4 bv[2][2], av[2][2];
            bv[0][0] = *reinterpret_cast<const uint4*>(ws0);
            bv[0][1] = *reinterpret_cast<const uint4*>(ws1);
            av[0][0] = *reinterpret_cast<const uint4*>(xs0);
            av[0][1] = *reinterpret_cast<const uint4*>(xs1);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int ci = s & 1;
                const int ni = ci ^ 1;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int n_i = 0; n_i < 2; ++n_i) {
                        volta_qpn_mma(c[mi][n_i], av[ci][n_i].x, av[ci][n_i].y, bv[ci][mi].x,
                                      bv[ci][mi].y);
                    }
                }
                if (s + 1 < 8) {
                    const int off = (s + 1) * 8;
                    bv[ni][0]     = *reinterpret_cast<const uint4*>(ws0 + off);
                    bv[ni][1]     = *reinterpret_cast<const uint4*>(ws1 + off);
                    av[ni][0]     = *reinterpret_cast<const uint4*>(xs0 + off);
                    av[ni][1]     = *reinterpret_cast<const uint4*>(xs1 + off);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int n_i = 0; n_i < 2; ++n_i) {
                        volta_qpn_mma(c[mi][n_i], av[ci][n_i].z, av[ci][n_i].w, bv[ci][mi].z,
                                      bv[ci][mi].w);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                    smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
                }
            }
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 7;
            if (__builtin_expect((s_fb[col] & 1u) != 0u, false)) { continue; }
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            const float val =
                __builtin_expect((s_fb[col] & 2u) != 0u, false)
                    ? scale_dn_val(smem.out_s[e], kProdInvScale, mat.matrix_scale, s_coeff[col],
                                   is_mul)
                    : (smem.out_s[e] * s_scale[col]);
            atomicAdd(routed_sum + static_cast<std::int64_t>(s_tokens[col]) * hidden + out_r, val);
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Wide-Batch Prefill (T > 2048): Role-Split 4+4 Warp-Specialized 128x128 Ring HMMA
//    Big jobs (count > 64) in job_*[0..n_big-1], small tail (1..64) in job_*[n_big..n_big+n_small-1].
// ============================================================================
__global__ void split_jobs_rs128_kernel(GroupedRoutingBuffers grp, std::int32_t experts) {
    if (threadIdx.x != 0) { return; }
    int n_big = 0;
    for (int e = 0; e < experts; ++e) {
        const int c     = grp.counts[e];
        const int off   = grp.offsets[e];
        const int full  = c >> 7;
        const int rem   = c & 127;
        const int nb    = full + (rem > 64 ? 1 : 0);
        for (int j = 0; j < nb; ++j) {
            const int st             = j * 128;
            grp.job_experts[n_big]   = e;
            grp.job_starts[n_big]    = off + st;
            grp.job_counts[n_big]    = min(128, c - st);
            ++n_big;
        }
    }
    int n_small = 0;
    for (int e = 0; e < experts; ++e) {
        const int c    = grp.counts[e];
        const int off  = grp.offsets[e];
        const int full = c >> 7;
        const int rem  = c & 127;
        if (rem > 0 && rem <= 64) {
            const int idx          = n_big + n_small;
            grp.job_experts[idx]   = e;
            grp.job_starts[idx]    = off + full * 128;
            grp.job_counts[idx]    = rem;
            ++n_small;
        }
    }
    grp.meta[4] = n_big;
    grp.meta[5] = n_small;
}

struct MoERs128Storage {
    static constexpr int kBM   = 128;
    static constexpr int kBN   = 128;
    static constexpr int kALd  = kBM + 2;
    static constexpr int kBLd  = kBN + 2;
    static constexpr int kABuf = 4 * kALd;
    static constexpr int kBBuf = 4 * kBLd;
    static constexpr int kBufs = 4;
    static constexpr int kCLd  = kBM + 8;
    union alignas(16) {
        struct {
            uint4 As[kBufs * kABuf];
            uint4 Bs[kBufs * kBBuf];
        } ring;
        float Cs[kBN * kCLd];
    };
    alignas(16) int s_tokens[kBN];
    alignas(16) int s_packed[kBN];
    alignas(16) float s_coeff[kBN];
    alignas(16) float s_inv_scale[kBN];
    alignas(16) float s_scale[kBN];
    alignas(16) std::uint8_t s_fb[kBN];
};

static_assert(sizeof(MoERs128Storage) <= 96 * 1024);

__device__ __forceinline__ void decode_nvfp4_k32_to_ring(uint4* a_dst, int k_ld, uint4 w4,
                                                         std::uint16_t sc16) noexcept {
    const half2 sc0 = v100_fp8_pair_to_half2(sc16 & 255u, sc16 & 255u);
    const half2 sc1 = v100_fp8_pair_to_half2((sc16 >> 8) & 255u, (sc16 >> 8) & 255u);
    __align__(16) half2 h[4];
    v100_nvfp4_word_to_half2x4(w4.x, sc0, h);
    a_dst[0 * k_ld] = *reinterpret_cast<const uint4*>(h);
    v100_nvfp4_word_to_half2x4(w4.y, sc0, h);
    a_dst[1 * k_ld] = *reinterpret_cast<const uint4*>(h);
    v100_nvfp4_word_to_half2x4(w4.z, sc1, h);
    a_dst[2 * k_ld] = *reinterpret_cast<const uint4*>(h);
    v100_nvfp4_word_to_half2x4(w4.w, sc1, h);
    a_dst[3 * k_ld] = *reinterpret_cast<const uint4*>(h);
}

template <bool GateUp>
__global__ __launch_bounds__(256, 1) void grouped_prefill_rs128_v100(
    const std::uint16_t* __restrict__ act_fp16, const float* __restrict__ act_scale,
    const std::uint8_t* __restrict__ act_fallback, const unsigned* __restrict__ prod_max_in,
    ExpertMatrixDeviceView bank, GroupedRoutingBuffers grp, MoeActivationSpec act_spec, bool is_mul,
    int hidden, int intermediate, std::uint16_t* __restrict__ product_fp16_out,
    unsigned* __restrict__ prod_max_out, unsigned* __restrict__ any_fb,
    float* __restrict__ routed_sum) {
    constexpr int kBM   = MoERs128Storage::kBM;
    constexpr int kBN   = MoERs128Storage::kBN;
    constexpr int kALd  = MoERs128Storage::kALd;
    constexpr int kBLd  = MoERs128Storage::kBLd;
    constexpr int kABuf = MoERs128Storage::kABuf;
    constexpr int kBBuf = MoERs128Storage::kBBuf;
    constexpr int kCLd  = MoERs128Storage::kCLd;

    const int k_dim     = GateUp ? hidden : intermediate;
    const int k_pairs   = k_dim >> 6; // k_dim / 64 (each pair = 2 K=32 steps)
    const int row_tiles = GateUp ? (intermediate >> 6) : (hidden >> 7);
    const int a_stride  = k_dim >> 3;

    const int total_jobs = grp.meta[4];
    const int work       = static_cast<int>(blockIdx.x);
    if (work >= total_jobs * row_tiles) { return; }

    extern __shared__ __align__(16) unsigned char raw_smem[];
    auto& smem = *reinterpret_cast<MoERs128Storage*>(raw_smem);

    const int job      = work / row_tiles;
    const int row_tile = work % row_tiles;
    const int expert   = grp.job_experts[job];
    const int p0       = grp.job_starts[job];
    const int count    = grp.job_counts[job];
    const auto mat     = resolve_expert_matrix(bank, expert);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (!mat.valid) {
        if constexpr (GateUp) {
            for (int idx = tid; idx < count * 8; idx += 256) {
                const int col = idx >> 3;
                const int k8  = (idx & 7) * 8;
                *reinterpret_cast<uint4*>(product_fp16_out +
                                          static_cast<std::int64_t>(p0 + col) * intermediate +
                                          row_tile * 64 + k8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }

    if (tid < kBN) {
        if (tid < count) {
            const int packed   = p0 + tid;
            const int tok      = grp.sorted_tokens[packed];
            smem.s_packed[tid] = packed;
            smem.s_tokens[tid] = tok;
            if constexpr (GateUp) {
                smem.s_inv_scale[tid] = inverse_pow2(act_scale[tok]);
                smem.s_fb[tid]        = act_fallback[tok] ? 1u : 0u;
            } else {
                const float cval = grp.sorted_weights[packed];
                float f;
                std::uint8_t fb =
                    prod_flags_need_fallback(prod_max_in[packed], cval, mat.matrix_scale, is_mul)
                        ? 1u
                        : 0u;
                if (__builtin_expect(fb != 0u, false)) { atomicExch(any_fb, 1u); }
                if (!try_hoist_dn_scale(kProdInvScale, cval, mat.matrix_scale, is_mul, f)) {
                    fb |= 2u;
                }
                smem.s_coeff[tid] = cval;
                smem.s_scale[tid] = f;
                smem.s_fb[tid]    = fb;
            }
        } else {
            smem.s_packed[tid] = -1;
            smem.s_tokens[tid] = 0;
            smem.s_fb[tid]     = 0u;
            if constexpr (GateUp) {
                smem.s_inv_scale[tid] = 0.0f;
            } else {
                smem.s_coeff[tid] = 0.0f;
                smem.s_scale[tid] = 0.0f;
            }
        }
    }
    __syncthreads();

    const int wm  = warp & 1;
    const int wn  = (warp >> 1) & 1;
    const int qp  = (lane >> 2) & 3;
    const int hi  = (lane >> 4) & 1;
    const int pos = (lane & 3) + 4 * hi;
    const int qm  = qp & 1;
    const int qn  = qp >> 1;
    const int nin = (warp < 4) ? min(4, max(0, (count - wn * 64 + 15) >> 4)) : 0;

    const uint4* const a0 =
        (warp < 4) ? (smem.ring.As + v100_moe_w_row(wm * 64 + qm * 8 + pos)) : nullptr;
    const uint4* const b0 =
        (warp < 4) ? (smem.ring.Bs + v100_moe_w_row(wn * 64 + qn * 8 + pos)) : nullptr;

    const int ts     = tid - 128;
    const int w_row0 = ts >> 1;
    const int w_row1 = w_row0 + 64;
    const int w_half = ts & 1;
    const int gw0    = GateUp ? (row_tile * 64 + w_row0) : (row_tile * kBM + w_row0);
    const int gw1    = GateUp ? (row_tile * 64 + w_row0 + intermediate) : (row_tile * kBM + w_row1);
    const auto* const w_code_row0 =
        (warp >= 4) ? (mat.codes + static_cast<std::int64_t>(gw0) * (k_dim >> 1)) : nullptr;
    const auto* const w_code_row1 =
        (warp >= 4) ? (mat.codes + static_cast<std::int64_t>(gw1) * (k_dim >> 1)) : nullptr;
    uint4* const a_dst0 = (warp >= 4) ? (smem.ring.As + v100_moe_w_row(w_row0)) : nullptr;
    uint4* const a_dst1 = (warp >= 4) ? (a_dst0 + 64) : nullptr;
    const int x_t0      = ts >> 3;
    const int x_k8      = ts & 7;
    const int x_sub     = x_k8 >> 2;
    const int x_lc      = x_k8 & 3;
    uint4* const b_dst_base =
        (warp >= 4) ? (smem.ring.Bs + x_lc * kBLd + v100_moe_w_row(x_t0)) : nullptr;
    const uint4* x_ptrs[8];
    if (warp >= 4) {
        const auto* act_u4 = reinterpret_cast<const uint4*>(act_fp16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = x_t0 + 16 * j;
            if (col < count && !(smem.s_fb[col] & 1u)) {
                const int idx = GateUp ? smem.s_tokens[col] : smem.s_packed[col];
                x_ptrs[j]     = act_u4 + static_cast<std::int64_t>(idx) * a_stride + x_k8;
            } else {
                x_ptrs[j] = nullptr;
            }
        }
    }

    auto stage_pair = [&](int s0, int p_base) {
        const int g0            = s0 * 2 + w_half * 2;
        const uint4 rw0         = __ldg(reinterpret_cast<const uint4*>(w_code_row0 + g0 * 8));
        const std::uint16_t rs0 = __ldg(reinterpret_cast<const std::uint16_t*>(
            mat.scales + common::nvfp4_scale_byte_offset(gw0, g0, k_dim)));
        const uint4 rw1         = __ldg(reinterpret_cast<const uint4*>(w_code_row1 + g0 * 8));
        const std::uint16_t rs1 = __ldg(reinterpret_cast<const std::uint16_t*>(
            mat.scales + common::nvfp4_scale_byte_offset(gw1, g0, k_dim)));

        const int x_off = s0 * 4;
        uint4 xb[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xb[j] = x_ptrs[j] ? __ldg(x_ptrs[j] + x_off) : make_uint4(0u, 0u, 0u, 0u);
        }

        decode_nvfp4_k32_to_ring(a_dst0 + (p_base + w_half) * kABuf, kALd, rw0, rs0);
        decode_nvfp4_k32_to_ring(a_dst1 + (p_base + w_half) * kABuf, kALd, rw1, rs1);

        uint4* b_dst = b_dst_base + (p_base + x_sub) * kBBuf;
#pragma unroll
        for (int j = 0; j < 8; ++j) { b_dst[16 * j] = xb[j]; }
    };

    float acc[4][4][8];
    if (warp < 4) {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0f; }
            }
        }
    } else {
        stage_pair(0, 0);
    }
    __syncthreads();

    if (count >= 113) {
#pragma unroll 1
        for (int pair = 0; pair < k_pairs; ++pair) {
            if (warp < 4) {
                const int c_base  = (pair & 1) * 2;
                const uint4* a_p0 = a0 + c_base * kABuf;
                const uint4* b_p0 = b0 + c_base * kBBuf;
                const uint4* a_p1 = a_p0 + kABuf;
                const uint4* b_p1 = b_p0 + kBBuf;
                uint4 fa[2][4], fb[2][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    fa[0][i] = a_p0[i * 16];
                    fb[0][i] = b_p0[i * 16];
                }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int cur = ks & 1;
                    const int nxt = cur ^ 1;
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
#pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            volta_qpn_mma(acc[im][in], fa[cur][im].x, fa[cur][im].y, fb[cur][in].x,
                                          fb[cur][in].y);
                        }
                    }
                    if (ks + 1 < 8) {
                        const int nks     = ks + 1;
                        const uint4* a_ns = (nks < 4 ? a_p0 : a_p1) + (nks & 3) * kALd;
                        const uint4* b_ns = (nks < 4 ? b_p0 : b_p1) + (nks & 3) * kBLd;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[nxt][i] = a_ns[i * 16];
                            fb[nxt][i] = b_ns[i * 16];
                        }
                    }
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
#pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            volta_qpn_mma(acc[im][in], fa[cur][im].z, fa[cur][im].w, fb[cur][in].z,
                                          fb[cur][in].w);
                        }
                    }
                }
            } else if (pair + 1 < k_pairs) {
                stage_pair((pair + 1) * 2, ((pair & 1) ^ 1) * 2);
            }
            __syncthreads();
        }
    } else {
#pragma unroll 1
        for (int pair = 0; pair < k_pairs; ++pair) {
            if (warp < 4) {
                const int c_base = (pair & 1) * 2;
                if (nin == 4) {
                    const uint4* a_p0 = a0 + c_base * kABuf;
                    const uint4* b_p0 = b0 + c_base * kBBuf;
                    const uint4* a_p1 = a_p0 + kABuf;
                    const uint4* b_p1 = b_p0 + kBBuf;
                    uint4 fa[2][4], fb[2][4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fa[0][i] = a_p0[i * 16];
                        fb[0][i] = b_p0[i * 16];
                    }
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int cur = ks & 1;
                        const int nxt = cur ^ 1;
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                volta_qpn_mma(acc[im][in], fa[cur][im].x, fa[cur][im].y,
                                              fb[cur][in].x, fb[cur][in].y);
                            }
                        }
                        if (ks + 1 < 8) {
                            const int nks     = ks + 1;
                            const uint4* a_ns = (nks < 4 ? a_p0 : a_p1) + (nks & 3) * kALd;
                            const uint4* b_ns = (nks < 4 ? b_p0 : b_p1) + (nks & 3) * kBLd;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                fa[nxt][i] = a_ns[i * 16];
                                fb[nxt][i] = b_ns[i * 16];
                            }
                        }
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                volta_qpn_mma(acc[im][in], fa[cur][im].z, fa[cur][im].w,
                                              fb[cur][in].z, fb[cur][in].w);
                            }
                        }
                    }
                } else if (nin > 0) {
                    const uint4* a_p0 = a0 + c_base * kABuf;
                    const uint4* b_p0 = b0 + c_base * kBBuf;
                    const uint4* a_p1 = a_p0 + kABuf;
                    const uint4* b_p1 = b_p0 + kBBuf;
                    uint4 fa[2][4], fb[2][3];
#pragma unroll
                    for (int i = 0; i < 4; ++i) { fa[0][i] = a_p0[i * 16]; }
#pragma unroll
                    for (int i = 0; i < 3; ++i) { fb[0][i] = b_p0[i * 16]; }
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int cur = ks & 1;
                        const int nxt = cur ^ 1;
#pragma unroll
                        for (int in = 0; in < 3; ++in) {
                            if (in < nin) {
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    volta_qpn_mma(acc[im][in], fa[cur][im].x, fa[cur][im].y,
                                                  fb[cur][in].x, fb[cur][in].y);
                                }
                            }
                        }
                        if (ks + 1 < 8) {
                            const int nks     = ks + 1;
                            const uint4* a_ns = (nks < 4 ? a_p0 : a_p1) + (nks & 3) * kALd;
                            const uint4* b_ns = (nks < 4 ? b_p0 : b_p1) + (nks & 3) * kBLd;
#pragma unroll
                            for (int i = 0; i < 4; ++i) { fa[nxt][i] = a_ns[i * 16]; }
#pragma unroll
                            for (int i = 0; i < 3; ++i) { fb[nxt][i] = b_ns[i * 16]; }
                        }
#pragma unroll
                        for (int in = 0; in < 3; ++in) {
                            if (in < nin) {
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    volta_qpn_mma(acc[im][in], fa[cur][im].z, fa[cur][im].w,
                                                  fb[cur][in].z, fb[cur][in].w);
                                }
                            }
                        }
                    }
                }
            } else if (pair + 1 < k_pairs) {
                stage_pair((pair + 1) * 2, ((pair & 1) ^ 1) * 2);
            }
            __syncthreads();
        }
    }

    if (warp < 4) {
        const int row_a = (lane & 1) | (4 * hi);
        const int col_a = 2 * ((lane >> 1) & 1);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            if (in < nin) {
#pragma unroll
                for (int im = 0; im < 4; ++im) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r           = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                        const int c           = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                        smem.Cs[c * kCLd + r] = acc[im][in][e];
                    }
                }
            }
        }
    }
    __syncthreads();

    if constexpr (GateUp) {
        for (int idx = tid; idx < count * 8; idx += 256) {
            const int col    = idx >> 3;
            const int k8     = (idx & 7) * 8;
            const int r0     = row_tile * 64 + k8;
            const int packed = smem.s_packed[col];
            if (__builtin_expect(smem.s_fb[col] != 0u, false)) {
                if ((lane & 7) == 0) { atomicOr(prod_max_out + packed, kProdFlagHard); }
                continue;
            }
            const float* col_s = smem.Cs + col * kCLd + k8;
            const float4 g0    = *reinterpret_cast<const float4*>(col_s);
            const float4 g1    = *reinterpret_cast<const float4*>(col_s + 4);
            const float4 u0    = *reinterpret_cast<const float4*>(col_s + 64);
            const float4 u1    = *reinterpret_cast<const float4*>(col_s + 68);
            const float inv    = smem.s_inv_scale[col];
            const float ms     = mat.matrix_scale;
            float f;
            float4 o0, o1;
            if (__builtin_expect(try_hoist_gu_scale(inv, ms, is_mul, f), true)) {
                o0 = make_float4(eval_act_fast_safe(act_spec, g0.x * f, u0.x * f),
                                 eval_act_fast_safe(act_spec, g0.y * f, u0.y * f),
                                 eval_act_fast_safe(act_spec, g0.z * f, u0.z * f),
                                 eval_act_fast_safe(act_spec, g0.w * f, u0.w * f));
                o1 = make_float4(eval_act_fast_safe(act_spec, g1.x * f, u1.x * f),
                                 eval_act_fast_safe(act_spec, g1.y * f, u1.y * f),
                                 eval_act_fast_safe(act_spec, g1.z * f, u1.z * f),
                                 eval_act_fast_safe(act_spec, g1.w * f, u1.w * f));
            } else {
                o0 = make_float4(eval_act_fast_safe(act_spec, scale_gu_val(g0.x, inv, ms, is_mul),
                                                    scale_gu_val(u0.x, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.y, inv, ms, is_mul),
                                                    scale_gu_val(u0.y, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.z, inv, ms, is_mul),
                                                    scale_gu_val(u0.z, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g0.w, inv, ms, is_mul),
                                                    scale_gu_val(u0.w, inv, ms, is_mul)));
                o1 = make_float4(eval_act_fast_safe(act_spec, scale_gu_val(g1.x, inv, ms, is_mul),
                                                    scale_gu_val(u1.x, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.y, inv, ms, is_mul),
                                                    scale_gu_val(u1.y, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.z, inv, ms, is_mul),
                                                    scale_gu_val(u1.z, inv, ms, is_mul)),
                                 eval_act_fast_safe(act_spec, scale_gu_val(g1.w, inv, ms, is_mul),
                                                    scale_gu_val(u1.w, inv, ms, is_mul)));
            }
            store_prod_fp16_k8_and_max(product_fp16_out, prod_max_out, packed, r0, intermediate, o0,
                                       o1, lane);
        }
    } else {
        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 7;
            if (__builtin_expect((smem.s_fb[col] & 1u) != 0u, false)) { continue; }
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            const float val =
                __builtin_expect((smem.s_fb[col] & 2u) != 0u, false)
                    ? scale_dn_val(smem.Cs[col * kCLd + rr], kProdInvScale, mat.matrix_scale,
                                   smem.s_coeff[col], is_mul)
                    : (smem.Cs[col * kCLd + rr] * smem.s_scale[col]);
            atomicAdd(routed_sum + static_cast<std::int64_t>(smem.s_tokens[col]) * hidden + out_r,
                      val);
        }
    }
}

// ============================================================================
// 7. Cold Lossless FP64 Fallback (early-exits in 1 global load on 100% of real LLM layers)
// ============================================================================
__global__ __launch_bounds__(256, 2) void grouped_down_fallback_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const unsigned* __restrict__ prod_max,
    const unsigned* __restrict__ any_fb, ExpertMatrixDeviceView gate_up_bank,
    ExpertMatrixDeviceView down_bank, GroupedRoutingBuffers grp, MoeActivationSpec act_spec,
    bool is_mul_gu, bool is_mul_dn, int experts, int hidden, int intermediate,
    float* __restrict__ det_contrib, float* __restrict__ routed_sum) {
    if (__builtin_expect(*any_fb == 0u, true)) { return; }
    extern __shared__ double s_prod[];
    const int total_packed = grp.meta[1];
    const int tid          = static_cast<int>(threadIdx.x);

    for (int packed = static_cast<int>(blockIdx.x); packed < total_packed;
         packed += static_cast<int>(gridDim.x)) {
        const unsigned flags = prod_max[packed];
        if ((flags & (kProdFlagHard | kProdFlagTiny)) == 0u &&
            !((flags & kProdFlagNormal) == 0u && (flags & kProdFlagMidSmall) != 0u)) {
            continue;
        }
        int lo = 0, hi = experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (grp.offsets[mid] <= packed) { lo = mid; }
            else { hi = mid; }
        }
        const int expert  = lo;
        const float coeff = grp.sorted_weights[packed];
        const auto dn_w   = resolve_expert_matrix(down_bank, expert);
        const auto gu_w   = resolve_expert_matrix(gate_up_bank, expert);
        if (!dn_w.valid || !gu_w.valid) {
            if (det_contrib != nullptr) {
                const int assign = grp.sorted_assign[packed];
                for (int out_r = tid; out_r < hidden; out_r += 256) {
                    det_contrib[static_cast<std::int64_t>(assign) * hidden + out_r] = 0.0f;
                }
            }
            continue;
        }
        if (!prod_flags_need_fallback(flags, coeff, dn_w.matrix_scale, is_mul_dn)) { continue; }

        const int tok    = grp.sorted_tokens[packed];
        const int assign = grp.sorted_assign[packed];
        const auto* xb   = x_bf16 + static_cast<std::int64_t>(tok) * hidden;
        const double gu_factor =
            is_mul_gu ? static_cast<double>(gu_w.matrix_scale)
                      : (1.0 / static_cast<double>(gu_w.matrix_scale));

        for (int out_r = tid; out_r < intermediate; out_r += 256) {
            double g_acc = 0.0, u_acc = 0.0;
            for (int g = 0; g < (hidden >> 4); ++g) {
                const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16));
                const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16 + 8));
                const uint2 gw = __ldg(reinterpret_cast<const uint2*>(
                    gu_w.codes + static_cast<std::int64_t>(out_r) * (hidden >> 1) + g * 8));
                const auto gs = static_cast<std::uint8_t>(
                    gu_w.scales[common::nvfp4_scale_byte_offset(out_r, g, hidden)]);
                g_acc = dot_bf16_k16_f64(g_acc, gw.x, gw.y, gs, x0, x1);
                const uint2 uw = __ldg(reinterpret_cast<const uint2*>(
                    gu_w.codes + static_cast<std::int64_t>(out_r + intermediate) * (hidden >> 1) +
                    g * 8));
                const auto us = static_cast<std::uint8_t>(
                    gu_w.scales[common::nvfp4_scale_byte_offset(out_r + intermediate, g, hidden)]);
                u_acc = dot_bf16_k16_f64(u_acc, uw.x, uw.y, us, x0, x1);
            }
            s_prod[out_r] = eval_act_f64(act_spec, g_acc * gu_factor, u_acc * gu_factor);
        }
        __syncthreads();

        const double dn_factor =
            is_mul_dn ? (static_cast<double>(coeff) * static_cast<double>(dn_w.matrix_scale))
                      : (static_cast<double>(coeff) / static_cast<double>(dn_w.matrix_scale));
        for (int out_r = tid; out_r < hidden; out_r += 256) {
            double val = 0.0;
            for (int g = 0; g < (intermediate >> 4); ++g) {
                const uint2 dw = __ldg(reinterpret_cast<const uint2*>(
                    dn_w.codes + static_cast<std::int64_t>(out_r) * (intermediate >> 1) + g * 8));
                const auto ds = static_cast<std::uint8_t>(
                    dn_w.scales[common::nvfp4_scale_byte_offset(out_r, g, intermediate)]);
                val = dot_fp64_k16_f64(val, dw, ds, s_prod + g * 16);
            }
            const float out_val = static_cast<float>(val * dn_factor);
            if (det_contrib != nullptr) {
                det_contrib[static_cast<std::int64_t>(assign) * hidden + out_r] = out_val;
            } else {
                atomicAdd(routed_sum + static_cast<std::int64_t>(tok) * hidden + out_r, out_val);
            }
        }
        __syncthreads();
    }
}

void ensure_volta_w4a16_smem_carveout() {
    static std::atomic<std::uint64_t> mask{0u};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { return; }
    const std::uint64_t bit = std::uint64_t{1} << dev;
    if (mask.load(std::memory_order_acquire) & bit) { return; }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (mask.load(std::memory_order_relaxed) & bit) { return; }
    (void)cudaFuncSetAttribute(grouped_gate_up_decode_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_gate_up_decode_k256_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_down_decode_v100<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_down_decode_v100<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_down_decode_k256_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_gate_up_prefill_bn32_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_down_prefill_bn32_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_gate_up_prefill_bn64_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_down_prefill_bn64_v100,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    constexpr int rs_bytes = static_cast<int>(sizeof(MoERs128Storage));
    (void)cudaFuncSetAttribute(grouped_prefill_rs128_v100<true>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, rs_bytes);
    (void)cudaFuncSetAttribute(grouped_prefill_rs128_v100<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(grouped_prefill_rs128_v100<false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, rs_bytes);
    (void)cudaFuncSetAttribute(grouped_prefill_rs128_v100<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    mask.fetch_or(bit, std::memory_order_release);
}

} // namespace

bool can_use_volta_w4a16_nvfp4(const __nv_bfloat16* x_bf16, const PreQuantizedInput& preq,
                               const RoutedMoeSpec& spec, const MoeExpertsView& experts) noexcept {
    if (x_bf16 == nullptr) { return false; }
    if (preq.codes != nullptr && preq.scales != nullptr) { return false; }
    if (experts.calibration.gate_up_scales != nullptr ||
        experts.calibration.down_scales != nullptr) {
        return false;
    }
    if (experts.bank.gate_up.layout == QuantLayout::Csf32 ||
        experts.bank.down.layout == QuantLayout::Csf32) {
        return false;
    }
    const int H = spec.ffn.hidden;
    const int I = spec.ffn.intermediate;
    return (H >= 128 && (H % 128) == 0 && I >= 64 && (I % 64) == 0 && I <= 6144);
}

void launch_v100_nvfp4_w4a16(const __nv_bfloat16* x_bf16, std::int32_t tokens,
                             const RoutedMoeSpec& spec, const MoeExpertsView& experts,
                             const std::int32_t* route_ids, const float* route_weights,
                             DeviceSubset subset, DeviceValidity validity,
                             MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                             const float* shared_coeff, const void* residual, void* out,
                             DType out_dtype, MoeEpilogue epilogue, const Nvfp4MoeScratch& sc,
                             cudaEvent_t shared_ready, cudaStream_t stream) {
    const int H          = spec.ffn.hidden;
    const int I          = spec.ffn.intermediate;
    const int E          = spec.experts;
    const int K          = spec.top_k;
    const bool is_mul_gu = (spec.ffn.gate_up_qtype == QType::NVFP4_MUL);
    const bool is_mul_dn = (spec.ffn.down_qtype == QType::NVFP4_MUL);

    if (use_volta_w4a16_direct_small_t(tokens, H, I, K)) {
        if (tokens == 1) {
            vector_gate_small_t_h2048_kernel<true, 1><<<dim3(I / 8, K, 1), 256, 0, stream>>>(
                x_bf16, experts.bank.gate_up, route_ids, 1, subset, validity, hit_counter,
                spec.ffn.activation, is_mul_gu, sc.mid_fp32);
            CUDA_CHECK(cudaGetLastError());

            if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
            vector_down_small_t_i512_k8_kernel<true, 2><<<dim3(H / 16, 1), K * 32, 0, stream>>>(
                sc.mid_fp32, experts.bank.down, route_ids, route_weights, 1, subset, validity,
                shared_out, shared_coeff, residual, out, out_dtype, epilogue, is_mul_dn);
            CUDA_CHECK(cudaGetLastError());
        } else if (tokens == 3) {
            vector_gate_small_t_h2048_kernel<false, 2>
                <<<dim3(I / 16, K, 3u), 256, 0, stream>>>(
                    x_bf16, experts.bank.gate_up, route_ids, 3, subset, validity, hit_counter,
                    spec.ffn.activation, is_mul_gu, sc.mid_fp32);
            CUDA_CHECK(cudaGetLastError());

            if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
            vector_down_small_t_i512_k8_kernel<false, 4>
                <<<dim3(H / 32, 3u), K * 32, 0, stream>>>(
                    sc.mid_fp32, experts.bank.down, route_ids, route_weights, 3, subset, validity,
                    shared_out, shared_coeff, residual, out, out_dtype, epilogue, is_mul_dn);
            CUDA_CHECK(cudaGetLastError());
        } else {
            vector_gate_small_t_h2048_kernel<false, 4>
                <<<dim3(I / 32, K, static_cast<unsigned>(tokens)), 256, 0, stream>>>(
                    x_bf16, experts.bank.gate_up, route_ids, tokens, subset, validity, hit_counter,
                    spec.ffn.activation, is_mul_gu, sc.mid_fp32);
            CUDA_CHECK(cudaGetLastError());

            if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
            vector_down_small_t_i512_k8_kernel<false, 8>
                <<<dim3(H / 64, static_cast<unsigned>(tokens)), K * 32, 0, stream>>>(
                    sc.mid_fp32, experts.bank.down, route_ids, route_weights, tokens, subset,
                    validity, shared_out, shared_coeff, residual, out, out_dtype, epilogue,
                    is_mul_dn);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    ensure_volta_w4a16_smem_carveout();

    const int assignments = tokens * K;
    const bool use_rs128  = (tokens > 2048);
    const int tile_n = (tokens <= 64) ? 8 : (tokens <= 512 ? 32 : (use_rs128 ? 128 : 64));
    const bool use_det    = (sc.det_contrib != nullptr);

    const std::size_t group_dyn_smem =
        (static_cast<std::size_t>(E) * 2U + static_cast<std::size_t>(assignments)) *
        sizeof(std::int32_t);
    const bool can_fuse_prep_group =
        (!use_rs128) && (E > 0) && (group_dyn_smem <= 40U * 1024U) &&
        (!use_det || tile_n == 8);

    if (can_fuse_prep_group) {
        prepare_and_group_v100_kernel<<<static_cast<unsigned>(tokens + 1), 256, group_dyn_smem,
                                        stream>>>(
            x_bf16, route_ids, route_weights, H, tokens, E, K, tile_n, subset, validity,
            hit_counter, sc.grp, sc.x_fp16, sc.x_scale, sc.x_fallback, sc.prod_max, sc.any_fb,
            use_det ? nullptr : sc.routed_sum);
        CUDA_CHECK(cudaGetLastError());
    } else {
        launch_moe_grouping(route_ids, route_weights, tokens, E, K, tile_n, subset, validity,
                            hit_counter, sc.grp, stream);
        if (use_rs128) {
            split_jobs_rs128_kernel<<<1, 1, 0, stream>>>(sc.grp, E);
            CUDA_CHECK(cudaGetLastError());
        }

        prepare_bf16_to_fp16_k8_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
            x_bf16, H, tokens, validity, sc.x_fp16, sc.x_scale, sc.x_fallback, sc.prod_max,
            sc.any_fb, assignments);
        CUDA_CHECK(cudaGetLastError());

        if (use_det) {
            launch_zero_fp32_buffer(
                sc.det_contrib,
                static_cast<std::size_t>(assignments) * static_cast<std::size_t>(H), stream);
        } else {
            launch_zero_fp32_buffer(sc.routed_sum,
                                    static_cast<std::size_t>(tokens) * static_cast<std::size_t>(H),
                                    stream);
        }
    }

    const int max_jobs = std::min(assignments, assignments / tile_n + std::min(E, assignments));
    constexpr int kSms = 80;

    if (tile_n == 8) {
        const unsigned gu_blocks = static_cast<unsigned>(std::max(1, max_jobs * (I >> 5)));
        if (H >= 256 && (H & 255) == 0 && I >= 128 && (I & 127) == 0) {
            grouped_gate_up_decode_k256_v100<<<gu_blocks, 256, 0, stream>>>(
                sc.x_fp16, sc.x_scale, sc.x_fallback, experts.bank.gate_up, sc.grp,
                spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max);
        } else {
            grouped_gate_up_decode_v100<<<gu_blocks, 128, 0, stream>>>(
                sc.x_fp16, sc.x_scale, sc.x_fallback, experts.bank.gate_up, sc.grp,
                spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max);
        }
        CUDA_CHECK(cudaGetLastError());

        if (H >= 128 && (H & 127) == 0 && I >= 256 && (I & 255) == 0) {
            const unsigned dn_blocks = static_cast<unsigned>(std::max(1, max_jobs * (H >> 7)));
            grouped_down_decode_k256_v100<<<dn_blocks, 256, 0, stream>>>(
                sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, is_mul_dn, H, I,
                sc.det_contrib, sc.routed_sum);
        } else {
            const unsigned dn_blocks = static_cast<unsigned>(std::max(1, max_jobs * (H >> 6)));
            if ((I & 127) == 0) {
                grouped_down_decode_v100<true><<<dn_blocks, 128, 0, stream>>>(
                    sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, is_mul_dn,
                    H, I, sc.det_contrib, sc.routed_sum);
            } else {
                grouped_down_decode_v100<false><<<dn_blocks, 128, 0, stream>>>(
                    sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, is_mul_dn,
                    H, I, sc.det_contrib, sc.routed_sum);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    } else if (tile_n == 32) {
        const unsigned gu_blocks =
            static_cast<unsigned>(std::max(1, std::min(max_jobs * (I >> 6), kSms * 4)));
        grouped_gate_up_prefill_bn32_v100<<<gu_blocks, 256, 0, stream>>>(
            sc.x_fp16, sc.x_scale, sc.x_fallback, experts.bank.gate_up, sc.grp,
            spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max);
        CUDA_CHECK(cudaGetLastError());

        const unsigned dn_blocks =
            static_cast<unsigned>(std::max(1, std::min(max_jobs * (H >> 7), kSms * 4)));
        grouped_down_prefill_bn32_v100<<<dn_blocks, 256, 0, stream>>>(
            sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, is_mul_dn, H, I,
            sc.routed_sum);
        CUDA_CHECK(cudaGetLastError());
    } else if (!use_rs128) {
        const unsigned gu_blocks =
            static_cast<unsigned>(std::max(1, std::min(max_jobs * (I >> 6), kSms * 4)));
        grouped_gate_up_prefill_bn64_v100<<<gu_blocks, 256, 0, stream>>>(
            sc.x_fp16, sc.x_scale, sc.x_fallback, experts.bank.gate_up, sc.grp, -1, 0,
            spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max);
        CUDA_CHECK(cudaGetLastError());

        const unsigned dn_blocks =
            static_cast<unsigned>(std::max(1, std::min(max_jobs * (H >> 7), kSms * 4)));
        grouped_down_prefill_bn64_v100<<<dn_blocks, 256, 0, stream>>>(
            sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, -1, 0, is_mul_dn, H,
            I, sc.routed_sum);
        CUDA_CHECK(cudaGetLastError());
    } else {
        constexpr int rs_bytes = static_cast<int>(sizeof(MoERs128Storage));
        const int big_gu       = (assignments / 65) * (I >> 6);
        if (big_gu > 0) {
            grouped_prefill_rs128_v100<true><<<static_cast<unsigned>(big_gu), 256, rs_bytes, stream>>>(
                sc.x_fp16, sc.x_scale, sc.x_fallback, nullptr, experts.bank.gate_up, sc.grp,
                spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max, nullptr,
                nullptr);
            CUDA_CHECK(cudaGetLastError());
        }
        const unsigned sm_gu =
            static_cast<unsigned>(std::max(1, std::min(E * (I >> 6), kSms * 4)));
        grouped_gate_up_prefill_bn64_v100<<<sm_gu, 256, 0, stream>>>(
            sc.x_fp16, sc.x_scale, sc.x_fallback, experts.bank.gate_up, sc.grp, 4, 5,
            spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max);
        CUDA_CHECK(cudaGetLastError());

        const int big_dn = (assignments / 65) * (H >> 7);
        if (big_dn > 0) {
            grouped_prefill_rs128_v100<false><<<static_cast<unsigned>(big_dn), 256, rs_bytes, stream>>>(
                sc.product_fp16, nullptr, nullptr, sc.prod_max, experts.bank.down, sc.grp,
                spec.ffn.activation, is_mul_dn, H, I, nullptr, nullptr, sc.any_fb, sc.routed_sum);
            CUDA_CHECK(cudaGetLastError());
        }
        const unsigned sm_dn =
            static_cast<unsigned>(std::max(1, std::min(E * (H >> 7), kSms * 4)));
        grouped_down_prefill_bn64_v100<<<sm_dn, 256, 0, stream>>>(
            sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, 4, 5, is_mul_dn, H,
            I, sc.routed_sum);
        CUDA_CHECK(cudaGetLastError());
    }

    const unsigned fb_blocks = static_cast<unsigned>(std::max(1, std::min(assignments, kSms * 2)));
    const std::size_t fb_smem = static_cast<std::size_t>(I) * sizeof(double);
    grouped_down_fallback_v100<<<fb_blocks, 256, fb_smem, stream>>>(
        x_bf16, sc.prod_max, sc.any_fb, experts.bank.gate_up, experts.bank.down, sc.grp,
        spec.ffn.activation, is_mul_gu, is_mul_dn, E, H, I, sc.det_contrib, sc.routed_sum);
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    if (use_det) {
        launch_combine_contributions(sc.det_contrib, route_ids, nullptr, subset, shared_out,
                                     shared_coeff, residual, out, out_dtype, epilogue, validity, H,
                                     tokens, K, stream);
    } else {
        launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
    }
}

} // namespace ninfer::ops::v100::moe
