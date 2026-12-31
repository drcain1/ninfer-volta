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

__device__ __forceinline__ int v100_moe_pcol32(int tok, int col) noexcept {
    return col ^ (tok & 5) ^ ((tok & 1) << 4);
}

__device__ __forceinline__ int v100_moe_pcol64(int tok, int col) noexcept {
    return col ^ (tok & 5);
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

// ============================================================================
// 1. Flagship Small-T (1 <= T <= 4) Direct Coalesced Vector Gate + 16-Lane Half-Warp Down
//    Specialized for H == 2048, I == 512, top_k == 8 (Qwen4-35B-A3B).
// ============================================================================
__global__ __launch_bounds__(256, 4) void vector_gate_small_t_h2048_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_up_bank,
    const std::int32_t* __restrict__ ids, int tokens, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, MoeActivationSpec act_spec, bool is_mul,
    float* __restrict__ activation) {
    constexpr int H         = 2048;
    constexpr int I         = 512;
    constexpr int K         = 8;
    constexpr int kWarps    = 8;
    constexpr int x_vectors = H / 8; // 256

    observe_route_tokens(ids, tokens, K, validity, hit_counter);
    const int tok = static_cast<int>(blockIdx.z);
    if (!validity.is_valid(tok, tokens)) { return; }

    const int route  = static_cast<int>(blockIdx.y);
    const int assign = tok * K + route;
    const int expert = ids[assign];
    if (!subset.valid_route(expert)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + expert, 1U);
    }
    if (!subset.selects_valid(expert, tok)) { return; }

    const int row  = static_cast<int>(blockIdx.x) * kWarps + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const auto mat = resolve_expert_matrix(gate_up_bank, expert);
    if (!mat.valid) {
        if (lane == 0) { activation[assign * I + row] = 0.0f; }
        return;
    }

    const auto* g_row = mat.codes + static_cast<std::int64_t>(row) * (H / 2);
    const auto* u_row = mat.codes + static_cast<std::int64_t>(row + I) * (H / 2);

    const uint4 gw0         = __ldcs(reinterpret_cast<const uint4*>(g_row + lane * 16));
    const std::uint16_t gs0 = __ldcs(reinterpret_cast<const std::uint16_t*>(
        mat.scales + common::nvfp4_scale_byte_offset(row, lane * 2, H)));
    const uint4 uw0         = __ldcs(reinterpret_cast<const uint4*>(u_row + lane * 16));
    const std::uint16_t us0 = __ldcs(reinterpret_cast<const std::uint16_t*>(
        mat.scales + common::nvfp4_scale_byte_offset(row + I, lane * 2, H)));

    __shared__ uint4 s_x[x_vectors];
    s_x[threadIdx.x] =
        __ldg(reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * H) + threadIdx.x);
    __syncthreads();

    const int g2_1          = 32 + lane;
    const uint4 gw1         = __ldcs(reinterpret_cast<const uint4*>(g_row + g2_1 * 16));
    const std::uint16_t gs1 = __ldcs(reinterpret_cast<const std::uint16_t*>(
        mat.scales + common::nvfp4_scale_byte_offset(row, g2_1 * 2, H)));
    const uint4 uw1         = __ldcs(reinterpret_cast<const uint4*>(u_row + g2_1 * 16));
    const std::uint16_t us1 = __ldcs(reinterpret_cast<const std::uint16_t*>(
        mat.scales + common::nvfp4_scale_byte_offset(row + I, g2_1 * 2, H)));

    float gate = 0.0f, up = 0.0f;
    {
        const uint4 a0 = s_x[lane * 4 + 0];
        const uint4 a1 = s_x[lane * 4 + 1];
        const uint4 a2 = s_x[lane * 4 + 2];
        const uint4 a3 = s_x[lane * 4 + 3];
        gate           = dot_bf16_k16_perm(gate, gw0.x, gw0.y, gs0 & 255u, a0, a1);
        gate           = dot_bf16_k16_perm(gate, gw0.z, gw0.w, (gs0 >> 8) & 255u, a2, a3);
        up             = dot_bf16_k16_perm(up, uw0.x, uw0.y, us0 & 255u, a0, a1);
        up             = dot_bf16_k16_perm(up, uw0.z, uw0.w, (us0 >> 8) & 255u, a2, a3);
    }
    {
        const uint4 a0 = s_x[g2_1 * 4 + 0];
        const uint4 a1 = s_x[g2_1 * 4 + 1];
        const uint4 a2 = s_x[g2_1 * 4 + 2];
        const uint4 a3 = s_x[g2_1 * 4 + 3];
        gate           = dot_bf16_k16_perm(gate, gw1.x, gw1.y, gs1 & 255u, a0, a1);
        gate           = dot_bf16_k16_perm(gate, gw1.z, gw1.w, (gs1 >> 8) & 255u, a2, a3);
        up             = dot_bf16_k16_perm(up, uw1.x, uw1.y, us1 & 255u, a0, a1);
        up             = dot_bf16_k16_perm(up, uw1.z, uw1.w, (us1 >> 8) & 255u, a2, a3);
    }
    gate = scale_gu_val(common::warp_reduce_sum(gate), 1.0f, mat.matrix_scale, is_mul);
    up   = scale_gu_val(common::warp_reduce_sum(up), 1.0f, mat.matrix_scale, is_mul);
    if (lane == 0) {
        activation[assign * I + row] = eval_moe_activation(act_spec, gate, up);
    }
}

__global__ __launch_bounds__(256, 4) void vector_down_small_t_i512_k8_kernel(
    const float* __restrict__ activation, ExpertMatrixDeviceView down_bank,
    const std::int32_t* __restrict__ ids, const float* __restrict__ coefficients, int tokens,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, bool is_mul) {
    constexpr int H         = 2048;
    constexpr int I         = 512;
    constexpr int K         = 8;
    constexpr int kRows     = 8;
    constexpr int kHalfRows = kRows / 2;

    const int tok = static_cast<int>(blockIdx.y);
    if (!validity.is_valid(tok, tokens)) {
        if (static_cast<int>(threadIdx.x) < kRows) {
            const std::int64_t out_idx = static_cast<std::int64_t>(tok) * H +
                                         static_cast<int>(blockIdx.x) * kRows +
                                         static_cast<int>(threadIdx.x);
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
    const int assign         = tok * K + route;

    float sums[kHalfRows]{};
    const int expert = ids[assign];
    if (subset.selects(expert, tok)) {
        const auto mat = resolve_expert_matrix(down_bank, expert);
        if (mat.valid) {
            const int row0 = static_cast<int>(blockIdx.x) * kRows + hw * kHalfRows;
            uint4 codes[kHalfRows];
            std::uint16_t sc[kHalfRows];
#pragma unroll
            for (int r = 0; r < kHalfRows; ++r) {
                const int row = row0 + r;
                codes[r]      = __ldcs(reinterpret_cast<const uint4*>(
                    mat.codes + static_cast<std::int64_t>(row) * (I / 2) + lane16 * 16));
                sc[r]         = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    mat.scales + common::nvfp4_scale_byte_offset(row, lane16 * 2, I)));
            }

            const float* xp = activation + assign * I + lane16 * 32;
            {
                const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp)),
                                    __ldg(reinterpret_cast<const float4*>(xp + 4)),
                                    __ldg(reinterpret_cast<const float4*>(xp + 8)),
                                    __ldg(reinterpret_cast<const float4*>(xp + 12))};
#pragma unroll
                for (int r = 0; r < kHalfRows; ++r) {
                    sums[r] = dot_fp32_k16_perm(sums[r], make_uint2(codes[r].x, codes[r].y),
                                                sc[r] & 255u, src);
                }
            }
            {
                const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp + 16)),
                                    __ldg(reinterpret_cast<const float4*>(xp + 20)),
                                    __ldg(reinterpret_cast<const float4*>(xp + 24)),
                                    __ldg(reinterpret_cast<const float4*>(xp + 28))};
#pragma unroll
                for (int r = 0; r < kHalfRows; ++r) {
                    sums[r] = dot_fp32_k16_perm(sums[r], make_uint2(codes[r].z, codes[r].w),
                                                (sc[r] >> 8) & 255u, src);
                }
            }

            const float coeff = coefficients[assign];
#pragma unroll
            for (int r = 0; r < kHalfRows; ++r) {
                float v = sums[r];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(half_mask, v, off, 16);
                }
                if (lane16 == 0) {
                    values[route][hw * kHalfRows + r] =
                        scale_dn_val(v, 1.0f, mat.matrix_scale, coeff, is_mul);
                }
            }
        } else if (lane16 == 0) {
#pragma unroll
            for (int r = 0; r < kHalfRows; ++r) { values[route][hw * kHalfRows + r] = 0.0f; }
        }
    } else if (lane16 == 0) {
#pragma unroll
        for (int r = 0; r < kHalfRows; ++r) { values[route][hw * kHalfRows + r] = 0.0f; }
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < kRows) {
        const std::int64_t out_idx = static_cast<std::int64_t>(tok) * H +
                                     static_cast<int>(blockIdx.x) * kRows +
                                     static_cast<int>(threadIdx.x);
        float result = 0.0f;
#pragma unroll
        for (int j = 0; j < K; ++j) { result += values[j][threadIdx.x]; }
        store_epilogue_elem(out_idx, result, shared_out, shared_coeff, tok, residual, out,
                            out_dtype, epilogue);
    }
}

// ============================================================================
// 2. Single-Pass K8-Permuted BF16 -> FP16 Activation Stager
//    Permutes each 8-elem chunk as (0,4),(1,5),(2,6),(3,7) matching v100_nvfp4_word_to_half2x4!
//    Only sets x_fallback on Inf/NaN (0% fallback on all finite real LLM activations).
// ============================================================================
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

// ============================================================================
// 3. Grouped Decode (2 <= T <= 64): BN=8, 8 CTAs/SM in 96 KiB SMEM Carveout
// ============================================================================
__global__ __launch_bounds__(128, 8) void grouped_gate_up_decode_v100(
    const std::uint16_t* __restrict__ x_fp16, const float* __restrict__ x_scale,
    const std::uint8_t* __restrict__ x_fallback, ExpertMatrixDeviceView bank,
    GroupedRoutingBuffers grp, MoeActivationSpec act_spec, bool is_mul, int hidden,
    int intermediate, std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max) {
    constexpr int TileCols = 8;
    constexpr int kBK      = 128;
    constexpr int kStride  = kBK + 8; // 136 halves
    const int row_tiles    = intermediate >> 4;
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

    union alignas(16) {
        half w_s[32 * kStride];          // 8,704 B
        float partial[4][TileCols * 32]; // 4,096 B
    } __shared__ smem;
    __shared__ int s_tokens[TileCols];
    __shared__ int s_packed[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const auto* x_h2        = reinterpret_cast<const uint4*>(x_fp16);
    const int wr            = qp * 8 + r;
    const int phys_load_row = v100_moe_w_row(load_row) ^ (load_col << 1);
    const int phys_wr       = v100_moe_w_row(wr) ^ (warp << 1);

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
            if (tid < count * 16) {
                const int col    = tid >> 4;
                const int row_in = tid & 15;
                product_fp16[static_cast<std::int64_t>(s_packed[col]) * intermediate +
                             row_tile * 16 + row_in] = 0u;
            }
            __syncthreads();
            continue;
        }

        const int g_load_row = row_tile * 16 + (load_row & 15) + ((load_row >> 4) * intermediate);
        const auto* w_row    = mat.codes + static_cast<std::int64_t>(g_load_row) * (hidden >> 1);
        auto load_w          = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 8 + load_col * 2;
            rw           = __ldcs(reinterpret_cast<const uint4*>(w_row + g0 * 8));
            rs           = __ldcs(reinterpret_cast<const std::uint16_t*>(
                mat.scales + common::nvfp4_scale_byte_offset(g_load_row, g0, hidden)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);

        const auto* x_tok_ptr =
            (r < count && !s_fb[r]) ? (x_h2 + static_cast<std::int64_t>(s_tokens[r]) * x_stride)
                                    : nullptr;

        float c[8]{};
        for (int kt = 0; kt < k_tiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.w_s + phys_load_row * kStride + load_col * 32, rw, rs);
            __syncthreads();

            if (kt + 1 < k_tiles) { load_w(kt + 1, rw, rs); }

            const int k_base = warp * 32;
            const int x_base = kt * 16 + warp * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 bv =
                    *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
                const uint4 av = x_tok_ptr ? __ldg(x_tok_ptr + x_base + s) : uint4{};
                volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.partial[warp][tok_idx * 32 + v100_moe_pcol32(tok_idx, qp * 8 + col_idx)] = c[i];
        }
        __syncthreads();

        if (tid < count * 16) {
            const int col    = tid >> 4;
            const int row_in = tid & 15;
            const int packed = s_packed[col];
            bool need_fb     = (s_fb[col] != 0u);
            float prod_val   = 0.0f;
            if (__builtin_expect(!need_fb, true)) {
                const int gate_e = col * 32 + v100_moe_pcol32(col, row_in);
                const int up_e   = col * 32 + v100_moe_pcol32(col, row_in + 16);
                float gate_val = 0.0f, up_val = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    gate_val += smem.partial[w][gate_e];
                    up_val += smem.partial[w][up_e];
                }
                gate_val = scale_gu_val(gate_val, s_inv_scale[col], mat.matrix_scale, is_mul);
                up_val   = scale_gu_val(up_val, s_inv_scale[col], mat.matrix_scale, is_mul);
                prod_val = eval_act_fast_safe(act_spec, gate_val, up_val);
                if (!isfinite(gate_val) || !isfinite(up_val) || !isfinite(prod_val)) {
                    need_fb = true;
                }
            }
            const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
            const float partner      = __shfl_down_sync(half_mask, prod_val, 4, 16);
            if ((row_in & 4) == 0) {
                const int pair_idx = row_tile * 8 + ((row_in >> 3) * 4) + (row_in & 3);
                reinterpret_cast<half2*>(
                    product_fp16)[static_cast<std::int64_t>(packed) * (intermediate >> 1) +
                                  pair_idx] =
                    __floats2half2_rn(prod_val * kProdScale, partner * kProdScale);
            }
            unsigned flags = need_fb ? kProdFlagHard : prod_elem_track(prod_val, 0u);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                flags |= __shfl_down_sync(half_mask, flags, off, 16);
            }
            if (row_in == 0 && flags != 0u) { atomicOr(prod_max + packed, flags); }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 8) void grouped_down_decode_v100(
    const std::uint16_t* __restrict__ prod_fp16, const unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, GroupedRoutingBuffers grp,
    bool is_mul, int hidden, int intermediate, float* __restrict__ det_contrib,
    float* __restrict__ routed_sum) {
    constexpr int TileCols = 8;
    constexpr int kBM      = 64;
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8; // 72 halves
    const int row_tiles    = hidden >> 6;
    const int k_tiles      = intermediate >> 6;
    const int a_stride     = intermediate >> 3;
    const int total_work   = grp.meta[0] * row_tiles;

    const int tid      = static_cast<int>(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int warp_m   = warp & 1;
    const int warp_k   = warp >> 1;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 1; // 0..63
    const int load_col = tid & 1;  // 0..1

    union alignas(16) {
        half w_s[kBM * kStride];          // 9,216 B
        float partial[2][TileCols * kBM]; // 4,096 B
    } __shared__ smem;
    __shared__ int s_packed[TileCols];
    __shared__ int s_assign[TileCols];
    __shared__ int s_tokens[TileCols];
    __shared__ float s_coeff[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const auto* a_h2        = reinterpret_cast<const uint4*>(prod_fp16);
    const int wr            = warp_m * 32 + qp * 8 + r;
    const int phys_load_row = v100_moe_w_row(load_row);
    const int phys_wr       = v100_moe_w_row(wr);

    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int job      = work / row_tiles;
        const int row_tile = work % row_tiles;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(bank, expert);
        if (!mat.valid) { continue; }

        if (tid < TileCols) {
            if (tid < count) {
                const int packed  = p0 + tid;
                const unsigned fl = prod_max[packed];
                const float cval  = grp.sorted_weights[packed];
                const bool fb     = prod_flags_need_fallback(fl, cval, mat.matrix_scale, is_mul);
                if (__builtin_expect(fb, false)) { atomicExch(any_fb, 1u); }
                s_packed[tid] = packed;
                s_assign[tid] = grp.sorted_assign[packed];
                s_tokens[tid] = grp.sorted_tokens[packed];
                s_coeff[tid]  = cval;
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

        const int g_load_row = row_tile * kBM + load_row;
        const auto* w_row =
            mat.codes + static_cast<std::int64_t>(g_load_row) * (intermediate >> 1);
        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + load_col * 2;
            rw           = __ldcs(reinterpret_cast<const uint4*>(w_row + g0 * 8));
            rs           = __ldcs(reinterpret_cast<const std::uint16_t*>(
                mat.scales + common::nvfp4_scale_byte_offset(g_load_row, g0, intermediate)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);

        const uint4* a_tok_ptr =
            (r < count && !s_fb[r]) ? (a_h2 + static_cast<std::int64_t>(s_packed[r]) * a_stride)
                                    : nullptr;

        float c[8]{};
        for (int kt = 0; kt < k_tiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.w_s + phys_load_row * kStride + load_col * 32, rw, rs);
            __syncthreads();

            if (kt + 1 < k_tiles) { load_w(kt + 1, rw, rs); }

            const int k_base = warp_k * 32;
            const int a_vec0 = kt * 8 + warp_k * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 bv =
                    *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
                const uint4 av = a_tok_ptr ? __ldg(a_tok_ptr + a_vec0 + s) : uint4{};
                volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.partial[warp_k][tok_idx * kBM +
                                 v100_moe_pcol64(tok_idx, warp_m * 32 + qp * 8 + col_idx)] = c[i];
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 128) {
            const int col = e >> 6;
            if (__builtin_expect(s_fb[col] != 0u, false)) { continue; }
            const int row_in = e & 63;
            const int out_r  = row_tile * kBM + row_in;
            const int pe     = col * kBM + v100_moe_pcol64(col, row_in);
            const float val  = scale_dn_val(smem.partial[0][pe] + smem.partial[1][pe], kProdInvScale,
                                            mat.matrix_scale, s_coeff[col], is_mul);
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
        if (!dn_w.valid || !gu_w.valid) { continue; }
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
    (void)cudaFuncSetAttribute(grouped_down_decode_v100,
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

    // Flagship direct small-T (1 <= T <= 4) path for H=2048, I=512, K=8 (Qwen4-35B-A3B).
    if (use_volta_w4a16_direct_small_t(tokens, H, I, K)) {
        vector_gate_small_t_h2048_kernel<<<dim3(I / 8, K, static_cast<unsigned>(tokens)), 256, 0,
                                           stream>>>(
            x_bf16, experts.bank.gate_up, route_ids, tokens, subset, validity, hit_counter,
            spec.ffn.activation, is_mul_gu, sc.mid_fp32);
        CUDA_CHECK(cudaGetLastError());

        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        vector_down_small_t_i512_k8_kernel<<<dim3(H / 8, static_cast<unsigned>(tokens)), K * 32, 0,
                                             stream>>>(
            sc.mid_fp32, experts.bank.down, route_ids, route_weights, tokens, subset, validity,
            shared_out, shared_coeff, residual, out, out_dtype, epilogue, is_mul_dn);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    ensure_volta_w4a16_smem_carveout();

    const int assignments = tokens * K;
    const bool use_rs128  = (tokens > 2048);
    const int tile_n = (tokens <= 64) ? 8 : (tokens <= 512 ? 32 : (use_rs128 ? 128 : 64));

    launch_moe_grouping(route_ids, route_weights, tokens, E, K, tile_n, subset, validity,
                        hit_counter, sc.grp, stream);
    if (use_rs128) {
        split_jobs_rs128_kernel<<<1, 1, 0, stream>>>(sc.grp, E);
        CUDA_CHECK(cudaGetLastError());
    }

    prepare_bf16_to_fp16_k8_kernel<<<static_cast<unsigned>(tokens), 128, 0, stream>>>(
        x_bf16, H, tokens, validity, sc.x_fp16, sc.x_scale, sc.x_fallback, sc.prod_max, sc.any_fb,
        assignments);
    CUDA_CHECK(cudaGetLastError());

    const bool use_det = (sc.det_contrib != nullptr);
    if (use_det) {
        launch_zero_fp32_buffer(sc.det_contrib,
                                static_cast<std::size_t>(assignments) * static_cast<std::size_t>(H),
                                stream);
    } else {
        launch_zero_fp32_buffer(sc.routed_sum,
                                static_cast<std::size_t>(tokens) * static_cast<std::size_t>(H),
                                stream);
    }

    const int max_jobs = std::min(assignments, assignments / tile_n + std::min(E, assignments));
    constexpr int kSms = 80;

    if (tile_n == 8) {
        const unsigned gu_blocks = static_cast<unsigned>(std::max(1, max_jobs * (I >> 4)));
        grouped_gate_up_decode_v100<<<gu_blocks, 128, 0, stream>>>(
            sc.x_fp16, sc.x_scale, sc.x_fallback, experts.bank.gate_up, sc.grp,
            spec.ffn.activation, is_mul_gu, H, I, sc.product_fp16, sc.prod_max);
        CUDA_CHECK(cudaGetLastError());

        const unsigned dn_blocks = static_cast<unsigned>(std::max(1, max_jobs * (H >> 6)));
        grouped_down_decode_v100<<<dn_blocks, 128, 0, stream>>>(
            sc.product_fp16, sc.prod_max, sc.any_fb, experts.bank.down, sc.grp, is_mul_dn, H, I,
            sc.det_contrib, sc.routed_sum);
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
