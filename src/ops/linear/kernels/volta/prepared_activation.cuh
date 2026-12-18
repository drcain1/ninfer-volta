#pragma once
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/kernels/volta/packed.cuh"

namespace ninfer::ops::detail {
// Prepared once per token tile in caller-owned workspace. The exceptional
// correction list preserves the original BF16 input range without host reads.
// x_l1_bf16 fits in the existing padding after fallback, and residuals.nonfinite's
// upper 16 bits store x_l2_bf16 so sizeof(VoltaActivationTile) stays 528 bytes.
struct VoltaActivationTile {
    float scale;
    bool fallback;
    std::uint16_t x_l1_bf16;
    VoltaActivationResiduals residuals;
};

struct VoltaPreparedActivation {
    half* values               = nullptr;
    VoltaActivationTile* tiles = nullptr;
};

__device__ __forceinline__ std::uint16_t volta_f32_to_bf16_ru(float v) {
    if (!isfinite(v)) return 0x7f80u;
    if (v <= 0.0f) return 0u;
    const unsigned bits = __float_as_uint(v);
    const unsigned hi   = (bits + 0xffffu) >> 16;
    return static_cast<std::uint16_t>(hi >= 0x7f80u ? 0x7f80u : hi);
}

__device__ __forceinline__ float volta_tile_x_l1(const VoltaActivationTile& t) {
    return __uint_as_float(unsigned(t.x_l1_bf16) << 16);
}

__device__ __forceinline__ float volta_tile_x_l2(const VoltaActivationTile& t) {
    return __uint_as_float((t.residuals.nonfinite >> 16) << 16);
}

__device__ __forceinline__ double volta_warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), d);
        const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), d);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__device__ __forceinline__ unsigned volta_warp_or_u32(unsigned v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ int volta_exp_bin_f64(double p) {
    const int exp_u = int((static_cast<unsigned long long>(__double_as_longlong(p)) >> 52) & 0x7ffULL) - 1023;
    const int bin   = (exp_u + 160) >> 4;
    return bin < 0 ? 0 : (bin > 19 ? 19 : bin);
}

__device__ __forceinline__ void volta_dd_add(double& hi, double& lo, double b) {
    const double s  = hi + b;
    const double v  = s - hi;
    const double e  = (hi - (s - v)) + (b - v);
    const double t  = lo + e;
    const double nh = s + t;
    lo              = t - (nh - s);
    hi              = nh;
}

// Convert 8 BF16s scaled by 64 (2^6) to FP16 via SWAR exponent addition (+0x0300 per lane).
// Exact for every BF16 in {±0} U [2^-23, 1020] ([0x3400, 0x447f]). Tracks max magnitude bits
// (mx >= 0x4480u flags overflow/Inf/NaN), SWAR underflow bits (bit 15/31 set iff 0 < |x| < 2^-23),
// and scaled L1 norm (unscaled ||x||_1 = sum_l1_64 * (1/64)).
__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64(uint4 raw, unsigned& under_acc,
                                                                   unsigned& max_bits,
                                                                   float& sum_l1_64) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        sum_l1_64 += fabsf(fv.x) + fabsf(fv.y);
        dst[j] = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_nol1(uint4 raw,
                                                                        unsigned& under_acc,
                                                                        unsigned& max_bits) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        under_acc |= (m + 0x7fff7fffu) & ~(m + 0x4c004c00u);
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

// Convert 8 BF16s scaled by 64 (2^6) to FP16 while tracking max magnitude bits, scaled L1 norm,
// and exact unscaled conversion error L1 (only evaluated on the cold underflow branch).
__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_stats(uint4 raw,
                                                                         unsigned& max_bits,
                                                                         float& sum_l1_64,
                                                                         float& err_l1) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned m  = w & 0x7fff7fffu;
        max_bits          = max(max_bits, max(m & 0xffffu, m >> 16));
        const unsigned ws = w + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        sum_l1_64 += fabsf(fv.x) + fabsf(fv.y);
        const half2 h     = __floats2half2_rn(fv.x, fv.y);
        dst[j]            = h;
        if (__builtin_expect((((m + 0x7fff7fffu) & ~(m + 0x4c004c00u)) & 0x80008000u) != 0u,
                             false)) {
            const float2 orig = common::bf16x2_bits_to_float2(w);
            const float2 rep  = __half22float2(h);
            err_l1 += fabsf(orig.x - rep.x * (1.0f / 64.0f)) +
                      fabsf(orig.y - rep.y * (1.0f / 64.0f));
        }
    }
    return out;
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_scaled64_notrack(uint4 raw) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned ws = words[j] + 0x03000300u;
        const float2 fv   = common::bf16x2_bits_to_float2(ws);
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

// Cold-path warp-cooperative coalesced scan for scaled64 BF16->FP16 tokens (mx < 0x4480u):
// computes exact ||x||_1 and ||x - fl_fp16(64*x)/64||_1 (rounded up conservatively by 1.001x)
// so benign tiny channels (~1e-8) or isolated outlier channels do not trigger false FP64 fallbacks.
__device__ __forceinline__ void volta_scan_scaled64_stats(const __nv_bfloat16* x_tok, int k,
                                                          float& x_l1_out, float& err_l1_out) {
    const int lane    = threadIdx.x & 31;
    const int vecs    = k >> 3;
    const auto* x_u4  = reinterpret_cast<const uint4*>(x_tok);
    float l1          = 0.0f;
    float err_l1      = 0.0f;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 raw         = __ldg(x_u4 + v);
        const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w = words[j];
            const float2 f   = common::bf16x2_bits_to_float2(w);
            l1 += fabsf(f.x) + fabsf(f.y);
            const unsigned m = w & 0x7fff7fffu;
            if (__builtin_expect((((m + 0x7fff7fffu) & ~(m + 0x4c004c00u)) & 0x80008000u) != 0u,
                                 false)) {
                const half2 h    = __floats2half2_rn(f.x * 64.0f, f.y * 64.0f);
                const float2 rep = __half22float2(h);
                err_l1 += fabsf(f.x - rep.x * (1.0f / 64.0f)) +
                          fabsf(f.y - rep.y * (1.0f / 64.0f));
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        l1 += __shfl_xor_sync(0xffffffffu, l1, d);
        err_l1 += __shfl_xor_sync(0xffffffffu, err_l1, d);
    }
    x_l1_out   = l1 * 1.001f;
    err_l1_out = err_l1 * 1.001f;
}

// Exponent-safe scale composition: fast FP32 path when intermediate stays in normal FP32 range,
// FP64 fallback on intermediate overflow or subnormal/zero underflow before applying row_scale.
__device__ __forceinline__ float volta_apply_scales_safe(float acc, float factor, float wf) {
    const float mid   = acc * factor;
    const unsigned mb = __float_as_uint(mid) & 0x7f800000u;
    if (__builtin_expect((mb != 0u && mb != 0x7f800000u) || acc == 0.0f, true)) {
        return mid * wf;
    }
    return static_cast<float>((static_cast<double>(acc) * static_cast<double>(factor)) *
                              static_cast<double>(wf));
}

__device__ __forceinline__ float volta_apply_scales_safe_256(float acc, float inv_scale, float wf) {
    const float s1     = acc * 256.0f;
    const float mid    = s1 * inv_scale;
    const unsigned s1b = __float_as_uint(s1) & 0x7f800000u;
    const unsigned mb  = __float_as_uint(mid) & 0x7f800000u;
    if (__builtin_expect((s1b != 0u && s1b != 0x7f800000u && mb != 0u && mb != 0x7f800000u) ||
                             acc == 0.0f,
                         true)) {
        return mid * wf;
    }
    return static_cast<float>(
        ((static_cast<double>(acc) * 256.0) * static_cast<double>(inv_scale)) *
        static_cast<double>(wf));
}

template <class Operands>
__device__ __forceinline__ double volta_correct_f64(Operands p, int row, int token, double value,
                                                    const VoltaActivationResiduals& residuals) {
    const int begin = token * p.k;
    for (unsigned i = 0; i < residuals.count; ++i) {
        const int k = residuals.index[i] - begin;
        if (k >= 0 && k < p.k) {
            value = fma(static_cast<double>(residuals.value[i]),
                        static_cast<double>(volta_weight(p, row, k)), value);
        }
    }
    return value;
}

// Warp-cooperative exact exponent-binned FP64 fallback dot product (0 SMEM, 0 LOCAL, 0 STACK).
// Pass 1 computes both signed sum and ||x_k w_k||_1 in FP64 (using coalesced 16B uint4 loads for
// FP8). By Higham Theorem 3.1 (u_64 = 2^-53), when total_abs * 1e-6 <= |total_sum| Pass 1 is
// proven accurate to <= 1e-6 relative error (single pass). Otherwise (genuine cancellation across
// extreme exponent spans, e.g. 2^60, -2^60, 1), folds occupied 16-bit exponent bins high-to-low
// with Knuth TwoSum double-double accumulation.
template <class Operands>
__device__ __forceinline__ float volta_fallback_dot_f64(Operands p, int row, int token) {
    const int lane           = threadIdx.x & 31;
    const std::int64_t tbase = std::int64_t(token) * p.k;
    double sum               = 0.0;
    double abs_sum           = 0.0;
    const bool fp8_vec16     = (!volta_nvfp4_v<Operands>) && ((p.k & 15) == 0);
    if constexpr (!volta_nvfp4_v<Operands>) {
        if (fp8_vec16) {
            const int groups = p.k >> 4;
            for (int g = lane; g < groups; g += 32) {
                uint4 codes;
                if constexpr (volta_packed_v<Operands>) {
                    codes = __ldg(reinterpret_cast<const uint4*>(
                        p.codes + volta_qpn_fragment(row, g, p.k) * 16));
                } else {
                    codes = __ldg(reinterpret_cast<const uint4*>(
                        p.codes + std::int64_t(row) * p.k + g * 16));
                }
                const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(p.x + tbase + g * 16));
                const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(p.x + tbase + g * 16 + 8));
                const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
                const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const half2 h0  = volta_fp8_unscaled(cw[i] & 255u, (cw[i] >> 8) & 255u);
                    const half2 h1  = volta_fp8_unscaled((cw[i] >> 16) & 255u, (cw[i] >> 24) & 255u);
                    const float2 w0 = __half22float2(h0);
                    const float2 w1 = __half22float2(h1);
                    const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
                    const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
                    const double p0 = double(a0.x) * double(w0.x);
                    const double p1 = double(a0.y) * double(w0.y);
                    const double p2 = double(a1.x) * double(w1.x);
                    const double p3 = double(a1.y) * double(w1.y);
                    sum += (p0 + p1) + (p2 + p3);
                    abs_sum += (fabs(p0) + fabs(p1)) + (fabs(p2) + fabs(p3));
                }
            }
            const double wf      = static_cast<double>(volta_weight_factor(p, row)) * 256.0;
            const double tot_sum = volta_warp_reduce_sum_f64(sum);
            const double tot_abs = volta_warp_reduce_sum_f64(abs_sum);
            if (__builtin_expect(
                    isfinite(tot_sum) && isfinite(tot_abs) &&
                        (tot_abs == 0.0 ||
                         tot_abs * (static_cast<double>(p.k) * 1.12e-11) <= fabs(tot_sum)),
                    true)) {
                return static_cast<float>(tot_sum * wf);
            }
            unsigned lane_bins = 0u;
            unsigned nf_flags  = 0u;
            for (int g = lane; g < groups; g += 32) {
                uint4 codes;
                if constexpr (volta_packed_v<Operands>) {
                    codes = __ldg(reinterpret_cast<const uint4*>(
                        p.codes + volta_qpn_fragment(row, g, p.k) * 16));
                } else {
                    codes = __ldg(reinterpret_cast<const uint4*>(
                        p.codes + std::int64_t(row) * p.k + g * 16));
                }
                const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(p.x + tbase + g * 16));
                const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(p.x + tbase + g * 16 + 8));
                const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
                const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const half2 h0  = volta_fp8_unscaled(cw[i] & 255u, (cw[i] >> 8) & 255u);
                    const half2 h1  = volta_fp8_unscaled((cw[i] >> 16) & 255u, (cw[i] >> 24) & 255u);
                    const float2 w0 = __half22float2(h0);
                    const float2 w1 = __half22float2(h1);
                    const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
                    const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
                    const double pr[4]{double(a0.x) * double(w0.x), double(a0.y) * double(w0.y),
                                       double(a1.x) * double(w1.x), double(a1.y) * double(w1.y)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (!isfinite(pr[j]))
                            nf_flags |= isnan(pr[j]) ? 1u : (pr[j] > 0.0 ? 2u : 4u);
                        else if (pr[j] != 0.0)
                            lane_bins |= (1u << volta_exp_bin_f64(pr[j]));
                    }
                }
            }
            nf_flags = volta_warp_or_u32(nf_flags);
            if (nf_flags != 0u) {
                if ((nf_flags & 1u) != 0u || nf_flags == 6u) return __int_as_float(0x7fc00000);
                const double inf_v = (nf_flags & 2u) != 0u
                                         ? __longlong_as_double(0x7ff0000000000000ULL)
                                         : __longlong_as_double(0xfff0000000000000ULL);
                return static_cast<float>(inf_v * wf);
            }
            unsigned used_bins = volta_warp_or_u32(lane_bins);
            if (used_bins == 0u) return static_cast<float>(0.0 * wf);
            double hi = 0.0, lo = 0.0;
            while (used_bins != 0u) {
                const int b = 31 - __clz(used_bins);
                used_bins &= ~(1u << b);
                double bsum = 0.0;
                for (int g = lane; g < groups; g += 32) {
                    uint4 codes;
                    if constexpr (volta_packed_v<Operands>) {
                        codes = __ldg(reinterpret_cast<const uint4*>(
                            p.codes + volta_qpn_fragment(row, g, p.k) * 16));
                    } else {
                        codes = __ldg(reinterpret_cast<const uint4*>(
                            p.codes + std::int64_t(row) * p.k + g * 16));
                    }
                    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(p.x + tbase + g * 16));
                    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(p.x + tbase + g * 16 + 8));
                    const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
                    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const half2 h0  = volta_fp8_unscaled(cw[i] & 255u, (cw[i] >> 8) & 255u);
                        const half2 h1  = volta_fp8_unscaled((cw[i] >> 16) & 255u, (cw[i] >> 24) & 255u);
                        const float2 w0 = __half22float2(h0);
                        const float2 w1 = __half22float2(h1);
                        const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
                        const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
                        const double pr[4]{double(a0.x) * double(w0.x), double(a0.y) * double(w0.y),
                                           double(a1.x) * double(w1.x), double(a1.y) * double(w1.y)};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (pr[j] != 0.0 && volta_exp_bin_f64(pr[j]) == b) bsum += pr[j];
                        }
                    }
                }
                bsum = volta_warp_reduce_sum_f64(bsum);
                if (bsum != 0.0) volta_dd_add(hi, lo, bsum);
            }
            return static_cast<float>((hi + lo) * wf);
        }
    }
    for (int k = lane; k < p.k; k += 32) {
        const double prod = static_cast<double>(__bfloat162float(p.x[tbase + k])) *
                            static_cast<double>(volta_weight(p, row, k));
        sum += prod;
        abs_sum += fabs(prod);
    }
    const double wf      = static_cast<double>(volta_weight_factor(p, row));
    const double tot_sum = volta_warp_reduce_sum_f64(sum);
    const double tot_abs = volta_warp_reduce_sum_f64(abs_sum);
    if (__builtin_expect(
            isfinite(tot_sum) && isfinite(tot_abs) &&
                (tot_abs == 0.0 ||
                 tot_abs * (static_cast<double>(p.k) * 1.12e-11) <= fabs(tot_sum)),
            true)) {
        return static_cast<float>(tot_sum * wf);
    }
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
    for (int k = lane; k < p.k; k += 32) {
        const double prod = static_cast<double>(__bfloat162float(p.x[tbase + k])) *
                            static_cast<double>(volta_weight(p, row, k));
        if (!isfinite(prod))
            nf_flags |= isnan(prod) ? 1u : (prod > 0.0 ? 2u : 4u);
        else if (prod != 0.0)
            lane_bins |= (1u << volta_exp_bin_f64(prod));
    }
    nf_flags = volta_warp_or_u32(nf_flags);
    if (nf_flags != 0u) {
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) return __int_as_float(0x7fc00000);
        const double inf_v = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                                   : __longlong_as_double(0xfff0000000000000ULL);
        return static_cast<float>(inf_v * wf);
    }
    unsigned used_bins = volta_warp_or_u32(lane_bins);
    if (used_bins == 0u) return static_cast<float>(0.0 * wf);
    double hi = 0.0, lo = 0.0;
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bsum = 0.0;
        for (int k = lane; k < p.k; k += 32) {
            const double prod = static_cast<double>(__bfloat162float(p.x[tbase + k])) *
                                static_cast<double>(volta_weight(p, row, k));
            if (prod != 0.0 && volta_exp_bin_f64(prod) == b) bsum += prod;
        }
        bsum = volta_warp_reduce_sum_f64(bsum);
        if (bsum != 0.0) volta_dd_add(hi, lo, bsum);
    }
    return static_cast<float>((hi + lo) * wf);
}

// Coalesced warp-cooperative exact FP64 fallback reading predecoded row-major FP16 weights
// (exact bit-for-bit representation of all FP8 E4M3 and NVFP4 E2M1*E4M3 weights, including NaNs).
// Pass 1 is 100% branchless pure FP64; exact non-finite & 20-bin Knuth TwoSum only runs on
// genuine extreme cancellation or non-finite products.
template <class Operands>
__device__ __forceinline__ float volta_fallback_dot_predecoded_f64(
    Operands p, const half* __restrict__ weights, int row, int token) {
    const int lane           = threadIdx.x & 31;
    const std::int64_t tbase = std::int64_t(token) * p.k;
    const std::int64_t wbase = std::int64_t(row) * p.k;
    const int vecs           = p.k >> 3;
    double sum               = 0.0;
    double abs_sum           = 0.0;
    const auto* x_u4         = reinterpret_cast<const uint4*>(p.x + tbase);
    const auto* w_u4         = reinterpret_cast<const uint4*>(weights + wbase);
    for (int v = lane; v < vecs; v += 32) {
        const uint4 xv = __ldg(x_u4 + v);
        const uint4 wv = __ldg(w_u4 + v);
        const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
        const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a  = common::bf16x2_bits_to_float2(xw[i]);
            const float2 w  = __half22float2(wh[i]);
            const double p0 = double(a.x) * double(w.x);
            const double p1 = double(a.y) * double(w.y);
            sum += p0 + p1;
            abs_sum += fabs(p0) + fabs(p1);
        }
    }
    const double wf      = static_cast<double>(volta_weight_factor(p, row));
    const double tot_sum = volta_warp_reduce_sum_f64(sum);
    const double tot_abs = volta_warp_reduce_sum_f64(abs_sum);
    if (__builtin_expect(
            isfinite(tot_sum) && isfinite(tot_abs) &&
                (tot_abs == 0.0 ||
                 tot_abs * (static_cast<double>(p.k) * 1.12e-11) <= fabs(tot_sum)),
            true)) {
        return static_cast<float>(tot_sum * wf);
    }
    unsigned lane_bins = 0u;
    unsigned nf_flags  = 0u;
    for (int v = lane; v < vecs; v += 32) {
        const uint4 xv = __ldg(x_u4 + v);
        const uint4 wv = __ldg(w_u4 + v);
        const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
        const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 a  = common::bf16x2_bits_to_float2(xw[i]);
            const float2 w  = __half22float2(wh[i]);
            const double p0 = double(a.x) * double(w.x);
            const double p1 = double(a.y) * double(w.y);
            if (!isfinite(p0))
                nf_flags |= isnan(p0) ? 1u : (p0 > 0.0 ? 2u : 4u);
            else if (p0 != 0.0)
                lane_bins |= (1u << volta_exp_bin_f64(p0));
            if (!isfinite(p1))
                nf_flags |= isnan(p1) ? 1u : (p1 > 0.0 ? 2u : 4u);
            else if (p1 != 0.0)
                lane_bins |= (1u << volta_exp_bin_f64(p1));
        }
    }
    nf_flags = volta_warp_or_u32(nf_flags);
    if (nf_flags != 0u) {
        if ((nf_flags & 1u) != 0u || nf_flags == 6u) return __int_as_float(0x7fc00000);
        const double inf_v = (nf_flags & 2u) != 0u ? __longlong_as_double(0x7ff0000000000000ULL)
                                                   : __longlong_as_double(0xfff0000000000000ULL);
        return static_cast<float>(inf_v * wf);
    }
    unsigned used_bins = volta_warp_or_u32(lane_bins);
    if (used_bins == 0u) return static_cast<float>(0.0 * wf);
    double hi = 0.0, lo = 0.0;
    while (used_bins != 0u) {
        const int b = 31 - __clz(used_bins);
        used_bins &= ~(1u << b);
        double bsum = 0.0;
        for (int v = lane; v < vecs; v += 32) {
            const uint4 xv = __ldg(x_u4 + v);
            const uint4 wv = __ldg(w_u4 + v);
            const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
            const half2* wh = reinterpret_cast<const half2*>(&wv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 a  = common::bf16x2_bits_to_float2(xw[i]);
                const float2 w  = __half22float2(wh[i]);
                const double p0 = double(a.x) * double(w.x);
                const double p1 = double(a.y) * double(w.y);
                if (p0 != 0.0 && volta_exp_bin_f64(p0) == b) bsum += p0;
                if (p1 != 0.0 && volta_exp_bin_f64(p1) == b) bsum += p1;
            }
        }
        bsum = volta_warp_reduce_sum_f64(bsum);
        if (bsum != 0.0) volta_dd_add(hi, lo, bsum);
    }
    return static_cast<float>((hi + lo) * wf);
}

// Single-pass register-cached activation prep for K <= Vecs * 1024 (K divisible by 8).
// Reads BF16 input from HBM once on the exact fast path (zero second pass, vectorized half2).
template <int Vecs>
__global__ __launch_bounds__(128, 4) void volta_prepare_activation_fast(
    const __nv_bfloat16* __restrict__ x, int k, VoltaPreparedActivation prepared) {
    __shared__ unsigned extrema[8];
    __shared__ float s_norms[8];
    __shared__ VoltaActivationResiduals residuals;
    const int tid       = int(threadIdx.x);
    const int k8        = k >> 3;
    const std::int64_t begin = std::int64_t(blockIdx.x) * k;
    const auto* x_row   = reinterpret_cast<const uint4*>(x + begin);
    auto* dst_row       = reinterpret_cast<uint4*>(prepared.values + begin);

    uint4 raw[Vecs];
    unsigned largest = 0u, smallest = 0x7fffu;
#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int idx = tid + v * 128;
        if (idx < k8) {
            raw[v] = __ldg(x_row + idx);
            const unsigned words[4]{raw[v].x, raw[v].y, raw[v].z, raw[v].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
                largest  = max(largest, max(lo, hi));
                smallest = min(smallest, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
            }
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        largest  = max(largest, __shfl_down_sync(0xffffffffu, largest, delta));
        smallest = min(smallest, __shfl_down_sync(0xffffffffu, smallest, delta));
    }
    if ((tid & 31) == 0) {
        extrema[tid >> 5]       = largest;
        extrema[4 + (tid >> 5)] = smallest;
    }
    __syncthreads();
    largest  = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    smallest = min(min(extrema[4], extrema[5]), min(extrema[6], extrema[7]));

    const int exponent = min(120, max(-120, 15 - (int(largest >> 7) - 127)));
    const bool exact =
        largest < 0x7f80u && smallest >= 128u && int(smallest >> 7) + exponent >= 110;
    const float scale = __uint_as_float(unsigned(exponent + 127) << 23);

    auto& tile             = prepared.tiles[blockIdx.x];
    bool fallback          = false;
    unsigned res_nonfinite = 0u;
    if (!__builtin_expect(exact, true)) {
        fallback      = volta_activation_residuals(x + begin, k, scale, residuals, false);
        res_nonfinite = residuals.nonfinite;
        if (!fallback && tid < int(residuals.count)) {
            tile.residuals.index[tid] = residuals.index[tid];
            tile.residuals.value[tid] = residuals.value[tid];
        }
    }

    float sum_l1_s    = 0.0f;
    float sum_l2_sq_s = 0.0f;
#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int idx = tid + v * 128;
        if (idx < k8) {
            const unsigned words[4]{raw[v].x, raw[v].y, raw[v].z, raw[v].w};
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = common::bf16x2_bits_to_float2(words[j]);
                const float sx = f.x * scale;
                const float sy = f.y * scale;
                sum_l1_s += fabsf(sx) + fabsf(sy);
                sum_l2_sq_s = fmaf(sx, sx, fmaf(sy, sy, sum_l2_sq_s));
                h[j]        = __floats2half2_rn(sx, sy);
            }
            dst_row[idx] = *reinterpret_cast<const uint4*>(h);
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        sum_l1_s += __shfl_down_sync(0xffffffffu, sum_l1_s, delta);
        sum_l2_sq_s += __shfl_down_sync(0xffffffffu, sum_l2_sq_s, delta);
    }
    if ((tid & 31) == 0) {
        s_norms[tid >> 5]       = sum_l1_s;
        s_norms[4 + (tid >> 5)] = sum_l2_sq_s;
    }
    __syncthreads();
    if (tid == 0) {
        const double inv = static_cast<double>(volta_inverse_scale(scale));
        const double l1  = (static_cast<double>(s_norms[0]) + static_cast<double>(s_norms[1]) +
                           static_cast<double>(s_norms[2]) + static_cast<double>(s_norms[3])) *
                          inv;
        const double l2_sq = static_cast<double>(s_norms[4]) + static_cast<double>(s_norms[5]) +
                             static_cast<double>(s_norms[6]) + static_cast<double>(s_norms[7]);
        const float x_l1 = (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(l1);
        const float x_l2 =
            (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(sqrt(l2_sq) * inv);
        const std::uint16_t l1_bf16 = volta_f32_to_bf16_ru(x_l1);
        const std::uint16_t l2_bf16 = volta_f32_to_bf16_ru(x_l2);
        tile.scale                  = scale;
        tile.fallback               = fallback;
        tile.x_l1_bf16              = l1_bf16;
        tile.residuals.count        = exact ? 0u : residuals.count;
        tile.residuals.nonfinite    = (unsigned(l2_bf16) << 16) | (res_nonfinite & 1u);
    }
}

template <int Tokens>
__global__ void volta_prepare_activation(const __nv_bfloat16* x, int k, int tokens,
                                         VoltaPreparedActivation prepared) {
    __shared__ unsigned extrema[8];
    __shared__ float s_norms[8];
    __shared__ VoltaActivationResiduals residuals;
    const int tid   = int(threadIdx.x);
    const int begin = int(blockIdx.x) * Tokens * k;
    const int count = min(Tokens, tokens - int(blockIdx.x) * Tokens) * k;
    bool exact;
    const float scale = volta_activation_scale(x + begin, count, extrema, exact);
    const unsigned largest =
        max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    const bool fallback = volta_activation_residuals(x + begin, count, scale, residuals, exact);
    auto& tile          = prepared.tiles[blockIdx.x];
    if (!fallback && tid < int(residuals.count)) {
        tile.residuals.index[tid] = residuals.index[tid];
        tile.residuals.value[tid] = residuals.value[tid];
    }
    float sum_l1_s    = 0.0f;
    float sum_l2_sq_s = 0.0f;
    for (int i = tid * 8; i < count; i += 128 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + begin + i));
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = common::bf16x2_bits_to_float2(words[j]);
            const float sx = f.x * scale;
            const float sy = f.y * scale;
            sum_l1_s += fabsf(sx) + fabsf(sy);
            sum_l2_sq_s = fmaf(sx, sx, fmaf(sy, sy, sum_l2_sq_s));
            h[j]        = __floats2half2_rn(sx, sy);
        }
        *reinterpret_cast<uint4*>(prepared.values + begin + i) =
            *reinterpret_cast<const uint4*>(h);
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        sum_l1_s += __shfl_down_sync(0xffffffffu, sum_l1_s, delta);
        sum_l2_sq_s += __shfl_down_sync(0xffffffffu, sum_l2_sq_s, delta);
    }
    if ((tid & 31) == 0) {
        s_norms[tid >> 5]       = sum_l1_s;
        s_norms[4 + (tid >> 5)] = sum_l2_sq_s;
    }
    __syncthreads();
    if (tid == 0) {
        const double inv = static_cast<double>(volta_inverse_scale(scale));
        const double l1  = (static_cast<double>(s_norms[0]) + static_cast<double>(s_norms[1]) +
                           static_cast<double>(s_norms[2]) + static_cast<double>(s_norms[3])) *
                          inv;
        const double l2_sq = static_cast<double>(s_norms[4]) + static_cast<double>(s_norms[5]) +
                             static_cast<double>(s_norms[6]) + static_cast<double>(s_norms[7]);
        const float x_l1 = (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(l1);
        const float x_l2 =
            (largest >= 0x7f80u) ? __int_as_float(0x7f800000) : static_cast<float>(sqrt(l2_sq) * inv);
        const std::uint16_t l1_bf16 = volta_f32_to_bf16_ru(x_l1);
        const std::uint16_t l2_bf16 = volta_f32_to_bf16_ru(x_l2);
        tile.scale                  = scale;
        tile.fallback               = fallback;
        tile.x_l1_bf16              = l1_bf16;
        tile.residuals.count        = residuals.count;
        tile.residuals.nonfinite    = (unsigned(l2_bf16) << 16) | (residuals.nonfinite & 1u);
    }
}

inline void launch_volta_prepare_activation(const __nv_bfloat16* x, int k, int tokens,
                                            VoltaPreparedActivation prepared, cudaStream_t stream) {
    if ((k & 7) == 0 && k <= 1024) {
        volta_prepare_activation_fast<1><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else if ((k & 7) == 0 && k <= 2048) {
        volta_prepare_activation_fast<2><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else if ((k & 7) == 0 && k <= 4096) {
        volta_prepare_activation_fast<4><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else {
        volta_prepare_activation<1><<<tokens, 128, 0, stream>>>(x, k, tokens, prepared);
    }
}

} // namespace ninfer::ops::detail
