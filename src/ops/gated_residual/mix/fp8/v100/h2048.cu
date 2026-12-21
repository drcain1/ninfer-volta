#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/kernel/combine.cuh"
#include "ops/gated_residual/kernel/norm_word.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/fp8.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer {
void register_device_teardown_callback(void (*fn)(int device_id)) noexcept;
} // namespace ninfer

namespace ninfer::ops::detail {
bool volta_cublas_prepare(cudaStream_t stream);
bool volta_cublas_gemm_tn_ws(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                             int n, int k, float alpha, cudaStream_t stream, void* ws,
                             std::size_t ws_bytes);
} // namespace ninfer::ops::detail

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {

constexpr int kWidth   = 2048;
constexpr int kStreams = hc::kStreams; // 4
constexpr int kTotal   = kWidth * kStreams; // 8192
constexpr int kRank    = 256;
constexpr int kPartStride    = kRank + kStreams; // 260 (256 down + 4 inject rows)
constexpr int kFusedGemvMaxM        = 2;
constexpr int kFusedHmmaMaxM        = 16;
constexpr int kFusedHmmaBatchedMaxM = 16;   // fused HMMA only for decode/spec (M <= 16)
constexpr int kCublasPrefillMinM    = 1025; // legacy prefill beats cuBLAS for 17 <= M <= 1024
constexpr int kChunk                = 512;
constexpr int kPrefillChunk         = 4096;
constexpr int kDownSplitSmall       = 32;

__device__ __forceinline__ float v100_fast_silu(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float v100_fast_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ int hc_w_row(int row) {
    return (row & ~12) | ((row & 4) << 1) | ((row & 8) >> 1);
}

__device__ __forceinline__ int hc_u_col(int tok, int k) {
    return k ^ (k >> 3) ^ (tok & 7);
}

__device__ __forceinline__ int hc_pcol(int tok, int col) {
    return col ^ (tok & 5) ^ ((tok & 3) << 3);
}

// SWAR E4M3FN quad decode -> 2 half2 scaled by 2^-8 (exact for all E4M3FN codes including
// subnormals and 0x7f/0xff NaNs; 2^8 factor restored once in each kernel's FP32 epilogue).
__device__ __forceinline__ void fp8_u32_to_half2x2(unsigned word, half2& h0, half2& h1) {
    const unsigned p0       = __byte_perm(word, word, 0x0110);
    const unsigned p1       = __byte_perm(word, word, 0x2332);
    unsigned v0             = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    unsigned v1             = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    const unsigned nan_mask = ((word & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
    if (__builtin_expect(nan_mask != 0u, false)) {
        if (nan_mask & 0x00000080u) v0 |= 0x00007fffu;
        if (nan_mask & 0x00008000u) v0 |= 0x7fff0000u;
        if (nan_mask & 0x00800000u) v1 |= 0x00007fffu;
        if (nan_mask & 0x80000000u) v1 |= 0x7fff0000u;
    }
    h0 = *reinterpret_cast<const half2*>(&v0);
    h1 = *reinterpret_cast<const half2*>(&v1);
}

__device__ __forceinline__ float inverse_pow2(float scale) {
    return __uint_as_float((254u - (__float_as_uint(scale) >> 23)) << 23);
}

// Multiply an FP8-decoded (2^-8 scaled) dot by row_scale * 256 without overflowing row_scale >= 2^120.
__device__ __forceinline__ float apply_fp8_row_scale_256(float dot, __nv_bfloat16 row_scale) {
    const unsigned bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    const float sc      = __bfloat162float(row_scale);
    if (__builtin_expect(bits < 0x7b80u, true)) return dot * (sc * 256.0f);
    return (dot * 256.0f) * sc;
}

__device__ __forceinline__ float apply_fp8_row_scale_64(float dot, __nv_bfloat16 row_scale) {
    const unsigned bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    const float sc      = __bfloat162float(row_scale);
    if (__builtin_expect(bits < 0x7c80u, true)) return dot * (sc * 64.0f);
    return (dot * 64.0f) * sc;
}

__device__ __forceinline__ float apply_fp8_scale_bits_256(float dot, unsigned bf16_bits) {
    const float sc = __uint_as_float(bf16_bits << 16);
    if (__builtin_expect((bf16_bits & 0x7fffu) < 0x7b80u, true)) return dot * (sc * 256.0f);
    return (dot * 256.0f) * sc;
}

// Check whether a nonzero down-projection conversion-error bound can perturb the BF16-rounded
// SiLU output (including crossing a BF16 rounding midpoint or the non-monotonic SiLU minimum).
__device__ __forceinline__ bool down_err_may_flip_bf16_silu(float acc, float dn_err_bound,
                                                            __nv_bfloat16 row_scale) {
    if (!isfinite(dn_err_bound) || !isfinite(acc)) return true;
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits == 0u) return false;
    const float x_hat  = apply_fp8_row_scale_64(acc, row_scale);
    const float dx_raw = fabsf(apply_fp8_row_scale_64(dn_err_bound, row_scale));
    if (!isfinite(x_hat) || !isfinite(dx_raw) || dx_raw == 0.0f) return true;
    const float dx = __fadd_ru(__fmul_ru(dx_raw, 1.0001f), 4.0f * 1.1920929e-7f * fabsf(x_hat));
    if (!isfinite(dx)) return true;
    const float x_lo = __fsub_rd(x_hat, dx);
    const float x_hi = __fadd_ru(x_hat, dx);
    if (!isfinite(x_lo) || !isfinite(x_hi)) return true;
    const unsigned u_lo = __bfloat16_as_ushort(common::bf16_rn(common::silu(x_lo)));
    const unsigned u_hi = __bfloat16_as_ushort(common::bf16_rn(common::silu(x_hi)));
    if (u_lo != u_hi) return true;
    if (x_lo <= -1.270f && x_hi >= -1.285f && u_lo != 0xbe8fu) return true;
    return false;
}

// Check whether FP32 HMMA / split-K accumulation error can perturb SiLU beyond 1/4 BF16 ULP
// (or 1e-3 abs floor), catching catastrophic cancellation even when BF16->FP16 conversion is exact.
__device__ __forceinline__ bool down_acc_may_corrupt_silu(float acc, float acc_err,
                                                          __nv_bfloat16 row_scale) {
    if (__builtin_expect(!isfinite(acc) || !isfinite(acc_err), false)) return true;
    const unsigned sc_bits = unsigned(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits == 0u) return false;
    const float x_hat  = apply_fp8_row_scale_64(acc, row_scale);
    const float dx_acc = fabsf(apply_fp8_row_scale_64(acc_err, row_scale));
    // Globally |silu'(x)| <= 1.10, so dx_acc <= 0.0009 guarantees |delta silu| < 0.001 without expf.
    if (__builtin_expect(dx_acc <= 0.0009f && isfinite(x_hat), true)) return false;
    if (!isfinite(x_hat) || !isfinite(dx_acc)) return true;
    const float y_hat = common::silu(x_hat);
    const float x_lo  = __fsub_rd(x_hat, dx_acc);
    const float x_hi  = __fadd_ru(x_hat, dx_acc);
    if (!isfinite(x_lo) || !isfinite(x_hi)) return true;
    float dy = fmaxf(fabsf(common::silu(x_hi) - y_hat), fabsf(common::silu(x_lo) - y_hat));
    if (x_lo <= -1.270f && x_hi >= -1.285f) dy = fmaxf(dy, fabsf(-0.27846454f - y_hat));
    return dy > 0.002f * fabsf(y_hat) + 0.001f;
}

__device__ __forceinline__ double half_warp_xor_sum_f64(unsigned mask, double v) {
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(mask, __double2loint(v), d, 16);
        const int hi = __shfl_xor_sync(mask, __double2hiint(v), d, 16);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__device__ __forceinline__ double dot_fp8_bf16_k16_f64(double sum, uint4 codes, uint4 x0,
                                                       uint4 x1) {
    const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 h0, h1;
        fp8_u32_to_half2x2(cw[i], h0, h1);
        const float2 w0 = __half22float2(h0);
        const float2 w1 = __half22float2(h1);
        const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
        const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
        sum             = fma(double(a0.x), double(w0.x), fma(double(a0.y), double(w0.y), sum));
        sum             = fma(double(a1.x), double(w1.x), fma(double(a1.y), double(w1.y), sum));
    }
    return sum;
}

__device__ __forceinline__ double warp_xor_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), d);
        const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), d);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__device__ __forceinline__ float dot_fp8_bf16_k16(float sum, uint4 codes, uint4 x0, uint4 x1) {
    const unsigned cw[4]{codes.x, codes.y, codes.z, codes.w};
    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 h0, h1;
        fp8_u32_to_half2x2(cw[i], h0, h1);
        const float2 w0 = __half22float2(h0);
        const float2 w1 = __half22float2(h1);
        const float2 a0 = common::bf16x2_bits_to_float2(xv[2 * i]);
        const float2 a1 = common::bf16x2_bits_to_float2(xv[2 * i + 1]);
        sum             = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, sum));
        sum             = fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sum));
    }
    return sum;
}

// Convert 8 BF16s scaled by 64 (2^6) to FP16 while accumulating exact unscaled L1 conversion error
// (+Inf on overflow/nonfinite) and tracking max magnitude bits (for intra-warp cancellation guard).
// BF16 magnitudes in [2^-23, 1020] ([0x3400, 0x447f]) convert to FP16 bit-exactly with zero loss.
__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_err_scaled64(uint4 raw, float& err_l1,
                                                                  unsigned& max_bits) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst    = reinterpret_cast<half2*>(&out);
    bool any_bad = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned lo = w & 0x7fffu;
        const unsigned hi = (w >> 16) & 0x7fffu;
        max_bits          = max(max_bits, max(lo, hi));
        const float2 fv   = common::bf16x2_bits_to_float2(w);
        dst[j]            = __floats2half2_rn(fv.x * 64.0f, fv.y * 64.0f);
        any_bad |= (lo != 0u && (lo - 0x3400u) >= 0x1080u) |
                   (hi != 0u && (hi - 0x3400u) >= 0x1080u);
    }
    if (__builtin_expect(any_bad, false)) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w  = words[j];
            const unsigned lo = w & 0x7fffu;
            const unsigned hi = (w >> 16) & 0x7fffu;
            if (lo >= 0x4480u || hi >= 0x4480u) {
                err_l1 = CUDART_INF_F;
            } else if ((lo != 0u && lo < 0x3400u) || (hi != 0u && hi < 0x3400u)) {
                const float2 fv = common::bf16x2_bits_to_float2(w);
                const float2 hf = __half22float2(dst[j]);
                err_l1 += fabsf(fv.x - hf.x * (1.0f / 64.0f)) +
                          fabsf(fv.y - hf.y * (1.0f / 64.0f));
            }
        }
    }
    return out;
}

// Compute all 4 BF16 injection dots in a single pass over z[8192, M].
__global__ __launch_bounds__(256) void hc_inject_v100_kernel(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ out_j, int count) {
    const int tok = int(blockIdx.x);
    if (tok >= count) return;
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* zx = z + std::int64_t(tok) * kTotal;

    float dots[kStreams]{};
    for (int i = tid * 8; i < kTotal; i += 256 * 8) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(zx + i));
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(w_inj + s * kTotal + i));
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            dots[s] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[s]));
            dots[s] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[s]));
            dots[s] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[s]));
            dots[s] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[s]));
        }
    }
    __shared__ float sums[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float v = common::warp_reduce_sum(dots[s]);
        if (lane == 0) sums[s][warp] = v;
    }
    __syncthreads();
    if (tid < kStreams) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[tid][w];
        out_j[std::int64_t(tok) * kStreams + tid] = 2.0f * common::sigmoid(total * 0.25f);
    }
}

// ---------- Combine-Norm + FP16 Prep + Inject (3 <= M <= 16): 4*M CTAs x 256 threads ----------
// In-place residual update, BF16 z_norm, L2-resident FP16 z_fp16, stream max_abs, and optional
// w_inj partial dots while normalized values are live in registers.
template <bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_combine_norm_inject_fp16_v100_kernel(
    hc::Operands o, __nv_bfloat16* __restrict__ z_norm_dst, half* __restrict__ z_fp16_dst,
    float* __restrict__ down_sum, float* __restrict__ down_abs_sum,
    float2* __restrict__ stream_err, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ inj_partials) {
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    const int s             = int(blockIdx.x); // 0..3
    const int tok           = int(blockIdx.y); // 0..m-1
    const int tid           = int(threadIdx.x); // 0..255
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const std::int64_t row  = std::int64_t(tok) * kStreams + s;
    const int elem          = tid * 8;

    if (s == 0) {
        down_sum[std::int64_t(tok) * kRank + tid]     = 0.0f;
        down_abs_sum[std::int64_t(tok) * kRank + tid] = 0.0f;
    }

    const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth + elem));
    // Ordinary vector load for o.input since it may alias o.residual in place.
    const uint4 h_bits = *reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(o.input) + row * kWidth + elem);
    const uint4 y_bits = __ldg(reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(tok) * kWidth + elem));

    // Prefetch first two injection weight vectors before the RMS reduction barrier.
    uint4 inj_w0{}, inj_w1{};
    if constexpr (HasInject) {
        inj_w0 = __ldg(reinterpret_cast<const uint4*>(w_inj + 0 * kTotal + s * kWidth + elem));
        inj_w1 = __ldg(reinterpret_cast<const uint4*>(w_inj + 1 * kTotal + s * kWidth + elem));
    }

    const auto gain = common::load_vec<common::Bf16x8Pack>(&gain_bits);
    auto h          = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto y    = common::load_vec<common::Bf16x8Pack>(&y_bits);
    const float j   = Unit ? 1.0f : o.injection[row];

    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
        const auto f = __bfloat1622float2(h.pair[p]);
        sum          = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
    }
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const float total = common::block_reduce_sum<256>(sum, warp_sums);
    if (tid == 0) inv_s = rsqrtf(total * (1.0f / float(kWidth)) + o.epsilon);
    __syncthreads();
    const float inv = inv_s;

    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
    const uint4 norm_u4 = common::load_vec<uint4>(&norm);

    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(o.residual) + row * kWidth + elem) =
        common::load_vec<uint4>(&h);
    *reinterpret_cast<uint4*>(z_norm_dst + row * kWidth + elem) = norm_u4;

    float local_err    = 0.0f;
    unsigned local_max = 0u;
    const uint4 fp16_u4 = bf16_u4_to_fp16_u4_err_scaled64(norm_u4, local_err, local_max);
    *reinterpret_cast<uint4*>(z_fp16_dst + row * kWidth + elem) = fp16_u4;

    local_err = common::warp_reduce_sum(local_err);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, d));

    __shared__ float warp_err[8];
    __shared__ unsigned warp_max[8];
    __shared__ float warp_inj[kStreams][8];
    if (lane == 0) {
        warp_err[warp] = local_err;
        warp_max[warp] = local_max;
    }

    if constexpr (HasInject) {
        const uint4 inj_w2 =
            __ldg(reinterpret_cast<const uint4*>(w_inj + 2 * kTotal + s * kWidth + elem));
        const uint4 inj_w3 =
            __ldg(reinterpret_cast<const uint4*>(w_inj + 3 * kTotal + s * kWidth + elem));
        const uint4 inj_wv[kStreams]{inj_w0, inj_w1, inj_w2, inj_w3};
        const float2 xf[4]{common::bf16x2_bits_to_float2(norm_u4.x),
                           common::bf16x2_bits_to_float2(norm_u4.y),
                           common::bf16x2_bits_to_float2(norm_u4.z),
                           common::bf16x2_bits_to_float2(norm_u4.w)};
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            const uint4 wv  = inj_wv[r];
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            float dot       = fmaf(xf[0].x, w0.x, xf[0].y * w0.y);
            dot             = fmaf(xf[1].x, w1.x, fmaf(xf[1].y, w1.y, dot));
            dot             = fmaf(xf[2].x, w2.x, fmaf(xf[2].y, w2.y, dot));
            dot             = fmaf(xf[3].x, w3.x, fmaf(xf[3].y, w3.y, dot));
            dot             = common::warp_reduce_sum(dot);
            if (lane == 0) warp_inj[r][warp] = dot;
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (tid < kStreams) {
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) acc += warp_inj[tid][w];
            inj_partials[row * kStreams + tid] = acc;
        } else if (tid == kStreams) {
            float berr    = 0.0f;
            unsigned bmax = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                berr += warp_err[w];
                bmax = max(bmax, warp_max[w]);
            }
            stream_err[row] = make_float2(berr, __uint_as_float(bmax << 16));
        }
    } else {
        if (tid == 0) {
            float berr    = 0.0f;
            unsigned bmax = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                berr += warp_err[w];
                bmax = max(bmax, warp_max[w]);
            }
            stream_err[row] = make_float2(berr, __uint_as_float(bmax << 16));
        }
    }
}

// ---------- Down 3 <= M <= 16: Coalesced 64B Split-K Volta HMMA.884 ----------
template <int Tiles, bool PreFp16 = false>
__global__ __launch_bounds__(128, 4) void hc_down_hmma_small_v100_kernel(
    const void* __restrict__ z_ptr, const std::uint8_t* __restrict__ codes,
    float* __restrict__ partials, float* __restrict__ abs_partials_out,
    float2* __restrict__ split_err, int count) {
    constexpr int kSplitK = kDownSplitSmall; // 16 -> 512 K per block -> 128 CTAs on 80 SMs
    constexpr int kBlockK = kTotal / kSplitK; // 512
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kBlockK / kBK; // 4
    constexpr int kTileN  = Tiles * 8;

    const int row_block   = int(blockIdx.x); // 0..7 (32 rows each)
    const int k_split     = int(blockIdx.y); // 0..15
    const int tok0        = int(blockIdx.z) * kTileN;
    const int local_count = min(kTileN, count - tok0);
    if (local_count <= 0) return;
    const int tid       = int(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int load_row  = tid >> 2; // 0..31
    const int load_col  = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    union alignas(16) {
        half w_s[32 * kStride];   // 8,704 B
        float sm[4][kTileN * 32]; // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float2 s_err[4][kTileN];

    const int g_load_row    = row_block * 32 + load_row;
    const int k_block0      = k_split * kBlockK;
    const auto* w_row       = codes + std::int64_t(g_load_row) * kTotal + k_block0;
    const auto* x_u4        = static_cast<const uint4*>(z_ptr);
    const int wr            = qp * 8 + r;
    const int phys_load_row = hc_w_row(load_row);
    const int phys_wr       = hc_w_row(wr);

    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    uint4 cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    float c[Tiles][8]{};
    float tok_err[Tiles]{};
    unsigned tok_max[Tiles]{};

    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + phys_load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int x_vec0 = (k_block0 + kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok = t * 8 + r;
                uint4 av      = {};
                if (tok < local_count) {
                    const uint4 raw =
                        __ldg(x_u4 + std::int64_t(tok0 + tok) * (kTotal / 8) + x_vec0 + s);
                    if constexpr (PreFp16) {
                        av = raw;
                    } else {
                        av = bf16_u4_to_fp16_u4_err_scaled64(raw, tok_err[t], tok_max[t]);
                    }
                }
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok    = t * 8 + tok_idx;
            smem.sm[warp][ltok * 32 + hc_pcol(ltok, qp * 8 + col_idx)] = c[t][i];
        }
        if constexpr (!PreFp16) {
            if (row_block == 0 && qp == 0)
                s_err[warp][t * 8 + r] = make_float2(tok_err[t], __uint_as_float(tok_max[t] << 16));
        }
    }
    __syncthreads();

    if constexpr (!PreFp16) {
        if (row_block == 0 && tid < local_count) {
            const float err =
                s_err[0][tid].x + s_err[1][tid].x + s_err[2][tid].x + s_err[3][tid].x;
            const float zmax = fmaxf(fmaxf(s_err[0][tid].y, s_err[1][tid].y),
                                     fmaxf(s_err[2][tid].y, s_err[3][tid].y));
            split_err[k_split * count + tok0 + tid] = make_float2(err, zmax);
        }
    }

    for (int e = tid; e < local_count * 32; e += 128) {
        const int tok = e >> 5;
        const int rr  = e & 31;
        const int pe  = tok * 32 + hc_pcol(tok, rr);
        const float p0 = smem.sm[0][pe], p1 = smem.sm[1][pe], p2 = smem.sm[2][pe],
                    p3 = smem.sm[3][pe];
        const float v  = (p0 + p1 + p2 + p3) * (1.0f / 64.0f);
        if constexpr (PreFp16) {
            const float va = (fabsf(p0) + fabsf(p1) + fabsf(p2) + fabsf(p3)) * (1.0f / 64.0f);
            const std::int64_t idx = std::int64_t(tok0 + tok) * kRank + row_block * 32 + rr;
            atomicAdd(partials + idx, v);
            atomicAdd(abs_partials_out + idx, va);
        } else {
            partials[(std::int64_t(k_split) * count + tok0 + tok) * kRank + row_block * 32 + rr] =
                v;
        }
    }
}

template <bool StreamErr = false>
__global__ __launch_bounds__(256) void hc_down_reduce_v100_kernel(
    const float* __restrict__ partials, const float2* __restrict__ err_buf,
    const __nv_bfloat16* __restrict__ z_bf16, float* __restrict__ scales_out,
    std::uint8_t* __restrict__ fb_out, float* __restrict__ u_err_l1_out,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_u, half* __restrict__ out_u_fp16,
    const float* __restrict__ inj_partials, float* __restrict__ j_out, int count, int splits) {
    const int tok = int(blockIdx.x);
    const int row = int(threadIdx.x); // 0..255
    if (tok >= count) return;

    float z_err_l1 = 0.0f;
    float z_max    = 0.0f;
    if constexpr (StreamErr) {
        const auto* se = err_buf + std::int64_t(tok) * kStreams;
        z_err_l1       = (se[0].x + se[1].x) + (se[2].x + se[3].x);
        z_max          = fmaxf(fmaxf(se[0].y, se[1].y), fmaxf(se[2].y, se[3].y));
    }
    float acc       = 0.0f;
    float abs_parts = 0.0f;
    for (int s = 0; s < splits; ++s) {
        if constexpr (!StreamErr) {
            const float2 eb = err_buf[s * count + tok];
            z_err_l1 += eb.x;
            z_max = fmaxf(z_max, eb.y);
        }
        const float ps = partials[(std::int64_t(s) * count + tok) * kRank + row];
        acc += ps;
        abs_parts += fabsf(ps);
    }
    const __nv_bfloat16 dn_sc = scales[row];
    const float z_err_bound   = 3.5f * z_err_l1;
    // Per-row split-K partial cancellation + intra-split max-term bound (avoids 8192x L1 pessimism
    // on normal Qwen4 activations while catching both cross-split and intra-split cancellation).
    const float split_depth   = (splits == kDownSplitSmall)
                                    ? 96.0f
                                    : float(kTotal / (4 * splits) + splits);
    const float acc_err_bound =
        (6.0e-8f * split_depth) * abs_parts + (512.0f * 1.75f * 6.0e-8f) * z_max;
    const bool need_fb =
        !isfinite(acc) ||
        ((z_err_bound > 0.0f) && down_err_may_flip_bf16_silu(acc, z_err_bound, dn_sc)) ||
        down_acc_may_corrupt_silu(acc, acc_err_bound, dn_sc);
    const int lane   = row & 31;
    unsigned fb_mask = __ballot_sync(0xffffffffu, need_fb);
    double fb_acc    = 0.0;
    if (__builtin_expect(fb_mask != 0u, false)) {
        const auto* zx = z_bf16 + std::int64_t(tok) * kTotal;
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row = (row & ~31) + fb_lane;
            const auto* wr   = codes + std::int64_t(fb_row) * kTotal;
            double sum       = 0.0;
            for (int k = lane * 16; k < kTotal; k += 32 * 16) {
                const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                sum            = dot_fp8_bf16_k16_f64(sum, w, a0, a1);
            }
            sum = warp_xor_sum_f64(sum);
            if (lane == fb_lane) fb_acc = sum;
        }
    }
    const float scaled_down =
        need_fb ? static_cast<float>((fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc)))
                : apply_fp8_row_scale_64(acc, dn_sc);
    const __nv_bfloat16 u_bf = common::bf16_rn(common::silu(scaled_down));
    out_u[std::int64_t(tok) * kRank + row] = u_bf;

    // Fused prepare_bf16_to_fp16 for u[256] with exact per-token L1 error tracking.
    const unsigned u_bits = unsigned(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) wmax[row >> 5] = largest;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, wmax[w]);

    float u_scale        = 1.0f;
    float u_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float u_el1 = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[std::int64_t(tok) * kRank + row] = __float2half_rn(0.0f);
    } else {
        const float uf = __bfloat162float(u_bf);
        const half uh  = __float2half_rn(uf * u_scale);
        out_u_fp16[std::int64_t(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d);
    if ((row & 31) == 0) s_ul1[row >> 5] = u_el1;
    __syncthreads();
    float total_u_l1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_u_l1 += s_ul1[w];

    if (row == 0) {
        scales_out[tok]   = u_scale;
        fb_out[tok]       = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0f : total_u_l1;
    }
    if (inj_partials && row < kStreams) {
        const auto* pt = inj_partials + std::int64_t(tok) * kStreams * kStreams + row;
        const float v  = pt[0] + pt[kStreams] + pt[2 * kStreams] + pt[3 * kStreams];
        j_out[std::int64_t(tok) * kStreams + row] = 2.0f * common::sigmoid(v * 0.25f);
    }
}

// ---------- Down M > 16: 2D SMEM-Staged Volta HMMA.884 with inline BF16->FP16 (BM=64, BN=64, BK=64) ----------
__global__ __launch_bounds__(256, 2) void hc_down_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ z_bf16, const std::uint8_t* __restrict__ codes,
    float* __restrict__ partials, float2* __restrict__ split_err, int count, int num_splits) {
    constexpr int kBM         = 64;
    constexpr int kBN         = 64;
    constexpr int kBK         = 64;
    constexpr int kStride     = kBK + 8; // 72 halves (16B aligned)
    constexpr int kTotalTiles = kTotal / kBK; // 128

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 9,216 B
            half x_s[kBN * kStride]; // 9,216 B
        } stage;
        float out_s[kBN * kBM]; // 16,384 B
    } __shared__ smem;

    const int row0   = int(blockIdx.x) * kBM; // 0..192
    const int tok0   = int(blockIdx.y) * kBN;
    const int split  = int(blockIdx.z);
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 2 row warps (32 rows each)
    const int warp_n = warp >> 1; // 4 token warps (16 tokens each)

    const int w_r   = tid >> 2; // 0..63
    const int w_c16 = tid & 3;  // 0..3 (16 FP8 bytes each -> 64 elements/row)
    const int x_t0  = tid >> 3; // 0..31
    const int x_k8  = tid & 7;  // 0..7 (8 BF16s each -> 64 elements/tok)
    const int x_t1  = (tid + 256) >> 3; // 32..63

    const int tiles_per_split = kTotalTiles / num_splits;
    const int kt_begin        = split * tiles_per_split;
    const int kt_end          = kt_begin + tiles_per_split;

    const auto* w_row_ptr = codes + std::int64_t(row0 + w_r) * kTotal;
    const auto* x_b8      = reinterpret_cast<const uint4*>(z_bf16);
    const auto* x_ptr0    = x_t0 < live_n ? (x_b8 + std::int64_t(tok0 + x_t0) * (kTotal / 8)) : nullptr;
    const auto* x_ptr1    = x_t1 < live_n ? (x_b8 + std::int64_t(tok0 + x_t1) * (kTotal / 8)) : nullptr;

    uint4 rw  = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + kt_begin * kBK + w_c16 * 16));
    uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + kt_begin * 8 + x_k8) : uint4{};
    uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + kt_begin * 8 + x_k8) : uint4{};

    const int phys_w_r = hc_w_row(w_r);
    const int phys_wr  = hc_w_row(warp_m * 32 + qp * 8 + r);

    float err0 = 0.0f, err1 = 0.0f;
    unsigned max0 = 0u, max1 = 0u;
    float c[2][8]{};
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(smem.stage.w_s + phys_w_r * kStride + w_c16 * 16) =
            *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(smem.stage.w_s + phys_w_r * kStride + w_c16 * 16 + 8) =
            *reinterpret_cast<const uint4*>(h1);
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t0 * kStride + x_k8 * 8) =
            x_ptr0 ? bf16_u4_to_fp16_u4_err_scaled64(rx0, err0, max0) : uint4{};
        *reinterpret_cast<uint4*>(smem.stage.x_s + x_t1 * kStride + x_k8 * 8) =
            x_ptr1 ? bf16_u4_to_fp16_u4_err_scaled64(rx1, err1, max1) : uint4{};
        __syncthreads();

        if (kt + 1 < kt_end) {
            const int nkb = (kt + 1) * kBK;
            const int nkv = (kt + 1) * 8;
            rw            = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + nkb + w_c16 * 16));
            rx0           = x_ptr0 ? __ldg(x_ptr0 + nkv + x_k8) : uint4{};
            rx1           = x_ptr1 ? __ldg(x_ptr1 + nkv + x_k8) : uint4{};
        }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            const uint4 b = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr  = warp_n * 16 + ni * 8 + r;
                const uint4 a = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                volta_qpn_mma(c[ni], a.x, a.y, b.x, b.y);
                volta_qpn_mma(c[ni], a.z, a.w, b.z, b.w);
            }
        }
        __syncthreads();
    }

    if (blockIdx.x == 0) {
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            err0 += __shfl_xor_sync(0xffffffffu, err0, d);
            err1 += __shfl_xor_sync(0xffffffffu, err1, d);
            max0 = max(max0, __shfl_xor_sync(0xffffffffu, max0, d));
            max1 = max(max1, __shfl_xor_sync(0xffffffffu, max1, d));
        }
        if (x_k8 == 0) {
            if (x_t0 < live_n)
                split_err[split * count + tok0 + x_t0] =
                    make_float2(err0, __uint_as_float(max0 << 16));
            if (x_t1 < live_n)
                split_err[split * count + tok0 + x_t1] =
                    make_float2(err1, __uint_as_float(max1 << 16));
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int local_t = warp_n * 16 + ni * 8 + tok_idx;
            const int local_r = warp_m * 32 + qp * 8 + col_idx;
            smem.out_s[local_t * kBM + local_r] = c[ni][i] * (1.0f / 64.0f);
        }
    }
    __syncthreads();

    for (int e = tid; e < live_n * kBM; e += 256) {
        const int col   = e >> 6;
        const int rr    = e & 63;
        const int g_row = row0 + rr;
        const int g_tok = tok0 + col;
        partials[(std::int64_t(split) * count + g_tok) * kRank + g_row] = smem.out_s[e];
    }
}

// ---------- Up + Mix 3 <= M <= 16: Coalesced 64B Native Volta HMMA.884 (256 CTAs x 128 threads) ----------
template <int Tiles>
__global__ __launch_bounds__(128, 4) void hc_up_hmma_small_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2
    // Each CTA computes 8 output features x 4 streams = 32 rows.
    // Quadpair qp = 0..3 is the stream index; r = 0..7 is the feature offset!
    __shared__ uint4 u_s[kTileN][kRank / 8]; // 4KB (Tiles=1) or 8KB (Tiles=2)
    union alignas(16) {
        half w_s[32 * kStride];      // 8,704 B
        float sm[4][kTileN * 32];    // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_err[kTileN];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0    = int(blockIdx.x) * 8;
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31: stream = load_row >> 3, feat = load_row & 7
    const int load_col = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    if (tid < kTileN) {
        if (tid < count) {
            s_inv[tid]   = inverse_pow2(u_scale[tid]);
            s_u_err[tid] = 3.5f * u_err_l1[tid];
            s_fb[tid]    = u_fb[tid];
        } else {
            s_inv[tid]   = 0.0f;
            s_u_err[tid] = 0.0f;
            s_fb[tid]    = 0u;
        }
    }
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    for (int i = tid; i < kTileN * (kRank / 8); i += 128) {
        const int t               = i / (kRank / 8);
        const int k               = i % (kRank / 8);
        u_s[t][hc_u_col(t, k)]    = t < count ? __ldg(u_h2 + std::int64_t(t) * (kRank / 8) + k) : uint4{};
    }

    const int g_load_row    = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row       = codes + std::int64_t(g_load_row) * kRank;
    const int wr            = qp * 8 + r;
    const int phys_load_row = hc_w_row(load_row);
    const int phys_wr       = hc_w_row(wr);

    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    uint4 cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    float c[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + phys_load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int u_vec0 = (kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok  = t * 8 + r;
                const uint4 av = u_s[tok][hc_u_col(tok, u_vec0 + s)];
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok    = t * 8 + tok_idx;
            smem.sm[warp][ltok * 32 + hc_pcol(ltok, qp * 8 + col_idx)] = c[t][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < count * 8; e += 128) {
        const int tok         = e >> 3;
        const int ff          = e & 7;
        const int d           = feat0 + ff;
        const bool tok_fb     = s_fb[tok] != 0u;
        const float u_err_256 = s_u_err[tok] * 256.0f;
        float sum             = 0.0f;
        float u_out_err       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(tok_fb, false)) {
                const auto* ub   = u_bf16 + std::int64_t(tok) * kRank;
                const auto* wr_p = codes + std::int64_t(w_r) * kRank;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, scales[w_r]);
            } else {
                const int idx = tok * 32 + hc_pcol(tok, s * 8 + ff);
                const float raw =
                    (smem.sm[0][idx] + smem.sm[1][idx] + smem.sm[2][idx] + smem.sm[3][idx]) *
                    s_inv[tok];
                dot = apply_fp8_row_scale_256(raw, scales[w_r]);
            }
            const float zv = __bfloat162float(z[std::int64_t(tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0f, false)) {
                u_out_err += 0.25f * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0f &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5f * fabsf(sum)),
                             false)) {
            sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* ub   = u_bf16 + std::int64_t(tok) * kRank;
                const auto* wr_p = codes + std::int64_t(w_r) * kRank;
                float dot        = 0.0f;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, scales[w_r]);
                const float zv = __bfloat162float(z[std::int64_t(tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[std::int64_t(tok) * kWidth + d] = common::bf16_rn(sum * 0.25f);
    }
}

// ---------- Up + Mix M > 16: Double-Buffered 2D SMEM Volta HMMA.884 (BM=128=4x32, BN=64, BK=32) ----------
__global__ __launch_bounds__(256, 2) void hc_up_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kF      = 32; // 32 output features per CTA x 4 streams = 128 rows
    constexpr int kBM     = kF * kStreams; // 128
    constexpr int kBN     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8; // 40 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 8

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 20,480 B
            half x_s[2][kBN * kStride]; // 10,240 B
        } stage;                        // 30,720 B <= 32,768 B (2 CTAs/SM in 96 KB carveout!)
        float out_s[kBN * kBM];         // 32,768 B
    } __shared__ smem;
    __shared__ float s_inv_scale[kBN];
    __shared__ float s_u_err[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int feat0  = int(blockIdx.x) * kF; // 0..2016
    const int tok0   = int(blockIdx.y) * kBN;
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 0: streams 0..1 (rows 0..63), 1: streams 2..3 (rows 64..127)
    const int warp_n = warp >> 1;

    if (tid < kBN) {
        if (tid < live_n) {
            s_inv_scale[tid] = inverse_pow2(u_scale[tok0 + tid]);
            s_u_err[tid]     = 3.5f * u_err_l1[tok0 + tid];
            s_fb[tid]        = u_fb[tok0 + tid];
        } else {
            s_inv_scale[tid] = 0.0f;
            s_u_err[tid]     = 0.0f;
            s_fb[tid]        = 0u;
        }
    }

    // 256 threads load 128 rows x 32 FP8 bytes = 256 uint4 (100% 32B-coalesced L2 sectors).
    const int w_r   = tid >> 1; // 0..127
    const int w_c16 = tid & 1;  // 0..1
    const int gw    = (w_r / kF) * kWidth + feat0 + (w_r % kF);
    const auto* wp  = codes + std::int64_t(gw) * kRank;

    // 256 threads load 64 tokens x 32 FP16 halves = 256 uint4 (100% 64B-coalesced).
    const int x_t    = tid >> 2; // 0..63
    const int x_k8   = tid & 3;  // 0..3
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    const auto* xp   = x_t < live_n ? (u_h2 + std::int64_t(tok0 + x_t) * (kRank / 8)) : nullptr;

    const auto decode_w16 = [&](half* dst, uint4 rw) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    const int phys_w_r = hc_w_row(w_r);
    const int phys_wr0 = hc_w_row(warp_m * 64 + qp * 8 + r);
    const int phys_wr1 = hc_w_row(warp_m * 64 + 32 + qp * 8 + r);

    uint4 rw = __ldg(reinterpret_cast<const uint4*>(wp + w_c16 * 16));
    uint4 rx = xp ? __ldg(xp + x_k8) : uint4{};
    decode_w16(smem.stage.w_s[0] + phys_w_r * kStride + w_c16 * 16, rw);
    *reinterpret_cast<uint4*>(smem.stage.x_s[0] + x_t * kStride + x_k8 * 8) = rx;
    __syncthreads();

    float c[2][2][8]{};
    int cur = 0;
#pragma unroll 1
    for (int kt = 0; kt < kTiles; ++kt) {
        const int nxt = cur ^ 1;
        if (kt + 1 < kTiles) {
            rw = __ldg(reinterpret_cast<const uint4*>(wp + (kt + 1) * kBK + w_c16 * 16));
            rx = xp ? __ldg(xp + (kt + 1) * 4 + x_k8) : uint4{};
        }
        const half* ws = smem.stage.w_s[cur];
        const half* xs = smem.stage.x_s[cur];
#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            uint4 bv[2], av[2];
            bv[0] = *reinterpret_cast<const uint4*>(ws + phys_wr0 * kStride + k8);
            bv[1] = *reinterpret_cast<const uint4*>(ws + phys_wr1 * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                av[ni]       = *reinterpret_cast<const uint4*>(xs + xr * kStride + k8);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                    volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                }
            }
        }
        if (kt + 1 < kTiles) {
            decode_w16(smem.stage.w_s[nxt] + phys_w_r * kStride + w_c16 * 16, rw);
            *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + x_t * kStride + x_k8 * 8) = rx;
            __syncthreads();
            cur = nxt;
        }
    }
    __syncthreads();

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

    for (int e = tid; e < live_n * kF; e += 256) {
        const int col         = e >> 5;
        const int ff          = e & 31;
        const int d           = feat0 + ff;
        const int g_tok       = tok0 + col;
        const bool tok_fb     = s_fb[col] != 0u;
        const float u_err_256 = s_u_err[col] * 256.0f;
        float sum             = 0.0f;
        float u_out_err       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(tok_fb, false)) {
                const auto* ub = u_bf16 + std::int64_t(g_tok) * kRank;
                const auto* wr = codes + std::int64_t(w_r) * kRank;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, scales[w_r]);
            } else {
                dot = apply_fp8_row_scale_256(
                    smem.out_s[col * kBM + s * kF + ff] * s_inv_scale[col], scales[w_r]);
            }
            const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
            sum            = fmaf(v100_fast_sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0f, false)) {
                u_out_err += 0.25f * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0f &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5f * fabsf(sum)),
                             false)) {
            sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r  = s * kWidth + d;
                const auto* ub = u_bf16 + std::int64_t(g_tok) * kRank;
                const auto* wr = codes + std::int64_t(w_r) * kRank;
                float dot      = 0.0f;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, scales[w_r]);
                const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[std::int64_t(g_tok) * kWidth + d] = common::bf16_rn(sum * 0.25f);
    }
}

// ---------- Fused Prefill Up + Collapse (M >= 1025): 8-Warp 128x64x32 HMMA (2 CTAs/SM) ----------
// Double-buffered SMEM (30.7 KiB <= 32 KiB, 2 CTAs/SM = 16 warps/SM in 96 KiB carveout), padded
// bank-conflict-free kStride=40 (constant LDS.128 offsets, zero XOR-swizzle ALU), register
// double-buffered av/bv across k8=0..3, and coalesced 8-feature/thread BF16 collapse epilogue.
// Eliminates W_up FP16 decode and up_f32 (128 MiB workspace + 15 GB HBM2 traffic at 4K).
template <bool FusedFallback>
__global__ __launch_bounds__(256, 2) void hc_up_collapse_prefill_v100_kernel(
    const half* __restrict__ u_fp16, const half* __restrict__ z_fp16,
    const float* __restrict__ u_inv, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const float* __restrict__ z_inv,
    const std::uint8_t* __restrict__ z_fb, const float* __restrict__ z_err_max,
    const __nv_bfloat16* __restrict__ u_bf16, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ stream_inv, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, __nv_bfloat16* __restrict__ out_x, int n,
    int tok_offset) {
    constexpr int kF      = 32; // 32 output features per CTA x 4 streams = 128 rows
    constexpr int kBM     = kF * kStreams;
    constexpr int kBN     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8; // 40 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 8

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 20,480 B
            half x_s[2][kBN * kStride]; // 10,240 B
        } stage;                        // 30,720 B <= 32,768 B (2 CTAs/SM in 96 KB carveout!)
        float out_s[kBN * kBM];         // 32,768 B
    } __shared__ smem;
    __shared__ float s_u_inv[kBN];
    __shared__ float s_z_inv[kBN];
    __shared__ float s_u_err[kBN];
    __shared__ float s_z_err[kBN];
    __shared__ std::uint8_t s_u_fb[kBN];
    __shared__ std::uint8_t s_z_fb[kBN];

    const int feat0  = int(blockIdx.x) * kF;
    const int tok0   = int(blockIdx.y) * kBN;
    const int live_n = min(kBN, n - tok0);
    if (live_n <= 0) return;

    const int tid    = int(threadIdx.x); // 0..255
    const int warp   = tid >> 5;         // 0..7
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;  // 0: streams 0..1 (rows 0..63), 1: streams 2..3 (rows 64..127)
    const int warp_n = warp >> 1; // 0..3 (16 tokens/warp)

    if (tid < kBN) {
        if (tid < live_n) {
            const int tk = tok0 + tid;
            s_u_inv[tid] = u_inv[tk];
            s_z_inv[tid] = z_inv[tk];
            s_u_err[tid] = 3.5f * u_err_l1[tk];
            s_z_err[tid] = 4.0f * z_err_max[tk];
            s_u_fb[tid]  = u_fb[tk];
            s_z_fb[tid]  = z_fb[tk];
        } else {
            s_u_inv[tid] = 0.0f;
            s_z_inv[tid] = 0.0f;
            s_u_err[tid] = 0.0f;
            s_z_err[tid] = 0.0f;
            s_u_fb[tid]  = 0u;
            s_z_fb[tid]  = 0u;
        }
    }

    // 256 threads load 128 rows x 32 FP8 bytes = 256 uint4 (100% 32B-coalesced L2 sectors).
    const int w_r   = tid >> 1; // 0..127
    const int w_c16 = tid & 1;  // 0..1
    const int gw    = (w_r / kF) * kWidth + feat0 + (w_r % kF);
    const auto* wp  = up_codes + std::int64_t(gw) * kRank + w_c16 * 16;

    // 256 threads load 64 tokens x 32 FP16 halves = 256 uint4 (100% 64B-coalesced).
    const int x_t    = tid >> 2; // 0..63
    const int x_k8   = tid & 3;  // 0..3
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    const auto* xp   = x_t < live_n ? (u_h2 + std::int64_t(tok0 + x_t) * (kRank / 8) + x_k8) : nullptr;

    const auto decode_w16 = [&](half* dst, uint4 rw) {
        const unsigned words[4]{rw.x, rw.y, rw.z, rw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    const int phys_w_r = hc_w_row(w_r);
    const int phys_wr0 = hc_w_row(warp_m * 64 + qp * 8 + r);
    const int phys_wr1 = hc_w_row(warp_m * 64 + 32 + qp * 8 + r);
    const int xr0      = warp_n * 16 + r;
    const int xr1      = xr0 + 8;

    uint4 rw = __ldg(reinterpret_cast<const uint4*>(wp));
    uint4 rx = xp ? __ldg(xp) : uint4{};
    decode_w16(smem.stage.w_s[0] + phys_w_r * kStride + w_c16 * 16, rw);
    *reinterpret_cast<uint4*>(smem.stage.x_s[0] + x_t * kStride + x_k8 * 8) = rx;
    __syncthreads();

    float c[2][2][8]{};
    int cur = 0;
#pragma unroll 1
    for (int kt = 0; kt < kTiles; ++kt) {
        const int nxt = cur ^ 1;
        if (kt + 1 < kTiles) {
            rw = __ldg(reinterpret_cast<const uint4*>(wp + (kt + 1) * kBK));
            rx = xp ? __ldg(xp + (kt + 1) * 4) : uint4{};
        }
        const half* ws0 = smem.stage.w_s[cur] + phys_wr0 * kStride;
        const half* ws1 = smem.stage.w_s[cur] + phys_wr1 * kStride;
        const half* xs0 = smem.stage.x_s[cur] + xr0 * kStride;
        const half* xs1 = smem.stage.x_s[cur] + xr1 * kStride;

        uint4 bv[2][2], av[2][2];
        bv[0][0] = *reinterpret_cast<const uint4*>(ws0);
        bv[0][1] = *reinterpret_cast<const uint4*>(ws1);
        av[0][0] = *reinterpret_cast<const uint4*>(xs0);
        av[0][1] = *reinterpret_cast<const uint4*>(xs1);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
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
            if (s + 1 < 4) {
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
        if (kt + 1 < kTiles) {
            decode_w16(smem.stage.w_s[nxt] + phys_w_r * kStride + w_c16 * 16, rw);
            *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + x_t * kStride + x_k8 * 8) = rx;
            __syncthreads();
            cur = nxt;
        }
    }
    __syncthreads();

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r                   = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
            }
        }
    }
    __syncthreads();

    // 256 threads x 8 contiguous features/thread = full 64 tokens x 32 features in 1 coalesced pass.
    if (tid < live_n * 4) {
        const int lcol         = tid >> 2; // 0..63
        const int f8           = (tid & 3) * 8;
        const int tok          = tok0 + lcol;
        const int g_tok        = tok_offset + tok;
        const int f            = feat0 + f8;
        const bool fb_u        = s_u_fb[lcol] != 0u;
        const bool fb_z        = s_z_fb[lcol] != 0u;
        const float umul       = s_u_inv[lcol];
        const float zmul       = s_z_inv[lcol];
        const float u_err_base = s_u_err[lcol];
        const float z_err_tol  = s_z_err[lcol];

        const auto recompute_feature = [&](int ff_local, bool exact_u, bool exact_z) -> float {
            const int d = feat0 + ff_local;
            float sum   = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r = s * kWidth + d;
                float dot     = 0.0f;
                if (exact_u) {
                    const auto* ub = u_bf16 + std::int64_t(tok) * kRank;
                    const auto* wr = up_codes + std::int64_t(w_r) * kRank;
                    for (int k = 0; k < kRank; k += 16) {
                        const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                        const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                        const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                        dot            = dot_fp8_bf16_k16(dot, w, u0, u1);
                    }
                    dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
                } else {
                    dot = apply_fp8_row_scale_256(
                        smem.out_s[lcol * kBM + s * kF + ff_local] * umul, up_scales[w_r]);
                }
                float zv;
                if (exact_z) {
                    if constexpr (FusedFallback) {
                        const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
                        const float hv         = __bfloat162float(residual[row * kWidth + d]);
                        const float gw         = __bfloat162float(norm_weight[w_r]);
                        const float inv        = stream_inv[std::int64_t(tok) * kStreams + s];
                        zv = __bfloat162float(common::bf16_rn(hv * inv * (1.0f + gw)));
                    } else {
                        zv = __bfloat162float(z_bf16[std::int64_t(g_tok) * kTotal + w_r]);
                    }
                } else {
                    zv = __half2float(z_fp16[std::int64_t(tok) * kTotal + w_r]) * zmul;
                }
                sum = fmaf(common::sigmoid(dot), zv, sum);
            }
            return sum;
        };

        if (__builtin_expect(!fb_u && !fb_z, true)) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            const auto accum_stream = [&](int s) {
                const uint4 sc_u4 =
                    __ldg(reinterpret_cast<const uint4*>(up_scales + s * kWidth + f));
                const float* op = smem.out_s + lcol * kBM + s * kF + f8;
                const float4 u0 = *reinterpret_cast<const float4*>(op);
                const float4 u1 = *reinterpret_cast<const float4*>(op + 4);
                const uint4 zr  = __ldg(reinterpret_cast<const uint4*>(
                    z_fp16 + std::int64_t(tok) * kTotal + s * kWidth + f));
                const auto pair = [&](unsigned sw, float ux, float uy, unsigned zw, float& a,
                                      float& b) {
                    const float2 zf = __half22float2(*reinterpret_cast<const half2*>(&zw));
                    const float gx  = apply_fp8_scale_bits_256(ux * umul, sw & 0xffffu);
                    const float gy  = apply_fp8_scale_bits_256(uy * umul, sw >> 16);
                    a               = fmaf(v100_fast_sigmoid(gx), zf.x * zmul, a);
                    b               = fmaf(v100_fast_sigmoid(gy), zf.y * zmul, b);
                };
                pair(sc_u4.x, u0.x, u0.y, zr.x, s0, s1);
                pair(sc_u4.y, u0.z, u0.w, zr.y, s2, s3);
                pair(sc_u4.z, u1.x, u1.y, zr.z, s4, s5);
                pair(sc_u4.w, u1.z, u1.w, zr.w, s6, s7);
            };
            accum_stream(0);
            accum_stream(1);
            accum_stream(2);
            accum_stream(3);

            if (__builtin_expect(u_err_base > 0.0f || z_err_tol > 0.0f, false)) {
                const float u_err_256 = u_err_base * 256.0f;
                const auto maybe_fix  = [&](int j, float& sv) {
                    float total_err = z_err_tol;
                    if (u_err_base > 0.0f) {
                        const int d = f + j;
                        for (int s = 0; s < kStreams; ++s) {
                            const int w_r = s * kWidth + d;
                            const float zv =
                                __half2float(z_fp16[std::int64_t(tok) * kTotal + w_r]) * zmul;
                            const float sf = fabsf(__bfloat162float(up_scales[w_r]));
                            total_err += 0.25f * fabsf(zv) * (u_err_256 * sf);
                        }
                    }
                    if (!isfinite(total_err) || total_err > 1e-5f * fabsf(sv)) {
                        sv = recompute_feature(f8 + j, u_err_base > 0.0f, z_err_tol > 0.0f);
                    }
                };
                maybe_fix(0, s0);
                maybe_fix(1, s1);
                maybe_fix(2, s2);
                maybe_fix(3, s3);
                maybe_fix(4, s4);
                maybe_fix(5, s5);
                maybe_fix(6, s6);
                maybe_fix(7, s7);
            }

            uint4 packed;
            auto* h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            h2[0]    = common::bf16x2_rn(s0 * 0.25f, s1 * 0.25f);
            h2[1]    = common::bf16x2_rn(s2 * 0.25f, s3 * 0.25f);
            h2[2]    = common::bf16x2_rn(s4 * 0.25f, s5 * 0.25f);
            h2[3]    = common::bf16x2_rn(s6 * 0.25f, s7 * 0.25f);
            *reinterpret_cast<uint4*>(out_x + std::int64_t(g_tok) * kWidth + f) = packed;
        } else {
            for (int j = 0; j < 8; ++j) {
                const float sum = recompute_feature(f8 + j, fb_u || u_err_base > 0.0f,
                                                    fb_z || z_err_tol > 0.0f);
                out_x[std::int64_t(g_tok) * kWidth + f + j] = common::bf16_rn(sum * 0.25f);
            }
        }
    }
}

// ---------- Fused Small-M (M <= 2) 2-Kernel HC Path (combine_norm+down+inject -> reduce+up) ----------
// Kernel 1: 8 warps (256 threads) per CTA, 8 down rows/CTA (grid = (32 + HasInject, 4) = 128-132 CTAs,
// 4 CTAs/SM = 32 warps/SM). Prefetches first half of dn_codes as coalesced 512B/warp uint4 __ldcs
// BEFORE RMSNorm so HBM2 latency hides RMSNorm, then pipelines the second half with only 2 barriers.
template <int MaxTok, bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_fused_combine_down_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ residual_dst, __nv_bfloat16* __restrict__ z_norm_dst,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ w_inj,
    float* __restrict__ partials, int total_m) {
    static_assert(MaxTok >= 1 && MaxTok <= 2);
    constexpr hc::Form Kind   = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    constexpr int kRowsPerCta = 8;

    const int row_block   = int(blockIdx.x); // 0..31 down, 32 inject
    const int s           = int(blockIdx.y); // 0..3 stream
    const int tok0        = int(blockIdx.z) * MaxTok;
    const int local_count = min(MaxTok, total_m - tok0);
    if (local_count <= 0) return;

    const int tid  = int(threadIdx.x); // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;

    // Issue first 2 coalesced uint4 (16B) weight loads immediately so HBM2 fetch overlaps RMSNorm.
    const bool is_down = !HasInject || (row_block < kRank / kRowsPerCta);
    const int row      = row_block * kRowsPerCta + warp;
    const std::uint8_t* w_row =
        is_down ? (dn_codes + std::int64_t(row) * kTotal + s * kWidth) : nullptr;
    uint4 cw0{}, cw1{};
    if (is_down) {
        cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + lane * 16));
        cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 512 + lane * 16));
    }

    __shared__ __align__(16) __nv_bfloat16 z_s[MaxTok][kWidth]; // 4 KiB / 8 KiB
    __shared__ float warp_sums[MaxTok][8];

    if constexpr (Combine) {
        const auto* wt_base  = static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth;
        const auto* in_base  = static_cast<const __nv_bfloat16*>(o.input);
        const auto* blk_base = static_cast<const __nv_bfloat16*>(o.block);
        const int elem       = tid * 8;

        for (int t = 0; t < local_count; ++t) {
            const int g_tok        = tok0 + t;
            const std::int64_t r_i = std::int64_t(g_tok) * kStreams + s;
            const uint4 h_bits =
                __ldg(reinterpret_cast<const uint4*>(in_base + r_i * kWidth + elem));
            const uint4 y_bits =
                __ldg(reinterpret_cast<const uint4*>(blk_base + std::int64_t(g_tok) * kWidth + elem));
            auto h        = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const auto y  = common::load_vec<common::Bf16x8Pack>(&y_bits);
            const float j = Unit ? 1.0f : o.injection[r_i];
            float sum     = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sum          = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
            }
            const float wsum = common::warp_reduce_sum(sum);
            if (lane == 0) warp_sums[t][warp] = wsum;
            __syncthreads();
            const float total =
                ((warp_sums[t][0] + warp_sums[t][1]) + (warp_sums[t][2] + warp_sums[t][3])) +
                ((warp_sums[t][4] + warp_sums[t][5]) + (warp_sums[t][6] + warp_sums[t][7]));
            const float inv       = rsqrtf(total * (1.0f / float(kWidth)) + o.epsilon);
            const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(wt_base + elem));
            const auto gain       = common::load_vec<common::Bf16x8Pack>(&gain_bits);
            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
            const uint4 norm_u4                        = common::load_vec<uint4>(&norm);
            *reinterpret_cast<uint4*>(&z_s[t][elem]) = norm_u4;
            if (row_block == 0) {
                *reinterpret_cast<uint4*>(residual_dst + r_i * kWidth + elem) =
                    common::load_vec<uint4>(&h);
                *reinterpret_cast<uint4*>(z_norm_dst + r_i * kWidth + elem) = norm_u4;
            }
        }
        __syncthreads();
    } else {
        for (int t = 0; t < local_count; ++t) {
            const std::int64_t r_i = std::int64_t(tok0 + t) * kStreams + s;
            *reinterpret_cast<uint4*>(&z_s[t][tid * 8]) =
                __ldg(reinterpret_cast<const uint4*>(z_in + r_i * kWidth + tid * 8));
        }
        __syncthreads();
    }

    if constexpr (HasInject) {
        if (!is_down) {
            if (warp >= kStreams) return;
            const auto* wi_row = w_inj + std::int64_t(warp) * kTotal + s * kWidth;
            float acc[MaxTok]{};
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int k   = (it * 32 + lane) * 8;
                const uint4 w = __ldcs(reinterpret_cast<const uint4*>(wi_row + k));
                const float2 wf[4]{common::bf16x2_bits_to_float2(w.x),
                                   common::bf16x2_bits_to_float2(w.y),
                                   common::bf16x2_bits_to_float2(w.z),
                                   common::bf16x2_bits_to_float2(w.w)};
#pragma unroll
                for (int t = 0; t < MaxTok; ++t) {
                    if (t < local_count) {
                        const uint4 zv = *reinterpret_cast<const uint4*>(&z_s[t][k]);
                        const float2 xf[4]{common::bf16x2_bits_to_float2(zv.x),
                                           common::bf16x2_bits_to_float2(zv.y),
                                           common::bf16x2_bits_to_float2(zv.z),
                                           common::bf16x2_bits_to_float2(zv.w)};
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            acc[t] = fmaf(xf[p].x, wf[p].x, fmaf(xf[p].y, wf[p].y, acc[t]));
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const float total = common::warp_reduce_sum(acc[t]);
                    if (lane == 0) {
                        partials[(std::int64_t(tok0 + t) * kStreams + s) * kPartStride + kRank +
                                 warp] = total;
                    }
                }
            }
            return;
        }
    }

    float acc[MaxTok]{};
    auto accum_cw16 = [&](uint4 cw, int k_base) {
        {
            half2 h0, h1, h2, h3;
            fp8_u32_to_half2x2(cw.x, h0, h1);
            fp8_u32_to_half2x2(cw.y, h2, h3);
            const float2 wf[4]{__half22float2(h0), __half22float2(h1), __half22float2(h2),
                               __half22float2(h3)};
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const uint4 zv = *reinterpret_cast<const uint4*>(&z_s[t][k_base]);
                    const float2 xf[4]{common::bf16x2_bits_to_float2(zv.x),
                                       common::bf16x2_bits_to_float2(zv.y),
                                       common::bf16x2_bits_to_float2(zv.z),
                                       common::bf16x2_bits_to_float2(zv.w)};
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        acc[t] = fmaf(xf[p].x, wf[p].x, fmaf(xf[p].y, wf[p].y, acc[t]));
                    }
                }
            }
        }
        {
            half2 h0, h1, h2, h3;
            fp8_u32_to_half2x2(cw.z, h0, h1);
            fp8_u32_to_half2x2(cw.w, h2, h3);
            const float2 wf[4]{__half22float2(h0), __half22float2(h1), __half22float2(h2),
                               __half22float2(h3)};
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const uint4 zv = *reinterpret_cast<const uint4*>(&z_s[t][k_base + 8]);
                    const float2 xf[4]{common::bf16x2_bits_to_float2(zv.x),
                                       common::bf16x2_bits_to_float2(zv.y),
                                       common::bf16x2_bits_to_float2(zv.z),
                                       common::bf16x2_bits_to_float2(zv.w)};
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        acc[t] = fmaf(xf[p].x, wf[p].x, fmaf(xf[p].y, wf[p].y, acc[t]));
                    }
                }
            }
        }
    };

    const uint4 cw2 = __ldcs(reinterpret_cast<const uint4*>(w_row + 1024 + lane * 16));
    accum_cw16(cw0, lane * 16);
    const uint4 cw3 = __ldcs(reinterpret_cast<const uint4*>(w_row + 1536 + lane * 16));
    accum_cw16(cw1, 512 + lane * 16);
    accum_cw16(cw2, 1024 + lane * 16);
    accum_cw16(cw3, 1536 + lane * 16);

#pragma unroll
    for (int t = 0; t < MaxTok; ++t) {
        if (t < local_count) {
            const float total = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                partials[(std::int64_t(tok0 + t) * kStreams + s) * kPartStride + row] = total;
            }
        }
    }
}

// Kernel 2 (M <= 2): Fused reduce + inject_reduce + prefetched 4-stream 256B __ldcs up GEMV +
// optional staged residual commit. Prefetches ALL 4 streams' up_codes at entry to overlap HBM2
// weight fetch with partials reduction, SiLU, and __syncthreads().
template <int Tokens>
__global__ __launch_bounds__(128, 8) void hc_fused_reduce_up_gemv_v100_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ dn_scales,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, __nv_bfloat16* __restrict__ out_x,
    float* __restrict__ j_out, const __nv_bfloat16* __restrict__ staged,
    __nv_bfloat16* __restrict__ residual_out) {
    static_assert(Tokens == 1 || Tokens == 2);
    __shared__ __align__(16) __nv_bfloat16 u_bf[Tokens][kRank]; // 512 B or 1,024 B
    const int tid     = int(threadIdx.x);
    const int feat0   = int(blockIdx.x) * 8;
    const int feat_in = tid >> 4; // 0..7
    const int sub     = tid & 15; // 0..15
    const int feat    = feat0 + feat_in;
    const int k       = sub * 16;

    // Issue all 4 streams' up_codes uint4 loads immediately BEFORE partials reduction + SiLU.
    const uint4 w0 =
        __ldcs(reinterpret_cast<const uint4*>(up_codes + std::int64_t(0 * kWidth + feat) * kRank + k));
    const uint4 w1 =
        __ldcs(reinterpret_cast<const uint4*>(up_codes + std::int64_t(1 * kWidth + feat) * kRank + k));
    const uint4 w2 =
        __ldcs(reinterpret_cast<const uint4*>(up_codes + std::int64_t(2 * kWidth + feat) * kRank + k));
    const uint4 w3 =
        __ldcs(reinterpret_cast<const uint4*>(up_codes + std::int64_t(3 * kWidth + feat) * kRank + k));

    // Reduce 4 stream partials -> SiLU -> BF16 u in SMEM (2 rows per thread).
    const __nv_bfloat16 sc0_bf = __ldg(dn_scales + tid);
    const __nv_bfloat16 sc1_bf = __ldg(dn_scales + tid + 128);
    {
        const float s0 = (partials[0 * kPartStride + tid] + partials[1 * kPartStride + tid]) +
                         (partials[2 * kPartStride + tid] + partials[3 * kPartStride + tid]);
        const float s1 =
            (partials[0 * kPartStride + tid + 128] + partials[1 * kPartStride + tid + 128]) +
            (partials[2 * kPartStride + tid + 128] + partials[3 * kPartStride + tid + 128]);
        u_bf[0][tid]       = common::bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s0, sc0_bf)));
        u_bf[0][tid + 128] = common::bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s1, sc1_bf)));
    }
    if constexpr (Tokens > 1) {
        const auto* p1 = partials + 4 * kPartStride;
        const float s0 = (p1[0 * kPartStride + tid] + p1[1 * kPartStride + tid]) +
                         (p1[2 * kPartStride + tid] + p1[3 * kPartStride + tid]);
        const float s1 = (p1[0 * kPartStride + tid + 128] + p1[1 * kPartStride + tid + 128]) +
                         (p1[2 * kPartStride + tid + 128] + p1[3 * kPartStride + tid + 128]);
        u_bf[1][tid]       = common::bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s0, sc0_bf)));
        u_bf[1][tid + 128] = common::bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s1, sc1_bf)));
    }
    if (blockIdx.x == 0 && j_out && tid < Tokens * kStreams) {
        const int t    = tid >> 2;
        const int s    = tid & 3;
        const auto* pt = partials + t * 4 * kPartStride + kRank + s;
        const float v  = (pt[0] + pt[kPartStride]) + (pt[2 * kPartStride] + pt[3 * kPartStride]);
        j_out[tid]     = 2.0f * v100_fast_sigmoid(v * 0.25f);
    }
    __syncthreads();

    const uint4 a0 = *reinterpret_cast<const uint4*>(&u_bf[0][k]);
    const uint4 a1 = *reinterpret_cast<const uint4*>(&u_bf[0][k + 8]);
    uint4 b0{}, b1{};
    if constexpr (Tokens > 1) {
        b0 = *reinterpret_cast<const uint4*>(&u_bf[1][k]);
        b1 = *reinterpret_cast<const uint4*>(&u_bf[1][k + 8]);
    }

    float out0 = 0.0f, out1 = 0.0f;
    const uint4 ws[kStreams]{w0, w1, w2, w3};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int w_row = s * kWidth + feat;
        float d0        = dot_fp8_bf16_k16(0.0f, ws[s], a0, a1);
        float d1        = 0.0f;
        if constexpr (Tokens > 1) d1 = dot_fp8_bf16_k16(0.0f, ws[s], b0, b1);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off, 16);
            if constexpr (Tokens > 1) d1 += __shfl_xor_sync(0xffffffffu, d1, off, 16);
        }
        if (sub == 0) {
            const __nv_bfloat16 sc_bf = __ldg(up_scales + w_row);
            out0 = fmaf(v100_fast_sigmoid(apply_fp8_row_scale_256(d0, sc_bf)),
                        __bfloat162float(__ldg(z + w_row)), out0);
            if constexpr (Tokens > 1)
                out1 = fmaf(v100_fast_sigmoid(apply_fp8_row_scale_256(d1, sc_bf)),
                            __bfloat162float(__ldg(z + kTotal + w_row)), out1);
        }
    }
    if (sub == 0) {
        out_x[feat] = common::bf16_rn(out0 * 0.25f);
        if constexpr (Tokens > 1) out_x[kWidth + feat] = common::bf16_rn(out1 * 0.25f);
    }
    if (staged && tid < Tokens * kStreams) {
        const int t             = tid >> 2;
        const int s             = tid & 3;
        const std::int64_t base = (std::int64_t(t) * kStreams + s) * kWidth + feat0;
        *reinterpret_cast<uint4*>(residual_out + base) =
            *reinterpret_cast<const uint4*>(staged + base);
    }
}

std::atomic<std::uint64_t>& hc_smem_carveout_mask() {
    static std::atomic<std::uint64_t> mask{0u};
    return mask;
}

void release_hc_smem_carveout(int dev) noexcept {
    if (dev >= 0 && dev < 64) {
        hc_smem_carveout_mask().fetch_and(~(std::uint64_t(1) << dev), std::memory_order_relaxed);
    }
}

void register_hc_teardown_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        ::ninfer::register_device_teardown_callback(&release_hc_smem_carveout);
    });
}

template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 5 : 3) void hc_up_hmma_fused_v100_kernel(
    const float* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const float2* __restrict__ stream_err, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    const float* __restrict__ inj_partials, __nv_bfloat16* __restrict__ out_x,
    float* __restrict__ j_out, int count);

template <bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_prefill_prep_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ w_inj, half* __restrict__ z_fp16,
    float* __restrict__ z_inv_out, std::uint8_t* __restrict__ z_fb_out,
    float* __restrict__ z_err_l1_out, float* __restrict__ z_err_max_out,
    float* __restrict__ stream_inv_out, float* __restrict__ j_out, int tok_offset);

void ensure_hc_smem_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    const std::uint64_t bit = std::uint64_t(1) << dev;
    if (hc_smem_carveout_mask().load(std::memory_order_acquire) & bit) return;
    register_hc_teardown_once();
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (hc_smem_carveout_mask().load(std::memory_order_relaxed) & bit) return;
    bool ok = true;
    auto set_max = [&](const void* fn) {
        ok = ok && (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) == cudaSuccess);
    };
    set_max(reinterpret_cast<const void*>(hc_up_hmma_fused_v100_kernel<1>));
    set_max(reinterpret_cast<const void*>(hc_up_hmma_fused_v100_kernel<2>));
    set_max(reinterpret_cast<const void*>(hc_up_prefill_v100_kernel));
    set_max(reinterpret_cast<const void*>(hc_up_collapse_prefill_v100_kernel<true>));
    set_max(reinterpret_cast<const void*>(hc_up_collapse_prefill_v100_kernel<false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, true, true>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, true, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, false, true>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, false, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<false, false, true>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<false, false, false>));
    if (ok) hc_smem_carveout_mask().fetch_or(bit, std::memory_order_release);
}

template <bool Combine, bool Unit, bool HasInject>
void launch_fused_gemv_down_typed(hc::Operands o, const __nv_bfloat16* z_in,
                                  __nv_bfloat16* residual_dst, __nv_bfloat16* z_norm_dst,
                                  const std::uint8_t* dn_codes, const __nv_bfloat16* w_inj,
                                  float* partials, int m, cudaStream_t stream) {
    const int row_blocks = kRank / 8 + (HasInject ? 1 : 0);
    const dim3 grid(row_blocks, kStreams, 1);
    if (m == 1) {
        hc_fused_combine_down_v100_kernel<1, Combine, Unit, HasInject>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj,
                                       partials, m);
    } else {
        hc_fused_combine_down_v100_kernel<2, Combine, Unit, HasInject>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj,
                                       partials, m);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_fused_gemv_up(const float* partials, const __nv_bfloat16* dn_sc, const __nv_bfloat16* z,
                          const std::uint8_t* up_codes, const __nv_bfloat16* up_sc,
                          __nv_bfloat16* x_out, float* j_out, const __nv_bfloat16* staged,
                          __nv_bfloat16* residual_out, int m, cudaStream_t stream) {
    if (m == 1) {
        hc_fused_reduce_up_gemv_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_sc, z, up_codes, up_sc, x_out, j_out, staged, residual_out);
    } else {
        hc_fused_reduce_up_gemv_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_sc, z, up_codes, up_sc, x_out, j_out, staged, residual_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------- Prefill M > 32: Fused Prep + One-Shot FP8 Weight Decode + cuBLAS Tensor-Op ----------

inline bool hc_cublas_can_launch(cudaStream_t stream) {
    return ninfer::ops::detail::volta_cublas_prepare(stream);
}

inline void hc_cublas_gemm_tn_ws(const half* a, const half* b, void* c, cudaDataType_t c_type,
                                 int m, int n, int k, float alpha, cudaStream_t stream, void* ws,
                                 std::size_t ws_bytes) {
    if (!ninfer::ops::detail::volta_cublas_gemm_tn_ws(a, b, c, c_type, m, n, k, alpha, stream, ws,
                                                      ws_bytes)) {
        throw std::runtime_error("HC cuBLAS GEMM failed to launch");
    }
}

// Decode W_down [256, 8192] from FP8 E4M3 -> 2^-8 scaled FP16 once per call (512 blocks).
__global__ __launch_bounds__(256, 4) void hc_decode_fp8_weights_v100_kernel(
    const std::uint8_t* __restrict__ dn_codes, half* __restrict__ w_dn_fp16) {
    const int idx  = int(blockIdx.x) * 256 + int(threadIdx.x);
    const uint4 cw = __ldg(reinterpret_cast<const uint4*>(dn_codes) + idx);
    __align__(16) half2 h0[4], h1[4];
    fp8_u32_to_half2x2(cw.x, h0[0], h0[1]);
    fp8_u32_to_half2x2(cw.y, h0[2], h0[3]);
    fp8_u32_to_half2x2(cw.z, h1[0], h1[1]);
    fp8_u32_to_half2x2(cw.w, h1[2], h1[3]);
    auto* out = reinterpret_cast<uint4*>(w_dn_fp16) + idx * 2;
    out[0]    = *reinterpret_cast<const uint4*>(h0);
    out[1]    = *reinterpret_cast<const uint4*>(h1);
}

// 1 CTA/token x 256 threads: optional Combine/Add + RMSNorm -> residual, inline w_inj dots -> j_out,
// and exact per-token power-of-2 scaled z_fp16 for cuBLAS down + fused up+collapse.
// Uses 96 KiB SMEM carveout (ensure_hc_smem_carveout) so 16.6 KiB s_z runs at 4 CTAs/SM (32 warps/SM).
template <bool Combine, bool Unit, bool HasInject>
__global__ __launch_bounds__(256, 4) void hc_prefill_prep_v100_kernel(
    hc::Operands o, const __nv_bfloat16* __restrict__ z_bf16,
    const __nv_bfloat16* __restrict__ w_inj, half* __restrict__ z_fp16,
    float* __restrict__ z_inv_out, std::uint8_t* __restrict__ z_fb_out,
    float* __restrict__ z_err_l1_out, float* __restrict__ z_err_max_out,
    float* __restrict__ stream_inv_out, float* __restrict__ j_out, int tok_offset) {
    constexpr hc::Form Kind = Unit ? hc::Form::AddNorm : hc::Form::CombineNorm;
    const int tok           = int(blockIdx.x);
    const int g_tok         = tok_offset + tok;
    const int tid           = int(threadIdx.x); // 0..255
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int elem          = tid * 8;

    __shared__ uint4 s_z[kStreams][256];
    __shared__ float smem[8][kStreams];
    __shared__ float s_inv[kStreams];
    __shared__ unsigned s_wmax[8];
    __shared__ float s_el1[8];
    __shared__ float s_emax[8];

    if constexpr (Combine) {
        const uint4 y_bits = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(g_tok) * kWidth + elem));
        const auto y       = common::load_vec<common::Bf16x8Pack>(&y_bits);
#pragma unroll 1
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
            // Ordinary load: o.input may alias o.residual in place.
            const uint4 h_bits = *reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(o.input) + row * kWidth + elem);
            auto h        = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const float j = Unit ? 1.0f : o.injection[row];
            float sq_s    = 0.0f;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc::update<Kind>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sq_s         = fmaf(f.x, f.x, fmaf(f.y, f.y, sq_s));
            }
            const uint4 h_u4 = common::load_vec<uint4>(&h);
            s_z[s][tid]      = h_u4;
            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(o.residual) + row * kWidth +
                                      elem) = h_u4;
            const float v                   = common::warp_reduce_sum(sq_s);
            if (lane == 0) smem[warp][s] = v;
        }
        __syncthreads();
        if (tid < kStreams) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) total += smem[w][tid];
            const float inv = rsqrtf(total * (1.0f / float(kWidth)) + o.epsilon);
            s_inv[tid]      = inv;
            stream_inv_out[std::int64_t(tok) * kStreams + tid] = inv;
        }
        __syncthreads();
    }

    unsigned local_max    = 0u;
    unsigned local_min_nz = 0x7fffu;
    float dots[kStreams]{};
#pragma unroll 1
    for (int s = 0; s < kStreams; ++s) {
        uint4 cur;
        if constexpr (Combine) {
            const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(o.weight) + s * kWidth + elem));
            const auto gain  = common::load_vec<common::Bf16x8Pack>(&gain_bits);
            const uint4 h_u4 = s_z[s][tid];
            const auto h     = common::load_vec<common::Bf16x8Pack>(&h_u4);
            const float inv  = s_inv[s];
            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], gain.pair[p], inv);
            cur = common::load_vec<uint4>(&norm);
        } else {
            const auto* zx = z_bf16 + std::int64_t(g_tok) * kTotal;
            cur            = __ldg(reinterpret_cast<const uint4*>(zx + s * kWidth + elem));
        }
        s_z[s][tid] = cur;

        const unsigned words[4]{cur.x, cur.y, cur.z, cur.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned w  = words[i];
            const unsigned lo = w & 0x7fffu;
            const unsigned hi = (w >> 16) & 0x7fffu;
            local_max         = max(local_max, max(lo, hi));
            local_min_nz      = min(local_min_nz, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
        }
        if constexpr (HasInject) {
            const float2 x0 = common::bf16x2_bits_to_float2(words[0]);
            const float2 x1 = common::bf16x2_bits_to_float2(words[1]);
            const float2 x2 = common::bf16x2_bits_to_float2(words[2]);
            const float2 x3 = common::bf16x2_bits_to_float2(words[3]);
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(
                    w_inj + r * kTotal + s * kWidth + elem));
                const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                dots[r] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[r]));
                dots[r] = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[r]));
                dots[r] = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[r]));
                dots[r] = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[r]));
            }
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, d));
    }
    if (lane == 0) s_wmax[warp] = local_max;

    if constexpr (HasInject) {
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            const float v = common::warp_reduce_sum(dots[r]);
            if (lane == 0) smem[warp][r] = v;
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (tid < kStreams) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) total += smem[w][tid];
            j_out[std::int64_t(g_tok) * kStreams + tid] = 2.0f * common::sigmoid(total * 0.25f);
        }
    }

    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, s_wmax[w]);

    float z_scale        = 1.0f;
    float z_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool z_fb            = false;
    if (bmax >= 0x7f80u) {
        z_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        z_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        z_inv             = inverse_pow2(z_scale);
        if (exp_max + shift > 15 || exp_max + shift < -10) {
            z_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float err_l1         = 0.0f;
    float err_max        = 0.0f;
    auto* z_dst          = z_fp16 + std::int64_t(tok) * kTotal;
    const bool check_err = (!z_fb) && (local_min_nz < min_exact_u);
#pragma unroll 1
    for (int s = 0; s < kStreams; ++s) {
        uint4 out{};
        if (!z_fb) {
            const uint4 cur = s_z[s][tid];
            const unsigned words[4]{cur.x, cur.y, cur.z, cur.w};
            auto* h = reinterpret_cast<half2*>(&out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = common::bf16x2_bits_to_float2(words[i]);
                h[i]           = __floats2half2_rn(f.x * z_scale, f.y * z_scale);
            }
            if (__builtin_expect(check_err, false)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned lo = words[i] & 0x7fffu;
                    const unsigned hi = (words[i] >> 16) & 0x7fffu;
                    if ((lo != 0u && lo < min_exact_u) || (hi != 0u && hi < min_exact_u)) {
                        const float2 f  = common::bf16x2_bits_to_float2(words[i]);
                        const float2 hf = __half22float2(h[i]);
                        const float ex  = fabsf(f.x - hf.x * z_inv);
                        const float ey  = fabsf(f.y - hf.y * z_inv);
                        err_l1 += ex + ey;
                        err_max = fmaxf(err_max, fmaxf(ex, ey));
                    }
                }
            }
        }
        *reinterpret_cast<uint4*>(z_dst + s * kWidth + elem) = out;
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        err_l1 += __shfl_down_sync(0xffffffffu, err_l1, d);
        err_max = fmaxf(err_max, __shfl_down_sync(0xffffffffu, err_max, d));
    }
    if (lane == 0) {
        s_el1[warp]  = err_l1;
        s_emax[warp] = err_max;
    }
    __syncthreads();

    if (tid == 0) {
        float total_l1  = 0.0f;
        float total_max = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_l1 += s_el1[w];
            total_max = fmaxf(total_max, s_emax[w]);
        }
        z_inv_out[tok]     = z_fb ? 0.0f : z_inv;
        z_fb_out[tok]      = z_fb ? 1u : 0u;
        z_err_l1_out[tok]  = z_fb ? 0.0f : total_l1;
        z_err_max_out[tok] = z_fb ? 0.0f : total_max;
    }
}

__device__ __forceinline__ uint4 reconstruct_z_norm_u4(const __nv_bfloat16* residual,
                                                       const __nv_bfloat16* norm_weight,
                                                       float inv, int g_tok, int s, int elem) {
    const std::int64_t row = std::int64_t(g_tok) * kStreams + s;
    const uint4 h_bits     = __ldg(reinterpret_cast<const uint4*>(residual + row * kWidth + elem));
    const uint4 g_bits     = __ldg(reinterpret_cast<const uint4*>(norm_weight + s * kWidth + elem));
    const auto h           = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto g           = common::load_vec<common::Bf16x8Pack>(&g_bits);
    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) norm.pair[p] = hc::normalize_pair(h.pair[p], g.pair[p], inv);
    return common::load_vec<uint4>(&norm);
}

// 1 CTA/token x 256 threads: scale down_f32 -> SiLU -> BF16 -> per-token power-of-2 scaled u_fp16.
template <bool FusedFallback>
__global__ __launch_bounds__(256, 4) void hc_gates_prefill_v100_kernel(
    const float* __restrict__ down_f32, const float* __restrict__ z_inv,
    const std::uint8_t* __restrict__ z_fb, const float* __restrict__ z_err_l1,
    const __nv_bfloat16* __restrict__ z_bf16, const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_weight, const float* __restrict__ stream_inv,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    __nv_bfloat16* __restrict__ out_u_bf16, half* __restrict__ out_u_fp16,
    float* __restrict__ u_inv_out, std::uint8_t* __restrict__ u_fb_out,
    float* __restrict__ u_err_l1_out, int tok_offset) {
    const int tok   = int(blockIdx.x);
    const int g_tok = tok_offset + tok;
    const int row   = int(threadIdx.x); // 0..255

    const __nv_bfloat16 dn_sc = dn_scales[row];
    const float z_err_bound   = 3.5f * z_err_l1[tok];
    float acc                 = down_f32[std::int64_t(tok) * kRank + row] * z_inv[tok];
    const bool row_fb =
        (z_fb[tok] != 0u) || !isfinite(acc) ||
        (z_err_bound > 0.0f && down_err_may_flip_bf16_silu(acc, z_err_bound, dn_sc));
    const int lane   = row & 31;
    unsigned fb_mask = __ballot_sync(0xffffffffu, row_fb);
    double fb_acc    = 0.0;
    if (__builtin_expect(fb_mask != 0u, false)) {
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row = (row & ~31) + fb_lane;
            const auto* wr   = dn_codes + std::int64_t(fb_row) * kTotal;
            double sum       = 0.0;
            if constexpr (FusedFallback) {
                for (int s = 0; s < kStreams; ++s) {
                    const float inv = stream_inv[std::int64_t(tok) * kStreams + s];
                    for (int d = lane * 16; d < kWidth; d += 32 * 16) {
                        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wr + s * kWidth + d));
                        const uint4 a0 =
                            reconstruct_z_norm_u4(residual, norm_weight, inv, g_tok, s, d);
                        const uint4 a1 =
                            reconstruct_z_norm_u4(residual, norm_weight, inv, g_tok, s, d + 8);
                        sum = dot_fp8_bf16_k16_f64(sum, w, a0, a1);
                    }
                }
            } else {
                const auto* zx = z_bf16 + std::int64_t(g_tok) * kTotal;
                for (int k = lane * 16; k < kTotal; k += 32 * 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                    sum            = dot_fp8_bf16_k16_f64(sum, w, a0, a1);
                }
            }
            sum = warp_xor_sum_f64(sum);
            if (lane == fb_lane) fb_acc = sum;
        }
    }

    const float scaled_down =
        row_fb ? static_cast<float>((fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc)))
               : apply_fp8_row_scale_64(acc, dn_sc);
    const __nv_bfloat16 u_bf = common::bf16_rn(common::silu(scaled_down));

    const unsigned u_bits = unsigned(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    }
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) wmax[row >> 5] = largest;
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) bmax = max(bmax, wmax[w]);

    float u_scale        = 1.0f;
    float u_inv          = 1.0f;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = int(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
        }
    }

    float u_el1 = 0.0f;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[std::int64_t(tok) * kRank + row] = __float2half_rn(0.0f);
    } else {
        const float uf = __bfloat162float(u_bf);
        const half uh  = __float2half_rn(uf * u_scale);
        out_u_fp16[std::int64_t(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d);
    if ((row & 31) == 0) s_ul1[row >> 5] = u_el1;
    __syncthreads();
    float total_u_l1 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total_u_l1 += s_ul1[w];

    if (row == 0) {
        u_inv_out[tok]    = u_fb ? 0.0f : u_inv;
        u_fb_out[tok]     = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0f : total_u_l1;
    }
    if (__builtin_expect(u_fb || total_u_l1 > 0.0f, false)) {
        out_u_bf16[std::int64_t(tok) * kRank + row] = u_bf;
    }
}

struct V100Scratch {
    __nv_bfloat16* u;
    half* u_fp16;
    float* scales;
    std::uint8_t* fb;
    float* u_err_l1;
    float* partials;
    float2* split_err;
};

template <class Arena>
V100Scratch allocate_v100(Arena& arena, int tokens) {
    const int n = std::min(tokens, kChunk);
    V100Scratch s{};
    if (n <= kFusedGemvMaxM) {
        s.partials =
            static_cast<float*>(arena.alloc(DType::FP32, {kPartStride, kStreams, n}, 256).data);
        return s;
    }
    s.u        = static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {kRank, n}, 256).data);
    s.u_fp16   = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
    s.scales   = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    s.fb       = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    s.u_err_l1 = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    const int splits = n <= kFusedHmmaMaxM ? kDownSplitSmall : (n <= 128 ? 8 : 4);
    s.partials       = static_cast<float*>(arena.alloc(DType::FP32, {kRank, n, splits}, 256).data);
    s.split_err =
        static_cast<float2*>(arena.alloc_bytes(std::size_t(n) * splits * sizeof(float2), 256).data);
    return s;
}

constexpr std::size_t kHcCublasWsBytes = std::size_t(1) << 20; // 1 MiB Split-K workspace for hc_down

struct V100PrefillWeights {
    half* w_dn_fp16;
    void* cublas_ws;
};

struct V100PrefillChunk {
    half* z_fp16;
    float* z_inv;
    std::uint8_t* z_fb;
    float* z_err_l1;
    float* z_err_max;
    float* stream_inv;
    __nv_bfloat16* u_bf16;
    half* u_fp16;
    float* u_inv;
    std::uint8_t* u_fb;
    float* u_err_l1;
    float* down_f32;
};

template <class Arena>
V100PrefillWeights allocate_prefill_weights(Arena& arena) {
    V100PrefillWeights w{};
    w.w_dn_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(kRank) * kTotal * sizeof(half), 256).data);
    w.cublas_ws = arena.alloc_bytes(kHcCublasWsBytes, 256).data;
    return w;
}

template <class Arena>
V100PrefillChunk allocate_prefill_chunk(Arena& arena, int n, bool fused) {
    V100PrefillChunk c{};
    c.z_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(n) * kTotal * sizeof(half), 256).data);
    c.z_inv     = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.z_fb      = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    c.z_err_l1  = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.z_err_max = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    if (fused) {
        c.stream_inv = static_cast<float*>(arena.alloc(DType::FP32, {kStreams, n}, 256).data);
    }
    c.u_bf16   = static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {kRank, n}, 256).data);
    c.u_fp16   = static_cast<half*>(arena.alloc(DType::FP16, {kRank, n}, 256).data);
    c.u_inv    = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.u_fb     = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(n), 256).data);
    c.u_err_l1 = static_cast<float*>(arena.alloc(DType::FP32, {n}, 256).data);
    c.down_f32 = static_cast<float*>(
        arena.alloc_bytes(std::size_t(n) * kRank * sizeof(float), 256).data);
    return c;
}

std::size_t legacy_capacity_v100(int first, int last) {
    const auto bytes = [](int m) {
        WorkspaceLayoutBuilder layout;
        (void)allocate_v100(layout, m);
        return layout.peak_bytes(1);
    };
    std::size_t peak = bytes(std::min(last, kChunk));
    for (int edge : {kFusedGemvMaxM, kFusedHmmaMaxM, 128, 256}) {
        if (first <= edge && edge < last) peak = std::max(peak, bytes(edge));
    }
    if (last > kChunk) peak = std::max(peak, bytes(kChunk));
    return peak;
}

std::size_t prefill_capacity_v100(int tokens, bool fused) {
    const int n = std::min(tokens, kPrefillChunk);
    WorkspaceLayoutBuilder layout;
    (void)allocate_prefill_weights(layout);
    (void)allocate_prefill_chunk(layout, n, fused);
    return layout.peak_bytes(1);
}

std::size_t capacity_v100_h2048(LinearPolicy, LinearPolicy, bool, int first, int last) {
    std::size_t peak = legacy_capacity_v100(first, last);
    if (last >= kCublasPrefillMinM) {
        peak = std::max(peak, prefill_capacity_v100(last, false));
    }
    return peak;
}

template <bool Combine>
void launch_prefill_cublas_v100(Weights w, hc::Operands o, const __nv_bfloat16* z_base,
                                __nv_bfloat16* x_base, float* j_base, int total_m,
                                MemoryArena& local, cudaStream_t stream) {
    const auto* w_inj    = w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
    const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
    const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
    const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
    const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);
    const auto* res_ptr  = Combine ? static_cast<const __nv_bfloat16*>(o.residual) : nullptr;
    const auto* wt_ptr   = Combine ? static_cast<const __nv_bfloat16*>(o.weight) : nullptr;
    const bool unit      = Combine && (o.injection == nullptr);

    ensure_hc_smem_carveout();
    const auto pw = allocate_prefill_weights(local);
    // Only decode W_down (512 blocks); W_up is consumed on-the-fly by hc_up_collapse_prefill_v100_kernel.
    hc_decode_fp8_weights_v100_kernel<<<512, 256, 0, stream>>>(dn_codes, pw.w_dn_fp16);
    CUDA_CHECK(cudaGetLastError());

    for (int offset = 0; offset < total_m; offset += kPrefillChunk) {
        const int n      = std::min(kPrefillChunk, total_m - offset);
        auto chunk_scope = local.scope();
        const auto c     = allocate_prefill_chunk(local, n, Combine);

        if constexpr (Combine) {
            if (unit) {
                if (j_base)
                    hc_prefill_prep_v100_kernel<true, true, true><<<n, 256, 0, stream>>>(
                        o, nullptr, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.stream_inv, j_base, offset);
                else
                    hc_prefill_prep_v100_kernel<true, true, false><<<n, 256, 0, stream>>>(
                        o, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.stream_inv, nullptr, offset);
            } else {
                if (j_base)
                    hc_prefill_prep_v100_kernel<true, false, true><<<n, 256, 0, stream>>>(
                        o, nullptr, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.stream_inv, j_base, offset);
                else
                    hc_prefill_prep_v100_kernel<true, false, false><<<n, 256, 0, stream>>>(
                        o, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                        c.stream_inv, nullptr, offset);
            }
        } else {
            if (j_base)
                hc_prefill_prep_v100_kernel<false, false, true><<<n, 256, 0, stream>>>(
                    o, z_base, w_inj, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max, nullptr,
                    j_base, offset);
            else
                hc_prefill_prep_v100_kernel<false, false, false><<<n, 256, 0, stream>>>(
                    o, z_base, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
                    nullptr, nullptr, offset);
        }
        CUDA_CHECK(cudaGetLastError());

        hc_cublas_gemm_tn_ws(pw.w_dn_fp16, c.z_fp16, c.down_f32, CUDA_R_32F, kRank, n, kTotal, 1.0f,
                             stream, pw.cublas_ws, kHcCublasWsBytes);

        hc_gates_prefill_v100_kernel<Combine><<<n, 256, 0, stream>>>(
            c.down_f32, c.z_inv, c.z_fb, c.z_err_l1, z_base, res_ptr, wt_ptr, c.stream_inv,
            dn_codes, dn_sc, c.u_bf16, c.u_fp16, c.u_inv, c.u_fb, c.u_err_l1, offset);
        CUDA_CHECK(cudaGetLastError());

        const dim3 up_grid(kWidth / 32, static_cast<unsigned>(common::div_up(n, 64)));
        hc_up_collapse_prefill_v100_kernel<Combine><<<up_grid, 256, 0, stream>>>(
            c.u_fp16, c.z_fp16, c.u_inv, c.u_fb, c.u_err_l1, c.z_inv, c.z_fb, c.z_err_max,
            c.u_bf16, z_base, res_ptr, wt_ptr, c.stream_inv, up_codes, up_sc, x_base, n, offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_v100_h2048_legacy(Weights w, const __nv_bfloat16* z_base, __nv_bfloat16* x_base,
                              float* j_base, int total_m, MemoryArena& local, cudaStream_t stream) {
    const auto* w_inj    = w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
    const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
    const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
    const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
    const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);

    if (total_m <= kFusedGemvMaxM) {
        const auto s = allocate_v100(local, total_m);
        hc::Operands empty_o{};
        if (j_base)
            launch_fused_gemv_down_typed<false, false, true>(empty_o, z_base, nullptr, nullptr,
                                                             dn_codes, w_inj, s.partials, total_m,
                                                             stream);
        else
            launch_fused_gemv_down_typed<false, false, false>(empty_o, z_base, nullptr, nullptr,
                                                              dn_codes, nullptr, s.partials,
                                                              total_m, stream);
        launch_fused_gemv_up(s.partials, dn_sc, z_base, up_codes, up_sc, x_base, j_base, nullptr,
                             nullptr, total_m, stream);
        return;
    }

    for (int offset = 0; offset < total_m; offset += kChunk) {
        const int m      = std::min(kChunk, total_m - offset);
        auto chunk_scope = local.scope();
        const auto s     = allocate_v100(local, m);
        const auto* z_in = z_base + std::int64_t(offset) * kTotal;
        auto* x_out      = x_base + std::int64_t(offset) * kWidth;
        float* j_out     = j_base ? (j_base + std::int64_t(offset) * kStreams) : nullptr;

        if (m <= kFusedGemvMaxM) {
            hc::Operands empty_o{};
            if (j_out)
                launch_fused_gemv_down_typed<false, false, true>(empty_o, z_in, nullptr, nullptr,
                                                                 dn_codes, w_inj, s.partials, m,
                                                                 stream);
            else
                launch_fused_gemv_down_typed<false, false, false>(empty_o, z_in, nullptr, nullptr,
                                                                  dn_codes, nullptr, s.partials, m,
                                                                  stream);
            launch_fused_gemv_up(s.partials, dn_sc, z_in, up_codes, up_sc, x_out, j_out, nullptr,
                                 nullptr, m, stream);
            continue;
        }

        if (j_out) {
            hc_inject_v100_kernel<<<m, 256, 0, stream>>>(z_in, w_inj, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        }

        if (m <= 8) {
            hc_down_hmma_small_v100_kernel<1, false>
                <<<dim3(kRank / 32, kDownSplitSmall), 128, 0, stream>>>(z_in, dn_codes, s.partials,
                                                                        nullptr, s.split_err, m);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<false><<<m, kRank, 0, stream>>>(
                s.partials, s.split_err, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc, s.u,
                s.u_fp16, nullptr, nullptr, m, kDownSplitSmall);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_small_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else if (m <= kFusedHmmaMaxM) {
            hc_down_hmma_small_v100_kernel<2, false>
                <<<dim3(kRank / 32, kDownSplitSmall), 128, 0, stream>>>(z_in, dn_codes, s.partials,
                                                                        nullptr, s.split_err, m);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<false><<<m, kRank, 0, stream>>>(
                s.partials, s.split_err, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc, s.u,
                s.u_fp16, nullptr, nullptr, m, kDownSplitSmall);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const int splits = m <= 128 ? 8 : 4;
            const dim3 grid(kRank / 64, common::div_up(m, 64), splits);
            hc_down_prefill_v100_kernel<<<grid, 256, 0, stream>>>(z_in, dn_codes, s.partials,
                                                                  s.split_err, m, splits);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<false><<<m, kRank, 0, stream>>>(
                s.partials, s.split_err, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc, s.u,
                s.u_fp16, nullptr, nullptr, m, splits);
            CUDA_CHECK(cudaGetLastError());
            ensure_hc_smem_carveout();
            hc_up_prefill_v100_kernel<<<dim3(kWidth / 32, common::div_up(m, 64)), 256, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

void launch_v100_h2048(Weights w, const Tensor& z, Tensor& out, Tensor* j, Workspace workspace,
                       CudaExecutionView e) {
    const auto stream  = e.stream();
    const int total_m  = z.ne[2];
    const auto* z_base = static_cast<const __nv_bfloat16*>(z.data);
    auto* x_base       = static_cast<__nv_bfloat16*>(out.data);
    float* j_base      = j ? static_cast<float*>(j->data) : nullptr;

    if (total_m >= kCublasPrefillMinM && hc_cublas_can_launch(stream)) {
        const auto mem = workspace.reserve(prefill_capacity_v100(total_m, false));
        MemoryArena local(mem);
        hc::Operands empty_o{};
        launch_prefill_cublas_v100<false>(w, empty_o, z_base, x_base, j_base, total_m, local,
                                          stream);
        return;
    }

    const auto mem = workspace.reserve(legacy_capacity_v100(total_m, total_m));
    MemoryArena local(mem);
    launch_v100_h2048_legacy(w, z_base, x_base, j_base, total_m, local, stream);
}

__device__ __noinline__ unsigned hc_up_hmma_down_fallback_halfwarp(
    unsigned half_mask, int lane, int lane16, int r0, int r1, unsigned orig_bad, bool force_all,
    bool has_conv, float dn_err_bnd, float intra_bnd, const float* __restrict__ ds,
    const float* __restrict__ da, const __nv_bfloat16* __restrict__ zx,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    __nv_bfloat16* u_smem0, __nv_bfloat16* u_smem1, unsigned largest) {
    unsigned bad_bits = 0u;
    if (orig_bad != 0u) {
        unsigned cand = orig_bad;
        while (cand != 0u) {
            const int bi = __ffs(cand) - 1;
            cand &= cand - 1u;
            const int rr            = (bi < 8) ? (r0 + bi) : (r1 + bi - 8);
            const float v           = __ldg(ds + rr);
            const float ap          = __ldg(da + rr);
            const __nv_bfloat16 scb = dn_scales[rr];
            const float acc_err_bnd = (96.0f * 6.0e-8f) * ap + intra_bnd;
            const bool need_exact =
                force_all || !isfinite(v) ||
                (has_conv && down_err_may_flip_bf16_silu(v, dn_err_bnd, scb)) ||
                down_acc_may_corrupt_silu(v, acc_err_bnd, scb);
            if (need_exact) {
                bad_bits |= (1u << bi);
            } else {
                const __nv_bfloat16 ub =
                    common::bf16_rn(common::silu(apply_fp8_row_scale_64(v, scb)));
                if (bi < 8)
                    u_smem0[bi] = ub;
                else
                    u_smem1[bi - 8] = ub;
                largest = max(largest, unsigned(__bfloat16_as_ushort(ub)) & 0x7fffu);
            }
        }
    }
    unsigned any_lane_mask = __ballot_sync(half_mask, bad_bits != 0u) & half_mask;
    while (any_lane_mask != 0u) {
        const int src_lane = __ffs(any_lane_mask) - 1;
        any_lane_mask &= any_lane_mask - 1u;
        const int src_lane16 = src_lane & 15;
        unsigned src_bits    = __shfl_sync(half_mask, bad_bits, src_lane16, 16);
        const int src_r0     = __shfl_sync(half_mask, r0, src_lane16, 16);
        const int src_r1     = __shfl_sync(half_mask, r1, src_lane16, 16);
        while (src_bits != 0u) {
            const int bi = __ffs(src_bits) - 1;
            src_bits &= src_bits - 1u;
            const int fb_row = (bi < 8) ? (src_r0 + bi) : (src_r1 + bi - 8);
            const auto* wr   = dn_codes + std::int64_t(fb_row) * kTotal;
            double sum       = 0.0;
            for (int k = lane16 * 16; k < kTotal; k += 16 * 16) {
                const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                sum            = dot_fp8_bf16_k16_f64(sum, w, a0, a1);
            }
            sum = half_warp_xor_sum_f64(half_mask, sum);
            if (lane == src_lane) {
                const float sc_f = __bfloat162float(dn_scales[fb_row]);
                const __nv_bfloat16 ub = common::bf16_rn(
                    common::silu(static_cast<float>((sum * 64.0) * double(sc_f))));
                if (bi < 8)
                    u_smem0[bi] = ub;
                else
                    u_smem1[bi - 8] = ub;
                largest = max(largest, unsigned(__bfloat16_as_ushort(ub)) & 0x7fffu);
            }
        }
    }
    return largest;
}

// ---------- Fused Reduce + Up + Mix (3 <= M <= 16): Zero-Barrier Half-Warp Setup + HMMA.884 ----------
// Prefetches up_codes from HBM2 before computing SiLU/scale/u_fp16 via 16-thread half-warp shuffles
// (1 half-warp per token, 0 extra __syncthreads()), eliminating the hc_down_reduce launch completely.
template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 5 : 3) void hc_up_hmma_fused_v100_kernel(
    const float* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const float2* __restrict__ stream_err, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    const float* __restrict__ inj_partials, __nv_bfloat16* __restrict__ out_x,
    float* __restrict__ j_out, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2

    __shared__ uint4 u_s[kTileN][kRank / 8];    // 4 KB (Tiles=1) or 8 KB (Tiles=2)
    __shared__ uint4 u_bf_s[kTileN][kRank / 8]; // exact BF16 u for rare per-feature fallback
    union alignas(16) {
        half w_s[32 * kStride];   // 8,704 B
        float sm[4][kTileN * 32]; // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_err[kTileN];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0       = int(blockIdx.x) * 8;
    const int tok0        = int(blockIdx.y) * kTileN;
    const int local_count = min(kTileN, count - tok0);
    if (local_count <= 0) return;
    const int tid      = int(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2;
    const int load_col = tid & 3;

    // Issue first HBM2 up_codes prefetch immediately so the half-warp u_fp16 prep hides under it.
    const int g_load_row = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row    = up_codes + std::int64_t(g_load_row) * kRank;
    uint4 cw0            = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1            = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    const int half_id        = tid >> 4; // 0..7 (1 half-warp per token)
    const int lane16         = tid & 15; // 0..15 (2 coalesced 8-elem stripes: k0=lane16, k1=lane16+16)
    const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    const int k0             = lane16;
    const int k1             = lane16 + 16;
    const int r0             = k0 * 8;
    const int r1             = k1 * 8;

    const uint4 sc_raw0 = __ldg(reinterpret_cast<const uint4*>(dn_scales + r0));
    const uint4 sc_raw1 = __ldg(reinterpret_cast<const uint4*>(dn_scales + r1));
    __align__(16) __nv_bfloat16 dsc_bf[16];
    *reinterpret_cast<uint4*>(&dsc_bf[0]) = sc_raw0;
    *reinterpret_cast<uint4*>(&dsc_bf[8]) = sc_raw1;

#pragma unroll
    for (int rep = 0; rep < Tiles; ++rep) {
        const int t = rep * 8 + half_id;
        if (t < local_count) {
            const int g_tok        = tok0 + t;
            const auto* se         = stream_err + std::int64_t(g_tok) * kStreams;
            const float dn_err_bnd = 3.5f * ((se[0].x + se[1].x) + (se[2].x + se[3].x));
            const float z_max      = fmaxf(fmaxf(se[0].y, se[1].y), fmaxf(se[2].y, se[3].y));
            const float intra_bnd  = (512.0f * 1.75f * 6.0e-8f) * z_max;
            const auto* ds         = down_sum + std::int64_t(g_tok) * kRank;
            const auto* da         = down_abs_sum + std::int64_t(g_tok) * kRank;

            __align__(16) __nv_bfloat16 u_bf[16];
            unsigned largest     = 0u;
            unsigned bad_bits    = 0u;
            const bool force_all = !isfinite(dn_err_bnd);
            const bool has_conv  = (dn_err_bnd > 0.0f);
            const int chunk_base[4]{r0, r0 + 4, r1, r1 + 4};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(ds + chunk_base[c]));
                const float4 av = __ldg(reinterpret_cast<const float4*>(da + chunk_base[c]));
                const float vc[4]{fv.x, fv.y, fv.z, fv.w};
                const float ac[4]{av.x, av.y, av.z, av.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i             = c * 4 + j;
                    const __nv_bfloat16 scb = dsc_bf[i];
                    const float x_hat       = apply_fp8_row_scale_64(vc[j], scb);
                    const float sc_abs      = fabsf(__bfloat162float(scb));
                    const float dx_acc      = ((96.0f * 6.0e-8f) * ac[j] + intra_bnd) * (64.0f * sc_abs);
                    const bool fast_ok =
                        !has_conv && !force_all && isfinite(vc[j]) && isfinite(x_hat) &&
                        (dx_acc <= 0.0009f);
                    if (__builtin_expect(fast_ok, true)) {
                        const __nv_bfloat16 ub = common::bf16_rn(v100_fast_silu(x_hat));
                        u_bf[i]                = ub;
                        largest = max(largest, unsigned(__bfloat16_as_ushort(ub)) & 0x7fffu);
                    } else {
                        bad_bits |= (1u << i);
                        u_bf[i] = __float2bfloat16_rn(0.0f);
                    }
                }
            }

            unsigned any_lane_mask = __ballot_sync(half_mask, bad_bits != 0u) & half_mask;
            if (__builtin_expect(any_lane_mask != 0u, false)) {
                const unsigned orig_bad = bad_bits;
                auto* u_smem0           = reinterpret_cast<__nv_bfloat16*>(&u_s[t][hc_u_col(t, k0)]);
                auto* u_smem1           = reinterpret_cast<__nv_bfloat16*>(&u_s[t][hc_u_col(t, k1)]);
                if (orig_bad != 0u) {
                    u_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                    u_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
                }
                largest = hc_up_hmma_down_fallback_halfwarp(
                    half_mask, lane, lane16, r0, r1, orig_bad, force_all, has_conv, dn_err_bnd,
                    intra_bnd, ds, da, z + std::int64_t(g_tok) * kTotal, dn_codes, dn_scales,
                    u_smem0, u_smem1, largest);
                if (orig_bad != 0u) {
                    *reinterpret_cast<uint4*>(&u_bf[0]) = u_s[t][hc_u_col(t, k0)];
                    *reinterpret_cast<uint4*>(&u_bf[8]) = u_s[t][hc_u_col(t, k1)];
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                largest = max(largest, __shfl_xor_sync(half_mask, largest, off, 16));

            float u_scale        = 1.0f;
            float u_inv          = 1.0f;
            unsigned min_exact_u = 0x0080u;
            bool u_fb            = false;
            if (largest >= 0x7f80u) {
                u_fb = true;
            } else if (largest != 0u) {
                const int exp_max = int(largest >> 7) - 127;
                const int shift   = min(120, max(-120, 14 - exp_max));
                u_scale           = __uint_as_float(unsigned(shift + 127) << 23);
                u_inv             = inverse_pow2(u_scale);
                if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 ||
                    exp_max + shift < -10) {
                    u_fb = true;
                } else {
                    const int min_exp = -17 - shift + 127;
                    min_exact_u       = min_exp <= 1 ? 0x0080u : (unsigned(min_exp) << 7);
                }
            }
            float u_el1 = 0.0f;
            if (u_fb) {
                u_bf_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                u_bf_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
                u_s[t][hc_u_col(t, k0)]    = uint4{};
                u_s[t][hc_u_col(t, k1)]    = uint4{};
            } else {
                uint4 out0, out1;
                auto* h0 = reinterpret_cast<half2*>(&out0);
                auto* h1 = reinterpret_cast<half2*>(&out1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float f0x = __bfloat162float(u_bf[2 * j]);
                    const float f0y = __bfloat162float(u_bf[2 * j + 1]);
                    const half2 hv0 = __floats2half2_rn(f0x * u_scale, f0y * u_scale);
                    h0[j]           = hv0;
                    const unsigned b0x = unsigned(__bfloat16_as_ushort(u_bf[2 * j])) & 0x7fffu;
                    const unsigned b0y = unsigned(__bfloat16_as_ushort(u_bf[2 * j + 1])) & 0x7fffu;
                    if (__builtin_expect((b0x != 0u && b0x < min_exact_u) ||
                                             (b0y != 0u && b0y < min_exact_u),
                                         false)) {
                        const float2 hf = __half22float2(hv0);
                        u_el1 += fabsf(f0x - hf.x * u_inv) + fabsf(f0y - hf.y * u_inv);
                    }

                    const float f1x = __bfloat162float(u_bf[8 + 2 * j]);
                    const float f1y = __bfloat162float(u_bf[8 + 2 * j + 1]);
                    const half2 hv1 = __floats2half2_rn(f1x * u_scale, f1y * u_scale);
                    h1[j]           = hv1;
                    const unsigned b1x = unsigned(__bfloat16_as_ushort(u_bf[8 + 2 * j])) & 0x7fffu;
                    const unsigned b1y =
                        unsigned(__bfloat16_as_ushort(u_bf[8 + 2 * j + 1])) & 0x7fffu;
                    if (__builtin_expect((b1x != 0u && b1x < min_exact_u) ||
                                             (b1y != 0u && b1y < min_exact_u),
                                         false)) {
                        const float2 hf = __half22float2(hv1);
                        u_el1 += fabsf(f1x - hf.x * u_inv) + fabsf(f1y - hf.y * u_inv);
                    }
                }
                u_s[t][hc_u_col(t, k0)] = out0;
                u_s[t][hc_u_col(t, k1)] = out1;
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                u_el1 += __shfl_xor_sync(half_mask, u_el1, off, 16);
            if (__builtin_expect(!u_fb && u_el1 > 0.0f, false)) {
                u_bf_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                u_bf_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
            }
            if (lane16 == 0) {
                s_inv[t]   = u_inv;
                s_u_err[t] = u_fb ? 0.0f : (3.5f * u_el1);
                s_fb[t]    = u_fb ? 1u : 0u;
            }
        } else {
            if (lane16 == 0) {
                s_inv[t]   = 0.0f;
                s_u_err[t] = 0.0f;
                s_fb[t]    = 0u;
            }
            u_s[t][hc_u_col(t, k0)] = uint4{};
            u_s[t][hc_u_col(t, k1)] = uint4{};
        }
    }

    if (blockIdx.x == 0 && inj_partials && tid < local_count * kStreams) {
        const int tok  = tok0 + (tid >> 2);
        const int r_id = tid & 3;
        const auto* pt = inj_partials + std::int64_t(tok) * kStreams * kStreams + r_id;
        const float v  = pt[0] + pt[kStreams] + pt[2 * kStreams] + pt[3 * kStreams];
        j_out[std::int64_t(tok) * kStreams + r_id] = 2.0f * v100_fast_sigmoid(v * 0.25f);
    }

    const int wr            = qp * 8 + r;
    const int phys_load_row = hc_w_row(load_row);
    const int phys_wr       = hc_w_row(wr);
    auto decode_fp8_16 = [&](half* dst, uint4 cw) {
        const unsigned words[4]{cw.x, cw.y, cw.z, cw.w};
        __align__(16) half2 h0[4], h1[4];
        fp8_u32_to_half2x2(words[0], h0[0], h0[1]);
        fp8_u32_to_half2x2(words[1], h0[2], h0[3]);
        fp8_u32_to_half2x2(words[2], h1[0], h1[1]);
        fp8_u32_to_half2x2(words[3], h1[2], h1[3]);
        *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h1);
    };

    float c[Tiles][8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_fp8_16(smem.w_s + phys_load_row * kStride + load_col * 16, cw0);
        decode_fp8_16(smem.w_s + phys_load_row * kStride + 64 + load_col * 16, cw1);
        __syncthreads();

        if (kt + 1 < kTiles) {
            const int nk = (kt + 1) * kBK;
            cw0          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + load_col * 16));
            cw1          = __ldcs(reinterpret_cast<const uint4*>(w_row + nk + 64 + load_col * 16));
        }

        const int k_base = warp * 32;
        const int u_vec0 = (kt * kBK + k_base) >> 3;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok  = t * 8 + r;
                const uint4 av = u_s[tok][hc_u_col(tok, u_vec0 + s)];
                volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok    = t * 8 + tok_idx;
            smem.sm[warp][ltok * 32 + hc_pcol(ltok, qp * 8 + col_idx)] = c[t][i];
        }
    }
    __syncthreads();

    for (int e = tid; e < local_count * 8; e += 128) {
        const int tok         = e >> 3;
        const int g_tok       = tok0 + tok;
        const int ff          = e & 7;
        const int d           = feat0 + ff;
        const bool tok_fb     = s_fb[tok] != 0u;
        const float u_err_256 = s_u_err[tok] * 256.0f;
        float sum             = 0.0f;
        float u_out_err       = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0f;
            if (__builtin_expect(tok_fb, false)) {
                const auto* wr_p = up_codes + std::int64_t(w_r) * kRank;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
            } else {
                const int idx = tok * 32 + hc_pcol(tok, s * 8 + ff);
                const float raw =
                    (smem.sm[0][idx] + smem.sm[1][idx] + smem.sm[2][idx] + smem.sm[3][idx]) *
                    s_inv[tok];
                dot = apply_fp8_row_scale_256(raw, up_scales[w_r]);
            }
            const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
            sum            = fmaf(v100_fast_sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0f, false)) {
                u_out_err +=
                    0.25f * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(up_scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0f &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5f * fabsf(sum)),
                             false)) {
            sum = 0.0f;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* wr_p = up_codes + std::int64_t(w_r) * kRank;
                float dot        = 0.0f;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, up_scales[w_r]);
                const float zv = __bfloat162float(z[std::int64_t(g_tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[std::int64_t(g_tok) * kWidth + d] = common::bf16_rn(sum * 0.25f);
    }
}

struct FusedHmmaScratch {
    __nv_bfloat16* z_norm;
    half* z_fp16;
    float* down_sum;
    float* down_abs_sum;
    float2* stream_err;
    float* inj_partials;
};

template <class Arena>
FusedHmmaScratch allocate_fused_hmma(Arena& arena, int m, bool inject) {
    FusedHmmaScratch s{};
    s.z_norm = static_cast<__nv_bfloat16*>(
        arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data);
    s.z_fp16 = static_cast<half*>(
        arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(half), 256).data);
    s.down_sum     = static_cast<float*>(arena.alloc(DType::FP32, {kRank, m}, 256).data);
    s.down_abs_sum = static_cast<float*>(arena.alloc(DType::FP32, {kRank, m}, 256).data);
    s.stream_err =
        static_cast<float2*>(arena.alloc_bytes(std::size_t(m) * kStreams * sizeof(float2), 256).data);
    if (inject) {
        s.inj_partials =
            static_cast<float*>(arena.alloc(DType::FP32, {kStreams, kStreams, m}, 256).data);
    }
    return s;
}

std::size_t fused_capacity_v100_h2048(LinearPolicy down, LinearPolicy up, bool inject, int first,
                                      int last) {
    std::size_t cap = 0;
    if (first <= kFusedGemvMaxM) {
        const int m = std::min(last, kFusedGemvMaxM);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256); // z_norm
        (void)layout.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256); // staged
        (void)layout.alloc(DType::FP32, {kPartStride, kStreams, m}, 256);
        cap = std::max(cap, layout.peak_bytes(1));
    }
    if (last > kFusedGemvMaxM && first <= kFusedHmmaBatchedMaxM) {
        const int m = std::min(last, kFusedHmmaBatchedMaxM);
        WorkspaceLayoutBuilder layout;
        (void)allocate_fused_hmma(layout, m, inject);
        cap = std::max(cap, layout.peak_bytes(1));
    }
    if (last > kFusedHmmaBatchedMaxM) {
        if (last >= kCublasPrefillMinM) {
            cap = std::max(cap, prefill_capacity_v100(last, true));
        }
        const int leg_hi = std::min(last, kCublasPrefillMinM - 1);
        const int leg_lo = std::min(std::max(first, kFusedHmmaBatchedMaxM + 1), leg_hi);
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {kWidth, kStreams, leg_hi});
        (void)layout.alloc_bytes(legacy_capacity_v100(leg_lo, leg_hi), 256);
        cap = std::max(cap, layout.peak_bytes(1));
    }
    return cap;
}

void fused_launch_v100_h2048(Weights w, hc::Operands o, Tensor& x, Tensor* j, MemorySpan storage,
                             CudaExecutionView e) {
    MemoryArena arena(storage);
    const int m       = o.columns;
    const auto stream = e.stream();
    if (m <= kFusedGemvMaxM) {
        auto* z_norm = static_cast<__nv_bfloat16*>(
            arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data);
        __nv_bfloat16* staged =
            o.input == o.residual
                ? static_cast<__nv_bfloat16*>(
                      arena.alloc_bytes(std::size_t(m) * kTotal * sizeof(__nv_bfloat16), 256).data)
                : nullptr;
        auto* partials =
            static_cast<float*>(arena.alloc(DType::FP32, {kPartStride, kStreams, m}, 256).data);

        auto* residual_out   = static_cast<__nv_bfloat16*>(o.residual);
        auto* residual_dst   = staged ? staged : residual_out;
        const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
        const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
        const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
        const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);
        const auto* w_inj =
            w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
        float* j_out = j ? static_cast<float*>(j->data) : nullptr;

        const bool unit = (o.injection == nullptr);
        if (unit) {
            if (j_out)
                launch_fused_gemv_down_typed<true, true, true>(o, nullptr, residual_dst, z_norm,
                                                               dn_codes, w_inj, partials, m, stream);
            else
                launch_fused_gemv_down_typed<true, true, false>(o, nullptr, residual_dst, z_norm,
                                                                dn_codes, nullptr, partials, m,
                                                                stream);
        } else {
            if (j_out)
                launch_fused_gemv_down_typed<true, false, true>(o, nullptr, residual_dst, z_norm,
                                                                dn_codes, w_inj, partials, m,
                                                                stream);
            else
                launch_fused_gemv_down_typed<true, false, false>(o, nullptr, residual_dst, z_norm,
                                                                 dn_codes, nullptr, partials, m,
                                                                 stream);
        }
        launch_fused_gemv_up(partials, dn_sc, z_norm, up_codes, up_sc,
                             static_cast<__nv_bfloat16*>(x.data), j_out, staged, residual_out, m,
                             stream);
        return;
    }

    if (m <= kFusedHmmaBatchedMaxM) {
        float* j_out         = j ? static_cast<float*>(j->data) : nullptr;
        const auto s         = allocate_fused_hmma(arena, m, j_out != nullptr);
        const auto* dn_codes = static_cast<const std::uint8_t*>(w.down.weight.qdata);
        const auto* dn_sc    = static_cast<const __nv_bfloat16*>(w.down.weight.scales);
        const auto* up_codes = static_cast<const std::uint8_t*>(w.up.weight.qdata);
        const auto* up_sc    = static_cast<const __nv_bfloat16*>(w.up.weight.scales);
        const auto* w_inj =
            w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
        auto* x_out     = static_cast<__nv_bfloat16*>(x.data);
        const bool unit = (o.injection == nullptr);

        const dim3 norm_grid(kStreams, static_cast<unsigned>(m));
        if (unit) {
            if (j_out)
                hc_combine_norm_inject_fp16_v100_kernel<true, true><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.z_fp16, s.down_sum, s.down_abs_sum, s.stream_err, w_inj,
                    s.inj_partials);
            else
                hc_combine_norm_inject_fp16_v100_kernel<true, false><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.z_fp16, s.down_sum, s.down_abs_sum, s.stream_err, nullptr,
                    nullptr);
        } else {
            if (j_out)
                hc_combine_norm_inject_fp16_v100_kernel<false, true><<<norm_grid, 256, 0, stream>>>(
                    o, s.z_norm, s.z_fp16, s.down_sum, s.down_abs_sum, s.stream_err, w_inj,
                    s.inj_partials);
            else
                hc_combine_norm_inject_fp16_v100_kernel<false, false>
                    <<<norm_grid, 256, 0, stream>>>(o, s.z_norm, s.z_fp16, s.down_sum,
                                                    s.down_abs_sum, s.stream_err, nullptr, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());

        if (m <= 8) {
            ensure_hc_smem_carveout();
            hc_down_hmma_small_v100_kernel<1, true>
                <<<dim3(kRank / 32, kDownSplitSmall, 1), 128, 0, stream>>>(
                    s.z_fp16, dn_codes, s.down_sum, s.down_abs_sum, nullptr, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_fused_v100_kernel<1><<<dim3(kWidth / 8, 1), 128, 0, stream>>>(
                s.down_sum, s.down_abs_sum, s.stream_err, s.z_norm, dn_codes, dn_sc, up_codes,
                up_sc, s.inj_partials, x_out, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            ensure_hc_smem_carveout();
            const unsigned tiles16 = static_cast<unsigned>(common::div_up(m, 16));
            hc_down_hmma_small_v100_kernel<2, true>
                <<<dim3(kRank / 32, kDownSplitSmall, tiles16), 128, 0, stream>>>(
                    s.z_fp16, dn_codes, s.down_sum, s.down_abs_sum, nullptr, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_fused_v100_kernel<2><<<dim3(kWidth / 8, tiles16), 128, 0, stream>>>(
                s.down_sum, s.down_abs_sum, s.stream_err, s.z_norm, dn_codes, dn_sc, up_codes,
                up_sc, s.inj_partials, x_out, j_out, m);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    if (m >= kCublasPrefillMinM && hc_cublas_can_launch(stream)) {
        launch_prefill_cublas_v100<true>(w, o, nullptr, static_cast<__nv_bfloat16*>(x.data),
                                         j ? static_cast<float*>(j->data) : nullptr, m, arena,
                                         stream);
        return;
    }

    constexpr int kMaxLegacy = kCublasPrefillMinM - 1;
    auto* x_dst              = static_cast<__nv_bfloat16*>(x.data);
    auto* j_dst              = j ? static_cast<float*>(j->data) : nullptr;
    for (int off = 0; off < m; off += kMaxLegacy) {
        const int n        = std::min(kMaxLegacy, m - off);
        auto slice_scope   = arena.scope();
        auto z             = arena.alloc(DType::BF16, {kWidth, kStreams, n});
        hc::Operands sub   = o;
        sub.input          = static_cast<const __nv_bfloat16*>(o.input) + std::int64_t(off) * kTotal;
        sub.block          = static_cast<const __nv_bfloat16*>(o.block) + std::int64_t(off) * kWidth;
        if (sub.injection)
            sub.injection  = static_cast<const float*>(o.injection) + std::int64_t(off) * kStreams;
        sub.residual       = static_cast<__nv_bfloat16*>(o.residual) + std::int64_t(off) * kTotal;
        sub.normalized     = z.data;
        sub.columns        = n;
        hc::launch_norm_combine(o.injection ? hc::Form::CombineNorm : hc::Form::AddNorm, sub, e);
        const auto legacy_mem = arena.alloc_bytes(legacy_capacity_v100(n, n), 256);
        MemoryArena local(legacy_mem);
        launch_v100_h2048_legacy(w, static_cast<const __nv_bfloat16*>(z.data),
                                 x_dst + std::int64_t(off) * kWidth,
                                 j_dst ? j_dst + std::int64_t(off) * kStreams : nullptr, n, local,
                                 stream);
    }
}

constexpr FusedImplementation kV100FusedH2048{fused_capacity_v100_h2048, fused_launch_v100_h2048};

constexpr Implementation kV100Implementations[] = {
    {kWidth, kRank, capacity_v100_h2048, launch_v100_h2048, &kV100FusedH2048},
};

} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    for (const auto& entry : kV100Implementations) {
        const int total = entry.width * hc::kStreams;
        if (down.n == entry.rank && down.k == total && up.n == total && up.k == entry.rank)
            return entry;
    }
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry");
}

} // namespace ninfer::ops::detail::hc::mix::fp8
