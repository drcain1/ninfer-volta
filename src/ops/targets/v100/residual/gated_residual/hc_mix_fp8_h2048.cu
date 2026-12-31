#include "targets/v100/residual/gated_residual/hc_common.cuh"
#include "targets/v100/residual/gated_residual/launch.h"

#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/primitives/cublas_ctx.h"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace ninfer::ops::v100::residual::hc {
namespace {

constexpr int kWidth                = 2048;
constexpr int kTotal                = kWidth * kStreams; // 8192
constexpr int kRank                 = 256;
constexpr int kPartStride           = kRank + kStreams;  // 260 (256 down + 4 inject rows)
constexpr int kFusedGemvMaxM        = 2;
constexpr int kFusedHmmaMaxM        = 16;
constexpr int kFusedHmmaBatchedMaxM = 32;   // fused HMMA for decode/spec (M <= 32)
constexpr int kCublasPrefillMinM    = 1025; // HMMA prefill beats cuBLAS for 33 <= M <= 1024
constexpr int kChunk                = 512;
constexpr int kPrefillChunk         = 4096;
constexpr int kDownSplitSmall       = 32;

__device__ __forceinline__ float v100_fast_silu(float x) {
    return __fdividef(x, 1.0F + __expf(-x));
}

__device__ __forceinline__ float v100_fast_sigmoid(float x) {
    return __fdividef(1.0F, 1.0F + __expf(-x));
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

__device__ __forceinline__ float inverse_pow2(float scale) {
    return __uint_as_float((254u - (__float_as_uint(scale) >> 23)) << 23);
}

// Check whether a nonzero down-projection conversion-error bound can perturb the BF16-rounded
// SiLU output (including crossing a BF16 rounding midpoint or the non-monotonic SiLU minimum).
__device__ __forceinline__ bool down_err_may_flip_bf16_silu(float acc, float dn_err_bound,
                                                            __nv_bfloat16 row_scale) {
    if (!isfinite(dn_err_bound) || !isfinite(acc)) { return true; }
    const unsigned sc_bits = static_cast<unsigned>(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits == 0u) { return false; }
    const float x_hat  = apply_fp8_row_scale_64(acc, row_scale);
    const float dx_raw = fabsf(apply_fp8_row_scale_64(dn_err_bound, row_scale));
    if (!isfinite(x_hat) || !isfinite(dx_raw) || dx_raw == 0.0F) { return true; }
    const float dx = __fadd_ru(__fmul_ru(dx_raw, 1.0001F), 4.0F * 1.1920929e-7F * fabsf(x_hat));
    if (!isfinite(dx)) { return true; }
    const float x_lo = __fsub_rd(x_hat, dx);
    const float x_hi = __fadd_ru(x_hat, dx);
    if (!isfinite(x_lo) || !isfinite(x_hi)) { return true; }
    const unsigned u_lo = __bfloat16_as_ushort(hc_bf16_rn(common::silu(x_lo)));
    const unsigned u_hi = __bfloat16_as_ushort(hc_bf16_rn(common::silu(x_hi)));
    if (u_lo != u_hi) { return true; }
    if (x_lo <= -1.270F && x_hi >= -1.285F && u_lo != 0xbe8fu) { return true; }
    return false;
}

// Check whether FP32 HMMA / split-K accumulation error can perturb SiLU beyond 1/4 BF16 ULP
// (or 1e-3 abs floor), catching catastrophic cancellation even when BF16->FP16 conversion is exact.
__device__ __forceinline__ bool down_acc_may_corrupt_silu(float acc, float acc_err,
                                                          __nv_bfloat16 row_scale) {
    if (__builtin_expect(!isfinite(acc) || !isfinite(acc_err), false)) { return true; }
    const unsigned sc_bits = static_cast<unsigned>(__bfloat16_as_ushort(row_scale)) & 0x7fffu;
    if (sc_bits == 0u) { return false; }
    const float x_hat  = apply_fp8_row_scale_64(acc, row_scale);
    const float dx_acc = fabsf(apply_fp8_row_scale_64(acc_err, row_scale));
    // Globally |silu'(x)| <= 1.10, so dx_acc <= 0.0009 guarantees |delta silu| < 0.001 without expf.
    if (__builtin_expect(dx_acc <= 0.0009F && isfinite(x_hat), true)) { return false; }
    if (!isfinite(x_hat) || !isfinite(dx_acc)) { return true; }
    const float y_hat = common::silu(x_hat);
    const float x_lo  = __fsub_rd(x_hat, dx_acc);
    const float x_hi  = __fadd_ru(x_hat, dx_acc);
    if (!isfinite(x_lo) || !isfinite(x_hi)) { return true; }
    float dy = fmaxf(fabsf(common::silu(x_hi) - y_hat), fabsf(common::silu(x_lo) - y_hat));
    if (x_lo <= -1.270F && x_hi >= -1.285F) { dy = fmaxf(dy, fabsf(-0.27846454F - y_hat)); }
    return dy > 0.002F * fabsf(y_hat) + 0.001F;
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

__device__ __forceinline__ double warp_xor_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), d);
        const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), d);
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
        sum = fma(static_cast<double>(a0.x), static_cast<double>(w0.x),
                  fma(static_cast<double>(a0.y), static_cast<double>(w0.y), sum));
        sum = fma(static_cast<double>(a1.x), static_cast<double>(w1.x),
                  fma(static_cast<double>(a1.y), static_cast<double>(w1.y), sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_fp8_bf16_k8(float sum, uint2 codes, const float2 (&xf)[4]) {
    half2 h0, h1, h2, h3;
    fp8_u32_to_half2x2(codes.x, h0, h1);
    fp8_u32_to_half2x2(codes.y, h2, h3);
    const float2 w0 = __half22float2(h0);
    const float2 w1 = __half22float2(h1);
    const float2 w2 = __half22float2(h2);
    const float2 w3 = __half22float2(h3);
    sum             = fmaf(xf[0].x, w0.x, fmaf(xf[0].y, w0.y, sum));
    sum             = fmaf(xf[1].x, w1.x, fmaf(xf[1].y, w1.y, sum));
    sum             = fmaf(xf[2].x, w2.x, fmaf(xf[2].y, w2.y, sum));
    sum             = fmaf(xf[3].x, w3.x, fmaf(xf[3].y, w3.y, sum));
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
        dst[j]            = __floats2half2_rn(fv.x * 64.0F, fv.y * 64.0F);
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
                err_l1 += fabsf(fv.x - hf.x * (1.0F / 64.0F)) +
                          fabsf(fv.y - hf.y * (1.0F / 64.0F));
            }
        }
    }
    return out;
}

// Compute all 4 injection dots in a single pass over z[8192, M] (supports BF16 or FP8_ROW W_inject).
template <bool InjectFp8>
__global__ __launch_bounds__(256) void hc_inject_v100_kernel(
    const __nv_bfloat16* __restrict__ z, const void* __restrict__ w_inj,
    const __nv_bfloat16* __restrict__ w_inj_scales, float* __restrict__ out_j, int count) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= count) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* zx = z + static_cast<std::int64_t>(tok) * kTotal;

    float dots[kStreams]{};
    if constexpr (InjectFp8) {
        const auto* wi_codes = static_cast<const std::uint8_t*>(w_inj);
        for (int i = tid * 16; i < kTotal; i += 256 * 16) {
            const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(zx + i));
            const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(zx + i + 8));
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wi_codes + s * kTotal + i));
                dots[s]        = dot_fp8_bf16_k16(dots[s], wv, xv0, xv1);
            }
        }
    } else {
        const auto* wi_bf16 = static_cast<const __nv_bfloat16*>(w_inj);
        for (int i = tid * 8; i < kTotal; i += 256 * 8) {
            const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(zx + i));
            const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
            const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
            const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
            const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(wi_bf16 + s * kTotal + i));
                const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                dots[s]         = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[s]));
                dots[s]         = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[s]));
                dots[s]         = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[s]));
                dots[s]         = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[s]));
            }
        }
    }
    __shared__ float sums[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float v = common::warp_reduce_sum(dots[s]);
        if (lane == 0) { sums[s][warp] = v; }
    }
    __syncthreads();
    if (tid < kStreams) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total += sums[tid][w]; }
        const float arg =
            InjectFp8 ? apply_fp8_row_scale_64(total, w_inj_scales[tid]) : (total * 0.25F);
        out_j[static_cast<std::int64_t>(tok) * kStreams + tid] = 2.0F * common::sigmoid(arg);
    }
}

// ---------- Combine-Norm + FP16 Prep + Inject (3 <= M <= 32): 4*M CTAs x 256 threads ----------
template <bool Unit, bool HasInject, bool InjectFp8>
__global__ __launch_bounds__(256, 4) void hc_combine_norm_inject_fp16_v100_kernel(
    HcCombineArgs o, __nv_bfloat16* __restrict__ z_norm_dst, half* __restrict__ z_fp16_dst,
    float* __restrict__ down_sum, float* __restrict__ down_abs_sum,
    float2* __restrict__ stream_err, const void* __restrict__ w_inj,
    float* __restrict__ inj_partials) {
    const int s            = static_cast<int>(blockIdx.x); // 0..3
    const int tok          = static_cast<int>(blockIdx.y); // 0..m-1
    const int tid          = static_cast<int>(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const std::int64_t row = static_cast<std::int64_t>(tok) * kStreams + s;
    const int elem         = tid * 8;

    if (s == 0) {
        down_sum[static_cast<std::int64_t>(tok) * kRank + tid]     = 0.0F;
        down_abs_sum[static_cast<std::int64_t>(tok) * kRank + tid] = 0.0F;
    }

    const uint4 gain_bits =
        __ldg(reinterpret_cast<const uint4*>(o.weight + s * kWidth + elem));
    // Ordinary vector load for o.input since it may alias o.residual in place.
    const uint4 h_bits =
        *reinterpret_cast<const uint4*>(o.input + row * kWidth + elem);
    const uint4 y_bits = __ldg(
        reinterpret_cast<const uint4*>(o.block + static_cast<std::int64_t>(tok) * kWidth + elem));

    // Prefetch first two injection weight vectors before the RMS reduction barrier.
    uint4 inj_w0_bf{}, inj_w1_bf{};
    uint2 inj_w0_fp8{}, inj_w1_fp8{};
    if constexpr (HasInject) {
        if constexpr (InjectFp8) {
            const auto* wi = static_cast<const std::uint8_t*>(w_inj);
            inj_w0_fp8 = __ldg(reinterpret_cast<const uint2*>(wi + 0 * kTotal + s * kWidth + elem));
            inj_w1_fp8 = __ldg(reinterpret_cast<const uint2*>(wi + 1 * kTotal + s * kWidth + elem));
        } else {
            const auto* wi = static_cast<const __nv_bfloat16*>(w_inj);
            inj_w0_bf = __ldg(reinterpret_cast<const uint4*>(wi + 0 * kTotal + s * kWidth + elem));
            inj_w1_bf = __ldg(reinterpret_cast<const uint4*>(wi + 1 * kTotal + s * kWidth + elem));
        }
    }

    const auto gain = common::load_vec<common::Bf16x8Pack>(&gain_bits);
    auto h          = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto y    = common::load_vec<common::Bf16x8Pack>(&y_bits);
    const float j   = Unit ? 1.0F : o.injection[row];

    float sum = 0.0F;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        h.pair[p]    = hc_update_pair<Unit>(h.pair[p], y.pair[p], j);
        const auto f = __bfloat1622float2(h.pair[p]);
        sum          = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
    }
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const float total = common::block_reduce_sum<256>(sum, warp_sums);
    if (tid == 0) { inv_s = rsqrtf(total * (1.0F / static_cast<float>(kWidth)) + o.epsilon); }
    __syncthreads();
    const float inv = inv_s;

    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) { norm.pair[p] = hc_normalize_pair(h.pair[p], gain.pair[p], inv); }
    const uint4 norm_u4 = common::load_vec<uint4>(&norm);

    *reinterpret_cast<uint4*>(o.residual + row * kWidth + elem) = common::load_vec<uint4>(&h);
    *reinterpret_cast<uint4*>(z_norm_dst + row * kWidth + elem) = norm_u4;

    float local_err     = 0.0F;
    unsigned local_max  = 0u;
    const uint4 fp16_u4 = bf16_u4_to_fp16_u4_err_scaled64(norm_u4, local_err, local_max);
    *reinterpret_cast<uint4*>(z_fp16_dst + row * kWidth + elem) = fp16_u4;

    local_err = common::warp_reduce_sum(local_err);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, d));
    }

    __shared__ float warp_err[8];
    __shared__ unsigned warp_max[8];
    __shared__ float warp_inj[kStreams][8];
    if (lane == 0) {
        warp_err[warp] = local_err;
        warp_max[warp] = local_max;
    }

    if constexpr (HasInject) {
        const float2 xf[4]{common::bf16x2_bits_to_float2(norm_u4.x),
                           common::bf16x2_bits_to_float2(norm_u4.y),
                           common::bf16x2_bits_to_float2(norm_u4.z),
                           common::bf16x2_bits_to_float2(norm_u4.w)};
        if constexpr (InjectFp8) {
            const auto* wi = static_cast<const std::uint8_t*>(w_inj);
            const uint2 inj_w2 =
                __ldg(reinterpret_cast<const uint2*>(wi + 2 * kTotal + s * kWidth + elem));
            const uint2 inj_w3 =
                __ldg(reinterpret_cast<const uint2*>(wi + 3 * kTotal + s * kWidth + elem));
            const uint2 inj_wv[kStreams]{inj_w0_fp8, inj_w1_fp8, inj_w2, inj_w3};
#pragma unroll
            for (int r = 0; r < kStreams; ++r) {
                const float dot = common::warp_reduce_sum(dot_fp8_bf16_k8(0.0F, inj_wv[r], xf));
                if (lane == 0) { warp_inj[r][warp] = dot; }
            }
        } else {
            const auto* wi = static_cast<const __nv_bfloat16*>(w_inj);
            const uint4 inj_w2 =
                __ldg(reinterpret_cast<const uint4*>(wi + 2 * kTotal + s * kWidth + elem));
            const uint4 inj_w3 =
                __ldg(reinterpret_cast<const uint4*>(wi + 3 * kTotal + s * kWidth + elem));
            const uint4 inj_wv[kStreams]{inj_w0_bf, inj_w1_bf, inj_w2, inj_w3};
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
                if (lane == 0) { warp_inj[r][warp] = dot; }
            }
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (tid < kStreams) {
            float acc = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) { acc += warp_inj[tid][w]; }
            inj_partials[row * kStreams + tid] = acc;
        } else if (tid == kStreams) {
            float berr    = 0.0F;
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
            float berr    = 0.0F;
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

// ---------- Down 3 <= M <= 32: Coalesced 64B Split-K Volta HMMA.884 ----------
template <int Tiles, bool PreFp16 = false>
__global__ __launch_bounds__(128, 4) void hc_down_hmma_small_v100_kernel(
    const void* __restrict__ z_ptr, const std::uint8_t* __restrict__ codes,
    float* __restrict__ partials, float* __restrict__ abs_partials_out,
    float2* __restrict__ split_err, int count) {
    constexpr int kSplitK = kDownSplitSmall; // 32 -> 256 K per block -> 256 CTAs on 80 SMs
    constexpr int kBlockK = kTotal / kSplitK; // 256
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8;          // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kBlockK / kBK;    // 2
    constexpr int kTileN  = Tiles * 8;

    const int row_block   = static_cast<int>(blockIdx.x); // 0..7 (32 rows each)
    const int k_split     = static_cast<int>(blockIdx.y); // 0..31
    const int tok0        = static_cast<int>(blockIdx.z) * kTileN;
    const int local_count = min(kTileN, count - tok0);
    if (local_count <= 0) { return; }
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31
    const int load_col = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    union alignas(16) {
        half w_s[32 * kStride];   // 8,704 B
        float sm[4][kTileN * 32]; // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float2 s_err[4][kTileN];

    const int g_load_row    = row_block * 32 + load_row;
    const int k_block0      = k_split * kBlockK;
    const auto* w_row       = codes + static_cast<std::int64_t>(g_load_row) * kTotal + k_block0;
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
                uint4 av{};
                if (tok < local_count) {
                    const uint4 raw = __ldg(
                        x_u4 + static_cast<std::int64_t>(tok0 + tok) * (kTotal / 8) + x_vec0 + s);
                    if constexpr (PreFp16) {
                        av = raw;
                    } else {
                        av = bf16_u4_to_fp16_u4_err_scaled64(raw, tok_err[t], tok_max[t]);
                    }
                }
                v100::volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                v100::volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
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
            if (row_block == 0 && qp == 0) {
                s_err[warp][t * 8 + r] =
                    make_float2(tok_err[t], __uint_as_float(tok_max[t] << 16));
            }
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
        const int tok  = e >> 5;
        const int rr   = e & 31;
        const int pe   = tok * 32 + hc_pcol(tok, rr);
        const float p0 = smem.sm[0][pe], p1 = smem.sm[1][pe], p2 = smem.sm[2][pe],
                    p3 = smem.sm[3][pe];
        const float v  = (p0 + p1 + p2 + p3) * (1.0F / 64.0F);
        if constexpr (PreFp16) {
            const float va = (fabsf(p0) + fabsf(p1) + fabsf(p2) + fabsf(p3)) * (1.0F / 64.0F);
            const std::int64_t idx =
                static_cast<std::int64_t>(tok0 + tok) * kRank + row_block * 32 + rr;
            atomicAdd(partials + idx, v);
            atomicAdd(abs_partials_out + idx, va);
        } else {
            partials[(static_cast<std::int64_t>(k_split) * count + tok0 + tok) * kRank +
                     row_block * 32 + rr] = v;
        }
    }
}

__global__ __launch_bounds__(256) void hc_down_reduce_v100_kernel(
    const float* __restrict__ partials, const float2* __restrict__ err_buf,
    const __nv_bfloat16* __restrict__ z_bf16, float* __restrict__ scales_out,
    std::uint8_t* __restrict__ fb_out, float* __restrict__ u_err_l1_out,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_u, half* __restrict__ out_u_fp16, int count, int splits) {
    const int tok = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(threadIdx.x); // 0..255
    if (tok >= count) { return; }

    float z_err_l1  = 0.0F;
    float z_max     = 0.0F;
    float acc       = 0.0F;
    float abs_parts = 0.0F;
    for (int s = 0; s < splits; ++s) {
        const float2 eb = err_buf[s * count + tok];
        z_err_l1 += eb.x;
        z_max = fmaxf(z_max, eb.y);
        const float ps = partials[(static_cast<std::int64_t>(s) * count + tok) * kRank + row];
        acc += ps;
        abs_parts += fabsf(ps);
    }
    const __nv_bfloat16 dn_sc = scales[row];
    const float z_err_bound   = 3.5F * z_err_l1;
    const float split_depth =
        (splits == kDownSplitSmall) ? 96.0F : static_cast<float>(kTotal / (4 * splits) + splits);
    const float acc_err_bound =
        (6.0e-8F * split_depth) * abs_parts + (512.0F * 1.75F * 6.0e-8F) * z_max;
    const bool need_fb =
        !isfinite(acc) ||
        ((z_err_bound > 0.0F) && down_err_may_flip_bf16_silu(acc, z_err_bound, dn_sc)) ||
        down_acc_may_corrupt_silu(acc, acc_err_bound, dn_sc);
    const int lane   = row & 31;
    unsigned fb_mask = __ballot_sync(0xffffffffu, need_fb);
    double fb_acc    = 0.0;
    if (__builtin_expect(fb_mask != 0u, false)) {
        const auto* zx = z_bf16 + static_cast<std::int64_t>(tok) * kTotal;
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row = (row & ~31) + fb_lane;
            const auto* wr   = codes + static_cast<std::int64_t>(fb_row) * kTotal;
            double sum       = 0.0;
            for (int k = lane * 16; k < kTotal; k += 32 * 16) {
                const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                sum            = dot_fp8_bf16_k16_f64(sum, w, a0, a1);
            }
            sum = warp_xor_sum_f64(sum);
            if (lane == fb_lane) { fb_acc = sum; }
        }
    }
    const float scaled_down =
        need_fb ? static_cast<float>((fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc)))
                : apply_fp8_row_scale_64(acc, dn_sc);
    const __nv_bfloat16 u_bf               = hc_bf16_rn(common::silu(scaled_down));
    out_u[static_cast<std::int64_t>(tok) * kRank + row] = u_bf;

    const unsigned u_bits = static_cast<unsigned>(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    }
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) { wmax[row >> 5] = largest; }
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) { bmax = max(bmax, wmax[w]); }

    float u_scale        = 1.0F;
    float u_inv          = 1.0F;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = static_cast<int>(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (static_cast<unsigned>(min_exp) << 7);
        }
    }

    float u_el1 = 0.0F;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[static_cast<std::int64_t>(tok) * kRank + row] = __float2half_rn(0.0F);
    } else {
        const float uf                                           = __bfloat162float(u_bf);
        const half uh                                            = __float2half_rn(uf * u_scale);
        out_u_fp16[static_cast<std::int64_t>(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) { u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d); }
    if ((row & 31) == 0) { s_ul1[row >> 5] = u_el1; }
    __syncthreads();
    float total_u_l1 = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) { total_u_l1 += s_ul1[w]; }

    if (row == 0) {
        scales_out[tok]   = u_scale;
        fb_out[tok]       = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0F : total_u_l1;
    }
}

// ---------- Down M > 16: 2D SMEM-Staged Volta HMMA.884 (BM=64, BN=64, BK=64) ----------
__global__ __launch_bounds__(256, 2) void hc_down_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ z_bf16, const std::uint8_t* __restrict__ codes,
    float* __restrict__ partials, float2* __restrict__ split_err, int count, int num_splits) {
    constexpr int kBM         = 64;
    constexpr int kBN         = 64;
    constexpr int kBK         = 64;
    constexpr int kStride     = kBK + 8;       // 72 halves (16B aligned)
    constexpr int kTotalTiles = kTotal / kBK;  // 128

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 9,216 B
            half x_s[kBN * kStride]; // 9,216 B
        } stage;
        float out_s[kBN * kBM]; // 16,384 B
    } __shared__ smem;

    const int row0   = static_cast<int>(blockIdx.x) * kBM; // 0..192
    const int tok0   = static_cast<int>(blockIdx.y) * kBN;
    const int split  = static_cast<int>(blockIdx.z);
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) { return; }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;  // 2 row warps (32 rows each)
    const int warp_n = warp >> 1; // 4 token warps (16 tokens each)

    const int w_r   = tid >> 2; // 0..63
    const int w_c16 = tid & 3;  // 0..3 (16 FP8 bytes each -> 64 elements/row)
    const int x_t0  = tid >> 3; // 0..31
    const int x_k8  = tid & 7;  // 0..7 (8 BF16s each -> 64 elements/tok)
    const int x_t1  = (tid + 256) >> 3; // 32..63

    const int tiles_per_split = kTotalTiles / num_splits;
    const int kt_begin        = split * tiles_per_split;
    const int kt_end          = kt_begin + tiles_per_split;

    const auto* w_row_ptr = codes + static_cast<std::int64_t>(row0 + w_r) * kTotal;
    const auto* x_b8      = reinterpret_cast<const uint4*>(z_bf16);
    const auto* x_ptr0 =
        x_t0 < live_n ? (x_b8 + static_cast<std::int64_t>(tok0 + x_t0) * (kTotal / 8)) : nullptr;
    const auto* x_ptr1 =
        x_t1 < live_n ? (x_b8 + static_cast<std::int64_t>(tok0 + x_t1) * (kTotal / 8)) : nullptr;

    uint4 rw  = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + kt_begin * kBK + w_c16 * 16));
    uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + kt_begin * 8 + x_k8) : uint4{};
    uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + kt_begin * 8 + x_k8) : uint4{};

    const int phys_w_r = hc_w_row(w_r);
    const int phys_wr  = hc_w_row(warp_m * 32 + qp * 8 + r);

    float err0 = 0.0F, err1 = 0.0F;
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
            const uint4 b =
                *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr * kStride + k8);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int xr  = warp_n * 16 + ni * 8 + r;
                const uint4 a = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                v100::volta_qpn_mma(c[ni], a.x, a.y, b.x, b.y);
                v100::volta_qpn_mma(c[ni], a.z, a.w, b.z, b.w);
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
            if (x_t0 < live_n) {
                split_err[split * count + tok0 + x_t0] =
                    make_float2(err0, __uint_as_float(max0 << 16));
            }
            if (x_t1 < live_n) {
                split_err[split * count + tok0 + x_t1] =
                    make_float2(err1, __uint_as_float(max1 << 16));
            }
        }
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
            const int local_r                   = warp_m * 32 + qp * 8 + col_idx;
            smem.out_s[local_t * kBM + local_r] = c[ni][i] * (1.0F / 64.0F);
        }
    }
    __syncthreads();

    for (int e = tid; e < live_n * kBM; e += 256) {
        const int col   = e >> 6;
        const int rr    = e & 63;
        const int g_row = row0 + rr;
        const int g_tok = tok0 + col;
        partials[(static_cast<std::int64_t>(split) * count + g_tok) * kRank + g_row] =
            smem.out_s[e];
    }
}

// ---------- Up + Mix 3 <= M <= 16: Coalesced 64B Native Volta HMMA.884 ----------
template <int Tiles>
__global__ __launch_bounds__(128, 4) void hc_up_hmma_small_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8;     // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 2

    __shared__ uint4 u_s[kTileN][kRank / 8]; // 4KB (Tiles=1) or 8KB (Tiles=2)
    union alignas(16) {
        half w_s[32 * kStride];   // 8,704 B
        float sm[4][kTileN * 32]; // 4,096 B or 8,192 B
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_err[kTileN];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0    = static_cast<int>(blockIdx.x) * 8;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31: stream = load_row >> 3, feat = load_row & 7
    const int load_col = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    if (tid < kTileN) {
        if (tid < count) {
            s_inv[tid]   = inverse_pow2(u_scale[tid]);
            s_u_err[tid] = 3.5F * u_err_l1[tid];
            s_fb[tid]    = u_fb[tid];
        } else {
            s_inv[tid]   = 0.0F;
            s_u_err[tid] = 0.0F;
            s_fb[tid]    = 0u;
        }
    }
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    for (int i = tid; i < kTileN * (kRank / 8); i += 128) {
        const int t = i / (kRank / 8);
        const int k = i % (kRank / 8);
        u_s[t][hc_u_col(t, k)] =
            t < count ? __ldg(u_h2 + static_cast<std::int64_t>(t) * (kRank / 8) + k) : uint4{};
    }

    const int g_load_row    = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row       = codes + static_cast<std::int64_t>(g_load_row) * kRank;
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
                v100::volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                v100::volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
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
        const float u_err_256 = s_u_err[tok] * 256.0F;
        float sum             = 0.0F;
        float u_out_err       = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0F;
            if (__builtin_expect(tok_fb, false)) {
                const auto* ub   = u_bf16 + static_cast<std::int64_t>(tok) * kRank;
                const auto* wr_p = codes + static_cast<std::int64_t>(w_r) * kRank;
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
            const float zv = __bfloat162float(z[static_cast<std::int64_t>(tok) * kTotal + w_r]);
            sum            = fmaf(common::sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0F, false)) {
                u_out_err += 0.25F * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0F &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5F * fabsf(sum)),
                             false)) {
            sum = 0.0F;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* ub   = u_bf16 + static_cast<std::int64_t>(tok) * kRank;
                const auto* wr_p = codes + static_cast<std::int64_t>(w_r) * kRank;
                float dot        = 0.0F;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot            = apply_fp8_row_scale_256(dot, scales[w_r]);
                const float zv = __bfloat162float(z[static_cast<std::int64_t>(tok) * kTotal + w_r]);
                sum            = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[static_cast<std::int64_t>(tok) * kWidth + d] = hc_bf16_rn(sum * 0.25F);
    }
}

// ---------- Up + Mix M > 16: Double-Buffered 2D SMEM Volta HMMA.884 (BM=128, BN=64, BK=32) ----------
__global__ __launch_bounds__(256, 2) void hc_up_prefill_v100_kernel(
    const __nv_bfloat16* __restrict__ u_bf16, const half* __restrict__ u_fp16,
    const float* __restrict__ u_scale, const std::uint8_t* __restrict__ u_fb,
    const float* __restrict__ u_err_l1, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_x, int count) {
    constexpr int kF      = 32; // 32 output features per CTA x 4 streams = 128 rows
    constexpr int kBM     = kF * kStreams;
    constexpr int kBN     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;     // 40 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles  = kRank / kBK; // 8

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 20,480 B
            half x_s[2][kBN * kStride]; // 10,240 B
        } stage;                        // 30,720 B <= 32 KiB
        float out_s[kBN * kBM];         // 32,768 B
    } __shared__ smem;
    __shared__ float s_inv_scale[kBN];
    __shared__ float s_u_err[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int feat0  = static_cast<int>(blockIdx.x) * kF;
    const int tok0   = static_cast<int>(blockIdx.y) * kBN;
    const int live_n = min(kBN, count - tok0);
    if (live_n <= 0) { return; }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    if (tid < kBN) {
        if (tid < live_n) {
            s_inv_scale[tid] = inverse_pow2(u_scale[tok0 + tid]);
            s_u_err[tid]     = 3.5F * u_err_l1[tok0 + tid];
            s_fb[tid]        = u_fb[tok0 + tid];
        } else {
            s_inv_scale[tid] = 0.0F;
            s_u_err[tid]     = 0.0F;
            s_fb[tid]        = 0u;
        }
    }

    const int w_r   = tid >> 1; // 0..127
    const int w_c16 = tid & 1;  // 0..1
    const int gw    = (w_r / kF) * kWidth + feat0 + (w_r % kF);
    const auto* wp  = codes + static_cast<std::int64_t>(gw) * kRank;

    const int x_t    = tid >> 2; // 0..63
    const int x_k8   = tid & 3;  // 0..3
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    const auto* xp =
        x_t < live_n ? (u_h2 + static_cast<std::int64_t>(tok0 + x_t) * (kRank / 8)) : nullptr;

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
                    v100::volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                    v100::volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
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

    for (int e = tid; e < live_n * kF; e += 256) {
        const int col         = e >> 5;
        const int ff          = e & 31;
        const int d           = feat0 + ff;
        const int g_tok       = tok0 + col;
        const bool tok_fb     = s_fb[col] != 0u;
        const float u_err_256 = s_u_err[col] * 256.0F;
        float sum             = 0.0F;
        float u_out_err       = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0F;
            if (__builtin_expect(tok_fb, false)) {
                const auto* ub = u_bf16 + static_cast<std::int64_t>(g_tok) * kRank;
                const auto* wr = codes + static_cast<std::int64_t>(w_r) * kRank;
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
            const float zv = __bfloat162float(z[static_cast<std::int64_t>(g_tok) * kTotal + w_r]);
            sum            = fmaf(v100_fast_sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0F, false)) {
                u_out_err += 0.25F * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0F &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5F * fabsf(sum)),
                             false)) {
            sum = 0.0F;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r  = s * kWidth + d;
                const auto* ub = u_bf16 + static_cast<std::int64_t>(g_tok) * kRank;
                const auto* wr = codes + static_cast<std::int64_t>(w_r) * kRank;
                float dot      = 0.0F;
                for (int k = 0; k < kRank; k += 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(ub + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(ub + k + 8));
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, scales[w_r]);
                const float zv =
                    __bfloat162float(z[static_cast<std::int64_t>(g_tok) * kTotal + w_r]);
                sum = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[static_cast<std::int64_t>(g_tok) * kWidth + d] = hc_bf16_rn(sum * 0.25F);
    }
}

// ---------- Fused Prefill Up + Collapse (M >= 1025): 8-Warp 128x64x32 HMMA (2 CTAs/SM) ----------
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
    constexpr int kF      = 32;
    constexpr int kBM     = kF * kStreams;
    constexpr int kBN     = 64;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;     // 40 halves
    constexpr int kTiles  = kRank / kBK; // 8

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 20,480 B
            half x_s[2][kBN * kStride]; // 10,240 B
        } stage;
        float out_s[kBN * kBM];         // 32,768 B
    } __shared__ smem;
    __shared__ float s_u_inv[kBN];
    __shared__ float s_z_inv[kBN];
    __shared__ float s_u_err[kBN];
    __shared__ float s_z_err[kBN];
    __shared__ std::uint8_t s_u_fb[kBN];
    __shared__ std::uint8_t s_z_fb[kBN];

    const int feat0  = static_cast<int>(blockIdx.x) * kF;
    const int tok0   = static_cast<int>(blockIdx.y) * kBN;
    const int live_n = min(kBN, n - tok0);
    if (live_n <= 0) { return; }

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    if (tid < kBN) {
        if (tid < live_n) {
            const int tk = tok0 + tid;
            s_u_inv[tid] = u_inv[tk];
            s_z_inv[tid] = z_inv[tk];
            s_u_err[tid] = 3.5F * u_err_l1[tk];
            s_z_err[tid] = 4.0F * z_err_max[tk];
            s_u_fb[tid]  = u_fb[tk];
            s_z_fb[tid]  = z_fb[tk];
        } else {
            s_u_inv[tid] = 0.0F;
            s_z_inv[tid] = 0.0F;
            s_u_err[tid] = 0.0F;
            s_z_err[tid] = 0.0F;
            s_u_fb[tid]  = 0u;
            s_z_fb[tid]  = 0u;
        }
    }

    const int w_r   = tid >> 1; // 0..127
    const int w_c16 = tid & 1;  // 0..1
    const int gw    = (w_r / kF) * kWidth + feat0 + (w_r % kF);
    const auto* wp  = up_codes + static_cast<std::int64_t>(gw) * kRank + w_c16 * 16;

    const int x_t    = tid >> 2; // 0..63
    const int x_k8   = tid & 3;  // 0..3
    const auto* u_h2 = reinterpret_cast<const uint4*>(u_fp16);
    const auto* xp   = x_t < live_n
                           ? (u_h2 + static_cast<std::int64_t>(tok0 + x_t) * (kRank / 8) + x_k8)
                           : nullptr;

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
                    v100::volta_qpn_mma(c[mi][n_i], av[ci][n_i].x, av[ci][n_i].y, bv[ci][mi].x,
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
                    v100::volta_qpn_mma(c[mi][n_i], av[ci][n_i].z, av[ci][n_i].w, bv[ci][mi].z,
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

    if (tid < live_n * 4) {
        const int lcol         = tid >> 2;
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
            float sum   = 0.0F;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r = s * kWidth + d;
                float dot     = 0.0F;
                if (exact_u) {
                    const auto* ub = u_bf16 + static_cast<std::int64_t>(tok) * kRank;
                    const auto* wr = up_codes + static_cast<std::int64_t>(w_r) * kRank;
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
                        const std::int64_t row = static_cast<std::int64_t>(g_tok) * kStreams + s;
                        const float hv         = __bfloat162float(residual[row * kWidth + d]);
                        const float gw         = __bfloat162float(norm_weight[w_r]);
                        const float inv        = stream_inv[static_cast<std::int64_t>(tok) * kStreams + s];
                        zv = __bfloat162float(hc_bf16_rn(hv * inv * (1.0F + gw)));
                    } else {
                        zv = __bfloat162float(z_bf16[static_cast<std::int64_t>(g_tok) * kTotal + w_r]);
                    }
                } else {
                    zv = __half2float(z_fp16[static_cast<std::int64_t>(tok) * kTotal + w_r]) * zmul;
                }
                sum = fmaf(common::sigmoid(dot), zv, sum);
            }
            return sum;
        };

        if (__builtin_expect(!fb_u && !fb_z, true)) {
            float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
            float s4 = 0.0F, s5 = 0.0F, s6 = 0.0F, s7 = 0.0F;
            const auto accum_stream = [&](int s) {
                const uint4 sc_u4 =
                    __ldg(reinterpret_cast<const uint4*>(up_scales + s * kWidth + f));
                const float* op = smem.out_s + lcol * kBM + s * kF + f8;
                const float4 u0 = *reinterpret_cast<const float4*>(op);
                const float4 u1 = *reinterpret_cast<const float4*>(op + 4);
                const uint4 zr  = __ldg(reinterpret_cast<const uint4*>(
                    z_fp16 + static_cast<std::int64_t>(tok) * kTotal + s * kWidth + f));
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

            if (__builtin_expect(u_err_base > 0.0F || z_err_tol > 0.0F, false)) {
                const float u_err_256 = u_err_base * 256.0F;
                const auto maybe_fix  = [&](int j, float& sv) {
                    float total_err = z_err_tol;
                    if (u_err_base > 0.0F) {
                        const int d = f + j;
                        for (int s = 0; s < kStreams; ++s) {
                            const int w_r = s * kWidth + d;
                            const float zv =
                                __half2float(z_fp16[static_cast<std::int64_t>(tok) * kTotal + w_r]) *
                                zmul;
                            const float sf = fabsf(__bfloat162float(up_scales[w_r]));
                            total_err += 0.25F * fabsf(zv) * (u_err_256 * sf);
                        }
                    }
                    if (!isfinite(total_err) || total_err > 1e-5F * fabsf(sv)) {
                        sv = recompute_feature(f8 + j, u_err_base > 0.0F, z_err_tol > 0.0F);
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
            h2[0]    = hc_bf16x2_rn(s0 * 0.25F, s1 * 0.25F);
            h2[1]    = hc_bf16x2_rn(s2 * 0.25F, s3 * 0.25F);
            h2[2]    = hc_bf16x2_rn(s4 * 0.25F, s5 * 0.25F);
            h2[3]    = hc_bf16x2_rn(s6 * 0.25F, s7 * 0.25F);
            *reinterpret_cast<uint4*>(out_x + static_cast<std::int64_t>(g_tok) * kWidth + f) =
                packed;
        } else {
            for (int j = 0; j < 8; ++j) {
                const float sum = recompute_feature(f8 + j, fb_u || u_err_base > 0.0F,
                                                    fb_z || z_err_tol > 0.0F);
                out_x[static_cast<std::int64_t>(g_tok) * kWidth + f + j] =
                    hc_bf16_rn(sum * 0.25F);
            }
        }
    }
}

// ---------- Fused Small-M (M <= 2) 2-Kernel HC Path ----------
template <int MaxTok, bool Combine, bool Unit, bool HasInject, bool InjectFp8>
__global__ __launch_bounds__(256, 4) void hc_fused_combine_down_v100_kernel(
    HcCombineArgs o, const __nv_bfloat16* __restrict__ z_in,
    __nv_bfloat16* __restrict__ residual_dst, __nv_bfloat16* __restrict__ z_norm_dst,
    const std::uint8_t* __restrict__ dn_codes, const void* __restrict__ w_inj,
    float* __restrict__ partials, int total_m) {
    static_assert(MaxTok >= 1 && MaxTok <= 2);
    constexpr int kRowsPerCta = 8;

    const int row_block   = static_cast<int>(blockIdx.x); // 0..31 down, 32 inject
    const int s           = static_cast<int>(blockIdx.y); // 0..3 stream
    const int tok0        = static_cast<int>(blockIdx.z) * MaxTok;
    const int local_count = min(MaxTok, total_m - tok0);
    if (local_count <= 0) { return; }

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Issue first 2 coalesced uint4 (16B) weight loads immediately so HBM2 fetch overlaps RMSNorm.
    const bool is_down = !HasInject || (row_block < kRank / kRowsPerCta);
    const int row      = row_block * kRowsPerCta + warp;
    const std::uint8_t* w_row =
        is_down ? (dn_codes + static_cast<std::int64_t>(row) * kTotal + s * kWidth) : nullptr;
    uint4 cw0{}, cw1{};
    if (is_down) {
        cw0 = __ldcs(reinterpret_cast<const uint4*>(w_row + lane * 16));
        cw1 = __ldcs(reinterpret_cast<const uint4*>(w_row + 512 + lane * 16));
    }

    __shared__ __align__(16) __nv_bfloat16 z_s[MaxTok][kWidth]; // 4 KiB / 8 KiB
    __shared__ float warp_sums[MaxTok][8];

    if constexpr (Combine) {
        const auto* wt_base  = o.weight + s * kWidth;
        const auto* in_base  = o.input;
        const auto* blk_base = o.block;
        const int elem       = tid * 8;

        for (int t = 0; t < local_count; ++t) {
            const int g_tok        = tok0 + t;
            const std::int64_t r_i = static_cast<std::int64_t>(g_tok) * kStreams + s;
            const uint4 h_bits =
                __ldg(reinterpret_cast<const uint4*>(in_base + r_i * kWidth + elem));
            const uint4 y_bits = __ldg(reinterpret_cast<const uint4*>(
                blk_base + static_cast<std::int64_t>(g_tok) * kWidth + elem));
            auto h        = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const auto y  = common::load_vec<common::Bf16x8Pack>(&y_bits);
            const float j = Unit ? 1.0F : o.injection[r_i];
            float sum     = 0.0F;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc_update_pair<Unit>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sum          = fmaf(f.x, f.x, fmaf(f.y, f.y, sum));
            }
            const float wsum = common::warp_reduce_sum(sum);
            if (lane == 0) { warp_sums[t][warp] = wsum; }
            __syncthreads();
            const float total =
                ((warp_sums[t][0] + warp_sums[t][1]) + (warp_sums[t][2] + warp_sums[t][3])) +
                ((warp_sums[t][4] + warp_sums[t][5]) + (warp_sums[t][6] + warp_sums[t][7]));
            const float inv =
                rsqrtf(total * (1.0F / static_cast<float>(kWidth)) + o.epsilon);
            const uint4 gain_bits = __ldg(reinterpret_cast<const uint4*>(wt_base + elem));
            const auto gain       = common::load_vec<common::Bf16x8Pack>(&gain_bits);
            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                norm.pair[p] = hc_normalize_pair(h.pair[p], gain.pair[p], inv);
            }
            const uint4 norm_u4                      = common::load_vec<uint4>(&norm);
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
            const std::int64_t r_i = static_cast<std::int64_t>(tok0 + t) * kStreams + s;
            *reinterpret_cast<uint4*>(&z_s[t][tid * 8]) =
                __ldg(reinterpret_cast<const uint4*>(z_in + r_i * kWidth + tid * 8));
        }
        __syncthreads();
    }

    if constexpr (HasInject) {
        if (!is_down) {
            if (warp >= kStreams) { return; }
            float acc[MaxTok]{};
            if constexpr (InjectFp8) {
                const auto* wi_row = static_cast<const std::uint8_t*>(w_inj) +
                                     static_cast<std::int64_t>(warp) * kTotal + s * kWidth;
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int k   = (it * 32 + lane) * 16;
                    const uint4 w = __ldcs(reinterpret_cast<const uint4*>(wi_row + k));
#pragma unroll
                    for (int t = 0; t < MaxTok; ++t) {
                        if (t < local_count) {
                            const uint4 zv0 = *reinterpret_cast<const uint4*>(&z_s[t][k]);
                            const uint4 zv1 = *reinterpret_cast<const uint4*>(&z_s[t][k + 8]);
                            acc[t]          = dot_fp8_bf16_k16(acc[t], w, zv0, zv1);
                        }
                    }
                }
            } else {
                const auto* wi_row = static_cast<const __nv_bfloat16*>(w_inj) +
                                     static_cast<std::int64_t>(warp) * kTotal + s * kWidth;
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
            }
#pragma unroll
            for (int t = 0; t < MaxTok; ++t) {
                if (t < local_count) {
                    const float total = common::warp_reduce_sum(acc[t]);
                    if (lane == 0) {
                        partials[(static_cast<std::int64_t>(tok0 + t) * kStreams + s) *
                                     kPartStride +
                                 kRank + warp] = total;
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
                partials[(static_cast<std::int64_t>(tok0 + t) * kStreams + s) * kPartStride + row] =
                    total;
            }
        }
    }
}

// Kernel 2 (M <= 2): Fused reduce + inject_reduce + prefetched 4-stream up GEMV + optional staged commit.
template <int Tokens>
__global__ __launch_bounds__(128, 8) void hc_fused_reduce_up_gemv_v100_kernel(
    const float* __restrict__ partials, const __nv_bfloat16* __restrict__ dn_scales,
    const __nv_bfloat16* __restrict__ z, const std::uint8_t* __restrict__ up_codes,
    const __nv_bfloat16* __restrict__ up_scales, const __nv_bfloat16* __restrict__ inj_scales,
    __nv_bfloat16* __restrict__ out_x, float* __restrict__ j_out,
    const __nv_bfloat16* __restrict__ staged, __nv_bfloat16* __restrict__ residual_out) {
    static_assert(Tokens == 1 || Tokens == 2);
    __shared__ __align__(16) __nv_bfloat16 u_bf[Tokens][kRank]; // 512 B or 1,024 B
    const int tid     = static_cast<int>(threadIdx.x);
    const int feat0   = static_cast<int>(blockIdx.x) * 8;
    const int feat_in = tid >> 4; // 0..7
    const int sub     = tid & 15; // 0..15
    const int feat    = feat0 + feat_in;
    const int k       = sub * 16;

    const uint4 w0 = __ldcs(
        reinterpret_cast<const uint4*>(up_codes + static_cast<std::int64_t>(0 * kWidth + feat) * kRank + k));
    const uint4 w1 = __ldcs(
        reinterpret_cast<const uint4*>(up_codes + static_cast<std::int64_t>(1 * kWidth + feat) * kRank + k));
    const uint4 w2 = __ldcs(
        reinterpret_cast<const uint4*>(up_codes + static_cast<std::int64_t>(2 * kWidth + feat) * kRank + k));
    const uint4 w3 = __ldcs(
        reinterpret_cast<const uint4*>(up_codes + static_cast<std::int64_t>(3 * kWidth + feat) * kRank + k));

    const __nv_bfloat16 sc0_bf = __ldg(dn_scales + tid);
    const __nv_bfloat16 sc1_bf = __ldg(dn_scales + tid + 128);
    {
        const float s0 = (partials[0 * kPartStride + tid] + partials[1 * kPartStride + tid]) +
                         (partials[2 * kPartStride + tid] + partials[3 * kPartStride + tid]);
        const float s1 =
            (partials[0 * kPartStride + tid + 128] + partials[1 * kPartStride + tid + 128]) +
            (partials[2 * kPartStride + tid + 128] + partials[3 * kPartStride + tid + 128]);
        u_bf[0][tid]       = hc_bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s0, sc0_bf)));
        u_bf[0][tid + 128] = hc_bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s1, sc1_bf)));
    }
    if constexpr (Tokens > 1) {
        const auto* p1 = partials + 4 * kPartStride;
        const float s0 = (p1[0 * kPartStride + tid] + p1[1 * kPartStride + tid]) +
                         (p1[2 * kPartStride + tid] + p1[3 * kPartStride + tid]);
        const float s1 = (p1[0 * kPartStride + tid + 128] + p1[1 * kPartStride + tid + 128]) +
                         (p1[2 * kPartStride + tid + 128] + p1[3 * kPartStride + tid + 128]);
        u_bf[1][tid]       = hc_bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s0, sc0_bf)));
        u_bf[1][tid + 128] = hc_bf16_rn(v100_fast_silu(apply_fp8_row_scale_64(s1, sc1_bf)));
    }
    if (blockIdx.x == 0 && j_out && tid < Tokens * kStreams) {
        const int t    = tid >> 2;
        const int s    = tid & 3;
        const auto* pt = partials + t * 4 * kPartStride + kRank + s;
        const float v  = (pt[0] + pt[kPartStride]) + (pt[2 * kPartStride] + pt[3 * kPartStride]);
        const float arg =
            inj_scales ? apply_fp8_row_scale_64(v, inj_scales[s]) : (v * 0.25F);
        j_out[tid] = 2.0F * v100_fast_sigmoid(arg);
    }
    __syncthreads();

    const uint4 a0 = *reinterpret_cast<const uint4*>(&u_bf[0][k]);
    const uint4 a1 = *reinterpret_cast<const uint4*>(&u_bf[0][k + 8]);
    uint4 b0{}, b1{};
    if constexpr (Tokens > 1) {
        b0 = *reinterpret_cast<const uint4*>(&u_bf[1][k]);
        b1 = *reinterpret_cast<const uint4*>(&u_bf[1][k + 8]);
    }

    float out0 = 0.0F, out1 = 0.0F;
    const uint4 ws[kStreams]{w0, w1, w2, w3};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int w_row = s * kWidth + feat;
        float d0        = dot_fp8_bf16_k16(0.0F, ws[s], a0, a1);
        float d1        = 0.0F;
        if constexpr (Tokens > 1) { d1 = dot_fp8_bf16_k16(0.0F, ws[s], b0, b1); }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off, 16);
            if constexpr (Tokens > 1) { d1 += __shfl_xor_sync(0xffffffffu, d1, off, 16); }
        }
        if (sub == 0) {
            const __nv_bfloat16 sc_bf = __ldg(up_scales + w_row);
            out0 = fmaf(v100_fast_sigmoid(apply_fp8_row_scale_256(d0, sc_bf)),
                        __bfloat162float(__ldg(z + w_row)), out0);
            if constexpr (Tokens > 1) {
                out1 = fmaf(v100_fast_sigmoid(apply_fp8_row_scale_256(d1, sc_bf)),
                            __bfloat162float(__ldg(z + kTotal + w_row)), out1);
            }
        }
    }
    if (sub == 0) {
        out_x[feat] = hc_bf16_rn(out0 * 0.25F);
        if constexpr (Tokens > 1) { out_x[kWidth + feat] = hc_bf16_rn(out1 * 0.25F); }
    }
    if (staged && tid < Tokens * kStreams) {
        const int t             = tid >> 2;
        const int s             = tid & 3;
        const std::int64_t base = (static_cast<std::int64_t>(t) * kStreams + s) * kWidth + feat0;
        *reinterpret_cast<uint4*>(residual_out + base) =
            *reinterpret_cast<const uint4*>(staged + base);
    }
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
            const float acc_err_bnd = (96.0F * 6.0e-8F) * ap + intra_bnd;
            const bool need_exact =
                force_all || !isfinite(v) ||
                (has_conv && down_err_may_flip_bf16_silu(v, dn_err_bnd, scb)) ||
                down_acc_may_corrupt_silu(v, acc_err_bnd, scb);
            if (need_exact) {
                bad_bits |= (1u << bi);
            } else {
                const __nv_bfloat16 ub =
                    hc_bf16_rn(common::silu(apply_fp8_row_scale_64(v, scb)));
                if (bi < 8) {
                    u_smem0[bi] = ub;
                } else {
                    u_smem1[bi - 8] = ub;
                }
                largest = max(largest, static_cast<unsigned>(__bfloat16_as_ushort(ub)) & 0x7fffu);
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
            const auto* wr   = dn_codes + static_cast<std::int64_t>(fb_row) * kTotal;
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
                const __nv_bfloat16 ub = hc_bf16_rn(
                    common::silu(static_cast<float>((sum * 64.0) * static_cast<double>(sc_f))));
                if (bi < 8) {
                    u_smem0[bi] = ub;
                } else {
                    u_smem1[bi - 8] = ub;
                }
                largest = max(largest, static_cast<unsigned>(__bfloat16_as_ushort(ub)) & 0x7fffu);
            }
        }
    }
    return largest;
}

// ---------- Fused Reduce + Up + Mix (3 <= M <= 16): Half-Warp Setup + HMMA.884 ----------
template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 5 : 3) void hc_up_hmma_fused_v100_kernel(
    const float* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const float2* __restrict__ stream_err, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    const float* __restrict__ inj_partials, const __nv_bfloat16* __restrict__ inj_scales,
    __nv_bfloat16* __restrict__ out_x, float* __restrict__ j_out, int count) {
    constexpr int kTileN  = Tiles * 8;
    constexpr int kBK     = 128;
    constexpr int kStride = kBK + 8;     // 136 halves
    constexpr int kTiles  = kRank / kBK; // 2

    __shared__ uint4 u_s[kTileN][kRank / 8];
    __shared__ uint4 u_bf_s[kTileN][kRank / 8];
    union alignas(16) {
        half w_s[32 * kStride];
        float sm[4][kTileN * 32];
    } __shared__ smem;
    __shared__ float s_inv[kTileN];
    __shared__ float s_u_err[kTileN];
    __shared__ std::uint8_t s_fb[kTileN];

    const int feat0       = static_cast<int>(blockIdx.x) * 8;
    const int tok0        = static_cast<int>(blockIdx.y) * kTileN;
    const int local_count = min(kTileN, count - tok0);
    if (local_count <= 0) { return; }
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2;
    const int load_col = tid & 3;

    const int g_load_row = (load_row >> 3) * kWidth + feat0 + (load_row & 7);
    const auto* w_row    = up_codes + static_cast<std::int64_t>(g_load_row) * kRank;
    uint4 cw0            = __ldcs(reinterpret_cast<const uint4*>(w_row + load_col * 16));
    uint4 cw1            = __ldcs(reinterpret_cast<const uint4*>(w_row + 64 + load_col * 16));

    const int half_id        = tid >> 4; // 0..7
    const int lane16         = tid & 15; // 0..15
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
            const auto* se         = stream_err + static_cast<std::int64_t>(g_tok) * kStreams;
            const float dn_err_bnd = 3.5F * ((se[0].x + se[1].x) + (se[2].x + se[3].x));
            const float z_max      = fmaxf(fmaxf(se[0].y, se[1].y), fmaxf(se[2].y, se[3].y));
            const float intra_bnd  = (512.0F * 1.75F * 6.0e-8F) * z_max;
            const auto* ds         = down_sum + static_cast<std::int64_t>(g_tok) * kRank;
            const auto* da         = down_abs_sum + static_cast<std::int64_t>(g_tok) * kRank;

            __align__(16) __nv_bfloat16 u_bf[16];
            unsigned largest     = 0u;
            unsigned bad_bits    = 0u;
            const bool force_all = !isfinite(dn_err_bnd);
            const bool has_conv  = (dn_err_bnd > 0.0F);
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
                    const float dx_acc =
                        ((96.0F * 6.0e-8F) * ac[j] + intra_bnd) * (64.0F * sc_abs);
                    const bool fast_ok = !has_conv && !force_all && isfinite(vc[j]) &&
                                         isfinite(x_hat) && (dx_acc <= 0.0009F);
                    if (__builtin_expect(fast_ok, true)) {
                        const __nv_bfloat16 ub = hc_bf16_rn(v100_fast_silu(x_hat));
                        u_bf[i]                = ub;
                        largest = max(largest,
                                      static_cast<unsigned>(__bfloat16_as_ushort(ub)) & 0x7fffu);
                    } else {
                        bad_bits |= (1u << i);
                        u_bf[i] = hc_bf16_rn(0.0F);
                    }
                }
            }

            const unsigned any_lane_mask = __ballot_sync(half_mask, bad_bits != 0u) & half_mask;
            if (__builtin_expect(any_lane_mask != 0u, false)) {
                const unsigned orig_bad = bad_bits;
                auto* u_smem0 = reinterpret_cast<__nv_bfloat16*>(&u_s[t][hc_u_col(t, k0)]);
                auto* u_smem1 = reinterpret_cast<__nv_bfloat16*>(&u_s[t][hc_u_col(t, k1)]);
                if (orig_bad != 0u) {
                    u_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                    u_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
                }
                largest = hc_up_hmma_down_fallback_halfwarp(
                    half_mask, lane, lane16, r0, r1, orig_bad, force_all, has_conv, dn_err_bnd,
                    intra_bnd, ds, da, z + static_cast<std::int64_t>(g_tok) * kTotal, dn_codes,
                    dn_scales, u_smem0, u_smem1, largest);
                if (orig_bad != 0u) {
                    *reinterpret_cast<uint4*>(&u_bf[0]) = u_s[t][hc_u_col(t, k0)];
                    *reinterpret_cast<uint4*>(&u_bf[8]) = u_s[t][hc_u_col(t, k1)];
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                largest = max(largest, __shfl_xor_sync(half_mask, largest, off, 16));
            }

            float u_scale        = 1.0F;
            float u_inv          = 1.0F;
            unsigned min_exact_u = 0x0080u;
            bool u_fb            = false;
            if (largest >= 0x7f80u) {
                u_fb = true;
            } else if (largest != 0u) {
                const int exp_max = static_cast<int>(largest >> 7) - 127;
                const int shift   = min(120, max(-120, 14 - exp_max));
                u_scale           = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
                u_inv             = inverse_pow2(u_scale);
                if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 ||
                    exp_max + shift < -10) {
                    u_fb = true;
                } else {
                    const int min_exp = -17 - shift + 127;
                    min_exact_u = min_exp <= 1 ? 0x0080u : (static_cast<unsigned>(min_exp) << 7);
                }
            }
            float u_el1 = 0.0F;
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
                    const unsigned b0x =
                        static_cast<unsigned>(__bfloat16_as_ushort(u_bf[2 * j])) & 0x7fffu;
                    const unsigned b0y =
                        static_cast<unsigned>(__bfloat16_as_ushort(u_bf[2 * j + 1])) & 0x7fffu;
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
                    const unsigned b1x =
                        static_cast<unsigned>(__bfloat16_as_ushort(u_bf[8 + 2 * j])) & 0x7fffu;
                    const unsigned b1y =
                        static_cast<unsigned>(__bfloat16_as_ushort(u_bf[8 + 2 * j + 1])) & 0x7fffu;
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
            for (int off = 8; off > 0; off >>= 1) {
                u_el1 += __shfl_xor_sync(half_mask, u_el1, off, 16);
            }
            if (__builtin_expect(!u_fb && u_el1 > 0.0F, false)) {
                u_bf_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                u_bf_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
            }
            if (lane16 == 0) {
                s_inv[t]   = u_inv;
                s_u_err[t] = u_fb ? 0.0F : (3.5F * u_el1);
                s_fb[t]    = u_fb ? 1u : 0u;
            }
        } else {
            if (lane16 == 0) {
                s_inv[t]   = 0.0F;
                s_u_err[t] = 0.0F;
                s_fb[t]    = 0u;
            }
            u_s[t][hc_u_col(t, k0)] = uint4{};
            u_s[t][hc_u_col(t, k1)] = uint4{};
        }
    }

    if (blockIdx.x == 0 && inj_partials && tid < local_count * kStreams) {
        const int tok   = tok0 + (tid >> 2);
        const int r_id  = tid & 3;
        const auto* pt  = inj_partials + static_cast<std::int64_t>(tok) * kStreams * kStreams + r_id;
        const float v   = pt[0] + pt[kStreams] + pt[2 * kStreams] + pt[3 * kStreams];
        const float arg = inj_scales ? apply_fp8_row_scale_64(v, inj_scales[r_id]) : (v * 0.25F);
        j_out[static_cast<std::int64_t>(tok) * kStreams + r_id] = 2.0F * v100_fast_sigmoid(arg);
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
                v100::volta_qpn_mma(c[t], av.x, av.y, bv.x, bv.y);
                v100::volta_qpn_mma(c[t], av.z, av.w, bv.z, bv.w);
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
        const float u_err_256 = s_u_err[tok] * 256.0F;
        float sum             = 0.0F;
        float u_out_err       = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0F;
            if (__builtin_expect(tok_fb, false)) {
                const auto* wr_p = up_codes + static_cast<std::int64_t>(w_r) * kRank;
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
            const float zv = __bfloat162float(z[static_cast<std::int64_t>(g_tok) * kTotal + w_r]);
            sum            = fmaf(v100_fast_sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0F, false)) {
                u_out_err +=
                    0.25F * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(up_scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0F &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5F * fabsf(sum)),
                             false)) {
            sum = 0.0F;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* wr_p = up_codes + static_cast<std::int64_t>(w_r) * kRank;
                float dot        = 0.0F;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
                const float zv =
                    __bfloat162float(z[static_cast<std::int64_t>(g_tok) * kTotal + w_r]);
                sum = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[static_cast<std::int64_t>(g_tok) * kWidth + d] = hc_bf16_rn(sum * 0.25F);
    }
}

// ---------- Fused Reduce + Up + Mix (17 <= M <= 32): 64 CTAs x 512 thr, 128x32x32 HMMA ----------
__global__ __launch_bounds__(512, 1) void hc_up_hmma_fused32_v100_kernel(
    const float* __restrict__ down_sum, const float* __restrict__ down_abs_sum,
    const float2* __restrict__ stream_err, const __nv_bfloat16* __restrict__ z,
    const std::uint8_t* __restrict__ dn_codes, const __nv_bfloat16* __restrict__ dn_scales,
    const std::uint8_t* __restrict__ up_codes, const __nv_bfloat16* __restrict__ up_scales,
    const float* __restrict__ inj_partials, const __nv_bfloat16* __restrict__ inj_scales,
    __nv_bfloat16* __restrict__ out_x, float* __restrict__ j_out, int count) {
    constexpr int kF      = 32;
    constexpr int kBM     = kF * kStreams; // 128
    constexpr int kBN     = 32;
    constexpr int kBK     = 32;
    constexpr int kStride = kBK + 8;       // 40 halves
    constexpr int kTiles  = kRank / kBK;   // 8

    __shared__ uint4 u_bf_s[kBN][kRank / 8];
    union alignas(16) {
        struct {
            uint4 u_s[kBN][kRank / 8];
            half w_s[kBM * kStride];
        } stage;
        float out_s[kBN * kBM];
    } __shared__ smem;
    __shared__ float s_inv[kBN];
    __shared__ float s_u_err[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int feat0  = static_cast<int>(blockIdx.x) * kF;
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 3;
    const int warp_n = warp >> 2;

    const int w_r  = tid >> 2;
    const int w_c8 = tid & 3;
    const int gw   = (w_r >> 5) * kWidth + feat0 + (w_r & 31);
    const auto* wp = up_codes + static_cast<std::int64_t>(gw) * kRank;
    uint2 rw0      = __ldcs(reinterpret_cast<const uint2*>(wp + w_c8 * 8));
    uint2 rw1      = __ldcs(reinterpret_cast<const uint2*>(wp + kBK + w_c8 * 8));

    const int t              = tid >> 4;
    const int lane16         = tid & 15;
    const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    const int k0             = lane16;
    const int k1             = lane16 + 16;
    const int r0             = k0 * 8;
    const int r1             = k1 * 8;

    if (t < count) {
        const uint4 sc_raw0 = __ldg(reinterpret_cast<const uint4*>(dn_scales + r0));
        const uint4 sc_raw1 = __ldg(reinterpret_cast<const uint4*>(dn_scales + r1));
        __align__(16) __nv_bfloat16 dsc_bf[16];
        *reinterpret_cast<uint4*>(&dsc_bf[0]) = sc_raw0;
        *reinterpret_cast<uint4*>(&dsc_bf[8]) = sc_raw1;

        const auto* se         = stream_err + static_cast<std::int64_t>(t) * kStreams;
        const float dn_err_bnd = 3.5F * ((se[0].x + se[1].x) + (se[2].x + se[3].x));
        const float z_max      = fmaxf(fmaxf(se[0].y, se[1].y), fmaxf(se[2].y, se[3].y));
        const float intra_bnd  = (512.0F * 1.75F * 6.0e-8F) * z_max;
        const auto* ds         = down_sum + static_cast<std::int64_t>(t) * kRank;
        const auto* da         = down_abs_sum + static_cast<std::int64_t>(t) * kRank;

        __align__(16) __nv_bfloat16 u_bf[16];
        unsigned largest     = 0u;
        unsigned bad_bits    = 0u;
        const bool force_all = !isfinite(dn_err_bnd);
        const bool has_conv  = (dn_err_bnd > 0.0F);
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
                const float dx_acc =
                    ((96.0F * 6.0e-8F) * ac[j] + intra_bnd) * (64.0F * sc_abs);
                const bool fast_ok = !has_conv && !force_all && isfinite(vc[j]) &&
                                     isfinite(x_hat) && (dx_acc <= 0.0009F);
                if (__builtin_expect(fast_ok, true)) {
                    const __nv_bfloat16 ub = hc_bf16_rn(v100_fast_silu(x_hat));
                    u_bf[i]                = ub;
                    largest = max(largest,
                                  static_cast<unsigned>(__bfloat16_as_ushort(ub)) & 0x7fffu);
                } else {
                    bad_bits |= (1u << i);
                    u_bf[i] = hc_bf16_rn(0.0F);
                }
            }
        }

        const unsigned any_lane_mask = __ballot_sync(half_mask, bad_bits != 0u) & half_mask;
        if (__builtin_expect(any_lane_mask != 0u, false)) {
            const unsigned orig_bad = bad_bits;
            auto* u_smem0 = reinterpret_cast<__nv_bfloat16*>(&smem.stage.u_s[t][hc_u_col(t, k0)]);
            auto* u_smem1 = reinterpret_cast<__nv_bfloat16*>(&smem.stage.u_s[t][hc_u_col(t, k1)]);
            if (orig_bad != 0u) {
                smem.stage.u_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
                smem.stage.u_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
            }
            largest = hc_up_hmma_down_fallback_halfwarp(
                half_mask, lane, lane16, r0, r1, orig_bad, force_all, has_conv, dn_err_bnd,
                intra_bnd, ds, da, z + static_cast<std::int64_t>(t) * kTotal, dn_codes, dn_scales,
                u_smem0, u_smem1, largest);
            if (orig_bad != 0u) {
                *reinterpret_cast<uint4*>(&u_bf[0]) = smem.stage.u_s[t][hc_u_col(t, k0)];
                *reinterpret_cast<uint4*>(&u_bf[8]) = smem.stage.u_s[t][hc_u_col(t, k1)];
            }
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            largest = max(largest, __shfl_xor_sync(half_mask, largest, off, 16));
        }

        float u_scale        = 1.0F;
        float u_inv          = 1.0F;
        unsigned min_exact_u = 0x0080u;
        bool u_fb            = false;
        if (largest >= 0x7f80u) {
            u_fb = true;
        } else if (largest != 0u) {
            const int exp_max = static_cast<int>(largest >> 7) - 127;
            const int shift   = min(120, max(-120, 14 - exp_max));
            u_scale           = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
            u_inv             = inverse_pow2(u_scale);
            if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
                u_fb = true;
            } else {
                const int min_exp = -17 - shift + 127;
                min_exact_u = min_exp <= 1 ? 0x0080u : (static_cast<unsigned>(min_exp) << 7);
            }
        }
        float u_el1 = 0.0F;
        if (u_fb) {
            u_bf_s[t][hc_u_col(t, k0)]         = *reinterpret_cast<const uint4*>(&u_bf[0]);
            u_bf_s[t][hc_u_col(t, k1)]         = *reinterpret_cast<const uint4*>(&u_bf[8]);
            smem.stage.u_s[t][hc_u_col(t, k0)] = uint4{};
            smem.stage.u_s[t][hc_u_col(t, k1)] = uint4{};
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
                const unsigned b0x =
                    static_cast<unsigned>(__bfloat16_as_ushort(u_bf[2 * j])) & 0x7fffu;
                const unsigned b0y =
                    static_cast<unsigned>(__bfloat16_as_ushort(u_bf[2 * j + 1])) & 0x7fffu;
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
                const unsigned b1x =
                    static_cast<unsigned>(__bfloat16_as_ushort(u_bf[8 + 2 * j])) & 0x7fffu;
                const unsigned b1y =
                    static_cast<unsigned>(__bfloat16_as_ushort(u_bf[8 + 2 * j + 1])) & 0x7fffu;
                if (__builtin_expect((b1x != 0u && b1x < min_exact_u) ||
                                         (b1y != 0u && b1y < min_exact_u),
                                     false)) {
                    const float2 hf = __half22float2(hv1);
                    u_el1 += fabsf(f1x - hf.x * u_inv) + fabsf(f1y - hf.y * u_inv);
                }
            }
            smem.stage.u_s[t][hc_u_col(t, k0)] = out0;
            smem.stage.u_s[t][hc_u_col(t, k1)] = out1;
        }
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            u_el1 += __shfl_xor_sync(half_mask, u_el1, off, 16);
        }
        if (__builtin_expect(!u_fb && u_el1 > 0.0F, false)) {
            u_bf_s[t][hc_u_col(t, k0)] = *reinterpret_cast<const uint4*>(&u_bf[0]);
            u_bf_s[t][hc_u_col(t, k1)] = *reinterpret_cast<const uint4*>(&u_bf[8]);
        }
        if (lane16 == 0) {
            s_inv[t]   = u_inv;
            s_u_err[t] = u_fb ? 0.0F : (3.5F * u_el1);
            s_fb[t]    = u_fb ? 1u : 0u;
        }
    } else {
        if (lane16 == 0) {
            s_inv[t]   = 0.0F;
            s_u_err[t] = 0.0F;
            s_fb[t]    = 0u;
        }
        smem.stage.u_s[t][hc_u_col(t, k0)] = uint4{};
        smem.stage.u_s[t][hc_u_col(t, k1)] = uint4{};
    }

    if (blockIdx.x == 0 && inj_partials && tid < count * kStreams) {
        const int tok   = tid >> 2;
        const int r_id  = tid & 3;
        const auto* pt  = inj_partials + static_cast<std::int64_t>(tok) * kStreams * kStreams + r_id;
        const float v   = pt[0] + pt[kStreams] + pt[2 * kStreams] + pt[3 * kStreams];
        const float arg = inj_scales ? apply_fp8_row_scale_64(v, inj_scales[r_id]) : (v * 0.25F);
        j_out[static_cast<std::int64_t>(tok) * kStreams + r_id] = 2.0F * v100_fast_sigmoid(arg);
    }

    const int phys_w_r = hc_w_row(w_r);
    const int phys_wr  = hc_w_row(warp_m * 32 + qp * 8 + r);
    auto decode_w8     = [&](half* dst, uint2 cw) {
        __align__(16) half2 h0[4];
        fp8_u32_to_half2x2(cw.x, h0[0], h0[1]);
        fp8_u32_to_half2x2(cw.y, h0[2], h0[3]);
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h0);
    };

    decode_w8(smem.stage.w_s + phys_w_r * kStride + w_c8 * 8, rw0);
    __syncthreads();

    float c[8]{};
    const int tok_w = warp_n * 8 + r;
#pragma unroll 1
    for (int kt = 0; kt < kTiles; ++kt) {
        uint2 rw_next{};
        if (kt + 2 < kTiles) {
            rw_next = __ldcs(reinterpret_cast<const uint2*>(wp + (kt + 2) * kBK + w_c8 * 8));
        }
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr * kStride + k8 * 8);
            const uint4 av = smem.stage.u_s[tok_w][hc_u_col(tok_w, kt * 4 + k8)];
            v100::volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
            v100::volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
        }
        if (kt + 1 < kTiles) {
            __syncthreads();
            decode_w8(smem.stage.w_s + phys_w_r * kStride + w_c8 * 8, rw1);
            rw1 = rw_next;
            __syncthreads();
        }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        const int local_t = warp_n * 8 + tok_idx;
        const int local_r = warp_m * 32 + qp * 8 + col_idx;
        smem.out_s[local_t * kBM + (local_r ^ (local_t & 5))] = c[i];
    }
    __syncthreads();

    for (int e = tid; e < count * kF; e += 512) {
        const int tok         = e >> 5;
        const int ff          = e & 31;
        const int d           = feat0 + ff;
        const bool tok_fb     = s_fb[tok] != 0u;
        const float u_err_256 = s_u_err[tok] * 256.0F;
        float sum             = 0.0F;
        float u_out_err       = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const int w_r = s * kWidth + d;
            float dot     = 0.0F;
            if (__builtin_expect(tok_fb, false)) {
                const auto* wr_p = up_codes + static_cast<std::int64_t>(w_r) * kRank;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
            } else {
                const float raw =
                    smem.out_s[tok * kBM + ((s * kF + ff) ^ (tok & 5))] * s_inv[tok];
                dot = apply_fp8_row_scale_256(raw, up_scales[w_r]);
            }
            const float zv = __bfloat162float(z[static_cast<std::int64_t>(tok) * kTotal + w_r]);
            sum            = fmaf(v100_fast_sigmoid(dot), zv, sum);
            if (__builtin_expect(!tok_fb && u_err_256 > 0.0F, false)) {
                u_out_err +=
                    0.25F * fabsf(zv) * (u_err_256 * fabsf(__bfloat162float(up_scales[w_r])));
            }
        }
        if (__builtin_expect(!tok_fb && u_err_256 > 0.0F &&
                                 (!isfinite(u_out_err) || u_out_err > 1e-5F * fabsf(sum)),
                             false)) {
            sum = 0.0F;
            for (int s = 0; s < kStreams; ++s) {
                const int w_r    = s * kWidth + d;
                const auto* wr_p = up_codes + static_cast<std::int64_t>(w_r) * kRank;
                float dot        = 0.0F;
                for (int kv = 0; kv < kRank / 8; kv += 2) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr_p + kv * 8));
                    const uint4 a0 = u_bf_s[tok][hc_u_col(tok, kv)];
                    const uint4 a1 = u_bf_s[tok][hc_u_col(tok, kv + 1)];
                    dot            = dot_fp8_bf16_k16(dot, w, a0, a1);
                }
                dot = apply_fp8_row_scale_256(dot, up_scales[w_r]);
                const float zv =
                    __bfloat162float(z[static_cast<std::int64_t>(tok) * kTotal + w_r]);
                sum = fmaf(common::sigmoid(dot), zv, sum);
            }
        }
        out_x[static_cast<std::int64_t>(tok) * kWidth + d] = hc_bf16_rn(sum * 0.25F);
    }
}

// ---------- Prefill M >= 1025: Decode W_down + Prep + cuBLAS + Gates + Fused Up+Collapse ----------
__global__ __launch_bounds__(256, 4) void hc_decode_fp8_weights_v100_kernel(
    const std::uint8_t* __restrict__ dn_codes, half* __restrict__ w_dn_fp16) {
    const int idx  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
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

template <bool Combine, bool Unit, bool HasInject, bool InjectFp8>
__global__ __launch_bounds__(256, 4) void hc_prefill_prep_v100_kernel(
    HcCombineArgs o, const __nv_bfloat16* __restrict__ z_bf16, const void* __restrict__ w_inj,
    const __nv_bfloat16* __restrict__ w_inj_scales, half* __restrict__ z_fp16,
    float* __restrict__ z_inv_out, std::uint8_t* __restrict__ z_fb_out,
    float* __restrict__ z_err_l1_out, float* __restrict__ z_err_max_out,
    float* __restrict__ stream_inv_out, float* __restrict__ j_out, int tok_offset) {
    const int tok   = static_cast<int>(blockIdx.x);
    const int g_tok = tok_offset + tok;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int elem  = tid * 8;

    __shared__ uint4 s_z[kStreams][256];
    __shared__ float smem[8][kStreams];
    __shared__ float s_inv[kStreams];
    __shared__ unsigned s_wmax[8];
    __shared__ float s_el1[8];
    __shared__ float s_emax[8];

    if constexpr (Combine) {
        const uint4 y_bits = __ldg(reinterpret_cast<const uint4*>(
            o.block + static_cast<std::int64_t>(g_tok) * kWidth + elem));
        const auto y       = common::load_vec<common::Bf16x8Pack>(&y_bits);
#pragma unroll 1
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t row = static_cast<std::int64_t>(g_tok) * kStreams + s;
            const uint4 h_bits     = *reinterpret_cast<const uint4*>(o.input + row * kWidth + elem);
            auto h                 = common::load_vec<common::Bf16x8Pack>(&h_bits);
            const float j          = Unit ? 1.0F : o.injection[row];
            float sq_s             = 0.0F;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                h.pair[p]    = hc_update_pair<Unit>(h.pair[p], y.pair[p], j);
                const auto f = __bfloat1622float2(h.pair[p]);
                sq_s         = fmaf(f.x, f.x, fmaf(f.y, f.y, sq_s));
            }
            const uint4 h_u4                                            = common::load_vec<uint4>(&h);
            s_z[s][tid]                                                 = h_u4;
            *reinterpret_cast<uint4*>(o.residual + row * kWidth + elem) = h_u4;
            const float v                                               = common::warp_reduce_sum(sq_s);
            if (lane == 0) { smem[warp][s] = v; }
        }
        __syncthreads();
        if (tid < kStreams) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) { total += smem[w][tid]; }
            const float inv =
                rsqrtf(total * (1.0F / static_cast<float>(kWidth)) + o.epsilon);
            s_inv[tid]                                                  = inv;
            stream_inv_out[static_cast<std::int64_t>(tok) * kStreams + tid] = inv;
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
            const uint4 gain_bits =
                __ldg(reinterpret_cast<const uint4*>(o.weight + s * kWidth + elem));
            const auto gain  = common::load_vec<common::Bf16x8Pack>(&gain_bits);
            const uint4 h_u4 = s_z[s][tid];
            const auto h     = common::load_vec<common::Bf16x8Pack>(&h_u4);
            const float inv  = s_inv[s];
            common::Bf16x8Pack norm;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                norm.pair[p] = hc_normalize_pair(h.pair[p], gain.pair[p], inv);
            }
            cur = common::load_vec<uint4>(&norm);
        } else {
            const auto* zx = z_bf16 + static_cast<std::int64_t>(g_tok) * kTotal;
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
            const float2 xf[4]{common::bf16x2_bits_to_float2(words[0]),
                               common::bf16x2_bits_to_float2(words[1]),
                               common::bf16x2_bits_to_float2(words[2]),
                               common::bf16x2_bits_to_float2(words[3])};
            if constexpr (InjectFp8) {
                const auto* wi = static_cast<const std::uint8_t*>(w_inj);
#pragma unroll
                for (int r = 0; r < kStreams; ++r) {
                    const uint2 wv =
                        __ldg(reinterpret_cast<const uint2*>(wi + r * kTotal + s * kWidth + elem));
                    dots[r] = dot_fp8_bf16_k8(dots[r], wv, xf);
                }
            } else {
                const auto* wi = static_cast<const __nv_bfloat16*>(w_inj);
#pragma unroll
                for (int r = 0; r < kStreams; ++r) {
                    const uint4 wv =
                        __ldg(reinterpret_cast<const uint4*>(wi + r * kTotal + s * kWidth + elem));
                    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                    dots[r]         = fmaf(xf[0].x, w0.x, fmaf(xf[0].y, w0.y, dots[r]));
                    dots[r]         = fmaf(xf[1].x, w1.x, fmaf(xf[1].y, w1.y, dots[r]));
                    dots[r]         = fmaf(xf[2].x, w2.x, fmaf(xf[2].y, w2.y, dots[r]));
                    dots[r]         = fmaf(xf[3].x, w3.x, fmaf(xf[3].y, w3.y, dots[r]));
                }
            }
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_max = max(local_max, __shfl_down_sync(0xffffffffu, local_max, d));
    }
    if (lane == 0) { s_wmax[warp] = local_max; }

    if constexpr (HasInject) {
#pragma unroll
        for (int r = 0; r < kStreams; ++r) {
            const float v = common::warp_reduce_sum(dots[r]);
            if (lane == 0) { smem[warp][r] = v; }
        }
    }
    __syncthreads();

    if constexpr (HasInject) {
        if (tid < kStreams) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) { total += smem[w][tid]; }
            const float arg =
                InjectFp8 ? apply_fp8_row_scale_64(total, w_inj_scales[tid]) : (total * 0.25F);
            j_out[static_cast<std::int64_t>(g_tok) * kStreams + tid] = 2.0F * common::sigmoid(arg);
        }
    }

    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) { bmax = max(bmax, s_wmax[w]); }

    float z_scale        = 1.0F;
    float z_inv          = 1.0F;
    unsigned min_exact_u = 0x0080u;
    bool z_fb            = false;
    if (bmax >= 0x7f80u) {
        z_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = static_cast<int>(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        z_scale           = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        z_inv             = inverse_pow2(z_scale);
        if (exp_max + shift > 15 || exp_max + shift < -10) {
            z_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (static_cast<unsigned>(min_exp) << 7);
        }
    }

    float err_l1         = 0.0F;
    float err_max        = 0.0F;
    auto* z_dst          = z_fp16 + static_cast<std::int64_t>(tok) * kTotal;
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
        float total_l1  = 0.0F;
        float total_max = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_l1 += s_el1[w];
            total_max = fmaxf(total_max, s_emax[w]);
        }
        z_inv_out[tok]     = z_fb ? 0.0F : z_inv;
        z_fb_out[tok]      = z_fb ? 1u : 0u;
        z_err_l1_out[tok]  = z_fb ? 0.0F : total_l1;
        z_err_max_out[tok] = z_fb ? 0.0F : total_max;
    }
}

__device__ __forceinline__ uint4 reconstruct_z_norm_u4(const __nv_bfloat16* residual,
                                                       const __nv_bfloat16* norm_weight,
                                                       float inv, int g_tok, int s, int elem) {
    const std::int64_t row = static_cast<std::int64_t>(g_tok) * kStreams + s;
    const uint4 h_bits =
        __ldg(reinterpret_cast<const uint4*>(residual + row * kWidth + elem));
    const uint4 g_bits =
        __ldg(reinterpret_cast<const uint4*>(norm_weight + s * kWidth + elem));
    const auto h = common::load_vec<common::Bf16x8Pack>(&h_bits);
    const auto g = common::load_vec<common::Bf16x8Pack>(&g_bits);
    common::Bf16x8Pack norm;
#pragma unroll
    for (int p = 0; p < 4; ++p) { norm.pair[p] = hc_normalize_pair(h.pair[p], g.pair[p], inv); }
    return common::load_vec<uint4>(&norm);
}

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
    const int tok   = static_cast<int>(blockIdx.x);
    const int g_tok = tok_offset + tok;
    const int row   = static_cast<int>(threadIdx.x); // 0..255

    const __nv_bfloat16 dn_sc = dn_scales[row];
    const float z_err_bound   = 3.5F * z_err_l1[tok];
    const float acc           = down_f32[static_cast<std::int64_t>(tok) * kRank + row] * z_inv[tok];
    const bool row_fb =
        (z_fb[tok] != 0u) || !isfinite(acc) ||
        (z_err_bound > 0.0F && down_err_may_flip_bf16_silu(acc, z_err_bound, dn_sc));
    const int lane   = row & 31;
    unsigned fb_mask = __ballot_sync(0xffffffffu, row_fb);
    double fb_acc    = 0.0;
    if (__builtin_expect(fb_mask != 0u, false)) {
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row = (row & ~31) + fb_lane;
            const auto* wr   = dn_codes + static_cast<std::int64_t>(fb_row) * kTotal;
            double sum       = 0.0;
            if constexpr (FusedFallback) {
                for (int s = 0; s < kStreams; ++s) {
                    const float inv = stream_inv[static_cast<std::int64_t>(tok) * kStreams + s];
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
                const auto* zx = z_bf16 + static_cast<std::int64_t>(g_tok) * kTotal;
                for (int k = lane * 16; k < kTotal; k += 32 * 16) {
                    const uint4 w  = __ldg(reinterpret_cast<const uint4*>(wr + k));
                    const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(zx + k));
                    const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(zx + k + 8));
                    sum            = dot_fp8_bf16_k16_f64(sum, w, a0, a1);
                }
            }
            sum = warp_xor_sum_f64(sum);
            if (lane == fb_lane) { fb_acc = sum; }
        }
    }

    const float scaled_down =
        row_fb ? static_cast<float>((fb_acc * 64.0) * static_cast<double>(__bfloat162float(dn_sc)))
               : apply_fp8_row_scale_64(acc, dn_sc);
    const __nv_bfloat16 u_bf = hc_bf16_rn(common::silu(scaled_down));

    const unsigned u_bits = static_cast<unsigned>(__bfloat16_as_ushort(u_bf)) & 0x7fffu;
    unsigned largest      = u_bits;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
    }
    __shared__ unsigned wmax[8];
    __shared__ float s_ul1[8];
    if ((row & 31) == 0) { wmax[row >> 5] = largest; }
    __syncthreads();
    unsigned bmax = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) { bmax = max(bmax, wmax[w]); }

    float u_scale        = 1.0F;
    float u_inv          = 1.0F;
    unsigned min_exact_u = 0x0080u;
    bool u_fb            = false;
    if (bmax >= 0x7f80u) {
        u_fb = true;
    } else if (bmax != 0u) {
        const int exp_max = static_cast<int>(bmax >> 7) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        u_scale           = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
        u_inv             = inverse_pow2(u_scale);
        if (exp_max > 105 || exp_max < -110 || exp_max + shift > 15 || exp_max + shift < -10) {
            u_fb = true;
        } else {
            const int min_exp = -17 - shift + 127;
            min_exact_u       = min_exp <= 1 ? 0x0080u : (static_cast<unsigned>(min_exp) << 7);
        }
    }

    float u_el1 = 0.0F;
    if (__builtin_expect(u_fb, false)) {
        out_u_fp16[static_cast<std::int64_t>(tok) * kRank + row] = __float2half_rn(0.0F);
    } else {
        const float uf                                           = __bfloat162float(u_bf);
        const half uh                                            = __float2half_rn(uf * u_scale);
        out_u_fp16[static_cast<std::int64_t>(tok) * kRank + row] = uh;
        if (__builtin_expect(u_bits != 0u && u_bits < min_exact_u, false)) {
            u_el1 = fabsf(uf - __half2float(uh) * u_inv);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) { u_el1 += __shfl_down_sync(0xffffffffu, u_el1, d); }
    if ((row & 31) == 0) { s_ul1[row >> 5] = u_el1; }
    __syncthreads();
    float total_u_l1 = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) { total_u_l1 += s_ul1[w]; }

    if (row == 0) {
        u_inv_out[tok]    = u_fb ? 0.0F : u_inv;
        u_fb_out[tok]     = u_fb ? 1u : 0u;
        u_err_l1_out[tok] = u_fb ? 0.0F : total_u_l1;
    }
    if (__builtin_expect(u_fb || total_u_l1 > 0.0F, false)) {
        out_u_bf16[static_cast<std::int64_t>(tok) * kRank + row] = u_bf;
    }
}

// ---------- Capture-safe SMEM carveout hint (all kernels use <= 43 KiB static SMEM) ----------
std::atomic<std::uint64_t>& hc_smem_carveout_mask() {
    static std::atomic<std::uint64_t> mask{0u};
    return mask;
}

bool is_stream_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

void ensure_hc_smem_carveout(int dev, cudaStream_t stream) {
    if (dev < 0 || dev >= 64 || is_stream_capturing(stream)) { return; }
    const std::uint64_t bit = std::uint64_t(1) << dev;
    if (hc_smem_carveout_mask().load(std::memory_order_acquire) & bit) { return; }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (hc_smem_carveout_mask().load(std::memory_order_relaxed) & bit) { return; }
    bool ok      = true;
    auto set_max = [&](const void* fn) {
        ok = ok && (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) == cudaSuccess);
    };
    set_max(reinterpret_cast<const void*>(hc_down_hmma_small_v100_kernel<4, true>));
    set_max(reinterpret_cast<const void*>(hc_up_hmma_fused_v100_kernel<1>));
    set_max(reinterpret_cast<const void*>(hc_up_hmma_fused_v100_kernel<2>));
    set_max(reinterpret_cast<const void*>(hc_up_hmma_fused32_v100_kernel));
    set_max(reinterpret_cast<const void*>(hc_up_prefill_v100_kernel));
    set_max(reinterpret_cast<const void*>(hc_up_collapse_prefill_v100_kernel<true>));
    set_max(reinterpret_cast<const void*>(hc_up_collapse_prefill_v100_kernel<false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, true, true, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, true, true, true>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, true, false, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, false, true, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, false, true, true>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<true, false, false, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<false, false, true, false>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<false, false, true, true>));
    set_max(reinterpret_cast<const void*>(hc_prefill_prep_v100_kernel<false, false, false, false>));
    if (ok) { hc_smem_carveout_mask().fetch_or(bit, std::memory_order_release); }
}

// ---------- Typed launch helpers ----------
template <bool Combine, bool Unit, bool HasInject, bool InjectFp8>
void launch_fused_gemv_down_typed(HcCombineArgs o, const __nv_bfloat16* z_in,
                                  __nv_bfloat16* residual_dst, __nv_bfloat16* z_norm_dst,
                                  const std::uint8_t* dn_codes, const void* w_inj,
                                  float* partials, int m, cudaStream_t stream) {
    const int row_blocks = kRank / 8 + (HasInject ? 1 : 0);
    const dim3 grid(static_cast<unsigned>(row_blocks), kStreams, 1u);
    if (m == 1) {
        hc_fused_combine_down_v100_kernel<1, Combine, Unit, HasInject, InjectFp8>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj, partials,
                                       m);
    } else {
        hc_fused_combine_down_v100_kernel<2, Combine, Unit, HasInject, InjectFp8>
            <<<grid, 256, 0, stream>>>(o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj, partials,
                                       m);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Combine, bool Unit>
void launch_fused_gemv_down(HcCombineArgs o, const __nv_bfloat16* z_in, __nv_bfloat16* residual_dst,
                            __nv_bfloat16* z_norm_dst, const std::uint8_t* dn_codes,
                            const void* w_inj, bool has_inject, bool inj_fp8, float* partials,
                            int m, cudaStream_t stream) {
    if (!has_inject) {
        launch_fused_gemv_down_typed<Combine, Unit, false, false>(
            o, z_in, residual_dst, z_norm_dst, dn_codes, nullptr, partials, m, stream);
    } else if (inj_fp8) {
        launch_fused_gemv_down_typed<Combine, Unit, true, true>(
            o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj, partials, m, stream);
    } else {
        launch_fused_gemv_down_typed<Combine, Unit, true, false>(
            o, z_in, residual_dst, z_norm_dst, dn_codes, w_inj, partials, m, stream);
    }
}

void launch_fused_gemv_up(const float* partials, const __nv_bfloat16* dn_sc, const __nv_bfloat16* z,
                          const std::uint8_t* up_codes, const __nv_bfloat16* up_sc,
                          const __nv_bfloat16* inj_sc, __nv_bfloat16* x_out, float* j_out,
                          const __nv_bfloat16* staged, __nv_bfloat16* residual_out, int m,
                          cudaStream_t stream) {
    if (m == 1) {
        hc_fused_reduce_up_gemv_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_sc, z, up_codes, up_sc, inj_sc, x_out, j_out, staged, residual_out);
    } else {
        hc_fused_reduce_up_gemv_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
            partials, dn_sc, z, up_codes, up_sc, inj_sc, x_out, j_out, staged, residual_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------- Scratch structs & Arena-polymorphic allocators ----------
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
            static_cast<float*>(arena.alloc_tensor(DType::FP32, {kPartStride, kStreams, n}, 256).data);
        return s;
    }
    s.u        = static_cast<__nv_bfloat16*>(arena.alloc_tensor(DType::BF16, {kRank, n}, 256).data);
    s.u_fp16   = static_cast<half*>(arena.alloc_tensor(DType::FP16, {kRank, n}, 256).data);
    s.scales   = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    s.fb       = reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(static_cast<std::size_t>(n), 256).data);
    s.u_err_l1 = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    const int splits = n <= kFusedHmmaMaxM ? kDownSplitSmall : (n <= 128 ? 8 : 4);
    s.partials       = static_cast<float*>(arena.alloc_tensor(DType::FP32, {kRank, n, splits}, 256).data);
    s.split_err      = reinterpret_cast<float2*>(
        arena.alloc_bytes(static_cast<std::size_t>(n) * static_cast<std::size_t>(splits) *
                              sizeof(float2),
                          256)
            .data);
    return s;
}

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
    w.w_dn_fp16 = reinterpret_cast<half*>(
        arena.alloc_bytes(static_cast<std::size_t>(kRank) * kTotal * sizeof(half), 256).data);
    w.cublas_ws = arena.alloc_bytes(v100::kCublasWorkspaceBytes, 256).data;
    return w;
}

template <class Arena>
V100PrefillChunk allocate_prefill_chunk(Arena& arena, int n, bool fused) {
    V100PrefillChunk c{};
    c.z_fp16 = reinterpret_cast<half*>(
        arena.alloc_bytes(static_cast<std::size_t>(n) * kTotal * sizeof(half), 256).data);
    c.z_inv    = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    c.z_fb     = reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(static_cast<std::size_t>(n), 256).data);
    c.z_err_l1 = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    c.z_err_max = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    if (fused) {
        c.stream_inv = static_cast<float*>(arena.alloc_tensor(DType::FP32, {kStreams, n}, 256).data);
    }
    c.u_bf16   = static_cast<__nv_bfloat16*>(arena.alloc_tensor(DType::BF16, {kRank, n}, 256).data);
    c.u_fp16   = static_cast<half*>(arena.alloc_tensor(DType::FP16, {kRank, n}, 256).data);
    c.u_inv    = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    c.u_fb     = reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(static_cast<std::size_t>(n), 256).data);
    c.u_err_l1 = static_cast<float*>(arena.alloc_tensor(DType::FP32, {n}, 256).data);
    c.down_f32 = reinterpret_cast<float*>(
        arena.alloc_bytes(static_cast<std::size_t>(n) * kRank * sizeof(float), 256).data);
    return c;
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
    s.z_norm = reinterpret_cast<__nv_bfloat16*>(
        arena.alloc_bytes(static_cast<std::size_t>(m) * kTotal * sizeof(__nv_bfloat16), 256).data);
    s.z_fp16 = reinterpret_cast<half*>(
        arena.alloc_bytes(static_cast<std::size_t>(m) * kTotal * sizeof(half), 256).data);
    s.down_sum     = static_cast<float*>(arena.alloc_tensor(DType::FP32, {kRank, m}, 256).data);
    s.down_abs_sum = static_cast<float*>(arena.alloc_tensor(DType::FP32, {kRank, m}, 256).data);
    s.stream_err   = reinterpret_cast<float2*>(
        arena.alloc_bytes(static_cast<std::size_t>(m) * kStreams * sizeof(float2), 256).data);
    if (inject) {
        s.inj_partials =
            static_cast<float*>(arena.alloc_tensor(DType::FP32, {kStreams, kStreams, m}, 256).data);
    }
    return s;
}

std::size_t legacy_capacity_v100(int first, int last) {
    const auto bytes = [](int m) {
        SizingArena layout;
        auto sc = layout.scope();
        (void)allocate_v100(layout, m);
        return layout.peak_bytes(256);
    };
    std::size_t peak = bytes(std::min(last, kChunk));
    for (int edge : {kFusedGemvMaxM, kFusedHmmaMaxM, 128, 256, kChunk}) {
        if (first <= edge && edge <= last) { peak = std::max(peak, bytes(edge)); }
    }
    if (last > kChunk) {
        peak = std::max(peak, bytes(kChunk));
        // Also cover tail chunks (e.g. m = 513 -> tail = 1, m = 528 -> tail = 16).
        for (int tail : {kFusedGemvMaxM, kFusedHmmaMaxM, 128, 256}) {
            peak = std::max(peak, bytes(tail));
        }
    }
    return peak;
}

std::size_t prefill_capacity_v100(int tokens, bool fused) {
    const int n = std::min(tokens, kPrefillChunk);
    SizingArena layout;
    auto outer = layout.scope();
    (void)allocate_prefill_weights(layout);
    {
        auto chunk = layout.scope();
        (void)allocate_prefill_chunk(layout, n, fused);
    }
    return layout.peak_bytes(256);
}

template <bool Combine, bool Unit>
void dispatch_prefill_prep(HcCombineArgs o, const __nv_bfloat16* z_base, const void* w_inj,
                           const __nv_bfloat16* w_inj_sc, bool has_inject, bool inj_fp8,
                           const V100PrefillChunk& c, float* j_base, int n, int offset,
                           cudaStream_t stream) {
    if (!has_inject) {
        hc_prefill_prep_v100_kernel<Combine, Unit, false, false><<<n, 256, 0, stream>>>(
            o, z_base, nullptr, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
            c.stream_inv, nullptr, offset);
    } else if (inj_fp8) {
        hc_prefill_prep_v100_kernel<Combine, Unit, true, true><<<n, 256, 0, stream>>>(
            o, z_base, w_inj, w_inj_sc, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
            c.stream_inv, j_base, offset);
    } else {
        hc_prefill_prep_v100_kernel<Combine, Unit, true, false><<<n, 256, 0, stream>>>(
            o, z_base, w_inj, nullptr, c.z_fp16, c.z_inv, c.z_fb, c.z_err_l1, c.z_err_max,
            c.stream_inv, j_base, offset);
    }
}

template <bool Unit>
void dispatch_combine_norm_inject_fp16(HcCombineArgs o, const FusedHmmaScratch& s,
                                       const void* w_inj, bool has_inject, bool inj_fp8,
                                       dim3 norm_grid, cudaStream_t stream) {
    if (!has_inject) {
        hc_combine_norm_inject_fp16_v100_kernel<Unit, false, false><<<norm_grid, 256, 0, stream>>>(
            o, s.z_norm, s.z_fp16, s.down_sum, s.down_abs_sum, s.stream_err, nullptr, nullptr);
    } else if (inj_fp8) {
        hc_combine_norm_inject_fp16_v100_kernel<Unit, true, true><<<norm_grid, 256, 0, stream>>>(
            o, s.z_norm, s.z_fp16, s.down_sum, s.down_abs_sum, s.stream_err, w_inj,
            s.inj_partials);
    } else {
        hc_combine_norm_inject_fp16_v100_kernel<Unit, true, false><<<norm_grid, 256, 0, stream>>>(
            o, s.z_norm, s.z_fp16, s.down_sum, s.down_abs_sum, s.stream_err, w_inj,
            s.inj_partials);
    }
}

template <bool Combine>
void launch_prefill_cublas_v100(const common::HcMixWeightView& weights, HcCombineArgs o,
                                const __nv_bfloat16* z_base, __nv_bfloat16* x_base, float* j_base,
                                int total_m, WorkspaceArena& workspace, int device_id,
                                cudaStream_t stream) {
    const bool has_inject = (j_base != nullptr && weights.inject != nullptr);
    const bool inj_fp8    = has_inject && is_fp8_row_weight(*weights.inject);
    const void* w_inj =
        has_inject
            ? (inj_fp8 ? static_cast<const void*>(fp8_codes_ptr(*weights.inject))
                       : static_cast<const void*>(bf16_weight_ptr(*weights.inject)))
            : nullptr;
    const __nv_bfloat16* w_inj_sc = inj_fp8 ? fp8_scales_ptr(*weights.inject) : nullptr;
    const auto* dn_codes          = fp8_codes_ptr(weights.down);
    const auto* dn_sc             = fp8_scales_ptr(weights.down);
    const auto* up_codes          = fp8_codes_ptr(weights.up);
    const auto* up_sc             = fp8_scales_ptr(weights.up);
    const auto* res_ptr           = Combine ? o.residual : nullptr;
    const auto* wt_ptr            = Combine ? o.weight : nullptr;
    const bool unit               = Combine && (o.injection == nullptr);

    ensure_hc_smem_carveout(device_id, stream);
    auto outer_scope = workspace.scope();
    const auto pw    = allocate_prefill_weights(workspace);
    hc_decode_fp8_weights_v100_kernel<<<512, 256, 0, stream>>>(dn_codes, pw.w_dn_fp16);
    CUDA_CHECK(cudaGetLastError());

    for (int offset = 0; offset < total_m; offset += kPrefillChunk) {
        const int n      = std::min(kPrefillChunk, total_m - offset);
        auto chunk_scope = workspace.scope();
        const auto c     = allocate_prefill_chunk(workspace, n, Combine);

        if constexpr (Combine) {
            if (unit) {
                dispatch_prefill_prep<true, true>(o, z_base, w_inj, w_inj_sc, has_inject, inj_fp8,
                                                  c, j_base, n, offset, stream);
            } else {
                dispatch_prefill_prep<true, false>(o, z_base, w_inj, w_inj_sc, has_inject, inj_fp8,
                                                   c, j_base, n, offset, stream);
            }
        } else {
            dispatch_prefill_prep<false, false>(o, z_base, w_inj, w_inj_sc, has_inject, inj_fp8, c,
                                                j_base, n, offset, stream);
        }
        CUDA_CHECK(cudaGetLastError());

        v100::cublas_gemm_f16_tn(pw.w_dn_fp16, kTotal, c.z_fp16, kTotal, c.down_f32, kRank, kRank,
                                 n, kTotal, 1.0F, 0.0F, pw.cublas_ws, v100::kCublasWorkspaceBytes,
                                 device_id, stream);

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

void launch_v100_h2048_legacy(const common::HcMixWeightView& weights, const __nv_bfloat16* z_base,
                              __nv_bfloat16* x_base, float* j_base, int total_m,
                              WorkspaceArena& workspace, int device_id, cudaStream_t stream) {
    const bool has_inject = (j_base != nullptr && weights.inject != nullptr);
    const bool inj_fp8    = has_inject && is_fp8_row_weight(*weights.inject);
    const void* w_inj =
        has_inject
            ? (inj_fp8 ? static_cast<const void*>(fp8_codes_ptr(*weights.inject))
                       : static_cast<const void*>(bf16_weight_ptr(*weights.inject)))
            : nullptr;
    const __nv_bfloat16* w_inj_sc = inj_fp8 ? fp8_scales_ptr(*weights.inject) : nullptr;
    const auto* dn_codes          = fp8_codes_ptr(weights.down);
    const auto* dn_sc             = fp8_scales_ptr(weights.down);
    const auto* up_codes          = fp8_codes_ptr(weights.up);
    const auto* up_sc             = fp8_scales_ptr(weights.up);

    if (total_m <= kFusedGemvMaxM) {
        auto sc      = workspace.scope();
        const auto s = allocate_v100(workspace, total_m);
        HcCombineArgs empty_o{};
        launch_fused_gemv_down<false, false>(empty_o, z_base, nullptr, nullptr, dn_codes, w_inj,
                                             has_inject, inj_fp8, s.partials, total_m, stream);
        launch_fused_gemv_up(s.partials, dn_sc, z_base, up_codes, up_sc, w_inj_sc, x_base, j_base,
                             nullptr, nullptr, total_m, stream);
        return;
    }

    for (int offset = 0; offset < total_m; offset += kChunk) {
        const int m      = std::min(kChunk, total_m - offset);
        auto chunk_scope = workspace.scope();
        const auto s     = allocate_v100(workspace, m);
        const auto* z_in = z_base + static_cast<std::int64_t>(offset) * kTotal;
        auto* x_out      = x_base + static_cast<std::int64_t>(offset) * kWidth;
        float* j_out     = has_inject ? (j_base + static_cast<std::int64_t>(offset) * kStreams) : nullptr;

        if (m <= kFusedGemvMaxM) {
            HcCombineArgs empty_o{};
            launch_fused_gemv_down<false, false>(empty_o, z_in, nullptr, nullptr, dn_codes, w_inj,
                                                 has_inject, inj_fp8, s.partials, m, stream);
            launch_fused_gemv_up(s.partials, dn_sc, z_in, up_codes, up_sc, w_inj_sc, x_out, j_out,
                                 nullptr, nullptr, m, stream);
            continue;
        }

        if (has_inject) {
            if (inj_fp8) {
                hc_inject_v100_kernel<true>
                    <<<m, 256, 0, stream>>>(z_in, w_inj, w_inj_sc, j_out, m);
            } else {
                hc_inject_v100_kernel<false>
                    <<<m, 256, 0, stream>>>(z_in, w_inj, nullptr, j_out, m);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        if (m <= 8) {
            hc_down_hmma_small_v100_kernel<1, false>
                <<<dim3(kRank / 32, kDownSplitSmall), 128, 0, stream>>>(
                    z_in, dn_codes, s.partials, nullptr, s.split_err, m);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
                s.partials, s.split_err, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc, s.u,
                s.u_fp16, m, kDownSplitSmall);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_small_v100_kernel<1><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else if (m <= kFusedHmmaMaxM) {
            hc_down_hmma_small_v100_kernel<2, false>
                <<<dim3(kRank / 32, kDownSplitSmall), 128, 0, stream>>>(
                    z_in, dn_codes, s.partials, nullptr, s.split_err, m);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
                s.partials, s.split_err, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc, s.u,
                s.u_fp16, m, kDownSplitSmall);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_small_v100_kernel<2><<<kWidth / 8, 128, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const int splits = m <= 128 ? 8 : 4;
            const dim3 grid(kRank / 64, static_cast<unsigned>(common::div_up(m, 64)),
                            static_cast<unsigned>(splits));
            hc_down_prefill_v100_kernel<<<grid, 256, 0, stream>>>(z_in, dn_codes, s.partials,
                                                                  s.split_err, m, splits);
            CUDA_CHECK(cudaGetLastError());
            hc_down_reduce_v100_kernel<<<m, kRank, 0, stream>>>(
                s.partials, s.split_err, z_in, s.scales, s.fb, s.u_err_l1, dn_codes, dn_sc, s.u,
                s.u_fp16, m, splits);
            CUDA_CHECK(cudaGetLastError());
            ensure_hc_smem_carveout(device_id, stream);
            hc_up_prefill_v100_kernel<<<dim3(kWidth / 32, static_cast<unsigned>(common::div_up(m, 64))),
                                        256, 0, stream>>>(
                s.u, s.u_fp16, s.scales, s.fb, s.u_err_l1, z_in, up_codes, up_sc, x_out, m);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace

bool is_fp8_h2048_fast_hc(const common::HcMixWeightView& w, std::int32_t H,
                          std::int32_t R) noexcept {
    if (H != kWidth || R != kRank) { return false; }
    if (!is_fp8_row_weight(w.down) || !is_fp8_row_weight(w.up)) { return false; }
    if (w.inject == nullptr) { return true; }
    return is_bf16_contig_weight(*w.inject) || is_fp8_row_weight(*w.inject);
}

std::size_t hc_fp8_h2048_workspace_bytes(bool combine, bool has_inject, std::int32_t min_m,
                                         std::int32_t max_m) {
    if (max_m <= 0) { return 0; }
    const int first = std::max<int>(1, std::min<int>(min_m, max_m));
    const int last  = static_cast<int>(max_m);

    if (!combine) {
        std::size_t peak = legacy_capacity_v100(first, last);
        if (last >= kCublasPrefillMinM) {
            peak = std::max(peak, prefill_capacity_v100(last, false));
        }
        return peak;
    }

    std::size_t cap = 0;
    if (first <= kFusedGemvMaxM) {
        const int m = std::min(last, kFusedGemvMaxM);
        SizingArena layout;
        auto sc = layout.scope();
        (void)layout.alloc_bytes(static_cast<std::size_t>(m) * kTotal * sizeof(__nv_bfloat16), 256);
        (void)layout.alloc_bytes(static_cast<std::size_t>(m) * kTotal * sizeof(__nv_bfloat16), 256);
        (void)layout.alloc_tensor(DType::FP32, {kPartStride, kStreams, m}, 256);
        cap = std::max(cap, layout.peak_bytes(256));
    }
    if (last > kFusedGemvMaxM && first <= kFusedHmmaBatchedMaxM) {
        const int m = std::min(last, kFusedHmmaBatchedMaxM);
        SizingArena layout;
        auto sc = layout.scope();
        (void)allocate_fused_hmma(layout, m, has_inject);
        cap = std::max(cap, layout.peak_bytes(256));
    }
    if (last > kFusedHmmaBatchedMaxM) {
        if (last >= kCublasPrefillMinM) {
            cap = std::max(cap, prefill_capacity_v100(last, true));
        }
        const int leg_hi = std::min(last, kCublasPrefillMinM - 1);
        const int leg_lo = std::min(std::max(first, kFusedHmmaBatchedMaxM + 1), leg_hi);
        SizingArena layout;
        auto sc = layout.scope();
        (void)layout.alloc_tensor(DType::BF16, {kWidth, kStreams, leg_hi}, 256);
        (void)layout.alloc_bytes(legacy_capacity_v100(leg_lo, leg_hi), 256);
        cap = std::max(cap, layout.peak_bytes(256));
    }
    return cap;
}

void launch_hc_fp8_h2048(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                         const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                         const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                         Tensor* updated_residual, Tensor& x_out, float* next_injection_out,
                         const common::ValidatedHcMixOperands& v,
                         const common::ChipHardwareProfile& hw, const ExecutionView& exec) {
    const int m             = v.tokens;
    const int device_id     = exec.device_id();
    const cudaStream_t strm = cuda_stream_of(exec);
    const bool capturing    = is_stream_capturing(strm);
    auto* x_base            = static_cast<__nv_bfloat16*>(x_out.data);
    float* j_base           = next_injection_out;
    const bool has_inject   = (j_base != nullptr && weights.inject != nullptr);
    const bool inj_fp8      = has_inject && is_fp8_row_weight(*weights.inject);
    const void* w_inj =
        has_inject
            ? (inj_fp8 ? static_cast<const void*>(fp8_codes_ptr(*weights.inject))
                       : static_cast<const void*>(bf16_weight_ptr(*weights.inject)))
            : nullptr;
    const __nv_bfloat16* w_inj_sc = inj_fp8 ? fp8_scales_ptr(*weights.inject) : nullptr;
    const auto* dn_codes          = fp8_codes_ptr(weights.down);
    const auto* dn_sc             = fp8_scales_ptr(weights.down);
    const auto* up_codes          = fp8_codes_ptr(weights.up);
    const auto* up_sc             = fp8_scales_ptr(weights.up);

    if (!combine) {
        const auto* z_base = static_cast<const __nv_bfloat16*>(input_or_res.data);
        if (m >= kCublasPrefillMinM && !capturing) {
            HcCombineArgs empty_o{};
            launch_prefill_cublas_v100<false>(weights, empty_o, z_base, x_base, j_base, m,
                                              workspace, device_id, strm);
            return;
        }
        launch_v100_h2048_legacy(weights, z_base, x_base, j_base, m, workspace, device_id, strm);
        return;
    }

    const bool has_prev_inj = (injection != nullptr && injection->data != nullptr);
    HcCombineArgs o{};
    o.input     = static_cast<const __nv_bfloat16*>(input_or_res.data);
    o.block     = static_cast<const __nv_bfloat16*>(block_output->data);
    o.injection = has_prev_inj ? static_cast<const float*>(injection->data) : nullptr;
    o.weight    = static_cast<const __nv_bfloat16*>(next_norm_weight->data);
    o.residual  = static_cast<__nv_bfloat16*>(updated_residual->data);
    o.epsilon   = epsilon;
    const bool unit = !has_prev_inj;

    if (m <= kFusedGemvMaxM) {
        auto sc      = workspace.scope();
        auto* z_norm = reinterpret_cast<__nv_bfloat16*>(
            workspace.alloc_bytes(static_cast<std::size_t>(m) * kTotal * sizeof(__nv_bfloat16), 256)
                .data);
        __nv_bfloat16* staged =
            (o.input == o.residual)
                ? reinterpret_cast<__nv_bfloat16*>(
                      workspace
                          .alloc_bytes(
                              static_cast<std::size_t>(m) * kTotal * sizeof(__nv_bfloat16), 256)
                          .data)
                : nullptr;
        auto* partials = static_cast<float*>(
            workspace.alloc_tensor(DType::FP32, {kPartStride, kStreams, m}, 256).data);
        auto* residual_dst = staged ? staged : o.residual;

        if (unit) {
            launch_fused_gemv_down<true, true>(o, nullptr, residual_dst, z_norm, dn_codes, w_inj,
                                               has_inject, inj_fp8, partials, m, strm);
        } else {
            launch_fused_gemv_down<true, false>(o, nullptr, residual_dst, z_norm, dn_codes, w_inj,
                                                has_inject, inj_fp8, partials, m, strm);
        }
        launch_fused_gemv_up(partials, dn_sc, z_norm, up_codes, up_sc, w_inj_sc, x_base, j_base,
                             staged, o.residual, m, strm);
        return;
    }

    if (m <= kFusedHmmaBatchedMaxM) {
        auto sc      = workspace.scope();
        const auto s = allocate_fused_hmma(workspace, m, has_inject);
        const dim3 norm_grid(kStreams, static_cast<unsigned>(m));
        if (unit) {
            dispatch_combine_norm_inject_fp16<true>(o, s, w_inj, has_inject, inj_fp8, norm_grid,
                                                    strm);
        } else {
            dispatch_combine_norm_inject_fp16<false>(o, s, w_inj, has_inject, inj_fp8, norm_grid,
                                                     strm);
        }
        CUDA_CHECK(cudaGetLastError());

        ensure_hc_smem_carveout(device_id, strm);
        if (m <= 8) {
            hc_down_hmma_small_v100_kernel<1, true>
                <<<dim3(kRank / 32, kDownSplitSmall, 1u), 128, 0, strm>>>(
                    s.z_fp16, dn_codes, s.down_sum, s.down_abs_sum, nullptr, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_fused_v100_kernel<1><<<dim3(kWidth / 8, 1u), 128, 0, strm>>>(
                s.down_sum, s.down_abs_sum, s.stream_err, s.z_norm, dn_codes, dn_sc, up_codes,
                up_sc, s.inj_partials, w_inj_sc, x_base, j_base, m);
            CUDA_CHECK(cudaGetLastError());
        } else if (m <= 16) {
            hc_down_hmma_small_v100_kernel<2, true>
                <<<dim3(kRank / 32, kDownSplitSmall, 1u), 128, 0, strm>>>(
                    s.z_fp16, dn_codes, s.down_sum, s.down_abs_sum, nullptr, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_fused_v100_kernel<2><<<dim3(kWidth / 8, 1u), 128, 0, strm>>>(
                s.down_sum, s.down_abs_sum, s.stream_err, s.z_norm, dn_codes, dn_sc, up_codes,
                up_sc, s.inj_partials, w_inj_sc, x_base, j_base, m);
            CUDA_CHECK(cudaGetLastError());
        } else {
            hc_down_hmma_small_v100_kernel<4, true>
                <<<dim3(kRank / 32, kDownSplitSmall, 1u), 128, 0, strm>>>(
                    s.z_fp16, dn_codes, s.down_sum, s.down_abs_sum, nullptr, m);
            CUDA_CHECK(cudaGetLastError());
            hc_up_hmma_fused32_v100_kernel<<<dim3(kWidth / 32, 1u), 512, 0, strm>>>(
                s.down_sum, s.down_abs_sum, s.stream_err, s.z_norm, dn_codes, dn_sc, up_codes,
                up_sc, s.inj_partials, w_inj_sc, x_base, j_base, m);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    if (m >= kCublasPrefillMinM && !capturing) {
        launch_prefill_cublas_v100<true>(weights, o, nullptr, x_base, j_base, m, workspace,
                                         device_id, strm);
        return;
    }

    // Legacy combine_norm + HMMA path (33 <= M <= 1024, or M >= 1025 during graph capture).
    constexpr int kMaxLegacy = kCublasPrefillMinM - 1;
    for (int off = 0; off < m; off += kMaxLegacy) {
        const int n      = std::min(kMaxLegacy, m - off);
        auto slice_scope = workspace.scope();
        Tensor z_slice   = workspace.alloc_tensor(DType::BF16, {kWidth, kStreams, n}, 256);

        const std::size_t off_res_bytes =
            static_cast<std::size_t>(off) * kTotal * sizeof(__nv_bfloat16);
        const std::size_t off_blk_bytes =
            static_cast<std::size_t>(off) * kWidth * sizeof(__nv_bfloat16);
        const std::size_t res_slice_bytes =
            static_cast<std::size_t>(n) * kTotal * sizeof(__nv_bfloat16);
        const std::size_t blk_slice_bytes =
            static_cast<std::size_t>(n) * kWidth * sizeof(__nv_bfloat16);

        const Tensor res_sub(
            MemorySpan{static_cast<std::byte*>(input_or_res.data) + off_res_bytes, res_slice_bytes,
                       input_or_res.memory_kind, input_or_res.device_id},
            DType::BF16, {kWidth, kStreams, n});
        const Tensor blk_sub(
            MemorySpan{static_cast<std::byte*>(block_output->data) + off_blk_bytes, blk_slice_bytes,
                       block_output->memory_kind, block_output->device_id},
            DType::BF16, {kWidth, n});
        Tensor upd_sub(
            MemorySpan{static_cast<std::byte*>(updated_residual->data) + off_res_bytes,
                       res_slice_bytes, updated_residual->memory_kind, updated_residual->device_id},
            DType::BF16, {kWidth, kStreams, n});

        Tensor inj_sub{};
        const Tensor* inj_ptr = nullptr;
        if (has_prev_inj) {
            inj_sub = Tensor(
                MemorySpan{static_cast<std::byte*>(injection->data) +
                               static_cast<std::size_t>(off) * kStreams * sizeof(float),
                           static_cast<std::size_t>(n) * kStreams * sizeof(float),
                           injection->memory_kind, injection->device_id},
                DType::FP32, {kStreams, n});
            inj_ptr = &inj_sub;
        }

        const common::ValidatedHcGeometry gv{kWidth, n};
        launch_hc_combine_norm(res_sub, blk_sub, inj_ptr, *next_norm_weight, epsilon, upd_sub,
                               z_slice, gv, hw, strm);

        launch_v100_h2048_legacy(
            weights, static_cast<const __nv_bfloat16*>(z_slice.data),
            x_base + static_cast<std::int64_t>(off) * kWidth,
            has_inject ? (j_base + static_cast<std::int64_t>(off) * kStreams) : nullptr, n,
            workspace, device_id, strm);
    }
}

} // namespace ninfer::ops::v100::residual::hc
