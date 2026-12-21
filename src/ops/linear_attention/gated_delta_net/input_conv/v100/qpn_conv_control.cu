#include "ops/linear_attention/gated_delta_net/input_conv/v100/qpn_conv_control.h"

#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::gdn_v100 {
namespace {

constexpr int kInputRows     = 2048;
constexpr int kValueRows     = 4096;
constexpr int kChannels      = 8192;
constexpr int kProjectedRows = 12288;
constexpr int kHeads         = 32;
constexpr int kFp8Blocks     = kProjectedRows / 32; // 384
constexpr int kWarps         = 4;                   // 128 threads/CTA -> 5 CTAs/SM
constexpr int kCtrlBlocks    = (2 * kHeads) / kWarps; // 16 -> 384 + 16 = 400 = 80 * 5 CTAs

struct ControlOperands {
    const __nv_bfloat16* a_weights;
    const __nv_bfloat16* b_weights;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

// Convert 8 BF16s scaled by 64 (2^6) to FP16 via SWAR exponent addition (+0x0300 per lane).
// Exact for every BF16 in {±0} U [2^-23, 1020] ([0x3400, 0x447f]). Tracks max magnitude bits
// (mx >= 0x4480u catches overflow/Inf/NaN) and accumulates SWAR underflow bits (bit 15/31 set iff
// any lane is in (0, 2^-23), where FP16 subnormal rounding error is <= 2^-31 unscaled).
__device__ __forceinline__ uint4 gdn_bf16_u4_to_fp16_u4_scaled64(uint4 raw, unsigned& under_acc,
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

__device__ __forceinline__ double gdn_warp_reduce_sum_f64(double v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const int lo = __shfl_down_sync(0xffffffffu, __double2loint(v), d);
        const int hi = __shfl_down_sync(0xffffffffu, __double2hiint(v), d);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

template <int Tokens, class Publish>
__global__ __launch_bounds__(kWarps * 32, 5) void volta_gdn_qpn_conv_control_kernel(
    VoltaPackedFp8 p, ControlOperands ctrl, GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    constexpr int kThreads = kWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int batch_row    = int(blockIdx.y);
    const auto* x          = p.x + std::int64_t(batch_row) * Tokens * kInputRows;

    // Extra tail-wave CTAs compute the 64 BF16 GDN control rows concurrently with the FP8
    // input projection, keeping the 384 FP8 CTAs at zero extra register overhead.
    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        float acc[Tokens]{};
        for (int vec = lane; vec < kInputRows / 8; vec += 32) {
            const uint4 wv     = __ldcs(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const float2 wf[4] = {
                common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const uint4 xv =
                    __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * kInputRows + vec * 8));
                const float2 xf[4] = {
                    common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                    common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[t] = fmaf(wf[j].x, xf[j].x, acc[t]);
                    acc[t] = fmaf(wf[j].y, xf[j].y, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float sum = common::warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const std::int64_t out_idx =
                    (std::int64_t(batch_row) * Tokens + t) * kHeads + head;
                if (is_b)
                    ctrl.beta[out_idx] = common::sigmoid(sum);
                else
                    ctrl.g[out_idx] =
                        -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
            }
        }
        return;
    }

    __shared__ float partial[kWarps][8 * 32];
    __shared__ std::uint16_t s_max[kWarps][8];
    __shared__ std::uint8_t s_bad[kWarps][8];
    __shared__ unsigned s_row_fb_mask[8];
    if (tid < Tokens) s_row_fb_mask[tid] = 0u;

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[8]{};
        unsigned tok_bad = 0u;
        unsigned tok_max = 0u;

        constexpr int kChunks        = kInputRows / 16; // 128
        constexpr int kChunksPerWarp = kChunks / kWarps; // 32
        const int begin              = warp * kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;

        auto consume_chunk = [&](int g, const uint4& cw) {
            half2 b[8];
            volta_decode_fp8_u4_track_nan(cw, b, weight_nan);
            const auto* bv = reinterpret_cast<const unsigned*>(b);
            uint4 raw[2]{};
            if (r < Tokens) {
                const auto* source = x + std::int64_t(r) * kInputRows + g * 16;
                raw[0]             = gdn_bf16_u4_to_fp16_u4_scaled64(
                    __ldg(reinterpret_cast<const uint4*>(source)), tok_bad, tok_max);
                raw[1] = gdn_bf16_u4_to_fp16_u4_scaled64(
                    __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_bad, tok_max);
            }
            const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
            for (int j = 0; j < 8; j += 2) volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
        };

        uint4 cur0 = __ldcs(cp);
        uint4 cur1 = __ldcs(cp + 32);
        cp += 64;
        for (int u = 0; u < kChunksPerWarp - 2; u += 2) {
            const uint4 nxt0 = __ldcs(cp);
            const uint4 nxt1 = __ldcs(cp + 32);
            cp += 64;
            consume_chunk(begin + u, cur0);
            consume_chunk(begin + u + 1, cur1);
            cur0 = nxt0;
            cur1 = nxt1;
        }
        consume_chunk(begin + kChunksPerWarp - 2, cur0);
        consume_chunk(begin + kChunksPerWarp - 1, cur1);
        volta_qpn_propagate_fp8_nan_1(weight_nan, lane, qp, c);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][token * 32 + qp * 8 + col] = c[i];
        }
        if (qp == 0) {
            s_bad[warp][r] = (tok_bad & 0x80008000u) != 0u ? 1u : 0u;
            s_max[warp][r] = static_cast<std::uint16_t>(tok_max);
        }
        __syncthreads();

        for (int e = tid; e < Tokens * 32; e += kThreads) {
            float value = 0.0f, abs_p = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float pw = partial[w][e];
                value += pw;
                abs_p += fabsf(pw);
            }
            const int ltok = e >> 5;
            const int lrow = e & 31;
            const unsigned any_under =
                s_bad[0][ltok] | s_bad[1][ltok] | s_bad[2][ltok] | s_bad[3][ltok];
            const unsigned mx =
                max(max(unsigned(s_max[0][ltok]), unsigned(s_max[1][ltok])),
                    max(unsigned(s_max[2][ltok]), unsigned(s_max[3][ltok])));
            const int row     = int(blockIdx.x) * 32 + lrow;
            const float wf    = volta_weight_factor(p, row);
            const float val   = value * 4.0f * wf;
            const float c_err = any_under != 0u ? (4.28e-4f * fabsf(wf)) : 0.0f;
            const float ebnd  = (64.0f * 6.0e-8f) * fabsf(wf) *
                                   (4.0f * abs_p + 448.0f * __uint_as_float(mx << 16)) +
                               c_err;
            const bool bad_el = (mx >= 0x4480u) || !isfinite(val) || !isfinite(ebnd) ||
                                (ebnd > 0.0025f * fmaxf(fabsf(val), 1.0f));
            if (__builtin_expect(bad_el, false)) {
                atomicOr(&s_row_fb_mask[ltok], 1u << lrow);
                thread_fb = true;
            }
            partial[0][e] = val;
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < Tokens * 32; e += kWarps) {
            if ((s_row_fb_mask[e >> 5] & (1u << (e & 31))) == 0u) continue;
            const int row  = int(blockIdx.x) * 32 + (e & 31);
            const auto* xt = x + std::int64_t(e >> 5) * kInputRows;
            double value   = 0.0;
            for (int k = lane; k < kInputRows; k += 32) {
                value = fma(static_cast<double>(__bfloat162float(xt[k])),
                            static_cast<double>(volta_weight(p, row, k)), value);
            }
            value = gdn_warp_reduce_sum_f64(value) *
                    static_cast<double>(volta_weight_factor(p, row));
            if (lane == 0) partial[0][e] = static_cast<float>(value);
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int row = int(blockIdx.x) * 32 + tid;
        float vals[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][t * 32 + tid];
        if (row < kChannels) {
            conv.batch_row = batch_row;
            conv.store<Tokens>(row, vals);
        } else {
            const int z_row = row - kChannels;
            auto* z_dst     = z_base + std::int64_t(batch_row) * Tokens * kValueRows + z_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                z_dst[std::int64_t(t) * kValueRows] = __float2bfloat16_rn(vals[t]);
        }
    }
}

template <int Tokens, int Tiles, class Publish>
__global__ __launch_bounds__(kWarps * 32, Tiles == 1 ? 5 : 4) void
volta_gdn_qpn_conv_control_batched_kernel(VoltaPackedFp8 p, ControlOperands ctrl,
                                          GdnConvEpilogue<Publish> conv, __nv_bfloat16* z_base,
                                          int batch_rows) {
    static_assert(Tokens >= 1 && Tokens <= 8);
    static_assert(Tiles == 1 || Tiles == 2 || Tiles == 4);
    constexpr int kThreads    = kWarps * 32;
    constexpr int kSlotTokens = Tiles * 8;
    constexpr int kBatchChunk = kSlotTokens / Tokens;
    static_assert(kBatchChunk >= 2);

    const int tid           = int(threadIdx.x);
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int b0            = int(blockIdx.y) * kBatchChunk;
    const int local_batches = min(kBatchChunk, batch_rows - b0);
    if (local_batches <= 0) return;
    const int local_tokens = local_batches * Tokens;
    const auto* x_base     = p.x + std::int64_t(b0) * Tokens * kInputRows;

    if (int(blockIdx.x) >= kFp8Blocks) {
        const int ctrl_row = (int(blockIdx.x) - kFp8Blocks) * kWarps + warp;
        if (ctrl_row >= 2 * kHeads) return;
        const bool is_b  = ctrl_row >= kHeads;
        const int head   = is_b ? (ctrl_row - kHeads) : ctrl_row;
        const auto* wrow = (is_b ? ctrl.b_weights : ctrl.a_weights) + std::int64_t(head) * kInputRows;

        for (int lb = 0; lb < local_batches; ++lb) {
            const int b_row = b0 + lb;
            const auto* xb  = x_base + std::int64_t(lb) * Tokens * kInputRows;
            float acc[Tokens]{};
            for (int vec = lane; vec < kInputRows / 8; vec += 32) {
                const uint4 wv     = __ldg(reinterpret_cast<const uint4*>(wrow + vec * 8));
                const float2 wf[4] = {
                    common::bf16x2_bits_to_float2(wv.x), common::bf16x2_bits_to_float2(wv.y),
                    common::bf16x2_bits_to_float2(wv.z), common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const uint4 xv = __ldg(
                        reinterpret_cast<const uint4*>(xb + std::int64_t(t) * kInputRows + vec * 8));
                    const float2 xf[4] = {
                        common::bf16x2_bits_to_float2(xv.x), common::bf16x2_bits_to_float2(xv.y),
                        common::bf16x2_bits_to_float2(xv.z), common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[t] = fmaf(wf[j].x, xf[j].x, acc[t]);
                        acc[t] = fmaf(wf[j].y, xf[j].y, acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float sum = common::warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    const std::int64_t out_idx =
                        (std::int64_t(b_row) * Tokens + t) * kHeads + head;
                    if (is_b)
                        ctrl.beta[out_idx] = common::sigmoid(sum);
                    else
                        ctrl.g[out_idx] =
                            -expf(ctrl.a_log[head]) * common::softplus(sum + ctrl.dt_bias[head]);
                }
            }
        }
        return;
    }

    __shared__ float partial[kWarps][kSlotTokens * 32];
    __shared__ std::uint16_t s_max[kWarps][kSlotTokens];
    __shared__ std::uint8_t s_bad[kWarps][kSlotTokens];
    __shared__ unsigned s_row_fb_mask[kSlotTokens];
    if (tid < local_tokens) s_row_fb_mask[tid] = 0u;

    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) ? 4 : 0);

    bool thread_fb = false;
    {
        const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[Tiles][8]{};
        unsigned tok_bad[Tiles]{};
        unsigned tok_max[Tiles]{};

        constexpr int kChunks        = kInputRows / 16; // 128
        constexpr int kChunksPerWarp = kChunks / kWarps; // 32
        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_row, kInputRows);

        constexpr int kBatch = 2;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;
        uint4 cur0          = __ldcs(cp);
        uint4 cur1          = __ldcs(cp + 32);
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 nxt0{}, nxt1{};
            if (cb + kBatch < end) {
                nxt0 = __ldcs(cp + 2 * 32);
                nxt1 = __ldcs(cp + 3 * 32);
            }
            const uint4 cw[kBatch]{cur0, cur1};
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
                const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                for (int ti = 0; ti < Tiles; ++ti) {
                    const int ltok = ti * 8 + r;
                    uint4 raw[2]{};
                    if (ltok < local_tokens) {
                        const auto* source = x_base + std::int64_t(ltok) * kInputRows + (cb + u) * 16;
                        raw[0]             = gdn_bf16_u4_to_fp16_u4_scaled64(
                            __ldg(reinterpret_cast<const uint4*>(source)), tok_bad[ti],
                            tok_max[ti]);
                        raw[1] = gdn_bf16_u4_to_fp16_u4_scaled64(
                            __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_bad[ti],
                            tok_max[ti]);
                    }
                    const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                    for (int j = 0; j < 8; j += 2)
                        volta_qpn_mma(c[ti], av[j], av[j + 1], bv[j], bv[j + 1]);
                }
            }
            cur0 = nxt0;
            cur1 = nxt1;
            cp += kBatch * 32;
        }
        volta_qpn_propagate_fp8_nan<Tiles>(weight_nan, lane, qp, c);

#pragma unroll
        for (int ti = 0; ti < Tiles; ++ti) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ltok  = ti * 8 + token;
                partial[warp][ltok * 32 + qp * 8 + col] = c[ti][i];
            }
            if (qp == 0) {
                s_bad[warp][ti * 8 + r] = (tok_bad[ti] & 0x80008000u) != 0u ? 1u : 0u;
                s_max[warp][ti * 8 + r] = static_cast<std::uint16_t>(tok_max[ti]);
            }
        }
        __syncthreads();

        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            float value = 0.0f, abs_p = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float pw = partial[w][e];
                value += pw;
                abs_p += fabsf(pw);
            }
            const int ltok = e >> 5;
            const int lrow = e & 31;
            const unsigned any_under =
                s_bad[0][ltok] | s_bad[1][ltok] | s_bad[2][ltok] | s_bad[3][ltok];
            const unsigned mx =
                max(max(unsigned(s_max[0][ltok]), unsigned(s_max[1][ltok])),
                    max(unsigned(s_max[2][ltok]), unsigned(s_max[3][ltok])));
            const int row     = int(blockIdx.x) * 32 + lrow;
            const float wf    = volta_weight_factor(p, row);
            const float val   = value * 4.0f * wf;
            const float c_err = any_under != 0u ? (4.28e-4f * fabsf(wf)) : 0.0f;
            const float ebnd  = (64.0f * 6.0e-8f) * fabsf(wf) *
                                   (4.0f * abs_p + 448.0f * __uint_as_float(mx << 16)) +
                               c_err;
            const bool bad_el = (mx >= 0x4480u) || !isfinite(val) || !isfinite(ebnd) ||
                                (ebnd > 0.0025f * fmaxf(fabsf(val), 1.0f));
            if (__builtin_expect(bad_el, false)) {
                atomicOr(&s_row_fb_mask[ltok], 1u << lrow);
                thread_fb = true;
            }
            partial[0][e] = val;
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int e = warp; e < local_tokens * 32; e += kWarps) {
            if ((s_row_fb_mask[e >> 5] & (1u << (e & 31))) == 0u) continue;
            const int row  = int(blockIdx.x) * 32 + (e & 31);
            const auto* xt = x_base + std::int64_t(e >> 5) * kInputRows;
            double value   = 0.0;
            for (int k = lane; k < kInputRows; k += 32) {
                value = fma(static_cast<double>(__bfloat162float(xt[k])),
                            static_cast<double>(volta_weight(p, row, k)), value);
            }
            value = gdn_warp_reduce_sum_f64(value) *
                    static_cast<double>(volta_weight_factor(p, row));
            if (lane == 0) partial[0][e] = static_cast<float>(value);
        }
        __syncthreads();
    }

    for (int lb = warp; lb < local_batches; lb += kWarps) {
        const int b_row = b0 + lb;
        const int row   = int(blockIdx.x) * 32 + lane;
        float vals[Tokens];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) vals[t] = partial[0][(lb * Tokens + t) * 32 + lane];
        if (row < kChannels) {
            auto c_ep      = conv;
            c_ep.batch_row = b_row;
            c_ep.store<Tokens>(row, vals);
        } else {
            const int z_row = row - kChannels;
            auto* z_dst     = z_base + std::int64_t(b_row) * Tokens * kValueRows + z_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                z_dst[std::int64_t(t) * kValueRows] = __float2bfloat16_rn(vals[t]);
        }
    }
}

template <int Tokens, int Tiles, class Publish>
void ensure_batched_smem_carveout(cudaStream_t stream) {
    if constexpr (Tiles < 4) {
        (void)stream;
        return;
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
        static std::atomic<std::uint64_t> configured_mask{0u};
        const std::uint64_t bit = std::uint64_t(1) << dev;
        if ((configured_mask.load(std::memory_order_acquire) & bit) != 0u) return;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
            status != cudaStreamCaptureStatusNone) {
            return;
        }
        if (cudaFuncSetAttribute(volta_gdn_qpn_conv_control_batched_kernel<Tokens, Tiles, Publish>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
            configured_mask.fetch_or(bit, std::memory_order_release);
        }
    }
}

template <int Tokens, class Publish>
void launch_typed(const Tensor& x, const Weight& input_weight, const Tensor& conv_weight,
                  ConstStateFieldView source, const Tensor& valid, GdnConvOutputs out,
                  const ControlOperands& ctrl, Publish publish, int batch_rows,
                  cudaStream_t stream) {
    VoltaPackedFp8 p{fp8_a16_operands(x.view({kInputRows, Tokens * batch_rows}), input_weight)};
    auto conv_out = make_gdn_conv_output<GdnConvGeometry<kValueRows>, Tokens>(
        conv_weight, source, valid, out.query, out.key, out.value, out.z, publish);
    if (batch_rows == 1) {
        const dim3 grid(kFp8Blocks + kCtrlBlocks, 1u);
        volta_gdn_qpn_conv_control_kernel<Tokens, Publish>
            <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv_out.conv, conv_out.z);
    } else {
        const int total_tokens = batch_rows * Tokens;
        const auto launch_batched = [&]<int Tiles>() {
            constexpr int kBatchChunk = (Tiles * 8) / Tokens;
            ensure_batched_smem_carveout<Tokens, Tiles, Publish>(stream);
            const dim3 grid(kFp8Blocks + kCtrlBlocks,
                            static_cast<unsigned>((batch_rows + kBatchChunk - 1) / kBatchChunk));
            volta_gdn_qpn_conv_control_batched_kernel<Tokens, Tiles, Publish>
                <<<grid, kWarps * 32, 0, stream>>>(p, ctrl, conv_out.conv, conv_out.z, batch_rows);
        };
        if constexpr (Tokens <= 4) {
            if (total_tokens <= 8) {
                launch_batched.template operator()<1>();
            } else if (total_tokens <= 16) {
                launch_batched.template operator()<2>();
            } else {
                launch_batched.template operator()<4>();
            }
        } else {
            if (total_tokens <= 16) {
                launch_batched.template operator()<2>();
            } else {
                launch_batched.template operator()<4>();
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_qpn_conv_control(const Tensor& x, const Weight& input_weight, const Tensor& conv,
                             ConstStateFieldView source, GdnConvDestination destination,
                             const Tensor& valid, GdnConvOutputs out,
                             const gdn_control::Weights& control_weights, GdnConvControl control,
                             gdn_input::Batch batch, cudaStream_t stream) {
    const auto* a_w = static_cast<const __nv_bfloat16*>(control_weights.first->qdata);
    const auto* b_w = control_weights.second
                          ? static_cast<const __nv_bfloat16*>(control_weights.second->qdata)
                          : (a_w + std::int64_t(kHeads) * kInputRows);
    const ControlOperands ctrl{a_w,
                               b_w,
                               static_cast<const float*>(control.a_log.data),
                               static_cast<const float*>(control.dt_bias.data),
                               static_cast<float*>(control.out.g.data),
                               static_cast<float*>(control.out.beta.data)};

    if (auto* state = std::get_if<StateFieldView>(&destination)) {
        const gdn_input::HistoryDestination dst{
            state->records.storage.data,
            static_cast<const std::int64_t*>(state->records.byte_offsets.data), nullptr,
            state->field.tensor.region.offset, 0};
        launch_typed<1>(x, input_weight, conv, source, valid, out, ctrl,
                        make_snapshot_history_publish(dst, kChannels), batch.rows, stream);
        return;
    }

    const RecordColumnPublish publish{
        static_cast<__nv_bfloat16*>(std::get<Tensor>(destination).data), kChannels, batch.tokens};
    const auto dispatch = [&]<int T>() {
        launch_typed<T>(x, input_weight, conv, source, valid, out, ctrl, publish, batch.rows,
                        stream);
    };
    switch (batch.tokens) {
    case 2:
        return dispatch.template operator()<2>();
    case 3:
        return dispatch.template operator()<3>();
    case 4:
        return dispatch.template operator()<4>();
    case 5:
        return dispatch.template operator()<5>();
    case 6:
        return dispatch.template operator()<6>();
    case 7:
        return dispatch.template operator()<7>();
    case 8:
        return dispatch.template operator()<8>();
    default:
        throw std::logic_error("volta_gdn_qpn_conv_control: unsupported token count");
    }
}

} // namespace ninfer::ops::detail::gdn_v100
