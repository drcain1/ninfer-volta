#include "ops/moe/kernels/cuda/block_scaled/nvfp4/v100/h2048_i512_e256_k8.h"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/moe/routed_swiglu/cuda/v100_softcap_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden;       // 2048
constexpr int I = Shape::intermediate; // 512
constexpr int E = Shape::experts;      // 256
constexpr int K = Shape::top_k;        // 8

namespace nvfp4  = block_scaled::nvfp4;
namespace common = ninfer::ops::common;
namespace v100   = ninfer::ops::detail::moe_routed::v100_softcap;

using v100::fp8_pair_to_half2;
using v100::inverse_pow2;
using v100::nvfp4_word_to_half2x4;

__device__ __forceinline__ float scale_by_divisor(float val, float inv_scale, float divisor) {
    const float f = inv_scale / divisor;
    if (__builtin_expect(isfinite(f) && f != 0.0f, true)) return val * f;
    return static_cast<float>((static_cast<double>(val) * static_cast<double>(inv_scale)) /
                              static_cast<double>(divisor));
}

__device__ __forceinline__ float scale_down_val(float val, float inv_scale, float divisor,
                                                float coeff) {
    const float f = (inv_scale * coeff) / divisor;
    if (__builtin_expect(isfinite(f) && f != 0.0f, true)) return val * f;
    return static_cast<float>(
        (static_cast<double>(val) * static_cast<double>(inv_scale) * static_cast<double>(coeff)) /
        static_cast<double>(divisor));
}

__device__ __forceinline__ bool expert_active(ExpertSubsetKind subset, const int* mask,
                                              ExpertMatrixDeviceView gate_up,
                                              ExpertMatrixDeviceView down, int expert) {
    return expert >= 0 && expert_in_subset(subset, mask, expert) &&
           nvfp4::resolve<true>(gate_up, expert).codes != nullptr &&
           nvfp4::resolve<true>(down, expert).codes != nullptr;
}

__device__ __forceinline__ float dot_bf16_k16_fast(float sum, unsigned word0, unsigned word1,
                                                   std::uint8_t scale_code, uint4 x0, uint4 x1) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(word0, sc, w0);
    nvfp4_word_to_half2x4(word1, sc, w1);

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

__device__ __forceinline__ float dot_fp32_k16_fast(float sum, uint2 packed, std::uint8_t scale_code,
                                                   const float4 (&x)[4]) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(packed.x, sc, w0);
    nvfp4_word_to_half2x4(packed.y, sc, w1);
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

__device__ __forceinline__ void dot_fp16_k16_nvfp4_x2(float& s0, float& s1, bool has_second,
                                                      unsigned word0, unsigned word1,
                                                      std::uint8_t scale_code, uint4 a0, uint4 a1,
                                                      uint4 b0, uint4 b1) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(word0, sc, w0);
    nvfp4_word_to_half2x4(word1, sc, w1);
    const auto* x0 = reinterpret_cast<const half2*>(&a0);
    const auto* x1 = reinterpret_cast<const half2*>(&a1);
    const auto* y0 = reinterpret_cast<const half2*>(&b0);
    const auto* y1 = reinterpret_cast<const half2*>(&b1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __half22float2(w0[j]);
        const float2 xf = __half22float2(x0[j]);
        s0              = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, s0));
        if (has_second) {
            const float2 yf = __half22float2(y0[j]);
            s1              = fmaf(wf.x, yf.x, fmaf(wf.y, yf.y, s1));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __half22float2(w1[j]);
        const float2 xf = __half22float2(x1[j]);
        s0              = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, s0));
        if (has_second) {
            const float2 yf = __half22float2(y1[j]);
            s1              = fmaf(wf.x, yf.x, fmaf(wf.y, yf.y, s1));
        }
    }
}

__device__ __forceinline__ void decode_nvfp4_k32_to_smem(half* dst, uint4 w4, std::uint16_t sc16) {
    const half2 sc0 = fp8_pair_to_half2(sc16 & 255u, sc16 & 255u);
    const half2 sc1 = fp8_pair_to_half2((sc16 >> 8) & 255u, (sc16 >> 8) & 255u);
    __align__(16) half2 h0[4], h1[4], h2[4], h3[4];
    nvfp4_word_to_half2x4(w4.x, sc0, h0);
    nvfp4_word_to_half2x4(w4.y, sc0, h1);
    nvfp4_word_to_half2x4(w4.z, sc1, h2);
    nvfp4_word_to_half2x4(w4.w, sc1, h3);
    *reinterpret_cast<uint4*>(dst)      = *reinterpret_cast<const uint4*>(h0);
    *reinterpret_cast<uint4*>(dst + 8)  = *reinterpret_cast<const uint4*>(h1);
    *reinterpret_cast<uint4*>(dst + 16) = *reinterpret_cast<const uint4*>(h2);
    *reinterpret_cast<uint4*>(dst + 24) = *reinterpret_cast<const uint4*>(h3);
}

// ---------- Decode T == 1 Direct Coalesced Vector Gate + Down ----------

__global__ __launch_bounds__(256) void vector_gate_t1(const __nv_bfloat16* __restrict__ x,
                                                      ExpertMatrixDeviceView gate_up_bank,
                                                      ExpertMatrixDeviceView down_bank,
                                                      const int* __restrict__ ids,
                                                      ExpertSubsetKind subset,
                                                      const int* __restrict__ mask,
                                                      TokenValidity validity,
                                                      float* __restrict__ activation) {
    if (!validity.contains(0)) return;
    const int route  = int(blockIdx.y);
    const int expert = ids[route];
    if (!expert_active(subset, mask, gate_up_bank, down_bank, expert)) return;
    const auto weight = nvfp4::resolve<true>(gate_up_bank, expert);

    constexpr int warps     = 8;
    constexpr int x_vectors = H / 8; // 256
    __shared__ uint4 input[x_vectors];
    input[threadIdx.x] = __ldg(reinterpret_cast<const uint4*>(x) + threadIdx.x);
    __syncthreads();

    const int row  = int(blockIdx.x) * warps + int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) & 31;
    const auto* g_row = weight.codes + std::int64_t(row) * (H / 2);
    const auto* u_row = weight.codes + std::int64_t(row + I) * (H / 2);

    float gate = 0.0f, up = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int g2           = p * 32 + lane; // 0..63 pairs of 16
        const uint4 gw         = __ldcs(reinterpret_cast<const uint4*>(g_row + g2 * 16));
        const std::uint16_t gs = __ldcs(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(row, g2 * 2, H)));
        const uint4 uw         = __ldcs(reinterpret_cast<const uint4*>(u_row + g2 * 16));
        const std::uint16_t us = __ldcs(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(row + I, g2 * 2, H)));

        const uint4 a0 = input[g2 * 4 + 0];
        const uint4 a1 = input[g2 * 4 + 1];
        const uint4 a2 = input[g2 * 4 + 2];
        const uint4 a3 = input[g2 * 4 + 3];

        gate = dot_bf16_k16_fast(gate, gw.x, gw.y, gs & 255u, a0, a1);
        gate = dot_bf16_k16_fast(gate, gw.z, gw.w, (gs >> 8) & 255u, a2, a3);
        up   = dot_bf16_k16_fast(up, uw.x, uw.y, us & 255u, a0, a1);
        up   = dot_bf16_k16_fast(up, uw.z, uw.w, (us >> 8) & 255u, a2, a3);
    }
    gate = scale_by_divisor(common::warp_reduce_sum(gate), 1.0f, weight.divisor);
    up   = scale_by_divisor(common::warp_reduce_sum(up), 1.0f, weight.divisor);
    if (!lane) activation[route * I + row] = common::silu(gate) * up;
}

template <int Rows, class Output>
__global__ __launch_bounds__(K * 32) void vector_down_t1(
    const float* __restrict__ activation, ExpertMatrixDeviceView gate_up_bank,
    ExpertMatrixDeviceView down_bank, const int* __restrict__ ids,
    const float* __restrict__ coefficients, ExpertSubsetKind subset, const int* __restrict__ mask,
    const __nv_bfloat16* __restrict__ shared_out, const float* __restrict__ shared_beta,
    Output destination) {
    __shared__ float values[K][Rows];
    const int route = int(threadIdx.x) / 32;
    const int lane  = int(threadIdx.x) & 31;
    const bool live = destination.is_live(0);

    float sums[Rows]{};
    if (live) {
        const int expert = ids[route];
        if (expert_active(subset, mask, gate_up_bank, down_bank, expert)) {
            const auto weight = nvfp4::resolve<true>(down_bank, expert);
            // I = 512 => 32 groups of 16 => exact 1 group per lane!
            const float* xp = activation + route * I + lane * 16;
            const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp)),
                                __ldg(reinterpret_cast<const float4*>(xp + 4)),
                                __ldg(reinterpret_cast<const float4*>(xp + 8)),
                                __ldg(reinterpret_cast<const float4*>(xp + 12))};
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int row   = int(blockIdx.x) * Rows + r;
                const auto code = __ldcs(reinterpret_cast<const uint2*>(
                    weight.codes + std::int64_t(row) * (I / 2) + lane * 8));
                const auto sc =
                    __ldcs(weight.scales + common::nvfp4_scale_byte_offset(row, lane, I));
                sums[r] = dot_fp32_k16_fast(sums[r], code, sc, src);
            }
            const float coeff = coefficients[route];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                sums[r] = scale_down_val(common::warp_reduce_sum(sums[r]), 1.0f, weight.divisor,
                                         coeff);
            }
        }
    }
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) values[route][r] = sums[r];
    }
    __syncthreads();

    if (int(threadIdx.x) < Rows) {
        const int row = int(blockIdx.x) * Rows + int(threadIdx.x);
        float result  = 0.0f;
        if (live) {
#pragma unroll
            for (int j = 0; j < K; ++j) result += values[j][threadIdx.x];
            if (shared_out) result = fmaf(shared_beta[0], __bfloat162float(shared_out[row]), result);
        }
        destination.store(row, destination.initial(row, live) + result, live);
    }
}

// ---------- Expert Grouping (respects TokenValidity, ExpertSubset, absent experts) ----------

__global__ void group_small(const int* __restrict__ ids, ExpertSubsetKind subset,
                            const int* __restrict__ mask, ExpertMatrixDeviceView gate_up,
                            ExpertMatrixDeviceView down, TokenValidity validity,
                            grouped::Groups groups, int assignments, int columns) {
    __shared__ int counts[E], scan[E / 32], ranks[K * kSingleBlock];
    const int e = int(threadIdx.x);
    counts[e]   = 0;
    __syncthreads();
    for (int a = e; a < assignments; a += E) {
        const int token  = a / K;
        const int expert = validity.contains(token) ? ids[a] : -1;
        ranks[a]         = expert_active(subset, mask, gate_up, down, expert)
                               ? atomicAdd(counts + expert, 1)
                               : -1;
    }
    __syncthreads();
    v100::publish_groups<E>(groups, counts[e], columns, scan);
    __syncthreads();
    for (int a = e; a < assignments; a += E) {
        if (ranks[a] >= 0) {
            const int expert                                      = ids[a];
            groups.assignments[groups.offsets[expert] + ranks[a]] = a;
        }
    }
}

__global__ void count_routes(const int* __restrict__ ids, ExpertSubsetKind subset,
                             const int* __restrict__ mask, ExpertMatrixDeviceView gate_up,
                             ExpertMatrixDeviceView down, TokenValidity validity,
                             int* __restrict__ counts, int assignments) {
    __shared__ int local[E];
    local[threadIdx.x] = 0;
    __syncthreads();
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a < assignments) {
        const int token = a / K;
        if (validity.contains(token)) {
            const int e = ids[a];
            if (expert_active(subset, mask, gate_up, down, e)) atomicAdd(local + e, 1);
        }
    }
    __syncthreads();
    const int count = local[threadIdx.x];
    if (count) atomicAdd(counts + threadIdx.x, count);
}

__global__ void scan_routes(grouped::Groups groups, int columns) {
    __shared__ int scan[E / 32];
    v100::publish_groups<E>(groups, groups.counts[threadIdx.x], columns, scan);
}

__global__ void pack_routes(const int* __restrict__ ids, ExpertSubsetKind subset,
                            const int* __restrict__ mask, ExpertMatrixDeviceView gate_up,
                            ExpertMatrixDeviceView down, TokenValidity validity,
                            grouped::Groups groups, int assignments) {
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a >= assignments) return;
    if (!validity.contains(a / K)) return;
    const int e = ids[a];
    if (expert_active(subset, mask, gate_up, down, e)) {
        const int packed           = atomicAdd(groups.cursors + e, 1);
        groups.assignments[packed] = a;
    }
}

// ---------- Grouped Decode 2 <= T <= 64 (count<=2 coalesced + count>=3 barrier-free HMMA) ----------

__global__ __launch_bounds__(128, 4) void grouped_gate_up_decode_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, float* __restrict__ product_fp32) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = I / 16; // 32 tiles of 16 (gate+up = 32 rows/CTA)
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);

    __shared__ float partial[4][TileCols * 32];
    __shared__ int s_tokens[TileCols];
    __shared__ int s_packed[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(TileCols, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < TileCols) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int tok    = groups.assignments[packed] / K;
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

        // Fast 100%-coalesced 128B (4x32B sector) path for count <= 2:
        if (count <= 2 && s_fb[0] == 0u && (count == 1 || s_fb[1] == 0u)) {
            const bool has2  = (count == 2);
            const int row_in = tid >> 3; // 0..15 gate+up pairs
            const int sub    = tid & 7;  // 8 consecutive lanes = 128B coalesced __ldcs
            const int out_r  = row_tile * 16 + row_in;
            const auto* x0 =
                reinterpret_cast<const uint4*>(x_fp16 + std::int64_t(s_tokens[0]) * H);
            const auto* x1 =
                has2 ? reinterpret_cast<const uint4*>(x_fp16 + std::int64_t(s_tokens[1]) * H)
                     : nullptr;
            const auto* g_code_row = weight.codes + std::int64_t(out_r) * (H / 2);
            const auto* u_code_row = weight.codes + std::int64_t(out_r + I) * (H / 2);
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

#pragma unroll 4
            for (int iter = 0; iter < (H / 32) / 8; ++iter) { // 8 exact 128B iterations
                const int g2           = iter * 8 + sub;
                const uint4 gw         = __ldcs(reinterpret_cast<const uint4*>(g_code_row + g2 * 16));
                const std::uint16_t gs = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    weight.scales + common::nvfp4_scale_byte_offset(out_r, g2 * 2, H)));
                const uint4 uw         = __ldcs(reinterpret_cast<const uint4*>(u_code_row + g2 * 16));
                const std::uint16_t us = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    weight.scales + common::nvfp4_scale_byte_offset(out_r + I, g2 * 2, H)));

                const uint4 a0 = __ldg(x0 + g2 * 4 + 0);
                const uint4 a1 = __ldg(x0 + g2 * 4 + 1);
                const uint4 a2 = __ldg(x0 + g2 * 4 + 2);
                const uint4 a3 = __ldg(x0 + g2 * 4 + 3);
                uint4 b0{}, b1{}, b2{}, b3{};
                if (has2) {
                    b0 = __ldg(x1 + g2 * 4 + 0);
                    b1 = __ldg(x1 + g2 * 4 + 1);
                    b2 = __ldg(x1 + g2 * 4 + 2);
                    b3 = __ldg(x1 + g2 * 4 + 3);
                }
                dot_fp16_k16_nvfp4_x2(g0, g1, has2, gw.x, gw.y, gs & 255u, a0, a1, b0, b1);
                dot_fp16_k16_nvfp4_x2(g0, g1, has2, gw.z, gw.w, (gs >> 8) & 255u, a2, a3, b2, b3);
                dot_fp16_k16_nvfp4_x2(u0, u1, has2, uw.x, uw.y, us & 255u, a0, a1, b0, b1);
                dot_fp16_k16_nvfp4_x2(u0, u1, has2, uw.z, uw.w, (us >> 8) & 255u, a2, a3, b2, b3);
            }
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                g0 += __shfl_xor_sync(0xffffffffu, g0, off, 8);
                u0 += __shfl_xor_sync(0xffffffffu, u0, off, 8);
                if (has2) {
                    g1 += __shfl_xor_sync(0xffffffffu, g1, off, 8);
                    u1 += __shfl_xor_sync(0xffffffffu, u1, off, 8);
                }
            }
            if (sub == 0) {
                g0 = scale_by_divisor(g0, s_inv_scale[0], weight.divisor);
                u0 = scale_by_divisor(u0, s_inv_scale[0], weight.divisor);
                product_fp32[std::int64_t(s_packed[0]) * I + out_r] = common::silu(g0) * u0;
                if (has2) {
                    g1 = scale_by_divisor(g1, s_inv_scale[1], weight.divisor);
                    u1 = scale_by_divisor(u1, s_inv_scale[1], weight.divisor);
                    product_fp32[std::int64_t(s_packed[1]) * I + out_r] = common::silu(g1) * u1;
                }
            }
            __syncthreads();
            continue;
        }

        // count >= 3 (or fallback): barrier-free L1-cached X + uint4 __ldcs Volta HMMA.884.
        const int local_row    = qp * 8 + r;
        const int weight_row   = row_tile * 16 + (local_row & 15) + ((local_row >> 4) * I);
        const auto* x_h2       = reinterpret_cast<const uint4*>(x_fp16);
        constexpr int x_stride = H / 8;
        const auto* w_code_row = weight.codes + std::int64_t(weight_row) * (H / 2);
        const auto* x_tok_ptr  = r < count ? (x_h2 + std::int64_t(s_tokens[r]) * x_stride) : nullptr;

        float c[8]{};
        constexpr int pairs_k  = H / 32;      // 64 pairs of 16
        constexpr int per_warp = pairs_k / 4; // 16

#pragma unroll 2
        for (int ch = 0; ch < per_warp; ++ch) {
            const int gp           = ch * 4 + warp;
            const uint4 w4         = __ldcs(reinterpret_cast<const uint4*>(w_code_row + gp * 16));
            const std::uint16_t sc = __ldcs(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(weight_row, gp * 2, H)));
            const auto run_g = [&](unsigned wa, unsigned wb, std::uint8_t sc_code, int g_idx) {
                const half2 s2 = fp8_pair_to_half2(sc_code, sc_code);
                half2 b0[4], b1[4];
                nvfp4_word_to_half2x4(wa, s2, b0);
                nvfp4_word_to_half2x4(wb, s2, b1);
                const auto* bv0 = reinterpret_cast<const unsigned*>(b0);
                const auto* bv1 = reinterpret_cast<const unsigned*>(b1);
                uint4 a0{}, a1{};
                if (x_tok_ptr) {
                    a0 = __ldg(x_tok_ptr + g_idx * 2);
                    a1 = __ldg(x_tok_ptr + g_idx * 2 + 1);
                }
                volta_qpn_mma(c, a0.x, a0.y, bv0[0], bv0[1]);
                volta_qpn_mma(c, a0.z, a0.w, bv0[2], bv0[3]);
                volta_qpn_mma(c, a1.x, a1.y, bv1[0], bv1[1]);
                volta_qpn_mma(c, a1.z, a1.w, bv1[2], bv1[3]);
            };
            run_g(w4.x, w4.y, sc & 255u, gp * 2);
            run_g(w4.z, w4.w, (sc >> 8) & 255u, gp * 2 + 1);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx                              = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx                              = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
        }
        __syncthreads();

        for (int e = tid; e < count * 16; e += 128) {
            const int col    = e / 16;
            const int row_in = e % 16;
            const int out_r  = row_tile * 16 + row_in;
            float gate_val = 0.0f, up_val = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const auto* xb = x_bf16 + std::int64_t(s_tokens[col]) * H;
                for (int g = 0; g < H / 16; ++g) {
                    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16));
                    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16 + 8));
                    const uint2 gw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r) * (H / 2) + g * 8));
                    const auto gs =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, H));
                    gate_val       = dot_bf16_k16_fast(gate_val, gw.x, gw.y, gs, x0, x1);
                    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r + I) * (H / 2) + g * 8));
                    const auto us =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r + I, g, H));
                    up_val = dot_bf16_k16_fast(up_val, uw.x, uw.y, us, x0, x1);
                }
                gate_val = scale_by_divisor(gate_val, 1.0f, weight.divisor);
                up_val   = scale_by_divisor(up_val, 1.0f, weight.divisor);
            } else {
                const int base_e = col * 32 + row_in;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    gate_val += partial[w][base_e];
                    up_val += partial[w][base_e + 16];
                }
                gate_val = scale_by_divisor(gate_val, s_inv_scale[col], weight.divisor);
                up_val   = scale_by_divisor(up_val, s_inv_scale[col], weight.divisor);
            }
            product_fp32[std::int64_t(s_packed[col]) * I + out_r] = common::silu(gate_val) * up_val;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 4) void grouped_down_decode_v100(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = H / 32; // 64 tiles of 32 rows
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);

    __shared__ float partial[4][TileCols * 32];
    __shared__ int s_packed[TileCols];
    __shared__ int s_tokens[TileCols];
    __shared__ float s_coeff[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(TileCols, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < TileCols) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int assign = groups.assignments[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = assign / K;
                s_coeff[tid]     = coefficients[assign];
                s_inv_scale[tid] = inverse_pow2(prod_scale[packed]);
                s_fb[tid]        = prod_fallback[packed];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_coeff[tid]     = 0.0f;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        if (count <= 2 && s_fb[0] == 0u && (count == 1 || s_fb[1] == 0u)) {
            const bool has2  = (count == 2);
            const int row_in = tid >> 2; // 0..31
            const int sub    = tid & 3;  // 4 consecutive lanes = 64B coalesced __ldcs
            const int out_r  = row_tile * 32 + row_in;
            const auto* x0 =
                reinterpret_cast<const uint4*>(prod_fp16 + std::int64_t(s_packed[0]) * I);
            const auto* x1 =
                has2 ? reinterpret_cast<const uint4*>(prod_fp16 + std::int64_t(s_packed[1]) * I)
                     : nullptr;
            const auto* w_code_row = weight.codes + std::int64_t(out_r) * (I / 2);
            float v0 = 0.0f, v1 = 0.0f;

#pragma unroll
            for (int iter = 0; iter < (I / 32) / 4; ++iter) { // 4 exact 64B iterations
                const int g2           = iter * 4 + sub;
                const uint4 dw         = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g2 * 16));
                const std::uint16_t ds = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    weight.scales + common::nvfp4_scale_byte_offset(out_r, g2 * 2, I)));

                const uint4 a0 = __ldg(x0 + g2 * 4 + 0);
                const uint4 a1 = __ldg(x0 + g2 * 4 + 1);
                const uint4 a2 = __ldg(x0 + g2 * 4 + 2);
                const uint4 a3 = __ldg(x0 + g2 * 4 + 3);
                uint4 b0{}, b1{}, b2{}, b3{};
                if (has2) {
                    b0 = __ldg(x1 + g2 * 4 + 0);
                    b1 = __ldg(x1 + g2 * 4 + 1);
                    b2 = __ldg(x1 + g2 * 4 + 2);
                    b3 = __ldg(x1 + g2 * 4 + 3);
                }
                dot_fp16_k16_nvfp4_x2(v0, v1, has2, dw.x, dw.y, ds & 255u, a0, a1, b0, b1);
                dot_fp16_k16_nvfp4_x2(v0, v1, has2, dw.z, dw.w, (ds >> 8) & 255u, a2, a3, b2, b3);
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2, 4);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1, 4);
            if (has2) {
                v1 += __shfl_xor_sync(0xffffffffu, v1, 2, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 1, 4);
            }
            if (sub == 0) {
                v0 = scale_down_val(v0, s_inv_scale[0], weight.divisor, s_coeff[0]);
                atomicAdd(routed_sum + std::int64_t(s_tokens[0]) * H + out_r, v0);
                if (has2) {
                    v1 = scale_down_val(v1, s_inv_scale[1], weight.divisor, s_coeff[1]);
                    atomicAdd(routed_sum + std::int64_t(s_tokens[1]) * H + out_r, v1);
                }
            }
            __syncthreads();
            continue;
        }

        const int weight_row   = row_tile * 32 + qp * 8 + r;
        const auto* a_h2       = reinterpret_cast<const uint4*>(prod_fp16);
        constexpr int a_stride = I / 8;
        const auto* w_code_row = weight.codes + std::int64_t(weight_row) * (I / 2);
        const auto* a_tok_ptr  = r < count ? (a_h2 + std::int64_t(s_packed[r]) * a_stride) : nullptr;

        float c[8]{};
        constexpr int pairs_k  = I / 32;      // 16 pairs of 16
        constexpr int per_warp = pairs_k / 4; // 4

#pragma unroll
        for (int ch = 0; ch < per_warp; ++ch) {
            const int gp           = ch * 4 + warp;
            const uint4 w4         = __ldcs(reinterpret_cast<const uint4*>(w_code_row + gp * 16));
            const std::uint16_t sc = __ldcs(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(weight_row, gp * 2, I)));
            const auto run_g = [&](unsigned wa, unsigned wb, std::uint8_t sc_code, int g_idx) {
                const half2 s2 = fp8_pair_to_half2(sc_code, sc_code);
                half2 b0[4], b1[4];
                nvfp4_word_to_half2x4(wa, s2, b0);
                nvfp4_word_to_half2x4(wb, s2, b1);
                const auto* bv0 = reinterpret_cast<const unsigned*>(b0);
                const auto* bv1 = reinterpret_cast<const unsigned*>(b1);
                uint4 a0{}, a1{};
                if (a_tok_ptr) {
                    a0 = __ldg(a_tok_ptr + g_idx * 2);
                    a1 = __ldg(a_tok_ptr + g_idx * 2 + 1);
                }
                volta_qpn_mma(c, a0.x, a0.y, bv0[0], bv0[1]);
                volta_qpn_mma(c, a0.z, a0.w, bv0[2], bv0[3]);
                volta_qpn_mma(c, a1.x, a1.y, bv1[0], bv1[1]);
                volta_qpn_mma(c, a1.z, a1.w, bv1[2], bv1[3]);
            };
            run_g(w4.x, w4.y, sc & 255u, gp * 2);
            run_g(w4.z, w4.w, (sc >> 8) & 255u, gp * 2 + 1);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx                              = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx                              = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
        }
        __syncthreads();

        for (int e = tid; e < count * 32; e += 128) {
            const int col    = e / 32;
            const int row_in = e % 32;
            const int out_r  = row_tile * 32 + row_in;
            float val        = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const float* xp = prod_fp32 + std::int64_t(s_packed[col]) * I;
                for (int g = 0; g < I / 16; ++g) {
                    const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp + g * 16)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 4)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 8)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 12))};
                    const uint2 dw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r) * (I / 2) + g * 8));
                    const auto ds =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, I));
                    val = dot_fp32_k16_fast(val, dw, ds, src);
                }
                val = scale_down_val(val, 1.0f, weight.divisor, s_coeff[col]);
            } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) val += partial[w][e];
                val = scale_down_val(val, s_inv_scale[col], weight.divisor, s_coeff[col]);
            }
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
        }
        __syncthreads();
    }
}

// ---------- Prefill 2D SMEM-Staged Volta HMMA.884 (BM=128, BN=64, BK=64, 256 threads) ----------

__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, float* __restrict__ product_fp32) {
    constexpr int kBM      = 128; // 64 gate + 64 up rows
    constexpr int kBN      = 64;  // 64 tokens per job
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned)
    constexpr int RowTiles = I / 64;   // 8 tiles
    constexpr int kTiles   = H / kBK;  // 32 exact K-tiles
    constexpr int x_stride = H / 8;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B
    } __shared__ smem;
    __shared__ int s_tokens[kBN];
    __shared__ int s_packed[kBN];
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_jobs = *groups.jobs;
    const int total_work = total_jobs * RowTiles;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 1; // 0: gate (0..63), 1: up (64..127)
    const int warp_n     = warp >> 1;

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;  // 0..1
    const int xt0 = tid >> 3, xk0 = tid & 7;
    const int xt1 = (tid + 256) >> 3, xk1 = (tid + 256) & 7;
    const auto* x_h2 = reinterpret_cast<const uint4*>(x_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int tok    = groups.assignments[packed] / K;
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

        const int g_w_row      = w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + I);
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (H / 2);
        const auto* x_ptr0     = xt0 < count ? (x_h2 + std::int64_t(s_tokens[xt0]) * x_stride) : nullptr;
        const auto* x_ptr1     = xt1 < count ? (x_h2 + std::int64_t(s_tokens[xt1]) * x_stride) : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, H)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + xk0) : uint4{};
        uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + xk1) : uint4{};

        float c[2][2][8]{};
        for (int kt = 0; kt < kTiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.stage.w_s + w_row * kStride + w_half * 32, rw, rs);
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt0 * kStride + xk0 * 8) = rx0;
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt1 * kStride + xk1 * 8) = rx1;
            __syncthreads();

            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                const int nk = (kt + 1) * 8;
                rx0          = x_ptr0 ? __ldg(x_ptr0 + nk + xk0) : uint4{};
                rx1          = x_ptr1 ? __ldg(x_ptr1 + nk + xk1) : uint4{};
            }

#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                uint4 bv[2], av[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int wr = warp_m * 64 + mi * 32 + qp * 8 + r;
                    bv[mi]       = *reinterpret_cast<const uint4*>(smem.stage.w_s + wr * kStride + k8);
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    av[ni]       = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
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
            __syncthreads();
        }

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

        for (int e = tid; e < count * 64; e += 256) {
            const int col    = e >> 6;
            const int row_in = e & 63;
            const int out_r  = row_tile * 64 + row_in;
            float gate_val = 0.0f, up_val = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const auto* xb = x_bf16 + std::int64_t(s_tokens[col]) * H;
                for (int g = 0; g < H / 16; ++g) {
                    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16));
                    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16 + 8));
                    const uint2 gw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r) * (H / 2) + g * 8));
                    const auto gs =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, H));
                    gate_val       = dot_bf16_k16_fast(gate_val, gw.x, gw.y, gs, x0, x1);
                    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r + I) * (H / 2) + g * 8));
                    const auto us =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r + I, g, H));
                    up_val = dot_bf16_k16_fast(up_val, uw.x, uw.y, us, x0, x1);
                }
                gate_val = scale_by_divisor(gate_val, 1.0f, weight.divisor);
                up_val   = scale_by_divisor(up_val, 1.0f, weight.divisor);
            } else {
                gate_val = scale_by_divisor(smem.out_s[col * kBM + row_in], s_inv_scale[col],
                                            weight.divisor);
                up_val   = scale_by_divisor(smem.out_s[col * kBM + row_in + 64], s_inv_scale[col],
                                            weight.divisor);
            }
            product_fp32[std::int64_t(s_packed[col]) * I + out_r] = common::silu(gate_val) * up_val;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_v100(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 64;
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;
    constexpr int RowTiles = H / kBM; // 16 tiles
    constexpr int kTiles   = I / kBK; // 8 exact K-tiles
    constexpr int a_stride = I / 8;

    __shared__ __align__(16) half w_s[kBM * kStride]; // 18,432 B
    __shared__ __align__(16) half x_s[kBN * kStride]; //  9,216 B
    __shared__ int s_packed[kBN];
    __shared__ int s_tokens[kBN];
    __shared__ float s_coeff[kBN];
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_jobs = *groups.jobs;
    const int total_work = total_jobs * RowTiles;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 1;
    const int warp_n     = warp >> 1;

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int xt0 = tid >> 3, xk0 = tid & 7;
    const int xt1 = (tid + 256) >> 3, xk1 = (tid + 256) & 7;
    const auto* a_h2 = reinterpret_cast<const uint4*>(prod_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int assign = groups.assignments[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = assign / K;
                s_coeff[tid]     = coefficients[assign];
                s_inv_scale[tid] = inverse_pow2(prod_scale[packed]);
                s_fb[tid]        = prod_fallback[packed];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_coeff[tid]     = 0.0f;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        const bool any_fb = __syncthreads_or(tid < count && s_fb[tid] != 0u) != 0;

        const int g_w_row      = row_tile * kBM + w_row;
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (I / 2);
        const auto* x_ptr0     = xt0 < count ? (a_h2 + std::int64_t(s_packed[xt0]) * a_stride) : nullptr;
        const auto* x_ptr1     = xt1 < count ? (a_h2 + std::int64_t(s_packed[xt1]) * a_stride) : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, I)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + xk0) : uint4{};
        uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + xk1) : uint4{};

        float c[2][2][8]{};
        for (int kt = 0; kt < kTiles; ++kt) {
            decode_nvfp4_k32_to_smem(w_s + w_row * kStride + w_half * 32, rw, rs);
            *reinterpret_cast<uint4*>(x_s + xt0 * kStride + xk0 * 8) = rx0;
            *reinterpret_cast<uint4*>(x_s + xt1 * kStride + xk1 * 8) = rx1;
            __syncthreads();

            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                const int nk = (kt + 1) * 8;
                rx0          = x_ptr0 ? __ldg(x_ptr0 + nk + xk0) : uint4{};
                rx1          = x_ptr1 ? __ldg(x_ptr1 + nk + xk1) : uint4{};
            }

#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                uint4 bv[2], av[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int wr = warp_m * 64 + mi * 32 + qp * 8 + r;
                    bv[mi]       = *reinterpret_cast<const uint4*>(w_s + wr * kStride + k8);
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    av[ni]       = *reinterpret_cast<const uint4*>(x_s + xr * kStride + k8);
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
                    if (local_t < count && s_fb[local_t] == 0u) {
                        const float val = scale_down_val(c[mi][ni][i], s_inv_scale[local_t],
                                                         weight.divisor, s_coeff[local_t]);
                        atomicAdd(routed_sum + std::int64_t(s_tokens[local_t]) * H +
                                      row_tile * kBM + local_r,
                                  val);
                    }
                }
            }
        }

        if (__builtin_expect(any_fb, false)) {
            for (int e = tid; e < count * kBM; e += 256) {
                const int col = e / kBM;
                if (s_fb[col] == 0u) continue;
                const int out_r = row_tile * kBM + (e % kBM);
                const float* xp = prod_fp32 + std::int64_t(s_packed[col]) * I;
                float val       = 0.0f;
                for (int g = 0; g < I / 16; ++g) {
                    const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp + g * 16)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 4)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 8)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 12))};
                    const uint2 dw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r) * (I / 2) + g * 8));
                    const auto ds =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, I));
                    val = dot_fp32_k16_fast(val, dw, ds, src);
                }
                val = scale_down_val(val, 1.0f, weight.divisor, s_coeff[col]);
                atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
            }
        }
        __syncthreads();
    }
}

// ---------- Vectorized Finalize (routed_sum + optional beta * shared_out -> Output) ----------

template <class Output>
__global__ void finish_routed_shared(const float* __restrict__ routed,
                                     const __nv_bfloat16* __restrict__ shared_out,
                                     const float* __restrict__ shared_beta, Output output,
                                     int elements) {
    const int idx = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 4;
    if (idx >= elements) return;
    const int token = idx / H;
    const bool live = output.is_live(token);

    if (!live) {
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            if (!output.add_residual) {
                common::store_vec(output.data + idx, make_uint2(0u, 0u));
            }
        } else {
            common::store_vec(output.data + idx, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    float4 v = routed ? common::load_vec<float4>(routed + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (shared_out) {
        const float b   = shared_beta[token];
        const auto s_lo = __bfloat1622float2(common::load_vec<__nv_bfloat162>(shared_out + idx));
        const auto s_hi =
            __bfloat1622float2(common::load_vec<__nv_bfloat162>(shared_out + idx + 2));
        v.x = fmaf(b, s_lo.x, v.x);
        v.y = fmaf(b, s_lo.y, v.y);
        v.z = fmaf(b, s_hi.x, v.z);
        v.w = fmaf(b, s_hi.y, v.w);
    }
    if constexpr (std::is_same_v<Output, BfloatResult>) {
        if (output.add_residual) {
            const auto r_lo = __bfloat1622float2(common::load_vec<__nv_bfloat162>(output.data + idx));
            const auto r_hi =
                __bfloat1622float2(common::load_vec<__nv_bfloat162>(output.data + idx + 2));
            v.x += r_lo.x;
            v.y += r_lo.y;
            v.z += r_hi.x;
            v.w += r_hi.y;
        }
        alignas(8) const __nv_bfloat162 packed[2]{__floats2bfloat162_rn(v.x, v.y),
                                                  __floats2bfloat162_rn(v.z, v.w)};
        common::store_vec(output.data + idx, common::load_vec<uint2>(packed));
    } else {
        common::store_vec(output.data + idx, v);
    }
}

void run_shared(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                cudaStream_t stream) {
    Tensor shared_prod = s.shared_product;
    Tensor shared_out  = s.shared_output;
    volta_linear_swiglu(x, term.weights.gate_up.weight, shared_prod, s.shared_gate_scratch, stream);
    volta_linear_projection(shared_prod, term.weights.down.weight, {&shared_out, 1},
                            s.shared_down_scratch, stream);
}

} // namespace

bool launch_decode_control_shared(const Tensor&, const MoeWeights&, const ExpertRoutes&,
                                  const Tensor&, const routing::RouteStorage&, const Storage&,
                                  TokenValidity, CudaExecutionView) {
    return false;
}

void launch(const Tensor& x, const SwiGLUProfile&, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& s, TokenValidity validity,
            CudaExecutionView execution, bool, bool) {
    const auto stream = execution.stream();
    const int tokens  = x.ne[1];

    const __nv_bfloat16* shared_out = nullptr;
    const float* shared_beta        = nullptr;
    if (shared) {
        run_shared(x, *shared, s, stream);
        shared_out  = static_cast<const __nv_bfloat16*>(s.shared_output.data);
        shared_beta = static_cast<const float*>(shared->coefficients.data);
    }

    if (subset.kind == ExpertSubsetKind::None) {
        with_output(
            destination, mode,
            [&](auto output) {
                const int elements = tokens * H;
                finish_routed_shared<<<(elements / 4 + 255) / 256, 256, 0, stream>>>(
                    nullptr, shared_out, shared_beta, output, elements);
            },
            validity);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const auto* input        = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);

    if (tokens == kDecode) {
        vector_gate_t1<<<dim3(I / 8, K), 256, 0, stream>>>(
            input, experts.bank.gate_up, experts.bank.down, ids, subset.kind, mask, validity,
            s.activation_fp32);
        with_output(
            destination, mode,
            [&](auto output) {
                constexpr int rows = 4;
                vector_down_t1<rows><<<dim3(H / rows, 1), K * 32, 0, stream>>>(
                    s.activation_fp32, experts.bank.gate_up, experts.bank.down, ids, coefficients,
                    subset.kind, mask, shared_out, shared_beta, output);
            },
            validity);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int assignments = K * tokens;
    const int cols        = job_columns(tokens);
    const auto& g         = s.experts.groups;
    if (tokens <= kSingleBlock) {
        group_small<<<1, E, 0, stream>>>(ids, subset.kind, mask, experts.bank.gate_up,
                                         experts.bank.down, validity, g, assignments, cols);
    } else {
        CUDA_CHECK(cudaMemsetAsync(g.counts, 0, E * sizeof(int), stream));
        count_routes<<<(assignments + E - 1) / E, E, 0, stream>>>(
            ids, subset.kind, mask, experts.bank.gate_up, experts.bank.down, validity, g.counts,
            assignments);
        scan_routes<<<1, E, 0, stream>>>(g, cols);
        pack_routes<<<(assignments + 255) / 256, 256, 0, stream>>>(
            ids, subset.kind, mask, experts.bank.gate_up, experts.bank.down, validity, g,
            assignments);
    }

    v100::prepare_bf16_to_fp16<H>
        <<<tokens, 128, 0, stream>>>(input, s.x_fp16, s.x_scale, s.x_fallback, tokens);

    const int max_jobs = assignments / cols + std::min(E, assignments);
    if (cols == 8) {
        const int blocks = std::min(max_jobs * (I / 16), execution.multiprocessor_count() * 4);
        grouped_gate_up_decode_v100<<<blocks, 128, 0, stream>>>(
            input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp32);
    } else {
        const int blocks = std::min(max_jobs * (I / 64), execution.multiprocessor_count() * 4);
        grouped_gate_up_prefill_v100<<<blocks, 256, 0, stream>>>(
            input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp32);
    }

    v100::prepare_fp32_to_fp16<I><<<assignments, 128, 0, stream>>>(
        s.product_fp32, s.product_fp16, s.product_scale, s.product_fallback, g.offsets + E);

    CUDA_CHECK(cudaMemsetAsync(s.experts.routed_sum, 0, std::size_t(tokens) * H * sizeof(float),
                               stream));
    if (cols == 8) {
        const int blocks = std::min(max_jobs * (H / 32), execution.multiprocessor_count() * 4);
        grouped_down_decode_v100<<<blocks, 128, 0, stream>>>(
            s.product_fp32, s.product_fp16, s.product_scale, s.product_fallback, experts.bank.down,
            g, coefficients, s.experts.routed_sum);
    } else {
        const int blocks = std::min(max_jobs * (H / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_v100<<<blocks, 256, 0, stream>>>(
            s.product_fp32, s.product_fp16, s.product_scale, s.product_fallback, experts.bank.down,
            g, coefficients, s.experts.routed_sum);
    }

    with_output(
        destination, mode,
        [&](auto output) {
            const int elements = tokens * H;
            finish_routed_shared<<<(elements / 4 + 255) / 256, 256, 0, stream>>>(
                s.experts.routed_sum, shared_out, shared_beta, output, elements);
        },
        validity);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
