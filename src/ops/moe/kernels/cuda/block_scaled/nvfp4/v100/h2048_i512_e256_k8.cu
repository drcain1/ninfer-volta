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

// ---------- Grouped Decode 2 <= T <= 64 (100%-coalesced 64B K_TILE=128 SMEM-staged Volta HMMA.884) ----------

__global__ __launch_bounds__(128, 4) void grouped_gate_up_decode_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, float* __restrict__ product_fp32) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = I / 16; // 32 tiles of 16 (gate+up = 32 rows/CTA)
    constexpr int kBK      = 128;
    constexpr int kStride  = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles   = H / kBK; // 16 exact tiles
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);
    const int load_row     = tid >> 2; // 0..31
    const int load_col     = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    union alignas(16) {
        half w_s[32 * kStride];         // 8,704 B
        float partial[4][TileCols * 32]; // 4,096 B
    } __shared__ smem;
    __shared__ int s_tokens[TileCols];
    __shared__ int s_packed[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const auto* x_h2       = reinterpret_cast<const uint4*>(x_fp16);
    constexpr int x_stride = H / 8;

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

        const int g_load_row = row_tile * 16 + (load_row & 15) + ((load_row >> 4) * I);
        const auto* w_row    = weight.codes + std::int64_t(g_load_row) * (H / 2);
        const auto* x_tok_ptr =
            r < count ? (x_h2 + std::int64_t(s_tokens[r]) * x_stride) : nullptr;
        const int wr = qp * 8 + r;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 8 + load_col * 2;
            rw           = __ldcs(reinterpret_cast<const uint4*>(w_row + g0 * 8));
            rs           = __ldcs(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_load_row, g0, H)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);

        float c[8]{};
        for (int kt = 0; kt < kTiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.w_s + load_row * kStride + load_col * 32, rw, rs);
            __syncthreads();

            if (kt + 1 < kTiles) load_w(kt + 1, rw, rs);

            const int k_base  = warp * 32;
            const int x_base  = kt * 16 + warp * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 bv =
                    *reinterpret_cast<const uint4*>(smem.w_s + wr * kStride + k_base + s * 8);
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
            smem.partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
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
                    gate_val += smem.partial[w][base_e];
                    up_val += smem.partial[w][base_e + 16];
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
    constexpr int kBK      = 128;
    constexpr int kStride  = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles   = I / kBK; // 4 exact tiles
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);
    const int load_row     = tid >> 2; // 0..31
    const int load_col     = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    union alignas(16) {
        half w_s[32 * kStride];         // 8,704 B
        float partial[4][TileCols * 32]; // 4,096 B
    } __shared__ smem;
    __shared__ int s_packed[TileCols];
    __shared__ int s_tokens[TileCols];
    __shared__ float s_coeff[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const auto* a_h2       = reinterpret_cast<const uint4*>(prod_fp16);
    constexpr int a_stride = I / 8;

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

        const int g_load_row = row_tile * 32 + load_row;
        const auto* w_row    = weight.codes + std::int64_t(g_load_row) * (I / 2);
        const auto* a_tok_ptr =
            r < count ? (a_h2 + std::int64_t(s_packed[r]) * a_stride) : nullptr;
        const int wr = qp * 8 + r;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 8 + load_col * 2;
            rw           = __ldcs(reinterpret_cast<const uint4*>(w_row + g0 * 8));
            rs           = __ldcs(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_load_row, g0, I)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);

        float c[8]{};
        for (int kt = 0; kt < kTiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.w_s + load_row * kStride + load_col * 32, rw, rs);
            __syncthreads();

            if (kt + 1 < kTiles) load_w(kt + 1, rw, rs);

            const int k_base = warp * 32;
            const int a_base = kt * 16 + warp * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 bv =
                    *reinterpret_cast<const uint4*>(smem.w_s + wr * kStride + k_base + s * 8);
                const uint4 av = a_tok_ptr ? __ldg(a_tok_ptr + a_base + s) : uint4{};
                volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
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
                for (int w = 0; w < 4; ++w) val += smem.partial[w][e];
                val = scale_down_val(val, s_inv_scale[col], weight.divisor, s_coeff[col]);
            }
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
        }
        __syncthreads();
    }
}

// ---------- Prefill Mid-Batch (65 <= T <= 512): Double-Buffered BM=128, BN=32, BK=64 ----------

__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_bn32_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, float* __restrict__ product_fp32) {
    constexpr int kBM      = 128; // 64 gate + 64 up rows
    constexpr int kBN      = 32;  // 32 tokens per job
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned, bank-conflict-free)
    constexpr int RowTiles = I / 64;   // 8 tiles
    constexpr int kTiles   = H / kBK;  // 32 exact K-tiles
    constexpr int x_stride = H / 8;

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 36,864 B
            half x_s[2][kBN * kStride]; //  9,216 B
        } stage;                        // 46,080 B total (2 CTAs/SM in 96 KB carveout)
        float out_s[kBN * kBM];         // 16,384 B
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
    const int warp_m     = warp & 3;  // 0,1: gate (0..63), 2,3: up (64..127)
    const int warp_n     = warp >> 2; // 0: tok 0..15, 1: tok 16..31

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;  // 0..1 (32B L2-sector coalesced)
    const int xt     = tid >> 3; // 0..31
    const int xk     = tid & 7;  // 0..7 (128B coalesced)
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

        const int g_w_row =
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + I);
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (H / 2);
        const auto* x_ptr =
            xt < count ? (x_h2 + std::int64_t(s_tokens[xt]) * x_stride) : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, H)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx = x_ptr ? __ldg(x_ptr + xk) : uint4{};
        decode_nvfp4_k32_to_smem(smem.stage.w_s[0] + w_row * kStride + w_half * 32, rw, rs);
        *reinterpret_cast<uint4*>(smem.stage.x_s[0] + xt * kStride + xk * 8) = rx;
        __syncthreads();

        const int wr = warp_m * 32 + qp * 8 + r;
        const int xr0 = warp_n * 16 + r;
        const int xr1 = warp_n * 16 + 8 + r;
        float c[2][8]{};
        int cur = 0;
        for (int kt = 0; kt < kTiles; ++kt) {
            const int nxt = cur ^ 1;
            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                rx = x_ptr ? __ldg(x_ptr + (kt + 1) * 8 + xk) : uint4{};
            }

            const half* ws = smem.stage.w_s[cur];
            const half* xs = smem.stage.x_s[cur];
#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                const uint4 bv  = *reinterpret_cast<const uint4*>(ws + wr * kStride + k8);
                const uint4 av0 = *reinterpret_cast<const uint4*>(xs + xr0 * kStride + k8);
                const uint4 av1 = *reinterpret_cast<const uint4*>(xs + xr1 * kStride + k8);
                volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
                volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
                volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
                volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
            }

            if (kt + 1 < kTiles) {
                decode_nvfp4_k32_to_smem(smem.stage.w_s[nxt] + w_row * kStride + w_half * 32, rw,
                                         rs);
                *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + xt * kStride + xk * 8) = rx;
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r                   = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[ni][i];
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

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_bn32_v100(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 32;
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned, bank-conflict-free)
    constexpr int RowTiles = H / kBM;  // 16 tiles
    constexpr int kTiles   = I / kBK;  // 8 exact K-tiles
    constexpr int a_stride = I / 8;

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 36,864 B
            half x_s[2][kBN * kStride]; //  9,216 B
        } stage;                        // 46,080 B total (2 CTAs/SM in 96 KB carveout)
        float out_s[kBN * kBM];         // 16,384 B (enables 128B-coalesced atomicAdd epilogue)
    } __shared__ smem;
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
    const int warp_m     = warp & 3;  // 4 row warps x 32 rows = 128 rows
    const int warp_n     = warp >> 2; // 2 token warps x 16 tokens = 32 tokens

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int xt     = tid >> 3;
    const int xk     = tid & 7;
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
        __syncthreads();

        const int g_w_row      = row_tile * kBM + w_row;
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (I / 2);
        const auto* x_ptr =
            xt < count ? (a_h2 + std::int64_t(s_packed[xt]) * a_stride) : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, I)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx = x_ptr ? __ldg(x_ptr + xk) : uint4{};
        decode_nvfp4_k32_to_smem(smem.stage.w_s[0] + w_row * kStride + w_half * 32, rw, rs);
        *reinterpret_cast<uint4*>(smem.stage.x_s[0] + xt * kStride + xk * 8) = rx;
        __syncthreads();

        const int wr  = warp_m * 32 + qp * 8 + r;
        const int xr0 = warp_n * 16 + r;
        const int xr1 = warp_n * 16 + 8 + r;
        float c[2][8]{};
        int cur = 0;
        for (int kt = 0; kt < kTiles; ++kt) {
            const int nxt = cur ^ 1;
            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                rx = x_ptr ? __ldg(x_ptr + (kt + 1) * 8 + xk) : uint4{};
            }

            const half* ws = smem.stage.w_s[cur];
            const half* xs = smem.stage.x_s[cur];
#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                const uint4 bv  = *reinterpret_cast<const uint4*>(ws + wr * kStride + k8);
                const uint4 av0 = *reinterpret_cast<const uint4*>(xs + xr0 * kStride + k8);
                const uint4 av1 = *reinterpret_cast<const uint4*>(xs + xr1 * kStride + k8);
                volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
                volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
                volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
                volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
            }

            if (kt + 1 < kTiles) {
                decode_nvfp4_k32_to_smem(smem.stage.w_s[nxt] + w_row * kStride + w_half * 32, rw,
                                         rs);
                *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + xt * kStride + xk * 8) = rx;
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r                   = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[ni][i];
            }
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 256) {
            const int col   = e >> 7;
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            float val       = 0.0f;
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
                val = scale_down_val(smem.out_s[e], s_inv_scale[col], weight.divisor, s_coeff[col]);
            }
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
        }
        __syncthreads();
    }
}

// ---------- Prefill Large-Batch (T > 512): BM=128, BN=64, BK=64 (2 CTAs/SM via 96 KB SMEM) ----------

__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_bn64_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, float* __restrict__ product_fp32) {
    constexpr int kBM      = 128; // 64 gate + 64 up rows
    constexpr int kBN      = 64;  // 64 tokens per job
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned, bank-conflict-free)
    constexpr int RowTiles = I / 64;   // 8 tiles
    constexpr int kTiles   = H / kBK;  // 32 exact K-tiles
    constexpr int x_stride = H / 8;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B (2 CTAs/SM in 96 KB carveout!)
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

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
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

        const int g_w_row =
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + I);
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (H / 2);
        const auto* x_ptr0 =
            xt0 < count ? (x_h2 + std::int64_t(s_tokens[xt0]) * x_stride) : nullptr;
        const auto* x_ptr1 =
            xt1 < count ? (x_h2 + std::int64_t(s_tokens[xt1]) * x_stride) : nullptr;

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

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_bn64_v100(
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

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B (enables 128B-coalesced atomicAdd + 2 CTAs/SM in 96 KB)
    } __shared__ smem;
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
        __syncthreads();

        const int g_w_row      = row_tile * kBM + w_row;
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (I / 2);
        const auto* x_ptr0 =
            xt0 < count ? (a_h2 + std::int64_t(s_packed[xt0]) * a_stride) : nullptr;
        const auto* x_ptr1 =
            xt1 < count ? (a_h2 + std::int64_t(s_packed[xt1]) * a_stride) : nullptr;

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

        for (int e = tid; e < count * kBM; e += 256) {
            const int col   = e >> 7;
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            float val       = 0.0f;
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
                val = scale_down_val(smem.out_s[e], s_inv_scale[col], weight.divisor, s_coeff[col]);
            }
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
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

    v100::prepare_bf16_to_fp16<H, false>
        <<<tokens, 128, 0, stream>>>(input, s.x_fp16, s.x_scale, s.x_fallback, tokens);

    const int max_jobs = assignments / cols + std::min(E, assignments);
    if (cols == 8) {
        const int blocks = std::min(max_jobs * (I / 16), execution.multiprocessor_count() * 4);
        grouped_gate_up_decode_v100<<<blocks, 128, 0, stream>>>(
            input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp32);
    } else {
        static const bool smem_configured = []() {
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
            return true;
        }();
        (void)smem_configured;
        const int blocks = std::min(max_jobs * (I / 64), execution.multiprocessor_count() * 4);
        if (cols == 32) {
            grouped_gate_up_prefill_bn32_v100<<<blocks, 256, 0, stream>>>(
                input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp32);
        } else {
            grouped_gate_up_prefill_bn64_v100<<<blocks, 256, 0, stream>>>(
                input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp32);
        }
    }

    v100::prepare_fp32_to_fp16<I, false><<<assignments, 128, 0, stream>>>(
        s.product_fp32, s.product_fp16, s.product_scale, s.product_fallback, g.offsets + E);

    CUDA_CHECK(cudaMemsetAsync(s.experts.routed_sum, 0, std::size_t(tokens) * H * sizeof(float),
                               stream));
    if (cols == 8) {
        const int blocks = std::min(max_jobs * (H / 32), execution.multiprocessor_count() * 4);
        grouped_down_decode_v100<<<blocks, 128, 0, stream>>>(
            s.product_fp32, s.product_fp16, s.product_scale, s.product_fallback, experts.bank.down,
            g, coefficients, s.experts.routed_sum);
    } else if (cols == 32) {
        const int blocks = std::min(max_jobs * (H / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_bn32_v100<<<blocks, 256, 0, stream>>>(
            s.product_fp32, s.product_fp16, s.product_scale, s.product_fallback, experts.bank.down,
            g, coefficients, s.experts.routed_sum);
    } else {
        const int blocks = std::min(max_jobs * (H / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_bn64_v100<<<blocks, 256, 0, stream>>>(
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
