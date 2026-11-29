#include "ops/moe/routed_swiglu/cuda/nvfp4/rtx5090/softcap.h"
#include "ops/moe/routed_swiglu/cuda/v100_softcap_common.cuh"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/quant/csf32.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/swiglu_activation.cuh"
#include "ops/moe/kernels/cuda/output.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::moe_routed::softcap {
namespace {

using moe_cuda::expert_in_subset;
using moe_cuda::block_scaled::SoftcappedActivation;
using moe_cuda::block_scaled::scale_accumulator_wide;
using moe_cuda::block_scaled::clamped::Groups;
using v100_softcap::fp8_pair_to_half2;
using v100_softcap::nvfp4_word_to_half2x4;
using v100_softcap::inverse_pow2;

struct EncodedGroupPair {
    uint4 codes;
    std::uint16_t scales;
};

template <int K>
__device__ __forceinline__ EncodedGroupPair
load_group_pair(common::Nvfp4MultiplierMatrix weight, int row, int group) {
    EncodedGroupPair result;
    const auto* codes = weight.codes + std::int64_t(row) * (K / 2) + group * 8;
    result.codes      = __ldg(reinterpret_cast<const uint4*>(codes));
    result.scales     = __ldg(reinterpret_cast<const std::uint16_t*>(
        weight.scales + common::nvfp4_scale_byte_offset(row, group, K)));
    return result;
}

// Fast branchless dot product of 16 NVFP4 weights (2 words) against 16 BF16 activations (2 uint4).
// Uses (0,4),(1,5),(2,6),(3,7) half2 pairing matching nvfp4_word_to_half2x4.
__device__ __forceinline__ float dot_bf16_k16_fast(float sum, unsigned word0, unsigned word1,
                                                   std::uint8_t scale_code, uint4 x0, uint4 x1) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(word0, sc, w0);
    nvfp4_word_to_half2x4(word1, sc, w1);

    const float2 a0 = common::bf16x2_bits_to_float2(x0.x); // (0, 1)
    const float2 a1 = common::bf16x2_bits_to_float2(x0.y); // (2, 3)
    const float2 a2 = common::bf16x2_bits_to_float2(x0.z); // (4, 5)
    const float2 a3 = common::bf16x2_bits_to_float2(x0.w); // (6, 7)
    {
        const float2 p0 = __half22float2(w0[0]); // (0, 4)
        const float2 p1 = __half22float2(w0[1]); // (1, 5)
        const float2 p2 = __half22float2(w0[2]); // (2, 6)
        const float2 p3 = __half22float2(w0[3]); // (3, 7)
        sum = fmaf(a0.x, p0.x, fmaf(a2.x, p0.y, sum));
        sum = fmaf(a0.y, p1.x, fmaf(a2.y, p1.y, sum));
        sum = fmaf(a1.x, p2.x, fmaf(a3.x, p2.y, sum));
        sum = fmaf(a1.y, p3.x, fmaf(a3.y, p3.y, sum));
    }
    const float2 b0 = common::bf16x2_bits_to_float2(x1.x); // (8, 9)
    const float2 b1 = common::bf16x2_bits_to_float2(x1.y); // (10, 11)
    const float2 b2 = common::bf16x2_bits_to_float2(x1.z); // (12, 13)
    const float2 b3 = common::bf16x2_bits_to_float2(x1.w); // (14, 15)
    {
        const float2 p0 = __half22float2(w1[0]); // (8, 12)
        const float2 p1 = __half22float2(w1[1]); // (9, 13)
        const float2 p2 = __half22float2(w1[2]); // (10, 14)
        const float2 p3 = __half22float2(w1[3]); // (11, 15)
        sum = fmaf(b0.x, p0.x, fmaf(b2.x, p0.y, sum));
        sum = fmaf(b0.y, p1.x, fmaf(b2.y, p1.y, sum));
        sum = fmaf(b1.x, p2.x, fmaf(b3.x, p2.y, sum));
        sum = fmaf(b1.y, p3.x, fmaf(b3.y, p3.y, sum));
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
        sum = fmaf(x[0].x, p0.x, fmaf(x[1].x, p0.y, sum));
        sum = fmaf(x[0].y, p1.x, fmaf(x[1].y, p1.y, sum));
        sum = fmaf(x[0].z, p2.x, fmaf(x[1].z, p2.y, sum));
        sum = fmaf(x[0].w, p3.x, fmaf(x[1].w, p3.y, sum));
    }
    {
        const float2 p0 = __half22float2(w1[0]);
        const float2 p1 = __half22float2(w1[1]);
        const float2 p2 = __half22float2(w1[2]);
        const float2 p3 = __half22float2(w1[3]);
        sum = fmaf(x[2].x, p0.x, fmaf(x[3].x, p0.y, sum));
        sum = fmaf(x[2].y, p1.x, fmaf(x[3].y, p1.y, sum));
        sum = fmaf(x[2].z, p2.x, fmaf(x[3].z, p2.y, sum));
        sum = fmaf(x[2].w, p3.x, fmaf(x[3].w, p3.y, sum));
    }
    return sum;
}

__global__ __launch_bounds__(256) void vector_gate(const __nv_bfloat16* x,
                                                   ExpertMatrixDeviceView gate_up_bank,
                                                   ExpertMatrixDeviceView down_bank, const int* ids,
                                                   ExpertSubsetKind subset, const int* mask,
                                                   float* activation, SoftcappedActivation swiglu) {
    const int assignment = int(blockIdx.y);
    const int expert     = ids[assignment];
    if (!expert_in_subset(subset, mask, expert)) return;
    if (!common::nvfp4_mul_expert_matrix(down_bank, expert).valid) return;
    const auto weight = common::nvfp4_mul_expert_matrix(gate_up_bank, expert);
    if (!weight.valid) return;

    constexpr int warps          = 8;
    constexpr int x_vectors      = hidden / 8;
    constexpr int vectors_per_warp = 4 * 32;
    constexpr int padded_vectors =
        (x_vectors + vectors_per_warp - 1) / vectors_per_warp * vectors_per_warp;
    __shared__ uint4 input[padded_vectors];
    const auto* source = x + std::int64_t(assignment / top_k) * hidden;
    for (int i = int(threadIdx.x); i < x_vectors; i += int(blockDim.x)) {
        const int to = i / vectors_per_warp * vectors_per_warp + i % 4 * 32 + i / 4 % 32;
        input[to]    = __ldg(reinterpret_cast<const uint4*>(source + i * 8));
    }
    __syncthreads();

    const int row  = int(blockIdx.x) * warps + int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) % 32;
    float gate = 0.0f, up = 0.0f;
    for (int group = lane * 2; group < hidden / 16; group += 64) {
        const auto g       = load_group_pair<hidden>(weight, row, group);
        const auto u       = load_group_pair<hidden>(weight, row + intermediate, group);
        const auto* values = input + group / 64 * vectors_per_warp + lane;
        const auto a = values[0], b = values[32], c = values[64], d = values[96];
        gate = dot_bf16_k16_fast(gate, g.codes.x, g.codes.y, g.scales & 255u, a, b);
        gate = dot_bf16_k16_fast(gate, g.codes.z, g.codes.w, (g.scales >> 8) & 255u, c, d);
        up   = dot_bf16_k16_fast(up, u.codes.x, u.codes.y, u.scales & 255u, a, b);
        up   = dot_bf16_k16_fast(up, u.codes.z, u.codes.w, (u.scales >> 8) & 255u, c, d);
    }
    gate = common::warp_reduce_sum(gate) * weight.multiplier;
    up   = common::warp_reduce_sum(up) * weight.multiplier;
    if (!lane) {
        constexpr int partition_size = intermediate / down_k_partitions;
        constexpr int groups         = partition_size / 16;
        const int in_partition       = row % partition_size;
        const int output_row         = row / partition_size * partition_size +
                               (in_partition % 16 / 4 * groups + in_partition / 16) * 4 +
                               in_partition % 4;
        activation[std::int64_t(assignment) * intermediate + output_row] = swiglu(gate, up);
    }
}

template <int Rows, class Output = std::nullptr_t>
__global__ __launch_bounds__(top_k * 32) void vector_down_partitioned(
    const float* activation, ExpertMatrixDeviceView gate_up_bank, ExpertMatrixDeviceView down_bank,
    const int* ids, const float* coefficients, ExpertSubsetKind subset, const int* mask,
    float* output, int tokens, Output destination = nullptr) {
    constexpr bool complete      = !std::is_same_v<Output, std::nullptr_t>;
    constexpr int groups_per_cta = intermediate / (16 * down_k_partitions);
    __shared__ float values[top_k][Rows];
    const int token      = int(blockIdx.y);
    const int route      = int(threadIdx.x) / 32;
    const int lane       = int(threadIdx.x) % 32;
    const int assignment = token * top_k + route;
    const int expert     = ids[assignment];
    float sums[Rows]{};
    if (expert_in_subset(subset, mask, expert) &&
        common::nvfp4_mul_expert_matrix(gate_up_bank, expert).valid) {
        const auto weight = common::nvfp4_mul_expert_matrix(down_bank, expert);
        if (weight.valid) {
            if (lane < groups_per_cta) {
#pragma unroll
                for (int p = 0; p < (complete ? down_k_partitions : 1); ++p) {
                    const int partition  = complete ? p : int(blockIdx.z);
                    const int group      = partition * groups_per_cta + lane;
                    constexpr int stride = groups_per_cta * 4;
                    const float* x       = activation + std::int64_t(assignment) * intermediate +
                                     partition * (stride * 4) + lane * 4;
                    const float4 source[4]{__ldg(reinterpret_cast<const float4*>(x)),
                                           __ldg(reinterpret_cast<const float4*>(x + stride)),
                                           __ldg(reinterpret_cast<const float4*>(x + 2 * stride)),
                                           __ldg(reinterpret_cast<const float4*>(x + 3 * stride))};
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const int row   = int(blockIdx.x) * Rows + r;
                        const auto code = __ldg(reinterpret_cast<const uint2*>(
                            weight.codes + std::int64_t(row) * (intermediate / 2) + group * 8));
                        const auto sc = __ldg(
                            weight.scales + common::nvfp4_scale_byte_offset(row, group, intermediate));
                        sums[r] = dot_fp32_k16_fast(sums[r], code, sc, source);
                    }
                }
            }
            const float coefficient = coefficients[assignment];
            const float factor      = weight.multiplier * coefficient;
#pragma unroll
            for (int r = 0; r < Rows; ++r) sums[r] = common::warp_reduce_sum(sums[r]);
            if (__builtin_expect(isfinite(factor), true)) {
#pragma unroll
                for (int r = 0; r < Rows; ++r) sums[r] *= factor;
            } else {
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    sums[r] = scale_accumulator_wide(sums[r], weight.multiplier, coefficient);
            }
        }
    }
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) values[route][r] = sums[r];
    }
    __syncthreads();
    if (threadIdx.x < Rows) {
        float result = 0.0f;
#pragma unroll
        for (int j = 0; j < top_k; ++j) result += values[j][threadIdx.x];
        const int index = token * hidden + int(blockIdx.x) * Rows + int(threadIdx.x);
        if constexpr (complete)
            destination.store(index, destination.initial(index, true) + result, true);
        else
            output[std::size_t(blockIdx.z) * tokens * hidden + index] = result;
    }
}

template <class Output>
__global__ void store_partitions(const float* partitions, Output output, int elements) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= elements) return;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < down_k_partitions; ++j) sum += partitions[std::size_t(j) * elements + i];
    output.store(i, output.initial(i, true) + sum, true);
}

// ---------- Expert Grouping (skips absent gate_up or down experts) ----------

__device__ __forceinline__ bool expert_active(ExpertSubsetKind subset, const int* mask,
                                              ExpertMatrixDeviceView gate_up,
                                              ExpertMatrixDeviceView down, int expert) {
    return expert_in_subset(subset, mask, expert) &&
           common::nvfp4_mul_expert_matrix(gate_up, expert).valid &&
           common::nvfp4_mul_expert_matrix(down, expert).valid;
}

__global__ void group_small(const int* ids, ExpertSubsetKind subset, const int* mask,
                            ExpertMatrixDeviceView gate_up, ExpertMatrixDeviceView down,
                            Groups groups, int assignments, int columns) {
    __shared__ int counts[experts], scan[experts / 32], ranks[top_k * single_block_tokens];
    const int e = int(threadIdx.x);
    counts[e]   = 0;
    __syncthreads();
    for (int a = e; a < assignments; a += experts) {
        const int expert = ids[a];
        ranks[a] = expert_active(subset, mask, gate_up, down, expert)
                       ? atomicAdd(counts + expert, 1)
                       : -1;
    }
    __syncthreads();
    v100_softcap::publish_groups<experts>(groups, counts[e], columns, scan);
    __syncthreads();
    for (int a = e; a < assignments; a += experts)
        if (ranks[a] >= 0) {
            const int expert                               = ids[a];
            groups.assignments[groups.offsets[expert] + ranks[a]] = a;
        }
}

__global__ void count_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                             ExpertMatrixDeviceView gate_up, ExpertMatrixDeviceView down,
                             int* counts, int assignments) {
    __shared__ int local[experts];
    local[threadIdx.x] = 0;
    __syncthreads();
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a < assignments) {
        const int e = ids[a];
        if (expert_active(subset, mask, gate_up, down, e)) atomicAdd(local + e, 1);
    }
    __syncthreads();
    const int count = local[threadIdx.x];
    if (count) atomicAdd(counts + threadIdx.x, count);
}

__global__ void scan_routes(Groups groups, int columns) {
    __shared__ int scan[experts / 32];
    v100_softcap::publish_groups<experts>(groups, groups.counts[threadIdx.x], columns, scan);
}

__global__ void pack_routes(const int* ids, ExpertSubsetKind subset, const int* mask,
                            ExpertMatrixDeviceView gate_up, ExpertMatrixDeviceView down,
                            Groups groups, int assignments) {
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a >= assignments) return;
    const int e = ids[a];
    if (expert_active(subset, mask, gate_up, down, e)) {
        const int packed           = atomicAdd(groups.cursors + e, 1);
        groups.assignments[packed] = a;
    }
}

// ---------- Grouped Volta HMMA.884 Gate+Up+Softcap ----------

template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 4 : 2) void grouped_gate_up_hmma(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, Groups groups, SoftcappedActivation swiglu,
    float* __restrict__ product_fp32) {
    constexpr int TileCols = Tiles * 8;
    constexpr int RowTiles = intermediate / 16; // 72 tiles of 16 (gate+up = 32 rows/CTA)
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
        const auto weight  = common::nvfp4_mul_expert_matrix(bank, expert);

        if (tid < TileCols) {
            if (tid < count) {
                const int packed   = base_off + tid;
                const int tok      = groups.assignments[packed] / top_k;
                s_packed[tid]      = packed;
                s_tokens[tid]      = tok;
                s_inv_scale[tid]   = inverse_pow2(x_scale[tok]);
                s_fb[tid]          = x_fallback[tok];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        const int local_row  = qp * 8 + r; // 0..15 gate, 16..31 up
        const int weight_row = row_tile * 16 + (local_row & 15) + ((local_row >> 4) * intermediate);

        float c[Tiles][8]{};
        constexpr int groups_k = hidden / 16; // 144
        constexpr int per_warp = groups_k / 4; // 36
        const int begin        = warp * per_warp;
        const int end          = begin + per_warp;
        const auto* x_h2       = reinterpret_cast<const uint4*>(x_fp16);
        constexpr int x_stride = hidden / 8; // uint4s per token

#pragma unroll 4
        for (int g = begin; g < end; ++g) {
            const uint2 packed_w = __ldg(reinterpret_cast<const uint2*>(
                weight.codes + std::int64_t(weight_row) * (hidden / 2) + g * 8));
            const std::uint8_t sc_code =
                __ldg(weight.scales + common::nvfp4_scale_byte_offset(weight_row, g, hidden));
            const half2 sc = fp8_pair_to_half2(sc_code, sc_code);
            half2 b0[4], b1[4];
            nvfp4_word_to_half2x4(packed_w.x, sc, b0);
            nvfp4_word_to_half2x4(packed_w.y, sc, b1);
            const auto* bv0 = reinterpret_cast<const unsigned*>(b0);
            const auto* bv1 = reinterpret_cast<const unsigned*>(b1);

#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int col = t * 8 + r;
                uint4 a_lo{}, a_hi{};
                if (col < count) {
                    const int tok = s_tokens[col];
                    const auto* src = x_h2 + std::int64_t(tok) * x_stride + g * 2;
                    a_lo            = __ldg(src);
                    a_hi            = __ldg(src + 1);
                }
                volta_qpn_mma(c[t], a_lo.x, a_lo.y, bv0[0], bv0[1]);
                volta_qpn_mma(c[t], a_lo.z, a_lo.w, bv0[2], bv0[3]);
                volta_qpn_mma(c[t], a_hi.x, a_hi.y, bv1[0], bv1[1]);
                volta_qpn_mma(c[t], a_hi.z, a_hi.w, bv1[2], bv1[3]);
            }
        }

#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                partial[warp][(t * 8 + tok_idx) * 32 + qp * 8 + col_idx] = c[t][i];
            }
        }
        __syncthreads();

        for (int e = tid; e < count * 16; e += 128) {
            const int col    = e / 16;
            const int row_in = e % 16;
            const int out_r  = row_tile * 16 + row_in;
            float gate_val = 0.0f, up_val = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const auto* xb = x_bf16 + std::int64_t(s_tokens[col]) * hidden;
                for (int g = 0; g < groups_k; ++g) {
                    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16));
                    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16 + 8));
                    const uint2 gw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r) * (hidden / 2) + g * 8));
                    const auto gs =
                        __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, hidden));
                    gate_val = dot_bf16_k16_fast(gate_val, gw.x, gw.y, gs, x0, x1);
                    const uint2 uw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r + intermediate) * (hidden / 2) + g * 8));
                    const auto us = __ldg(weight.scales + common::nvfp4_scale_byte_offset(
                                                              out_r + intermediate, g, hidden));
                    up_val = dot_bf16_k16_fast(up_val, uw.x, uw.y, us, x0, x1);
                }
                gate_val *= weight.multiplier;
                up_val *= weight.multiplier;
            } else {
                const int base_e = col * 32 + row_in;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    gate_val += partial[w][base_e];
                    up_val += partial[w][base_e + 16];
                }
                const float factor = s_inv_scale[col] * weight.multiplier;
                if (__builtin_expect(isfinite(factor), true)) {
                    gate_val *= factor;
                    up_val *= factor;
                } else {
                    gate_val = scale_accumulator_wide(gate_val, s_inv_scale[col], weight.multiplier);
                    up_val   = scale_accumulator_wide(up_val, s_inv_scale[col], weight.multiplier);
                }
            }
            product_fp32[std::int64_t(s_packed[col]) * intermediate + out_r] =
                swiglu(gate_val, up_val);
        }
        __syncthreads();
    }
}

// ---------- Grouped Volta HMMA.884 Down + Weighted Scatter-Add ----------

template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 4 : 2) void grouped_down_hmma(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int TileCols = Tiles * 8;
    constexpr int RowTiles = hidden / 32; // 72 tiles of 32 rows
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
        const auto weight  = common::nvfp4_mul_expert_matrix(bank, expert);

        if (tid < TileCols) {
            if (tid < count) {
                const int packed   = base_off + tid;
                const int assign   = groups.assignments[packed];
                s_packed[tid]      = packed;
                s_tokens[tid]      = assign / top_k;
                s_coeff[tid]       = coefficients[assign];
                s_inv_scale[tid]   = inverse_pow2(prod_scale[packed]);
                s_fb[tid]          = prod_fallback[packed];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_coeff[tid]     = 0.0f;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        const int weight_row = row_tile * 32 + qp * 8 + r;
        float c[Tiles][8]{};
        constexpr int groups_k = intermediate / 16; // 72
        constexpr int per_warp = groups_k / 4;      // 18
        const int begin        = warp * per_warp;
        const int end          = begin + per_warp;
        const auto* a_h2       = reinterpret_cast<const uint4*>(prod_fp16);
        constexpr int a_stride = intermediate / 8;

#pragma unroll 4
        for (int g = begin; g < end; ++g) {
            const uint2 packed_w = __ldg(reinterpret_cast<const uint2*>(
                weight.codes + std::int64_t(weight_row) * (intermediate / 2) + g * 8));
            const std::uint8_t sc_code =
                __ldg(weight.scales + common::nvfp4_scale_byte_offset(weight_row, g, intermediate));
            const half2 sc = fp8_pair_to_half2(sc_code, sc_code);
            half2 b0[4], b1[4];
            nvfp4_word_to_half2x4(packed_w.x, sc, b0);
            nvfp4_word_to_half2x4(packed_w.y, sc, b1);
            const auto* bv0 = reinterpret_cast<const unsigned*>(b0);
            const auto* bv1 = reinterpret_cast<const unsigned*>(b1);

#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int col = t * 8 + r;
                uint4 a_lo{}, a_hi{};
                if (col < count) {
                    const int packed = s_packed[col];
                    const auto* src  = a_h2 + std::int64_t(packed) * a_stride + g * 2;
                    a_lo             = __ldg(src);
                    a_hi             = __ldg(src + 1);
                }
                volta_qpn_mma(c[t], a_lo.x, a_lo.y, bv0[0], bv0[1]);
                volta_qpn_mma(c[t], a_lo.z, a_lo.w, bv0[2], bv0[3]);
                volta_qpn_mma(c[t], a_hi.x, a_hi.y, bv1[0], bv1[1]);
                volta_qpn_mma(c[t], a_hi.z, a_hi.w, bv1[2], bv1[3]);
            }
        }

#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                partial[warp][(t * 8 + tok_idx) * 32 + qp * 8 + col_idx] = c[t][i];
            }
        }
        __syncthreads();

        for (int e = tid; e < count * 32; e += 128) {
            const int col    = e / 32;
            const int row_in = e % 32;
            const int out_r  = row_tile * 32 + row_in;
            float val        = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const float* xp = prod_fp32 + std::int64_t(s_packed[col]) * intermediate;
                for (int g = 0; g < groups_k; ++g) {
                    const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp + g * 16)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 4)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 8)),
                                        __ldg(reinterpret_cast<const float4*>(xp + g * 16 + 12))};
                    const uint2 dw = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(out_r) * (intermediate / 2) + g * 8));
                    const auto ds = __ldg(
                        weight.scales + common::nvfp4_scale_byte_offset(out_r, g, intermediate));
                    val = dot_fp32_k16_fast(val, dw, ds, src);
                }
                const float factor = weight.multiplier * s_coeff[col];
                val = isfinite(factor) ? val * factor
                                       : scale_accumulator_wide(val, weight.multiplier, s_coeff[col]);
            } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) val += partial[w][e];
                const float f0 = s_inv_scale[col] * weight.multiplier;
                const float f1 = f0 * s_coeff[col];
                if (__builtin_expect(isfinite(f1) && f1 != 0.0f, true)) {
                    val *= f1;
                } else {
                    val = scale_accumulator_wide(val, s_inv_scale[col], weight.multiplier,
                                                 s_coeff[col]);
                }
            }
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * hidden + out_r, val);
        }
        __syncthreads();
    }
}

} // namespace

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& w,
            const ExpertRoutes& routes, ExpertSubset subset, MoeEpilogue mode, Tensor& destination,
            Plan plan, const Storage& storage, CudaExecutionView execution) {
    const auto stream        = execution.stream();
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);
    const auto* input        = static_cast<const __nv_bfloat16*>(x.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const auto activation    = SoftcappedActivation{*profile.softcap};
    const int tokens = x.ne[1], assignments = top_k * tokens;

    if (direct_vector(plan.schedule)) {
        vector_gate<<<dim3(intermediate / 8, assignments), 256, 0, stream>>>(
            input, w.bank.gate_up, w.bank.down, ids, subset.kind, mask, storage.activation,
            activation);
        moe_cuda::with_output(destination, mode, [&](auto output) {
            if (plan.schedule == Schedule::VectorComplete) {
                constexpr int rows = 4;
                vector_down_partitioned<rows>
                    <<<dim3(hidden / rows, tokens), top_k * 32, 0, stream>>>(
                        storage.activation, w.bank.gate_up, w.bank.down, ids, coefficients,
                        subset.kind, mask, nullptr, tokens, output);
            } else {
                constexpr int rows = 8;
                vector_down_partitioned<rows>
                    <<<dim3(hidden / rows, tokens, down_k_partitions), top_k * 32, 0, stream>>>(
                        storage.activation, w.bank.gate_up, w.bank.down, ids, coefficients,
                        subset.kind, mask, storage.grouped.contributions, tokens);
                const int elements = tokens * hidden;
                store_partitions<<<(elements + 255) / 256, 256, 0, stream>>>(
                    storage.grouped.contributions, output, elements);
            }
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const auto& s = storage.grouped;
    const auto& g = s.groups;
    if (plan.single_block_grouping) {
        group_small<<<1, experts, 0, stream>>>(ids, subset.kind, mask, w.bank.gate_up, w.bank.down,
                                               g, assignments, plan.columns);
    } else {
        CUDA_CHECK(cudaMemsetAsync(g.counts, 0, experts * sizeof(int), stream));
        count_routes<<<(assignments + experts - 1) / experts, experts, 0, stream>>>(
            ids, subset.kind, mask, w.bank.gate_up, w.bank.down, g.counts, assignments);
        scan_routes<<<1, experts, 0, stream>>>(g, plan.columns);
        pack_routes<<<(assignments + 255) / 256, 256, 0, stream>>>(
            ids, subset.kind, mask, w.bank.gate_up, w.bank.down, g, assignments);
    }

    v100_softcap::prepare_bf16_to_fp16<hidden><<<tokens, 128, 0, stream>>>(
        input, storage.x_fp16, storage.x_scale, storage.x_fallback, tokens);

    const int max_jobs = assignments / plan.columns + std::min(experts, assignments);
    const int blocks   = std::min(max_jobs * (hidden / 32), execution.multiprocessor_count() * 6);
    if (plan.columns == 8) {
        grouped_gate_up_hmma<1><<<blocks, 128, 0, stream>>>(
            input, storage.x_fp16, storage.x_scale, storage.x_fallback, w.bank.gate_up, g,
            activation, storage.product_fp32);
    } else {
        grouped_gate_up_hmma<4><<<blocks, 128, 0, stream>>>(
            input, storage.x_fp16, storage.x_scale, storage.x_fallback, w.bank.gate_up, g,
            activation, storage.product_fp32);
    }

    v100_softcap::prepare_fp32_to_fp16<intermediate><<<assignments, 128, 0, stream>>>(
        storage.product_fp32, storage.product_fp16, storage.product_scale, storage.product_fallback,
        g.offsets + experts);

    CUDA_CHECK(cudaMemsetAsync(s.routed_sum, 0, std::size_t(tokens) * hidden * sizeof(float),
                               stream));
    if (plan.columns == 8) {
        grouped_down_hmma<1><<<blocks, 128, 0, stream>>>(
            storage.product_fp32, storage.product_fp16, storage.product_scale,
            storage.product_fallback, w.bank.down, g, coefficients, s.routed_sum);
    } else {
        grouped_down_hmma<4><<<blocks, 128, 0, stream>>>(
            storage.product_fp32, storage.product_fp16, storage.product_scale,
            storage.product_fallback, w.bank.down, g, coefficients, s.routed_sum);
    }

    moe_cuda::with_output(destination, mode, [&](auto output) {
        const int elements = tokens * hidden;
        v100_softcap::store_routed_sum<<<(elements / 4 + 255) / 256, 256, 0, stream>>>(
            s.routed_sum, output, elements);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::moe_routed::softcap
