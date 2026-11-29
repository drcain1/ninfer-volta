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

// ---------- Fast FP16-activation NVFP4 dot (matches x_fp16 K-permuted half2 order) ----------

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

// ---------- Decode/Small-T Grouped Gate+Up+Softcap (count<=2 coalesced + count>=3 SMEM HMMA) ----------

__global__ __launch_bounds__(128, 4) void grouped_gate_up_decode_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, Groups groups, SoftcappedActivation swiglu,
    float* __restrict__ product_fp32) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = intermediate / 16; // 72 tiles of 16 (gate+up = 32 rows/CTA)
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);

    __shared__ float partial[4][TileCols * 32]; // 4,096 B (also used for gate/up pairing when count<=2)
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
                const int packed = base_off + tid;
                const int tok    = groups.assignments[packed] / top_k;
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
        // 8 threads/pair x 16 pairs (gate + up share L1-cached __ldg x_fp16, zero SMEM staging/sync).
        if (count <= 2 && s_fb[0] == 0u && (count == 1 || s_fb[1] == 0u)) {
            const bool has2  = (count == 2);
            const int row_in = tid >> 3; // 0..15 gate+up pairs
            const int sub    = tid & 7;  // 8 consecutive lanes = 128B coalesced __ldcs
            const int out_r  = row_tile * 16 + row_in;
            const auto* x0   = reinterpret_cast<const uint4*>(
                x_fp16 + std::int64_t(s_tokens[0]) * hidden);
            const auto* x1 = has2 ? reinterpret_cast<const uint4*>(
                                        x_fp16 + std::int64_t(s_tokens[1]) * hidden)
                                  : nullptr;
            const auto* g_code_row = weight.codes + std::int64_t(out_r) * (hidden / 2);
            const auto* u_code_row =
                weight.codes + std::int64_t(out_r + intermediate) * (hidden / 2);
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

#pragma unroll 3
            for (int iter = 0; iter < (hidden / 32) / 8; ++iter) { // 9 exact 128B iterations
                const int g2           = iter * 8 + sub;
                const uint4 gw         = __ldcs(reinterpret_cast<const uint4*>(g_code_row + g2 * 16));
                const std::uint16_t gs = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    weight.scales + common::nvfp4_scale_byte_offset(out_r, g2 * 2, hidden)));
                const uint4 uw         = __ldcs(reinterpret_cast<const uint4*>(u_code_row + g2 * 16));
                const std::uint16_t us = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    weight.scales +
                    common::nvfp4_scale_byte_offset(out_r + intermediate, g2 * 2, hidden)));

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
                const float f0 = s_inv_scale[0] * weight.multiplier;
                if (__builtin_expect(isfinite(f0), true)) {
                    g0 *= f0;
                    u0 *= f0;
                } else {
                    g0 = scale_accumulator_wide(g0, s_inv_scale[0], weight.multiplier);
                    u0 = scale_accumulator_wide(u0, s_inv_scale[0], weight.multiplier);
                }
                product_fp32[std::int64_t(s_packed[0]) * intermediate + out_r] = swiglu(g0, u0);
                if (has2) {
                    const float f1 = s_inv_scale[1] * weight.multiplier;
                    if (__builtin_expect(isfinite(f1), true)) {
                        g1 *= f1;
                        u1 *= f1;
                    } else {
                        g1 = scale_accumulator_wide(g1, s_inv_scale[1], weight.multiplier);
                        u1 = scale_accumulator_wide(u1, s_inv_scale[1], weight.multiplier);
                    }
                    product_fp32[std::int64_t(s_packed[1]) * intermediate + out_r] = swiglu(g1, u1);
                }
            }
            __syncthreads();
            continue;
        }

        // count >= 3 (or fallback): barrier-free L1-cached X + uint4 __ldcs Volta HMMA.884.
        const int local_row    = qp * 8 + r; // 0..15 gate, 16..31 up
        const int weight_row   = row_tile * 16 + (local_row & 15) + ((local_row >> 4) * intermediate);
        const auto* x_h2       = reinterpret_cast<const uint4*>(x_fp16);
        constexpr int x_stride = hidden / 8;
        const auto* w_code_row = weight.codes + std::int64_t(weight_row) * (hidden / 2);
        const auto* x_tok_ptr  = r < count ? (x_h2 + std::int64_t(s_tokens[r]) * x_stride) : nullptr;

        float c[8]{};
        constexpr int pairs_k  = hidden / 32; // 72 pairs of 16
        constexpr int per_warp = pairs_k / 4; // 18

#pragma unroll 2
        for (int ch = 0; ch < per_warp; ++ch) {
            const int gp = ch * 4 + warp;
            const uint4 w4         = __ldcs(reinterpret_cast<const uint4*>(w_code_row + gp * 16));
            const std::uint16_t sc = __ldcs(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(weight_row, gp * 2, hidden)));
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
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
        }
        __syncthreads();

        for (int e = tid; e < count * 16; e += 128) {
            const int col    = e / 16;
            const int row_in = e % 16;
            const int out_r  = row_tile * 16 + row_in;
            float gate_val = 0.0f, up_val = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const auto* xb = x_bf16 + std::int64_t(s_tokens[col]) * hidden;
                for (int g = 0; g < hidden / 16; ++g) {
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

// ---------- Decode/Small-T Grouped Down (count<=2 coalesced + count>=3 barrier-free HMMA) ----------

__global__ __launch_bounds__(128, 4) void grouped_down_decode_v100(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = hidden / 32; // 72 tiles of 32 rows
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);

    __shared__ float partial[4][TileCols * 32]; // 4,096 B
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
                const int packed = base_off + tid;
                const int assign = groups.assignments[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = assign / top_k;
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

        // Fast 100%-coalesced 64B (2x32B sector) path for count <= 2, direct L1-cached __ldg.
        if (count <= 2 && s_fb[0] == 0u && (count == 1 || s_fb[1] == 0u)) {
            const bool has2  = (count == 2);
            const int row_in = tid >> 2; // 0..31 (32 rows per CTA)
            const int sub    = tid & 3;  // 4 consecutive lanes = 64B (two full 32B sectors)
            const int out_r  = row_tile * 32 + row_in;
            const auto* x0   = reinterpret_cast<const uint4*>(
                prod_fp16 + std::int64_t(s_packed[0]) * intermediate);
            const auto* x1 = has2 ? reinterpret_cast<const uint4*>(
                                        prod_fp16 + std::int64_t(s_packed[1]) * intermediate)
                                  : nullptr;
            const auto* w_code_row = weight.codes + std::int64_t(out_r) * (intermediate / 2);
            float v0 = 0.0f, v1 = 0.0f;

#pragma unroll 3
            for (int iter = 0; iter < (intermediate / 32) / 4; ++iter) { // 9 exact 64B iterations
                const int g2           = iter * 4 + sub;
                const uint4 dw         = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g2 * 16));
                const std::uint16_t ds = __ldcs(reinterpret_cast<const std::uint16_t*>(
                    weight.scales + common::nvfp4_scale_byte_offset(out_r, g2 * 2, intermediate)));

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
                const auto finish_col = [&](int col, float val) {
                    const float f0 = s_inv_scale[col] * weight.multiplier;
                    const float f1 = f0 * s_coeff[col];
                    if (__builtin_expect(isfinite(f1) && f1 != 0.0f, true)) {
                        val *= f1;
                    } else {
                        val = scale_accumulator_wide(val, s_inv_scale[col], weight.multiplier,
                                                     s_coeff[col]);
                    }
                    atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * hidden + out_r, val);
                };
                finish_col(0, v0);
                if (has2) finish_col(1, v1);
            }
            __syncthreads();
            continue;
        }

        const int weight_row   = row_tile * 32 + qp * 8 + r;
        const auto* a_h2       = reinterpret_cast<const uint4*>(prod_fp16);
        constexpr int a_stride = intermediate / 8;
        const auto* w_code_row = weight.codes + std::int64_t(weight_row) * (intermediate / 2);
        const auto* a_tok_ptr  = r < count ? (a_h2 + std::int64_t(s_packed[r]) * a_stride) : nullptr;

        float c[8]{};
        constexpr int pairs_k  = intermediate / 32; // 36 pairs of 16
        constexpr int per_warp = pairs_k / 4;       // 9

#pragma unroll 3
        for (int ch = 0; ch < per_warp; ++ch) {
            const int gp = ch * 4 + warp;
            const uint4 w4         = __ldcs(reinterpret_cast<const uint4*>(w_code_row + gp * 16));
            const std::uint16_t sc = __ldcs(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(weight_row, gp * 2, intermediate)));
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
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][tok_idx * 32 + qp * 8 + col_idx] = c[i];
        }
        __syncthreads();

        for (int e = tid; e < count * 32; e += 128) {
            const int col    = e / 32;
            const int row_in = e % 32;
            const int out_r  = row_tile * 32 + row_in;
            float val        = 0.0f;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                const float* xp = prod_fp32 + std::int64_t(s_packed[col]) * intermediate;
                for (int g = 0; g < intermediate / 16; ++g) {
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

// ---------- Prefill 2D SMEM-Staged Volta HMMA.884 (BM=128, BN=64, BK=64, 256 threads) ----------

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

__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, Groups groups, SoftcappedActivation swiglu,
    float* __restrict__ product_fp32) {
    constexpr int kBM      = 128; // 64 gate + 64 up rows
    constexpr int kBN      = 64;  // 64 tokens per job
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;            // 72 halves (16B aligned)
    constexpr int RowTiles = intermediate / 64;  // 18 tiles
    constexpr int kTiles   = hidden / kBK;       // 36 exact K-tiles
    constexpr int x_stride = hidden / 8;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM];      // 32,768 B (reused for paired SwiGLU epilogue)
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
    const int w_half = tid & 1;  // 0..1 (2 consecutive threads = 32B sector per row)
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
        const auto weight  = common::nvfp4_mul_expert_matrix(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int tok    = groups.assignments[packed] / top_k;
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
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + intermediate);
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (hidden / 2);
        const auto* x_ptr0     = xt0 < count ? (x_h2 + std::int64_t(s_tokens[xt0]) * x_stride) : nullptr;
        const auto* x_ptr1     = xt1 < count ? (x_h2 + std::int64_t(s_tokens[xt1]) * x_stride) : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, hidden)));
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
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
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
                const auto* xb = x_bf16 + std::int64_t(s_tokens[col]) * hidden;
                for (int g = 0; g < hidden / 16; ++g) {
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
                gate_val           = smem.out_s[col * kBM + row_in];
                up_val             = smem.out_s[col * kBM + row_in + 64];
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

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_v100(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 64;
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;
    constexpr int RowTiles = hidden / kBM;       // 18 tiles
    constexpr int kTiles   = intermediate / kBK; // 18 exact K-tiles
    constexpr int a_stride = intermediate / 8;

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
        const auto weight  = common::nvfp4_mul_expert_matrix(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int assign = groups.assignments[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = assign / top_k;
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
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (intermediate / 2);
        const auto* x_ptr0     = xt0 < count ? (a_h2 + std::int64_t(s_packed[xt0]) * a_stride) : nullptr;
        const auto* x_ptr1     = xt1 < count ? (a_h2 + std::int64_t(s_packed[xt1]) * a_stride) : nullptr;

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, intermediate)));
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
                        float val      = c[mi][ni][i];
                        const float f0 = s_inv_scale[local_t] * weight.multiplier;
                        const float f1 = f0 * s_coeff[local_t];
                        if (__builtin_expect(isfinite(f1) && f1 != 0.0f, true)) {
                            val *= f1;
                        } else {
                            val = scale_accumulator_wide(val, s_inv_scale[local_t],
                                                         weight.multiplier, s_coeff[local_t]);
                        }
                        atomicAdd(routed_sum + std::int64_t(s_tokens[local_t]) * hidden +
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
                const float* xp = prod_fp32 + std::int64_t(s_packed[col]) * intermediate;
                float val       = 0.0f;
                for (int g = 0; g < intermediate / 16; ++g) {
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
                atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * hidden + out_r, val);
            }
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
    if (plan.columns == 8) {
        const int blocks = std::min(max_jobs * (hidden / 32), execution.multiprocessor_count() * 4);
        grouped_gate_up_decode_v100<<<blocks, 128, 0, stream>>>(
            input, storage.x_fp16, storage.x_scale, storage.x_fallback, w.bank.gate_up, g,
            activation, storage.product_fp32);
    } else {
        const int blocks = std::min(max_jobs * (hidden / 128), execution.multiprocessor_count() * 4);
        grouped_gate_up_prefill_v100<<<blocks, 256, 0, stream>>>(
            input, storage.x_fp16, storage.x_scale, storage.x_fallback, w.bank.gate_up, g,
            activation, storage.product_fp32);
    }

    v100_softcap::prepare_fp32_to_fp16<intermediate><<<assignments, 128, 0, stream>>>(
        storage.product_fp32, storage.product_fp16, storage.product_scale, storage.product_fallback,
        g.offsets + experts);

    CUDA_CHECK(cudaMemsetAsync(s.routed_sum, 0, std::size_t(tokens) * hidden * sizeof(float),
                               stream));
    if (plan.columns == 8) {
        const int blocks = std::min(max_jobs * (hidden / 32), execution.multiprocessor_count() * 4);
        grouped_down_decode_v100<<<blocks, 128, 0, stream>>>(
            storage.product_fp32, storage.product_fp16, storage.product_scale,
            storage.product_fallback, w.bank.down, g, coefficients, s.routed_sum);
    } else {
        const int blocks = std::min(max_jobs * (hidden / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_v100<<<blocks, 256, 0, stream>>>(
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
