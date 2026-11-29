#include "ops/moe/routed_swiglu/cuda/fp8/rtx5090/softcap.h"
#include "ops/moe/routed_swiglu/cuda/v100_softcap_common.cuh"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/moe/kernels/cuda/block_scaled/swiglu_activation.cuh"
#include "ops/moe/kernels/cuda/output.cuh"

#include <stdexcept>

namespace ninfer::ops::detail::moe_routed::mxfp8_softcap {
namespace {

using moe_cuda::expert_in_subset;
using moe_cuda::block_scaled::SoftcappedActivation;
using moe_cuda::block_scaled::scale_accumulator_wide;
using moe_cuda::block_scaled::clamped::Groups;
using v100_softcap::fp8_pair_to_half2;
using v100_softcap::inverse_pow2;

struct Routes {
    const int* ids;
    const float* coefficients;
    const int* mask;
    ExpertSubsetKind subset;

    __device__ bool includes(int expert) const { return expert_in_subset(subset, mask, expert); }
};

struct Addressing {
    const std::uint64_t* offsets;
    const std::uint32_t* indices;
    unsigned count;

    __device__ bool contains(int expert) const {
        if (offsets) return offsets[expert] != kExpertAbsentOffset;
        return !indices || indices[expert] < count;
    }
};

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    unsigned physical;
};

Addressing addressing(const ExpertMatrixDeviceView& bank) {
    return {bank.offsets, bank.expert_indices, bank.physical_count};
}

__device__ __forceinline__ Matrix resolve(const ExpertMatrixDeviceView& bank, int expert) {
    const auto* codes  = reinterpret_cast<const std::uint8_t*>(bank.codes);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(bank.scales);
    if (bank.offsets) {
        const auto offset = bank.offsets[expert];
        if (offset == kExpertAbsentOffset) return {};
        return {codes + offset, scales + offset, 0};
    }
    const unsigned slot = bank.expert_indices ? bank.expert_indices[expert] : unsigned(expert);
    if (slot >= bank.physical_count) return {};
    return {codes + std::uint64_t(slot) * bank.code_stride,
            scales + std::uint64_t(slot) * bank.scale_stride, slot};
}

__device__ __forceinline__ bool active(Routes routes, Addressing gate, Addressing down,
                                       int expert) {
    return routes.includes(expert) && gate.contains(expert) && down.contains(expert);
}

// Fast branchless FP8 E4M3 x 8 dot product against BF16 x 8.
template <bool Prescale>
__device__ __forceinline__ float bf16_dot_8(const uint2 weight, const uint4 x, std::uint8_t scale) {
    const unsigned words[4]{x.x, x.y, x.z, x.w};
    const unsigned raw[2]{weight.x, weight.y};
    if constexpr (Prescale) {
        const double factor = __hiloint2double((int(scale) + 896) << 20, 0);
        double sum          = 0.0;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned p = raw[pair / 2] >> (pair % 2 * 16);
            const auto w     = __half22float2(fp8_pair_to_half2(p & 255u, (p >> 8) & 255u));
            const double a   = __uint_as_float(words[pair] << 16);
            const double b   = __uint_as_float(words[pair] & 0xffff0000u);
            sum              = fma(w.x * factor, a, sum);
            sum              = fma(w.y * factor, b, sum);
        }
        return static_cast<float>(sum);
    } else {
        float low = 0.0f, high = 0.0f;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const unsigned p = raw[pair / 2] >> (pair % 2 * 16);
            const auto w     = __half22float2(fp8_pair_to_half2(p & 255u, (p >> 8) & 255u));
            const auto a     = common::bf16x2_bits_to_float2(words[pair]);
            low              = fmaf(w.x, a.x, low);
            high             = fmaf(w.y, a.y, high);
        }
        return (low + high) * common::ue8m0_to_float(scale);
    }
}

constexpr int vector_gate_threads = 256;

__global__ __launch_bounds__(vector_gate_threads) void vector_gate(const __nv_bfloat16* x,
                                                                   ExpertMatrixDeviceView bank,
                                                                   Addressing down, Routes routes,
                                                                   SoftcappedActivation activation,
                                                                   float* product) {
    const int assignment = int(blockIdx.y), expert = routes.ids[assignment];
    if (!routes.includes(expert) || !down.contains(expert)) return;
    const auto weight = resolve(bank, expert);
    if (!weight.codes) return;

    __shared__ uint4 input[hidden / 8];
    const auto* source =
        reinterpret_cast<const uint4*>(x + std::int64_t(assignment / top_k) * hidden);
    const auto large = [](uint4 values) {
        const auto high_exponent = [](unsigned pair) { return pair & (pair >> 1); };
        return (high_exponent(values.x) | high_exponent(values.y) | high_exponent(values.z) |
                high_exponent(values.w)) &
               0x20002000u;
    };
    const int tid    = int(threadIdx.x);
    const auto first = __ldg(source + tid);
    input[tid]       = first;
    unsigned extreme = large(first);
    if (tid < hidden / 8 - vector_gate_threads) {
        const int next    = tid + vector_gate_threads;
        const auto values = __ldg(source + next);
        input[next]       = values;
        extreme |= large(values);
    }
    const bool prescale = __syncthreads_or(extreme != 0);
    const int row = int(blockIdx.x) * 8 + tid / 32, lane = tid % 32;
    const auto project = [&]<bool Prescale>() {
        float gate = 0.0f, up = 0.0f;
        for (int v = lane; v < hidden / 8; v += 32) {
            const uint4 value = input[v];
            const auto dot    = [&](int r) {
                const auto codes = __ldg(
                    reinterpret_cast<const uint2*>(weight.codes + std::int64_t(r) * hidden + v * 8));
                const auto scale = __ldg(weight.scales + std::int64_t(r) * (hidden / 32) + v / 4);
                return bf16_dot_8<Prescale>(codes, value, scale);
            };
            gate += dot(row);
            up += dot(row + intermediate);
        }
        gate = common::warp_reduce_sum(gate);
        up   = common::warp_reduce_sum(up);
        if (!lane) product[std::int64_t(assignment) * intermediate + row] = activation(gate, up);
    };
    if (prescale)
        project.template operator()<true>();
    else
        project.template operator()<false>();
}

__device__ __forceinline__ float fp32_dot_8(uint2 weight, float4 x0, float4 x1) {
    const float values[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const unsigned raw[2]{weight.x, weight.y};
    float low = 0.0f, high = 0.0f;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned p = raw[pair / 2] >> (pair % 2 * 16);
        const auto w     = __half22float2(fp8_pair_to_half2(p & 255u, (p >> 8) & 255u));
        low              = fmaf(w.x, values[pair * 2], low);
        high             = fmaf(w.y, values[pair * 2 + 1], high);
    }
    return low + high;
}

template <int Rows, class Output>
__global__ __launch_bounds__(256) void vector_down(const float* product,
                                                   ExpertMatrixDeviceView bank, Addressing gate,
                                                   Routes routes, Output output) {
    const int token = int(blockIdx.y), route = int(threadIdx.x) / 32, lane = int(threadIdx.x) % 32;
    const int assignment = token * top_k + route, expert = routes.ids[assignment];
    const int row_begin = int(blockIdx.x) * Rows;
    float result[Rows]{};
    if (routes.includes(expert) && gate.contains(expert)) {
        const auto weight = resolve(bank, expert);
        if (weight.codes) {
            constexpr int vectors = intermediate / 8;
            for (int v = lane; v < vectors; v += 32) {
                const auto* source = product + std::int64_t(assignment) * intermediate + v * 8;
                const auto x0      = __ldg(reinterpret_cast<const float4*>(source));
                const auto x1      = __ldg(reinterpret_cast<const float4*>(source + 4));
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const int row = row_begin + r;
                    const auto w  = __ldg(reinterpret_cast<const uint2*>(
                        weight.codes + std::int64_t(row) * intermediate + v * 8));
                    const auto scale =
                        __ldg(weight.scales + std::int64_t(row) * (intermediate / 32) + v / 4);
                    result[r] =
                        fmaf(fp32_dot_8(w, x0, x1), common::ue8m0_to_float(scale), result[r]);
                }
            }
            const float coefficient = routes.coefficients[assignment];
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                result[r] = common::warp_reduce_sum(result[r]) * coefficient;
        }
    }
    __shared__ float partial[top_k][Rows];
    if (!lane)
        for (int r = 0; r < Rows; ++r) partial[route][r] = result[r];
    __syncthreads();
    if (threadIdx.x < Rows) {
        float value = 0.0f;
#pragma unroll
        for (int j = 0; j < top_k; ++j) value += partial[j][threadIdx.x];
        const int index = token * hidden + row_begin + int(threadIdx.x);
        output.store(index, output.initial(index, true) + value, true);
    }
}

// ---------- Grouping ----------

__global__ void group_small(Routes routes, Addressing gate, Addressing down, Groups groups,
                            int assignments, int columns) {
    __shared__ int counts[experts], scan[experts / 32], ranks[top_k * single_block_tokens];
    const int e = int(threadIdx.x);
    counts[e]   = 0;
    __syncthreads();
    for (int a = e; a < assignments; a += experts) {
        const int expert = routes.ids[a];
        ranks[a] = active(routes, gate, down, expert) ? atomicAdd(counts + expert, 1) : -1;
    }
    __syncthreads();
    v100_softcap::publish_groups<experts>(groups, counts[e], columns, scan);
    __syncthreads();
    for (int a = e; a < assignments; a += experts)
        if (ranks[a] >= 0) {
            const int expert                                      = routes.ids[a];
            groups.assignments[groups.offsets[expert] + ranks[a]] = a;
        }
}

__global__ void count_routes(Routes routes, Addressing gate, Addressing down, int* counts,
                             int assignments) {
    __shared__ int local[experts];
    local[threadIdx.x] = 0;
    __syncthreads();
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a < assignments) {
        const int e = routes.ids[a];
        if (active(routes, gate, down, e)) atomicAdd(local + e, 1);
    }
    __syncthreads();
    const int count = local[threadIdx.x];
    if (count) atomicAdd(counts + threadIdx.x, count);
}

__global__ void scan_routes(Groups groups, int columns) {
    __shared__ int scan[experts / 32];
    v100_softcap::publish_groups<experts>(groups, groups.counts[threadIdx.x], columns, scan);
}

__global__ void pack_routes(Routes routes, Addressing gate, Addressing down, Groups groups,
                            int assignments) {
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a >= assignments) return;
    const int e = routes.ids[a];
    if (active(routes, gate, down, e)) {
        const int packed           = atomicAdd(groups.cursors + e, 1);
        groups.assignments[packed] = a;
    }
}

// Decode 16 FP8 codes into 8 half2s in (0,4),(1,5),(2,6),(3,7) order per K8 (matching x_fp16).
__device__ __forceinline__ void fp8_k16_to_half2x8(uint4 packed, half2 (&b)[8]) {
    const unsigned words[4]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int first = (j / 4) * 8 + (j % 4);
        b[j]            = fp8_pair_to_half2(words[first / 4] >> ((first % 4) * 8),
                                            words[(first + 4) / 4] >> ((first % 4) * 8));
    }
}

// Per-32-K FP32 UE8M0 scaling on Volta HMMA.884 accumulators (safe across entire UE8M0 0..254 range).
__device__ __forceinline__ void accumulate_scaled_mxfp8(float (&dst)[8], const float (&g)[8],
                                                        float s0, float s1, float s4, float s5) {
    dst[0] = fmaf(g[0], s0, dst[0]);
    dst[1] = fmaf(g[1], s1, dst[1]);
    dst[2] = fmaf(g[2], s0, dst[2]);
    dst[3] = fmaf(g[3], s1, dst[3]);
    dst[4] = fmaf(g[4], s4, dst[4]);
    dst[5] = fmaf(g[5], s5, dst[5]);
    dst[6] = fmaf(g[6], s4, dst[6]);
    dst[7] = fmaf(g[7], s5, dst[7]);
}

__device__ __forceinline__ void dot_fp16_k16_mxfp8_x2(float& s0, float& s1, bool has_second,
                                                      uint4 packed_w, float scale, uint4 a0,
                                                      uint4 a1, uint4 b0, uint4 b1) {
    half2 w[8];
    fp8_k16_to_half2x8(packed_w, w);
    const auto* x0 = reinterpret_cast<const half2*>(&a0);
    const auto* x1 = reinterpret_cast<const half2*>(&a1);
    const auto* y0 = reinterpret_cast<const half2*>(&b0);
    const auto* y1 = reinterpret_cast<const half2*>(&b1);
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __half22float2(w[j]);
        const float2 xf = __half22float2(x0[j]);
        d0              = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, d0));
        if (has_second) {
            const float2 yf = __half22float2(y0[j]);
            d1              = fmaf(wf.x, yf.x, fmaf(wf.y, yf.y, d1));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wf = __half22float2(w[4 + j]);
        const float2 xf = __half22float2(x1[j]);
        d0              = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, d0));
        if (has_second) {
            const float2 yf = __half22float2(y1[j]);
            d1              = fmaf(wf.x, yf.x, fmaf(wf.y, yf.y, d1));
        }
    }
    s0 = fmaf(d0, scale, s0);
    if (has_second) s1 = fmaf(d1, scale, s1);
}

__device__ __noinline__ float2 mxfp8_gate_up_fallback_row(
    const __nv_bfloat16* x_bf16, int tok, const unsigned char* codes, const unsigned char* scales,
    int out_r) {
    constexpr int groups32 = hidden / 32;
    const auto* xb         = reinterpret_cast<const uint4*>(x_bf16 + std::int64_t(tok) * hidden);
    float gv = 0.0f, uv = 0.0f;
    for (int v = 0; v < hidden / 8; ++v) {
        const uint4 xv = __ldg(xb + v);
        const uint2 gc =
            __ldg(reinterpret_cast<const uint2*>(codes + std::int64_t(out_r) * hidden + v * 8));
        const auto gs = __ldg(scales + std::int64_t(out_r) * groups32 + v / 4);
        gv += bf16_dot_8<true>(gc, xv, gs);
        const uint2 uc = __ldg(reinterpret_cast<const uint2*>(
            codes + std::int64_t(out_r + intermediate) * hidden + v * 8));
        const auto us = __ldg(scales + std::int64_t(out_r + intermediate) * groups32 + v / 4);
        uv += bf16_dot_8<true>(uc, xv, us);
    }
    return {gv, uv};
}

__device__ __noinline__ float mxfp8_down_fallback_row(
    const float* prod_fp32, int packed, const unsigned char* codes, const unsigned char* scales,
    int out_r) {
    constexpr int groups32 = intermediate / 32;
    const float* xp        = prod_fp32 + std::int64_t(packed) * intermediate;
    float val              = 0.0f;
    for (int v = 0; v < intermediate / 8; ++v) {
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp + v * 8));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + v * 8 + 4));
        const uint2 dw  = __ldg(
            reinterpret_cast<const uint2*>(codes + std::int64_t(out_r) * intermediate + v * 8));
        const auto ds = __ldg(scales + std::int64_t(out_r) * groups32 + v / 4);
        val           = fmaf(fp32_dot_8(dw, x0, x1), common::ue8m0_to_float(ds), val);
    }
    return val;
}

// ---------- Decode/Small-T Grouped MXFP8 Gate+Up+Softcap (count<=2 coalesced + count>=3 SMEM HMMA) ----------

__global__ __launch_bounds__(128, 4) void grouped_gate_up_decode_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, Groups groups, SoftcappedActivation swiglu,
    float* __restrict__ product_fp32) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = intermediate / 16; // 72
    constexpr int kChunkK  = 128;               // 4 groups of 32 (1 group/warp -> 128B L2 line/row)
    constexpr int kXStride = kChunkK + 8;
    constexpr int groups32 = hidden / 32;       // 72
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);
    const int base_lane    = qp * 4 + (lane & 2);

    union alignas(16) {
        float partial[4][TileCols * 32];   // 4,096 B
        uint4 x_vec[2][hidden / 8];        // 9,216 B (shared by gate & up in count <= 2)
        half x_chunk[TileCols * kXStride]; // 2,176 B (shared across 4 warps in count >= 3)
    } __shared__ smem_dec;
    auto& partial = smem_dec.partial;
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
        const auto weight  = resolve(bank, expert);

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
        // Stage x_fp16 into SMEM once (reused across all 16 gate+up pairs -> avoids L1 thrashing).
        if (count <= 2 && s_fb[0] == 0u && (count == 1 || s_fb[1] == 0u)) {
            const bool has2 = (count == 2);
            const auto* x0  = reinterpret_cast<const uint4*>(
                x_fp16 + std::int64_t(s_tokens[0]) * hidden);
            const auto* x1 = has2 ? reinterpret_cast<const uint4*>(
                                        x_fp16 + std::int64_t(s_tokens[1]) * hidden)
                                  : nullptr;
            for (int i = tid; i < hidden / 8; i += 128) {
                smem_dec.x_vec[0][i] = __ldg(x0 + i);
                if (has2) smem_dec.x_vec[1][i] = __ldg(x1 + i);
            }
            __syncthreads();

            const int row_in        = tid >> 3; // 0..15 gate+up pairs
            const int sub           = tid & 7;  // 8 consecutive lanes = 128B coalesced __ldcs
            const int out_r         = row_tile * 16 + row_in;
            const auto* g_code_row  = weight.codes + std::int64_t(out_r) * hidden;
            const auto* g_scale_row = weight.scales + std::int64_t(out_r) * groups32;
            const auto* u_code_row  = weight.codes + std::int64_t(out_r + intermediate) * hidden;
            const auto* u_scale_row =
                weight.scales + std::int64_t(out_r + intermediate) * groups32;
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

#pragma unroll 2
            for (int iter = 0; iter < (hidden / 16) / 8; ++iter) { // 18 exact 128B iterations
                const int g16 = iter * 8 + sub;
                const int g32 = g16 >> 1;
                const uint4 gw  = __ldcs(reinterpret_cast<const uint4*>(g_code_row + g16 * 16));
                const float gsc = common::ue8m0_to_float(__ldcs(g_scale_row + g32));
                const uint4 uw  = __ldcs(reinterpret_cast<const uint4*>(u_code_row + g16 * 16));
                const float usc = common::ue8m0_to_float(__ldcs(u_scale_row + g32));
                const uint4 a0  = smem_dec.x_vec[0][g16 * 2 + 0];
                const uint4 a1  = smem_dec.x_vec[0][g16 * 2 + 1];
                uint4 b0{}, b1{};
                if (has2) {
                    b0 = smem_dec.x_vec[1][g16 * 2 + 0];
                    b1 = smem_dec.x_vec[1][g16 * 2 + 1];
                }
                dot_fp16_k16_mxfp8_x2(g0, g1, has2, gw, gsc, a0, a1, b0, b1);
                dot_fp16_k16_mxfp8_x2(u0, u1, has2, uw, usc, a0, a1, b0, b1);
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
                const float f0 = s_inv_scale[0];
                product_fp32[std::int64_t(s_packed[0]) * intermediate + out_r] =
                    swiglu(g0 * f0, u0 * f0);
                if (has2) {
                    const float f1 = s_inv_scale[1];
                    product_fp32[std::int64_t(s_packed[1]) * intermediate + out_r] =
                        swiglu(g1 * f1, u1 * f1);
                }
            }
            __syncthreads();
            continue;
        }

        const int local_row     = qp * 8 + r;
        const int weight_row    = row_tile * 16 + (local_row & 15) + ((local_row >> 4) * intermediate);
        const auto* x_h2        = reinterpret_cast<const uint4*>(x_fp16);
        constexpr int x_stride  = hidden / 8;
        const auto* w_code_row  = weight.codes + std::int64_t(weight_row) * hidden;
        const auto* w_scale_row = weight.scales + std::int64_t(weight_row) * groups32;

        float c[8]{};
        for (int ch = 0; ch < hidden / kChunkK; ++ch) { // 18 chunks of K=128
            const int g32     = ch * 4 + warp;
            const uint4 w_lo  = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g32 * 32));
            const uint4 w_hi  = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g32 * 32 + 16));
            const float my_sc = common::ue8m0_to_float(__ldcs(w_scale_row + g32));

            const int x_tok = tid >> 4;
            const int x_k8  = tid & 15;
            uint4 xv{};
            if (x_tok < count) {
                xv = __ldg(x_h2 + std::int64_t(s_tokens[x_tok]) * x_stride + ch * 16 + x_k8);
            }
            *reinterpret_cast<uint4*>(smem_dec.x_chunk + x_tok * kXStride + x_k8 * 8) = xv;
            __syncthreads();

            const float s0 = __shfl_sync(0xffffffffu, my_sc, base_lane);
            const float s1 = __shfl_sync(0xffffffffu, my_sc, base_lane + 1);
            const float s4 = __shfl_sync(0xffffffffu, my_sc, base_lane + 16);
            const float s5 = __shfl_sync(0xffffffffu, my_sc, base_lane + 17);

            half2 b_lo[8], b_hi[8];
            fp8_k16_to_half2x8(w_lo, b_lo);
            fp8_k16_to_half2x8(w_hi, b_hi);
            const auto* bv_lo = reinterpret_cast<const unsigned*>(b_lo);
            const auto* bv_hi = reinterpret_cast<const unsigned*>(b_hi);

            const half* xsrc = smem_dec.x_chunk + r * kXStride + warp * 32;
            const uint4 a0   = *reinterpret_cast<const uint4*>(xsrc);
            const uint4 a1   = *reinterpret_cast<const uint4*>(xsrc + 8);
            const uint4 a2   = *reinterpret_cast<const uint4*>(xsrc + 16);
            const uint4 a3   = *reinterpret_cast<const uint4*>(xsrc + 24);
            float g_acc[8]{};
            volta_qpn_mma(g_acc, a0.x, a0.y, bv_lo[0], bv_lo[1]);
            volta_qpn_mma(g_acc, a0.z, a0.w, bv_lo[2], bv_lo[3]);
            volta_qpn_mma(g_acc, a1.x, a1.y, bv_lo[4], bv_lo[5]);
            volta_qpn_mma(g_acc, a1.z, a1.w, bv_lo[6], bv_lo[7]);
            volta_qpn_mma(g_acc, a2.x, a2.y, bv_hi[0], bv_hi[1]);
            volta_qpn_mma(g_acc, a2.z, a2.w, bv_hi[2], bv_hi[3]);
            volta_qpn_mma(g_acc, a3.x, a3.y, bv_hi[4], bv_hi[5]);
            volta_qpn_mma(g_acc, a3.z, a3.w, bv_hi[6], bv_hi[7]);
            accumulate_scaled_mxfp8(c, g_acc, s0, s1, s4, s5);
            __syncthreads();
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
                const float2 gu = mxfp8_gate_up_fallback_row(x_bf16, s_tokens[col], weight.codes,
                                                             weight.scales, out_r);
                gate_val        = gu.x;
                up_val          = gu.y;
            } else {
                const int base_e = col * 32 + row_in;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    gate_val += partial[w][base_e];
                    up_val += partial[w][base_e + 16];
                }
                gate_val *= s_inv_scale[col];
                up_val *= s_inv_scale[col];
            }
            product_fp32[std::int64_t(s_packed[col]) * intermediate + out_r] =
                swiglu(gate_val, up_val);
        }
        __syncthreads();
    }
}

// ---------- Decode/Small-T Grouped MXFP8 Down (count<=2 coalesced + count>=3 barrier-free HMMA) ----------

__global__ __launch_bounds__(128, 4) void grouped_down_decode_v100(
    const float* __restrict__ prod_fp32, const std::uint16_t* __restrict__ prod_fp16,
    const float* __restrict__ prod_scale, const std::uint8_t* __restrict__ prod_fallback,
    ExpertMatrixDeviceView bank, Groups groups, const float* __restrict__ coefficients,
    float* __restrict__ routed_sum) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = hidden / 32; // 72
    constexpr int groups32 = intermediate / 32; // 36
    const int total_jobs   = *groups.jobs;
    const int total_work   = total_jobs * RowTiles;
    const int tid          = int(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int qp           = (lane >> 2) & 3;
    const int r            = (lane & 3) + ((lane >> 4) << 2);
    const int base_lane    = qp * 4 + (lane & 2);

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
        const auto weight  = resolve(bank, expert);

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
            const int row_in = tid >> 2; // 0..31
            const int sub    = tid & 3;  // 4 consecutive lanes = 64B
            const int out_r  = row_tile * 32 + row_in;
            const auto* x0   = reinterpret_cast<const uint4*>(
                prod_fp16 + std::int64_t(s_packed[0]) * intermediate);
            const auto* x1 = has2 ? reinterpret_cast<const uint4*>(
                                        prod_fp16 + std::int64_t(s_packed[1]) * intermediate)
                                  : nullptr;
            const auto* w_code_row  = weight.codes + std::int64_t(out_r) * intermediate;
            const auto* w_scale_row = weight.scales + std::int64_t(out_r) * groups32;
            float v0 = 0.0f, v1 = 0.0f;

#pragma unroll 2
            for (int iter = 0; iter < (intermediate / 16) / 4; ++iter) { // 18 exact 64B iterations
                const int g16   = iter * 4 + sub;
                const int g32   = g16 >> 1;
                const uint4 dw  = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g16 * 16));
                const float dsc = common::ue8m0_to_float(__ldcs(w_scale_row + g32));
                const uint4 a0  = __ldg(x0 + g16 * 2 + 0);
                const uint4 a1  = __ldg(x0 + g16 * 2 + 1);
                uint4 b0{}, b1{};
                if (has2) {
                    b0 = __ldg(x1 + g16 * 2 + 0);
                    b1 = __ldg(x1 + g16 * 2 + 1);
                }
                dot_fp16_k16_mxfp8_x2(v0, v1, has2, dw, dsc, a0, a1, b0, b1);
            }
            v0 += __shfl_xor_sync(0xffffffffu, v0, 2, 4);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1, 4);
            if (has2) {
                v1 += __shfl_xor_sync(0xffffffffu, v1, 2, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 1, 4);
            }
            if (sub == 0) {
                const auto finish_col = [&](int col, float val) {
                    const float f = s_inv_scale[col] * s_coeff[col];
                    val = isfinite(f) ? val * f
                                      : scale_accumulator_wide(val, s_inv_scale[col], s_coeff[col]);
                    atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * hidden + out_r, val);
                };
                finish_col(0, v0);
                if (has2) finish_col(1, v1);
            }
            __syncthreads();
            continue;
        }

        const int weight_row    = row_tile * 32 + qp * 8 + r;
        const auto* a_h2        = reinterpret_cast<const uint4*>(prod_fp16);
        constexpr int a_stride  = intermediate / 8;
        const auto* w_code_row  = weight.codes + std::int64_t(weight_row) * intermediate;
        const auto* w_scale_row = weight.scales + std::int64_t(weight_row) * groups32;
        const auto* a_tok_ptr   = r < count ? (a_h2 + std::int64_t(s_packed[r]) * a_stride) : nullptr;

        float c[8]{};
        constexpr int per_warp = groups32 / 4; // 9

#pragma unroll 3
        for (int ch = 0; ch < per_warp; ++ch) {
            const int g32     = ch * 4 + warp;
            const float my_sc = common::ue8m0_to_float(__ldcs(w_scale_row + g32));
            const float s0    = __shfl_sync(0xffffffffu, my_sc, base_lane);
            const float s1    = __shfl_sync(0xffffffffu, my_sc, base_lane + 1);
            const float s4    = __shfl_sync(0xffffffffu, my_sc, base_lane + 16);
            const float s5    = __shfl_sync(0xffffffffu, my_sc, base_lane + 17);

            const uint4 w_lo = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g32 * 32));
            const uint4 w_hi = __ldcs(reinterpret_cast<const uint4*>(w_code_row + g32 * 32 + 16));
            half2 b_lo[8], b_hi[8];
            fp8_k16_to_half2x8(w_lo, b_lo);
            fp8_k16_to_half2x8(w_hi, b_hi);
            const auto* bv_lo = reinterpret_cast<const unsigned*>(b_lo);
            const auto* bv_hi = reinterpret_cast<const unsigned*>(b_hi);

            uint4 a0{}, a1{}, a2{}, a3{};
            if (a_tok_ptr) {
                a0 = __ldg(a_tok_ptr + g32 * 4 + 0);
                a1 = __ldg(a_tok_ptr + g32 * 4 + 1);
                a2 = __ldg(a_tok_ptr + g32 * 4 + 2);
                a3 = __ldg(a_tok_ptr + g32 * 4 + 3);
            }
            float g_acc[8]{};
            volta_qpn_mma(g_acc, a0.x, a0.y, bv_lo[0], bv_lo[1]);
            volta_qpn_mma(g_acc, a0.z, a0.w, bv_lo[2], bv_lo[3]);
            volta_qpn_mma(g_acc, a1.x, a1.y, bv_lo[4], bv_lo[5]);
            volta_qpn_mma(g_acc, a1.z, a1.w, bv_lo[6], bv_lo[7]);
            volta_qpn_mma(g_acc, a2.x, a2.y, bv_hi[0], bv_hi[1]);
            volta_qpn_mma(g_acc, a2.z, a2.w, bv_hi[2], bv_hi[3]);
            volta_qpn_mma(g_acc, a3.x, a3.y, bv_hi[4], bv_hi[5]);
            volta_qpn_mma(g_acc, a3.z, a3.w, bv_hi[6], bv_hi[7]);
            accumulate_scaled_mxfp8(c, g_acc, s0, s1, s4, s5);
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
                val = mxfp8_down_fallback_row(prod_fp32, s_packed[col], weight.codes, weight.scales,
                                              out_r) *
                      s_coeff[col];
            } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) val += partial[w][e];
                const float f = s_inv_scale[col] * s_coeff[col];
                val = isfinite(f) ? val * f : scale_accumulator_wide(val, s_inv_scale[col], s_coeff[col]);
            }
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * hidden + out_r, val);
        }
        __syncthreads();
    }
}

// ---------- Prefill 2D SMEM-Staged Volta HMMA.884 MXFP8 (BM=128, BN=64, BK=32, 256 threads) ----------

__device__ __forceinline__ void decode_fp8_k16_to_smem(half* dst, uint4 packed) {
    __align__(16) half2 h[8];
    fp8_k16_to_half2x8(packed, h);
    *reinterpret_cast<uint4*>(dst)     = *reinterpret_cast<const uint4*>(h);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h + 4);
}

__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, Groups groups, SoftcappedActivation swiglu,
    float* __restrict__ product_fp32) {
    constexpr int kBM      = 128; // 64 gate + 64 up
    constexpr int kBN      = 64;
    constexpr int kBK      = 32;
    constexpr int kStride  = kBK + 8;           // 40 halves (16B aligned)
    constexpr int RowTiles = intermediate / 64; // 18
    constexpr int groups32 = hidden / 32;       // 72 exact K-tiles
    constexpr int x_stride = hidden / 8;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 10,240 B
            half x_s[kBN * kStride]; //  5,120 B
            float w_scale[kBM];      //    512 B
        } stage;
        float out_s[kBN * kBM];      // 32,768 B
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
    const int warp_m     = warp & 1;
    const int warp_n     = warp >> 1;

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;  // 0..1 (2 consecutive threads = 32B sector per row)
    const int xt     = tid >> 2; // 0..63
    const int xk8    = tid & 3;  // 0..3 (4 consecutive threads = 64B per token)
    const auto* x_h2 = reinterpret_cast<const uint4*>(x_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = resolve(bank, expert);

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
        const auto* w_code_row  = weight.codes + std::int64_t(g_w_row) * hidden;
        const auto* w_scale_row = weight.scales + std::int64_t(g_w_row) * groups32;
        const auto* x_ptr       = xt < count ? (x_h2 + std::int64_t(s_tokens[xt]) * x_stride) : nullptr;

        uint4 rw         = __ldg(reinterpret_cast<const uint4*>(w_code_row + w_half * 16));
        std::uint8_t rsc = w_half == 0 ? __ldg(w_scale_row) : 0u;
        uint4 rx         = x_ptr ? __ldg(x_ptr + xk8) : uint4{};

        float c[2][2][8]{};
        for (int g32 = 0; g32 < groups32; ++g32) {
            decode_fp8_k16_to_smem(smem.stage.w_s + w_row * kStride + w_half * 16, rw);
            if (w_half == 0) smem.stage.w_scale[w_row] = common::ue8m0_to_float(rsc);
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt * kStride + xk8 * 8) = rx;
            __syncthreads();

            if (g32 + 1 < groups32) {
                const int ng = g32 + 1;
                rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + ng * 32 + w_half * 16));
                if (w_half == 0) rsc = __ldg(w_scale_row + ng);
                rx = x_ptr ? __ldg(x_ptr + ng * 4 + xk8) : uint4{};
            }

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int base_r = warp_m * 64 + mi * 32 + qp * 8 + (lane & 2);
                const float s0   = smem.stage.w_scale[base_r];
                const float s1   = smem.stage.w_scale[base_r + 1];
                const float s4   = smem.stage.w_scale[base_r + 4];
                const float s5   = smem.stage.w_scale[base_r + 5];
                const int wr     = warp_m * 64 + mi * 32 + qp * 8 + r;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    float g_acc[8]{};
#pragma unroll
                    for (int k8 = 0; k8 < kBK; k8 += 8) {
                        const uint4 b =
                            *reinterpret_cast<const uint4*>(smem.stage.w_s + wr * kStride + k8);
                        const uint4 a =
                            *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                        volta_qpn_mma(g_acc, a.x, a.y, b.x, b.y);
                        volta_qpn_mma(g_acc, a.z, a.w, b.z, b.w);
                    }
                    accumulate_scaled_mxfp8(c[mi][ni], g_acc, s0, s1, s4, s5);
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
                const float2 gu = mxfp8_gate_up_fallback_row(x_bf16, s_tokens[col], weight.codes,
                                                             weight.scales, out_r);
                gate_val        = gu.x;
                up_val          = gu.y;
            } else {
                gate_val = smem.out_s[col * kBM + row_in] * s_inv_scale[col];
                up_val   = smem.out_s[col * kBM + row_in + 64] * s_inv_scale[col];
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
    constexpr int kBK      = 32;
    constexpr int kStride  = kBK + 8;
    constexpr int RowTiles = hidden / kBM;       // 18
    constexpr int groups32 = intermediate / 32;  // 36 exact K-tiles
    constexpr int a_stride = intermediate / 8;

    __shared__ __align__(16) half w_s[kBM * kStride]; // 10,240 B
    __shared__ __align__(16) half x_s[kBN * kStride]; //  5,120 B
    __shared__ float w_scale[kBM];                    //    512 B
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
    const int xt     = tid >> 2;
    const int xk8    = tid & 3;
    const auto* a_h2 = reinterpret_cast<const uint4*>(prod_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = resolve(bank, expert);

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

        const int g_w_row       = row_tile * kBM + w_row;
        const auto* w_code_row  = weight.codes + std::int64_t(g_w_row) * intermediate;
        const auto* w_scale_row = weight.scales + std::int64_t(g_w_row) * groups32;
        const auto* x_ptr       = xt < count ? (a_h2 + std::int64_t(s_packed[xt]) * a_stride) : nullptr;

        uint4 rw         = __ldg(reinterpret_cast<const uint4*>(w_code_row + w_half * 16));
        std::uint8_t rsc = w_half == 0 ? __ldg(w_scale_row) : 0u;
        uint4 rx         = x_ptr ? __ldg(x_ptr + xk8) : uint4{};

        float c[2][2][8]{};
        for (int g32 = 0; g32 < groups32; ++g32) {
            decode_fp8_k16_to_smem(w_s + w_row * kStride + w_half * 16, rw);
            if (w_half == 0) w_scale[w_row] = common::ue8m0_to_float(rsc);
            *reinterpret_cast<uint4*>(x_s + xt * kStride + xk8 * 8) = rx;
            __syncthreads();

            if (g32 + 1 < groups32) {
                const int ng = g32 + 1;
                rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + ng * 32 + w_half * 16));
                if (w_half == 0) rsc = __ldg(w_scale_row + ng);
                rx = x_ptr ? __ldg(x_ptr + ng * 4 + xk8) : uint4{};
            }

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int base_r = warp_m * 64 + mi * 32 + qp * 8 + (lane & 2);
                const float s0   = w_scale[base_r];
                const float s1   = w_scale[base_r + 1];
                const float s4   = w_scale[base_r + 4];
                const float s5   = w_scale[base_r + 5];
                const int wr     = warp_m * 64 + mi * 32 + qp * 8 + r;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    float g_acc[8]{};
#pragma unroll
                    for (int k8 = 0; k8 < kBK; k8 += 8) {
                        const uint4 b = *reinterpret_cast<const uint4*>(w_s + wr * kStride + k8);
                        const uint4 a = *reinterpret_cast<const uint4*>(x_s + xr * kStride + k8);
                        volta_qpn_mma(g_acc, a.x, a.y, b.x, b.y);
                        volta_qpn_mma(g_acc, a.z, a.w, b.z, b.w);
                    }
                    accumulate_scaled_mxfp8(c[mi][ni], g_acc, s0, s1, s4, s5);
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
                        const float f = s_inv_scale[local_t] * s_coeff[local_t];
                        const float val =
                            isfinite(f)
                                ? c[mi][ni][i] * f
                                : scale_accumulator_wide(c[mi][ni][i], s_inv_scale[local_t],
                                                         s_coeff[local_t]);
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
                const float val = mxfp8_down_fallback_row(prod_fp32, s_packed[col], weight.codes,
                                                          weight.scales, out_r) *
                                  s_coeff[col];
                atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * hidden + out_r, val);
            }
        }
        __syncthreads();
    }
}

} // namespace

void launch(const Tensor& input, const SwiGLUProfile& profile, const CudaSwiGLUExperts& weights,
            const ExpertRoutes& routes, ExpertSubset subset, MoeEpilogue epilogue, Tensor& output,
            Plan plan, const Storage& storage, CudaExecutionView execution) {
    const auto stream = execution.stream();
    const int tokens = input.ne[1], assignments = tokens * top_k;
    const auto* x    = static_cast<const __nv_bfloat16*>(input.data);
    const auto& bank = weights.bank;
    const Routes r{static_cast<const int*>(routes.ids.data),
                   static_cast<const float*>(routes.coefficients.data),
                   static_cast<const int*>(subset.mask.data), subset.kind};
    const SoftcappedActivation activation(*profile.softcap);

    if (!plan.grouped()) {
        moe_cuda::with_output(output, epilogue, [&](auto destination) {
            vector_gate<<<dim3(intermediate / 8, assignments), vector_gate_threads, 0, stream>>>(
                x, bank.gate_up, addressing(bank.down), r, activation, storage.vector_product);
            constexpr int rows = 4;
            vector_down<rows><<<dim3(hidden / rows, tokens), 256, 0, stream>>>(
                storage.vector_product, bank.down, addressing(bank.gate_up), r, destination);
            CUDA_CHECK(cudaGetLastError());
        });
        return;
    }

    const auto gate = addressing(bank.gate_up), down = addressing(bank.down);
    const int cols  = plan.columns(); // 8 for Grouped8, 64 for Grouped64
    if (plan.single_block) {
        group_small<<<1, experts, 0, stream>>>(r, gate, down, storage.groups, assignments, cols);
    } else {
        CUDA_CHECK(cudaMemsetAsync(storage.groups.counts, 0, experts * sizeof(int), stream));
        const int blocks = common::div_up(assignments, experts);
        count_routes<<<blocks, experts, 0, stream>>>(r, gate, down, storage.groups.counts,
                                                     assignments);
        scan_routes<<<1, experts, 0, stream>>>(storage.groups, cols);
        pack_routes<<<(assignments + 255) / 256, 256, 0, stream>>>(r, gate, down, storage.groups,
                                                                   assignments);
    }

    v100_softcap::prepare_bf16_to_fp16<hidden><<<tokens, 128, 0, stream>>>(
        x, storage.x_fp16, storage.x_scale, storage.x_fallback, tokens);

    const int max_jobs = job_capacity(plan, assignments);
    if (cols == 8) {
        const int blocks = std::min(max_jobs * (hidden / 32), execution.multiprocessor_count() * 4);
        grouped_gate_up_decode_v100<<<blocks, 128, 0, stream>>>(
            x, storage.x_fp16, storage.x_scale, storage.x_fallback, bank.gate_up, storage.groups,
            activation, storage.product_fp32);
    } else {
        const int blocks = std::min(max_jobs * (hidden / 128), execution.multiprocessor_count() * 4);
        grouped_gate_up_prefill_v100<<<blocks, 256, 0, stream>>>(
            x, storage.x_fp16, storage.x_scale, storage.x_fallback, bank.gate_up, storage.groups,
            activation, storage.product_fp32);
    }

    v100_softcap::prepare_fp32_to_fp16<intermediate><<<assignments, 128, 0, stream>>>(
        storage.product_fp32, storage.product_fp16, storage.product_scale, storage.product_fallback,
        storage.groups.offsets + experts);

    CUDA_CHECK(cudaMemsetAsync(storage.sum, 0, std::size_t(tokens) * hidden * sizeof(float),
                               stream));
    if (cols == 8) {
        const int blocks = std::min(max_jobs * (hidden / 32), execution.multiprocessor_count() * 4);
        grouped_down_decode_v100<<<blocks, 128, 0, stream>>>(
            storage.product_fp32, storage.product_fp16, storage.product_scale,
            storage.product_fallback, bank.down, storage.groups, r.coefficients, storage.sum);
    } else {
        const int blocks = std::min(max_jobs * (hidden / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_v100<<<blocks, 256, 0, stream>>>(
            storage.product_fp32, storage.product_fp16, storage.product_scale,
            storage.product_fallback, bank.down, storage.groups, r.coefficients, storage.sum);
    }

    moe_cuda::with_output(output, epilogue, [&](auto destination) {
        const int elements = tokens * hidden;
        v100_softcap::store_routed_sum<<<(elements / 4 + 255) / 256, 256, 0, stream>>>(
            storage.sum, destination, elements);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::moe_routed::mxfp8_softcap
