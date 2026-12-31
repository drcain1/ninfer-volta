#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/ops/moe/types.h"
#include "common/moe/bucket_hash.h"
#if defined(__CUDACC__)
#include "shared/cuda/primitives/quant/csf32.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

#include <climits>
#include <cstdint>

namespace ninfer::ops::v100::moe {

[[nodiscard]] inline bool per_assignment_input(const ExpertActivationCalibration& cal) noexcept {
    return cal.gate_up_scales != nullptr && cal.gate_up_count > 1;
}

[[nodiscard]] inline bool is_exl3_qtype(QType q) noexcept {
    return q == QType::EXL3_MUL1_B2 || q == QType::EXL3_MUL1_B3 || q == QType::EXL3_MUL1_B4;
}

struct PreQuantizedInput {
    std::uint32_t kind             = 0;
    const std::uint8_t* codes      = nullptr;
    const void* scales             = nullptr;
    std::int32_t scale_stride      = 0;
    std::int32_t scale_tile_tokens = 0;
    std::int32_t fp8_group_k       = 0;
    float nvfp4_divisor            = 1.0F;
};

struct DeviceValidity {
    const std::int32_t* valid_columns = nullptr;
    std::int32_t stride_per_row       = 1;
    std::uint32_t active_offset       = 0;
    const std::int32_t* active_limit  = nullptr;

#if defined(__CUDACC__)
    __device__ __forceinline__ std::int32_t live_tokens(std::int32_t cap) const noexcept {
        if (!active_limit) { return cap; }
        const std::int32_t lim = *active_limit;
        if (lim <= 0 || static_cast<std::uint32_t>(lim) <= active_offset) { return 0; }
        const std::uint32_t rel = static_cast<std::uint32_t>(lim) - active_offset;
        return rel < static_cast<std::uint32_t>(cap) ? static_cast<std::int32_t>(rel) : cap;
    }

    __device__ __forceinline__ bool is_valid(std::int32_t t, std::int32_t cap) const noexcept {
        return static_cast<std::uint32_t>(t) < static_cast<std::uint32_t>(live_tokens(cap)) &&
               column_valid(t);
    }

    __device__ __forceinline__ bool column_valid(std::int32_t t) const noexcept {
        if (!valid_columns) { return true; }
        const std::int32_t row = t / stride_per_row;
        const std::int32_t col = t % stride_per_row;
        return col < valid_columns[row];
    }
#endif
};

[[nodiscard]] inline DeviceValidity make_device_validity(const MoeExecOptions& opts) noexcept {
    return DeviceValidity{
        opts.validity.valid_columns.data
            ? static_cast<const std::int32_t*>(opts.validity.valid_columns.data)
            : nullptr,
        opts.validity.stride_per_row,
        opts.validity.active_offset,
        opts.validity.active_limit.data
            ? static_cast<const std::int32_t*>(opts.validity.active_limit.data)
            : nullptr,
    };
}

struct DeviceSubset {
    ExpertSubsetKind kind                         = ExpertSubsetKind::All;
    const std::uint32_t* mask                     = nullptr;
    std::uint32_t token_offset                    = 0;
    std::uint32_t experts                         = 0;
    const std::uint32_t* global_active_tokens_dev = nullptr;
    std::uint32_t token_block_size                = 0;
    std::uint32_t token_block_gap                 = 0;

#if defined(__CUDACC__)
    __device__ __forceinline__ bool valid_route(std::int32_t expert_id) const noexcept {
        return static_cast<std::uint32_t>(expert_id) < experts;
    }

    __device__ __forceinline__ bool selects(std::int32_t expert_id,
                                            std::int32_t token_idx) const noexcept {
        return valid_route(expert_id) && selects_valid(expert_id, token_idx);
    }

    __device__ __forceinline__ bool selects_valid(std::int32_t expert_id,
                                                  std::int32_t token_idx) const noexcept {
        switch (kind) {
        case ExpertSubsetKind::All:
            return true;
        case ExpertSubsetKind::None:
            return false;
        case ExpertSubsetKind::MaskOnes:
            return mask[expert_id] != 0U;
        case ExpertSubsetKind::MaskZeros:
            return mask[expert_id] == 0U;
        case ExpertSubsetKind::ReplicaGated: {
            const auto meta = mask[expert_id];
            const auto idx  = meta & 0xffU;
            if (idx == 0xffU) { return false; }
            const auto replicas = (meta >> 8) & 0xffU;
            if (replicas <= 1U) { return true; }
            const auto wake   = (meta >> 16) << 3;
            const auto tokens = global_active_tokens_dev ? *global_active_tokens_dev : 0U;
            const auto active = wake ? min(replicas, 1U + tokens / wake) : replicas;
            if (active <= 1U) { return idx == 0U; }
            auto token = token_offset + static_cast<std::uint32_t>(token_idx);
            if (token_block_gap) {
                token += (static_cast<std::uint32_t>(token_idx) / token_block_size) * token_block_gap;
            }
            return common::moe_bucket32(token, static_cast<std::uint32_t>(expert_id)) % active == idx;
        }
        }
        return false;
    }
#endif
};

[[nodiscard]] inline DeviceSubset make_device_subset(const ExpertSubset& subset,
                                                     std::uint32_t global_token_offset,
                                                     std::int32_t experts) noexcept {
    return DeviceSubset{
        subset.kind,
        subset.mask.data ? static_cast<const std::uint32_t*>(subset.mask.data) : nullptr,
        global_token_offset,
        static_cast<std::uint32_t>(experts),
        subset.global_active_tokens_dev,
        subset.token_block_size,
        subset.token_block_gap,
    };
}

[[nodiscard]] inline ExpertMatrixDeviceView single_weight_as_expert_view(const Weight& w) noexcept {
    ExpertMatrixDeviceView v{};
    v.codes          = static_cast<const std::byte*>(w.qdata ? w.qdata : w.payload);
    v.high           = static_cast<const std::byte*>(w.qhigh);
    v.scales         = static_cast<const std::byte*>(w.scales);
    v.format         = w.qtype;
    v.layout         = w.layout;
    v.physical_count = 1;
    v.csf.first      = w.csf;
    return v;
}

#if defined(__CUDACC__)

__device__ __forceinline__ uint2 streaming_load_u2(const void* ptr) noexcept {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void observe_route_tokens(const std::int32_t* ids, int tokens, int top_k,
                                                     DeviceValidity validity,
                                                     MoeHitCounter counter) {
    if ((!counter.valid_token_count && !counter.coact_sample_dev) || blockIdx.x || blockIdx.y ||
        blockIdx.z || threadIdx.x >= 32) {
        return;
    }
    const auto live = validity.live_tokens(tokens);
    const auto lane = threadIdx.x;
    const auto cap  = counter.coact_sample_dev ? counter.coact_sample_tokens : 0U;
    unsigned count  = 0;
    unsigned sample = 0;
    for (int base = 0; base < live; base += 32) {
        if (sample >= cap && (!counter.valid_token_count || !validity.valid_columns)) { break; }
        const int t = base + static_cast<int>(lane);
        auto mask   = __ballot_sync(0xffffffffU, t < live && validity.column_valid(t));
        count += __popc(mask);
        while (mask && sample < cap) {
            const int src = base + __ffs(mask) - 1;
            for (int k = static_cast<int>(lane); k < top_k; k += 32) {
                counter.coact_sample_dev[sample * top_k + k] = ids[src * top_k + k];
            }
            ++sample;
            mask &= mask - 1U;
        }
    }
    for (unsigned a = sample * static_cast<unsigned>(top_k) + lane;
         a < cap * static_cast<unsigned>(top_k); a += 32U) {
        counter.coact_sample_dev[a] = -1;
    }
    if (counter.valid_token_count && lane == 0) {
        const auto bank = counter.bank_dev ? (*counter.bank_dev & 1U) : 0U;
        atomicAdd(counter.valid_token_count + bank,
                  validity.valid_columns ? count : static_cast<unsigned>(live));
    }
}

struct ResolvedExpertMatrix {
    const std::byte* codes  = nullptr;
    const std::byte* high   = nullptr;
    const std::byte* scales = nullptr;
    float matrix_scale      = 1.0F;
    Csf32ScaleView csf{};
    bool valid              = false;
};

__device__ __forceinline__ ResolvedExpertMatrix
resolve_expert_matrix(const ExpertMatrixDeviceView& view, std::int32_t logical_expert) noexcept {
    ResolvedExpertMatrix out;
    std::uint64_t phys   = static_cast<std::uint64_t>(logical_expert);
    std::uint64_t offset = 0;
    const bool indexed   = (view.offsets != nullptr);
    if (indexed) {
        offset = view.offsets[logical_expert];
        if (offset == kExpertAbsentOffset) { return out; }
    } else if (view.expert_indices != nullptr) {
        const std::uint32_t idx = view.expert_indices[logical_expert];
        if (idx == UINT32_MAX) { return out; }
        phys = static_cast<std::uint64_t>(idx);
    }

    out.codes = view.codes + (indexed ? offset : (phys * view.code_stride));
    if (view.high) {
        out.high = view.high + (indexed ? offset : (phys * view.high_stride));
    }
    if (view.scales) {
        out.scales = view.scales + (indexed ? offset : (phys * view.scale_stride));
    }
    if (view.matrix_scales) {
        out.matrix_scale = view.matrix_scales[phys * view.matrix_scale_stride];
    }
    if (view.layout == QuantLayout::Csf32) {
        out.csf = common::csf32_dev::expert_csf_view(view.csf, phys);
    }
    out.valid = true;
    return out;
}

__device__ __forceinline__ float
resolve_activation_divisor(const ExpertActivationCalibration& cal, bool is_down,
                           std::int32_t logical_expert) noexcept {
    const float* arr  = is_down ? cal.down_scales : cal.gate_up_scales;
    const auto count  = is_down ? cal.down_count : cal.gate_up_count;
    const float value = arr ? arr[count > 1U ? logical_expert : 0]
                            : (is_down ? cal.down_scalar : cal.gate_up_scalar);
    return value == 0.0F ? 1.0F : value;
}

__device__ __forceinline__ float
resolve_gate_up_input_divisor(float explicit_div, const ExpertActivationCalibration& cal,
                              std::int32_t logical_expert) noexcept {
    if (cal.gate_up_count <= 1U && explicit_div > 0.0F) { return explicit_div; }
    return resolve_activation_divisor(cal, false, logical_expert);
}

// Safe NVFP4 global rescaling that never overflows/underflows FP32 intermediate products
// even when act_div or weight_scale is 2^64 or 2^-64.
__device__ __forceinline__ float nvfp4_rescale_gate_up(float dot_raw, float act_div,
                                                       float w_scale, bool is_mul) noexcept {
    const double d = static_cast<double>(dot_raw);
    const double a = static_cast<double>(act_div);
    const double w = static_cast<double>(w_scale);
    return static_cast<float>(is_mul ? ((d * w) / a) : (d / (a * w)));
}

__device__ __forceinline__ float nvfp4_rescale_down(float dot_raw, float act_div, float w_scale,
                                                    float coeff, bool is_mul) noexcept {
    const double d = static_cast<double>(dot_raw);
    const double c = static_cast<double>(coeff);
    const double a = static_cast<double>(act_div);
    const double w = static_cast<double>(w_scale);
    return static_cast<float>(is_mul ? (((d * c) * w) / a) : ((d * c) / (a * w)));
}

// Fast branchless E4M3FN pair -> FP16 pair (exact including all subnormals and NaN).
__device__ __forceinline__ half2 v100_fp8_pair_to_half2(unsigned lo, unsigned hi) noexcept {
    const unsigned packed = (lo & 255u) | ((hi & 255u) << 16);
    unsigned bits         = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    if ((lo & 127u) == 127u) { bits |= 0x7fffu; }
    if ((hi & 127u) == 127u) { bits |= 0x7fff0000u; }
    return __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(256.0f));
}

// Fast branchless NVFP4 (8 nibbles in 32-bit word) -> 4 half2s in (0,4),(1,5),(2,6),(3,7) order,
// scaled by E4M3 group scale (100% bit-exact in FP16 for all finite E2M1 * E4M3 <= 2688).
__device__ __forceinline__ void v100_nvfp4_word_to_half2x4(unsigned word, half2 scale2,
                                                           half2 (&out)[4]) noexcept {
    const half2 rebias = __float2half2_rn(16384.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bits =
            ((word << (12 - 4 * j)) & 0x80008000u) |
            (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
        out[j] = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&bits), rebias), scale2);
    }
}

// Linear-order variant: outputs (0,1),(2,3),(4,5),(6,7) for pairing with linear FP16 activations.
__device__ __forceinline__ void v100_nvfp4_word_to_half2x4_linear(unsigned word, half2 scale2,
                                                                  half2 (&out)[4]) noexcept {
    half2 p[4];
    v100_nvfp4_word_to_half2x4(word, scale2, p);
    out[0] = __lows2half2(p[0], p[1]);
    out[1] = __lows2half2(p[2], p[3]);
    out[2] = __highs2half2(p[0], p[1]);
    out[3] = __highs2half2(p[2], p[3]);
}

// Returns true iff a BF16 16-bit word converts to FP16 with zero rounding error (exact).
// Exact for +/-0 and all normal BF16 values with exponent in [-14, +15].
__device__ __forceinline__ bool bf16_word_exact_in_fp16(unsigned bits16) noexcept {
    const unsigned mag = bits16 & 0x7fffu;
    return mag == 0u || (mag >= 0x3880u && mag <= 0x477fu);
}

// Convert 8 packed BF16 values (uint4) -> 8 packed FP16 values (uint4), setting `fb = true` if any
// element is non-finite or outside exact FP16 normal range [-14, 15].
__device__ __forceinline__ uint4 bf16_u4_to_fp16_u4_checked(uint4 raw, bool& fb) noexcept {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0xffffu;
        const unsigned hi = words[j] >> 16;
        if (!bf16_word_exact_in_fp16(lo) || !bf16_word_exact_in_fp16(hi)) { fb = true; }
        h[j] = __floats2half2_rn(__uint_as_float(lo << 16), __uint_as_float(hi << 16));
    }
    return *reinterpret_cast<const uint4*>(h);
}

// Accumulate one K-group's Volta HMMA.884 output `g_acc[8]` scaled by per-row weight scales
// `my_sc` held by each lane in the warp (`qp = (lane >> 2) & 3`, `r = (lane & 3) + ((lane >> 4) << 2)`).
__device__ __forceinline__ void volta_hmma_accum_row_scaled(float (&c)[8], const float (&g_acc)[8],
                                                            float my_sc, int lane) noexcept {
    const int qp        = (lane >> 2) & 3;
    const int base_lane = qp * 4 + (lane & 2);
    const float s0      = __shfl_sync(0xffffffffu, my_sc, base_lane);
    const float s1      = __shfl_sync(0xffffffffu, my_sc, base_lane + 1);
    const float s4      = __shfl_sync(0xffffffffu, my_sc, base_lane + 16);
    const float s5      = __shfl_sync(0xffffffffu, my_sc, base_lane + 17);
    c[0]                = fmaf(g_acc[0], s0, c[0]);
    c[2]                = fmaf(g_acc[2], s0, c[2]);
    c[1]                = fmaf(g_acc[1], s1, c[1]);
    c[3]                = fmaf(g_acc[3], s1, c[3]);
    c[4]                = fmaf(g_acc[4], s4, c[4]);
    c[6]                = fmaf(g_acc[6], s4, c[6]);
    c[5]                = fmaf(g_acc[5], s5, c[5]);
    c[7]                = fmaf(g_acc[7], s5, c[7]);
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::v100::moe
