#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "targets/v100/linear_attention/causal_conv/launch.h"
#include "targets/v100/linear_attention/core/state_io.cuh"

#include <algorithm>
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::v100::linear_attn {
namespace {

__device__ __forceinline__ float apply_act(float v, bool apply_silu) {
    return apply_silu ? common::silu(v) : v;
}

template <bool WeightFp32>
__device__ __forceinline__ float2 load_weight_2(const void* weight, std::int64_t off) {
    if constexpr (WeightFp32) {
        return common::load_vec<float2>(static_cast<const float*>(weight) + off);
    } else {
        return __bfloat1622float2(
            common::load_vec<__nv_bfloat162>(static_cast<const __nv_bfloat16*>(weight) + off));
    }
}

template <bool WeightFp32>
__device__ __forceinline__ float load_weight_1(const void* weight, std::int64_t off) {
    if constexpr (WeightFp32) { return static_cast<const float*>(weight)[off]; }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[off]);
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_2(const CausalConvOutputDesc& out, std::int64_t col,
                                            std::int32_t c_base, std::int32_t channels,
                                            std::uint32_t packed) {
    if constexpr (!IsSplit) {
        common::store_vec(static_cast<__nv_bfloat16*>(out.out0) + col * channels + c_base, packed);
    } else {
        (void)channels;
        if (c_base < out.c0) {
            common::store_vec(static_cast<__nv_bfloat16*>(out.out0) + col * out.c0 + c_base,
                              packed);
        } else if (c_base < out.c0 + out.c1) {
            common::store_vec(
                static_cast<__nv_bfloat16*>(out.out1) + col * out.c1 + (c_base - out.c0), packed);
        } else {
            common::store_vec(static_cast<__nv_bfloat16*>(out.out2) + col * out.c2 +
                                  (c_base - out.c0 - out.c1),
                              packed);
        }
    }
}

template <bool IsSplit>
__device__ __forceinline__ void store_out_1(const CausalConvOutputDesc& out, std::int64_t col,
                                            std::int32_t c, std::int32_t channels,
                                            __nv_bfloat16 val) {
    if constexpr (!IsSplit) {
        static_cast<__nv_bfloat16*>(out.out0)[col * channels + c] = val;
    } else {
        (void)channels;
        if (c < out.c0) {
            static_cast<__nv_bfloat16*>(out.out0)[col * out.c0 + c] = val;
        } else if (c < out.c0 + out.c1) {
            static_cast<__nv_bfloat16*>(out.out1)[col * out.c1 + (c - out.c0)] = val;
        } else {
            static_cast<__nv_bfloat16*>(out.out2)[col * out.c2 + (c - out.c0 - out.c1)] = val;
        }
    }
}

__device__ __forceinline__ std::int32_t find_segment(const std::int32_t* cu_seqlens,
                                                     std::int32_t num_seqs, std::int32_t token) {
    std::int32_t lo = 0;
    std::int32_t hi = num_seqs;
    while (lo + 1 < hi) {
        const std::int32_t mid = lo + ((hi - lo) >> 1);
        if (cu_seqlens[mid] <= token) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// 0A. Single-Token Direct Decode Kernel (T == 1, 64 threads/CTA -> saturates 80 SMs on V100).
template <bool WeightFp32, bool IsSplit>
__global__ __launch_bounds__(64, 8) void causal_conv_direct_decode_kernel(
    const __nv_bfloat16* x, const void* __restrict__ weight, const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out, CausalConvOutputDesc out, std::int32_t channels, bool apply_silu) {
    const std::int32_t c =
        static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
        static_cast<std::int32_t>(threadIdx.x);
    if (c >= channels) { return; }

    const std::int64_t C64 = static_cast<std::int64_t>(channels);
    const float w0         = load_weight_1<WeightFp32>(weight, c);
    const float w1         = load_weight_1<WeightFp32>(weight, C64 + c);
    const float w2         = load_weight_1<WeightFp32>(weight, 2 * C64 + c);
    const float w3         = load_weight_1<WeightFp32>(weight, 3 * C64 + c);

    const __nv_bfloat16 s0 = state_in ? state_in[c] : bf16_pos_zero();
    const __nv_bfloat16 s1 = state_in ? state_in[C64 + c] : bf16_pos_zero();
    const __nv_bfloat16 s2 = state_in ? state_in[2 * C64 + c] : bf16_pos_zero();
    const __nv_bfloat16 x0 = x[c];

    const float acc = fmaf(
        w3, __bfloat162float(x0),
        fmaf(w2, __bfloat162float(s2),
             fmaf(w1, __bfloat162float(s1), w0 * __bfloat162float(s0))));
    store_out_1<IsSplit>(out, 0, c, channels, __float2bfloat16_rn(apply_act(acc, apply_silu)));

    state_out[c]           = s1;
    state_out[C64 + c]     = s2;
    state_out[2 * C64 + c] = x0;
}

// 0B. Token-Parallel Small-T Kernel (2 <= T <= 32, block(32, T), grid(C/32)).
template <bool WeightFp32, bool IsSplit>
__global__ void causal_conv_direct_token_parallel_kernel(
    const __nv_bfloat16* x, const void* __restrict__ weight, const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out, CausalConvOutputDesc out, std::int32_t channels, std::int32_t width,
    bool apply_silu) {
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t t    = static_cast<std::int32_t>(threadIdx.y);
    const std::int32_t c    = static_cast<std::int32_t>(blockIdx.x) * 32 + lane;
    const std::int64_t C64  = static_cast<std::int64_t>(channels);

    __shared__ float sm_w[4][32];
    __shared__ __nv_bfloat16 sm_h[3][32];

    if (t == 0 && c < channels) {
        sm_w[0][lane] = load_weight_1<WeightFp32>(weight, c);
        sm_w[1][lane] = load_weight_1<WeightFp32>(weight, C64 + c);
        sm_w[2][lane] = load_weight_1<WeightFp32>(weight, 2 * C64 + c);
        sm_w[3][lane] = load_weight_1<WeightFp32>(weight, 3 * C64 + c);
        sm_h[0][lane] = state_in ? state_in[c] : bf16_pos_zero();
        sm_h[1][lane] = state_in ? state_in[C64 + c] : bf16_pos_zero();
        sm_h[2][lane] = state_in ? state_in[2 * C64 + c] : bf16_pos_zero();
    }
    __syncthreads();
    if (c >= channels || t >= width) { return; }

    const std::int32_t p0  = t - 3;
    const std::int32_t p1  = t - 2;
    const std::int32_t p2  = t - 1;
    const __nv_bfloat16 x0 =
        (p0 < 0) ? sm_h[p0 + 3][lane] : x[static_cast<std::int64_t>(p0) * C64 + c];
    const __nv_bfloat16 x1 =
        (p1 < 0) ? sm_h[p1 + 3][lane] : x[static_cast<std::int64_t>(p1) * C64 + c];
    const __nv_bfloat16 x2 =
        (p2 < 0) ? sm_h[p2 + 3][lane] : x[static_cast<std::int64_t>(p2) * C64 + c];
    const __nv_bfloat16 x3 = x[static_cast<std::int64_t>(t) * C64 + c];

    const float acc = fmaf(
        sm_w[3][lane], __bfloat162float(x3),
        fmaf(sm_w[2][lane], __bfloat162float(x2),
             fmaf(sm_w[1][lane], __bfloat162float(x1), sm_w[0][lane] * __bfloat162float(x0))));
    store_out_1<IsSplit>(out, t, c, channels, __float2bfloat16_rn(apply_act(acc, apply_silu)));

    if (t == 0) {
#pragma unroll
        for (std::int32_t s = 0; s < 3; ++s) {
            const std::int32_t pos = width - 3 + s;
            state_out[static_cast<std::int64_t>(s) * C64 + c] =
                (pos < 0) ? sm_h[pos + 3][lane] : x[static_cast<std::int64_t>(pos) * C64 + c];
        }
    }
}

// 1. Direct Prefill 2D Parallel Causal Conv (Low-Register Vec2, STACK:0).
template <bool Vec2, bool WeightFp32, bool IsSplit, bool PublishState>
__global__ __launch_bounds__(128, 4) void causal_conv_direct_kernel(
    const __nv_bfloat16* x, const void* __restrict__ weight, const __nv_bfloat16* state_in,
    __nv_bfloat16* state_out, CausalConvOutputDesc out, std::int32_t channels, std::int32_t width,
    std::int32_t time_tile, bool apply_silu) {
    const std::int32_t t_start = static_cast<std::int32_t>(blockIdx.y) * time_tile;
    const std::int32_t t_end   = min(width, t_start + time_tile);
    if constexpr (!PublishState) { (void)state_out; }
    if (t_start >= width) { return; }

    const std::int64_t C64 = static_cast<std::int64_t>(channels);
    if constexpr (Vec2) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            2;
        if (c_base >= channels) { return; }

        const float2 w0 = load_weight_2<WeightFp32>(weight, c_base);
        const float2 w1 = load_weight_2<WeightFp32>(weight, C64 + c_base);
        const float2 w2 = load_weight_2<WeightFp32>(weight, 2 * C64 + c_base);
        const float2 w3 = load_weight_2<WeightFp32>(weight, 3 * C64 + c_base);

        auto load_tap = [&](std::int32_t idx) -> std::uint32_t {
            if (idx < 0) {
                return state_in
                           ? common::load_vec<std::uint32_t>(
                                 state_in + static_cast<std::int64_t>(idx + 3) * C64 + c_base)
                           : 0U;
            }
            return common::load_vec<std::uint32_t>(x + static_cast<std::int64_t>(idx) * C64 +
                                                   c_base);
        };

        const std::uint32_t b0 = load_tap(t_start - 3);
        const std::uint32_t b1 = load_tap(t_start - 2);
        const std::uint32_t b2 = load_tap(t_start - 1);
        if constexpr (PublishState) {
            if (t_start == 0) {
                const std::uint32_t p0 = load_tap(width - 3);
                const std::uint32_t p1 = load_tap(width - 2);
                const std::uint32_t p2 = load_tap(width - 1);
                common::store_vec(state_out + c_base, p0);
                common::store_vec(state_out + C64 + c_base, p1);
                common::store_vec(state_out + 2 * C64 + c_base, p2);
            }
        }

        float2 s0 = common::bf16x2_bits_to_float2(b0);
        float2 s1 = common::bf16x2_bits_to_float2(b1);
        float2 s2 = common::bf16x2_bits_to_float2(b2);

#pragma unroll 4
        for (std::int32_t t = t_start; t < t_end; ++t) {
            const std::uint32_t xb =
                common::load_vec<std::uint32_t>(x + static_cast<std::int64_t>(t) * C64 + c_base);
            const float2 xf = common::bf16x2_bits_to_float2(xb);
            const float a0  = fmaf(w3.x, xf.x, fmaf(w2.x, s2.x, fmaf(w1.x, s1.x, w0.x * s0.x)));
            const float a1  = fmaf(w3.y, xf.y, fmaf(w2.y, s2.y, fmaf(w1.y, s1.y, w0.y * s0.y)));
            const std::uint32_t packed =
                common::pack_bf16x2(apply_act(a0, apply_silu), apply_act(a1, apply_silu));
            store_out_2<IsSplit>(out, t, c_base, channels, packed);
            s0 = s1;
            s1 = s2;
            s2 = xf;
        }
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }

        const float w0 = load_weight_1<WeightFp32>(weight, c);
        const float w1 = load_weight_1<WeightFp32>(weight, C64 + c);
        const float w2 = load_weight_1<WeightFp32>(weight, 2 * C64 + c);
        const float w3 = load_weight_1<WeightFp32>(weight, 3 * C64 + c);

        auto load_tap = [&](std::int32_t idx) -> __nv_bfloat16 {
            if (idx < 0) {
                return state_in ? state_in[static_cast<std::int64_t>(idx + 3) * C64 + c]
                                : bf16_pos_zero();
            }
            return x[static_cast<std::int64_t>(idx) * C64 + c];
        };

        __nv_bfloat16 b0 = load_tap(t_start - 3);
        __nv_bfloat16 b1 = load_tap(t_start - 2);
        __nv_bfloat16 b2 = load_tap(t_start - 1);
        float s0 = __bfloat162float(b0), s1 = __bfloat162float(b1), s2 = __bfloat162float(b2);

        for (std::int32_t t = t_start; t < t_end; ++t) {
            const __nv_bfloat16 xb = x[static_cast<std::int64_t>(t) * C64 + c];
            const float xf         = __bfloat162float(xb);
            const float acc        = fmaf(w3, xf, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
            store_out_1<IsSplit>(out, t, c, channels,
                                 __float2bfloat16_rn(apply_act(acc, apply_silu)));
            b0 = b1;
            b1 = b2;
            b2 = xb;
            s0 = s1;
            s1 = s2;
            s2 = xf;
        }

        if constexpr (PublishState) {
            if (t_end == width) {
                state_out[c]           = b0;
                state_out[C64 + c]     = b1;
                state_out[2 * C64 + c] = b2;
            }
        }
    }
}

template <bool Vec2>
__global__ __launch_bounds__(128, 4) void causal_conv_direct_publish_state_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
    std::int32_t channels, std::int32_t width) {
    const std::int64_t C64 = static_cast<std::int64_t>(channels);
    if constexpr (Vec2) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            2;
        if (c_base >= channels) { return; }
        auto fetch = [&](std::int32_t j) -> std::uint32_t {
            const std::int32_t idx = width - 3 + j;
            if (idx >= 0) {
                return common::load_vec<std::uint32_t>(x + static_cast<std::int64_t>(idx) * C64 +
                                                       c_base);
            }
            if (state_in != nullptr) {
                return common::load_vec<std::uint32_t>(
                    state_in + static_cast<std::int64_t>(idx + 3) * C64 + c_base);
            }
            return 0U;
        };
        const std::uint32_t b0 = fetch(0);
        const std::uint32_t b1 = fetch(1);
        const std::uint32_t b2 = fetch(2);
        common::store_vec(state_out + c_base, b0);
        common::store_vec(state_out + C64 + c_base, b1);
        common::store_vec(state_out + 2 * C64 + c_base, b2);
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }
        auto fetch = [&](std::int32_t j) -> __nv_bfloat16 {
            const std::int32_t idx = width - 3 + j;
            if (idx >= 0) { return x[static_cast<std::int64_t>(idx) * C64 + c]; }
            return state_in ? state_in[static_cast<std::int64_t>(idx + 3) * C64 + c]
                            : bf16_pos_zero();
        };
        const __nv_bfloat16 b0 = fetch(0);
        const __nv_bfloat16 b1 = fetch(1);
        const __nv_bfloat16 b2 = fetch(2);
        state_out[c]           = b0;
        state_out[C64 + c]     = b1;
        state_out[2 * C64 + c] = b2;
    }
}

// 2. Pure-Device Ragged Causal Conv (Low-Register Vec2 + Race-Free Publish).
template <bool Vec2, bool WeightFp32, bool IsSplit, bool PublishState>
__global__ __launch_bounds__(128, 4) void causal_conv_ragged_kernel(
    const __nv_bfloat16* x, const void* __restrict__ weight,
    const std::int32_t* __restrict__ cu_seqlens, const std::byte* arena_base,
    const std::int64_t* __restrict__ src_offsets, const std::int64_t* __restrict__ dst_offsets,
    std::size_t state_field_offset, CausalConvOutputDesc out, std::int32_t channels,
    std::int32_t total_tokens, std::int32_t num_seqs, std::int32_t time_tile, bool apply_silu) {
    const std::int32_t t_start = static_cast<std::int32_t>(blockIdx.y) * time_tile;
    const std::int32_t t_end   = min(total_tokens, t_start + time_tile);
    if constexpr (!PublishState) { (void)dst_offsets; }
    if (t_start >= total_tokens && !(PublishState && blockIdx.y == 0U)) { return; }

    const std::int64_t C64 = static_cast<std::int64_t>(channels);
    if constexpr (Vec2) {
        const std::int32_t c_base =
            (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
             static_cast<std::int32_t>(threadIdx.x)) *
            2;
        if (c_base >= channels) { return; }

        const float2 w0 = load_weight_2<WeightFp32>(weight, c_base);
        const float2 w1 = load_weight_2<WeightFp32>(weight, C64 + c_base);
        const float2 w2 = load_weight_2<WeightFp32>(weight, 2 * C64 + c_base);
        const float2 w3 = load_weight_2<WeightFp32>(weight, 3 * C64 + c_base);

        std::int32_t seg =
            (t_start < total_tokens) ? find_segment(cu_seqlens, num_seqs, t_start) : num_seqs;
        std::int32_t t = t_start;
        while (t < t_end && seg < num_seqs) {
            const std::int32_t seg_start = cu_seqlens[seg];
            const std::int32_t seg_end   = cu_seqlens[seg + 1];
            if (seg_end <= t) {
                ++seg;
                continue;
            }
            const std::int32_t run_end = min(t_end, seg_end);
            const std::int64_t src_off = src_offsets[seg];
            const bool valid_src       = is_valid_state_offset(src_off);
            const auto* st_in =
                valid_src ? reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                   state_field_offset)
                          : nullptr;

            auto seed_tap = [&](std::int32_t local_idx) -> std::uint32_t {
                if (local_idx < 0) {
                    return st_in ? common::load_vec<std::uint32_t>(
                                       st_in + static_cast<std::int64_t>(local_idx + 3) * C64 +
                                       c_base)
                                 : 0U;
                }
                return common::load_vec<std::uint32_t>(
                    x + static_cast<std::int64_t>(seg_start + local_idx) * C64 + c_base);
            };

            const std::int32_t l0 = t - seg_start;
            std::uint32_t b0      = seed_tap(l0 - 3);
            std::uint32_t b1      = seed_tap(l0 - 2);
            std::uint32_t b2      = seed_tap(l0 - 1);
            float2 s0             = common::bf16x2_bits_to_float2(b0);
            float2 s1             = common::bf16x2_bits_to_float2(b1);
            float2 s2             = common::bf16x2_bits_to_float2(b2);

            for (; t < run_end; ++t) {
                const std::uint32_t xb = common::load_vec<std::uint32_t>(
                    x + static_cast<std::int64_t>(t) * C64 + c_base);
                const float2 xf = common::bf16x2_bits_to_float2(xb);
                const float a0  = fmaf(w3.x, xf.x, fmaf(w2.x, s2.x, fmaf(w1.x, s1.x, w0.x * s0.x)));
                const float a1  = fmaf(w3.y, xf.y, fmaf(w2.y, s2.y, fmaf(w1.y, s1.y, w0.y * s0.y)));
                const std::uint32_t packed =
                    common::pack_bf16x2(apply_act(a0, apply_silu), apply_act(a1, apply_silu));
                store_out_2<IsSplit>(out, t, c_base, channels, packed);
                b0 = b1;
                b1 = b2;
                b2 = xb;
                s0 = s1;
                s1 = s2;
                s2 = xf;
            }
            if (run_end == seg_end) {
                if constexpr (PublishState) {
                    const std::int64_t dst_off = dst_offsets[seg];
                    if (is_valid_state_offset(dst_off)) {
                        auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                        common::store_vec(st_out + c_base, b0);
                        common::store_vec(st_out + C64 + c_base, b1);
                        common::store_vec(st_out + 2 * C64 + c_base, b2);
                    }
                }
                ++seg;
            }
        }
        if constexpr (PublishState) {
            for (std::int32_t s = 0; s < num_seqs; ++s) {
                if (cu_seqlens[s] == cu_seqlens[s + 1]) {
                    const std::int64_t src_off = src_offsets[s];
                    const std::int64_t dst_off = dst_offsets[s];
                    if (!is_valid_state_offset(dst_off)) { continue; }
                    const bool valid_src = is_valid_state_offset(src_off);
                    if (!valid_src || src_off != dst_off) {
                        auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                        std::uint32_t z0 = 0U, z1 = 0U, z2 = 0U;
                        if (valid_src) {
                            const auto* st_in = reinterpret_cast<const __nv_bfloat16*>(
                                arena_base + src_off + state_field_offset);
                            z0 = common::load_vec<std::uint32_t>(st_in + c_base);
                            z1 = common::load_vec<std::uint32_t>(st_in + C64 + c_base);
                            z2 = common::load_vec<std::uint32_t>(st_in + 2 * C64 + c_base);
                        }
                        common::store_vec(st_out + c_base, z0);
                        common::store_vec(st_out + C64 + c_base, z1);
                        common::store_vec(st_out + 2 * C64 + c_base, z2);
                    }
                }
            }
        }
    } else {
        const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                   static_cast<std::int32_t>(blockDim.x) +
                               static_cast<std::int32_t>(threadIdx.x);
        if (c >= channels) { return; }

        const float w0 = load_weight_1<WeightFp32>(weight, c);
        const float w1 = load_weight_1<WeightFp32>(weight, C64 + c);
        const float w2 = load_weight_1<WeightFp32>(weight, 2 * C64 + c);
        const float w3 = load_weight_1<WeightFp32>(weight, 3 * C64 + c);

        std::int32_t seg =
            (t_start < total_tokens) ? find_segment(cu_seqlens, num_seqs, t_start) : num_seqs;
        std::int32_t t = t_start;
        while (t < t_end && seg < num_seqs) {
            const std::int32_t seg_start = cu_seqlens[seg];
            const std::int32_t seg_end   = cu_seqlens[seg + 1];
            if (seg_end <= t) {
                ++seg;
                continue;
            }
            const std::int32_t run_end = min(t_end, seg_end);
            const std::int64_t src_off = src_offsets[seg];
            const bool valid_src       = is_valid_state_offset(src_off);
            const auto* st_in =
                valid_src ? reinterpret_cast<const __nv_bfloat16*>(arena_base + src_off +
                                                                   state_field_offset)
                          : nullptr;

            auto seed_tap = [&](std::int32_t local_idx) -> __nv_bfloat16 {
                if (local_idx < 0) {
                    return st_in ? st_in[static_cast<std::int64_t>(local_idx + 3) * C64 + c]
                                 : bf16_pos_zero();
                }
                return x[static_cast<std::int64_t>(seg_start + local_idx) * C64 + c];
            };

            const std::int32_t l0 = t - seg_start;
            __nv_bfloat16 b0      = seed_tap(l0 - 3);
            __nv_bfloat16 b1      = seed_tap(l0 - 2);
            __nv_bfloat16 b2      = seed_tap(l0 - 1);
            float s0 = __bfloat162float(b0), s1 = __bfloat162float(b1), s2 = __bfloat162float(b2);

            for (; t < run_end; ++t) {
                const __nv_bfloat16 xb = x[static_cast<std::int64_t>(t) * C64 + c];
                const float xf         = __bfloat162float(xb);
                const float acc        = fmaf(w3, xf, fmaf(w2, s2, fmaf(w1, s1, w0 * s0)));
                store_out_1<IsSplit>(out, t, c, channels,
                                     __float2bfloat16_rn(apply_act(acc, apply_silu)));
                b0 = b1;
                b1 = b2;
                b2 = xb;
                s0 = s1;
                s1 = s2;
                s2 = xf;
            }
            if (run_end == seg_end) {
                if constexpr (PublishState) {
                    const std::int64_t dst_off = dst_offsets[seg];
                    if (is_valid_state_offset(dst_off)) {
                        auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                        st_out[c]           = b0;
                        st_out[C64 + c]     = b1;
                        st_out[2 * C64 + c] = b2;
                    }
                }
                ++seg;
            }
        }
        if constexpr (PublishState) {
            for (std::int32_t s = 0; s < num_seqs; ++s) {
                if (cu_seqlens[s] == cu_seqlens[s + 1]) {
                    const std::int64_t src_off = src_offsets[s];
                    const std::int64_t dst_off = dst_offsets[s];
                    if (!is_valid_state_offset(dst_off)) { continue; }
                    const bool valid_src = is_valid_state_offset(src_off);
                    if (!valid_src || src_off != dst_off) {
                        auto* st_out = reinterpret_cast<__nv_bfloat16*>(
                            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);
                        __nv_bfloat16 z0 = bf16_pos_zero(), z1 = z0, z2 = z0;
                        if (valid_src) {
                            const auto* st_in = reinterpret_cast<const __nv_bfloat16*>(
                                arena_base + src_off + state_field_offset);
                            z0 = st_in[c];
                            z1 = st_in[C64 + c];
                            z2 = st_in[2 * C64 + c];
                        }
                        st_out[c]           = z0;
                        st_out[C64 + c]     = z1;
                        st_out[2 * C64 + c] = z2;
                    }
                }
            }
        }
    }
}

template <bool Vec2>
__global__ __launch_bounds__(128, 4) void causal_conv_ragged_publish_state_kernel(
    const __nv_bfloat16* x, const std::int32_t* __restrict__ cu_seqlens,
    const std::byte* arena_base, const std::int64_t* __restrict__ src_offsets,
    const std::int64_t* __restrict__ dst_offsets, std::size_t state_field_offset,
    std::int32_t channels, std::int32_t num_seqs) {
    const std::int64_t C64 = static_cast<std::int64_t>(channels);
    for (std::int32_t s = static_cast<std::int32_t>(blockIdx.y); s < num_seqs;
         s += static_cast<std::int32_t>(gridDim.y)) {
        const std::int32_t seg_start = cu_seqlens[s];
        const std::int32_t seg_end   = cu_seqlens[s + 1];
        const std::int32_t len       = seg_end - seg_start;
        const std::int64_t src_off   = src_offsets[s];
        const std::int64_t dst_off   = dst_offsets[s];
        if (!is_valid_state_offset(dst_off)) { continue; }
        const bool valid_src = is_valid_state_offset(src_off);
        if (len == 0 && valid_src && src_off == dst_off) { continue; }

        const auto* st_in = valid_src ? reinterpret_cast<const __nv_bfloat16*>(
                                            arena_base + src_off + state_field_offset)
                                      : nullptr;
        auto* st_out      = reinterpret_cast<__nv_bfloat16*>(
            const_cast<std::byte*>(arena_base) + dst_off + state_field_offset);

        if constexpr (Vec2) {
            const std::int32_t c_base =
                (static_cast<std::int32_t>(blockIdx.x) * static_cast<std::int32_t>(blockDim.x) +
                 static_cast<std::int32_t>(threadIdx.x)) *
                2;
            if (c_base >= channels) { return; }
            auto fetch = [&](std::int32_t j) -> std::uint32_t {
                const std::int32_t local_idx = len - 3 + j;
                if (local_idx >= 0) {
                    return common::load_vec<std::uint32_t>(
                        x + static_cast<std::int64_t>(seg_start + local_idx) * C64 + c_base);
                }
                if (st_in != nullptr) {
                    return common::load_vec<std::uint32_t>(
                        st_in + static_cast<std::int64_t>(local_idx + 3) * C64 + c_base);
                }
                return 0U;
            };
            const std::uint32_t b0 = fetch(0);
            const std::uint32_t b1 = fetch(1);
            const std::uint32_t b2 = fetch(2);
            common::store_vec(st_out + c_base, b0);
            common::store_vec(st_out + C64 + c_base, b1);
            common::store_vec(st_out + 2 * C64 + c_base, b2);
        } else {
            const std::int32_t c = static_cast<std::int32_t>(blockIdx.x) *
                                       static_cast<std::int32_t>(blockDim.x) +
                                   static_cast<std::int32_t>(threadIdx.x);
            if (c >= channels) { return; }
            auto fetch = [&](std::int32_t j) -> __nv_bfloat16 {
                const std::int32_t local_idx = len - 3 + j;
                if (local_idx >= 0) {
                    return x[static_cast<std::int64_t>(seg_start + local_idx) * C64 + c];
                }
                return st_in ? st_in[static_cast<std::int64_t>(local_idx + 3) * C64 + c]
                             : bf16_pos_zero();
            };
            const __nv_bfloat16 b0 = fetch(0);
            const __nv_bfloat16 b1 = fetch(1);
            const __nv_bfloat16 b2 = fetch(2);
            st_out[c]              = b0;
            st_out[C64 + c]        = b1;
            st_out[2 * C64 + c]    = b2;
        }
    }
}

bool is_aligned(const void* p, std::size_t a) noexcept {
    return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & (a - 1U)) == 0U;
}

bool can_use_vec2(const void* x, const void* weight, const void* s0, const void* s1,
                  const CausalConvOutputDesc& out, const common::ValidatedCausalConv& v) {
    if ((v.channels & 1) != 0) { return false; }
    const std::size_t wa = v.weight_is_fp32 ? 8U : 4U;
    if (!is_aligned(x, 4) || !is_aligned(weight, wa) || !is_aligned(s0, 4) || !is_aligned(s1, 4) ||
        !is_aligned(out.out0, 4)) {
        return false;
    }
    if (v.is_split) {
        if (((out.c0 & 1) != 0) || ((out.c1 & 1) != 0) || ((out.c2 & 1) != 0) ||
            !is_aligned(out.out1, 4) || !is_aligned(out.out2, 4)) {
            return false;
        }
    }
    return true;
}

std::int32_t select_conv_time_tile(std::int32_t c_blocks, std::int32_t width) {
    if (width <= 4) { return width; }
    constexpr std::int32_t kTargetCtas = 320; // 4 CTAs/SM across 80 SMs on V100
    constexpr std::int32_t kTiles[5]{32, 16, 8, 4, 2};
    for (std::int32_t tile : kTiles) {
        const std::int32_t t_blocks = common::div_up(width, tile);
        if (static_cast<std::int64_t>(c_blocks) * t_blocks >= kTargetCtas) { return tile; }
    }
    return 4;
}

} // namespace

void launch_causal_conv_direct(const void* x, const void* weight, const void* state_in,
                               void* state_out, const CausalConvOutputDesc& out,
                               const common::ValidatedCausalConv& v, cudaStream_t stream) {
    const auto* xp  = static_cast<const __nv_bfloat16*>(x);
    const auto* sip = static_cast<const __nv_bfloat16*>(state_in);
    auto* sop       = static_cast<__nv_bfloat16*>(state_out);

    if (v.width == 1) {
        constexpr int kThr = 64;
        const dim3 grid(static_cast<unsigned>(common::div_up(v.channels, kThr)));
        const auto run = [&]<bool WF32, bool Split>() {
            causal_conv_direct_decode_kernel<WF32, Split>
                <<<grid, kThr, 0, stream>>>(xp, weight, sip, sop, out, v.channels, v.apply_silu);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto d_split = [&]<bool WF32>() {
            if (v.is_split) run.template operator()<WF32, true>();
            else run.template operator()<WF32, false>();
        };
        if (v.weight_is_fp32) d_split.template operator()<true>();
        else d_split.template operator()<false>();
        return;
    }

    if (v.width <= 32) {
        const dim3 block(32U, static_cast<unsigned>(v.width));
        const dim3 grid(static_cast<unsigned>(common::div_up(v.channels, 32)));
        const auto run = [&]<bool WF32, bool Split>() {
            causal_conv_direct_token_parallel_kernel<WF32, Split><<<grid, block, 0, stream>>>(
                xp, weight, sip, sop, out, v.channels, v.width, v.apply_silu);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto d_split = [&]<bool WF32>() {
            if (v.is_split) run.template operator()<WF32, true>();
            else run.template operator()<WF32, false>();
        };
        if (v.weight_is_fp32) d_split.template operator()<true>();
        else d_split.template operator()<false>();
        return;
    }

    const bool vec2           = can_use_vec2(x, weight, state_in, state_out, out, v);
    constexpr int kThr        = 128;
    const int c_blocks        = vec2 ? common::div_up(v.channels / 2, kThr)
                                     : common::div_up(v.channels, kThr);
    const int base_tile       = select_conv_time_tile(c_blocks, v.width);
    const int tile            = std::max(base_tile, common::div_up(v.width, 65535));
    const int t_blocks        = common::div_up(v.width, tile);
    const dim3 grid(static_cast<unsigned>(c_blocks), static_cast<unsigned>(t_blocks));
    const bool in_place_multi = (state_in == state_out) && (t_blocks > 1);

    const auto dispatch = [&]<bool V2, bool WF32, bool Split, bool Pub>() {
        causal_conv_direct_kernel<V2, WF32, Split, Pub><<<grid, kThr, 0, stream>>>(
            xp, weight, sip, sop, out, v.channels, v.width, tile, v.apply_silu);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (!Pub) {
            causal_conv_direct_publish_state_kernel<V2>
                <<<dim3(static_cast<unsigned>(c_blocks)), kThr, 0, stream>>>(xp, sip, sop,
                                                                             v.channels, v.width);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto d_pub = [&]<bool V2, bool WF32, bool Split>() {
        if (in_place_multi && (!V2 || tile < 3))
            dispatch.template operator()<V2, WF32, Split, false>();
        else
            dispatch.template operator()<V2, WF32, Split, true>();
    };
    const auto d_split = [&]<bool V2, bool WF32>() {
        if (v.is_split) d_pub.template operator()<V2, WF32, true>();
        else d_pub.template operator()<V2, WF32, false>();
    };
    const auto d_wf = [&]<bool V2>() {
        if (v.weight_is_fp32) d_split.template operator()<V2, true>();
        else d_split.template operator()<V2, false>();
    };
    if (vec2) d_wf.template operator()<true>();
    else d_wf.template operator()<false>();
}

void launch_causal_conv_ragged(const void* x, const void* weight, const std::int32_t* cu_seqlens,
                               const std::byte* arena_base, const std::int64_t* src_offsets,
                               const std::int64_t* dst_offsets, const CausalConvOutputDesc& out,
                               const common::ValidatedCausalConv& v, cudaStream_t stream) {
    const bool vec2         = can_use_vec2(x, weight, arena_base + v.state_field_offset, nullptr,
                                           out, v);
    constexpr int kThr      = 128;
    const int c_blocks      = vec2 ? common::div_up(v.channels / 2, kThr)
                                   : common::div_up(v.channels, kThr);
    const std::int32_t base_tile = select_conv_time_tile(c_blocks, std::max(v.width, 1));
    const std::int32_t tile      = std::max(base_tile, common::div_up(std::max(v.width, 1), 65535));
    const int t_blocks           = std::max(1, common::div_up(v.width, tile));
    const dim3 grid(static_cast<unsigned>(c_blocks), static_cast<unsigned>(t_blocks));
    const bool multi_tile        = (t_blocks > 1);
    const auto* xp               = static_cast<const __nv_bfloat16*>(x);

    const auto dispatch = [&]<bool V2, bool WF32, bool Split, bool Pub>() {
        causal_conv_ragged_kernel<V2, WF32, Split, Pub><<<grid, kThr, 0, stream>>>(
            xp, weight, cu_seqlens, arena_base, src_offsets, dst_offsets, v.state_field_offset, out,
            v.channels, v.width, v.batch, tile, v.apply_silu);
        CUDA_CHECK(cudaGetLastError());
        if constexpr (!Pub) {
            const dim3 pub_grid(static_cast<unsigned>(c_blocks),
                                static_cast<unsigned>(std::min<std::int32_t>(v.batch, 65535)));
            causal_conv_ragged_publish_state_kernel<V2><<<pub_grid, kThr, 0, stream>>>(
                xp, cu_seqlens, arena_base, src_offsets, dst_offsets, v.state_field_offset,
                v.channels, v.batch);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    const auto d_pub = [&]<bool V2, bool WF32, bool Split>() {
        if (multi_tile) dispatch.template operator()<V2, WF32, Split, false>();
        else dispatch.template operator()<V2, WF32, Split, true>();
    };
    const auto d_split = [&]<bool V2, bool WF32>() {
        if (v.is_split) d_pub.template operator()<V2, WF32, true>();
        else d_pub.template operator()<V2, WF32, false>();
    };
    const auto d_wf = [&]<bool V2>() {
        if (v.weight_is_fp32) d_split.template operator()<V2, true>();
        else d_split.template operator()<V2, false>();
    };
    if (vec2) d_wf.template operator()<true>();
    else d_wf.template operator()<false>();
}

} // namespace ninfer::ops::v100::linear_attn
