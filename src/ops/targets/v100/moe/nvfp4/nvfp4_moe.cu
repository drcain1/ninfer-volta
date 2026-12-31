#include "targets/v100/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/packet_emit.cuh"
#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/cuda/primitives/quant/csf32.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/moe/core/volta_tile.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>

namespace ninfer::ops::v100::moe {
namespace {

__device__ __forceinline__ float dot16_nvfp4_f32(uint2 codes, std::uint8_t scale_byte,
                                                 const float (&xv)[16], float acc) noexcept {
    const half2 sc2 = v100_fp8_pair_to_half2(scale_byte, scale_byte);
    half2 lo[4], hi[4];
    v100_nvfp4_word_to_half2x4_linear(codes.x, sc2, lo);
    v100_nvfp4_word_to_half2x4_linear(codes.y, sc2, hi);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 a = __half22float2(lo[j]);
        const float2 b = __half22float2(hi[j]);
        acc            = fmaf(a.x, xv[2 * j], fmaf(a.y, xv[2 * j + 1], acc));
        acc            = fmaf(b.x, xv[8 + 2 * j], fmaf(b.y, xv[8 + 2 * j + 1], acc));
    }
    return acc;
}

__device__ __forceinline__ void load_bf16x16_f32(const __nv_bfloat16* p, float (&xv)[16]) noexcept {
    const uint4 a = common::load_vec<uint4>(p);
    const uint4 b = common::load_vec<uint4>(p + 8);
    const float2 f0 = common::bf16x2_bits_to_float2(a.x);
    const float2 f1 = common::bf16x2_bits_to_float2(a.y);
    const float2 f2 = common::bf16x2_bits_to_float2(a.z);
    const float2 f3 = common::bf16x2_bits_to_float2(a.w);
    const float2 f4 = common::bf16x2_bits_to_float2(b.x);
    const float2 f5 = common::bf16x2_bits_to_float2(b.y);
    const float2 f6 = common::bf16x2_bits_to_float2(b.z);
    const float2 f7 = common::bf16x2_bits_to_float2(b.w);
    xv[0] = f0.x; xv[1] = f0.y; xv[2] = f1.x; xv[3] = f1.y;
    xv[4] = f2.x; xv[5] = f2.y; xv[6] = f3.x; xv[7] = f3.y;
    xv[8] = f4.x; xv[9] = f4.y; xv[10] = f5.x; xv[11] = f5.y;
    xv[12] = f6.x; xv[13] = f6.y; xv[14] = f7.x; xv[15] = f7.y;
}

__device__ __forceinline__ void load_f32x16(const float* p, float (&xv)[16]) noexcept {
    const float4 a = common::load_vec<float4>(p);
    const float4 b = common::load_vec<float4>(p + 4);
    const float4 c = common::load_vec<float4>(p + 8);
    const float4 d = common::load_vec<float4>(p + 12);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
    xv[8] = c.x; xv[9] = c.y; xv[10] = c.z; xv[11] = c.w;
    xv[12] = d.x; xv[13] = d.y; xv[14] = d.z; xv[15] = d.w;
}

__device__ __forceinline__ std::uint8_t load_a4_input_scale(const std::uint8_t* scales, int src_idx,
                                                            int grp, int scale_stride,
                                                            int scale_tile_tokens,
                                                            int groups_per_row) noexcept {
    if (scale_tile_tokens == 128) {
        return scales[cuda_detail::nvfp4_tiled_scale_offset<128>(src_idx, grp, groups_per_row)];
    }
    if (scale_tile_tokens == 256) {
        return scales[cuda_detail::nvfp4_tiled_scale_offset<256>(src_idx, grp, groups_per_row)];
    }
    return scales[static_cast<std::int64_t>(src_idx) * scale_stride + grp];
}

// ============================================================================
// Path A: Direct-Route A16 Decode (T=1 flagship decode & small-T forced A16)
// ============================================================================
template <class Act>
__global__ __launch_bounds__(128, 8) void nvfp4_swizzled_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t j = static_cast<std::int32_t>(blockIdx.y);
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || j >= top_k || !validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }

    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = 0.0F; }
        return;
    }

    const std::int32_t urow = row + intermediate;
    const auto* xt          = x + static_cast<std::int64_t>(t) * hidden;
    const std::int32_t grps = hidden >> 4;
    const std::int64_t rstr = hidden >> 1;
    const std::byte* gc_row = mat.codes + static_cast<std::int64_t>(row) * rstr;
    const std::byte* uc_row = mat.codes + static_cast<std::int64_t>(urow) * rstr;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (std::int32_t g = lane; g < grps; g += 32) {
        const uint2 gc = streaming_load_u2(gc_row + (g << 3));
        const uint2 uc = streaming_load_u2(uc_row + (g << 3));
        const auto gs  = static_cast<std::uint8_t>(
            mat.scales[common::nvfp4_scale_byte_offset(row, g, hidden)]);
        const auto us = static_cast<std::uint8_t>(
            mat.scales[common::nvfp4_scale_byte_offset(urow, g, hidden)]);
        float xv[16];
        load_bf16x16_f32(xt + (g << 4), xv);
        g_acc = dot16_nvfp4_f32(gc, gs, xv, g_acc);
        u_acc = dot16_nvfp4_f32(uc, us, xv, u_acc);
    }

    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) {
        const float gv = nvfp4_rescale_gate_up(g_acc, 1.0F, mat.matrix_scale, is_mul);
        const float uv = nvfp4_rescale_gate_up(u_acc, 1.0F, mat.matrix_scale, is_mul);
        mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = act(gv, uv);
    }
}

template <class Act>
__global__ __launch_bounds__(128, 4) void nvfp4_csf32_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul, std::int32_t tokens, std::int32_t top_k) {
    constexpr int kChunkGroups = 64;
    __shared__ std::uint8_t s_gs[32][kChunkGroups];
    __shared__ std::uint8_t s_us[32][kChunkGroups];

    const std::int32_t t = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t j = static_cast<std::int32_t>(blockIdx.y);
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || j >= top_k || !validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t base = static_cast<std::int32_t>(blockIdx.x) * 32;
    const auto mat          = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (threadIdx.x < 32 && base + static_cast<std::int32_t>(threadIdx.x) < intermediate) {
            mid_fp32[static_cast<std::int64_t>(a) * intermediate + base + threadIdx.x] = 0.0F;
        }
        return;
    }

    const auto* xt          = x + static_cast<std::int64_t>(t) * hidden;
    const std::int32_t grps = hidden >> 4;
    const std::int64_t rstr = hidden >> 1;

    float g_acc[8]{};
    float u_acc[8]{};
    for (std::int32_t g0 = 0; g0 < grps; g0 += kChunkGroups) {
        const std::int32_t chunk = min(kChunkGroups, grps - g0);
        const std::int32_t pairs = (chunk + 1) >> 1;
        for (std::int32_t p = warp; p < pairs; p += 4) {
            common::csf32_dev::decode_block_32x2_to_linear(
                mat.csf, static_cast<unsigned>(base), static_cast<unsigned>(g0 + p * 2),
                &s_gs[0][p * 2], kChunkGroups);
            common::csf32_dev::decode_block_32x2_to_linear(
                mat.csf, static_cast<unsigned>(base + intermediate),
                static_cast<unsigned>(g0 + p * 2), &s_us[0][p * 2], kChunkGroups);
        }
        __syncthreads();

        for (std::int32_t lg = lane; lg < chunk; lg += 32) {
            const std::int32_t g = g0 + lg;
            float xv[16];
            load_bf16x16_f32(xt + (g << 4), xv);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr           = warp * 8 + r;
                const std::int32_t row = base + lr;
                if (row < intermediate) {
                    const uint2 gc =
                        streaming_load_u2(mat.codes + static_cast<std::int64_t>(row) * rstr + (g << 3));
                    const uint2 uc = streaming_load_u2(
                        mat.codes + static_cast<std::int64_t>(row + intermediate) * rstr + (g << 3));
                    g_acc[r] = dot16_nvfp4_f32(gc, s_gs[lr][lg], xv, g_acc[r]);
                    u_acc[r] = dot16_nvfp4_f32(uc, s_us[lr][lg], xv, u_acc[r]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float gs = common::warp_reduce_sum(g_acc[r]);
        const float us = common::warp_reduce_sum(u_acc[r]);
        if (lane == 0) {
            const std::int32_t row = base + warp * 8 + r;
            if (row < intermediate) {
                const float gv = nvfp4_rescale_gate_up(gs, 1.0F, mat.matrix_scale, is_mul);
                const float uv = nvfp4_rescale_gate_up(us, 1.0F, mat.matrix_scale, is_mul);
                mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = act(gv, uv);
            }
        }
    }
}

template <int kWarps, int Rows>
__global__ __launch_bounds__(kWarps * 32, 3) void nvfp4_swizzled_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul, std::int32_t tokens, std::int32_t top_k) {
    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (static_cast<int>(threadIdx.x) < Rows) {
            const std::int32_t hr = row0 + static_cast<std::int32_t>(threadIdx.x);
            if (hr < hidden) {
                store_inactive(static_cast<std::int64_t>(t) * hidden + hr, residual, out, out_dtype,
                               epilogue);
            }
        }
        return;
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t grps = intermediate >> 4;
    const std::int64_t rstr = intermediate >> 1;
    const int valid_rows    = min(Rows, hidden - row0);

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = 0.0F; }
    }

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }

        const float* mt         = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff       = route_weights[a];
        const std::byte* c_row0 = mat.codes + static_cast<std::int64_t>(row0) * rstr;

        float acc[Rows]{};
        for (std::int32_t g = lane; g < grps; g += 32) {
            float xv[16];
            load_f32x16(mt + (g << 4), xv);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (r < valid_rows) {
                    const uint2 wc =
                        streaming_load_u2(c_row0 + static_cast<std::int64_t>(r) * rstr + (g << 3));
                    const auto ws = static_cast<std::uint8_t>(
                        mat.scales[common::nvfp4_scale_byte_offset(row0 + r, g, intermediate)]);
                    acc[r] = dot16_nvfp4_f32(wc, ws, xv, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float dot = common::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_partial[warp][r] +=
                    nvfp4_rescale_down(dot, 1.0F, mat.matrix_scale, coeff, is_mul);
            }
        }
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < Rows) {
        const std::int32_t hr = row0 + static_cast<std::int32_t>(threadIdx.x);
        if (hr < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            store_epilogue_elem(static_cast<std::int64_t>(t) * hidden + hr, sum, shared_out,
                                shared_coeff, t, residual, out, out_dtype, epilogue);
        }
    }
}

template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 2) void nvfp4_csf32_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul, std::int32_t tokens, std::int32_t top_k) {
    constexpr int kChunkGroups = 32;
    __shared__ std::uint8_t s_scales[kWarps][32][kChunkGroups];
    __shared__ float s_partial[kWarps][32];

    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t base = static_cast<std::int32_t>(blockIdx.x) * 32;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (static_cast<int>(threadIdx.x) < 32) {
            const std::int32_t hr = base + static_cast<std::int32_t>(threadIdx.x);
            if (hr < hidden) {
                store_inactive(static_cast<std::int64_t>(t) * hidden + hr, residual, out, out_dtype,
                               epilogue);
            }
        }
        return;
    }

    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t grps = intermediate >> 4;
    const std::int64_t rstr = intermediate >> 1;

    s_partial[warp][lane] = 0.0F;

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }

        const float* mt   = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff = route_weights[a];

        for (std::int32_t g0 = 0; g0 < grps; g0 += kChunkGroups) {
            const std::int32_t chunk = min(kChunkGroups, grps - g0);
            const std::int32_t pairs = (chunk + 1) >> 1;
            for (std::int32_t p = 0; p < pairs; ++p) {
                common::csf32_dev::decode_block_32x2_to_linear(
                    mat.csf, static_cast<unsigned>(base), static_cast<unsigned>(g0 + p * 2),
                    &s_scales[warp][0][p * 2], kChunkGroups);
            }
            __syncwarp(0xFFFFFFFFU);

            for (int r0 = 0; r0 < 32; r0 += 4) {
                float acc[4]{};
                for (std::int32_t lg = lane; lg < chunk; lg += 32) {
                    const std::int32_t g = g0 + lg;
                    float xv[16];
                    load_f32x16(mt + (g << 4), xv);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const std::int32_t hr = base + r0 + r;
                        if (hr < hidden) {
                            const uint2 wc = streaming_load_u2(
                                mat.codes + static_cast<std::int64_t>(hr) * rstr + (g << 3));
                            acc[r] = dot16_nvfp4_f32(wc, s_scales[warp][r0 + r][lg], xv, acc[r]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float dot = common::warp_reduce_sum(acc[r]);
                    if (lane == 0) {
                        s_partial[warp][r0 + r] +=
                            nvfp4_rescale_down(dot, 1.0F, mat.matrix_scale, coeff, is_mul);
                    }
                }
            }
            __syncwarp(0xFFFFFFFFU);
        }
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < 32) {
        const std::int32_t hr = base + static_cast<std::int32_t>(threadIdx.x);
        if (hr < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            store_epilogue_elem(static_cast<std::int64_t>(t) * hidden + hr, sum, shared_out,
                                shared_coeff, t, residual, out, out_dtype, epilogue);
        }
    }
}

// ============================================================================
// Helper: Stage 64 rows x 64 K NVFP4 weights (Swizzled or Csf32) into sW[64][72]
// LinearOrder=true pairs with FP16 linear activations (A16); false pairs with A4 permuted decode.
// ============================================================================
template <bool IsCsf, bool LinearOrder, int Stride>
__device__ __forceinline__ void stage_nvfp4_w_64x64(
    const ResolvedExpertMatrix& mat, int row0_lo, int row0_hi, int lim_lo, int lim_hi, int k0,
    int k_dim, half (&sW)[64][Stride], std::uint8_t (&s_sc)[64][4], int tid) noexcept {
    const int g0 = k0 >> 4;
    if constexpr (IsCsf) {
        const int warp = tid >> 5;
        if (warp < 4) {
            const int half_r   = warp >> 1;
            const int col_pair = warp & 1;
            const int rbase    = (half_r == 0) ? row0_lo : row0_hi;
            const int lim      = (half_r == 0) ? lim_lo : lim_hi;
            if (rbase < lim) {
                common::csf32_dev::decode_block_32x2_to_linear(
                    mat.csf, static_cast<unsigned>(rbase),
                    static_cast<unsigned>(g0 + col_pair * 2), &s_sc[half_r * 32][col_pair * 2], 4);
            }
        }
        __syncthreads();
    }

    const int sub           = tid & 7; // 8 elements = 4 bytes per thread
    const int c0            = sub * 8;
    const int g_in          = sub >> 1;
    const std::int64_t rstr = k_dim >> 1;
#pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        const int lr    = phase * 32 + (tid >> 3);
        const int gr    = (phase == 0) ? (row0_lo + (tid >> 3)) : (row0_hi + (tid >> 3));
        const int limit = (phase == 0) ? lim_lo : lim_hi;
        if (gr < limit && k0 + c0 < k_dim) {
            const unsigned word = *reinterpret_cast<const unsigned*>(
                mat.codes + static_cast<std::int64_t>(gr) * rstr + ((k0 + c0) >> 1));
            const std::uint8_t sb =
                IsCsf ? s_sc[lr][g_in]
                      : static_cast<std::uint8_t>(
                            mat.scales[common::nvfp4_scale_byte_offset(gr, g0 + g_in, k_dim)]);
            const half2 sc2 = v100_fp8_pair_to_half2(sb, sb);
            __align__(16) half2 h[4];
            if constexpr (LinearOrder) {
                v100_nvfp4_word_to_half2x4_linear(word, sc2, h);
            } else {
                v100_nvfp4_word_to_half2x4(word, sc2, h);
            }
            *reinterpret_cast<uint4*>(&sW[lr][c0]) = *reinterpret_cast<const uint4*>(h);
        } else {
            *reinterpret_cast<uint4*>(&sW[lr][c0]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// ============================================================================
// Path B: Grouped Volta HMMA.884 A16 (force_a16 with T > 8)
// ============================================================================
template <bool IsCsf, class Act>
__global__ __launch_bounds__(256, 3) void nvfp4_grouped_gate_up_a16_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    GroupedRoutingBuffers grp, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[32][kStride];
        } st;
        float out[32][kBM];
    } __shared__ smem;
    __shared__ std::uint8_t s_w_sc[kBM][4];
    __shared__ float s_x_inv[32];
    __shared__ unsigned s_x_fb[32];
    __shared__ std::int32_t s_tok[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (intermediate + 31) / 32;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r = warp_m * 32 + qp * 8 + r;
    const int x_r = warp_n * 8 + r;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * 32;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(gu_bank, expert);

        if (tid < 32) {
            s_tok[tid]  = (tid < count) ? grp.sorted_tokens[p0 + tid] : -1;
            s_x_fb[tid] = 0u;
        }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 32; idx += 256) {
                const int tl  = idx >> 5;
                const int rl  = idx & 31;
                const int row = row0 + rl;
                if (row < intermediate) {
                    mid_fp32[static_cast<std::int64_t>(p0 + tl) * intermediate + row] = 0.0F;
                }
            }
            __syncthreads();
            continue;
        }

        const int x_tok = tid >> 3;
        const __nv_bfloat16* x_row_ptr =
            (x_tok < count) ? (x + static_cast<std::int64_t>(s_tok[x_tok]) * hidden) : nullptr;

        float c[8]{};
        for (int k0 = 0; k0 < hidden; k0 += kBK) {
            stage_nvfp4_w_64x64<IsCsf, true>(mat, row0, row0 + intermediate, intermediate,
                                             2 * intermediate, k0, hidden, smem.st.w, s_w_sc, tid);
            stage_bf16_32x64_scaled(x_row_ptr, x_tok < count, k0, hidden, smem.st.x, s_x_inv,
                                    s_x_fb, tid);
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&smem.st.x[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_tok_scaled(c, g_acc, 1.0F, s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local            = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local            = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            smem.out[tok_local][row_local] = c[i];
        }
        __syncthreads();

        for (int idx = tid; idx < count * 32; idx += 256) {
            const int tl  = idx >> 5;
            const int rl  = idx & 31;
            const int row = row0 + rl;
            if (row < intermediate) {
                const float gv =
                    nvfp4_rescale_gate_up(smem.out[tl][rl], 1.0F, mat.matrix_scale, is_mul);
                const float uv =
                    nvfp4_rescale_gate_up(smem.out[tl][rl + 32], 1.0F, mat.matrix_scale, is_mul);
                mid_fp32[static_cast<std::int64_t>(p0 + tl) * intermediate + row] = act(gv, uv);
            }
        }
        __syncthreads();
    }
}

template <bool IsCsf>
__global__ __launch_bounds__(256, 3) void nvfp4_grouped_down_a16_hmma_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[32][kStride];
    __shared__ std::uint8_t s_w_sc[kBM][4];
    __shared__ float s_x_inv[32];
    __shared__ unsigned s_x_fb[32];
    __shared__ std::int32_t s_tok[32];
    __shared__ float s_wt[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (hidden + kBM - 1) / kBM;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r = warp_m * 32 + qp * 8 + r;
    const int x_r = warp_n * 8 + r;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * kBM;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(dn_bank, expert);
        if (!mat.valid) { continue; }

        if (tid < 32) {
            if (tid < count) {
                s_tok[tid] = grp.sorted_tokens[p0 + tid];
                s_wt[tid]  = grp.sorted_weights[p0 + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid]  = 0.0F;
            }
            s_x_fb[tid] = 0u;
        }
        __syncthreads();

        const int x_tok = tid >> 3;
        const float* m_row_ptr =
            (x_tok < count) ? (mid_fp32 + static_cast<std::int64_t>(p0 + x_tok) * intermediate)
                            : nullptr;

        float c[8]{};
        for (int k0 = 0; k0 < intermediate; k0 += kBK) {
            stage_nvfp4_w_64x64<IsCsf, true>(mat, row0, row0 + 32, hidden, hidden, k0, intermediate,
                                             sW, s_w_sc, tid);
            stage_fp32_32x64_scaled(m_row_ptr, x_tok < count, k0, intermediate, sX, s_x_inv, s_x_fb,
                                    tid);
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&sX[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_tok_scaled(c, g_acc, 1.0F, s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const int row       = row0 + row_local;
            if (tok_local < count && row < hidden) {
                const float val =
                    nvfp4_rescale_down(c[i], 1.0F, mat.matrix_scale, s_wt[tok_local], is_mul);
                atomicAdd(routed_sum + static_cast<std::int64_t>(s_tok[tok_local]) * hidden + row,
                          val);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Path C: Bit-Exact A4 Quantizers + Grouped Volta HMMA.884 GateUp+Requant & Down
// ============================================================================
__global__ void nvfp4_quantize_input_kernel(const __nv_bfloat16* __restrict__ x,
                                            std::int32_t tokens, std::int32_t hidden,
                                            ExpertActivationCalibration cal,
                                            DeviceValidity validity,
                                            std::uint8_t* __restrict__ out_codes,
                                            std::uint8_t* __restrict__ out_scales,
                                            std::int32_t scale_stride) {
    const float input_divisor        = resolve_gate_up_input_divisor(0.0F, cal, 0);
    const std::int32_t grps_per_tok  = hidden >> 4;
    const std::int64_t total_groups  = static_cast<std::int64_t>(tokens) * grps_per_tok;
    const std::int64_t stride        = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_groups; idx += stride) {
        const auto t    = static_cast<std::int32_t>(idx / grps_per_tok);
        const auto g    = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * grps_per_tok);
        auto* code_dst  = out_codes + static_cast<std::int64_t>(t) * (hidden >> 1) + (g << 3);
        auto* scale_row = out_scales + static_cast<std::int64_t>(t) * scale_stride;
        if (validity.is_valid(t, tokens)) {
            const auto q = common::quantize_nvfp4_k16(
                x + static_cast<std::int64_t>(t) * hidden + (g << 4), input_divisor);
            *reinterpret_cast<uint2*>(code_dst) = make_uint2(q.codes_lo, q.codes_hi);
            scale_row[g]                        = q.scale;
        } else {
            *reinterpret_cast<uint2*>(code_dst) = make_uint2(0U, 0U);
            scale_row[g]                        = 0U;
        }
    }
}

__global__ void nvfp4_quantize_assignments_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t hidden,
    const std::int32_t* __restrict__ route_ids, ExpertActivationCalibration cal,
    GroupedRoutingBuffers grp, std::uint8_t* __restrict__ out_codes,
    std::uint8_t* __restrict__ out_scales, std::int32_t scale_stride) {
    const std::int32_t grps   = hidden >> 4;
    const std::int64_t total  = static_cast<std::int64_t>(grp.meta[1]) * grps;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const auto p      = idx / grps;
        const auto g      = static_cast<std::int32_t>(idx - p * grps);
        const int tok     = grp.sorted_tokens[p];
        const int expert  = route_ids[grp.sorted_assign[p]];
        const float div   = resolve_activation_divisor(cal, false, expert);
        const auto q      = common::quantize_nvfp4_k16(
            x + static_cast<std::int64_t>(tok) * hidden + (g << 4), div);
        reinterpret_cast<uint2*>(out_codes)[idx]        = make_uint2(q.codes_lo, q.codes_hi);
        out_scales[p * scale_stride + g]                = q.scale;
    }
}

template <bool IsCsf, class Act>
__global__ __launch_bounds__(256, 3) void nvfp4_grouped_gate_up_a4_hmma_kernel(
    const std::uint8_t* __restrict__ in_codes, const std::uint8_t* __restrict__ in_scales,
    std::int32_t in_scale_stride, std::int32_t in_scale_tile_tokens, bool per_assignment,
    float preq_div, ExpertMatrixDeviceView gu_bank, ExpertActivationCalibration cal,
    GroupedRoutingBuffers grp, Act act, std::uint8_t* __restrict__ mid_codes,
    std::uint8_t* __restrict__ mid_scales, std::int32_t mid_scale_stride, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul) {
    constexpr int kBM     = 64; // 32 gate + 32 up (2 exact G16 groups!)
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[32][kStride];
        } st;
        float out[32][kBM];
    } __shared__ smem;
    __shared__ std::uint8_t s_w_sc[kBM][4];
    __shared__ std::int32_t s_src[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = intermediate >> 5; // I % 64 == 0 -> exact multiple of 32!
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r           = warp_m * 32 + qp * 8 + r;
    const int x_r           = warp_n * 8 + r;
    const int x_tok         = tid >> 3;
    const int sub           = tid & 7;
    const int c0            = sub * 8;
    const int g_in          = sub >> 1;
    const int h_groups      = hidden >> 4;
    const std::int64_t hstr = hidden >> 1;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * 32;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(gu_bank, expert);

        if (tid < 32) {
            if (tid < count) {
                s_src[tid] = per_assignment ? (p0 + tid) : grp.sorted_tokens[p0 + tid];
            } else {
                s_src[tid] = -1;
            }
        }
        __syncthreads();

        if (!mat.valid) {
            if (tid < count * 2) {
                const int tl   = tid >> 1;
                const int gsub = tid & 1;
                const int mg   = (row0 >> 4) + gsub;
                *reinterpret_cast<uint2*>(mid_codes + static_cast<std::int64_t>(p0 + tl) *
                                                          (intermediate >> 1) +
                                          (mg << 3)) = make_uint2(0U, 0U);
                mid_scales[static_cast<std::int64_t>(p0 + tl) * mid_scale_stride + mg] = 0U;
            }
            __syncthreads();
            continue;
        }

        // Direct FP32 accumulation across all K64 tiles! Both W and X are exact in FP16
        // in matching permuted (0,4),(1,5),(2,6),(3,7) order.
        float c[8]{};
        const int my_src = s_src[x_tok];
        for (int k0 = 0; k0 < hidden; k0 += kBK) {
            stage_nvfp4_w_64x64<IsCsf, false>(mat, row0, row0 + intermediate, intermediate,
                                              2 * intermediate, k0, hidden, smem.st.w, s_w_sc, tid);
            if (my_src >= 0) {
                const unsigned word = *reinterpret_cast<const unsigned*>(
                    in_codes + static_cast<std::int64_t>(my_src) * hstr + ((k0 + c0) >> 1));
                const std::uint8_t sb =
                    load_a4_input_scale(in_scales, my_src, (k0 >> 4) + g_in, in_scale_stride,
                                        per_assignment ? 0 : in_scale_tile_tokens, h_groups);
                const half2 sc2 = v100_fp8_pair_to_half2(sb, sb);
                __align__(16) half2 h[4];
                v100_nvfp4_word_to_half2x4(word, sc2, h);
                *reinterpret_cast<uint4*>(&smem.st.x[x_tok][c0]) = *reinterpret_cast<const uint4*>(h);
            } else {
                *reinterpret_cast<uint4*>(&smem.st.x[x_tok][c0]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&smem.st.x[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local            = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local            = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            smem.out[tok_local][row_local] = c[i];
        }
        __syncthreads();

        const float gu_div = resolve_gate_up_input_divisor(preq_div, cal, expert);
        const float dn_div = resolve_activation_divisor(cal, true, expert);
        for (int idx = tid; idx < count * 32; idx += 256) {
            const int tl   = idx >> 5;
            const int rl   = idx & 31;
            const float gv = nvfp4_rescale_gate_up(smem.out[tl][rl], gu_div, mat.matrix_scale, is_mul);
            const float uv =
                nvfp4_rescale_gate_up(smem.out[tl][rl + 32], gu_div, mat.matrix_scale, is_mul);
            smem.out[tl][rl] = act(gv, uv);
        }
        __syncthreads();

        if (tid < count * 2) {
            const int tl   = tid >> 1;
            const int gsub = tid & 1;
            const int mg   = (row0 >> 4) + gsub;
            const auto q   = common::quantize_nvfp4_k16(&smem.out[tl][gsub * 16], dn_div);
            *reinterpret_cast<uint2*>(mid_codes + static_cast<std::int64_t>(p0 + tl) *
                                                      (intermediate >> 1) +
                                      (mg << 3)) = make_uint2(q.codes_lo, q.codes_hi);
            mid_scales[static_cast<std::int64_t>(p0 + tl) * mid_scale_stride + mg] = q.scale;
        }
        __syncthreads();
    }
}

template <bool IsCsf>
__global__ __launch_bounds__(256, 3) void nvfp4_grouped_down_a4_hmma_kernel(
    const std::uint8_t* __restrict__ mid_codes, const std::uint8_t* __restrict__ mid_scales,
    std::int32_t mid_scale_stride, ExpertMatrixDeviceView dn_bank, ExpertActivationCalibration cal,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[32][kStride];
    __shared__ std::uint8_t s_w_sc[kBM][4];
    __shared__ std::int32_t s_tok[32];
    __shared__ float s_wt[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (hidden + kBM - 1) / kBM;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r           = warp_m * 32 + qp * 8 + r;
    const int x_r           = warp_n * 8 + r;
    const int x_tok         = tid >> 3;
    const int sub           = tid & 7;
    const int c0            = sub * 8;
    const int g_in          = sub >> 1;
    const std::int64_t istr = intermediate >> 1;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * kBM;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(dn_bank, expert);
        if (!mat.valid) { continue; }

        if (tid < 32) {
            if (tid < count) {
                s_tok[tid] = grp.sorted_tokens[p0 + tid];
                s_wt[tid]  = grp.sorted_weights[p0 + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid]  = 0.0F;
            }
        }
        __syncthreads();

        float c[8]{};
        for (int k0 = 0; k0 < intermediate; k0 += kBK) {
            stage_nvfp4_w_64x64<IsCsf, false>(mat, row0, row0 + 32, hidden, hidden, k0,
                                              intermediate, sW, s_w_sc, tid);
            if (x_tok < count) {
                const std::int64_t slot = static_cast<std::int64_t>(p0 + x_tok);
                const unsigned word     = *reinterpret_cast<const unsigned*>(
                    mid_codes + slot * istr + ((k0 + c0) >> 1));
                const std::uint8_t sb =
                    mid_scales[slot * mid_scale_stride + (k0 >> 4) + g_in];
                const half2 sc2 = v100_fp8_pair_to_half2(sb, sb);
                __align__(16) half2 h[4];
                v100_nvfp4_word_to_half2x4(word, sc2, h);
                *reinterpret_cast<uint4*>(&sX[x_tok][c0]) = *reinterpret_cast<const uint4*>(h);
            } else {
                *reinterpret_cast<uint4*>(&sX[x_tok][c0]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&sX[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
                volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
            }
            __syncthreads();
        }

        const float dn_div = resolve_activation_divisor(cal, true, expert);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const int row       = row0 + row_local;
            if (tok_local < count && row < hidden) {
                const float val = nvfp4_rescale_down(c[i], dn_div, mat.matrix_scale,
                                                     s_wt[tok_local], is_mul);
                atomicAdd(routed_sum + static_cast<std::int64_t>(s_tok[tok_local]) * hidden + row,
                          val);
            }
        }
        __syncthreads();
    }
}

} // namespace

void launch_nvfp4_routed_moe(const __nv_bfloat16* x_bf16, const PreQuantizedInput& preq,
                             std::int32_t tokens, const RoutedMoeSpec& spec,
                             const MoeExpertsView& experts, const std::int32_t* route_ids,
                             const float* route_weights, DeviceSubset subset,
                             DeviceValidity validity, MoeHitCounter hit_counter,
                             const __nv_bfloat16* shared_out, const float* shared_coeff,
                             const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                             bool force_a16, const Nvfp4MoeScratch& sc, cudaEvent_t shared_ready,
                             cudaStream_t stream) {
    if (sc.use_volta_w4a16) {
        launch_v100_nvfp4_w4a16(x_bf16, tokens, spec, experts, route_ids, route_weights, subset,
                                validity, hit_counter, shared_out, shared_coeff, residual, out,
                                out_dtype, epilogue, sc, shared_ready, stream);
        return;
    }

    const std::int32_t H   = spec.ffn.hidden;
    const std::int32_t I   = spec.ffn.intermediate;
    const bool is_mul_gu   = (spec.ffn.gate_up_qtype == QType::NVFP4_MUL);
    const bool is_mul_dn   = (spec.ffn.down_qtype == QType::NVFP4_MUL);
    const bool gu_is_csf   = (experts.bank.gate_up.layout == QuantLayout::Csf32);
    const bool dn_is_csf   = (experts.bank.down.layout == QuantLayout::Csf32);
    const bool per_assign  = per_assignment_input(experts.calibration);
    const bool has_preq_a4 = (preq.kind == cuda_detail::kPktTagNvfp4RowMajor && preq.codes && preq.scales);

    const bool use_a16 = (x_bf16 != nullptr) &&
                         (force_a16 || (!per_assign && !has_preq_a4 && tokens == 1));

    // Path A: Direct-Route A16 Decode (T=1 flagship decode, or force_a16 with T <= 8)
    if (use_a16 && tokens <= 8) {
        if (gu_is_csf) {
            const dim3 gu_grid(static_cast<unsigned>((I + 31) / 32),
                               static_cast<unsigned>(spec.top_k), static_cast<unsigned>(tokens));
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                nvfp4_csf32_direct_gate_up_kernel<<<gu_grid, 128, 0, stream>>>(
                    x_bf16, experts.bank.gate_up, route_ids, subset, validity, hit_counter, act,
                    sc.mid_fp32, H, I, is_mul_gu, tokens, spec.top_k);
            });
        } else {
            const dim3 gu_grid(static_cast<unsigned>((I + 3) / 4),
                               static_cast<unsigned>(spec.top_k), static_cast<unsigned>(tokens));
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                nvfp4_swizzled_direct_gate_up_kernel<<<gu_grid, 128, 0, stream>>>(
                    x_bf16, experts.bank.gate_up, route_ids, subset, validity, hit_counter, act,
                    sc.mid_fp32, H, I, is_mul_gu, tokens, spec.top_k);
            });
        }
        CUDA_CHECK(cudaGetLastError());

        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        if (dn_is_csf) {
            const dim3 dn_grid(static_cast<unsigned>((H + 31) / 32), static_cast<unsigned>(tokens));
            nvfp4_csf32_direct_down_fused_kernel<8><<<dn_grid, 256, 0, stream>>>(
                sc.mid_fp32, experts.bank.down, route_ids, route_weights, subset, validity,
                shared_out, shared_coeff, residual, out, out_dtype, epilogue, H, I, is_mul_dn,
                tokens, spec.top_k);
        } else {
            const dim3 dn_grid(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(tokens));
            nvfp4_swizzled_direct_down_fused_kernel<8, 4><<<dn_grid, 256, 0, stream>>>(
                sc.mid_fp32, experts.bank.down, route_ids, route_weights, subset, validity,
                shared_out, shared_coeff, residual, out, out_dtype, epilogue, H, I, is_mul_dn,
                tokens, spec.top_k);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int kTileN = 32;
    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, kTileN, subset,
                        validity, hit_counter, sc.grp, stream);
    launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

    const std::int64_t max_jobs =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / kTileN + spec.experts + 16;
    const unsigned gu_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * ((I + 31) / 32), 2048));
    const unsigned dn_blocks =
        static_cast<unsigned>(std::min<std::int64_t>(max_jobs * ((H + 63) / 64), 2048));

    // Path B: Grouped Volta HMMA.884 A16 (force_a16 with T > 8)
    if (use_a16) {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            if (gu_is_csf) {
                nvfp4_grouped_gate_up_a16_hmma_kernel<true><<<gu_blocks, 256, 0, stream>>>(
                    x_bf16, experts.bank.gate_up, sc.grp, act, sc.mid_fp32, H, I, is_mul_gu);
            } else {
                nvfp4_grouped_gate_up_a16_hmma_kernel<false><<<gu_blocks, 256, 0, stream>>>(
                    x_bf16, experts.bank.gate_up, sc.grp, act, sc.mid_fp32, H, I, is_mul_gu);
            }
        });
        CUDA_CHECK(cudaGetLastError());

        if (dn_is_csf) {
            nvfp4_grouped_down_a16_hmma_kernel<true><<<dn_blocks, 256, 0, stream>>>(
                sc.mid_fp32, experts.bank.down, sc.grp, sc.routed_sum, H, I, is_mul_dn);
        } else {
            nvfp4_grouped_down_a16_hmma_kernel<false><<<dn_blocks, 256, 0, stream>>>(
                sc.mid_fp32, experts.bank.down, sc.grp, sc.routed_sum, H, I, is_mul_dn);
        }
        CUDA_CHECK(cudaGetLastError());

        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out,
                                   out_dtype, epilogue, validity, H, tokens, stream);
        return;
    }

    // Path C: Bit-Exact Quantized A4 Grouped Volta HMMA.884
    const std::int32_t h_groups       = H >> 4;
    const std::int32_t mid_ss         = I >> 4;
    const std::uint8_t* active_codes  = nullptr;
    const std::uint8_t* active_scales = nullptr;
    std::int32_t active_ss            = h_groups;
    std::int32_t active_tile_tokens   = 0;
    float preq_div                    = 0.0F;

    if (has_preq_a4) {
        active_codes       = preq.codes;
        active_scales      = static_cast<const std::uint8_t*>(preq.scales);
        active_ss          = preq.scale_stride > 0 ? preq.scale_stride : h_groups;
        active_tile_tokens = preq.scale_tile_tokens;
        preq_div           = preq.nvfp4_divisor;
    } else if (per_assign) {
        const std::int64_t total_g = static_cast<std::int64_t>(tokens) * spec.top_k * h_groups;
        const unsigned qblocks     = static_cast<unsigned>(
            std::min<std::int64_t>((total_g + 255) / 256, 4096));
        nvfp4_quantize_assignments_kernel<<<std::max(qblocks, 1U), 256, 0, stream>>>(
            x_bf16, H, route_ids, experts.calibration, sc.grp, sc.gathered_codes, sc.gathered_scales,
            h_groups);
        CUDA_CHECK(cudaGetLastError());
        active_codes  = sc.gathered_codes;
        active_scales = sc.gathered_scales;
        active_ss     = h_groups;
    } else {
        const std::int64_t total_g = static_cast<std::int64_t>(tokens) * h_groups;
        const unsigned qblocks     = static_cast<unsigned>(
            std::min<std::int64_t>((total_g + 255) / 256, 4096));
        nvfp4_quantize_input_kernel<<<std::max(qblocks, 1U), 256, 0, stream>>>(
            x_bf16, tokens, H, experts.calibration, validity, sc.in_codes, sc.in_scales, h_groups);
        CUDA_CHECK(cudaGetLastError());
        active_codes  = sc.in_codes;
        active_scales = sc.in_scales;
        active_ss     = h_groups;
    }

    dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
        if (gu_is_csf) {
            nvfp4_grouped_gate_up_a4_hmma_kernel<true><<<gu_blocks, 256, 0, stream>>>(
                active_codes, active_scales, active_ss, active_tile_tokens, per_assign, preq_div,
                experts.bank.gate_up, experts.calibration, sc.grp, act, sc.mid_codes, sc.mid_scales,
                mid_ss, H, I, is_mul_gu);
        } else {
            nvfp4_grouped_gate_up_a4_hmma_kernel<false><<<gu_blocks, 256, 0, stream>>>(
                active_codes, active_scales, active_ss, active_tile_tokens, per_assign, preq_div,
                experts.bank.gate_up, experts.calibration, sc.grp, act, sc.mid_codes, sc.mid_scales,
                mid_ss, H, I, is_mul_gu);
        }
    });
    CUDA_CHECK(cudaGetLastError());

    if (dn_is_csf) {
        nvfp4_grouped_down_a4_hmma_kernel<true><<<dn_blocks, 256, 0, stream>>>(
            sc.mid_codes, sc.mid_scales, mid_ss, experts.bank.down, experts.calibration, sc.grp,
            sc.routed_sum, H, I, is_mul_dn);
    } else {
        nvfp4_grouped_down_a4_hmma_kernel<false><<<dn_blocks, 256, 0, stream>>>(
            sc.mid_codes, sc.mid_scales, mid_ss, experts.bank.down, experts.calibration, sc.grp,
            sc.routed_sum, H, I, is_mul_dn);
    }
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, H, tokens, stream);
}

} // namespace ninfer::ops::v100::moe
