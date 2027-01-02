#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/causal/common_dev.cuh"
#include "targets/v100/attention/core/hadamard.cuh"
#include "targets/v100/attention/core/kv_codec.cuh"
#include "targets/v100/attention/core/page_accessor.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/split_pool_dev.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/qsa/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::v100_attn {
namespace {

constexpr float kQsaScale     = 0.0625F; // 1 / sqrt(256)
constexpr float kQsaScaleLog2 = kQsaScale * kLog2E;

__device__ __forceinline__ int qsa_locate_seg(const QsaSparseGqaLaunchArgs& a, int q) {
    if (!a.is_ragged) { return q / a.tokens; }
    int lo = 0, hi = a.num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (a.cu_seqlens[mid] <= q) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

__device__ __forceinline__ bool qsa_query_live(const QsaSparseGqaLaunchArgs& a, int q) {
    if (!a.is_ragged && a.valid_cols != nullptr) {
        const int b = q / a.tokens;
        const int t = q - b * a.tokens;
        if (t >= a.valid_cols[b]) { return false; }
    }
    return a.positions[q] >= 0;
}

__device__ __forceinline__ int qsa_query_work_blocks(const QsaSparseGqaLaunchArgs& a, int q) {
    if (!qsa_query_live(a, q)) { return 0; }
    const int pos = a.positions[q];
    const int cnt = max(0, min(a.top_k, a.block_counts[q]));
    const int tail = (pos + 1) & 3;
    if (cnt == 0 && tail == 0) { return 0; }
    return max(1, cnt);
}

// ============================================================================
// 1. Zero-Workspace General Fallback (arbitrary GQA ratio or top_k > 512)
// ============================================================================
__global__ void qsa_sparse_gqa_general_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    const int q    = static_cast<int>(blockIdx.x);
    const int qh   = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int Q    = a.is_ragged ? a.tokens : (a.tokens * a.batch);
    if (q >= Q || qh >= a.geom.query_heads) { return; }

    const std::int64_t row_off = static_cast<std::int64_t>(q) * a.geom.query_heads + qh;
    auto* dst                  = static_cast<__nv_bfloat16*>(a.out) + row_off * 256;

    if (!qsa_query_live(a, q)) {
        common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
        return;
    }

    const int pos    = a.positions[q];
    const int cnt    = max(0, min(a.top_k, a.block_counts[q]));
    const int tail_n = (pos + 1) & 3;
    if (cnt == 0 && tail_n == 0) {
        common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
        return;
    }

    const int seg     = qsa_locate_seg(a, q);
    const int tbl_row = a.table_rows[seg];
    const int kv_head = qh / (a.geom.query_heads / a.geom.kv_heads);
    const auto* q_row = static_cast<const __nv_bfloat16*>(a.query) + row_off * 256;

    __shared__ float s_buf[256];
    float q_reg[8], o_reg[8];
    if (a.hadamard_k) {
        float tmp[8];
        const uint4 raw = common::load_vec<uint4>(q_row + lane * 8);
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
        tmp[0] = f0.x; tmp[1] = f0.y; tmp[2] = f1.x; tmp[3] = f1.y;
        tmp[4] = f2.x; tmp[5] = f2.y; tmp[6] = f3.x; tmp[7] = f3.y;
        hadamard_d256_warp_contiguous(tmp, lane);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s_buf[lane * 8 + i] = tmp[i]; }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[c] = s_buf[c * 32 + lane];
            o_reg[c] = 0.0F;
        }
        __syncwarp();
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_reg[c] = __bfloat162float(q_row[c * 32 + lane]);
            o_reg[c] = 0.0F;
        }
    }

    float m = -CUDART_INF_F;
    float l = 0.0F;

    auto attend_token = [&](int kp) {
        const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
        const std::uint32_t tip  = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
        const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_row, lp);
        if (poff == context::kInvalidByteOffset) { return; }
        const std::uint8_t* page_ptr = a.main_desc.arena_base + poff;
        float k_reg[8], v_reg[8];
        kv_load_decoded_warp(page_ptr, a.main_desc.k_data_off, a.main_desc.k_scale_off, a.k_quant,
                             false, 256, kv_head, tip, a.main_desc.block_tokens, lane, k_reg);
        kv_load_decoded_warp(page_ptr, a.main_desc.v_data_off, a.main_desc.v_scale_off, a.v_quant,
                             a.main_desc.v_is_f16, 256, kv_head, tip, a.main_desc.block_tokens,
                             lane, v_reg);
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < 8; ++c) { dot = fmaf(q_reg[c], k_reg[c], dot); }
        dot                = common::warp_sum<32>(dot) * kQsaScale;
        const float next_m = fmaxf(m, dot);
        const float alpha  = isfinite(m) ? __expf(m - next_m) : 0.0F;
        const float w      = __expf(dot - next_m);
        l                  = fmaf(l, alpha, w);
        m                  = next_m;
#pragma unroll
        for (int c = 0; c < 8; ++c) { o_reg[c] = fmaf(w, v_reg[c], o_reg[c] * alpha); }
    };

    const std::int32_t* bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;
    for (int i = 0; i < cnt; ++i) {
        const int bbase = bids[i] * 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) { attend_token(bbase + s); }
    }
    const int tail_base = (pos + 1) - tail_n;
    for (int s = 0; s < tail_n; ++s) { attend_token(tail_base + s); }

    const float inv_l   = l > 0.0F ? (1.0F / l) : 0.0F;
    const auto* gptr    = static_cast<const __nv_bfloat16*>(a.output_gate) + row_off * 256;
    if (a.hadamard_v) {
#pragma unroll
        for (int c = 0; c < 8; ++c) { s_buf[c * 32 + lane] = o_reg[c] * inv_l; }
        __syncwarp();
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] = s_buf[lane * 8 + i]; }
        __syncwarp();
        hadamard_d256_warp_contiguous(vals, lane);
        const uint4 graw = common::load_vec<uint4>(gptr + lane * 8);
        const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
        const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
        const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
        const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
        vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
        vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
        vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
        vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
        common::store_vec(dst + lane * 8,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            const float val =
                (o_reg[c] * inv_l) * common::sigmoid(__bfloat162float(gptr[d]));
            dst[d] = __float2bfloat16_rn(val);
        }
    }
}

constexpr int kV100QsaMinSplitBlocks = 4;

__device__ __forceinline__ common::PersistentSplitConfig qsa_v100_pool_cfg(int pool_splits) {
    return common::PersistentSplitConfig{pool_splits, common::kQsaPoolSplitCap,
                                         kV100QsaMinSplitBlocks, 1, true};
}

__device__ __forceinline__ int qsa_q1_num_splits(int wb, int pool_splits) {
    const int by_b = wb / 2;
    int cap        = by_b < 1 ? 1 : by_b;
    if (cap > common::kQsaPoolSplitCap) { cap = common::kQsaPoolSplitCap; }
    return min(pool_splits, cap);
}

// Half-warp (16-thread) cooperative K row stager for D=256 across all 6 codecs.
// Uses explicit half-warp shuffle mask to prevent Volta ITS divergence deadlocks.
template <common::KvCodecKind Codec>
__device__ __forceinline__ void stage_qsa_k_row_hw16(
    const std::uint8_t* __restrict__ page_ptr, const PagedKvDeviceDesc& paged, int kv_head,
    std::uint32_t tip, int kr, int sub_lane, int full_lane, __half* __restrict__ dst_row,
    float* __restrict__ dst_inv, float* __restrict__ dst_inv1 = nullptr) {
    constexpr int D = 256;
    const int sw    = (kr & 3) | ((kr >> 1) & 4);
    const int blk   = sub_lane >> 2;
    const int sub_a = (sub_lane & 3) * 2;
    const int sub_b = sub_a + 1;
    __half* dst_a   = dst_row + (blk << 6) + ((sub_a ^ sw) << 3);
    __half* dst_b   = dst_row + (blk << 6) + ((sub_b ^ sw) << 3);

    if (page_ptr == nullptr) {
        if (sub_lane == 0) {
            *dst_inv = -1.0F;
            if (dst_inv1 != nullptr) { *dst_inv1 = -1.0F; }
        }
        common::store_vec(dst_a, make_uint4(0U, 0U, 0U, 0U));
        common::store_vec(dst_b, make_uint4(0U, 0U, 0U, 0U));
        return;
    }

    const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
    const std::uint8_t* data = page_ptr + paged.k_data_off;
    const std::uint8_t* scs  = page_ptr + paged.k_scale_off;

    if constexpr (Codec == common::KvCodecKind::Bf16F16 ||
                  Codec == common::KvCodecKind::Bf16Bf16) {
        const auto* k_row = reinterpret_cast<const __nv_bfloat16*>(data) + srow * D + sub_lane * 16;
        const uint4 r0    = common::load_vec<uint4>(k_row);
        const uint4 r1    = common::load_vec<uint4>(k_row + 8);
        float kv[16];
        const float2 a0 = common::bf16x2_bits_to_float2(r0.x);
        const float2 a1 = common::bf16x2_bits_to_float2(r0.y);
        const float2 a2 = common::bf16x2_bits_to_float2(r0.z);
        const float2 a3 = common::bf16x2_bits_to_float2(r0.w);
        const float2 b0 = common::bf16x2_bits_to_float2(r1.x);
        const float2 b1 = common::bf16x2_bits_to_float2(r1.y);
        const float2 b2 = common::bf16x2_bits_to_float2(r1.z);
        const float2 b3 = common::bf16x2_bits_to_float2(r1.w);
        kv[0]  = a0.x; kv[1]  = a0.y; kv[2]  = a1.x; kv[3]  = a1.y;
        kv[4]  = a2.x; kv[5]  = a2.y; kv[6]  = a3.x; kv[7]  = a3.y;
        kv[8]  = b0.x; kv[9]  = b0.y; kv[10] = b1.x; kv[11] = b1.y;
        kv[12] = b2.x; kv[13] = b2.y; kv[14] = b3.x; kv[15] = b3.y;
        float amax = 0.0F;
#pragma unroll
        for (int j = 0; j < 16; ++j) { amax = fmaxf(amax, fabsf(kv[j])); }
        const unsigned hw_mask = (full_lane & 16) ? 0xffff0000U : 0x0000ffffU;
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4, 16));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8, 16));
        const Pow2Scale ps = make_pow2_scale(amax);
        if (sub_lane == 0) { *dst_inv = ps.inv; }
        common::store_vec(dst_a, make_uint4(common::pack_f16x2(kv[0] * ps.scale, kv[1] * ps.scale),
                                            common::pack_f16x2(kv[2] * ps.scale, kv[3] * ps.scale),
                                            common::pack_f16x2(kv[4] * ps.scale, kv[5] * ps.scale),
                                            common::pack_f16x2(kv[6] * ps.scale, kv[7] * ps.scale)));
        common::store_vec(dst_b,
                          make_uint4(common::pack_f16x2(kv[8] * ps.scale, kv[9] * ps.scale),
                                     common::pack_f16x2(kv[10] * ps.scale, kv[11] * ps.scale),
                                     common::pack_f16x2(kv[12] * ps.scale, kv[13] * ps.scale),
                                     common::pack_f16x2(kv[14] * ps.scale, kv[15] * ps.scale)));
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        const auto* codes = reinterpret_cast<const std::int8_t*>(data) + srow * D;
        const auto* gscs  = reinterpret_cast<const __half*>(scs) + srow * 4;
        float max_sc      = 0.0F;
#pragma unroll
        for (int g = 0; g < 4; ++g) { max_sc = fmaxf(max_sc, fabsf(__half2float(gscs[g]))); }
        const bool need_scale = (max_sc > 512.0F);
        const Pow2Scale ps    = need_scale ? make_pow2_scale(max_sc * 128.0F) : Pow2Scale{1.0F, 1.0F};
        if (sub_lane == 0) { *dst_inv = ps.inv; }
        const uint4 raw = common::load_vec<uint4>(codes + sub_lane * 16);
        if (!need_scale) {
            uint4 lo, hi;
            dequant_int8_16_f16(raw, gscs[sub_lane >> 2], lo, hi);
            common::store_vec(dst_a, lo);
            common::store_vec(dst_b, hi);
        } else {
            const float sc = __half2float(gscs[sub_lane >> 2]) * ps.scale;
            const auto* c  = reinterpret_cast<const std::int8_t*>(&raw);
            unsigned h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                h[j] = common::pack_f16x2(static_cast<float>(c[2 * j]) * sc,
                                          static_cast<float>(c[2 * j + 1]) * sc);
            }
            common::store_vec(dst_a, make_uint4(h[0], h[1], h[2], h[3]));
            common::store_vec(dst_b, make_uint4(h[4], h[5], h[6], h[7]));
        }
    } else if constexpr (Codec == common::KvCodecKind::Fp8G128 ||
                         Codec == common::KvCodecKind::K8V4) {
        const auto* codes = data + srow * D;
        const auto* gscs  = scs + srow * 2;
        if (sub_lane == 0) {
            *dst_inv = common::ue8m0_to_float(gscs[0]);
            if (dst_inv1 != nullptr) { *dst_inv1 = common::ue8m0_to_float(gscs[1]); }
        }
        const uint4 raw = common::load_vec<uint4>(codes + sub_lane * 16);
        unsigned h[8];
        fp8_u32_to_half2_u32(raw.x, h[0], h[1]);
        fp8_u32_to_half2_u32(raw.y, h[2], h[3]);
        fp8_u32_to_half2_u32(raw.z, h[4], h[5]);
        fp8_u32_to_half2_u32(raw.w, h[6], h[7]);
        common::store_vec(dst_a, make_uint4(h[0], h[1], h[2], h[3]));
        common::store_vec(dst_b, make_uint4(h[4], h[5], h[6], h[7]));
    } else {
        const auto* codes = data + srow * 128;
        const auto* gscs  = scs + srow * 16;
        if (sub_lane == 0) { *dst_inv = 1.0F; }
        const uint2 raw = common::load_vec<uint2>(codes + sub_lane * 8);
        uint4 lo, hi;
        dequant_nvfp4_16_f16(raw, gscs[sub_lane], lo, hi);
        common::store_vec(dst_a, lo);
        common::store_vec(dst_b, hi);
    }
}

// Half-warp (16-thread) cooperative V row stager for D=256 into Volta V-swizzled FP16 SMEM.
template <common::KvCodecKind Codec>
__device__ __forceinline__ void stage_qsa_v_row_hw16(
    const std::uint8_t* __restrict__ page_ptr, const PagedKvDeviceDesc& paged, int kv_head,
    std::uint32_t tip, int vr, int sub_lane, float v_scale, std::uint32_t dst_row_u32) {
    constexpr int D           = 256;
    const std::uint32_t sw_u4 = (vr & 2) ? 64U : 0U;
    const bool odd_r          = (vr & 1) != 0;

    auto store16 = [&](int vc8, uint4 v) {
        const uint4 vs = odd_r ? make_uint4(v.z, v.w, v.x, v.y) : v;
        sts128(dst_row_u32 + ((static_cast<std::uint32_t>(vc8) * 16U) ^ sw_u4), vs);
    };

    if (page_ptr == nullptr) {
        store16(sub_lane * 2, make_uint4(0U, 0U, 0U, 0U));
        store16(sub_lane * 2 + 1, make_uint4(0U, 0U, 0U, 0U));
        return;
    }

    const std::size_t srow   = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
    const std::uint8_t* data = page_ptr + paged.v_data_off;
    const std::uint8_t* scs  = page_ptr + paged.v_scale_off;

    if constexpr (Codec == common::KvCodecKind::Bf16F16) {
        const auto* v_row = reinterpret_cast<const __half*>(data) + srow * D + sub_lane * 16;
        const uint4 raw0  = common::load_vec<uint4>(v_row);
        const uint4 raw1  = common::load_vec<uint4>(v_row + 8);
        if (v_scale == 1.0F) {
            store16(sub_lane * 2, raw0);
            store16(sub_lane * 2 + 1, raw1);
        } else {
            auto scale_u4 = [&](uint4 r) {
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
                const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
                const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
                const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
                return make_uint4(common::pack_f16x2(a.x * v_scale, a.y * v_scale),
                                  common::pack_f16x2(b.x * v_scale, b.y * v_scale),
                                  common::pack_f16x2(c.x * v_scale, c.y * v_scale),
                                  common::pack_f16x2(e.x * v_scale, e.y * v_scale));
            };
            store16(sub_lane * 2, scale_u4(raw0));
            store16(sub_lane * 2 + 1, scale_u4(raw1));
        }
    } else if constexpr (Codec == common::KvCodecKind::Bf16Bf16) {
        const auto* v_row = reinterpret_cast<const __nv_bfloat16*>(data) + srow * D + sub_lane * 16;
        auto cvt_u4       = [&](uint4 r) {
            const float2 a = common::bf16x2_bits_to_float2(r.x);
            const float2 b = common::bf16x2_bits_to_float2(r.y);
            const float2 c = common::bf16x2_bits_to_float2(r.z);
            const float2 e = common::bf16x2_bits_to_float2(r.w);
            return make_uint4(common::pack_f16x2(a.x * v_scale, a.y * v_scale),
                              common::pack_f16x2(b.x * v_scale, b.y * v_scale),
                              common::pack_f16x2(c.x * v_scale, c.y * v_scale),
                              common::pack_f16x2(e.x * v_scale, e.y * v_scale));
        };
        store16(sub_lane * 2, cvt_u4(common::load_vec<uint4>(v_row)));
        store16(sub_lane * 2 + 1, cvt_u4(common::load_vec<uint4>(v_row + 8)));
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        const auto* codes = reinterpret_cast<const std::int8_t*>(data) + srow * D;
        const auto* gscs  = reinterpret_cast<const __half*>(scs) + srow * 4;
        const uint4 raw   = common::load_vec<uint4>(codes + sub_lane * 16);
        const __half sc   = __float2half_rn(__half2float(gscs[sub_lane >> 2]) * v_scale);
        uint4 lo, hi;
        dequant_int8_16_f16(raw, sc, lo, hi);
        store16(sub_lane * 2, lo);
        store16(sub_lane * 2 + 1, hi);
    } else if constexpr (Codec == common::KvCodecKind::Fp8G128) {
        const auto* codes      = data + srow * D;
        const auto* gscs       = scs + srow * 2;
        const uint4 raw        = common::load_vec<uint4>(codes + sub_lane * 16);
        const std::uint8_t scb = gscs[sub_lane >> 3];
        unsigned h[8];
        fp8_u32_to_half2_u32(raw.x, h[0], h[1]);
        fp8_u32_to_half2_u32(raw.y, h[2], h[3]);
        fp8_u32_to_half2_u32(raw.z, h[4], h[5]);
        fp8_u32_to_half2_u32(raw.w, h[6], h[7]);
        if (__builtin_expect(v_scale == 1.0F && scb >= 105U && scb <= 134U, true)) {
            const __half s   = __ushort_as_half(static_cast<unsigned short>((int(scb) - 104) << 10));
            const __half2 s2 = __halves2half2(s, s);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
                h[j]             = *reinterpret_cast<const unsigned*>(&hv);
            }
        } else {
            const float eff_sc = common::ue8m0_to_float(scb) * v_scale * 256.0F;
            if (eff_sc >= 0x1p-14F && eff_sc <= 32768.0F) {
                const __half s   = __float2half_rn(eff_sc);
                const __half2 s2 = __halves2half2(s, s);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
                    h[j]             = *reinterpret_cast<const unsigned*>(&hv);
                }
            } else {
                const float g_sc = common::ue8m0_to_float(scb) * v_scale;
                const auto* b    = reinterpret_cast<const std::uint8_t*>(&raw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h[j] = common::pack_f16x2(v100::decode_e4m3_f32(b[2 * j]) * g_sc,
                                              v100::decode_e4m3_f32(b[2 * j + 1]) * g_sc);
                }
            }
        }
        store16(sub_lane * 2, make_uint4(h[0], h[1], h[2], h[3]));
        store16(sub_lane * 2 + 1, make_uint4(h[4], h[5], h[6], h[7]));
    } else {
        const auto* codes = data + srow * 128;
        const auto* gscs  = scs + srow * 16;
        const uint2 raw   = common::load_vec<uint2>(codes + sub_lane * 8);
        if (v_scale == 1.0F) {
            uint4 lo, hi;
            dequant_nvfp4_16_f16(raw, gscs[sub_lane], lo, hi);
            store16(sub_lane * 2, lo);
            store16(sub_lane * 2 + 1, hi);
        } else {
            const float sc      = v100::decode_e4m3_f32(gscs[sub_lane]) * v_scale;
            const unsigned w[2] = {raw.x, raw.y};
            unsigned h[8];
#pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
#pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const std::uint8_t byte =
                        static_cast<std::uint8_t>((w[wi] >> (bi * 8)) & 0xffU);
                    const float2 f = v100::decode_e2m1_byte_f32x2(byte);
                    h[wi * 4 + bi] = common::pack_f16x2(f.x * sc, f.y * sc);
                }
            }
            store16(sub_lane * 2, make_uint4(h[0], h[1], h[2], h[3]));
            store16(sub_lane * 2 + 1, make_uint4(h[4], h[5], h[6], h[7]));
        }
    }
}

// Fast block-parallel V tile amax scan using already-resolved SMEM page pointers.
// For Fp8G128 and Int8G64, reads only the 2B/8B scale metadata across all vcnt rows in ONE parallel wave!
template <common::KvCodecKind Codec, int Warps>
__device__ __forceinline__ float scan_qsa_v_amax_block(
    const std::uint8_t* const* s_page, const std::uint32_t* s_tip, int vcnt,
    const PagedKvDeviceDesc& paged, int kv_head, int tid, int warp, int lane, float* s_v_amax) {
    float local_amax = 0.0F;
    if constexpr (Codec == common::KvCodecKind::Fp8G128) {
        if (tid < vcnt && s_page[tid] != nullptr) {
            const std::size_t srow = static_cast<std::size_t>(kv_head) * paged.block_tokens + s_tip[tid];
            const auto* gscs       = s_page[tid] + paged.v_scale_off + srow * 2;
            const std::uint8_t smx = gscs[0] > gscs[1] ? gscs[0] : gscs[1];
            local_amax             = common::ue8m0_to_float(smx) * 448.0F;
        }
    } else if constexpr (Codec == common::KvCodecKind::Int8G64) {
        if (tid < vcnt && s_page[tid] != nullptr) {
            const std::size_t srow = static_cast<std::size_t>(kv_head) * paged.block_tokens + s_tip[tid];
            const auto* gscs       = reinterpret_cast<const __half*>(s_page[tid] + paged.v_scale_off) + srow * 4;
            float mx               = 0.0F;
#pragma unroll
            for (int g = 0; g < 4; ++g) { mx = fmaxf(mx, fabsf(__half2float(gscs[g]))); }
            local_amax = mx * 128.0F;
        }
    } else if constexpr (Codec == common::KvCodecKind::Bf16Bf16) {
        const int hw_id    = tid >> 4;
        const int sub_lane = tid & 15;
        for (int vr = hw_id; vr < vcnt; vr += Warps * 2) {
            const auto* p_ptr = s_page[vr];
            if (p_ptr != nullptr) {
                const std::size_t srow =
                    static_cast<std::size_t>(kv_head) * paged.block_tokens + s_tip[vr];
                const auto* v_row = reinterpret_cast<const __nv_bfloat16*>(
                                        p_ptr + paged.v_data_off) +
                                    srow * 256 + sub_lane * 16;
                const uint4 r0 = common::load_vec<uint4>(v_row);
                const uint4 r1 = common::load_vec<uint4>(v_row + 8);
                const float2 a0 = common::bf16x2_bits_to_float2(r0.x);
                const float2 a1 = common::bf16x2_bits_to_float2(r0.y);
                const float2 a2 = common::bf16x2_bits_to_float2(r0.z);
                const float2 a3 = common::bf16x2_bits_to_float2(r0.w);
                const float2 b0 = common::bf16x2_bits_to_float2(r1.x);
                const float2 b1 = common::bf16x2_bits_to_float2(r1.y);
                const float2 b2 = common::bf16x2_bits_to_float2(r1.z);
                const float2 b3 = common::bf16x2_bits_to_float2(r1.w);
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(a0.x), fabsf(a0.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(a1.x), fabsf(a1.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(a2.x), fabsf(a2.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(a3.x), fabsf(a3.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(b0.x), fabsf(b0.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(b1.x), fabsf(b1.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(b2.x), fabsf(b2.y)));
                local_amax      = fmaxf(local_amax, fmaxf(fabsf(b3.x), fabsf(b3.y)));
            }
        }
    }
    local_amax = common::warp_max<32>(local_amax);
    if (lane == 0) { s_v_amax[warp] = local_amax; }
    __syncthreads();
    float tile_amax = s_v_amax[0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) { tile_amax = fmaxf(tile_amax, s_v_amax[w]); }
    return tile_amax;
}

// ============================================================================
// 2. Native Volta HMMA.884 4-Warp Split-K Decode / Verify Engine (G in {4,6,8,12}, all 6 codecs)
//    - 4 warps (128 threads), KeySub = 64 tokens (16 QSA blocks):
//      * 1 parallel page lookup for all 64 tokens (cached in SMEM for K, V-scan, V)
//      * All 8 half-warps cooperatively load K/V (8 rows/wave, 100% lane utilization)
//      * 2 warps compute K-halves [0..31] & [32..63] in parallel for G<=8 (4 warps for G==12)
//      * Every compute warp holds acc[8][8] (64 regs -> STACK:0 across all G!)
//      * Coalesced float4 partial store / direct gated BF16 output
// ============================================================================
__global__ void qsa_build_large_decode_plan_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a,
                                                   int Q) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ unsigned long long s_total;
    __shared__ int s_active;
    __shared__ int s_shortest;
    __shared__ int s_any_split;
    if (tid == 0) {
        s_total     = 0ULL;
        s_active    = 0;
        s_shortest  = 0x7fffffff;
        s_any_split = 0;
    }
    __syncthreads();

    for (int q = tid; q < Q; q += static_cast<int>(blockDim.x)) {
        const int b      = qsa_query_work_blocks(a, q);
        a.rows[q].blocks = b;
        if (b > 0) {
            atomicAdd(&s_total, static_cast<unsigned long long>(b));
            atomicAdd(&s_active, 1);
            atomicMin(&s_shortest, b);
        }
    }
    __syncthreads();

    const auto cfg = qsa_v100_pool_cfg(a.pool_splits);
    if (tid == 0) {
        int off = 0;
        for (int q = 0; q < Q; ++q) {
            const int b      = a.rows[q].blocks;
            const int c      = common::large_pool_count(cfg, b, s_active, s_shortest, s_total);
            a.rows[q].offset = off;
            a.rows[q].count  = c;
            if (c > 1) { s_any_split = 1; }
            for (int s = 0; s < c && (off + s) < a.pool_splits; ++s) { a.workers[off + s] = q; }
            off += c;
        }
        for (int w = off; w < a.pool_splits; ++w) { a.workers[w] = -1; }
        a.hdr->workers   = off;
        a.hdr->any_split = s_any_split;
    }
}

template <int G, common::KvCodecKind Codec>
__launch_bounds__(128, 2) __global__
    void qsa_volta_hmma_decode_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int Q) {
    static_assert(G == 4 || G == 6 || G == 8 || G == 12);
    constexpr int D           = 256;
    constexpr int Warps       = 4;
    constexpr int KeySub      = 64; // 16 QSA blocks of 4 tokens
    constexpr bool SingleM    = (G <= 8);
    constexpr int Br          = SingleM ? 8 : 16;
    constexpr int ActiveWarps = SingleM ? 2 : 4;
    constexpr int RowB        = D * 2;
    constexpr bool NeedVScan  = (Codec == common::KvCodecKind::Bf16Bf16 ||
                                 Codec == common::KvCodecKind::Int8G64 ||
                                 Codec == common::KvCodecKind::Fp8G128);

    const int slot    = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    __shared__ int s_plan[4]; // {q, local_split, num_splits, partial_base}
    if (Q == 1) {
        if (tid == 0) {
            const int wb = qsa_query_work_blocks(a, 0);
            if (wb <= 0) {
                s_plan[0] = -2; // empty Q=1 -> slot 0 zeroes out
                s_plan[1] = 0;
                s_plan[2] = 0;
                s_plan[3] = 0;
            } else {
                const int ns = qsa_q1_num_splits(wb, a.pool_splits);
                s_plan[0]    = (slot < ns) ? 0 : -1;
                s_plan[1]    = slot;
                s_plan[2]    = ns;
                s_plan[3]    = 0;
            }
        }
    } else if (Q <= common::kQsaWarpPoolLimit) {
        if (warp == 0) {
            const auto cfg  = qsa_v100_pool_cfg(a.pool_splits);
            const auto pool = compute_warp_split_pool(cfg, Q, [&](int qi) {
                return qsa_query_work_blocks(a, qi);
            });
            const auto sl = pool.worker(slot);
            if (lane == 0) {
                if (sl.batch < 0 || sl.num_splits <= 0) {
                    s_plan[0] = -1;
                } else {
                    s_plan[0] = sl.batch;
                    s_plan[1] = sl.local_split;
                    s_plan[2] = sl.num_splits;
                    s_plan[3] = sl.partial_base;
                }
            }
        }
    } else {
        if (tid == 0) {
            const int q0 = a.workers[slot];
            if (q0 < 0) {
                s_plan[0] = -1;
            } else {
                const auto r = a.rows[q0];
                s_plan[0]    = q0;
                s_plan[1]    = slot - r.offset;
                s_plan[2]    = r.count;
                s_plan[3]    = r.offset;
            }
        }
    }
    __syncthreads();

    const int q = s_plan[0];
    if (q < 0) {
        if (q == -2 && slot == 0) {
            for (int h = warp; h < G; h += Warps) {
                const int qh = kv_head * G + h;
                common::store_vec(static_cast<__nv_bfloat16*>(a.out) +
                                      static_cast<std::int64_t>(qh) * D + lane * 8,
                                  make_uint4(0U, 0U, 0U, 0U));
            }
        }
        ninfer::pdl::trigger_dependents();
        return;
    }

    const int local_split  = s_plan[1];
    const int num_splits   = s_plan[2];
    const int partial_base = s_plan[3];

    const int pos     = a.positions[q];
    const int cnt     = max(0, min(a.top_k, a.block_counts[q]));
    const int tail_n  = (pos + 1) & 3;
    const int seg     = qsa_locate_seg(a, q);
    const int tbl_r   = a.table_rows[seg];
    const int base_b  = cnt / num_splits;
    const int rem_b   = cnt - base_b * num_splits;
    const int b0      = local_split * base_b + min(local_split, rem_b);
    const int b1      = b0 + base_b + (local_split < rem_b ? 1 : 0);
    const int my_tail = (local_split == 0) ? tail_n : 0;

    __shared__ __align__(16) __half s_q[Br * D];
    union alignas(16) {
        __half kv[KeySub * D];
        float partial[ActiveWarps][8][D];
    } __shared__ s_buf;
    __shared__ float s_q_inv[Br];
    __shared__ float s_k_inv[KeySub];
    __shared__ float s_k_inv1[KeySub];
    __shared__ const std::uint8_t* s_page[KeySub];
    __shared__ std::uint32_t s_tip[KeySub];
    __shared__ float s_v_amax[Warps];
    __shared__ float s_stat_m[ActiveWarps][8];
    __shared__ float s_stat_l[ActiveWarps][8];

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_buf.kv);

    const auto* q_base_ptr = static_cast<const __nv_bfloat16*>(a.query) +
                             static_cast<std::int64_t>(q) * a.geom.query_heads * D;

    // All 4 warps cooperatively stage G query heads into XOR-swizzled FP16 SMEM
    for (int r = warp; r < Br; r += Warps) {
        const bool live = (r < G);
        float qv[8];
        float amax = 0.0F;
        if (live) {
            const auto* q_row = q_base_ptr + static_cast<std::int64_t>(kv_head * G + r) * D;
            const uint4 raw   = common::load_vec<uint4>(q_row + lane * 8);
            const float2 f0   = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1   = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2   = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3   = common::bf16x2_bits_to_float2(raw.w);
            qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
            qv[4] = f2.x; qv[5] = f2.y; qv[6] = f3.x; qv[7] = f3.y;
            if (a.hadamard_k) { hadamard_d256_warp_contiguous(qv, lane); }
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(qv[j])); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { qv[j] = 0.0F; }
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw      = (r & 3) | ((r >> 1) & 4);
        const int blk     = lane >> 3;
        const int sub8    = lane & 7;
        const int dst8    = (blk << 6) | ((sub8 ^ sw) << 3);
        const unsigned h0 = common::pack_f16x2(qv[0] * ps.scale, qv[1] * ps.scale);
        const unsigned h1 = common::pack_f16x2(qv[2] * ps.scale, qv[3] * ps.scale);
        const unsigned h2 = common::pack_f16x2(qv[4] * ps.scale, qv[5] * ps.scale);
        const unsigned h3 = common::pack_f16x2(qv[6] * ps.scale, qv[7] * ps.scale);
        common::store_vec(s_q + r * D + dst8, make_uint4(h0, h1, h2, h3));
    }
    __syncthreads();

    const int m              = SingleM ? 0 : (warp >> 1);
    const int kh             = warp & 1; // 0: K cols 0..31, 1: K cols 32..63
    const bool compute_warp  = SingleM ? (warp < 2) : true;
    const int qp             = (lane >> 2) & 3;
    const int h              = lane >> 4;
    const int t              = lane & 3;
    const int a_row          = t + 4 * h;
    const int lane_row       = (lane & 1) + 4 * h;

    const int q_r                 = m * 8 + a_row;
    const std::uint32_t qr0_base  = qs_base + static_cast<std::uint32_t>(q_r * RowB);
    const std::uint32_t q_swiz_xor =
        static_cast<std::uint32_t>((q_r & 3) | ((q_r >> 1) & 4)) * 16U;
    const int k_local             = kh * 32 + qp * 8 + a_row;
    const std::uint32_t k0_base   = ks_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;
    const int v_sub               = (2 * qp + h) ^ (t & 1);
    const int v_flip              = (t & 2) ? 8 : 0;
    const std::uint32_t v_kh_off  = static_cast<std::uint32_t>(kh * 32 * RowB);
    const std::uint32_t v_base_ev =
        ks_base + v_kh_off + static_cast<std::uint32_t>((t * D + (v_sub + v_flip) * 4) * 2);
    const std::uint32_t v_base_od =
        ks_base + v_kh_off + static_cast<std::uint32_t>((t * D + (v_sub + (8 - v_flip)) * 4) * 2);

    const float q_scale_a = kQsaScaleLog2 * s_q_inv[lane_row + m * 8];
    const float q_scale_b = kQsaScaleLog2 * s_q_inv[lane_row + m * 8 + 2];
    float m_a             = -CUDART_INF_F;
    float m_b             = -CUDART_INF_F;
    float l_a             = 0.0F;
    float l_b             = 0.0F;
    float acc[8][8];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[n][i] = 0.0F; }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    const std::int32_t* bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;
    const int blk_toks       = (b1 - b0) * 4;
    const int total_toks     = blk_toks + my_tail;
    const int tail_base      = (pos + 1) - tail_n;
    const int hw_id          = tid >> 4;
    const int sub_lane       = tid & 15;

    for (int t0 = 0; t0 < total_toks; t0 += KeySub) {
        const int vcnt = min(KeySub, total_toks - t0);

        // 1 parallel page-table lookup across all 64 tokens (reused by K, V-scan, and V!)
        if (tid < KeySub) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0U;
            if (tid < vcnt) {
                const int lt = t0 + tid;
                const int kp = (lt < blk_toks) ? (bids[b0 + (lt >> 2)] * 4 + (lt & 3))
                                               : (tail_base + (lt - blk_toks));
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = a.main_desc.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                }
            }
            s_page[tid] = p_ptr;
            s_tip[tid]  = tip;
        }
        __syncthreads();

        // All 8 half-warps cooperatively stage 64 K rows (8 rows/wave x 8 waves)
#pragma unroll
        for (int kr = hw_id; kr < KeySub; kr += Warps * 2) {
            stage_qsa_k_row_hw16<Codec>(s_page[kr], a.main_desc, kv_head, s_tip[kr], kr, sub_lane,
                                        lane, s_buf.kv + kr * D, s_k_inv + kr, s_k_inv1 + kr);
        }
        __syncthreads();

        // S = Q * K^T via HMMA.884 row.col (2 compute warps for G<=8, 4 for G==12)
        float s[8]{};
        float k_inv_col[4]{};
        if (compute_warp) {
            constexpr bool kTwoScaleK =
                (Codec == common::KvCodecKind::Fp8G128 || Codec == common::KvCodecKind::K8V4);
            const int col0 = kh * 32 + qp * 8 + (lane & 2);
            k_inv_col[0]   = s_k_inv[col0];
            k_inv_col[1]   = s_k_inv[col0 + 1];
            k_inv_col[2]   = s_k_inv[col0 + 4];
            k_inv_col[3]   = s_k_inv[col0 + 5];
            if constexpr (kTwoScaleK) {
#pragma unroll 4
                for (int chunk = 0; chunk < 16; ++chunk) {
                    const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
                    const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
                    const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
                    const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
                    const uint4 q0            = lds128(qr0_base + q_off);
                    const uint4 k0v           = lds128(k0_base + k_off);
                    hmma_row_col(s, q0.x, q0.y, k0v.x, k0v.y);
                    hmma_row_col(s, q0.z, q0.w, k0v.z, k0v.w);
                }
                float s1[8]{};
#pragma unroll 4
                for (int chunk = 16; chunk < 32; ++chunk) {
                    const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
                    const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
                    const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
                    const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
                    const uint4 q0            = lds128(qr0_base + q_off);
                    const uint4 k0v           = lds128(k0_base + k_off);
                    hmma_row_col(s1, q0.x, q0.y, k0v.x, k0v.y);
                    hmma_row_col(s1, q0.z, q0.w, k0v.z, k0v.w);
                }
                const float k_inv1_col[4]{
                    s_k_inv1[col0],
                    s_k_inv1[col0 + 1],
                    s_k_inv1[col0 + 4],
                    s_k_inv1[col0 + 5],
                };
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int ci    = ((i & 4) >> 1) | (i & 1);
                    const float qsc = ((i & 2) ? q_scale_b : q_scale_a) * 256.0F;
                    s[i]            = fmaf(s[i], qsc * k_inv_col[ci], s1[i] * (qsc * k_inv1_col[ci]));
                }
            } else {
#pragma unroll 4
                for (int chunk = 0; chunk < 32; ++chunk) {
                    const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
                    const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
                    const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
                    const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
                    const uint4 q0            = lds128(qr0_base + q_off);
                    const uint4 k0v           = lds128(k0_base + k_off);
                    hmma_row_col(s, q0.x, q0.y, k0v.x, k0v.y);
                    hmma_row_col(s, q0.z, q0.w, k0v.z, k0v.w);
                }
            }
        }
        __syncthreads();

        // Fast parallel V scale scan (1 wave for Fp8G128/Int8G64)
        float v_rescale_acc = 1.0F;
        if constexpr (NeedVScan) {
            const float tile_amax = scan_qsa_v_amax_block<Codec, Warps>(
                s_page, s_tip, vcnt, a.main_desc, kv_head, tid, warp, lane, s_v_amax);
            if (tile_amax > 0.0F) {
                const bool need_init =
                    (!v_scaled_init) && (tile_amax > 32768.0F || tile_amax < 1.0e-2F);
                const bool need_grow = (tile_amax * v_scale_cur > 32768.0F);
                v_scaled_init        = true;
                if (need_init || need_grow) {
                    const Pow2Scale vs = make_pow2_scale(tile_amax);
                    v_rescale_acc      = vs.scale * v_inv_cur;
                    v_scale_cur        = vs.scale;
                    v_inv_cur          = vs.inv;
                }
            }
        }

        // All 8 half-warps cooperatively stage 64 V rows into Volta V-swizzled SMEM
#pragma unroll
        for (int vr = hw_id; vr < KeySub; vr += Warps * 2) {
            stage_qsa_v_row_hw16<Codec>(s_page[vr], a.main_desc, kv_head, s_tip[vr], vr, sub_lane,
                                        v_scale_cur,
                                        ks_base + static_cast<std::uint32_t>(vr * RowB));
        }

        // Softmax + P pack + acc rescale (overlaps with V stores before syncthreads!)
        unsigned p_reg[4]{};
        if (compute_warp) {
            const int ra = lane_row + m * 8;
            const int rb = ra + 2;
            float bm_a   = -CUDART_INF_F;
            float bm_b   = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ci     = ((i & 4) >> 1) | (i & 1);
                const int kcol   = kh * 32 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool upper = (i & 2) != 0;
                const bool rlive = (upper ? rb : ra) < G;
                const bool keep  = rlive && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F);
                if constexpr (Codec == common::KvCodecKind::Fp8G128 ||
                              Codec == common::KvCodecKind::K8V4) {
                    s[i] = keep ? s[i] : -CUDART_INF_F;
                } else {
                    const float sc = (upper ? q_scale_b : q_scale_a) * k_inv_col[ci];
                    s[i]           = keep ? (s[i] * sc) : -CUDART_INF_F;
                }
                if (upper) { bm_b = fmaxf(bm_b, s[i]); }
                else { bm_a = fmaxf(bm_a, s[i]); }
            }
            bm_a = qp_row_max3(bm_a);
            bm_b = qp_row_max3(bm_b);

            const float nm_a    = fmaxf(m_a, bm_a);
            const float nm_b    = fmaxf(m_b, bm_b);
            const float alpha_a = isfinite(m_a) ? common::exp2_approx(m_a - nm_a) : 0.0F;
            const float alpha_b = isfinite(m_b) ? common::exp2_approx(m_b - nm_b) : 0.0F;
            float bl_a = 0.0F, bl_b = 0.0F;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i      = g * 2;
                const bool upper = (g & 1) != 0;
                const float nm   = upper ? nm_b : nm_a;
                const float p0   = (isfinite(nm) && isfinite(s[i]))
                                       ? common::exp2_approx(s[i] - nm)
                                       : 0.0F;
                const float p1   = (isfinite(nm) && isfinite(s[i + 1]))
                                       ? common::exp2_approx(s[i + 1] - nm)
                                       : 0.0F;
                if (upper) { bl_b += p0 + p1; }
                else { bl_a += p0 + p1; }
                const __half2 h2 = __floats2half2_rn(p0, p1);
                p_reg[g]         = *reinterpret_cast<const unsigned*>(&h2);
            }
            bl_a = qp_row_sum3(bl_a);
            bl_b = qp_row_sum3(bl_b);

            l_a = fmaf(l_a, alpha_a, bl_a);
            l_b = fmaf(l_b, alpha_b, bl_b);
            m_a = nm_a;
            m_b = nm_b;

            const float acc_sa = alpha_a * v_rescale_acc;
            const float acc_sb = alpha_b * v_rescale_acc;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[n][i] *= (i & 2) ? acc_sb : acc_sa; }
            }
        }
        __syncthreads();

        // O += P * V
        if (compute_warp) {
#pragma unroll 2
            for (int step = 0; step < 8; ++step) {
                const int src_x    = (lane & 0x11) | ((step >> 1) << 2);
                const int src_y    = src_x | 2;
                const int lo_idx   = (step & 1) ? 2 : 0;
                const int hi_idx   = lo_idx + 1;
                const unsigned x0l = __shfl_sync(0xffffffffU, p_reg[lo_idx], src_x);
                const unsigned x0h = __shfl_sync(0xffffffffU, p_reg[hi_idx], src_x);
                const unsigned y0l = __shfl_sync(0xffffffffU, p_reg[lo_idx], src_y);
                const unsigned y0h = __shfl_sync(0xffffffffU, p_reg[hi_idx], src_y);
                const unsigned p0x = (lane & 2) ? x0h : x0l;
                const unsigned p0y = (lane & 2) ? y0h : y0l;

                const std::uint32_t row_off = static_cast<std::uint32_t>(4 * step * RowB);
                const std::uint32_t ve      = v_base_ev + row_off;
                const std::uint32_t vo      = v_base_od + row_off;
#pragma unroll
                for (int n2 = 0; n2 < 8; n2 += 2) {
                    const std::uint32_t off = static_cast<std::uint32_t>((n2 >> 1) * 128);
                    const uint2 va          = lds64(ve + off);
                    hmma_row_row(acc[n2], p0x, p0y, va.x, va.y);
                    const uint2 vb = lds64(vo + off);
                    hmma_row_row(acc[n2 + 1], p0x, p0y, vb.x, vb.y);
                }
            }
        }
        __syncthreads();
    }

    // Merge the 2 K-halves (warp 2*m + 0 and 2*m + 1) through s_buf.partial!
    if (compute_warp) {
        const int ra_l = lane_row;
        const int rb_l = ra_l + 2;
        if ((lane & 14) == 0) {
            s_stat_m[warp][ra_l] = m_a;
            s_stat_l[warp][ra_l] = l_a;
            s_stat_m[warp][rb_l] = m_b;
            s_stat_l[warp][rb_l] = l_b;
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const int r_sub = (i & 2) ? rb_l : ra_l;
                const int d     = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                float* dst      = &s_buf.partial[warp][r_sub][d];
                dst[0]          = acc[n][i] * v_inv_cur;
                dst[1]          = acc[n][i + 1] * v_inv_cur;
            }
        }
    }
    __syncthreads();

    ninfer::pdl::trigger_dependents();

    const bool writer_warp = SingleM ? (warp == 0) : ((warp & 1) == 0);
    if (!writer_warp) { return; }

    const int q_heads = a.geom.query_heads;
    const int w0_idx  = 2 * m;
    const int w1_idx  = w0_idx + 1;
    const int pslot   = partial_base + local_split;

    for (int r_sub = 0; r_sub < 8; ++r_sub) {
        const int lh = m * 8 + r_sub;
        if (lh >= G) { break; }
        const float m0 = s_stat_m[w0_idx][r_sub];
        const float l0 = s_stat_l[w0_idx][r_sub];
        const float m1 = s_stat_m[w1_idx][r_sub];
        const float l1 = s_stat_l[w1_idx][r_sub];
        const float mc = fmaxf(m0, m1);
        const float w0 = (l0 > 0.0F && isfinite(m0)) ? common::exp2_approx(m0 - mc) : 0.0F;
        const float w1 = (l1 > 0.0F && isfinite(m1)) ? common::exp2_approx(m1 - mc) : 0.0F;
        const float lc = fmaf(l0, w0, l1 * w1);

        const float4 a0 = common::load_vec<float4>(&s_buf.partial[w0_idx][r_sub][lane * 8]);
        const float4 a1 = common::load_vec<float4>(&s_buf.partial[w0_idx][r_sub][lane * 8 + 4]);
        const float4 b0 = common::load_vec<float4>(&s_buf.partial[w1_idx][r_sub][lane * 8]);
        const float4 b1 = common::load_vec<float4>(&s_buf.partial[w1_idx][r_sub][lane * 8 + 4]);
        float vals[8]   = {
            fmaf(a0.x, w0, b0.x * w1), fmaf(a0.y, w0, b0.y * w1), fmaf(a0.z, w0, b0.z * w1),
            fmaf(a0.w, w0, b0.w * w1), fmaf(a1.x, w0, b1.x * w1), fmaf(a1.y, w0, b1.y * w1),
            fmaf(a1.z, w0, b1.z * w1), fmaf(a1.w, w0, b1.w * w1),
        };

        const int qh = kv_head * G + lh;
        if (num_splits == 1) {
            const float inv_l = lc > 0.0F ? __frcp_rn(lc) : 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) { vals[j] *= inv_l; }
            if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
            const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
            const auto* gptr =
                static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
            const uint4 graw = common::load_vec<uint4>(gptr);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
            vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
            vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
            vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
            common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + lane * 8,
                              make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                         common::pack_bf16x2(vals[2], vals[3]),
                                         common::pack_bf16x2(vals[4], vals[5]),
                                         common::pack_bf16x2(vals[6], vals[7])));
        } else {
            const std::int64_t prow = static_cast<std::int64_t>(pslot) * q_heads + qh;
            float* dst              = a.ws_acc + prow * 256 + lane * 8;
            common::store_vec(dst, make_float4(vals[0], vals[1], vals[2], vals[3]));
            common::store_vec(dst + 4, make_float4(vals[4], vals[5], vals[6], vals[7]));
            if (lane == 0) {
                a.ws_ml[prow * 2]     = mc;
                a.ws_ml[prow * 2 + 1] = lc;
            }
        }
    }
}

__device__ __forceinline__ void qsa_merge_resolve_and_weights(
    const QsaSparseGqaLaunchArgs& a, int Q, int q, int qh, int warp, int lane, int* s_plan,
    float* s_w, float& s_mg, float& s_inv_l) {
    constexpr int kMaxCachedS = 64;
    if (warp != 0) { return; }

    int num_splits   = 0;
    int partial_base = 0;
    if (Q == 1) {
        if (lane == 0) {
            const int wb = qsa_query_work_blocks(a, 0);
            num_splits   = (wb <= 0) ? 0 : qsa_q1_num_splits(wb, a.pool_splits);
        }
        num_splits = __shfl_sync(0xffffffffU, num_splits, 0);
    } else if (Q <= common::kQsaWarpPoolLimit) {
        const auto cfg  = qsa_v100_pool_cfg(a.pool_splits);
        const auto pool = compute_warp_split_pool(cfg, Q, [&](int qi) {
            return qsa_query_work_blocks(a, qi);
        });
        const auto r = pool.row(q);
        num_splits   = r.count;
        partial_base = r.offset;
    } else {
        if (lane == 0) {
            const auto r = a.rows[q];
            num_splits   = r.count;
            partial_base = r.offset;
        }
        num_splits   = __shfl_sync(0xffffffffU, num_splits, 0);
        partial_base = __shfl_sync(0xffffffffU, partial_base, 0);
    }

    if (lane == 0) {
        s_plan[0] = num_splits;
        s_plan[1] = partial_base;
    }

    const int q_heads = a.geom.query_heads;
    if (num_splits == 0) {
        const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
        common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + lane * 8,
                          make_uint4(0U, 0U, 0U, 0U));
        return;
    }
    if (num_splits <= 1) { return; }

    ninfer::pdl::wait_for_dependencies();

    if (num_splits <= 32) {
        float ms = -CUDART_INF_F;
        float ls = 0.0F;
        if (lane < num_splits) {
            const std::int64_t prow =
                static_cast<std::int64_t>(partial_base + lane) * q_heads + qh;
            const float2 ml = common::load_vec<float2>(a.ws_ml + prow * 2);
            ms              = ml.x;
            ls              = ml.y;
        }
        const float mg = common::warp_max<32>(ms);
        const float w =
            (lane < num_splits && ls > 0.0F && isfinite(ms)) ? common::exp2_approx(ms - mg) : 0.0F;
        if (lane < num_splits) { s_w[lane] = w; }
        const float lg = common::warp_sum<32>(ls * w);
        if (lane == 0) {
            s_mg    = mg;
            s_inv_l = lg > 0.0F ? __frcp_rn(lg) : 0.0F;
        }
        return;
    }

    float local_m = -CUDART_INF_F;
    for (int s = lane; s < num_splits; s += 32) {
        const std::int64_t prow = static_cast<std::int64_t>(partial_base + s) * q_heads + qh;
        local_m                 = fmaxf(local_m, a.ws_ml[prow * 2]);
    }
    const float mg = common::warp_max<32>(local_m);
    float local_l  = 0.0F;
    for (int s = lane; s < num_splits; s += 32) {
        const std::int64_t prow = static_cast<std::int64_t>(partial_base + s) * q_heads + qh;
        const float2 ml         = common::load_vec<float2>(a.ws_ml + prow * 2);
        const float w =
            (ml.y > 0.0F && isfinite(ml.x)) ? common::exp2_approx(ml.x - mg) : 0.0F;
        if (s < kMaxCachedS) { s_w[s] = w; }
        local_l = fmaf(ml.y, w, local_l);
    }
    const float lg = common::warp_sum<32>(local_l);
    if (lane == 0) {
        s_mg    = mg;
        s_inv_l = lg > 0.0F ? __frcp_rn(lg) : 0.0F;
    }
}

template <bool SplitHybrid, bool HadamardV>
__launch_bounds__(SplitHybrid ? 256 : 128) __global__
    void qsa_decode_merge_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int Q) {
    constexpr int kMaxCachedS = 64;
    constexpr int kSmemFloat4 = SplitHybrid ? (3 * 64) : (HadamardV ? 64 : 1);
    const int q               = static_cast<int>(blockIdx.x);
    const int qh              = static_cast<int>(blockIdx.y);
    const int q_heads         = a.geom.query_heads;
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;
    if (q >= Q || qh >= q_heads) { return; }

    __shared__ int s_plan[2];
    __shared__ float s_w[kMaxCachedS];
    __shared__ float s_mg;
    __shared__ float s_inv_l;
    __shared__ __align__(16) float4 s_buf[kSmemFloat4];

    qsa_merge_resolve_and_weights(a, Q, q, qh, warp, lane, s_plan, s_w, s_mg, s_inv_l);
    __syncthreads();

    const int num_splits = s_plan[0];
    if (num_splits <= 1) { return; }

    ninfer::pdl::wait_for_dependencies();

    const int partial_base  = s_plan[1];
    const float mg          = s_mg;
    const float inv_l       = s_inv_l;
    const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;

    auto split_weight = [&](int s) -> float {
        if (s < kMaxCachedS) { return s_w[s]; }
        const std::int64_t prow = static_cast<std::int64_t>(partial_base + s) * q_heads + qh;
        const float2 ml         = common::load_vec<float2>(a.ws_ml + prow * 2);
        return (ml.y > 0.0F && isfinite(ml.x)) ? common::exp2_approx(ml.x - mg) : 0.0F;
    };

    if constexpr (SplitHybrid) {
        const int sg    = warp >> 1;
        const int d_tid = ((warp & 1) << 5) | lane;
        const int d     = d_tid * 4;
        float4 acc      = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int s = sg; s < num_splits; s += 4) {
            const float ws = split_weight(s);
            if (ws != 0.0F) {
                const std::int64_t prow =
                    static_cast<std::int64_t>(partial_base + s) * q_heads + qh;
                const float4 v = common::load_vec<float4>(a.ws_acc + prow * 256 + d);
                acc.x          = __fmaf_rn(v.x, ws, acc.x);
                acc.y          = __fmaf_rn(v.y, ws, acc.y);
                acc.z          = __fmaf_rn(v.z, ws, acc.z);
                acc.w          = __fmaf_rn(v.w, ws, acc.w);
            }
        }
        if (sg > 0) { s_buf[(sg - 1) * 64 + d_tid] = acc; }
        __syncthreads();

        if (sg == 0) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float4 o = s_buf[g * 64 + d_tid];
                acc.x += o.x;
                acc.y += o.y;
                acc.z += o.z;
                acc.w += o.w;
            }
            acc.x *= inv_l;
            acc.y *= inv_l;
            acc.z *= inv_l;
            acc.w *= inv_l;
            if constexpr (!HadamardV) {
                const auto* gptr =
                    static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + d;
                const uint2 graw = common::load_vec<uint2>(gptr);
                const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                acc.x *= common::sigmoid(g0.x);
                acc.y *= common::sigmoid(g0.y);
                acc.z *= common::sigmoid(g1.x);
                acc.w *= common::sigmoid(g1.y);
                common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + d,
                                  make_uint2(common::pack_bf16x2(acc.x, acc.y),
                                             common::pack_bf16x2(acc.z, acc.w)));
            } else {
                s_buf[d_tid] = acc;
            }
        }
    } else {
        const int d = tid * 2;
        float x     = 0.0F;
        float y     = 0.0F;
        for (int s = 0; s < num_splits; ++s) {
            const float ws = split_weight(s);
            if (ws != 0.0F) {
                const std::int64_t prow =
                    static_cast<std::int64_t>(partial_base + s) * q_heads + qh;
                const float2 v = common::load_vec<float2>(a.ws_acc + prow * 256 + d);
                x              = __fmaf_rn(v.x, ws, x);
                y              = __fmaf_rn(v.y, ws, y);
            }
        }
        x *= inv_l;
        y *= inv_l;
        if constexpr (!HadamardV) {
            const auto* gptr = static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + d;
            const unsigned gbits = *reinterpret_cast<const unsigned*>(gptr);
            const float2 g       = common::bf16x2_bits_to_float2(gbits);
            *reinterpret_cast<unsigned*>(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + d) =
                common::pack_bf16x2(x * common::sigmoid(g.x), y * common::sigmoid(g.y));
        } else {
            auto* srow  = reinterpret_cast<float*>(s_buf);
            srow[d]     = x;
            srow[d + 1] = y;
        }
    }

    if constexpr (HadamardV) {
        __syncthreads();
        if (warp == 0) {
            const auto* srow = reinterpret_cast<const float*>(s_buf);
            float vals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { vals[i] = srow[lane * 8 + i]; }
            hadamard_d256_warp_contiguous(vals, lane);
            const auto* gptr =
                static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
            const uint4 graw = common::load_vec<uint4>(gptr);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
            vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
            vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
            vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
            common::store_vec(static_cast<__nv_bfloat16*>(a.out) + roff * 256 + lane * 8,
                              make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                         common::pack_bf16x2(vals[2], vals[3]),
                                         common::pack_bf16x2(vals[4], vals[5]),
                                         common::pack_bf16x2(vals[6], vals[7])));
        }
    }
}

// ============================================================================
// 3. Native Volta HMMA.884 4-Query Quad-Union Engine (Prefill: max_tiles > 0, top_k <= 512)
//    - Two 4-query sub-tiles per 8-query tile (20,528 B <= kQsaUnionTileMaxBytes = 24 KiB)
//    - Page-preserving 4096-slot hash + Gray-code 15-bucket counting sort (O(N), zero overflow)
//    - 4 warps (128 threads, 33 KiB SMEM -> 2 CTAs/SM) + inactive-warp skip on QK/softmax/PV!
// ============================================================================
struct alignas(16) QsaUnionTile {
    std::int32_t q_ids[8];
    std::int32_t num_q;
    std::int32_t tbl_row;
    std::int32_t sub_blocks[2];
    std::int32_t block_ids[2][2048];
    std::uint8_t qmasks[2][2048];
};
static_assert(sizeof(QsaUnionTile) <= common::kQsaUnionTileMaxBytes);

__global__ void qsa_build_union_tiles_plan_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    if (threadIdx.x != 0) { return; }
    auto* tiles = static_cast<QsaUnionTile*>(a.ws_union_tiles);
    int nt      = 0;
    if (!a.is_ragged) {
        for (int b = 0; b < a.batch; ++b) {
            const int tr = a.table_rows[b];
            for (int t0 = 0; t0 < a.tokens; t0 += 8) {
                auto& tile = tiles[nt++];
                const int nq = min(8, a.tokens - t0);
                tile.num_q   = nq;
                tile.tbl_row = tr;
                for (int i = 0; i < nq; ++i) { tile.q_ids[i] = b * a.tokens + t0 + i; }
            }
        }
    } else {
        for (int s = 0; s < a.num_seqs; ++s) {
            const int beg = a.cu_seqlens[s];
            const int end = a.cu_seqlens[s + 1];
            const int tr  = a.table_rows[s];
            for (int q0 = beg; q0 < end; q0 += 8) {
                auto& tile   = tiles[nt++];
                const int nq = min(8, end - q0);
                tile.num_q   = nq;
                tile.tbl_row = tr;
                for (int i = 0; i < nq; ++i) { tile.q_ids[i] = q0 + i; }
            }
        }
    }
    a.hdr->num_tiles = nt;
}

__launch_bounds__(128, 4) __global__
    void qsa_dedup_union_tiles_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    const int ti   = static_cast<int>(blockIdx.x) >> 1;
    const int half = static_cast<int>(blockIdx.x) & 1;
    if (ti >= a.hdr->num_tiles) { return; }
    auto& tile      = static_cast<QsaUnionTile*>(a.ws_union_tiles)[ti];
    const int sub_q = max(0, min(4, tile.num_q - half * 4));
    const int tid   = static_cast<int>(threadIdx.x);
    if (sub_q == 0) {
        if (tid == 0) { tile.sub_blocks[half] = 0; }
        return;
    }

    // 4096-slot page-preserving hash table + 15-bucket Gray-code counting sort (20.1 KiB -> 4 CTAs/SM)
    constexpr int kSlots = 4096;
    __shared__ std::int32_t s_ht_key[kSlots];
    __shared__ std::uint32_t s_ht_mask[kSlots / 4];
    __shared__ int s_cls[16];

    for (int i = tid; i < kSlots; i += 128) { s_ht_key[i] = -1; }
    for (int i = tid; i < kSlots / 4; i += 128) { s_ht_mask[i] = 0U; }
    if (tid < 16) { s_cls[tid] = 0; }
    __syncthreads();

    // 1 warp per query in this 4-query sub-tile
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp < sub_q) {
        const int q = tile.q_ids[half * 4 + warp];
        if (qsa_query_live(a, q)) {
            const int cnt            = max(0, min(a.top_k, a.block_counts[q]));
            const std::int32_t* bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;
            const std::uint32_t qbit = 1U << warp;
            for (int i = lane; i < cnt; i += 32) {
                const std::int32_t bid = bids[i];
                if (bid < 0) { continue; }
                unsigned slot = (((static_cast<unsigned>(bid >> 2) * 2654435761U) >> 20) & ~3U) |
                                (static_cast<unsigned>(bid) & 3U);
                while (true) {
                    const std::int32_t cur = atomicCAS(&s_ht_key[slot], -1, bid);
                    if (cur == -1 || cur == bid) {
                        atomicOr(&s_ht_mask[slot >> 2], qbit << ((slot & 3) * 8));
                        break;
                    }
                    slot = (slot + 1U) & (kSlots - 1U);
                }
            }
        }
    }
    __syncthreads();

    // Pass 1: count non-empty hash entries per 4-bit membership class (1..15)
    for (int i = tid; i < kSlots; i += 128) {
        const std::int32_t k = s_ht_key[i];
        const int c = (k >= 0) ? static_cast<int>((s_ht_mask[i >> 2] >> ((i & 3) * 8)) & 0xfU) : 0;
        const unsigned same = __match_any_sync(0xffffffffU, c);
        if (c > 0 && (same & ((1U << lane) - 1U)) == 0U) { atomicAdd(&s_cls[c], __popc(same)); }
    }
    __syncthreads();

    // Gray-code exclusive prefix sum across the 15 non-empty 4-bit classes
    if (tid == 0) {
        constexpr unsigned long long kGrayMasks = 0x89BAEFDC4576231ULL;
        int start                               = 0;
#pragma unroll 1
        for (int g = 0; g < 15; ++g) {
            const int c   = static_cast<int>((kGrayMasks >> (4 * g)) & 15ULL);
            const int cnt = s_cls[c];
            s_cls[c]      = start;
            start += cnt;
        }
        tile.sub_blocks[half] = start;
    }
    __syncthreads();

    // Pass 2: scatter into Gray-ordered sub-tile block list
    auto* out_ids   = tile.block_ids[half];
    auto* out_masks = tile.qmasks[half];
    for (int i = tid; i < kSlots; i += 128) {
        const std::int32_t k = s_ht_key[i];
        const int c = (k >= 0) ? static_cast<int>((s_ht_mask[i >> 2] >> ((i & 3) * 8)) & 0xfU) : 0;
        const unsigned same = __match_any_sync(0xffffffffU, c);
        const int leader    = __ffs(same) - 1;
        int base            = 0;
        if (c > 0 && lane == leader) { base = atomicAdd(&s_cls[c], __popc(same)); }
        base = __shfl_sync(0xffffffffU, base, leader);
        if (c > 0) {
            const int dst  = base + __popc(same & ((1U << lane) - 1U));
            out_ids[dst]   = k;
            out_masks[dst] = static_cast<std::uint8_t>(c);
        }
    }
}

template <int G, common::KvCodecKind Codec>
__launch_bounds__(128, 2) __global__
    void qsa_volta_hmma_union_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int q_pass) {
    static_assert(G == 4 || G == 6 || G == 8 || G == 12);
    constexpr int D          = 256;
    constexpr int Warps      = 4; // 4 warps x 8 Q rows = Br 32 -> 33 KiB SMEM -> 2 CTAs/SM!
    constexpr int Br         = 32;
    constexpr int KeySub     = 32; // 8 union blocks of 4 tokens
    constexpr int RowB       = D * 2;
    constexpr bool NeedVScan = (Codec == common::KvCodecKind::Bf16Bf16 ||
                                Codec == common::KvCodecKind::Int8G64 ||
                                Codec == common::KvCodecKind::Fp8G128);

    const int sub_tile = static_cast<int>(blockIdx.x) / a.union_splits;
    const int sp       = static_cast<int>(blockIdx.x) - sub_tile * a.union_splits;
    const int ti       = sub_tile >> 1;
    const int half     = sub_tile & 1;
    const int kv_head  = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;

    if (ti >= a.hdr->num_tiles) {
        if (a.union_splits > 1) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const auto& tile  = static_cast<const QsaUnionTile*>(a.ws_union_tiles)[ti];
    const int sub_q0  = half * 4;
    const int nq      = max(0, min(4, tile.num_q - sub_q0));
    const int total_r = nq * G;
    const int r_base  = q_pass * Br;
    if (r_base >= total_r) {
        if (a.union_splits > 1) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const int r_end = min(total_r, r_base + Br);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* s_q            = reinterpret_cast<__half*>(smem_raw);
    __half* s_kv           = s_q + Br * D;
    float* s_q_inv         = reinterpret_cast<float*>(s_kv + KeySub * D);
    float* s_k_inv         = s_q_inv + Br;
    float* s_k_inv1        = s_k_inv + KeySub;
    float* s_v_amax        = s_k_inv1 + KeySub;
    std::uint32_t* s_qmask = reinterpret_cast<std::uint32_t*>(s_v_amax + Warps);
    std::uint32_t* s_tip   = s_qmask + KeySub;
    const std::uintptr_t p_addr =
        (reinterpret_cast<std::uintptr_t>(s_tip + KeySub) + 7ULL) & ~7ULL;
    const std::uint8_t** s_page = reinterpret_cast<const std::uint8_t**>(p_addr);

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_kv);
    const int q_heads           = a.geom.query_heads;

    // Each of the 4 warps stages its 8 grouped Q rows
    for (int i = 0; i < 8; ++i) {
        const int r     = warp * 8 + i;
        const int gr    = r_base + r;
        const int lq    = gr < r_end ? (gr / G) : 0;
        const int lh    = gr < r_end ? (gr - lq * G) : 0;
        const int q     = gr < r_end ? tile.q_ids[sub_q0 + lq] : 0;
        const bool live = (gr < r_end) && qsa_query_live(a, q);
        float qv[8];
        float amax = 0.0F;
        if (live) {
            const auto* q_row = static_cast<const __nv_bfloat16*>(a.query) +
                                (static_cast<std::int64_t>(q) * q_heads + kv_head * G + lh) * D;
            const uint4 raw = common::load_vec<uint4>(q_row + lane * 8);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
            qv[0] = f0.x; qv[1] = f0.y; qv[2] = f1.x; qv[3] = f1.y;
            qv[4] = f2.x; qv[5] = f2.y; qv[6] = f3.x; qv[7] = f3.y;
            if (a.hadamard_k) { hadamard_d256_warp_contiguous(qv, lane); }
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(qv[j])); }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { qv[j] = 0.0F; }
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw      = (r & 3) | ((r >> 1) & 4);
        const int blk     = lane >> 3;
        const int sub8    = lane & 7;
        const int dst8    = (blk << 6) | ((sub8 ^ sw) << 3);
        const unsigned h0 = common::pack_f16x2(qv[0] * ps.scale, qv[1] * ps.scale);
        const unsigned h1 = common::pack_f16x2(qv[2] * ps.scale, qv[3] * ps.scale);
        const unsigned h2 = common::pack_f16x2(qv[4] * ps.scale, qv[5] * ps.scale);
        const unsigned h3 = common::pack_f16x2(qv[6] * ps.scale, qv[7] * ps.scale);
        common::store_vec(s_q + r * D + dst8, make_uint4(h0, h1, h2, h3));
    }
    __syncthreads();

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int q_r      = warp * 8 + a_row;
    const int ra       = warp * 8 + lane_row;
    const int rb       = ra + 2;

    const std::uint32_t qr0_base = qs_base + static_cast<std::uint32_t>(q_r * RowB);
    const std::uint32_t q_swiz_xor =
        static_cast<std::uint32_t>((q_r & 3) | ((q_r >> 1) & 4)) * 16U;
    const int k_local             = qp * 8 + a_row;
    const std::uint32_t k0_base   = ks_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;
    const int v_sub               = (2 * qp + h) ^ (t & 1);
    const int v_flip              = (t & 2) ? 8 : 0;
    const std::uint32_t v_base_ev = ks_base + static_cast<std::uint32_t>((t * D + (v_sub + v_flip) * 4) * 2);
    const std::uint32_t v_base_od =
        ks_base + static_cast<std::uint32_t>((t * D + (v_sub + (8 - v_flip)) * 4) * 2);

    const int gra        = r_base + ra;
    const int grb        = r_base + rb;
    const int lq_a       = gra < r_end ? (gra / G) : 0;
    const int lq_b       = grb < r_end ? (grb / G) : 0;
    const bool live_a    = (gra < r_end) && qsa_query_live(a, tile.q_ids[sub_q0 + lq_a]);
    const bool live_b    = (grb < r_end) && qsa_query_live(a, tile.q_ids[sub_q0 + lq_b]);
    const float q_scale_a = kQsaScaleLog2 * s_q_inv[ra];
    const float q_scale_b = kQsaScaleLog2 * s_q_inv[rb];
    const std::uint32_t bit_a = 1U << lq_a;
    const std::uint32_t bit_b = 1U << lq_b;

    // Warp-level query-interest mask for Gray-code inactive-warp skipping
    std::uint32_t my_qbits = 0U;
    if (r_base + warp * 8 < r_end) {
        const int r0_w  = r_base + warp * 8;
        const int r1_w  = min(r_end - 1, r0_w + 7);
        const int lq0_w = r0_w / G;
        const int lq1_w = r1_w / G;
        for (int qi = lq0_w; qi <= lq1_w; ++qi) {
            if (qsa_query_live(a, tile.q_ids[sub_q0 + qi])) { my_qbits |= (1U << qi); }
        }
    }

    float m_a = -CUDART_INF_F;
    float m_b = -CUDART_INF_F;
    float l_a = 0.0F;
    float l_b = 0.0F;
    float acc[8][8];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[n][i] = 0.0F; }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    const int nb     = tile.sub_blocks[half];
    const int base_b = nb / a.union_splits;
    const int rem_b  = nb - base_b * a.union_splits;
    const int ub0    = sp * base_b + min(sp, rem_b);
    const int ub1    = ub0 + base_b + (sp < rem_b ? 1 : 0);

    __shared__ int s_tail_pos[16];
    __shared__ std::uint32_t s_tail_mask[16];
    __shared__ int s_ntail;
    __shared__ std::uint32_t s_tile_qm;
    __shared__ float s_tile_fp8_vamax;
    if (tid == 0) {
        int nt = 0;
        if (sp == 0) {
            for (int lq = 0; lq < nq; ++lq) {
                const int q = tile.q_ids[sub_q0 + lq];
                if (!qsa_query_live(a, q)) { continue; }
                const int pos = a.positions[q];
                const int tn  = (pos + 1) & 3;
                const int tb  = (pos + 1) - tn;
                for (int j = 0; j < tn; ++j) {
                    const int p = tb + j;
                    int found   = -1;
                    for (int u = 0; u < nt; ++u) {
                        if (s_tail_pos[u] == p) {
                            found = u;
                            break;
                        }
                    }
                    if (found >= 0) {
                        s_tail_mask[found] |= (1U << lq);
                    } else if (nt < 16) {
                        s_tail_pos[nt]  = p;
                        s_tail_mask[nt] = (1U << lq);
                        ++nt;
                    }
                }
            }
        }
        s_ntail = nt;
    }
    __syncthreads();

    const int union_toks = (ub1 - ub0) * 4;
    const int total_toks = union_toks + s_ntail;
    const int tbl_r      = tile.tbl_row;
    const int hw_id      = tid >> 4;
    const int sub_lane   = tid & 15;
    const auto* sub_ids  = tile.block_ids[half];
    const auto* sub_msks = tile.qmasks[half];

    for (int t0 = 0; t0 < total_toks; t0 += KeySub) {
        const int vcnt = min(KeySub, total_toks - t0);

        if (warp == 0) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0U;
            std::uint32_t qm          = 0U;
            float v_am                = 0.0F;
            if (lane < vcnt) {
                const int lt = t0 + lane;
                int kp       = 0;
                if (lt < union_toks) {
                    const int u_idx = ub0 + (lt >> 2);
                    kp              = sub_ids[u_idx] * 4 + (lt & 3);
                    qm              = static_cast<std::uint32_t>(sub_msks[u_idx]);
                } else {
                    kp = s_tail_pos[lt - union_toks];
                    qm = s_tail_mask[lt - union_toks];
                }
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> a.main_desc.page_shift;
                const std::uint64_t poff = resolve_logical_page_offset_any(a.main_desc, tbl_r, lp);
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = a.main_desc.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & a.main_desc.page_mask;
                    if constexpr (Codec == common::KvCodecKind::Fp8G128) {
                        const std::size_t srow =
                            static_cast<std::size_t>(kv_head) * a.main_desc.block_tokens + tip;
                        const auto* gscs = p_ptr + a.main_desc.v_scale_off + srow * 2;
                        const std::uint8_t smx = gscs[0] > gscs[1] ? gscs[0] : gscs[1];
                        v_am                   = common::ue8m0_to_float(smx) * 448.0F;
                    }
                }
            }
            s_page[lane]  = p_ptr;
            s_tip[lane]   = tip;
            s_qmask[lane] = qm;
            std::uint32_t qm_or = qm;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qm_or |= __shfl_xor_sync(0xffffffffU, qm_or, off);
            }
            if constexpr (Codec == common::KvCodecKind::Fp8G128) {
                v_am = common::warp_max<32>(v_am);
                if (lane == 0) { s_tile_fp8_vamax = v_am; }
            }
            if (lane == 0) { s_tile_qm = qm_or; }
        }
        __syncthreads();

        const bool warp_active = ((s_tile_qm & my_qbits) != 0U);

        // All 8 half-warps cooperatively stage 32 K rows in 4 coalesced waves!
        // For Fp8G128, issue all 4 LDG.128 loads up front to overlap HBM2 latency!
        if constexpr (Codec == common::KvCodecKind::Fp8G128) {
            uint4 k_raw[4];
            std::uint8_t k_sc0[4], k_sc1[4];
            bool k_ok[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int kr              = hw_id + w * 8;
                const std::uint8_t* p_ptr = s_page[kr];
                k_ok[w]                   = (p_ptr != nullptr);
                if (k_ok[w]) {
                    const std::size_t srow =
                        static_cast<std::size_t>(kv_head) * a.main_desc.block_tokens + s_tip[kr];
                    k_raw[w] = common::load_vec<uint4>(
                        p_ptr + a.main_desc.k_data_off + srow * 256 + sub_lane * 16);
                    const auto* gscs = p_ptr + a.main_desc.k_scale_off + srow * 2;
                    k_sc0[w]         = gscs[0];
                    k_sc1[w]         = gscs[1];
                }
            }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int kr    = hw_id + w * 8;
                const int sw    = (kr & 3) | ((kr >> 1) & 4);
                const int blk   = sub_lane >> 2;
                const int sub_a = (sub_lane & 3) * 2;
                __half* dst_a   = s_kv + kr * D + (blk << 6) + ((sub_a ^ sw) << 3);
                __half* dst_b   = s_kv + kr * D + (blk << 6) + (((sub_a + 1) ^ sw) << 3);
                if (!k_ok[w]) {
                    if (sub_lane == 0) {
                        s_k_inv[kr]  = -1.0F;
                        s_k_inv1[kr] = -1.0F;
                    }
                    common::store_vec(dst_a, make_uint4(0U, 0U, 0U, 0U));
                    common::store_vec(dst_b, make_uint4(0U, 0U, 0U, 0U));
                } else {
                    if (sub_lane == 0) {
                        s_k_inv[kr]  = common::ue8m0_to_float(k_sc0[w]);
                        s_k_inv1[kr] = common::ue8m0_to_float(k_sc1[w]);
                    }
                    unsigned h[8];
                    fp8_u32_to_half2_u32(k_raw[w].x, h[0], h[1]);
                    fp8_u32_to_half2_u32(k_raw[w].y, h[2], h[3]);
                    fp8_u32_to_half2_u32(k_raw[w].z, h[4], h[5]);
                    fp8_u32_to_half2_u32(k_raw[w].w, h[6], h[7]);
                    common::store_vec(dst_a, make_uint4(h[0], h[1], h[2], h[3]));
                    common::store_vec(dst_b, make_uint4(h[4], h[5], h[6], h[7]));
                }
            }
        } else {
#pragma unroll
            for (int kr = hw_id; kr < KeySub; kr += Warps * 2) {
                stage_qsa_k_row_hw16<Codec>(s_page[kr], a.main_desc, kv_head, s_tip[kr], kr,
                                            sub_lane, lane, s_kv + kr * D, s_k_inv + kr,
                                            s_k_inv1 + kr);
            }
        }
        __syncthreads();

        float s[8]{};
        float k_inv_col[4]{};
        std::uint32_t qm_col[4]{};
        if (warp_active) {
            constexpr bool kTwoScaleK =
                (Codec == common::KvCodecKind::Fp8G128 || Codec == common::KvCodecKind::K8V4);
            const int col0 = qp * 8 + (lane & 2);
            k_inv_col[0]   = s_k_inv[col0];
            k_inv_col[1]   = s_k_inv[col0 + 1];
            k_inv_col[2]   = s_k_inv[col0 + 4];
            k_inv_col[3]   = s_k_inv[col0 + 5];
            qm_col[0]      = s_qmask[col0];
            qm_col[1]      = s_qmask[col0 + 1];
            qm_col[2]      = s_qmask[col0 + 4];
            qm_col[3]      = s_qmask[col0 + 5];
            if constexpr (kTwoScaleK) {
#pragma unroll 4
                for (int chunk = 0; chunk < 16; ++chunk) {
                    const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
                    const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
                    const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
                    const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
                    const uint4 q0            = lds128(qr0_base + q_off);
                    const uint4 k0v           = lds128(k0_base + k_off);
                    hmma_row_col(s, q0.x, q0.y, k0v.x, k0v.y);
                    hmma_row_col(s, q0.z, q0.w, k0v.z, k0v.w);
                }
                float s1[8]{};
#pragma unroll 4
                for (int chunk = 16; chunk < 32; ++chunk) {
                    const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
                    const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
                    const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
                    const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
                    const uint4 q0            = lds128(qr0_base + q_off);
                    const uint4 k0v           = lds128(k0_base + k_off);
                    hmma_row_col(s1, q0.x, q0.y, k0v.x, k0v.y);
                    hmma_row_col(s1, q0.z, q0.w, k0v.z, k0v.w);
                }
                const float k_inv1_col[4]{
                    s_k_inv1[col0],
                    s_k_inv1[col0 + 1],
                    s_k_inv1[col0 + 4],
                    s_k_inv1[col0 + 5],
                };
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int ci    = ((i & 4) >> 1) | (i & 1);
                    const float qsc = ((i & 2) ? q_scale_b : q_scale_a) * 256.0F;
                    s[i]            = fmaf(s[i], qsc * k_inv_col[ci], s1[i] * (qsc * k_inv1_col[ci]));
                }
            } else {
#pragma unroll 4
                for (int chunk = 0; chunk < 32; ++chunk) {
                    const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
                    const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
                    const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
                    const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
                    const uint4 q0            = lds128(qr0_base + q_off);
                    const uint4 k0v           = lds128(k0_base + k_off);
                    hmma_row_col(s, q0.x, q0.y, k0v.x, k0v.y);
                    hmma_row_col(s, q0.z, q0.w, k0v.z, k0v.w);
                }
            }
        }
        __syncthreads();

        float v_rescale_acc = 1.0F;
        if constexpr (NeedVScan) {
            const float tile_amax =
                (Codec == common::KvCodecKind::Fp8G128)
                    ? s_tile_fp8_vamax
                    : scan_qsa_v_amax_block<Codec, Warps>(s_page, s_tip, vcnt, a.main_desc, kv_head,
                                                          tid, warp, lane, s_v_amax);
            if (tile_amax > 0.0F) {
                const bool need_init =
                    (!v_scaled_init) && (tile_amax > 32768.0F || tile_amax < 1.0e-2F);
                const bool need_grow = (tile_amax * v_scale_cur > 32768.0F);
                v_scaled_init        = true;
                if (need_init || need_grow) {
                    const Pow2Scale vs = make_pow2_scale(tile_amax);
                    v_rescale_acc      = vs.scale * v_inv_cur;
                    v_scale_cur        = vs.scale;
                    v_inv_cur          = vs.inv;
                }
            }
        }

        // All 8 half-warps cooperatively stage 32 V rows in 4 coalesced waves!
        if constexpr (Codec == common::KvCodecKind::Fp8G128) {
            uint4 v_raw[4];
            std::uint8_t v_sc[4];
            bool v_ok[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int vr              = hw_id + w * 8;
                const std::uint8_t* p_ptr = s_page[vr];
                v_ok[w]                   = (p_ptr != nullptr);
                if (v_ok[w]) {
                    const std::size_t srow =
                        static_cast<std::size_t>(kv_head) * a.main_desc.block_tokens + s_tip[vr];
                    v_raw[w] = common::load_vec<uint4>(
                        p_ptr + a.main_desc.v_data_off + srow * 256 + sub_lane * 16);
                    v_sc[w] = (p_ptr + a.main_desc.v_scale_off + srow * 2)[sub_lane >> 3];
                }
            }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int vr              = hw_id + w * 8;
                const std::uint32_t row_u = ks_base + static_cast<std::uint32_t>(vr * RowB);
                const std::uint32_t sw_u4 = (vr & 2) ? 64U : 0U;
                const bool odd_r          = (vr & 1) != 0;
                auto store16              = [&](int vc8, uint4 v) {
                    const uint4 vs = odd_r ? make_uint4(v.z, v.w, v.x, v.y) : v;
                    sts128(row_u + ((static_cast<std::uint32_t>(vc8) * 16U) ^ sw_u4), vs);
                };
                if (!v_ok[w]) {
                    store16(sub_lane * 2, make_uint4(0U, 0U, 0U, 0U));
                    store16(sub_lane * 2 + 1, make_uint4(0U, 0U, 0U, 0U));
                } else {
                    unsigned h[8];
                    fp8_u32_to_half2_u32(v_raw[w].x, h[0], h[1]);
                    fp8_u32_to_half2_u32(v_raw[w].y, h[2], h[3]);
                    fp8_u32_to_half2_u32(v_raw[w].z, h[4], h[5]);
                    fp8_u32_to_half2_u32(v_raw[w].w, h[6], h[7]);
                    const std::uint8_t scb = v_sc[w];
                    if (__builtin_expect(v_scale_cur == 1.0F && scb >= 105U && scb <= 134U, true)) {
                        const __half s =
                            __ushort_as_half(static_cast<unsigned short>((int(scb) - 104) << 10));
                        const __half2 s2 = __halves2half2(s, s);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const __half2 hv = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
                            h[j]             = *reinterpret_cast<const unsigned*>(&hv);
                        }
                    } else {
                        const float eff_sc = common::ue8m0_to_float(scb) * v_scale_cur * 256.0F;
                        if (eff_sc >= 0x1p-14F && eff_sc <= 32768.0F) {
                            const __half s   = __float2half_rn(eff_sc);
                            const __half2 s2 = __halves2half2(s, s);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const __half2 hv =
                                    __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
                                h[j] = *reinterpret_cast<const unsigned*>(&hv);
                            }
                        } else {
                            const float g_sc = common::ue8m0_to_float(scb) * v_scale_cur;
                            const auto* b    = reinterpret_cast<const std::uint8_t*>(&v_raw[w]);
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                h[j] = common::pack_f16x2(v100::decode_e4m3_f32(b[2 * j]) * g_sc,
                                                          v100::decode_e4m3_f32(b[2 * j + 1]) * g_sc);
                            }
                        }
                    }
                    store16(sub_lane * 2, make_uint4(h[0], h[1], h[2], h[3]));
                    store16(sub_lane * 2 + 1, make_uint4(h[4], h[5], h[6], h[7]));
                }
            }
        } else {
#pragma unroll
            for (int vr = hw_id; vr < KeySub; vr += Warps * 2) {
                stage_qsa_v_row_hw16<Codec>(s_page[vr], a.main_desc, kv_head, s_tip[vr], vr,
                                            sub_lane, v_scale_cur,
                                            ks_base + static_cast<std::uint32_t>(vr * RowB));
            }
        }

        unsigned p_reg[4]{};
        if (warp_active) {
            float bm_a = -CUDART_INF_F, bm_b = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ci     = ((i & 4) >> 1) | (i & 1);
                const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                const bool upper = (i & 2) != 0;
                const bool qlive = upper ? live_b : live_a;
                const bool match = (qm_col[ci] & (upper ? bit_b : bit_a)) != 0U;
                const bool keep  = qlive && match && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F);
                if constexpr (Codec == common::KvCodecKind::Fp8G128 ||
                              Codec == common::KvCodecKind::K8V4) {
                    s[i] = keep ? s[i] : -CUDART_INF_F;
                } else {
                    const float sc = (upper ? q_scale_b : q_scale_a) * k_inv_col[ci];
                    s[i]           = keep ? (s[i] * sc) : -CUDART_INF_F;
                }
                if (upper) { bm_b = fmaxf(bm_b, s[i]); }
                else { bm_a = fmaxf(bm_a, s[i]); }
            }
            bm_a = qp_row_max3(bm_a);
            bm_b = qp_row_max3(bm_b);

            const float nm_a    = fmaxf(m_a, bm_a);
            const float nm_b    = fmaxf(m_b, bm_b);
            const float alpha_a = isfinite(m_a) ? common::exp2_approx(m_a - nm_a) : 0.0F;
            const float alpha_b = isfinite(m_b) ? common::exp2_approx(m_b - nm_b) : 0.0F;
            float bl_a = 0.0F, bl_b = 0.0F;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i      = g * 2;
                const bool upper = (g & 1) != 0;
                const float nm   = upper ? nm_b : nm_a;
                const float p0   = (isfinite(nm) && isfinite(s[i]))
                                       ? common::exp2_approx(s[i] - nm)
                                       : 0.0F;
                const float p1   = (isfinite(nm) && isfinite(s[i + 1]))
                                       ? common::exp2_approx(s[i + 1] - nm)
                                       : 0.0F;
                if (upper) { bl_b += p0 + p1; }
                else { bl_a += p0 + p1; }
                const __half2 h2 = __floats2half2_rn(p0, p1);
                p_reg[g]         = *reinterpret_cast<const unsigned*>(&h2);
            }
            bl_a = qp_row_sum3(bl_a);
            bl_b = qp_row_sum3(bl_b);

            l_a = fmaf(l_a, alpha_a, bl_a);
            l_b = fmaf(l_b, alpha_b, bl_b);
            m_a = nm_a;
            m_b = nm_b;

            const float acc_sa = alpha_a * v_rescale_acc;
            const float acc_sb = alpha_b * v_rescale_acc;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[n][i] *= (i & 2) ? acc_sb : acc_sa; }
            }
        } else if (v_rescale_acc != 1.0F) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[n][i] *= v_rescale_acc; }
            }
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll 2
            for (int step = 0; step < 8; ++step) {
                const int src_x    = (lane & 0x11) | ((step >> 1) << 2);
                const int src_y    = src_x | 2;
                const unsigned pl  = (step & 1) ? p_reg[2] : p_reg[0];
                const unsigned ph  = (step & 1) ? p_reg[3] : p_reg[1];
                const unsigned x0l = __shfl_sync(0xffffffffU, pl, src_x);
                const unsigned x0h = __shfl_sync(0xffffffffU, ph, src_x);
                const unsigned y0l = __shfl_sync(0xffffffffU, pl, src_y);
                const unsigned y0h = __shfl_sync(0xffffffffU, ph, src_y);
                const unsigned p0x = (lane & 2) ? x0h : x0l;
                const unsigned p0y = (lane & 2) ? y0h : y0l;

                const std::uint32_t row_off = static_cast<std::uint32_t>(4 * step * RowB);
                const std::uint32_t ve      = v_base_ev + row_off;
                const std::uint32_t vo      = v_base_od + row_off;
#pragma unroll
                for (int n2 = 0; n2 < 8; n2 += 2) {
                    const std::uint32_t off = static_cast<std::uint32_t>((n2 >> 1) * 128);
                    const uint2 va          = lds64(ve + off);
                    hmma_row_row(acc[n2], p0x, p0y, va.x, va.y);
                    const uint2 vb = lds64(vo + off);
                    hmma_row_row(acc[n2 + 1], p0x, p0y, vb.x, vb.y);
                }
            }
        }
        if (t0 + KeySub < total_toks) { __syncthreads(); }
    }

    if (a.union_splits > 1) { ninfer::pdl::trigger_dependents(); }

    if (a.union_splits == 1) {
        // 4 warps * 256 floats = 4 KiB <= 16 KiB = sizeof(s_kv)!
        __syncthreads();
        float* w_buf      = reinterpret_cast<float*>(s_kv) + warp * 256;
        const float inv_a = l_a > 0.0F ? (v_inv_cur / l_a) : 0.0F;
        const float inv_b = l_b > 0.0F ? (v_inv_cur / l_b) : 0.0F;
        for (int r_sub = 0; r_sub < 8; ++r_sub) {
            const int gr = r_base + warp * 8 + r_sub;
            if (gr >= r_end) { break; }
            const int lq            = gr / G;
            const int lh            = gr - lq * G;
            const int q             = tile.q_ids[sub_q0 + lq];
            const int qh            = kv_head * G + lh;
            const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
            auto* dst               = static_cast<__nv_bfloat16*>(a.out) + roff * 256;
            if (!qsa_query_live(a, q)) {
                common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
                continue;
            }
            const int target_half = (r_sub & 2) ? 1 : 0;
            const bool my_row     = (lane_row == (r_sub & ~2));
            if (my_row) {
                if (target_half) {
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int d0  = 32 * n + 8 * qp + (lane & 2);
                        w_buf[d0]     = acc[n][2] * inv_b;
                        w_buf[d0 + 1] = acc[n][3] * inv_b;
                        w_buf[d0 + 4] = acc[n][6] * inv_b;
                        w_buf[d0 + 5] = acc[n][7] * inv_b;
                    }
                } else {
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int d0  = 32 * n + 8 * qp + (lane & 2);
                        w_buf[d0]     = acc[n][0] * inv_a;
                        w_buf[d0 + 1] = acc[n][1] * inv_a;
                        w_buf[d0 + 4] = acc[n][4] * inv_a;
                        w_buf[d0 + 5] = acc[n][5] * inv_a;
                    }
                }
            }
            __syncwarp();
            float vals[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) { vals[j] = w_buf[lane * 8 + j]; }
            __syncwarp();
            if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
            const auto* gptr =
                static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
            const uint4 graw = common::load_vec<uint4>(gptr);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
            vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
            vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
            vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
            common::store_vec(dst + lane * 8,
                              make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                         common::pack_bf16x2(vals[2], vals[3]),
                                         common::pack_bf16x2(vals[4], vals[5]),
                                         common::pack_bf16x2(vals[6], vals[7])));
        }
    } else {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const int gr     = upper ? grb : gra;
                if (gr >= r_end) { continue; }
                const int lq            = gr / G;
                const int lh            = gr - lq * G;
                const int q             = tile.q_ids[sub_q0 + lq];
                const int qh            = kv_head * G + lh;
                const int pslot         = q * a.union_splits + sp;
                const std::int64_t prow = static_cast<std::int64_t>(pslot) * q_heads + qh;
                const int d             = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                float* dst              = a.ws_acc + prow * 256 + d;
                dst[0]                  = acc[n][i] * v_inv_cur;
                dst[1]                  = acc[n][i + 1] * v_inv_cur;
            }
        }
        if ((lane & 14) == 0) {
            if (gra < r_end) {
                const int lq            = gra / G;
                const int q             = tile.q_ids[sub_q0 + lq];
                const int qh            = kv_head * G + (gra - lq * G);
                const std::int64_t prow =
                    static_cast<std::int64_t>(q * a.union_splits + sp) * q_heads + qh;
                a.ws_ml[prow * 2]     = m_a;
                a.ws_ml[prow * 2 + 1] = l_a;
            }
            if (grb < r_end) {
                const int lq            = grb / G;
                const int q             = tile.q_ids[sub_q0 + lq];
                const int qh            = kv_head * G + (grb - lq * G);
                const std::int64_t prow =
                    static_cast<std::int64_t>(q * a.union_splits + sp) * q_heads + qh;
                a.ws_ml[prow * 2]     = m_b;
                a.ws_ml[prow * 2 + 1] = l_b;
            }
        }
    }
}

__launch_bounds__(256) __global__
    void qsa_union_merge_kernel(const __grid_constant__ QsaSparseGqaLaunchArgs a, int Q) {
    const int q       = static_cast<int>(blockIdx.x);
    const int q_heads = a.geom.query_heads;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    if (q >= Q) { return; }

    ninfer::pdl::wait_for_dependencies();

    const bool live = qsa_query_live(a, q);
    const int ns    = a.union_splits;
    for (int qh = warp; qh < q_heads; qh += 8) {
        const std::int64_t roff = static_cast<std::int64_t>(q) * q_heads + qh;
        auto* dst               = static_cast<__nv_bfloat16*>(a.out) + roff * 256;
        if (!live) {
            common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
            continue;
        }
        float ms = -CUDART_INF_F;
        float ls = 0.0F;
        if (lane < ns) {
            const std::int64_t prow = static_cast<std::int64_t>(q * ns + lane) * q_heads + qh;
            ms                      = a.ws_ml[prow * 2];
            ls                      = a.ws_ml[prow * 2 + 1];
        }
        const float mg = common::warp_max<32>(ms);
        const float w  = (lane < ns && ls > 0.0F && isfinite(ms)) ? common::exp2_approx(ms - mg) : 0.0F;
        const float lg    = common::warp_sum<32>(ls * w);
        const float inv_l = lg > 0.0F ? __frcp_rn(lg) : 0.0F;

        float vals[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int s = 0; s < ns; ++s) {
            const float ws = __shfl_sync(0xffffffffU, w, s);
            if (ws != 0.0F) {
                const std::int64_t prow = static_cast<std::int64_t>(q * ns + s) * q_heads + qh;
                const float* sp         = a.ws_acc + prow * 256 + lane * 8;
                const float4 lo         = common::load_vec<float4>(sp);
                const float4 hi         = common::load_vec<float4>(sp + 4);
                vals[0]                 = __fmaf_rn(lo.x, ws, vals[0]);
                vals[1]                 = __fmaf_rn(lo.y, ws, vals[1]);
                vals[2]                 = __fmaf_rn(lo.z, ws, vals[2]);
                vals[3]                 = __fmaf_rn(lo.w, ws, vals[3]);
                vals[4]                 = __fmaf_rn(hi.x, ws, vals[4]);
                vals[5]                 = __fmaf_rn(hi.y, ws, vals[5]);
                vals[6]                 = __fmaf_rn(hi.z, ws, vals[6]);
                vals[7]                 = __fmaf_rn(hi.w, ws, vals[7]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
        if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
        const auto* gptr =
            static_cast<const __nv_bfloat16*>(a.output_gate) + roff * 256 + lane * 8;
        const uint4 graw = common::load_vec<uint4>(gptr);
        const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
        const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
        const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
        const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
        vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
        vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
        vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
        vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
        common::store_vec(dst + lane * 8,
                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                     common::pack_bf16x2(vals[2], vals[3]),
                                     common::pack_bf16x2(vals[4], vals[5]),
                                     common::pack_bf16x2(vals[6], vals[7])));
    }
}

template <int G, common::KvCodecKind Codec>
void launch_qsa_tier1(const QsaSparseGqaLaunchArgs& args, int Q, int dev, cudaStream_t stream) {
    if (args.max_tiles > 0 && args.top_k <= 512) {
        qsa_build_union_tiles_plan_kernel<<<1, 1, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        qsa_dedup_union_tiles_kernel<<<static_cast<unsigned>(args.max_tiles * 2), 128, 0, stream>>>(
            args);
        CUDA_CHECK(cudaGetLastError());

        constexpr int kUnionSmem = (32 * 256 + 32 * 256) * 2 + 1024;
        const int dyn_smem =
            common::prepare_shared<kUnionSmem, qsa_volta_hmma_union_kernel<G, Codec>, true, true>(
                dev);
        const int passes = common::div_up(4 * G, 32);
        const dim3 grid(static_cast<unsigned>(args.max_tiles * 2 * args.union_splits),
                        static_cast<unsigned>(args.geom.kv_heads), 1U);
        for (int p = 0; p < passes; ++p) {
            qsa_volta_hmma_union_kernel<G, Codec><<<grid, 128, dyn_smem, stream>>>(args, p);
            CUDA_CHECK(cudaGetLastError());
        }
        if (args.union_splits > 1) {
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                {dim3(static_cast<unsigned>(Q)), dim3(256), 0, stream}, qsa_union_merge_kernel,
                args, Q));
        }
        return;
    }

    if (Q > common::kQsaWarpPoolLimit) {
        qsa_build_large_decode_plan_kernel<<<1, 256, 0, stream>>>(args, Q);
        CUDA_CHECK(cudaGetLastError());
    }
    common::prepare_shared<0, qsa_volta_hmma_decode_kernel<G, Codec>, true, true>(dev);
    const dim3 grid(static_cast<unsigned>(args.pool_splits),
                    static_cast<unsigned>(args.geom.kv_heads), 1U);
    qsa_volta_hmma_decode_kernel<G, Codec><<<grid, 128, 0, stream>>>(args, Q);
    CUDA_CHECK(cudaGetLastError());
    const dim3 mgrid(static_cast<unsigned>(Q), static_cast<unsigned>(args.geom.query_heads));
    const bool use_split_hybrid = (Q <= 8 && args.pool_splits >= Q * 4);
    if (use_split_hybrid) {
        if (args.hadamard_v) {
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                {mgrid, dim3(256), 0, stream}, qsa_decode_merge_kernel<true, true>, args, Q));
        } else {
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                {mgrid, dim3(256), 0, stream}, qsa_decode_merge_kernel<true, false>, args, Q));
        }
    } else {
        if (args.hadamard_v) {
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                {mgrid, dim3(128), 0, stream}, qsa_decode_merge_kernel<false, true>, args, Q));
        } else {
            CUDA_CHECK(ninfer::pdl::launch_dependent(
                {mgrid, dim3(128), 0, stream}, qsa_decode_merge_kernel<false, false>, args, Q));
        }
    }
}

template <int G>
void dispatch_qsa_codec(const QsaSparseGqaLaunchArgs& args, int Q, int dev, cudaStream_t stream) {
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:
        launch_qsa_tier1<G, common::KvCodecKind::Bf16F16>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Bf16Bf16:
        launch_qsa_tier1<G, common::KvCodecKind::Bf16Bf16>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Int8G64:
        launch_qsa_tier1<G, common::KvCodecKind::Int8G64>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Fp8G128:
        launch_qsa_tier1<G, common::KvCodecKind::Fp8G128>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::Nvfp4G16:
        launch_qsa_tier1<G, common::KvCodecKind::Nvfp4G16>(args, Q, dev, stream);
        return;
    case common::KvCodecKind::K8V4:
        launch_qsa_tier1<G, common::KvCodecKind::K8V4>(args, Q, dev, stream);
        return;
    }
}

} // namespace

void launch_qsa_sparse_gqa(const QsaSparseGqaLaunchArgs& args,
                           const common::ChipHardwareProfile&, int dev, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }

    const int G           = args.geom.group_size();
    const bool tier1_g    = (G == 4 || G == 6 || G == 8 || G == 12);
    const bool use_union  = (args.max_tiles > 0 && args.top_k <= 512);
    const bool use_decode = (args.max_tiles == 0 && args.pool_splits > 0);
    if (tier1_g && (use_union || use_decode)) {
        if (G == 4) dispatch_qsa_codec<4>(args, Q, dev, stream);
        else if (G == 6) dispatch_qsa_codec<6>(args, Q, dev, stream);
        else if (G == 8) dispatch_qsa_codec<8>(args, Q, dev, stream);
        else dispatch_qsa_codec<12>(args, Q, dev, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(Q), static_cast<unsigned>(args.geom.query_heads), 1U);
    qsa_sparse_gqa_general_kernel<<<grid, 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100_attn
