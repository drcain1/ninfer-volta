#pragma once

#include "ninfer/context/types.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/csa2/attention_epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::v100_attn::csa2 {

struct Csa2AttnArgs {
    const __nv_bfloat16* query     = nullptr; // [D, Hq, total_q]
    __nv_bfloat16* out             = nullptr; // [D, Hq, total_q]
    float* lse_out                 = nullptr; // optional [Hq, total_q]
    const float* attn_sink         = nullptr; // optional [Hq]
    const std::int32_t* swa_floor  = nullptr; // optional [num_seqs]

    // Zone 1: Historical SWA ring
    const std::uint8_t* swa_arena   = nullptr;
    const std::int64_t* swa_offsets = nullptr; // [num_seqs]
    std::size_t swa_field_off       = 0;
    std::size_t swa_ring_scale_off  = 0; // Planar Fp8PerTokenFp32 scale offset inside layer ring
    std::int32_t local_swa_slots    = 0;
    std::int32_t swa_slot_bytes     = 0;

    // Zone 2: Current-step temp SWA
    const std::uint8_t* temp_swa = nullptr;
    const float* temp_swa_scales = nullptr; // Planar Fp8PerTokenFp32 [total_q]

    // Compressed KV track (nullable for SWA-only)
    const std::uint8_t* comp_arena     = nullptr;
    const std::int32_t* page_table     = nullptr; // [max_pages, rows]
    const std::int32_t* table_rows     = nullptr; // [num_seqs]
    const std::int32_t* slot_ids       = nullptr; // [top_k, total_q]
    const std::int32_t* slot_counts    = nullptr; // [total_q]
    std::size_t comp_code_off          = 0;
    std::size_t comp_scale_off         = 0;
    std::int32_t comp_code_row_bytes   = 0;
    std::int32_t comp_scale_row_bytes  = 0;
    std::uint32_t slots_per_page       = 16;
    std::uint32_t slots_per_page_shift = 4;
    std::uint32_t max_pages            = 0;
    std::uint32_t swa_blocks           = 0;
    std::int32_t top_k                 = 0;

    // Batch / Ragged metadata
    const std::int32_t* positions  = nullptr; // [total_q]
    const std::int32_t* valid_cols = nullptr; // batched [num_seqs] (nullable)
    const std::int32_t* cu_seqlens = nullptr; // ragged [num_seqs + 1] (nullable)
    std::int32_t num_seqs          = 0;
    std::int32_t tokens_per_seq    = 0; // batched T
    std::int32_t total_q           = 0;

    // Geometry & math options
    std::int32_t query_heads  = 64;
    std::int32_t head_dim     = 512;
    std::int32_t window_size  = 128;
    std::uint32_t cp_rank     = 0;
    std::uint32_t cp_size     = 1;
    std::uint32_t cp_shift    = 0;
    bool cp_pow2              = true;
    std::uint32_t comp_cp_size  = 1;
    std::uint32_t comp_cp_shift = 0;
    bool comp_cp_pow2           = true;
    float scale                 = 0.0F;
    bool bidirectional_temp_kv  = false;
    bool has_compressed         = false;

    // Split-KV partials (used when splits > 1): normalized BF16 O_s + natural-log FP32 lse_s
    __nv_bfloat16* partial_o = nullptr; // [total_q, splits, Hq, D] BF16 normalized
    float* partial_lse       = nullptr; // [total_q, splits, Hq] FP32 natural log (-inf if empty)
    std::int32_t splits      = 1;

    // Optional epilogue inverse_rope (tail rope_dim Interleaved, inverse == true)
    const float* rope_inv_freq = nullptr; // optional Device FP32 [rope_dim / 2]
    float rope_log_theta       = 0.0F;
    float rope_attn_scale      = 1.0F;
    std::int32_t rope_dim      = 0; // 0 => disabled
    std::int32_t rope_offset   = 0; // head_dim - rope_dim
    bool rope_use_host_freq    = false;
    float rope_freq_2pi_hi[kMaxHostInvRopePairs]{};
    float rope_freq_2pi_lo[kMaxHostInvRopePairs]{};

    // Optional DCP=1 fused output ActivationPacket (guaranteed lse_out == nullptr)
    std::uint8_t* pkt_codes      = nullptr;
    void* pkt_scales             = nullptr;
    __nv_bfloat16* pkt_bf16      = nullptr;
    std::int32_t pkt_k           = 0;
    std::int32_t pkt_tokens      = 0;
    std::int32_t pkt_heads_per_tok = 0;
    std::int32_t pkt_groups      = 0;
    std::uint8_t pkt_kind        = kCsa2PktNone;
};

struct QueryDomain {
    bool live                       = false;
    int seq                         = 0;
    int first_col                   = 0;
    const std::uint8_t* before_ring = nullptr;
    int hist_slot0                  = 0;
    int hist_count                  = 0;
    int temp_first                  = 0;
    int temp_count                  = 0;
    int comp_count                  = 0;
    const std::int32_t* comp_slots  = nullptr;
    const std::int32_t* page_row    = nullptr;
};

__device__ __forceinline__ int find_ragged_segment(const std::int32_t* cu, int num_seqs, int m) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= m) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

__device__ __forceinline__ bool is_query_live_fast(const Csa2AttnArgs& a, int q_idx) {
    if (a.cu_seqlens == nullptr && a.valid_cols != nullptr) {
        const int seq = q_idx / a.tokens_per_seq;
        const int col = q_idx - seq * a.tokens_per_seq;
        const int v   = max(0, min(a.tokens_per_seq, a.valid_cols[seq]));
        if (col >= v) { return false; }
    }
    return a.positions[q_idx] >= 0;
}

__device__ __forceinline__ QueryDomain resolve_query_domain(const Csa2AttnArgs& a, int q_idx) {
    QueryDomain d{};
    int seq_len = 0;
    if (a.cu_seqlens != nullptr) {
        if (a.num_seqs == 1) {
            d.seq       = 0;
            d.first_col = 0;
            seq_len     = a.total_q;
        } else {
            d.seq       = find_ragged_segment(a.cu_seqlens, a.num_seqs, q_idx);
            d.first_col = a.cu_seqlens[d.seq];
            seq_len     = a.cu_seqlens[d.seq + 1] - d.first_col;
        }
        if (seq_len <= 0) { return d; }
    } else {
        d.seq       = q_idx / a.tokens_per_seq;
        const int c = q_idx - d.seq * a.tokens_per_seq;
        d.first_col = d.seq * a.tokens_per_seq;
        seq_len     = a.valid_cols != nullptr ? max(0, min(a.tokens_per_seq, a.valid_cols[d.seq]))
                                              : a.tokens_per_seq;
        if (c >= seq_len) { return d; }
    }

    const int qpos = a.positions[q_idx];
    if (qpos < 0) { return d; }
    d.live = true;

    const int before_frontier = a.positions[d.first_col];
    const int swa_floor       = a.swa_floor != nullptr ? a.swa_floor[d.seq] : 0;
    const int win_lo          = a.bidirectional_temp_kv
                                    ? max(swa_floor, max(0, before_frontier - a.window_size))
                                    : max(swa_floor, max(0, qpos - a.window_size + 1));
    const int hist_end        = min(before_frontier, qpos + 1);

    // 1. Historical SWA ring
    const std::int64_t swa_off = a.swa_offsets[d.seq];
    if (swa_off != static_cast<std::int64_t>(context::kInvalidByteOffset) && win_lo < hist_end) {
        d.before_ring = a.swa_arena + static_cast<std::size_t>(swa_off) + a.swa_field_off;
        if (a.cp_size <= 1U) {
            d.hist_count = hist_end - win_lo;
            d.hist_slot0 = static_cast<int>(static_cast<std::uint32_t>(win_lo) %
                                            static_cast<std::uint32_t>(a.local_swa_slots));
        } else {
            const std::uint32_t rem =
                a.cp_pow2 ? (static_cast<std::uint32_t>(win_lo) & (a.cp_size - 1U))
                          : (static_cast<std::uint32_t>(win_lo) % a.cp_size);
            const std::uint32_t delta =
                (a.cp_rank >= rem) ? (a.cp_rank - rem) : (a.cp_rank + a.cp_size - rem);
            const int p_first = win_lo + static_cast<int>(delta);
            if (p_first < hist_end) {
                d.hist_count =
                    (a.cp_pow2 ? ((hist_end - 1 - p_first) >> a.cp_shift)
                               : ((hist_end - 1 - p_first) / static_cast<int>(a.cp_size))) +
                    1;
                const std::uint32_t ridx =
                    a.cp_pow2 ? (static_cast<std::uint32_t>(p_first) >> a.cp_shift)
                              : (static_cast<std::uint32_t>(p_first) / a.cp_size);
                d.hist_slot0 =
                    static_cast<int>(ridx % static_cast<std::uint32_t>(a.local_swa_slots));
            }
        }
    }

    // 2. Current-step temp_swa
    const int t_lo = a.bidirectional_temp_kv ? 0 : max(0, win_lo - before_frontier);
    const int t_hi =
        a.bidirectional_temp_kv ? seq_len : min(seq_len, qpos - before_frontier + 1);
    if (t_lo < t_hi) {
        if (a.cp_size <= 1U) {
            d.temp_first = t_lo;
            d.temp_count = t_hi - t_lo;
        } else {
            const std::uint32_t rem =
                a.cp_pow2 ? (static_cast<std::uint32_t>(before_frontier + t_lo) & (a.cp_size - 1U))
                          : (static_cast<std::uint32_t>(before_frontier + t_lo) % a.cp_size);
            const std::uint32_t delta =
                (a.cp_rank >= rem) ? (a.cp_rank - rem) : (a.cp_rank + a.cp_size - rem);
            const int t_first = t_lo + static_cast<int>(delta);
            if (t_first < t_hi) {
                d.temp_first = t_first;
                d.temp_count =
                    (a.cp_pow2 ? ((t_hi - 1 - t_first) >> a.cp_shift)
                               : ((t_hi - 1 - t_first) / static_cast<int>(a.cp_size))) +
                    1;
            }
        }
    }

    // 3. Selected compressed KV slots (no overlap deduplication with SWA)
    if (a.has_compressed) {
        d.comp_count = max(0, min(a.top_k, a.slot_counts[q_idx]));
        d.comp_slots = a.slot_ids + static_cast<std::int64_t>(q_idx) * a.top_k;
        const int tr = a.table_rows[d.seq];
        d.page_row   = a.page_table + static_cast<std::int64_t>(tr) * a.max_pages;
    }

    return d;
}

__device__ __forceinline__ const std::uint8_t* swa_slot_ptr(const Csa2AttnArgs& a,
                                                            const QueryDomain& dom, int idx) {
    if (idx < dom.hist_count) {
        int lslot = dom.hist_slot0 + idx;
        if (lslot >= a.local_swa_slots) { lslot -= a.local_swa_slots; }
        return dom.before_ring + static_cast<std::size_t>(lslot) * a.swa_slot_bytes;
    }
    const int j   = idx - dom.hist_count;
    const int col = dom.first_col + dom.temp_first + j * static_cast<int>(a.cp_size);
    return a.temp_swa + static_cast<std::size_t>(col) * a.swa_slot_bytes;
}

__device__ __forceinline__ const float* swa_slot_scale_ptr(const Csa2AttnArgs& a,
                                                           const QueryDomain& dom, int idx) {
    if (idx < dom.hist_count) {
        int lslot = dom.hist_slot0 + idx;
        if (lslot >= a.local_swa_slots) { lslot -= a.local_swa_slots; }
        return reinterpret_cast<const float*>(dom.before_ring + a.swa_ring_scale_off) + lslot;
    }
    const int j   = idx - dom.hist_count;
    const int col = dom.first_col + dom.temp_first + j * static_cast<int>(a.cp_size);
    return a.temp_swa_scales + col;
}

struct CompSlotPtrs {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
};

__device__ __forceinline__ CompSlotPtrs comp_slot_ptrs(const Csa2AttnArgs& a,
                                                       const QueryDomain& dom, int idx) {
    const int slot = dom.comp_slots[idx];
    if (slot < 0) { return {}; }
    const std::uint32_t uslot   = static_cast<std::uint32_t>(slot);
    const std::uint32_t gp      = uslot >> a.slots_per_page_shift;
    const std::uint32_t in_page = uslot & (a.slots_per_page - 1U);
    std::uint32_t lp = (a.comp_cp_size > 1U)
                           ? (a.comp_cp_pow2 ? (gp >> a.comp_cp_shift) : (gp / a.comp_cp_size))
                           : gp;
    if (a.swa_blocks > 0U) { lp %= a.swa_blocks; }
    const std::uint32_t raw_off = static_cast<std::uint32_t>(__ldg(dom.page_row + lp));
    const std::uint64_t page_b  = static_cast<std::uint64_t>(raw_off) << 8;
    return {
        a.comp_arena + page_b + a.comp_code_off +
            static_cast<std::size_t>(in_page) * a.comp_code_row_bytes,
        a.comp_scale_row_bytes > 0
            ? (a.comp_arena + page_b + a.comp_scale_off +
               static_cast<std::size_t>(in_page) * a.comp_scale_row_bytes)
            : nullptr,
    };
}

__device__ __forceinline__ void finalize_row_with_sink(float m_log2, float sum_exp, bool has_sink,
                                                       float sink_val, float& out_scale,
                                                       float& out_lse) {
    const bool has_kv = (sum_exp > 0.0F && isfinite(m_log2));
    if (!has_kv && !has_sink) {
        out_scale = 0.0F;
        out_lse   = kNegInf;
        return;
    }
    if (!has_sink) {
        out_scale = __frcp_rn(sum_exp);
        out_lse   = m_log2 * kLn2 + logf(sum_exp);
        return;
    }
    if (!has_kv) {
        out_scale = 0.0F;
        out_lse   = sink_val;
        return;
    }
    const float kv_nat  = m_log2 * kLn2;
    const float new_max = fmaxf(kv_nat, sink_val);
    const float w_kv    = expf(kv_nat - new_max);
    const float w_sink  = expf(sink_val - new_max);
    const float denom   = fmaf(sum_exp, w_kv, w_sink);
    out_scale           = w_kv / denom;
    out_lse             = new_max + logf(denom);
}

// ============================================================================
// Warp-level KV row stagers into XOR-swizzled FP16 SMEM s_kv[32 x 512]
// Every row satisfies: true_KV[kr, d] = s_kv[kr, swiz(d)] * s_kv_inv[kr]
// ============================================================================
__device__ __forceinline__ void store_swiz_16_f16(__half* row_dst, int sw, int col16,
                                                  const unsigned (&hv)[8]) {
    const int d0    = col16 * 16;
    const int blk   = (d0 >> 6) << 6;
    const int sub0  = (((d0 >> 3) & 7) ^ sw) << 3;
    const int sub1  = ((((d0 + 8) >> 3) & 7) ^ sw) << 3;
    *reinterpret_cast<uint4*>(row_dst + blk + sub0) = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    *reinterpret_cast<uint4*>(row_dst + blk + sub1) = make_uint4(hv[4], hv[5], hv[6], hv[7]);
}

__device__ __forceinline__ void scale_half2_vec8(unsigned (&hv)[8], int eff_delta) {
    if (eff_delta >= -14 && eff_delta <= 15) {
        const __half sh = __ushort_as_half(static_cast<unsigned short>((15 + eff_delta) << 10));
        const __half2 s2 = __halves2half2(sh, sh);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&hv[i]), s2);
            hv[i]           = *reinterpret_cast<const unsigned*>(&v);
        }
    } else if (eff_delta >= -24) {
        const float sf = __uint_as_float(static_cast<unsigned>(127 + eff_delta) << 23);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hv[i]));
            hv[i]          = common::pack_f16x2(f.x * sf, f.y * sf);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { hv[i] = 0U; }
    }
}

template <context::KvQuantFormat Quant>
__device__ __forceinline__ float stage_swa_row_warp(const std::uint8_t* slot, float planar_scale,
                                                    __half* row_dst, int sw, int lane) {
    constexpr int D = 512;
    if constexpr (Quant == context::KvQuantFormat::None) {
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(slot);
        float vals[16];
        float amax = 0.0F;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float x = __bfloat162float(__ldg(src + c * 32 + lane));
            vals[c]       = x;
            amax          = fmaxf(amax, fabsf(x));
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int d     = c * 32 + lane;
            const int dst_d = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
            row_dst[dst_d]  = __float2half_rn(vals[c] * ps.scale);
        }
        return ps.inv;
    } else if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
        const uint4 raw = common::load_ldg<uint4>(slot + lane * 16);
        unsigned hv[8];
        fp8_u32_to_half2_u32(raw.x, hv[0], hv[1]);
        fp8_u32_to_half2_u32(raw.y, hv[2], hv[3]);
        fp8_u32_to_half2_u32(raw.z, hv[4], hv[5]);
        fp8_u32_to_half2_u32(raw.w, hv[6], hv[7]);
        scale_half2_vec8(hv, 8); // restore exact E4M3FN value in [-448, 448] as FP16
        store_swiz_16_f16(row_dst, sw, lane, hv);
        return planar_scale;
    } else if constexpr (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
        const std::uint8_t my_sc = (lane < 16) ? slot[D + lane] : 0U;
        const int smx            = warp_reduce_max_s32(static_cast<int>(my_sc));
        const int scg            = static_cast<int>(slot[D + (lane >> 1)]);
        const uint4 raw          = common::load_ldg<uint4>(slot + lane * 16);
        unsigned hv[8];
        fp8_u32_to_half2_u32(raw.x, hv[0], hv[1]);
        fp8_u32_to_half2_u32(raw.y, hv[2], hv[3]);
        fp8_u32_to_half2_u32(raw.z, hv[4], hv[5]);
        fp8_u32_to_half2_u32(raw.w, hv[6], hv[7]);
        scale_half2_vec8(hv, scg - smx + 8);
        store_swiz_16_f16(row_dst, sw, lane, hv);
        return common::ue8m0_to_float(static_cast<std::uint8_t>(smx));
    } else { // Fp8Group128Ue8m0
        const int sc0 = static_cast<int>(slot[D + 0]);
        const int sc1 = static_cast<int>(slot[D + 1]);
        const int sc2 = static_cast<int>(slot[D + 2]);
        const int sc3 = static_cast<int>(slot[D + 3]);
        const int smx = max(max(sc0, sc1), max(sc2, sc3));
        const int scg          = static_cast<int>(slot[D + (lane >> 3)]);
        // Fp8Group128 SWA slots are 516B (4B-aligned, not always 16B-aligned!)
        const auto* src4 = reinterpret_cast<const std::uint32_t*>(slot + lane * 16);
        unsigned hv[8];
        fp8_u32_to_half2_u32(__ldg(src4 + 0), hv[0], hv[1]);
        fp8_u32_to_half2_u32(__ldg(src4 + 1), hv[2], hv[3]);
        fp8_u32_to_half2_u32(__ldg(src4 + 2), hv[4], hv[5]);
        fp8_u32_to_half2_u32(__ldg(src4 + 3), hv[6], hv[7]);
        scale_half2_vec8(hv, scg - smx + 8);
        store_swiz_16_f16(row_dst, sw, lane, hv);
        return common::ue8m0_to_float(static_cast<std::uint8_t>(smx));
    }
}

template <context::KvQuantFormat Quant>
__device__ __forceinline__ float stage_comp_row_warp(const CompSlotPtrs& p, __half* row_dst, int sw,
                                                     int lane) {
    if constexpr (Quant == context::KvQuantFormat::None) {
        return stage_swa_row_warp<context::KvQuantFormat::None>(p.codes, 1.0F, row_dst, sw, lane);
    } else if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
        const float sc = *reinterpret_cast<const float*>(p.scales);
        return stage_swa_row_warp<context::KvQuantFormat::Fp8PerTokenFp32>(p.codes, sc, row_dst, sw,
                                                                           lane);
    } else if constexpr (Quant == context::KvQuantFormat::Fp8Group128Ue8m0) {
        const int sc0 = static_cast<int>(p.scales[0]);
        const int sc1 = static_cast<int>(p.scales[1]);
        const int sc2 = static_cast<int>(p.scales[2]);
        const int sc3 = static_cast<int>(p.scales[3]);
        const int smx = max(max(sc0, sc1), max(sc2, sc3));
        const int scg          = static_cast<int>(p.scales[lane >> 3]);
        const uint4 raw        = common::load_ldg<uint4>(p.codes + lane * 16);
        unsigned hv[8];
        fp8_u32_to_half2_u32(raw.x, hv[0], hv[1]);
        fp8_u32_to_half2_u32(raw.y, hv[2], hv[3]);
        fp8_u32_to_half2_u32(raw.z, hv[4], hv[5]);
        fp8_u32_to_half2_u32(raw.w, hv[6], hv[7]);
        scale_half2_vec8(hv, scg - smx + 8);
        store_swiz_16_f16(row_dst, sw, lane, hv);
        return common::ue8m0_to_float(static_cast<std::uint8_t>(smx));
    } else { // Nvfp4Group16Ue4m3
        // 32 lanes = 32 groups of 16 E2M1 elements (8 bytes codes + 1 byte E4M3 scale per lane!)
        const float sg  = common::decode_e4m3(p.scales[lane]);
        const float smx = common::warp_max<32>(fabsf(sg));
        const float rel = (smx > 0.0F) ? (sg / smx) : 0.0F;
        const uint2 raw = common::load_ldg<uint2>(p.codes + lane * 8);
        unsigned hv[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 f0 = v100::decode_e2m1_byte_f32x2(
                static_cast<std::uint8_t>((raw.x >> (b * 8)) & 0xffU));
            const float2 f1 = v100::decode_e2m1_byte_f32x2(
                static_cast<std::uint8_t>((raw.y >> (b * 8)) & 0xffU));
            hv[b]     = common::pack_f16x2(f0.x * rel, f0.y * rel);
            hv[b + 4] = common::pack_f16x2(f1.x * rel, f1.y * rel);
        }
        store_swiz_16_f16(row_dst, sw, lane, hv);
        return (smx > 0.0F) ? smx : 1.0F;
    }
}

// ============================================================================
// Native Volta HMMA.884 CSA2 D=512 Attention Kernel (Single-Read K == V!)
//   - HeadsPerCta in {16, 32} (Warps in {2, 4}, Threads in {64, 128})
//   - Total SMEM: 66 KiB (HeadsPerCta=32) or 50 KiB (HeadsPerCta=16) <= 96 KiB V100 cap
//   - 128 acc regs/thread -> STACK:0 LOCAL:0!
// ============================================================================
template <int HeadsPerCta>
constexpr int csa2_volta_d512_smem_bytes() noexcept {
    return (HeadsPerCta * 512 + 32 * 512) * 2 + 2048;
}

template <context::KvQuantFormat SwaQ, context::KvQuantFormat CompQ, int HeadsPerCta>
__global__ __launch_bounds__(HeadsPerCta * 4, 1) void csa2_attention_volta_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    constexpr int D       = 512;
    constexpr int Warps   = HeadsPerCta / 8;
    constexpr int Threads = Warps * 32;
    constexpr int KeySub  = 32;
    constexpr int RowB    = D * 2; // 1024 B

    const int head_ctas = a.query_heads / HeadsPerCta;
    const int q_idx     = static_cast<int>(blockIdx.x) / head_ctas;
    const int h_cta     = static_cast<int>(blockIdx.x) - q_idx * head_ctas;
    const int head_base = h_cta * HeadsPerCta;
    const int split     = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    const QueryDomain dom = resolve_query_domain(a, q_idx);
    if (!dom.live) {
        write_empty_row_d512<HeadsPerCta, Threads>(a, q_idx, head_base, split, false, tid);
        return;
    }

    const int swa_total  = dom.hist_count + dom.temp_count;
    const int comp_total = dom.comp_count;
    const int total_kv   = swa_total + comp_total;
    if (total_kv <= 0) {
        write_empty_row_d512<HeadsPerCta, Threads>(a, q_idx, head_base, split, true, tid);
        return;
    }

    const int n_tiles  = (total_kv + KeySub - 1) / KeySub;
    const int kv_begin = ((n_tiles * split) / a.splits) * KeySub;
    const int kv_end   = min(total_kv, ((n_tiles * (split + 1)) / a.splits) * KeySub);
    if (kv_begin >= kv_end) {
        if (a.splits > 1) {
            if (tid < HeadsPerCta) {
                const int h = head_base + tid;
                a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads +
                              h] = kNegInf;
            }
        } else {
            write_empty_row_d512<HeadsPerCta, Threads>(a, q_idx, head_base, split, true, tid);
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* s_q         = reinterpret_cast<__half*>(smem_raw);
    __half* s_kv        = s_q + HeadsPerCta * D;
    float* s_q_inv      = reinterpret_cast<float*>(s_kv + KeySub * D);
    float* s_kv_inv     = s_q_inv + 32;
    float* s_kv_amax    = s_kv_inv + 32;
    float* s_pkt_hmax   = s_kv_amax + 8;
    float2* s_rope_cs   = reinterpret_cast<float2*>(s_pkt_hmax + 32);
    std::uint8_t* s_kv_valid = reinterpret_cast<std::uint8_t*>(s_rope_cs + 64);

    const std::uint32_t qs_base  = smem_u32(s_q);
    const std::uint32_t kvs_base = smem_u32(s_kv);

    // Stage warp's 8 query heads into XOR-swizzled FP16 SMEM with exact Pow2Scale
    for (int i = 0; i < 8; ++i) {
        const int r   = warp * 8 + i;
        const int qh  = head_base + r;
        const auto* qp = a.query + (static_cast<std::int64_t>(q_idx) * a.query_heads + qh) * D;
        float qv[16];
        float amax = 0.0F;
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const float x = __bfloat162float(__ldg(qp + c * 32 + lane));
            qv[c]         = x;
            amax          = fmaxf(amax, fabsf(x));
        }
        amax               = common::warp_max<32>(amax);
        const Pow2Scale ps = make_pow2_scale(amax);
        if (lane == 0) { s_q_inv[r] = ps.inv; }
        const int sw = (r & 3) | ((r >> 1) & 4);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int d     = c * 32 + lane;
            const int dst_d = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
            s_q[r * D + dst_d] = __float2half_rn(qv[c] * ps.scale);
        }
    }
    if (a.splits == 1 && a.rope_dim > 0) {
        populate_inv_rope_smem(a, q_idx, s_rope_cs, tid, Threads);
    }
    __syncthreads();

    const int qp       = (lane >> 2) & 3;
    const int h_half   = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h_half;
    const int lane_row = (lane & 1) + 4 * h_half;
    const int base_r   = warp * 8 + lane_row;

    const int q_local              = warp * 8 + a_row;
    const std::uint32_t qr0_base   = qs_base + static_cast<std::uint32_t>(q_local * RowB);
    const std::uint32_t q_swiz_xor = static_cast<std::uint32_t>((q_local & 3) | ((q_local >> 1) & 4)) * 16U;
    const int k_local              = qp * 8 + a_row;
    const std::uint32_t k0_base    = kvs_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;

    const float scale_l2  = a.scale * kLog2E;
    const float q_scale_a = scale_l2 * s_q_inv[base_r];
    const float q_scale_b = scale_l2 * s_q_inv[base_r + 2];

    float m_a = kNegInf, m_b = kNegInf;
    float l_a = 0.0F, l_b = 0.0F;
    float acc[16][8];
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[n][i] = 0.0F; }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    for (int k0 = kv_begin; k0 < kv_end; k0 += KeySub) {
        const int vcnt = min(KeySub, kv_end - k0);
        float warp_max_inv = 0.0F;

        for (int kr = warp; kr < KeySub; kr += Warps) {
            const int sw    = (kr & 3) | ((kr >> 1) & 4);
            __half* row_dst = s_kv + kr * D;
            if (kr >= vcnt) {
                if (lane == 0) {
                    s_kv_valid[kr] = 0U;
                    s_kv_inv[kr]   = 0.0F;
                }
                const unsigned zeros[8]{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
                store_swiz_16_f16(row_dst, sw, lane, zeros);
                continue;
            }
            const int k_idx = k0 + kr;
            if (k_idx < swa_total) {
                const std::uint8_t* slot = swa_slot_ptr(a, dom, k_idx);
                const float planar_sc =
                    (SwaQ == context::KvQuantFormat::Fp8PerTokenFp32)
                        ? *swa_slot_scale_ptr(a, dom, k_idx)
                        : 1.0F;
                const float row_inv = stage_swa_row_warp<SwaQ>(slot, planar_sc, row_dst, sw, lane);
                if (lane == 0) {
                    s_kv_valid[kr] = 1U;
                    s_kv_inv[kr]   = row_inv;
                }
                warp_max_inv = fmaxf(warp_max_inv, fabsf(row_inv));
            } else {
                const CompSlotPtrs p = comp_slot_ptrs(a, dom, k_idx - swa_total);
                if (p.codes == nullptr) {
                    if (lane == 0) {
                        s_kv_valid[kr] = 0U;
                        s_kv_inv[kr]   = 0.0F;
                    }
                    const unsigned zeros[8]{0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
                    store_swiz_16_f16(row_dst, sw, lane, zeros);
                } else {
                    const float row_inv = stage_comp_row_warp<CompQ>(p, row_dst, sw, lane);
                    if (lane == 0) {
                        s_kv_valid[kr] = 1U;
                        s_kv_inv[kr]   = row_inv;
                    }
                    warp_max_inv = fmaxf(warp_max_inv, fabsf(row_inv));
                }
            }
        }
        if (lane == 0) { s_kv_amax[warp] = warp_max_inv; }
        __syncthreads();

        float tile_max_inv = s_kv_amax[0];
#pragma unroll
        for (int w = 1; w < Warps; ++w) { tile_max_inv = fmaxf(tile_max_inv, s_kv_amax[w]); }

        float v_rescale_acc = 1.0F;
        if (tile_max_inv > 0.0F) {
            if (!v_scaled_init) {
                v_inv_cur     = tile_max_inv;
                v_scale_cur   = 1.0F / v_inv_cur;
                v_scaled_init = true;
            } else if (tile_max_inv > v_inv_cur) {
                v_rescale_acc = v_inv_cur / tile_max_inv;
                v_inv_cur     = tile_max_inv;
                v_scale_cur   = 1.0F / v_inv_cur;
            }
        }

        // S = Q * K^T via HMMA.884 row.col
        float s[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll 4
        for (int chunk = 0; chunk < 64; ++chunk) {
            const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
            const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
            const std::uint32_t q_off = blk + (sub ^ q_swiz_xor);
            const std::uint32_t k_off = blk + (sub ^ k_swiz_xor);
            const uint4 q0            = lds128(qr0_base + q_off);
            const uint4 k0v           = lds128(k0_base + k_off);
            hmma_row_col(s, q0.x, q0.y, k0v.x, k0v.y);
            hmma_row_col(s, q0.z, q0.w, k0v.z, k0v.w);
        }

        const int col0                = qp * 8 + (lane & 2);
        const float kv_inv_col[4]     = {s_kv_inv[col0], s_kv_inv[col0 + 1], s_kv_inv[col0 + 4],
                                         s_kv_inv[col0 + 5]};
        const std::uint8_t val_col[4] = {s_kv_valid[col0], s_kv_valid[col0 + 1],
                                         s_kv_valid[col0 + 4], s_kv_valid[col0 + 5]};

        float bm_a = kNegInf, bm_b = kNegInf;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ci     = ((i & 4) >> 1) | (i & 1);
            const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            const bool upper = (i & 2) != 0;
            const float sc   = (upper ? q_scale_b : q_scale_a) * kv_inv_col[ci];
            s[i]             = (kcol < vcnt && val_col[ci] != 0U) ? (s[i] * sc) : kNegInf;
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

        unsigned p_reg[4];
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
            const int ci0    = (g & 2);
            const float r0   = kv_inv_col[ci0] * v_scale_cur;
            const float r1   = kv_inv_col[ci0 + 1] * v_scale_cur;
            const __half2 h2 = __floats2half2_rn(p0 * r0, p1 * r1);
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
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[n][i] *= (i & 2) ? acc_sb : acc_sa; }
        }

        // O += P_scaled * V directly from SAME s_kv SMEM via HMMA.884 row.row!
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

            const int r                = 4 * step + t;
            const int sw_r             = (r & 3) | ((r >> 1) & 4);
            const std::uint32_t radr   = kvs_base + static_cast<std::uint32_t>(r * RowB) +
                                         static_cast<std::uint32_t>(h_half * 8);
            const std::uint32_t sub_ev = static_cast<std::uint32_t>(qp ^ sw_r) * 16U;
            const std::uint32_t sub_od = static_cast<std::uint32_t>((qp | 4) ^ sw_r) * 16U;

#pragma unroll
            for (int n2 = 0; n2 < 16; n2 += 2) {
                const std::uint32_t blk_off = static_cast<std::uint32_t>(n2 >> 1) * 128U;
                const uint2 va              = lds64(radr + blk_off + sub_ev);
                hmma_row_row(acc[n2], p0x, p0y, va.x, va.y);
                const uint2 vb = lds64(radr + blk_off + sub_od);
                hmma_row_row(acc[n2 + 1], p0x, p0y, vb.x, vb.y);
            }
        }
        __syncthreads();
    }

    const int qh_a = head_base + base_r;
    const int qh_b = qh_a + 2;
    float out_scale_a = 0.0F, out_scale_b = 0.0F;
    float row_lse_a = kNegInf, row_lse_b = kNegInf;
    if (a.splits == 1) {
        const bool has_sink = (a.attn_sink != nullptr);
        finalize_row_with_sink(m_a, l_a, has_sink, has_sink ? a.attn_sink[qh_a] : 0.0F,
                               out_scale_a, row_lse_a);
        finalize_row_with_sink(m_b, l_b, has_sink, has_sink ? a.attn_sink[qh_b] : 0.0F,
                               out_scale_b, row_lse_b);
        out_scale_a *= v_inv_cur;
        out_scale_b *= v_inv_cur;
    } else {
        out_scale_a = (l_a > 0.0F && isfinite(m_a)) ? (v_inv_cur * __frcp_rn(l_a)) : 0.0F;
        out_scale_b = (l_b > 0.0F && isfinite(m_b)) ? (v_inv_cur * __frcp_rn(l_b)) : 0.0F;
        row_lse_a   = (l_a > 0.0F && isfinite(m_a)) ? (m_a * kLn2 + logf(l_a)) : kNegInf;
        row_lse_b   = (l_b > 0.0F && isfinite(m_b)) ? (m_b * kLn2 + logf(l_b)) : kNegInf;
    }

    emit_volta_epilogue_d512<HeadsPerCta>(a, acc, out_scale_a, out_scale_b, row_lse_a, row_lse_b,
                                          s_rope_cs, s_pkt_hmax, q_idx, head_base, split, warp,
                                          lane);
}

// ============================================================================
// Split-KV Merge Kernels for D = 512 (100% sm_70 clean, zero PDL / sm_90+ PTX)
// ============================================================================
template <int WarpsPerCta>
__global__ __launch_bounds__(32 * WarpsPerCta, 2) void csa2_split_merge_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    const int warp            = static_cast<int>(threadIdx.x >> 5);
    const int lane            = static_cast<int>(threadIdx.x & 31U);
    const std::int64_t row_id = static_cast<std::int64_t>(blockIdx.x) * WarpsPerCta + warp;
    const std::int64_t total_rows =
        static_cast<std::int64_t>(a.total_q) * static_cast<std::int64_t>(a.query_heads);
    if (row_id >= total_rows) { return; }

    const int q_idx      = static_cast<int>(row_id / a.query_heads);
    const int h          = static_cast<int>(row_id - static_cast<std::int64_t>(q_idx) * a.query_heads);
    const bool has_sink  = (a.attn_sink != nullptr) && is_query_live_fast(a, q_idx);
    const float sink_val = has_sink ? a.attn_sink[h] : kNegInf;

    const bool in_range = (lane < a.splits);
    const std::int64_t lse_base =
        static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h;
    const float lse_s =
        in_range ? a.partial_lse[lse_base + static_cast<std::int64_t>(lane) * a.query_heads]
                 : kNegInf;
    const float max_kv = common::warp_max<32>(lse_s);
    const float m_all  = fmaxf(max_kv, sink_val);

    float w = 0.0F;
    if (in_range && isfinite(lse_s) && isfinite(m_all)) { w = expf(lse_s - m_all); }
    const unsigned amask = __ballot_sync(0xffffffffU, w > 0.0F);
    float denom          = common::warp_sum<32>(w);
    if (has_sink && isfinite(m_all)) { denom += expf(sink_val - m_all); }

    const float inv = (isfinite(m_all) && denom > 0.0F) ? __frcp_rn(denom) : 0.0F;
    if (a.lse_out != nullptr && lane == 0) {
        a.lse_out[row_id] = (isfinite(m_all) && denom > 0.0F) ? (m_all + logf(denom)) : kNegInf;
    }

    float a0[8]{};
    float a1[8]{};
    const int d0 = lane * 8;
    const int d1 = 256 + lane * 8;

    auto accum_bf16x8 = [&](const uint4& raw, float ws, float (&dst)[8]) {
        const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
        dst[0]          = fmaf(ws, p0.x, dst[0]);
        dst[1]          = fmaf(ws, p0.y, dst[1]);
        dst[2]          = fmaf(ws, p1.x, dst[2]);
        dst[3]          = fmaf(ws, p1.y, dst[3]);
        dst[4]          = fmaf(ws, p2.x, dst[4]);
        dst[5]          = fmaf(ws, p2.y, dst[5]);
        dst[6]          = fmaf(ws, p3.x, dst[6]);
        dst[7]          = fmaf(ws, p3.y, dst[7]);
    };

    if (amask != 0U) {
        const std::int64_t o_row_base =
            (static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h) * 512LL;
        const std::int64_t split_stride = static_cast<std::int64_t>(a.query_heads) * 512LL;
        unsigned bits                   = amask;
        while (bits != 0U) {
            const int s0 = __ffs(bits) - 1;
            bits &= bits - 1U;
            const float ws0 = __shfl_sync(0xffffffffU, w, s0);
            const auto* p0 =
                a.partial_o + o_row_base + static_cast<std::int64_t>(s0) * split_stride;
            const uint4 v0a = common::load_vec<uint4>(p0 + d0);
            const uint4 v0b = common::load_vec<uint4>(p0 + d1);
            accum_bf16x8(v0a, ws0, a0);
            accum_bf16x8(v0b, ws0, a1);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a0[i] *= inv;
        a1[i] *= inv;
    }
    if (a.rope_dim > 0 && inv != 0.0F) {
        const int qpos = a.positions[q_idx];
        if (d0 >= a.rope_offset) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 cs = compute_inv_rope_cs(a, qpos, (d0 + 2 * p - a.rope_offset) >> 1);
                apply_inv_rope_pair(a0[2 * p], a0[2 * p + 1], cs);
            }
        }
        if (d1 >= a.rope_offset) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 cs = compute_inv_rope_cs(a, qpos, (d1 + 2 * p - a.rope_offset) >> 1);
                apply_inv_rope_pair(a1[2 * p], a1[2 * p + 1], cs);
            }
        }
    }

    if (a.out != nullptr || a.pkt_bf16 != nullptr) {
        const uint4 p0 = make_uint4(common::pack_bf16x2(a0[0], a0[1]),
                                    common::pack_bf16x2(a0[2], a0[3]),
                                    common::pack_bf16x2(a0[4], a0[5]),
                                    common::pack_bf16x2(a0[6], a0[7]));
        const uint4 p1 = make_uint4(common::pack_bf16x2(a1[0], a1[1]),
                                    common::pack_bf16x2(a1[2], a1[3]),
                                    common::pack_bf16x2(a1[4], a1[5]),
                                    common::pack_bf16x2(a1[6], a1[7]));
        if (a.out != nullptr) {
            store_u128_streaming(a.out + row_id * 512 + d0, p0);
            store_u128_streaming(a.out + row_id * 512 + d1, p1);
        }
        if (a.pkt_bf16 != nullptr) {
            store_u128_streaming(a.pkt_bf16 + row_id * 512 + d0, p0);
            store_u128_streaming(a.pkt_bf16 + row_id * 512 + d1, p1);
        }
    }

    if (a.pkt_kind == kCsa2PktNone) { return; }

    if (a.pkt_kind == kCsa2PktMxfp8) {
        auto* sc_out   = static_cast<std::uint8_t*>(a.pkt_scales);
        auto emit_half = [&](const float (&v)[8], int d_off) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
            amax          = common::warp_max<4>(amax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            if ((lane & 3) == 0) { sc_out[row_id * 16 + (d_off >> 5)] = sc.scale; }
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], sc.inverse_scale);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], sc.inverse_scale);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], sc.inverse_scale);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], sc.inverse_scale);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit_half(a0, d0);
        emit_half(a1, d1);
    } else if (a.pkt_kind == kCsa2PktFp8Block) {
        auto* sc_out      = static_cast<float*>(a.pkt_scales);
        const int pkt_tok = q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
        const int h_in    = h % a.pkt_heads_per_tok;
        auto emit_half    = [&](const float (&v)[8], int d_off) {
            float amax = 0.0F;
#pragma unroll
            for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
            amax              = common::warp_max<16>(amax);
            const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
            const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
            if ((lane & 15) == 0) {
                const int kb = h_in * 4 + (d_off >> 7);
                sc_out[static_cast<std::int64_t>(kb) * a.pkt_tokens + pkt_tok] = scale;
            }
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit_half(a0, d0);
        emit_half(a1, d1);
    } else if (a.pkt_kind == kCsa2PktFp8Row) {
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fmaxf(fabsf(a0[i]), fabsf(a1[i]))); }
        amax              = common::warp_max<32>(amax);
        const float scale = (amax > 0.0F) ? fmaxf(amax / 448.0F, 1.0e-30F) : 0.0F;
        const float inv_s = (scale > 0.0F) ? (1.0F / scale) : 0.0F;
        if (lane == 0) { static_cast<float*>(a.pkt_scales)[row_id] = scale; }
        auto emit_row = [&](const float (&v)[8], int d_off) {
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit_row(a0, d0);
        emit_row(a1, d1);
    }
}

template <int WarpsPerCta>
__global__ __launch_bounds__(32 * WarpsPerCta, 2) void csa2_split_merge_fp8_row_d512_kernel(
    const __grid_constant__ Csa2AttnArgs a) {
    __shared__ float s_warp_max[WarpsPerCta];
    __shared__ float s_row_scale;
    __shared__ float2 s_rope_cs[64];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int pkt_tok = static_cast<int>(blockIdx.x);
    if (pkt_tok >= a.pkt_tokens) { return; }

    const int q_idx     = pkt_tok / a.pkt_groups;
    const int g         = pkt_tok - q_idx * a.pkt_groups;
    const int h_base    = g * a.pkt_heads_per_tok;
    const int d0        = lane * 8;
    const int d1        = 256 + lane * 8;
    const bool q_live   = is_query_live_fast(a, q_idx);
    const bool has_sink = (a.attn_sink != nullptr) && q_live;

    if (a.rope_dim > 0 && q_live && (a.rope_dim >> 1) <= 64) {
        populate_inv_rope_smem(a, q_idx, s_rope_cs, tid, 32 * WarpsPerCta);
        __syncthreads();
    }

    auto merge_one_head = [&](int h, float (&o0)[8], float (&o1)[8]) {
        const float sink_val = has_sink ? a.attn_sink[h] : kNegInf;
        const bool in_range  = (lane < a.splits);
        const std::int64_t lse_base =
            static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h;
        const float lse_s =
            in_range ? a.partial_lse[lse_base + static_cast<std::int64_t>(lane) * a.query_heads]
                     : kNegInf;
        const float max_kv = common::warp_max<32>(lse_s);
        const float m_all  = fmaxf(max_kv, sink_val);
        float w            = 0.0F;
        if (in_range && isfinite(lse_s) && isfinite(m_all)) { w = expf(lse_s - m_all); }
        const unsigned amask = __ballot_sync(0xffffffffU, w > 0.0F);
        float denom          = common::warp_sum<32>(w);
        if (has_sink && isfinite(m_all)) { denom += expf(sink_val - m_all); }
        const float inv = (isfinite(m_all) && denom > 0.0F) ? __frcp_rn(denom) : 0.0F;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] = 0.0F;
            o1[i] = 0.0F;
        }
        if (amask != 0U) {
            const std::int64_t o_row_base =
                (static_cast<std::int64_t>(q_idx) * a.splits * a.query_heads + h) * 512LL;
            const std::int64_t split_stride = static_cast<std::int64_t>(a.query_heads) * 512LL;
            auto acc8 = [&](const uint4& raw, float ws, float (&dst)[8]) {
                const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                dst[0] = fmaf(ws, f0.x, dst[0]);
                dst[1] = fmaf(ws, f0.y, dst[1]);
                dst[2] = fmaf(ws, f1.x, dst[2]);
                dst[3] = fmaf(ws, f1.y, dst[3]);
                dst[4] = fmaf(ws, f2.x, dst[4]);
                dst[5] = fmaf(ws, f2.y, dst[5]);
                dst[6] = fmaf(ws, f3.x, dst[6]);
                dst[7] = fmaf(ws, f3.y, dst[7]);
            };
            unsigned bits = amask;
            while (bits != 0U) {
                const int s0 = __ffs(bits) - 1;
                bits &= bits - 1U;
                const float ws0 = __shfl_sync(0xffffffffU, w, s0);
                const auto* p0 =
                    a.partial_o + o_row_base + static_cast<std::int64_t>(s0) * split_stride;
                const uint4 v0a = common::load_vec<uint4>(p0 + d0);
                const uint4 v0b = common::load_vec<uint4>(p0 + d1);
                acc8(v0a, ws0, o0);
                acc8(v0b, ws0, o1);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o0[i] *= inv;
            o1[i] *= inv;
        }
        if (a.rope_dim > 0 && inv != 0.0F) {
            const bool cached = ((a.rope_dim >> 1) <= 64);
            const int qpos    = cached ? 0 : a.positions[q_idx];
            if (d0 >= a.rope_offset) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pair  = (d0 + 2 * p - a.rope_offset) >> 1;
                    const float2 cs = cached ? s_rope_cs[pair] : compute_inv_rope_cs(a, qpos, pair);
                    apply_inv_rope_pair(o0[2 * p], o0[2 * p + 1], cs);
                }
            }
            if (d1 >= a.rope_offset) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int pair  = (d1 + 2 * p - a.rope_offset) >> 1;
                    const float2 cs = cached ? s_rope_cs[pair] : compute_inv_rope_cs(a, qpos, pair);
                    apply_inv_rope_pair(o1[2 * p], o1[2 * p + 1], cs);
                }
            }
        }
    };

    if (a.pkt_heads_per_tok == WarpsPerCta) {
        const int h = h_base + warp;
        float o0[8], o1[8];
        merge_one_head(h, o0, o1);
        const std::int64_t row_id = static_cast<std::int64_t>(q_idx) * a.query_heads + h;
        if (a.out != nullptr || a.pkt_bf16 != nullptr) {
            const uint4 p0 = make_uint4(common::pack_bf16x2(o0[0], o0[1]),
                                        common::pack_bf16x2(o0[2], o0[3]),
                                        common::pack_bf16x2(o0[4], o0[5]),
                                        common::pack_bf16x2(o0[6], o0[7]));
            const uint4 p1 = make_uint4(common::pack_bf16x2(o1[0], o1[1]),
                                        common::pack_bf16x2(o1[2], o1[3]),
                                        common::pack_bf16x2(o1[4], o1[5]),
                                        common::pack_bf16x2(o1[6], o1[7]));
            if (a.out != nullptr) {
                store_u128_streaming(a.out + row_id * 512 + d0, p0);
                store_u128_streaming(a.out + row_id * 512 + d1, p1);
            }
            if (a.pkt_bf16 != nullptr) {
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d0, p0);
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d1, p1);
            }
        }
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fmaxf(fabsf(o0[i]), fabsf(o1[i]))); }
        amax = common::warp_max<32>(amax);
        if (lane == 0) { s_warp_max[warp] = amax; }
        __syncthreads();
        if (tid == 0) {
            float m = s_warp_max[0];
#pragma unroll
            for (int w = 1; w < WarpsPerCta; ++w) { m = fmaxf(m, s_warp_max[w]); }
            const float scale                          = (m > 0.0F) ? fmaxf(m / 448.0F, 1.0e-30F) : 0.0F;
            s_row_scale                                = scale;
            static_cast<float*>(a.pkt_scales)[pkt_tok] = scale;
        }
        __syncthreads();
        const float inv_s = (s_row_scale > 0.0F) ? (1.0F / s_row_scale) : 0.0F;
        auto emit8 = [&](const float (&v)[8], int d_off) {
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit8(o0, d0);
        emit8(o1, d1);
        return;
    }

    float wmax = 0.0F;
    for (int hh = warp; hh < a.pkt_heads_per_tok; hh += WarpsPerCta) {
        float o0[8], o1[8];
        merge_one_head(h_base + hh, o0, o1);
        const std::int64_t row_id = static_cast<std::int64_t>(q_idx) * a.query_heads + h_base + hh;
        if (a.out != nullptr || a.pkt_bf16 != nullptr) {
            const uint4 p0 = make_uint4(common::pack_bf16x2(o0[0], o0[1]),
                                        common::pack_bf16x2(o0[2], o0[3]),
                                        common::pack_bf16x2(o0[4], o0[5]),
                                        common::pack_bf16x2(o0[6], o0[7]));
            const uint4 p1 = make_uint4(common::pack_bf16x2(o1[0], o1[1]),
                                        common::pack_bf16x2(o1[2], o1[3]),
                                        common::pack_bf16x2(o1[4], o1[5]),
                                        common::pack_bf16x2(o1[6], o1[7]));
            if (a.out != nullptr) {
                store_u128_streaming(a.out + row_id * 512 + d0, p0);
                store_u128_streaming(a.out + row_id * 512 + d1, p1);
            }
            if (a.pkt_bf16 != nullptr) {
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d0, p0);
                store_u128_streaming(a.pkt_bf16 + row_id * 512 + d1, p1);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { wmax = fmaxf(wmax, fmaxf(fabsf(o0[i]), fabsf(o1[i]))); }
    }
    wmax = common::warp_max<32>(wmax);
    if (lane == 0) { s_warp_max[warp] = wmax; }
    __syncthreads();
    if (tid == 0) {
        float m = s_warp_max[0];
#pragma unroll
        for (int w = 1; w < WarpsPerCta; ++w) { m = fmaxf(m, s_warp_max[w]); }
        const float scale                          = (m > 0.0F) ? fmaxf(m / 448.0F, 1.0e-30F) : 0.0F;
        s_row_scale                                = scale;
        static_cast<float*>(a.pkt_scales)[pkt_tok] = scale;
    }
    __syncthreads();
    const float inv_s = (s_row_scale > 0.0F) ? (1.0F / s_row_scale) : 0.0F;
    for (int hh = warp; hh < a.pkt_heads_per_tok; hh += WarpsPerCta) {
        float o0[8], o1[8];
        merge_one_head(h_base + hh, o0, o1);
        const std::int64_t row_id = static_cast<std::int64_t>(q_idx) * a.query_heads + h_base + hh;
        auto emit8 = [&](const float (&v)[8], int d_off) {
            const std::uint32_t c0 = common::fp8_quant_code2(v[0], v[1], inv_s);
            const std::uint32_t c1 = common::fp8_quant_code2(v[2], v[3], inv_s);
            const std::uint32_t c2 = common::fp8_quant_code2(v[4], v[5], inv_s);
            const std::uint32_t c3 = common::fp8_quant_code2(v[6], v[7], inv_s);
            store_u64_streaming(a.pkt_codes + row_id * 512 + d_off,
                                make_uint2(c0 | (c1 << 16), c2 | (c3 << 16)));
        };
        emit8(o0, d0);
        emit8(o1, d1);
    }
}

} // namespace ninfer::ops::v100_attn::csa2
