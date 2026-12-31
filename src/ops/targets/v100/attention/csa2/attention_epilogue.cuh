#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::v100_attn::csa2 {

inline constexpr int kMaxHostInvRopePairs = 64; // Covers rope_dim <= 128 (DeepSeek-V4.1 uses 64)
inline constexpr float kInvRopeTwoPiF     = 6.2831853071795864769F;
inline constexpr double kInvRopeInvTwoPiD = 0.15915494309189533577;
inline constexpr float kInvRopeInvTwoPiHi = 0.15915493667125701904F;
inline constexpr float kInvRopeInvTwoPiLo = 6.420638316725852e-9F;

inline constexpr std::uint8_t kCsa2PktNone     = 0U;
inline constexpr std::uint8_t kCsa2PktFp8Row   = 1U;
inline constexpr std::uint8_t kCsa2PktMxfp8    = 2U;
inline constexpr std::uint8_t kCsa2PktFp8Block = 3U;

// Cody-Waite FP32 double-word phase reduction exact up to |pos| = 16M (ZERO FP64 instructions).
// Always computes conjugate (inverse == true) rotation:
//   x0' = x0 * cos - x1 * (-sin) = x0 * cos + x1 * sin  (with cs.y = -sin * attn_scale)
//   x1' = x1 * cos + x0 * (-sin) = x1 * cos - x0 * sin
template <class ArgsT>
__device__ __forceinline__ float2 compute_inv_rope_cs(const ArgsT& a, int pos, int pair) {
    const float fp = static_cast<float>(pos);
    float reduced  = 0.0F;
    if (a.rope_use_host_freq && pair < kMaxHostInvRopePairs) {
        const float hi   = a.rope_freq_2pi_hi[pair];
        const float lo   = a.rope_freq_2pi_lo[pair];
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kInvRopeTwoPiF;
    } else if (a.rope_inv_freq != nullptr) {
        const float freq = a.rope_inv_freq[pair];
        const float hi   = freq * kInvRopeInvTwoPiHi;
        const float lo   = fmaf(freq, kInvRopeInvTwoPiLo, fmaf(freq, kInvRopeInvTwoPiHi, -hi));
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kInvRopeTwoPiF;
    } else {
        const double freq =
            exp(-static_cast<double>(a.rope_log_theta) *
                (2.0 * static_cast<double>(pair) / static_cast<double>(a.rope_dim)));
        const double ang = static_cast<double>(pos) * freq;
        reduced = static_cast<float>(ang - rint(ang * kInvRopeInvTwoPiD) * 6.2831853071795864769);
    }
    float s = 0.0F, c = 1.0F;
    __sincosf(reduced, &s, &c);
    return make_float2(c * a.rope_attn_scale, -s * a.rope_attn_scale);
}

template <class ArgsT>
__device__ __forceinline__ void populate_inv_rope_smem(const ArgsT& a, int q_idx,
                                                       float2* rope_cs_smem, int tid, int threads) {
    if (a.rope_dim <= 0) { return; }
    const int half_r = a.rope_dim >> 1;
    const int qpos   = a.positions[q_idx];
    for (int pair = tid; pair < half_r; pair += threads) {
        rope_cs_smem[pair] = compute_inv_rope_cs(a, qpos, pair);
    }
}

__device__ __forceinline__ void apply_inv_rope_pair(float& x0, float& x1, float2 cs) {
    const float r0 = fmaf(x0, cs.x, -x1 * cs.y);
    const float r1 = fmaf(x1, cs.x, x0 * cs.y);
    x0             = r0;
    x1             = r1;
}

__device__ __forceinline__ void store_u32_streaming(void* dst, unsigned v) {
    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ void store_u64_streaming(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void store_u128_streaming(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "r"(v.x), "r"(v.y),
                 "r"(v.z), "r"(v.w)
                 : "memory");
}

template <int HeadsPerCta, int Threads, class ArgsT>
__device__ __forceinline__ void write_empty_row_d512(const ArgsT& a, int q_idx, int head_base,
                                                     int split, bool is_live, int tid) {
    if (a.splits == 1) {
        const bool has_sink = is_live && (a.attn_sink != nullptr);
        if (a.out != nullptr) {
            for (int i = tid; i < HeadsPerCta * 64; i += Threads) {
                const int h = i >> 6;
                const int d = (i & 63) << 3;
                common::store_vec(
                    a.out +
                        (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
        }
        if (a.pkt_bf16 != nullptr) {
            for (int i = tid; i < HeadsPerCta * 64; i += Threads) {
                const int h = i >> 6;
                const int d = (i & 63) << 3;
                common::store_vec(
                    a.pkt_bf16 +
                        (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
        }
        if (a.pkt_kind != kCsa2PktNone) {
            for (int i = tid; i < HeadsPerCta * 32; i += Threads) {
                const int h = i >> 5;
                const int d = (i & 31) << 4;
                common::store_vec(
                    a.pkt_codes +
                        (static_cast<std::int64_t>(q_idx) * a.query_heads + head_base + h) * 512 + d,
                    make_uint4(0U, 0U, 0U, 0U));
            }
            if (a.pkt_kind == kCsa2PktFp8Row && a.pkt_heads_per_tok <= HeadsPerCta) {
                if (tid < HeadsPerCta) {
                    const int h = head_base + tid;
                    if ((h % a.pkt_heads_per_tok) == 0) {
                        const std::int64_t pkt_tok =
                            static_cast<std::int64_t>(q_idx) * a.pkt_groups +
                            (h / a.pkt_heads_per_tok);
                        static_cast<float*>(a.pkt_scales)[pkt_tok] = 0.0F;
                    }
                }
            } else if (a.pkt_kind == kCsa2PktMxfp8) {
                for (int i = tid; i < HeadsPerCta * 16; i += Threads) {
                    const int h = head_base + (i >> 4);
                    const int g = i & 15;
                    static_cast<std::uint8_t*>(a.pkt_scales)
                        [(static_cast<std::int64_t>(q_idx) * a.query_heads + h) * 16 + g] = 127U;
                }
            } else if (a.pkt_kind == kCsa2PktFp8Block) {
                for (int i = tid; i < HeadsPerCta * 4; i += Threads) {
                    const int h       = head_base + (i >> 2);
                    const int b4      = i & 3;
                    const int pkt_tok = q_idx * a.pkt_groups + (h / a.pkt_heads_per_tok);
                    const int kb      = (h % a.pkt_heads_per_tok) * 4 + b4;
                    static_cast<float*>(a.pkt_scales)[static_cast<std::int64_t>(kb) * a.pkt_tokens +
                                                      pkt_tok] = 0.0F;
                }
            }
        }
        if (a.lse_out != nullptr && tid < HeadsPerCta) {
            const int h = head_base + tid;
            a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + h] =
                has_sink ? a.attn_sink[h] : kNegInf;
        }
    } else if (tid < HeadsPerCta) {
        const int h = head_base + tid;
        a.partial_lse[(static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads + h] =
            kNegInf;
    }
}

// ============================================================================
// Native Volta HMMA.884 Epilogue for D = 512 (acc[16][8] quadpair register layout):
//   acc[n][i], acc[n][i + 1] hold adjacent even-odd dims (d, d+1) at:
//     d = 32 * n + 8 * qp + (i & 4) + (lane & 2), for n in [0..15], i in {0, 2, 4, 6}
//   - Zero SMEM transpose!
//   - In-register tail inverse RoPE!
//   - Coalesced 8B BF16 & 4B FP8 stores via 1-shuffle (lane ^ 2) pair-combine!
//   - Fused Mxfp8, Fp8Block, and Fp8Row (when pkt_heads_per_tok <= HeadsPerCta)!
// ============================================================================
template <int HeadsPerCta, class ArgsT>
__device__ __forceinline__ void emit_volta_epilogue_d512(
    const ArgsT& a, float (&acc)[16][8], float inv_a, float inv_b, float lse_a, float lse_b,
    const float2* rope_cs, float* s_hmax, int q_idx, int head_base, int split, int warp, int lane) {
    const int qp       = (lane >> 2) & 3;
    const int h_half   = lane >> 4;
    const int lane_row = (lane & 1) + 4 * h_half;
    const int local_a  = warp * 8 + lane_row;
    const int local_b  = local_a + 2;
    const int qh_a     = head_base + local_a;
    const int qh_b     = head_base + local_b;

    if (a.splits > 1) {
        const std::int64_t row_a =
            (static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads + qh_a;
        const std::int64_t row_b =
            (static_cast<std::int64_t>(q_idx) * a.splits + split) * a.query_heads + qh_b;
        if ((lane & 14) == 0) {
            a.partial_lse[row_a] = lse_a;
            a.partial_lse[row_b] = lse_b;
        }
        if (inv_a != 0.0F || inv_b != 0.0F) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper    = (i & 2) != 0;
                    const float inv     = upper ? inv_b : inv_a;
                    const unsigned p0   = common::pack_bf16x2(acc[n][i] * inv, acc[n][i + 1] * inv);
                    const unsigned p1   = __shfl_xor_sync(0xffffffffU, p0, 2);
                    if ((lane & 2) == 0) {
                        const int d = 32 * n + 8 * qp + (i & 4);
                        store_u64_streaming(a.partial_o + (upper ? row_b : row_a) * 512 + d,
                                            make_uint2(p0, p1));
                    }
                }
            }
        }
        return;
    }

    // 1. Write LSE if requested
    if (a.lse_out != nullptr && (lane & 14) == 0) {
        a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + qh_a] = lse_a;
        a.lse_out[static_cast<std::int64_t>(q_idx) * a.query_heads + qh_b] = lse_b;
    }

    // 2. Apply output scale + optional in-register tail inverse RoPE in-place on `acc`
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const bool upper = (i & 2) != 0;
            const float inv  = upper ? inv_b : inv_a;
            float x0         = acc[n][i] * inv;
            float x1         = acc[n][i + 1] * inv;
            const int d      = 32 * n + 8 * qp + (i & 4) + (lane & 2);
            if (a.rope_dim > 0 && d >= a.rope_offset) {
                apply_inv_rope_pair(x0, x1, rope_cs[(d - a.rope_offset) >> 1]);
            }
            acc[n][i]     = x0;
            acc[n][i + 1] = x1;
        }
    }

    const std::int64_t row_a = static_cast<std::int64_t>(q_idx) * a.query_heads + qh_a;
    const std::int64_t row_b = static_cast<std::int64_t>(q_idx) * a.query_heads + qh_b;

    // 3. Emit BF16 output(s) when requested
    if (a.out != nullptr || a.pkt_bf16 != nullptr) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper  = (i & 2) != 0;
                const unsigned p0 = common::pack_bf16x2(acc[n][i], acc[n][i + 1]);
                const unsigned p1 = __shfl_xor_sync(0xffffffffU, p0, 2);
                if ((lane & 2) == 0) {
                    const int d              = 32 * n + 8 * qp + (i & 4);
                    const std::int64_t rbase = (upper ? row_b : row_a) * 512 + d;
                    if (a.out != nullptr) { store_u64_streaming(a.out + rbase, make_uint2(p0, p1)); }
                    if (a.pkt_bf16 != nullptr) {
                        store_u64_streaming(a.pkt_bf16 + rbase, make_uint2(p0, p1));
                    }
                }
            }
        }
    }

    if (a.pkt_kind == kCsa2PktNone) { return; }

    // 4. Optional fused quantized ActivationPacket directly from Volta HMMA registers!
    if (a.pkt_kind == kCsa2PktMxfp8) {
        auto* sc_out = static_cast<std::uint8_t*>(a.pkt_scales);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            float amax_a = fmaxf(fmaxf(fabsf(acc[n][0]), fabsf(acc[n][1])),
                                 fmaxf(fabsf(acc[n][4]), fabsf(acc[n][5])));
            float amax_b = fmaxf(fmaxf(fabsf(acc[n][2]), fabsf(acc[n][3])),
                                 fmaxf(fabsf(acc[n][6]), fabsf(acc[n][7])));
            amax_a       = qp_row_max3(amax_a);
            amax_b       = qp_row_max3(amax_b);
            const auto sc_a = common::fp8_ue8m0_scale(amax_a);
            const auto sc_b = common::fp8_ue8m0_scale(amax_b);
            if ((lane & 14) == 0) {
                sc_out[row_a * 16 + n] = sc_a.scale;
                sc_out[row_b * 16 + n] = sc_b.scale;
            }
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper       = (i & 2) != 0;
                const float inv_s      = upper ? sc_b.inverse_scale : sc_a.inverse_scale;
                const std::uint32_t c0 = common::fp8_quant_code2(acc[n][i], acc[n][i + 1], inv_s);
                const std::uint32_t c1 = __shfl_xor_sync(0xffffffffU, c0, 2);
                if ((lane & 2) == 0) {
                    const int d = 32 * n + 8 * qp + (i & 4);
                    store_u32_streaming(a.pkt_codes + (upper ? row_b : row_a) * 512 + d,
                                        c0 | (c1 << 16));
                }
            }
        }
        return;
    }

    if (a.pkt_kind == kCsa2PktFp8Block) {
        auto* sc_out       = static_cast<float*>(a.pkt_scales);
        const int pkt_ta   = q_idx * a.pkt_groups + (qh_a / a.pkt_heads_per_tok);
        const int pkt_tb   = q_idx * a.pkt_groups + (qh_b / a.pkt_heads_per_tok);
        const int h_in_a   = qh_a % a.pkt_heads_per_tok;
        const int h_in_b   = qh_b % a.pkt_heads_per_tok;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            float amax_a = 0.0F;
            float amax_b = 0.0F;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int n = blk * 4 + k;
                amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(acc[n][0]), fabsf(acc[n][1])),
                                             fmaxf(fabsf(acc[n][4]), fabsf(acc[n][5]))));
                amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(acc[n][2]), fabsf(acc[n][3])),
                                             fmaxf(fabsf(acc[n][6]), fabsf(acc[n][7]))));
            }
            amax_a              = qp_row_max3(amax_a);
            amax_b              = qp_row_max3(amax_b);
            const float scale_a = (amax_a > 0.0F) ? fmaxf(amax_a / 448.0F, 1.0e-30F) : 0.0F;
            const float scale_b = (amax_b > 0.0F) ? fmaxf(amax_b / 448.0F, 1.0e-30F) : 0.0F;
            const float inv_sa  = (scale_a > 0.0F) ? (1.0F / scale_a) : 0.0F;
            const float inv_sb  = (scale_b > 0.0F) ? (1.0F / scale_b) : 0.0F;
            if ((lane & 14) == 0) {
                const int kb_a = h_in_a * 4 + blk;
                const int kb_b = h_in_b * 4 + blk;
                sc_out[static_cast<std::int64_t>(kb_a) * a.pkt_tokens + pkt_ta] = scale_a;
                sc_out[static_cast<std::int64_t>(kb_b) * a.pkt_tokens + pkt_tb] = scale_b;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int n = blk * 4 + k;
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper = (i & 2) != 0;
                    const float inv_s = upper ? inv_sb : inv_sa;
                    const std::uint32_t c0 =
                        common::fp8_quant_code2(acc[n][i], acc[n][i + 1], inv_s);
                    const std::uint32_t c1 = __shfl_xor_sync(0xffffffffU, c0, 2);
                    if ((lane & 2) == 0) {
                        const int d = 32 * n + 8 * qp + (i & 4);
                        store_u32_streaming(a.pkt_codes + (upper ? row_b : row_a) * 512 + d,
                                            c0 | (c1 << 16));
                    }
                }
            }
        }
        return;
    }

    if (a.pkt_kind == kCsa2PktFp8Row && a.pkt_heads_per_tok <= HeadsPerCta) {
        auto* sc_out = static_cast<float*>(a.pkt_scales);
        float amax_a = 0.0F;
        float amax_b = 0.0F;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            amax_a = fmaxf(amax_a, fmaxf(fmaxf(fabsf(acc[n][0]), fabsf(acc[n][1])),
                                         fmaxf(fabsf(acc[n][4]), fabsf(acc[n][5]))));
            amax_b = fmaxf(amax_b, fmaxf(fmaxf(fabsf(acc[n][2]), fabsf(acc[n][3])),
                                         fmaxf(fabsf(acc[n][6]), fabsf(acc[n][7]))));
        }
        amax_a = qp_row_max3(amax_a);
        amax_b = qp_row_max3(amax_b);
        if ((lane & 14) == 0) {
            s_hmax[local_a] = amax_a;
            s_hmax[local_b] = amax_b;
        }
        __syncthreads();

        const int pkt_base_a = (local_a / a.pkt_heads_per_tok) * a.pkt_heads_per_tok;
        const int pkt_base_b = (local_b / a.pkt_heads_per_tok) * a.pkt_heads_per_tok;
        float gmax_a         = 0.0F;
        float gmax_b         = 0.0F;
        for (int hh = 0; hh < a.pkt_heads_per_tok; ++hh) {
            gmax_a = fmaxf(gmax_a, s_hmax[pkt_base_a + hh]);
            gmax_b = fmaxf(gmax_b, s_hmax[pkt_base_b + hh]);
        }
        const float scale_a = (gmax_a > 0.0F) ? fmaxf(gmax_a / 448.0F, 1.0e-30F) : 0.0F;
        const float scale_b = (gmax_b > 0.0F) ? fmaxf(gmax_b / 448.0F, 1.0e-30F) : 0.0F;
        const float inv_sa  = (scale_a > 0.0F) ? (1.0F / scale_a) : 0.0F;
        const float inv_sb  = (scale_b > 0.0F) ? (1.0F / scale_b) : 0.0F;
        if ((lane & 14) == 0) {
            if (local_a == pkt_base_a) {
                sc_out[static_cast<std::int64_t>(q_idx) * a.pkt_groups +
                       (qh_a / a.pkt_heads_per_tok)] = scale_a;
            }
            if (local_b == pkt_base_b) {
                sc_out[static_cast<std::int64_t>(q_idx) * a.pkt_groups +
                       (qh_b / a.pkt_heads_per_tok)] = scale_b;
            }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const float inv_s = upper ? inv_sb : inv_sa;
                const std::uint32_t c0 =
                    common::fp8_quant_code2(acc[n][i], acc[n][i + 1], inv_s);
                const std::uint32_t c1 = __shfl_xor_sync(0xffffffffU, c0, 2);
                if ((lane & 2) == 0) {
                    const int d = 32 * n + 8 * qp + (i & 4);
                    store_u32_streaming(a.pkt_codes + (upper ? row_b : row_a) * 512 + d,
                                        c0 | (c1 << 16));
                }
            }
        }
    }
}

} // namespace ninfer::ops::v100_attn::csa2
