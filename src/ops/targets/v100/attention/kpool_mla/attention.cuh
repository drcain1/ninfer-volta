#pragma once

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/attention/core/softmax.cuh"
#include "targets/v100/attention/core/volta_mma.cuh"
#include "targets/v100/attention/kpool_mla/arguments.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::v100_attn::kpool {

// ============================================================================
// Native Volta HMMA.884 KPool-MLA Sparse Latent Attention (D = 512, Hq = 64)
//   - 2 CTAs per (query, split): head_group 0 (heads 0..31) & head_group 1 (heads 32..63)
//   - 4 warps/CTA (128 threads), 8 heads/warp (SingleM -> 128 acc regs -> STACK:0 LOCAL:0!)
//   - Single-read latent C (K == V) in 64.5 KiB SMEM (s_q[32*512] + s_c[32*512]):
//     * S = Q * C^T via HMMA.884 row.col (lds128)
//     * O += P_scaled * C via HMMA.884 row.row (lds64 directly from SAME s_c, zero reload!)
//   - Exact Pow2Scale on Q and C (BF16 & FP8 G128 UE8M0) + CP tail ownership + Split-KV!
// ============================================================================
constexpr int kMlaVoltaSmemBytes = (32 * 512 + 32 * 512) * 2 + 1024; // 65.5 KiB <= 96 KiB

template <bool Fp8Latent, bool Cp>
__launch_bounds__(128, 1) __global__
    void mla_volta_hmma_attention_kernel(const __grid_constant__ Arguments a) {
    constexpr int D      = 512;
    constexpr int Warps  = 4;
    constexpr int KeySub = 32;
    constexpr int RowB   = D * 2; // 1024 B

    const int local      = static_cast<int>(blockIdx.x) >> 1;
    const int head_group = static_cast<int>(blockIdx.x) & 1; // 0: heads 0..31, 1: heads 32..63
    const int split      = static_cast<int>(blockIdx.y);
    const int head_base  = head_group * 32;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;

    const auto work = a.work<Cp>(local);
    if (!work.size) {
        if (a.lse != nullptr && split == 0 && tid < 32) {
            a.lse[(a.begin + local) * 64 + head_base + tid] = kNegInf;
        }
        return;
    }

    const int tiles  = (work.size + KeySub - 1) / KeySub;
    const int splits = a.split_count(work, tiles);
    if (split >= splits) { return; }
    const int start = (split * tiles / splits) * KeySub;
    const int stop  = min(work.size, ((split + 1) * tiles / splits) * KeySub);

    const auto* table =
        a.tables +
        static_cast<std::int64_t>(a.batch.rows[segment(a.batch, static_cast<int>(a.begin) + local)]) *
            a.table_stride;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* s_q     = reinterpret_cast<__half*>(smem_raw);
    __half* s_c     = s_q + 32 * D;
    float* s_q_inv  = reinterpret_cast<float*>(s_c + KeySub * D);
    float* s_c_inv  = s_q_inv + 32;
    float* s_c_amax = s_c_inv + KeySub;

    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t cs_base = smem_u32(s_c);

    // Stage warp's 8 mapped query heads into XOR-swizzled FP16 SMEM with exact per-head Pow2Scale.
    for (int i = 0; i < 8; ++i) {
        const int r   = warp * 8 + i;
        const int qh  = head_base + r;
        const auto* qp = a.mapped + (static_cast<std::int64_t>(local) * 64 + qh) * D;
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
    __syncthreads();

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int base_r   = warp * 8 + lane_row;

    const int q_local              = warp * 8 + a_row;
    const std::uint32_t qr0_base   = qs_base + static_cast<std::uint32_t>(q_local * RowB);
    const std::uint32_t q_swiz_xor = static_cast<std::uint32_t>((q_local & 3) | ((q_local >> 1) & 4)) * 16U;
    const int k_local              = qp * 8 + a_row;
    const std::uint32_t k0_base    = cs_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;

    const float scale_l2  = a.scale * kLog2E;
    const float q_scale_a = scale_l2 * s_q_inv[base_r];
    const float q_scale_b = scale_l2 * s_q_inv[base_r + 2];

    float m_a = -CUDART_INF_F, m_b = -CUDART_INF_F;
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

    const int page_mask = (1 << a.shift) - 1;

    for (int k0 = start; k0 < stop; k0 += KeySub) {
        const int vcnt = min(KeySub, stop - k0);

        // Stage 32 latent rows C[32 x 512] ONCE into XOR-swizzled FP16 SMEM s_c
        // (serves BOTH S = Q*C^T and O += P*C with ZERO second global read!)
        float warp_max_c_inv = 0.0F;
        for (int kr = warp; kr < KeySub; kr += Warps) {
            const int sw = (kr & 3) | ((kr >> 1) & 4);
            if (kr >= vcnt) {
                if (lane == 0) { s_c_inv[kr] = 0.0F; }
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const int d        = c * 32 + lane;
                    const int dst_d    = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
                    s_c[kr * D + dst_d] = __ushort_as_half(0);
                }
                continue;
            }
            const int tok         = a.token(work, k0 + kr);
            const std::uint64_t p = a.page_byte_offset<Cp>(table, tok);
            const int slot        = tok & page_mask;

            if constexpr (Fp8Latent) {
                const std::uint8_t* codes = a.latent_fp8 + p + static_cast<std::size_t>(slot) * D;
                const std::uint8_t* scs   = a.latent_scales + p + static_cast<std::size_t>(slot) * 4;
                const int sc0             = static_cast<int>(scs[0]);
                const int sc1             = static_cast<int>(scs[1]);
                const int sc2             = static_cast<int>(scs[2]);
                const int sc3             = static_cast<int>(scs[3]);
                const std::uint8_t smx =
                    static_cast<std::uint8_t>(max(max(sc0, sc1), max(sc2, sc3)));
                const float row_inv       = common::ue8m0_to_float(smx);
                if (lane == 0) { s_c_inv[kr] = row_inv; }
                warp_max_c_inv = fmaxf(warp_max_c_inv, row_inv);

                // 32 lanes each decode 16 FP8 bytes (32 * 16 = 512 dims!) -> exact FP16 scaled by 2^(sc_g - smx)
                const int col16        = lane;
                const std::uint8_t scg = scs[col16 >> 3];
                const int eff_delta    = static_cast<int>(scg) - static_cast<int>(smx) + 8;
                const uint4 raw        = common::load_ldg<uint4>(codes + col16 * 16);
                unsigned hv[8];
                fp8_u32_to_half2_u32(raw.x, hv[0], hv[1]);
                fp8_u32_to_half2_u32(raw.y, hv[2], hv[3]);
                fp8_u32_to_half2_u32(raw.z, hv[4], hv[5]);
                fp8_u32_to_half2_u32(raw.w, hv[6], hv[7]);
                const __half f =
                    (eff_delta >= -24)
                        ? __float2half_rn(
                              __uint_as_float(static_cast<unsigned>(eff_delta + 127) << 23))
                        : __ushort_as_half(0);
                const __half2 f2 = __halves2half2(f, f);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half2 p2 = __hmul2(*reinterpret_cast<const __half2*>(&hv[j]), f2);
                    hv[j]            = *reinterpret_cast<const unsigned*>(&p2);
                }
                const int blk   = col16 >> 2;
                const int sub_a = (col16 & 3) * 2;
                const int sub_b = sub_a + 1;
                common::store_vec(s_c + kr * D + (blk << 6) + ((sub_a ^ sw) << 3),
                                  make_uint4(hv[0], hv[1], hv[2], hv[3]));
                common::store_vec(s_c + kr * D + (blk << 6) + ((sub_b ^ sw) << 3),
                                  make_uint4(hv[4], hv[5], hv[6], hv[7]));
            } else {
                const __nv_bfloat16* crow =
                    reinterpret_cast<const __nv_bfloat16*>(
                        reinterpret_cast<const std::uint8_t*>(a.latent) + p) +
                    static_cast<std::size_t>(slot) * D;
                float cv[16];
                float amax = 0.0F;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float x = __bfloat162float(__ldg(crow + c * 32 + lane));
                    cv[c]         = x;
                    amax          = fmaxf(amax, fabsf(x));
                }
                amax               = common::warp_max<32>(amax);
                const Pow2Scale ps = make_pow2_scale(amax);
                if (lane == 0) { s_c_inv[kr] = ps.inv; }
                warp_max_c_inv = fmaxf(warp_max_c_inv, ps.inv);
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const int d        = c * 32 + lane;
                    const int dst_d    = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
                    s_c[kr * D + dst_d] = __float2half_rn(cv[c] * ps.scale);
                }
            }
        }
        if (lane == 0) { s_c_amax[warp] = warp_max_c_inv; }
        __syncthreads();

        // Update global V scale so c_inv[r] * v_scale_cur <= 1.0F ALWAYS (prevents P*c_inv FP16 overflow!)
        const float tile_max_inv =
            fmaxf(fmaxf(s_c_amax[0], s_c_amax[1]), fmaxf(s_c_amax[2], s_c_amax[3]));
        float v_rescale_acc = 1.0F;
        if (tile_max_inv > 0.0F) {
            const bool need_init = (!v_scaled_init) && (tile_max_inv > 1.0F || tile_max_inv < 1.0e-2F);
            const bool need_grow = (tile_max_inv * v_scale_cur > 1.0F);
            v_scaled_init        = true;
            if (need_init || need_grow) {
                // Choose power-of-two v_scale_cur = 2^s such that tile_max_inv * 2^s <= 1.0F
                const unsigned u = __float_as_uint(tile_max_inv);
                const int exp    = static_cast<int>(u >> 23) - 127;
                const int sh     = min(120, max(-120, -(exp + 1)));
                const float ns   = __uint_as_float(static_cast<unsigned>(sh + 127) << 23);
                const float ni   = __uint_as_float(static_cast<unsigned>(127 - sh) << 23);
                v_rescale_acc    = ns * v_inv_cur;
                v_scale_cur      = ns;
                v_inv_cur        = ni;
            }
        }

        // S = Q * C^T via HMMA.884 row.col (64 chunks of 8 dims = 512 dims)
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

        const int col0           = qp * 8 + (lane & 2);
        const float c_inv_col[4] = {s_c_inv[col0], s_c_inv[col0 + 1], s_c_inv[col0 + 4],
                                    s_c_inv[col0 + 5]};

        // Online softmax + fold (c_inv_col[ci] * v_scale_cur <= 1.0F) directly into FP16 P!
        float bm_a = -CUDART_INF_F, bm_b = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ci     = ((i & 4) >> 1) | (i & 1);
            const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            const bool upper = (i & 2) != 0;
            const float sc   = (upper ? q_scale_b : q_scale_a) * c_inv_col[ci];
            s[i]             = (kcol < vcnt) ? (s[i] * sc) : -CUDART_INF_F;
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
            const float r0   = c_inv_col[ci0] * v_scale_cur;
            const float r1   = c_inv_col[ci0 + 1] * v_scale_cur;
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

        // O += P_scaled * C via HMMA.884 row.row directly from SAME s_c SMEM!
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

            const int r              = 4 * step + t;
            const int sw_r           = (r & 3) | ((r >> 1) & 4);
            const std::uint32_t radr = cs_base + static_cast<std::uint32_t>(r * RowB) +
                                       static_cast<std::uint32_t>(h * 8);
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

    // Epilogue: write normalized BF16 to a.mapped (splits==1) or FP32 partials (splits>1)
    const int qh_a = head_base + base_r;
    const int qh_b = qh_a + 2;
    if (splits == 1) {
        const float inv_a = l_a > 0.0F ? (v_inv_cur / l_a) : 0.0F;
        const float inv_b = l_b > 0.0F ? (v_inv_cur / l_b) : 0.0F;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const int qh     = upper ? qh_b : qh_a;
                const float inv  = upper ? inv_b : inv_a;
                const int d      = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                common::store_vec(
                    a.mapped + (static_cast<std::int64_t>(local) * 64 + qh) * D + d,
                    common::pack_bf16x2(acc[n][i] * inv, acc[n][i + 1] * inv));
            }
        }
        if (a.lse != nullptr && (lane & 14) == 0) {
            a.lse[(a.begin + local) * 64 + qh_a] = natural_lse_from_log2(m_a, l_a);
            a.lse[(a.begin + local) * 64 + qh_b] = natural_lse_from_log2(m_b, l_b);
        }
    } else {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const bool upper = (i & 2) != 0;
                const int qh     = upper ? qh_b : qh_a;
                const int d      = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                float* dst = a.numerator +
                             static_cast<std::int64_t>(a.partial(local, split, qh)) * D + d;
                dst[0] = acc[n][i] * v_inv_cur;
                dst[1] = acc[n][i + 1] * v_inv_cur;
            }
        }
        if ((lane & 14) == 0) {
            const int ia     = a.partial(local, split, qh_a);
            const int ib     = a.partial(local, split, qh_b);
            a.maximum[ia]    = m_a;
            a.denominator[ia] = l_a;
            a.maximum[ib]    = m_b;
            a.denominator[ib] = l_b;
        }
    }
}

template <bool Cp = false>
__launch_bounds__(128) __global__ void mla_merge_kernel(const __grid_constant__ Arguments a) {
    if (a.splits == 1) { return; }
    const int local = static_cast<int>(blockIdx.x) / 64;
    const int head  = static_cast<int>(blockIdx.x) % 64;
    const int tid   = static_cast<int>(threadIdx.x);
    const auto work = a.work<Cp>(local);
    if (!work.size) { return; }
    const int splits = a.split_count(work);
    if (splits <= 1) { return; }

    const auto load = [&](int split) {
        return *reinterpret_cast<const float4*>(
            a.numerator + static_cast<std::int64_t>(a.partial(local, split, head)) * 512 + tid * 4);
    };
    const float4 first = load(0), second = load(1);
    __shared__ float weights[32], denominator;
    if (tid < 32) {
        float maximum = tid < splits ? a.maximum[a.partial(local, tid, head)] : -CUDART_INF_F;
        maximum       = common::warp_max(maximum);
        float sum     = 0.0F;
        if (tid < splits) {
            const int i  = a.partial(local, tid, head);
            const float ms = a.maximum[i];
            const float ds = a.denominator[i];
            weights[tid]   = (ds > 0.0F && isfinite(ms)) ? common::exp2_approx(ms - maximum) : 0.0F;
            sum            = weights[tid] * ds;
        }
        sum = common::warp_sum(sum);
        if (tid == 0) {
            denominator = sum;
            if (a.lse != nullptr) {
                a.lse[(a.begin + local) * 64 + head] = natural_lse_from_log2(maximum, sum);
            }
        }
    }
    __syncthreads();
    float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
    const auto add = [&](float4 v, float w) {
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
    };
    add(first, weights[0]);
    add(second, weights[1]);
#pragma unroll 4
    for (int s = 2; s < splits; ++s) { add(load(s), weights[s]); }
    const float inv = denominator > 0.0F ? __frcp_rn(denominator) : 0.0F;
    common::store_vec(a.mapped + (static_cast<std::int64_t>(local) * 64 + head) * 512 + tid * 4,
                      make_uint2(common::pack_bf16x2(acc.x * inv, acc.y * inv),
                                 common::pack_bf16x2(acc.z * inv, acc.w * inv)));
}

} // namespace ninfer::ops::v100_attn::kpool
