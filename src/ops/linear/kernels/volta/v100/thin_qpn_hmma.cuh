#pragma once
#include "ops/linear/kernels/volta/prepared_qpn.cuh"

namespace ninfer::ops::detail {

// Zero-weight-scratch mid-thin VoltaQpn tiled HMMA.884 kernel for 17 <= T <= 127.
// 4 warps (128 threads) cooperatively load and decode 4 VoltaQpn K-chunks (BK=64) into a 4 KiB
// bank-conflict-free SMEM tile once, then each warp independently contracts its own disjoint
// slice of TilesPerWarp * 8 tokens across the full K dimension (BN = 32 / 64 / 128, grid.y = 1).
// Eliminates the ceil(T/16)x HBM2 weight re-streaming of volta_direct_qpn/volta_prepared_qpn
// while preserving exact FP32 warp fallback and Paired SwiGLU (via lane^8 warp shuffle).
template <int TilesPerWarp, bool Paired, bool UsePrepared, class Operands, class Output,
          class Epilogue>
__global__ __launch_bounds__(128, 4) void volta_thin_qpn_hmma(
    Operands p, Output output, Epilogue epilogue, VoltaPreparedActivation prepared) {
    static_assert(volta_packed_v<Operands>);
    static_assert(TilesPerWarp == 1 || TilesPerWarp == 2 || TilesPerWarp == 4);

    __shared__ uint4 w_s[4][2][32]; // 4,096 B, zero bank conflicts on LDS.128/STS.128
    __shared__ std::uint8_t s_tok_fb[TilesPerWarp * 32];

    const int tid       = int(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int warp_tok0 = warp * (TilesPerWarp * 8);

    const int weight_row         = volta_qpn_row<Paired>(qp * 8 + r, p.rows);
    const int safe_row           = min(weight_row, p.rows - 1);
    const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);
    const int chunks             = p.k >> 4;
    const int k_blocks           = (chunks + 3) >> 2;

    float acc[TilesPerWarp][8]{};
    float abs_acc_sum[TilesPerWarp][8]{};
    unsigned tok_max[TilesPerWarp]{};

    if constexpr (volta_nvfp4_v<Operands>) {
        const auto* cp_base = reinterpret_cast<const uint2*>(p.codes) + tile_base;
        const auto* sp_base = p.scales + tile_base;
        uint2 q2            = {};
        std::uint8_t sb     = 0u;
        if (warp < chunks) {
            q2 = __ldcs(cp_base + std::int64_t(warp) * 32);
            sb = __ldcs(sp_base + std::int64_t(warp) * 32);
        }
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int load_g = kb * 4 + warp;
            if (load_g < chunks) {
                half2 b[8];
                volta_decode_nvfp4_u2<false>(q2, sb, b);
                const auto* bu4    = reinterpret_cast<const uint4*>(b);
                w_s[warp][0][lane] = bu4[0];
                w_s[warp][1][lane] = bu4[1];
            }
            __syncthreads();

            const int next_g = (kb + 1) * 4 + warp;
            if (next_g < chunks) {
                q2 = __ldcs(cp_base + std::int64_t(next_g) * 32);
                sb = __ldcs(sp_base + std::int64_t(next_g) * 32);
            }

#pragma unroll
            for (int c_idx = 0; c_idx < 4; ++c_idx) {
                const int group = kb * 4 + c_idx;
                if (group >= chunks) break;
                const uint4 bw0      = w_s[c_idx][0][lane];
                const uint4 bw1      = w_s[c_idx][1][lane];
                const unsigned bv[8] = {bw0.x, bw0.y, bw0.z, bw0.w, bw1.x, bw1.y, bw1.z, bw1.w};
#pragma unroll
                for (int tile = 0; tile < TilesPerWarp; ++tile) {
                    const int tok = warp_tok0 + tile * 8 + r;
                    uint4 raw[2]{};
                    if (tok < p.tokens) {
                        if constexpr (UsePrepared) {
                            const auto* source =
                                prepared.values + std::int64_t(tok) * p.k + group * 16;
                            raw[0] = __ldg(reinterpret_cast<const uint4*>(source));
                            raw[1] = __ldg(reinterpret_cast<const uint4*>(source + 8));
                        } else {
                            const auto* source = p.x + std::int64_t(tok) * p.k + group * 16;
                            raw[0]             = volta_bf16_u4_to_fp16_u4_track(
                                __ldg(reinterpret_cast<const uint4*>(source)), tok_max[tile]);
                            raw[1] = volta_bf16_u4_to_fp16_u4_track(
                                __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_max[tile]);
                        }
                    }
                    const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        volta_qpn_mma(acc[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
#pragma unroll
                        for (int ii = 0; ii < 8; ++ii)
                            abs_acc_sum[tile][ii] += fabsf(acc[tile][ii]);
                    }
                }
            }
            if (kb + 1 < k_blocks) __syncthreads();
        }
    } else {
        const auto* cp_base = reinterpret_cast<const uint4*>(p.codes) + tile_base;
        uint4 cw            = {};
        if (warp < chunks) cw = __ldcs(cp_base + std::int64_t(warp) * 32);
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int load_g = kb * 4 + warp;
            if (load_g < chunks) {
                half2 b[8];
                volta_decode_packed_group<Operands>(cw, 0u, b);
                const auto* bu4    = reinterpret_cast<const uint4*>(b);
                w_s[warp][0][lane] = bu4[0];
                w_s[warp][1][lane] = bu4[1];
            }
            __syncthreads();

            const int next_g = (kb + 1) * 4 + warp;
            if (next_g < chunks) cw = __ldcs(cp_base + std::int64_t(next_g) * 32);

#pragma unroll
            for (int c_idx = 0; c_idx < 4; ++c_idx) {
                const int group = kb * 4 + c_idx;
                if (group >= chunks) break;
                const uint4 bw0      = w_s[c_idx][0][lane];
                const uint4 bw1      = w_s[c_idx][1][lane];
                const unsigned bv[8] = {bw0.x, bw0.y, bw0.z, bw0.w, bw1.x, bw1.y, bw1.z, bw1.w};
#pragma unroll
                for (int tile = 0; tile < TilesPerWarp; ++tile) {
                    const int tok = warp_tok0 + tile * 8 + r;
                    uint4 raw[2]{};
                    if (tok < p.tokens) {
                        if constexpr (UsePrepared) {
                            const auto* source =
                                prepared.values + std::int64_t(tok) * p.k + group * 16;
                            raw[0] = __ldg(reinterpret_cast<const uint4*>(source));
                            raw[1] = __ldg(reinterpret_cast<const uint4*>(source + 8));
                        } else {
                            const auto* source = p.x + std::int64_t(tok) * p.k + group * 16;
                            raw[0]             = volta_bf16_u4_to_fp16_u4_track(
                                __ldg(reinterpret_cast<const uint4*>(source)), tok_max[tile]);
                            raw[1] = volta_bf16_u4_to_fp16_u4_track(
                                __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_max[tile]);
                        }
                    }
                    const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        volta_qpn_mma(acc[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
#pragma unroll
                        for (int ii = 0; ii < 8; ++ii)
                            abs_acc_sum[tile][ii] += fabsf(acc[tile][ii]);
                    }
                }
            }
            if (kb + 1 < k_blocks) __syncthreads();
        }
    }

    // Per-warp fallback flags (each warp owns its own disjoint tokens across all of K).
    bool warp_has_fb = false;
#pragma unroll
    for (int tile = 0; tile < TilesPerWarp; ++tile) {
        const int ltok = tile * 8 + r;
        const int tok  = warp_tok0 + ltok;
        bool fb        = false;
        if (tok < p.tokens) {
            if constexpr (UsePrepared) {
                fb = prepared.tiles[tok].fallback;
            } else {
                const unsigned mx = tok_max[tile];
                fb                = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            }
        }
        if (qp == 0) s_tok_fb[warp_tok0 + ltok] = fb ? 1u : 0u;
        if (fb) warp_has_fb = true;
    }
    __syncwarp();
    warp_has_fb = __any_sync(0xffffffffu, warp_has_fb) != 0;

    // Each lane outputs only 4 distinct rows across all TilesPerWarp * 8 tokens.
    const int local_rows[4] = {
        qp * 8 + (lane & 2) + 0,
        qp * 8 + (lane & 2) + 1,
        qp * 8 + (lane & 2) + 4,
        qp * 8 + (lane & 2) + 5,
    };
    int out_rows[4];
    float wf[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        out_rows[ri] = volta_qpn_row<Paired>(local_rows[ri], p.rows);
        wf[ri]       = (out_rows[ri] < p.rows) ? volta_weight_factor(p, out_rows[ri]) : 0.f;
    }

    constexpr float kWeightMax = volta_nvfp4_v<Operands> ? 2688.0f : 448.0f;
    constexpr float kErrEightU = 8.0f * 6.02e-8f;

#pragma unroll
    for (int tile = 0; tile < TilesPerWarp; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_in_tile = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int tok         = warp_tok0 + tile * 8 + tok_in_tile;
            const int ri          = ((i >> 2) << 1) | (i & 1);
            const int row         = out_rows[ri];
            const bool active     = (tok < p.tokens) && (s_tok_fb[tok] == 0u) && (row < p.rows);
            float val             = 0.f;
            float e_bound         = 0.f;
            if (active) {
                if constexpr (UsePrepared) {
                    const auto& pt      = prepared.tiles[tok];
                    const float inv     = volta_inverse_scale(pt.scale);
                    const bool dense_r  = (pt.residuals.count == 0xffffffffu);
                    if (__builtin_expect(!dense_r && pt.residuals.count != 0u, false)) {
                        double v = (static_cast<double>(acc[tile][i]) * 256.0) *
                                   static_cast<double>(inv);
                        v   = volta_correct_f64(p, row, 0, v, pt.residuals);
                        val = static_cast<float>(v * static_cast<double>(wf[ri]));
                    } else {
                        val = volta_apply_scales_safe_256(acc[tile][i], inv, wf[ri]);
                    }
                    // Alignment-aware Volta HMMA.884 bound summed over every k=4 MMA step
                    // (<= 8u per step on |C_t| + sum|p|):
                    // |s_K - exact| <= 8*u * (sum_m |s_m| + W_max * ||x||_1) + W_max * ||x_res||_1.
                    const float abs_sum_out =
                        fabsf(volta_apply_scales_safe_256(abs_acc_sum[tile][i], inv, wf[ri]));
                    const float res_eb =
                        dense_r ? ((kWeightMax * fabsf(wf[ri])) * pt.residuals.value[1]) : 0.0f;
                    const float raw_eb = kErrEightU *
                                             (abs_sum_out +
                                              (kWeightMax * fabsf(wf[ri])) * volta_tile_x_l1(pt) +
                                              fabsf(val)) +
                                         res_eb;
                    const bool nz_sup = (volta_tile_x_l1(pt) > 0.0f) || (abs_acc_sum[tile][i] > 0.0f) ||
                                        (dense_r && pt.residuals.value[1] > 0.0f);
                    e_bound = volta_guard_proj_underflow(val, acc[tile][i], wf[ri], nz_sup, raw_eb);
                } else {
                    val     = volta_apply_scales_safe(acc[tile][i], 256.f, wf[ri]);
                    e_bound = isfinite(val) ? 0.f : __uint_as_float(0x7f800000u);
                }
            }
            if constexpr (Paired) {
                const float peer_v  = __shfl_xor_sync(0xffffffffu, val, 8);
                const float peer_eb = __shfl_xor_sync(0xffffffffu, e_bound, 8);
                const bool pair_act = (qp < 2) && active && (row < p.rows / 2);
                float out_v = 0.f, out_eb = 0.f;
                if (pair_act) volta_swiglu_eval_err(val, e_bound, peer_v, peer_eb, out_v, out_eb);
                const bool need_pair_fb = volta_frag_tok_needs_fb<true>(pair_act, out_v, out_eb);
                unsigned row_fb_mask    = __ballot_sync(0xffffffffu, need_pair_fb);
                float u_val             = peer_v;
                float fused_v           = out_v;
                if (__builtin_expect(row_fb_mask != 0u, false)) {
                    while (row_fb_mask != 0u) {
                        const int fb_lane = __ffs(row_fb_mask) - 1;
                        row_fb_mask &= row_fb_mask - 1u;
                        const int fb_row   = __shfl_sync(0xffffffffu, row, fb_lane);
                        const int fb_tok   = __shfl_sync(0xffffffffu, tok, fb_lane);
                        if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                            const float sv =
                                volta_fallback_swiglu_f64(p, fb_row, fb_row + p.rows / 2, fb_tok);
                            if (lane == fb_lane) fused_v = sv;
                        } else {
                            const float gv = volta_fallback_dot_f64(p, fb_row, fb_tok);
                            const float uv = volta_fallback_dot_f64(p, fb_row + p.rows / 2, fb_tok);
                            if (lane == fb_lane) {
                                val   = gv;
                                u_val = uv;
                            }
                        }
                    }
                }
                if (pair_act) {
                    if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>)
                        output.store(row, tok, fused_v);
                    else
                        epilogue.apply_pair(output, row, tok, val, u_val);
                }
            } else {
                float final_v  = val;
                float final_eb = e_bound;
                float addend   = 0.f;
                if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
                    if (active) {
                        addend   = volta_epilogue_addend(epilogue, row, tok);
                        final_v  = val + addend;
                        final_eb = e_bound + (2.0f * 5.9604645e-8f) * (fabsf(val) + fabsf(addend));
                    }
                }
                const bool need_row_fb = volta_frag_tok_needs_fb<false>(active, final_v, final_eb);
                unsigned row_fb_mask   = __ballot_sync(0xffffffffu, need_row_fb);
                if (__builtin_expect(row_fb_mask != 0u, false)) {
                    while (row_fb_mask != 0u) {
                        const int fb_lane  = __ffs(row_fb_mask) - 1;
                        row_fb_mask &= row_fb_mask - 1u;
                        const int fb_row   = __shfl_sync(0xffffffffu, row, fb_lane);
                        const int fb_tok   = __shfl_sync(0xffffffffu, tok, fb_lane);
                        const double ex_a  = volta_epilogue_has_addend_v<Epilogue>
                                                 ? static_cast<double>(volta_epilogue_addend(
                                                       epilogue, fb_row, fb_tok))
                                                 : 0.0;
                        const float ex_val = volta_fallback_dot_f64(p, fb_row, fb_tok, ex_a);
                        if (lane == fb_lane) final_v = ex_val;
                    }
                }
                if (active) {
                    if constexpr (volta_epilogue_has_addend_v<Epilogue>)
                        output.store(row, tok, final_v);
                    else
                        output.store(row, tok, epilogue.apply(row, tok, final_v));
                }
            }
        }
    }

    if (__builtin_expect(warp_has_fb, false)) {
        const int warp_tokens = min(TilesPerWarp * 8, max(0, p.tokens - warp_tok0));
        for (int ltok = 0; ltok < warp_tokens; ++ltok) {
            const int tok = warp_tok0 + ltok;
            if (!s_tok_fb[tok]) continue;
            if constexpr (Paired) {
                for (int local = 0; local < 16; ++local) {
                    const int g_row = volta_qpn_row<true>(local, p.rows);
                    const int u_row = volta_qpn_row<true>(local + 16, p.rows);
                    if (g_row >= p.rows / 2) continue;
                    if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                        const float sv = volta_fallback_swiglu_f64(p, g_row, u_row, tok);
                        if (lane == 0) output.store(g_row, tok, sv);
                    } else {
                        const float gv = volta_fallback_dot_f64(p, g_row, tok);
                        const float uv = volta_fallback_dot_f64(p, u_row, tok);
                        if (lane == 0) epilogue.apply_pair(output, g_row, tok, gv, uv);
                    }
                }
            } else {
                for (int local = 0; local < 32; ++local) {
                    const int row = volta_qpn_row<false>(local, p.rows);
                    if (row >= p.rows) continue;
                    const double ex_a = volta_epilogue_has_addend_v<Epilogue>
                                            ? static_cast<double>(
                                                  volta_epilogue_addend(epilogue, row, tok))
                                            : 0.0;
                    const float value = volta_fallback_dot_f64(p, row, tok, ex_a);
                    if (lane == 0) {
                        if constexpr (volta_epilogue_has_addend_v<Epilogue>)
                            output.store(row, tok, value);
                        else
                            output.store(row, tok, epilogue.apply(row, tok, value));
                    }
                }
            }
        }
    }
}

template <bool Paired, class Operands, class Output, class Epilogue>
bool launch_volta_thin_qpn_hmma(Operands p, Output output, Epilogue epilogue,
                                VoltaPreparedActivation prepared, cudaStream_t stream) {
    static_assert(volta_packed_v<Operands>);
    // For 17 <= T <= 32 on wide matrices (rows >= 4096, >= 128 CTAs saturating all 80 V100 SMs),
    // read VoltaQpn weights 1x instead of 2x with pre-converted FP16 activations and zero weight
    // scratch (covers QSA QKV, GDN input, and 248K LM head at M=32 DFlash2 C=4 decode).
    if constexpr (!Paired) {
        if (p.tokens <= 32 && p.rows >= 4096) {
            launch_volta_prepare_activation(p.x, p.k, p.tokens, prepared, stream);
            const dim3 grid(static_cast<unsigned>((p.rows + 31) / 32), 1u);
            volta_thin_qpn_hmma<1, false, true>
                <<<grid, 128, 0, stream>>>(p, output, epilogue, prepared);
            return true;
        }
    }
    return false;
}

} // namespace ninfer::ops::detail
