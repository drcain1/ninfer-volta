#pragma once
#include "ops/linear/kernels/volta/prepared.h"
#include "ops/linear/kernels/volta/prepared_activation.cuh"

namespace ninfer::ops::detail {

// Raw branchless E4M3 quad decode: 4 adjacent E4M3 codes -> 2 half2 scaled by 2^-8.
// Exact for every finite E4M3 code (including all 14 subnormals); maps 0x7f/0xff to 0x3f80/0xbf80
// which callers promote to quiet FP16 NaN (0x7f80/0xff80) on the cold NaN path.
__device__ __forceinline__ void volta_fp8_decode_quad_raw(unsigned word, half2& lo, half2& hi) {
    const unsigned p0 = __byte_perm(word, word, 0x0110);
    const unsigned p1 = __byte_perm(word, word, 0x2332);
    const unsigned v0 = ((p0 << 8) & 0x80008000u) | ((p0 << 7) & 0x3f803f80u);
    const unsigned v1 = ((p1 << 8) & 0x80008000u) | ((p1 << 7) & 0x3f803f80u);
    lo                = *reinterpret_cast<const half2*>(&v0);
    hi                = *reinterpret_cast<const half2*>(&v1);
}

// SWAR NaN detector across 4 E4M3 bytes: bit 7 of byte i is 1 iff (byte_i & 0x7f) == 0x7f.
__device__ __forceinline__ unsigned volta_fp8_word_nan_bits(unsigned word) {
    return (word & 0x7f7f7f7fu) + 0x01010101u;
}

// Promote any raw-decoded 0x7f/0xff lane (0x3f80/0xbf80) to quiet FP16 NaN (0x7f80/0xff80).
__device__ __forceinline__ void volta_fp8_patch_nan_half2(half2& h) {
    unsigned v = *reinterpret_cast<const unsigned*>(&h);
    v |= (((v & 0x7fffu) == 0x3f80u) ? 0x4000u : 0u) |
         (((v & 0x7fff0000u) == 0x3f800000u) ? 0x40000000u : 0u);
    h = *reinterpret_cast<const half2*>(&v);
}

__device__ __forceinline__ void volta_fp8_decode_quad_fast(unsigned word, half2& lo, half2& hi) {
    volta_fp8_decode_quad_raw(word, lo, hi);
    if (__builtin_expect((volta_fp8_word_nan_bits(word) & 0x80808080u) != 0u, false)) {
        volta_fp8_patch_nan_half2(lo);
        volta_fp8_patch_nan_half2(hi);
    }
}

// Decode 16 packed FP8 weights on the zero-branch raw path while accumulating SWAR NaN bits
// across the K-loop (bit 7 of any byte in nan_acc is 1 iff a 0x7f/0xff E4M3 NaN was loaded).
// Callers call volta_qpn_propagate_fp8_nan* once AFTER the K-loop (0 BRA/BSSY/BSYNC in inner loop).
__device__ __forceinline__ void volta_decode_fp8_u4_track_nan(const uint4& cw, half2 (&b)[8],
                                                              unsigned& nan_acc) {
    volta_fp8_decode_quad_raw(cw.x, b[0], b[1]);
    volta_fp8_decode_quad_raw(cw.y, b[2], b[3]);
    volta_fp8_decode_quad_raw(cw.z, b[4], b[5]);
    volta_fp8_decode_quad_raw(cw.w, b[6], b[7]);
    nan_acc |= volta_fp8_word_nan_bits(cw.x) | volta_fp8_word_nan_bits(cw.y) |
               volta_fp8_word_nan_bits(cw.z) | volta_fp8_word_nan_bits(cw.w);
}

template <int Tiles, int Accumulators>
__device__ __forceinline__ void volta_qpn_propagate_fp8_nan_acc(unsigned nan_acc, int lane, int qp,
                                                                float (&c)[Tiles][Accumulators][8]) {
    const unsigned nan_lanes = __ballot_sync(0xffffffffu, (nan_acc & 0x80808080u) != 0u);
    if (__builtin_expect(nan_lanes != 0u, false)) {
        const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int owner_lane = (qp << 2) | (col & 3) | ((col & 4) << 2);
            if ((nan_lanes & (1u << owner_lane)) != 0u) {
#pragma unroll
                for (int t = 0; t < Tiles; ++t) c[t][0][i] = qnan;
            }
        }
    }
}

template <int Tiles>
__device__ __forceinline__ void volta_qpn_propagate_fp8_nan(unsigned nan_acc, int lane, int qp,
                                                            float (&c)[Tiles][8]) {
    const unsigned nan_lanes = __ballot_sync(0xffffffffu, (nan_acc & 0x80808080u) != 0u);
    if (__builtin_expect(nan_lanes != 0u, false)) {
        const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int owner_lane = (qp << 2) | (col & 3) | ((col & 4) << 2);
            if ((nan_lanes & (1u << owner_lane)) != 0u) {
#pragma unroll
                for (int t = 0; t < Tiles; ++t) c[t][i] = qnan;
            }
        }
    }
}

__device__ __forceinline__ void volta_qpn_propagate_fp8_nan_1(unsigned nan_acc, int lane, int qp,
                                                              float (&c)[8]) {
    const unsigned nan_lanes = __ballot_sync(0xffffffffu, (nan_acc & 0x80808080u) != 0u);
    if (__builtin_expect(nan_lanes != 0u, false)) {
        const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col        = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int owner_lane = (qp << 2) | (col & 3) | ((col & 4) << 2);
            if ((nan_lanes & (1u << owner_lane)) != 0u) c[i] = qnan;
        }
    }
}

// Decode one E4M3 NVFP4 group scale and fold the E2M1 2^14 rebias once per 16 weights:
// (e4m3 * 2^-8) * 2^14 = e4m3 * 64, exact and finite in FP16 for all E4M3 <= 448 (max 28672).
// The remaining 2^8 factor is restored once per output in the FP32 epilogue.
__device__ __forceinline__ half2 volta_nvfp4_scale_rebias(unsigned code) {
    const unsigned packed = (code & 255u) | ((code & 255u) << 16);
    unsigned bits         = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    if ((code & 127u) == 127u) bits = 0x7fff7fffu;
    return __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f));
}

template <class Operands>
__device__ __forceinline__ void volta_decode_packed_group(const uint4& code_word, unsigned scale_byte,
                                                          half2 (&b)[8]) {
    const unsigned* words = reinterpret_cast<const unsigned*>(&code_word);
    if constexpr (volta_nvfp4_v<Operands>) {
        const half2 sc = volta_nvfp4_scale_rebias(scale_byte);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = words[j / 4];
            const int shift     = j % 4;
            const unsigned bits = ((word << (12 - 4 * shift)) & 0x80008000u) |
                                  (shift < 3 ? (word << (9 - 4 * shift)) & 0x0e000e00u
                                             : (word >> 3) & 0x0e000e00u);
            b[j] = __hmul2(*reinterpret_cast<const half2*>(&bits), sc);
        }
    } else {
        volta_fp8_decode_quad_raw(words[0], b[0], b[1]);
        volta_fp8_decode_quad_raw(words[1], b[2], b[3]);
        volta_fp8_decode_quad_raw(words[2], b[4], b[5]);
        volta_fp8_decode_quad_raw(words[3], b[6], b[7]);
        const unsigned nan_any =
            (volta_fp8_word_nan_bits(words[0]) | volta_fp8_word_nan_bits(words[1]) |
             volta_fp8_word_nan_bits(words[2]) | volta_fp8_word_nan_bits(words[3])) &
            0x80808080u;
        if (__builtin_expect(nan_any != 0u, false)) {
#pragma unroll
            for (int j = 0; j < 8; ++j) volta_fp8_patch_nan_half2(b[j]);
        }
    }
}

// Branchless finite E4M3 NVFP4 scale decode + 2^14 rebias (bit-exact for all finite E4M3 <= 448
// including all 14 subnormals; avoids per-group NaN branch in the GM-FP16 fast path).
__device__ __forceinline__ half2 volta_nvfp4_scale_rebias_fast(unsigned code) {
    const unsigned packed = __byte_perm(code, 0u, 0x4040);
    const unsigned bits   = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    return __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(16384.f));
}

template <bool FastScale = false>
__device__ __forceinline__ void volta_decode_nvfp4_u2(uint2 q2, std::uint8_t scale_byte,
                                                      half2 (&b)[8]) {
    const half2 sc = FastScale ? volta_nvfp4_scale_rebias_fast(scale_byte)
                               : volta_nvfp4_scale_rebias(scale_byte);
    const unsigned words[2] = {q2.x, q2.y};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned word = words[j / 4];
        const int shift     = j % 4;
        const unsigned bits = ((word << (12 - 4 * shift)) & 0x80008000u) |
                              (shift < 3 ? (word << (9 - 4 * shift)) & 0x0e000e00u
                                         : (word >> 3) & 0x0e000e00u);
        b[j] = __hmul2(*reinterpret_cast<const half2*>(&bits), sc);
    }
}

__device__ __forceinline__ std::int64_t volta_qpn_tile_base(int safe_row, int k) {
    const int frag_lane = ((safe_row & 31) >> 3) * 4 + (safe_row & 3) + (((safe_row & 7) >> 2) << 4);
    return std::int64_t(safe_row >> 5) * (k >> 4) * 32 + frag_lane;
}

// Exact 1-row unsigned E6M2 round-up codec for per-split weight L2^2 metadata (1 byte/row):
// 0x00 -> 0.0f, 0x04..0xfe -> [2^-42, 1.5*2^20] with <= 1.25x upper bound, 0xff -> +Inf.
__device__ __forceinline__ std::uint8_t volta_wsq_to_e6m2_ru(float v) {
    if (!isfinite(v)) return 0xffu;
    if (v <= 0.0f) return 0u;
    const unsigned bits = __float_as_uint(v);
    if (bits < (85u << 23)) return 4u;
    const unsigned q = (bits + 0x001fffffu) >> 21;
    const unsigned c = q - (84u << 2);
    return static_cast<std::uint8_t>(c >= 255u ? 255u : c);
}

__device__ __forceinline__ float volta_e6m2_to_f32(std::uint8_t code) {
    if (code == 0u) return 0.0f;
    if (code == 255u) return __uint_as_float(0x7f800000u);
    return __uint_as_float((unsigned(code) + (84u << 2)) << 21);
}

template <int Tiles, int Warps, int Accumulators, bool Paired, class Operands, class Output,
          class Epilogue>
__global__ __launch_bounds__(Warps * 32, (16 / Warps) > 0 ? (16 / Warps) : 1) void
volta_prepared_qpn(Operands p, Output output, Epilogue epilogue,
                   VoltaPreparedActivation prepared) {
    constexpr int Threads = Warps * 32;
    constexpr bool kFp8L2 =
        volta_packed_v<Operands> && !volta_nvfp4_v<Operands> && (Accumulators == 1);
    __shared__ float partial[Warps][Tiles * 8 * 32];
    __shared__ float s_peak[kFp8L2 ? 1 : Warps][kFp8L2 ? 1 : Tiles][4];
    __shared__ float s_wsq[kFp8L2 ? Warps : 1][32];
    __shared__ unsigned s_row_fb_mask[Tiles * 8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int qp     = (lane / 4) % 4;
    const int r      = lane % 4 + (lane / 16) * 4;
    const int token0 = int(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, p.tokens - token0);
    if (threadIdx.x < tokens) s_row_fb_mask[threadIdx.x] = 0u;

    constexpr float kWMax = volta_nvfp4_v<Operands> ? 2688.0f : 448.0f;
    const int max_chunks_per_warp =
        volta_packed_v<Operands> ? ((p.k / 16 + Warps - 1) / Warps)
                                 : (4 * ((p.k / 64) / Warps + ((p.k / 64) % Warps)));
    const float peak_steps = 4.01f * float(max_chunks_per_warp) + float(Accumulators + Warps);
    const int pairs_per_warp = (max_chunks_per_warp + 1) / 2;
    const int warp_tree_u    = (Warps == 4) ? 2 : Warps;
    const float l2_err_coeff =
        static_cast<float>(volta_hmma_chain_err_coeff(8, pairs_per_warp + warp_tree_u, 2));

    bool thread_fb = false;
    {
        const int weight_row            = volta_qpn_row<Paired>(qp * 8 + r, p.rows);
        const int safe_row              = min(weight_row, p.rows - 1);
        float c[Tiles][Accumulators][8] = {};
        float c_peak[Tiles]             = {};
        float w_sq                      = 0.0f;
        if constexpr (volta_packed_v<Operands>) {
            const int chunks             = p.k / 16;
            const int base_c             = chunks / Warps;
            const int rem_c              = chunks % Warps;
            const int begin              = warp * base_c + (warp < rem_c ? warp : rem_c);
            const int end                = begin + base_c + (warp < rem_c ? 1 : 0);
            const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);

            if constexpr (kFp8L2) {
                auto consume_prep_in = [&](int group, const half2 (&b)[8], float (&dst)[Tiles][8]) {
                    const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        uint4 raw[2]    = {};
                        const int token = tile * 8 + r;
                        if (token < tokens) {
                            const auto* source =
                                prepared.values + std::int64_t(token0 + token) * p.k + group * 16;
                            raw[0] = __ldg(reinterpret_cast<const uint4*>(source));
                            raw[1] = __ldg(reinterpret_cast<const uint4*>(source + 8));
                        }
                        const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                        for (int j = 0; j < 8; j += 2)
                            volta_qpn_mma(dst[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
                    }
                };
                auto fold_inner = [&](const float (&in)[Tiles][8]) {
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) c[tile][0][i] += in[tile][i];
                    }
                };

                constexpr int kBatch = 4;
                const auto* cp       = reinterpret_cast<const uint4*>(p.codes) + tile_base +
                                 std::int64_t(begin) * 32;
                unsigned weight_nan = 0u;
                unsigned w_or       = 0u;
                int cb              = begin;
                for (; cb + kBatch <= end; cb += kBatch) {
                    uint4 cw[kBatch];
#pragma unroll
                    for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
                    half2 w_sq_a = __float2half2_rn(0.0f);
                    half2 w_sq_b = __float2half2_rn(0.0f);
#pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        float in[Tiles][8] = {};
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int u = pair * 2 + sub;
                            w_or |= cw[u].x | cw[u].y | cw[u].z | cw[u].w;
                            half2 b[8];
                            volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                                w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
                            }
                            consume_prep_in(cb + u, b, in);
                        }
                        fold_inner(in);
                    }
                    const float2 wa = __half22float2(w_sq_a);
                    const float2 wb = __half22float2(w_sq_b);
                    w_sq += (wa.x + wa.y) + (wb.x + wb.y);
                    cp += kBatch * 32;
                }
                if (cb < end) {
                    half2 w_sq_a = __float2half2_rn(0.0f);
                    half2 w_sq_b = __float2half2_rn(0.0f);
                    for (; cb < end; cb += 2) {
                        float in[Tiles][8] = {};
                        const int lim      = min(cb + 2, end);
                        for (int u = cb; u < lim; ++u) {
                            const uint4 cwu = __ldcs(cp);
                            w_or |= cwu.x | cwu.y | cwu.z | cwu.w;
                            half2 b[8];
                            volta_decode_fp8_u4_track_nan(cwu, b, weight_nan);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                                w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
                            }
                            consume_prep_in(u, b, in);
                            cp += 32;
                        }
                        fold_inner(in);
                    }
                    const float2 wa = __half22float2(w_sq_a);
                    const float2 wb = __half22float2(w_sq_b);
                    w_sq += (wa.x + wa.y) + (wb.x + wb.y);
                }
                const unsigned w_nz = w_or & 0x7f7f7f7fu;
                w_sq = 1.009f * w_sq + (w_nz != 0u ? (float(end - begin) * 4.85e-7f) : 0.0f);
                if (__builtin_expect(__any_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u),
                                     false)) {
                    volta_qpn_propagate_fp8_nan_acc<Tiles, Accumulators>(weight_nan, lane, qp, c);
                }
            } else {
                auto consume_prep = [&](int group, const half2 (&b)[8]) {
                    const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        uint4 raw[2]    = {};
                        const int token = tile * 8 + r;
                        if (token < tokens) {
                            const auto* source =
                                prepared.values + std::int64_t(token0 + token) * p.k + group * 16;
                            raw[0] = __ldg(reinterpret_cast<const uint4*>(source));
                            raw[1] = __ldg(reinterpret_cast<const uint4*>(source + 8));
                        }
                        const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                        for (int j = 0; j < 8; j += 2)
                            volta_qpn_mma(c[tile][(j / 2) % Accumulators], av[j], av[j + 1], bv[j],
                                          bv[j + 1]);
#pragma unroll
                        for (int a = 0; a < Accumulators; ++a) {
                            const float m0 =
                                fmaxf(fmaxf(fabsf(c[tile][a][0]), fabsf(c[tile][a][1])),
                                      fmaxf(fabsf(c[tile][a][2]), fabsf(c[tile][a][3])));
                            const float m1 =
                                fmaxf(fmaxf(fabsf(c[tile][a][4]), fabsf(c[tile][a][5])),
                                      fmaxf(fabsf(c[tile][a][6]), fabsf(c[tile][a][7])));
                            c_peak[tile] = fmaxf(c_peak[tile], fmaxf(m0, m1));
                        }
                    }
                };

                if constexpr (volta_nvfp4_v<Operands>) {
                    constexpr int kBatch = 4;
                    const auto* cp       = reinterpret_cast<const uint2*>(p.codes) + tile_base +
                                     std::int64_t(begin) * 32;
                    const auto* sp = p.scales + tile_base + std::int64_t(begin) * 32;
                    int cb         = begin;
                    for (; cb + kBatch <= end; cb += kBatch) {
                        uint2 q2[kBatch];
                        std::uint8_t sb[kBatch];
#pragma unroll
                        for (int u = 0; u < kBatch; ++u) {
                            q2[u] = __ldcs(cp + u * 32);
                            sb[u] = __ldcs(sp + u * 32);
                        }
#pragma unroll
                        for (int u = 0; u < kBatch; ++u) {
                            half2 b[8];
                            volta_decode_nvfp4_u2<false>(q2[u], sb[u], b);
                            consume_prep(cb + u, b);
                        }
                        cp += kBatch * 32;
                        sp += kBatch * 32;
                    }
                    for (; cb < end; ++cb) {
                        half2 b[8];
                        volta_decode_nvfp4_u2<false>(__ldcs(cp), __ldcs(sp), b);
                        consume_prep(cb, b);
                        cp += 32;
                        sp += 32;
                    }
                } else {
                    constexpr int kBatch = 4;
                    const auto* cp       = reinterpret_cast<const uint4*>(p.codes) + tile_base +
                                     std::int64_t(begin) * 32;
                    unsigned weight_nan = 0u;
                    int cb              = begin;
                    for (; cb + kBatch <= end; cb += kBatch) {
                        uint4 cw[kBatch];
#pragma unroll
                        for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
                        for (int u = 0; u < kBatch; ++u) {
                            half2 b[8];
                            volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
                            consume_prep(cb + u, b);
                        }
                        cp += kBatch * 32;
                    }
                    for (; cb < end; ++cb) {
                        half2 b[8];
                        volta_decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
                        consume_prep(cb, b);
                        cp += 32;
                    }
                    volta_qpn_propagate_fp8_nan_acc<Tiles, Accumulators>(weight_nan, lane, qp, c);
                }
            }
        } else {
            constexpr int Chunk = 64;
            const int chunks    = p.k / Chunk;
            const int begin     = warp * (chunks / Warps);
            const int end       = warp == Warps - 1 ? chunks : begin + chunks / Warps;
            for (int chunk = begin; chunk < end; ++chunk) {
                uint4 codes[volta_nvfp4_v<Operands> ? 2 : 4];
                unsigned scales = 0;
#pragma unroll
                for (int i = 0; i < int(sizeof(codes) / sizeof(uint4)); ++i) {
                    constexpr int bytes = volta_nvfp4_v<Operands> ? 32 : 64;
                    codes[i]            = __ldg(reinterpret_cast<const uint4*>(
                        p.codes +
                        std::int64_t(safe_row) * (p.k / (volta_nvfp4_v<Operands> ? 2 : 1)) +
                        chunk * bytes + i * 16));
                }
                if constexpr (volta_nvfp4_v<Operands>)
                    scales = __ldg(reinterpret_cast<const unsigned*>(
                        p.scales + volta_nvfp4_scale(safe_row, chunk * 4, p.k)));
#pragma unroll
                for (int g = 0; g < Chunk / 16; ++g) {
                    const int group = chunk * (Chunk / 16) + g;
                    half2 b[8];
                    const unsigned* words = reinterpret_cast<const unsigned*>(codes);
                    if constexpr (volta_nvfp4_v<Operands>) {
                        const unsigned code = (scales >> (g * 8)) & 255;
                        const half2 sc      = volta_fp8_pair(code, code);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const unsigned word = words[g * 2 + j / 4];
                            const int shift     = j % 4;
                            const unsigned bits = ((word << (12 - 4 * shift)) & 0x80008000u) |
                                                  (shift < 3 ? (word << (9 - 4 * shift)) & 0x0e000e00u
                                                             : (word >> 3) & 0x0e000e00u);
                            b[j] = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&bits),
                                                   __float2half2_rn(16384.f)),
                                           sc);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int first = (j / 4) * 8 + j % 4;
                            b[j] = volta_fp8_pair(words[g * 4 + first / 4] >> ((first % 4) * 8),
                                                  words[g * 4 + (first + 4) / 4] >>
                                                      ((first % 4) * 8));
                        }
                    }
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        half2 a[8];
                        const int token = tile * 8 + r;
                        {
                            uint4 raw[2] = {};
                            if (token < tokens) {
                                const auto* source = prepared.values +
                                                     std::int64_t(token0 + token) * p.k +
                                                     group * 16;
                                raw[0] = __ldg(reinterpret_cast<const uint4*>(source));
                                raw[1] = __ldg(reinterpret_cast<const uint4*>(source + 8));
                            }
                            const auto* words_a = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                            for (int j = 0; j < 8; j += 4) {
                                auto* pairs = reinterpret_cast<unsigned*>(a + j);
                                pairs[0]    = __byte_perm(words_a[j], words_a[j + 2], 0x5410);
                                pairs[1]    = __byte_perm(words_a[j], words_a[j + 2], 0x7632);
                                pairs[2]    = __byte_perm(words_a[j + 1], words_a[j + 3], 0x5410);
                                pairs[3]    = __byte_perm(words_a[j + 1], words_a[j + 3], 0x7632);
                            }
                        }
                        const auto* av = reinterpret_cast<const unsigned*>(a);
                        const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
                        for (int j = 0; j < 8; j += 2)
                            volta_qpn_mma(c[tile][(j / 2) % Accumulators], av[j], av[j + 1], bv[j],
                                          bv[j + 1]);
#pragma unroll
                        for (int ac = 0; ac < Accumulators; ++ac) {
                            const float m0 =
                                fmaxf(fmaxf(fabsf(c[tile][ac][0]), fabsf(c[tile][ac][1])),
                                      fmaxf(fabsf(c[tile][ac][2]), fabsf(c[tile][ac][3])));
                            const float m1 =
                                fmaxf(fmaxf(fabsf(c[tile][ac][4]), fabsf(c[tile][ac][5])),
                                      fmaxf(fabsf(c[tile][ac][6]), fabsf(c[tile][ac][7])));
                            c_peak[tile] = fmaxf(c_peak[tile], fmaxf(m0, m1));
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ltok  = tile * 8 + token;
                float sum       = 0;
#pragma unroll
                for (int a = 0; a < Accumulators; ++a) sum += c[tile][a][i];
                partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] = sum;
            }
            if constexpr (!kFp8L2) {
                float qp_peak = c_peak[tile];
                qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 1));
                qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 2));
                qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 16));
                if ((lane & 19) == 0) s_peak[warp][tile][qp] = qp_peak;
            }
        }
        if constexpr (kFp8L2) s_wsq[warp][qp * 8 + r] = w_sq;
        __syncthreads();
        for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
            const int ltok   = e >> 5;
            const int local  = e & 31;
            const int pe     = ltok * 32 + volta_qpn_partial_col(ltok, local);
            float value      = 0;
            float peak_sum   = 0;
            float w_sq_tot   = 0;
            if constexpr (kFp8L2 && Warps == 4) {
                value    = (partial[0][pe] + partial[1][pe]) + (partial[2][pe] + partial[3][pe]);
                w_sq_tot = (s_wsq[0][local] + s_wsq[1][local]) +
                           (s_wsq[2][local] + s_wsq[3][local]);
            } else {
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    value += partial[w][pe];
                    if constexpr (kFp8L2)
                        w_sq_tot += s_wsq[w][local];
                    else
                        peak_sum += s_peak[w][ltok >> 3][local >> 3];
                }
            }
            const int row    = volta_qpn_row<Paired>(local, p.rows);
            const auto& tile = prepared.tiles[token0 + ltok];
            const bool act   = (row < p.rows) && !tile.fallback;
            float out_val    = 0.f;
            float eb_proj    = 0.f;
            if (act) {
                const float inv    = volta_inverse_scale(tile.scale);
                const float wf     = volta_weight_factor(p, row);
                const bool dense_r = (tile.residuals.count == 0xffffffffu);
                if (__builtin_expect(!dense_r && tile.residuals.count != 0u, false)) {
                    double v = static_cast<double>(value) * static_cast<double>(inv);
                    if constexpr (volta_packed_v<Operands>) v *= 256.0;
                    v       = volta_correct_f64(p, row, 0, v, tile.residuals);
                    out_val = static_cast<float>(v * static_cast<double>(wf));
                } else {
                    if constexpr (volta_packed_v<Operands>)
                        out_val = volta_apply_scales_safe_256(value, inv, wf);
                    else
                        out_val = volta_apply_scales_safe(value, inv, wf);
                }
                if constexpr (kFp8L2) {
                    const float wf_abs   = fabsf(wf);
                    const float w_l2_raw = 256.0f * sqrtf(w_sq_tot);
                    const float w_scaled = w_l2_raw * wf_abs;
                    const float x_l2     = volta_tile_x_l2(tile);
                    const float x_hat_l2 = dense_r ? (x_l2 + tile.residuals.value[0]) : x_l2;
                    const float xw_s     = x_hat_l2 * w_scaled;
                    const float hmma_eb  = l2_err_coeff * xw_s;
                    const bool w_nz_s    = (w_sq_tot > 0.0f && wf_abs > 0.0f);
                    const float res_eb   = (dense_r && w_nz_s)
                                               ? fminf(w_scaled * tile.residuals.value[0],
                                                       (kWMax * wf_abs) * tile.residuals.value[1])
                                               : 0.0f;
                    const bool l2_bad    = !isfinite(w_scaled) || !isfinite(xw_s) ||
                                           !isfinite(hmma_eb) || !isfinite(res_eb) ||
                                           (w_nz_s && w_scaled == 0.0f) ||
                                           (x_hat_l2 > 0.0f && w_nz_s &&
                                            (xw_s == 0.0f || hmma_eb == 0.0f)) ||
                                           (dense_r && tile.residuals.value[0] > 0.0f && w_nz_s &&
                                            res_eb == 0.0f);
                    const float raw_eb   = l2_bad ? __uint_as_float(0x7f800000u)
                                                  : (hmma_eb + res_eb +
                                                     (2.0f * 5.9604645e-8f) * fabsf(out_val));
                    const bool nz_sup =
                        ((x_hat_l2 > 0.0f || (dense_r && tile.residuals.value[1] > 0.0f)) &&
                         w_sq_tot > 0.0f);
                    eb_proj = volta_guard_proj_underflow(out_val, value, wf, nz_sup, raw_eb);
                } else {
                    const float peak_out =
                        volta_packed_v<Operands>
                            ? fabsf(volta_apply_scales_safe_256(peak_sum, inv, wf))
                            : fabsf(volta_apply_scales_safe(peak_sum, inv, wf));
                    const float res_eb =
                        dense_r ? ((kWMax * fabsf(wf)) * tile.residuals.value[1]) : 0.0f;
                    const float raw_eb = (8.0f * 6.02e-8f) *
                                             (peak_steps * peak_out +
                                              (3.05f * kWMax * fabsf(wf)) * volta_tile_x_l1(tile) +
                                              fabsf(out_val)) +
                                         res_eb;
                    const bool nz_sup = (volta_tile_x_l1(tile) > 0.0f) || (peak_sum > 0.0f) ||
                                        (dense_r && tile.residuals.value[1] > 0.0f);
                    eb_proj = volta_guard_proj_underflow(out_val, value, wf, nz_sup, raw_eb);
                }
            }
            if constexpr (Paired) {
                const float u_v     = __shfl_xor_sync(0xffffffffu, out_val, 16);
                const float u_eb    = __shfl_xor_sync(0xffffffffu, eb_proj, 16);
                const bool pair_act = (local < 16) && (row < p.rows / 2) && !tile.fallback;
                float sy = 0.f, seb = 0.f;
                if (pair_act) volta_swiglu_eval_err(out_val, eb_proj, u_v, u_eb, sy, seb);
                const bool fb = volta_warp_needs_fb<16>(pair_act, sy, seb);
                if (__builtin_expect(fb, false)) {
                    atomicOr(&s_row_fb_mask[ltok], (1u << local) | (1u << (local + 16)));
                    thread_fb = true;
                }
                if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                    if (local < 16) partial[0][pe] = sy;
                } else {
                    partial[0][pe] = out_val;
                }
            } else {
                float final_v  = out_val;
                float final_eb = eb_proj;
                if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
                    if (act) {
                        const float addend = volta_epilogue_addend(epilogue, row, token0 + ltok);
                        final_v            = out_val + addend;
                        final_eb =
                            eb_proj + (2.0f * 5.9604645e-8f) * (fabsf(out_val) + fabsf(addend));
                    }
                }
                const bool fb = volta_warp_needs_fb<32>(act, final_v, final_eb);
                if (__builtin_expect(fb, false)) {
                    atomicOr(&s_row_fb_mask[ltok], 1u << local);
                    thread_fb = true;
                }
                partial[0][pe] = final_v;
            }
            if (__builtin_expect(tile.fallback && local == 0, false)) thread_fb = true;
        }
    }
    const bool exceptional = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(exceptional, false)) {
        if constexpr (Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
            for (int e = warp; e < tokens * 16; e += Warps) {
                const int ltok  = e >> 4;
                const int local = e & 15;
                const bool need = prepared.tiles[token0 + ltok].fallback ||
                                  ((s_row_fb_mask[ltok] & (1u << local)) != 0u);
                if (!need) continue;
                const int g_row = volta_qpn_row<true>(local, p.rows);
                const int u_row = volta_qpn_row<true>(local + 16, p.rows);
                float value     = 0.f;
                if (g_row < p.rows / 2) {
                    value = volta_fallback_swiglu_f64(p, g_row, u_row, token0 + ltok);
                }
                if (lane == 0) partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = value;
            }
        } else {
            for (int e = warp; e < tokens * 32; e += Warps) {
                const int ltok  = e >> 5;
                const int local = e & 31;
                const bool need = prepared.tiles[token0 + ltok].fallback ||
                                  ((s_row_fb_mask[ltok] & (1u << local)) != 0u);
                if (!need) continue;
                const int row = volta_qpn_row<Paired>(local, p.rows);
                float value   = 0.f;
                if (row < p.rows) {
                    const double ex_a = (!Paired && volta_epilogue_has_addend_v<Epilogue>)
                                            ? static_cast<double>(volta_epilogue_addend(
                                                  epilogue, row, token0 + ltok))
                                            : 0.0;
                    value = volta_fallback_dot_f64(p, row, token0 + ltok, ex_a);
                }
                if (lane == 0) partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = value;
            }
        }
        __syncthreads();
    }
    for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int token = token0 + ltok;
        const int row   = volta_qpn_row<Paired>(local, p.rows);
        if constexpr (Paired) {
            if (local < 16 && row < p.rows / 2) {
                if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                    output.store(row, token,
                                 partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
                } else {
                    epilogue.apply_pair(
                        output, row, token,
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
                }
            }
        } else if (row < p.rows) {
            if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
                output.store(row, token,
                             partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
            } else {
                output.store(
                    row, token,
                    epilogue.apply(row, token,
                                   partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]));
            }
        }
    }
}

// Fast Volta QPN kernel consuming pre-staged GroupMajor FP16 activations directly:
// Layout: gm_u4[((group * Tiles + tile) * 2 + khalf) * 8 + r], where out-of-range tokens
// (token >= p.tokens) are zeroed by the producer. Eliminates volta_prepare_activation,
// per-CTA fallback checks, and uncoalesced activation strides across r=0..7.
template <int Tiles, int Warps, int Accumulators, bool Paired, class Operands, class Output,
          class Epilogue>
__global__ __launch_bounds__(Warps * 32,
                             (Tiles == 1 && (Warps == 4 || Warps == 16))
                                 ? (32 / Warps)
                                 : ((16 / Warps) > 0 ? (16 / Warps) : 1))
void volta_gm_qpn(Operands p, const uint4* __restrict__ gm_u4, Output output, Epilogue epilogue) {
    static_assert(volta_packed_v<Operands>);
    constexpr int Threads = Warps * 32;
    __shared__ float partial[Warps][Tiles * 8 * 32];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int weight_row = volta_qpn_row<Paired>(qp * 8 + r, p.rows);
    const int safe_row   = min(weight_row, p.rows - 1);

    float c[Tiles][Accumulators][8] = {};
    const int chunks                = p.k / 16;
    const int base_c                = chunks / Warps;
    const int rem_c                 = chunks % Warps;
    const int begin                 = warp * base_c + (warp < rem_c ? warp : rem_c);
    const int end                   = begin + base_c + (warp < rem_c ? 1 : 0);
    const std::int64_t tile_base    = volta_qpn_tile_base(safe_row, p.k);

    const uint4* gp = gm_u4 + std::int64_t(begin) * (Tiles * 16) + r;

    auto consume_gm_ptr = [&](const uint4* gptr, const half2 (&b)[8]) {
        const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const uint4 raw[2] = {__ldg(gptr + tile * 16), __ldg(gptr + tile * 16 + 8)};
            const auto* av     = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                volta_qpn_mma(c[tile][(j / 2) % Accumulators], av[j], av[j + 1], bv[j], bv[j + 1]);
        }
    };

    if constexpr (volta_nvfp4_v<Operands>) {
        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint2*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        const auto* sp = p.scales + tile_base + std::int64_t(begin) * 32;
        int cb         = begin;
        for (; cb + kBatch <= end; cb += kBatch) {
            uint2 q2[kBatch];
            std::uint8_t sb[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                q2[u] = __ldcs(cp + u * 32);
                sb[u] = __ldcs(sp + u * 32);
            }
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_nvfp4_u2<true>(q2[u], sb[u], b);
                consume_gm_ptr(gp + u * (Tiles * 16), b);
            }
            cp += kBatch * 32;
            sp += kBatch * 32;
            gp += kBatch * (Tiles * 16);
        }
        for (; cb < end; ++cb) {
            half2 b[8];
            volta_decode_nvfp4_u2<true>(__ldcs(cp), __ldcs(sp), b);
            consume_gm_ptr(gp, b);
            cp += 32;
            sp += 32;
            gp += Tiles * 16;
        }
    } else {
        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
        unsigned weight_nan = 0u;
        int cb              = begin;
        for (; cb + kBatch <= end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
                consume_gm_ptr(gp + u * (Tiles * 16), b);
            }
            cp += kBatch * 32;
            gp += kBatch * (Tiles * 16);
        }
        for (; cb < end; ++cb) {
            half2 b[8];
            volta_decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
            consume_gm_ptr(gp, b);
            cp += 32;
            gp += Tiles * 16;
        }
        volta_qpn_propagate_fp8_nan_acc<Tiles, Accumulators>(weight_nan, lane, qp, c);
    }

#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int ltok  = tile * 8 + token;
            float sum       = c[tile][0][i];
            if constexpr (Accumulators > 1) {
#pragma unroll
                for (int a = 1; a < Accumulators; ++a) sum += c[tile][a][i];
            }
            partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] = sum;
        }
    }
    __syncthreads();

    if constexpr (Paired) {
        const int total_pairs = Tiles * 8 * 16;
        for (int e = threadIdx.x; e < total_pairs; e += Threads) {
            const int token = e >> 4;
            const int local = e & 15;
            const int row   = int(blockIdx.x) * 16 + local;
            if (row < p.rows / 2) {
                if (token < p.tokens) {
                    const int ge = token * 32 + volta_qpn_partial_col(token, local);
                    const int ue = token * 32 + volta_qpn_partial_col(token, local + 16);
                    float g_val = 0.0f, u_val = 0.0f;
#pragma unroll
                    for (int w = 0; w < Warps; ++w) {
                        g_val += partial[w][ge];
                        u_val += partial[w][ue];
                    }
                    g_val *= 256.f * volta_weight_factor(p, row);
                    u_val *= 256.f * volta_weight_factor(p, row + p.rows / 2);
                    epilogue.apply_pair(output, row, token, g_val, u_val);
                } else if constexpr (requires { output.store_zero(row, token); }) {
                    output.store_zero(row, token);
                }
            }
        }
    } else {
        for (int e = threadIdx.x; e < p.tokens * 32; e += Threads) {
            const int local = e & 31;
            const int token = e >> 5;
            const int row   = int(blockIdx.x) * 32 + local;
            if (row < p.rows) {
                const int pe = token * 32 + volta_qpn_partial_col(token, local);
                float value  = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) value += partial[w][pe];
                value *= 256.f * volta_weight_factor(p, row);
                output.store(row, token, epilogue.apply(row, token, value));
            }
        }
        if constexpr (requires { output.store_zero(0, 0); }) {
            for (int e = p.tokens * 32 + threadIdx.x; e < Tiles * 8 * 32; e += Threads) {
                const int local = e & 31;
                const int token = e >> 5;
                const int row   = int(blockIdx.x) * 32 + local;
                if (row < p.rows) output.store_zero(row, token);
            }
        }
    }
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_track(uint4 raw, unsigned& max_abs) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned w  = words[j];
        const unsigned lo = w & 0x7fffu;
        const unsigned hi = (w >> 16) & 0x7fffu;
        max_abs           = max(max_abs, max(lo, hi));
        const float2 fv   = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
        dst[j]            = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

__device__ __forceinline__ uint4 volta_bf16_u4_to_fp16_u4_notrack(uint4 raw) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    uint4 out;
    auto* dst = reinterpret_cast<half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
        dst[j]          = __floats2half2_rn(fv.x, fv.y);
    }
    return out;
}

// Fused VoltaQpn kernel consuming BF16 activations directly with inline register conversion and
// exact per-token FP32 fallback on overflow, underflow, or non-finite inputs.
// Eliminates the separate volta_prepare_activation launch and global activation staging traffic.
template <int Tiles, int Warps, bool Paired, class Operands, class Output, class Epilogue>
__global__ __launch_bounds__(Warps * 32, (16 / Warps) > 0 ? (16 / Warps) : 1) void
volta_direct_qpn(Operands p, Output output, Epilogue epilogue) {
    static_assert(volta_packed_v<Operands>);
    constexpr int Threads = Warps * 32;
    __shared__ float partial[Warps][Tiles * 8 * 32];
    __shared__ float s_wsq[Warps][32];
    __shared__ unsigned s_max[Tiles * 8];
    __shared__ float s_xsq[Tiles * 8];
    __shared__ float s_xerr_l1[Tiles * 8];
    __shared__ unsigned s_row_fb_mask[Tiles * 8];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int token0 = int(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, p.tokens - token0);
    const auto* x    = p.x + std::int64_t(token0) * p.k;
    if (threadIdx.x < tokens) s_row_fb_mask[threadIdx.x] = 0u;

    volta_scan_scaled64_slice_block<Threads>(x, p.k, 0, p.k, tokens, s_max, s_xsq, s_xerr_l1);

    constexpr float kWMax         = volta_nvfp4_v<Operands> ? 2688.0f : 448.0f;
    const int chunks              = p.k / 16;
    const int max_chunks_per_warp = (chunks + Warps - 1) / Warps;
    // Alignment-aware two-level HMMA.884 bound: each 2-chunk inner pair (8 HMMA.884 steps,
    // <= 62u alignment+RZ) folds into FP32 c (<= ceil(chunks_per_warp/2) RN adds) + Warps RN
    // reduction adds + 2u safety.
    const int pairs_per_warp = (max_chunks_per_warp + 1) / 2;
    const float l2_err_coeff =
        static_cast<float>(volta_hmma_chain_err_coeff(8, pairs_per_warp + Warps, 2));

    bool thread_fb = false;
    {
        const int weight_row = volta_qpn_row<Paired>(qp * 8 + r, p.rows);
        const int safe_row   = min(weight_row, p.rows - 1);
        float c[Tiles][8]    = {};
        float w_sq           = 0.0f;

        const int base_c             = chunks / Warps;
        const int rem_c              = chunks % Warps;
        const int begin              = warp * base_c + (warp < rem_c ? warp : rem_c);
        const int end                = begin + base_c + (warp < rem_c ? 1 : 0);
        const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);

        auto consume_bf16 = [&](int group, const half2 (&b)[8], float (&dst)[Tiles][8]) {
            const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                uint4 raw[2]    = {};
                const int token = tile * 8 + r;
                if (token < tokens) {
                    const auto* source = x + std::int64_t(token) * p.k + group * 16;
                    raw[0] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                        __ldg(reinterpret_cast<const uint4*>(source)));
                    raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                        __ldg(reinterpret_cast<const uint4*>(source + 8)));
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    volta_qpn_mma(dst[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
                }
            }
        };

        auto fold_inner = [&](const float (&in)[Tiles][8]) {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
                for (int i = 0; i < 8; ++i) c[tile][i] += in[tile][i];
            }
        };

        if constexpr (volta_nvfp4_v<Operands>) {
            constexpr int kBatch = 4;
            const auto* cp =
                reinterpret_cast<const uint2*>(p.codes) + tile_base + std::int64_t(begin) * 32;
            const auto* sp = p.scales + tile_base + std::int64_t(begin) * 32;
            int cb         = begin;
            for (; cb + kBatch <= end; cb += kBatch) {
                uint2 q2[kBatch];
                std::uint8_t sb[kBatch];
#pragma unroll
                for (int u = 0; u < kBatch; ++u) {
                    q2[u] = __ldcs(cp + u * 32);
                    sb[u] = __ldcs(sp + u * 32);
                }
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    float in[Tiles][8] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int u = pair * 2 + sub;
                        half2 b[8];
                        volta_decode_nvfp4_u2<false>(q2[u], sb[u], b);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 wf = __half22float2(b[i]);
                            w_sq            = fmaf(wf.x, wf.x, fmaf(wf.y, wf.y, w_sq));
                        }
                        consume_bf16(cb + u, b, in);
                    }
                    fold_inner(in);
                }
                cp += kBatch * 32;
                sp += kBatch * 32;
            }
            for (; cb < end; cb += 2) {
                float in[Tiles][8] = {};
                const int lim      = min(cb + 2, end);
                for (int u = cb; u < lim; ++u) {
                    half2 b[8];
                    volta_decode_nvfp4_u2<false>(__ldcs(cp), __ldcs(sp), b);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float2 wf = __half22float2(b[i]);
                        w_sq            = fmaf(wf.x, wf.x, fmaf(wf.y, wf.y, w_sq));
                    }
                    consume_bf16(u, b, in);
                    cp += 32;
                    sp += 32;
                }
                fold_inner(in);
            }
            w_sq *= 1.002f;
        } else {
            constexpr int kBatch = 4;
            const auto* cp =
                reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
            unsigned weight_nan = 0u;
            unsigned w_or       = 0u;
            int cb              = begin;
            for (; cb + kBatch <= end; cb += kBatch) {
                uint4 cw[kBatch];
#pragma unroll
                for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
                half2 w_sq_a = __float2half2_rn(0.0f);
                half2 w_sq_b = __float2half2_rn(0.0f);
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    float in[Tiles][8] = {};
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int u = pair * 2 + sub;
                        w_or |= cw[u].x | cw[u].y | cw[u].z | cw[u].w;
                        half2 b[8];
                        volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                            w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
                        }
                        consume_bf16(cb + u, b, in);
                    }
                    fold_inner(in);
                }
                const float2 wa = __half22float2(w_sq_a);
                const float2 wb = __half22float2(w_sq_b);
                w_sq += (wa.x + wa.y) + (wb.x + wb.y);
                cp += kBatch * 32;
            }
            if (cb < end) {
                half2 w_sq_a = __float2half2_rn(0.0f);
                half2 w_sq_b = __float2half2_rn(0.0f);
                for (; cb < end; cb += 2) {
                    float in[Tiles][8] = {};
                    const int lim      = min(cb + 2, end);
                    for (int u = cb; u < lim; ++u) {
                        const uint4 cwu = __ldcs(cp);
                        w_or |= cwu.x | cwu.y | cwu.z | cwu.w;
                        half2 b[8];
                        volta_decode_fp8_u4_track_nan(cwu, b, weight_nan);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                            w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
                        }
                        consume_bf16(u, b, in);
                        cp += 32;
                    }
                    fold_inner(in);
                }
                const float2 wa = __half22float2(w_sq_a);
                const float2 wb = __half22float2(w_sq_b);
                w_sq += (wa.x + wa.y) + (wb.x + wb.y);
            }
            const unsigned w_nz = w_or & 0x7f7f7f7fu;
            // Exact FP16 16-step FMA upper bound per half-lane: S_true <= 1.009 * S_fp16 + chunks * 4.85e-7.
            w_sq = 1.009f * w_sq + (w_nz != 0u ? (float(end - begin) * 4.85e-7f) : 0.0f);
            if (__builtin_expect(__any_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u), false)) {
                volta_qpn_propagate_fp8_nan<Tiles>(weight_nan, lane, qp, c);
            }
        }

#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ltok  = tile * 8 + token;
                partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] = c[tile][i];
            }
        }

        s_wsq[warp][qp * 8 + r] = w_sq;
        __syncthreads();

        for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
            const int ltok  = e >> 5;
            const int local = e & 31;
            const int pe    = ltok * 32 + volta_qpn_partial_col(ltok, local);
            float value     = 0.f;
            float w_sq_tot  = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                value += partial[w][pe];
                w_sq_tot += s_wsq[w][local];
            }
            const unsigned mx    = s_max[ltok];
            const float x_sq_tot = s_xsq[ltok];
            const float err_l1   = s_xerr_l1[ltok];
            const int row        = volta_qpn_row<Paired>(local, p.rows);
            const bool in_range  = row < p.rows;
            const bool ok_mx     = mx < 0x4480u;
            float val            = 0.f;
            float eb_hot         = 0.f;
            if (in_range && ok_mx) {
                const float wf       = volta_weight_factor(p, row);
                val                  = volta_apply_scales_safe(value, 4.0f, wf);
                const float wf_abs   = fabsf(wf);
                const float w_l2     = sqrtf(w_sq_tot);
                const float xw_l2    = sqrtf(x_sq_tot) * w_l2;
                const bool l2_bad    = !isfinite(xw_l2) || !isfinite(w_l2) ||
                                       (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
                const float under_eb = volta_scaled64_under_eb(err_l1, w_l2, wf_abs, kWMax);
                const float raw_eb   = l2_bad ? __uint_as_float(0x7f800000u)
                                              : (l2_err_coeff * (4.0f * xw_l2 * wf_abs) + under_eb +
                                                 (2.0f * 5.9604645e-8f) * fabsf(val));
                const bool nz_sup    = (x_sq_tot > 0.0f && w_sq_tot > 0.0f) ||
                                       (err_l1 > 0.0f && w_sq_tot > 0.0f);
                eb_hot = volta_guard_proj_underflow(val, value, wf, nz_sup, raw_eb);
            }
            if constexpr (Paired) {
                const float u_v     = __shfl_xor_sync(0xffffffffu, val, 16);
                const float u_eb    = __shfl_xor_sync(0xffffffffu, eb_hot, 16);
                const bool g_in     = (local < 16) && (row < p.rows / 2);
                const bool pair_act = g_in && ok_mx;
                float sy = 0.f, seb = 0.f;
                if (pair_act) volta_swiglu_eval_err(val, eb_hot, u_v, u_eb, sy, seb);
                const bool wf_hard = volta_warp_needs_fb<16>(pair_act, sy, seb);
                const bool hard_fb = (g_in && !ok_mx) || wf_hard;
                if (__builtin_expect(hard_fb, false)) {
                    atomicOr(&s_row_fb_mask[ltok], (1u << local) | (1u << (local + 16)));
                    thread_fb = true;
                }
                partial[0][pe] = val;
            } else {
                float final_v = val;
                float f_eb    = eb_hot;
                if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
                    if (in_range && ok_mx) {
                        const float addend = volta_epilogue_addend(epilogue, row, token0 + ltok);
                        final_v            = val + addend;
                        f_eb += (2.0f * 5.9604645e-8f) * (fabsf(val) + fabsf(addend));
                    }
                }
                const bool act     = in_range && ok_mx;
                const bool wf_hard = volta_warp_needs_fb<32>(act, final_v, f_eb);
                const bool hard_fb = (in_range && !ok_mx) || wf_hard;
                if (__builtin_expect(hard_fb, false)) {
                    atomicOr(&s_row_fb_mask[ltok], 1u << local);
                    thread_fb = true;
                }
                partial[0][pe] = final_v;
            }
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        if constexpr (Paired && std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
            for (int e = warp; e < tokens * 16; e += Warps) {
                const int ltok  = e >> 4;
                const int local = e & 15;
                if ((s_row_fb_mask[ltok] & (1u << local)) == 0u) continue;
                const int g_row = volta_qpn_row<true>(local, p.rows);
                const int u_row = volta_qpn_row<true>(local + 16, p.rows);
                float value     = 0.f;
                if (g_row < p.rows / 2) {
                    value = volta_fallback_swiglu_f64(p, g_row, u_row, token0 + ltok);
                }
                if (lane == 0) partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = value;
            }
        } else {
            for (int e = warp; e < tokens * 32; e += Warps) {
                const int ltok  = e >> 5;
                const int local = e & 31;
                if ((s_row_fb_mask[ltok] & (1u << local)) == 0u) continue;
                const int row = volta_qpn_row<Paired>(local, p.rows);
                float value   = 0.f;
                if (row < p.rows) {
                    const double ex_a = (!Paired && volta_epilogue_has_addend_v<Epilogue>)
                                            ? static_cast<double>(volta_epilogue_addend(
                                                  epilogue, row, token0 + ltok))
                                            : 0.0;
                    value = volta_fallback_dot_f64(p, row, token0 + ltok, ex_a);
                }
                if (lane == 0) partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)] = value;
            }
        }
        __syncthreads();
    }

    for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int token = token0 + ltok;
        const int row   = volta_qpn_row<Paired>(local, p.rows);
        if constexpr (Paired) {
            if (local < 16 && row < p.rows / 2) {
                if constexpr (std::is_same_v<Epilogue, SwiGluPairEpilogue>) {
                    if ((s_row_fb_mask[ltok] & (1u << local)) != 0u) {
                        output.store(row, token,
                                     partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
                    } else {
                        epilogue.apply_pair(
                            output, row, token,
                            partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                            partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
                    }
                } else {
                    epilogue.apply_pair(
                        output, row, token,
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
                }
            }
        } else if (row < p.rows) {
            if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
                output.store(row, token,
                             partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]);
            } else {
                output.store(
                    row, token,
                    epilogue.apply(row, token,
                                   partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)]));
            }
        }
    }
}

// Split-K VoltaQpn kernel for narrow-N, wide-K decode/verify shapes (e.g. N=2048, K=4096, T<=8)
// where N/32 = 64 CTAs under-fills V100's 80 SMs. Splits K across SplitK CTAs (4x -> 256 CTAs)
// so all 80 SMs stay saturated in a single wave, writing tiny L2-resident FP32 partials.
template <int Warps, int SplitK, class Operands>
__global__ __launch_bounds__(Warps * 32, (16 / Warps) > 0 ? (16 / Warps) : 1) void
volta_direct_qpn_splitk(Operands p, float* __restrict__ partials,
                        unsigned* __restrict__ split_max, float* __restrict__ split_meta) {
    static_assert(volta_packed_v<Operands> && !volta_nvfp4_v<Operands>);
    constexpr int Threads = Warps * 32;
    __shared__ float partial[Warps][8 * 32];
    __shared__ float s_wsq[Warps][32];
    __shared__ unsigned s_max[8];
    __shared__ float s_xsq[8];
    __shared__ float s_xerr_l1[8];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int split  = int(blockIdx.z);
    const int tokens = p.tokens;
    const auto* x    = p.x;

    const int chunks      = p.k / 16;
    const int total_warps = SplitK * Warps;
    const int base_c      = chunks / total_warps;
    const int rem_c       = chunks % total_warps;
    if (blockIdx.x == 0) {
        const int w0            = split * Warps;
        const int w1            = w0 + Warps;
        const int split_k_begin = (w0 * base_c + (w0 < rem_c ? w0 : rem_c)) * 16;
        const int split_k_end   = (w1 * base_c + (w1 < rem_c ? w1 : rem_c)) * 16;
        volta_scan_scaled64_slice_block<Threads>(x, p.k, split_k_begin, split_k_end, tokens, s_max,
                                                 s_xsq, s_xerr_l1);
    }

    const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
    const int safe_row   = min(weight_row, p.rows - 1);
    float c[8]           = {};
    float w_sq           = 0.0f;

    const int global_warp        = split * Warps + warp;
    const int begin              = global_warp * base_c + (global_warp < rem_c ? global_warp : rem_c);
    const int end                = begin + base_c + (global_warp < rem_c ? 1 : 0);
    const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);

    auto consume_bf16 = [&](int group, const half2 (&b)[8], float (&dst)[8]) {
        const auto* bv = reinterpret_cast<const unsigned*>(b);
        uint4 raw[2]   = {};
        if (r < tokens) {
            const auto* source = x + std::int64_t(r) * p.k + group * 16;
            raw[0] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                __ldg(reinterpret_cast<const uint4*>(source)));
            raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(
                __ldg(reinterpret_cast<const uint4*>(source + 8)));
        }
        const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float in[8]{};
            volta_qpn_mma(in, av[h * 4 + 0], av[h * 4 + 1], bv[h * 4 + 0], bv[h * 4 + 1]);
            volta_qpn_mma(in, av[h * 4 + 2], av[h * 4 + 3], bv[h * 4 + 2], bv[h * 4 + 3]);
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] += in[i];
        }
    };

    constexpr int kBatch = 4;
    const auto* cp =
        reinterpret_cast<const uint4*>(p.codes) + tile_base + std::int64_t(begin) * 32;
    unsigned weight_nan = 0u;
    unsigned w_or       = 0u;
    bool has_partial    = false;
    int cb              = begin;
    for (; cb + kBatch <= end; cb += kBatch) {
        uint4 cw[kBatch];
#pragma unroll
        for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
        half2 w_sq_a = __float2half2_rn(0.0f);
        half2 w_sq_b = __float2half2_rn(0.0f);
#pragma unroll
        for (int u = 0; u < kBatch; ++u) {
            w_or |= cw[u].x | cw[u].y | cw[u].z | cw[u].w;
            half2 b[8];
            volta_decode_fp8_u4_track_nan(cw[u], b, weight_nan);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
            }
            consume_bf16(cb + u, b, c);
        }
        if (cb + kBatch < end) {
            if (!has_partial) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial[warp][i * 32 + lane] = c[i];
                    c[i]                         = 0.0f;
                }
                has_partial = true;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    partial[warp][i * 32 + lane] += c[i];
                    c[i] = 0.0f;
                }
            }
        }
        const float2 wa = __half22float2(w_sq_a);
        const float2 wb = __half22float2(w_sq_b);
        w_sq += (wa.x + wa.y) + (wb.x + wb.y);
        cp += kBatch * 32;
    }
    if (cb < end) {
        half2 w_sq_a = __float2half2_rn(0.0f);
        half2 w_sq_b = __float2half2_rn(0.0f);
        for (; cb < end; ++cb) {
            const uint4 cwu = __ldcs(cp);
            w_or |= cwu.x | cwu.y | cwu.z | cwu.w;
            half2 b[8];
            volta_decode_fp8_u4_track_nan(cwu, b, weight_nan);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w_sq_a = __hfma2(b[2 * i], b[2 * i], w_sq_a);
                w_sq_b = __hfma2(b[2 * i + 1], b[2 * i + 1], w_sq_b);
            }
            consume_bf16(cb, b, c);
            cp += 32;
        }
        const float2 wa = __half22float2(w_sq_a);
        const float2 wb = __half22float2(w_sq_b);
        w_sq += (wa.x + wa.y) + (wb.x + wb.y);
    }
    if (has_partial) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] += partial[warp][i * 32 + lane];
    }
    __syncwarp();
    const unsigned w_nz = w_or & 0x7f7f7f7fu;
    w_sq = 1.009f * w_sq + (w_nz != 0u ? (float(end - begin) * 4.85e-7f) : 0.0f);
    if (__builtin_expect(__any_sync(0xffffffffu, (weight_nan & 0x80808080u) != 0u), false)) {
        volta_qpn_propagate_fp8_nan_1(weight_nan, lane, qp, c);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        partial[warp][token * 32 + volta_qpn_partial_col(token, qp * 8 + col)] = c[i];
    }
    // Exact 1-row E6M2 round-up w_sq (32 bytes/block -> <= 8,192 B across 4 splits for N<=2048).
    s_wsq[warp][qp * 8 + r] = w_sq;
    __syncthreads();

    if (threadIdx.x < 32) {
        float wsq = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) wsq += s_wsq[w][threadIdx.x];
        auto* split_wsq = reinterpret_cast<std::uint8_t*>(split_meta);
        split_wsq[(split * int(gridDim.x) + int(blockIdx.x)) * 32 + int(threadIdx.x)] =
            volta_wsq_to_e6m2_ru(wsq);
    }
    if (blockIdx.x == 0 && int(threadIdx.x) < tokens) {
        const int idx     = split * tokens + int(threadIdx.x);
        float* split_xsq  = reinterpret_cast<float*>(split_max + SplitK * tokens);
        float* split_xerr = split_xsq + SplitK * tokens;
        split_max[idx]    = s_max[threadIdx.x];
        split_xsq[idx]    = s_xsq[threadIdx.x];
        split_xerr[idx]   = s_xerr_l1[threadIdx.x];
    }

    for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
        const int local = e & 31;
        const int token = e >> 5;
        const int row   = int(blockIdx.x) * 32 + local;
        if (row < p.rows) {
            const int pe = token * 32 + volta_qpn_partial_col(token, local);
            float value;
            if constexpr (Warps == 4) {
                value = (partial[0][pe] + partial[1][pe]) + (partial[2][pe] + partial[3][pe]);
            } else {
                value = 0.f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) value += partial[w][pe];
            }
            partials[(std::int64_t(split) * tokens + token) * p.rows + row] = value;
        }
    }
}

template <int Warps, int SplitK, class Operands, class Output, class Epilogue>
__global__ __launch_bounds__(128, 4) void volta_direct_qpn_splitk_reduce(
    Operands p, const float* __restrict__ partials, const unsigned* __restrict__ split_max,
    const float* __restrict__ split_meta, Output output, Epilogue epilogue) {
    const int tid    = int(threadIdx.x);
    const int tokens = p.tokens;
    const int token  = int(blockIdx.y) * 4 + (tid >> 5);
    if (token >= tokens) return;
    const int local     = tid & 31;
    const int row       = int(blockIdx.x) * 32 + local;
    const bool in_range = row < p.rows;

    const float* split_xsq  = reinterpret_cast<const float*>(split_max + SplitK * tokens);
    const float* split_xerr = split_xsq + SplitK * tokens;
    unsigned mx             = 0u;
    float x_sq_tot          = 0.0f;
    float err_l1_tot        = 0.0f;
#pragma unroll
    for (int s = 0; s < SplitK; ++s) {
        const int idx = s * tokens + token;
        mx            = max(mx, __ldg(split_max + idx));
        x_sq_tot += __ldg(split_xsq + idx);
        err_l1_tot += __ldg(split_xerr + idx);
    }
    const auto* split_wsq = reinterpret_cast<const std::uint8_t*>(split_meta);
    float w_sq_tot        = 0.0f;
#pragma unroll
    for (int s = 0; s < SplitK; ++s) {
        const int block_idx = s * int(gridDim.x) + int(blockIdx.x);
        w_sq_tot += volta_e6m2_to_f32(__ldg(split_wsq + block_idx * 32 + local));
    }

    constexpr int kTotalWarps     = SplitK * Warps;
    const int max_chunks_per_warp = (p.k / 16 + kTotalWarps - 1) / kTotalWarps;
    const int blocks_per_warp     = (max_chunks_per_warp + 3) / 4;
    const int warp_tree_u         = (Warps == 4) ? 2 : Warps;
    const int split_tree_u        = (SplitK == 4) ? 2 : SplitK;
    // 3-level alignment-aware bound: k=8 inner (2 HMMA steps -> <= 14u) -> 4-chunk block (<= 7u)
    // -> partial[warp] blocks (<= blocks_per_warp) + warp_tree + split_tree + 2u safety.
    const float l2_err_coeff = static_cast<float>(
        volta_hmma_chain_err_coeff(2, 7 + blocks_per_warp + warp_tree_u + split_tree_u, 2));

    float final_v  = 0.f;
    float eb_full  = 0.f;
    const bool act = in_range && (mx < 0x4480u);
    if (act) {
        float value;
        if constexpr (SplitK == 4) {
            const std::int64_t stride = std::int64_t(tokens) * p.rows;
            const std::int64_t base   = std::int64_t(token) * p.rows + row;
            const float p0            = partials[base];
            const float p1            = partials[base + stride];
            const float p2            = partials[base + 2 * stride];
            const float p3            = partials[base + 3 * stride];
            value                     = (p0 + p1) + (p2 + p3);
        } else {
            value = 0.f;
#pragma unroll
            for (int s = 0; s < SplitK; ++s)
                value += partials[(std::int64_t(s) * tokens + token) * p.rows + row];
        }
        const float raw_acc  = value;
        const float wf       = volta_weight_factor(p, row);
        value                = volta_apply_scales_safe(value, 4.0f, wf);
        const float wf_abs   = fabsf(wf);
        const float w_l2     = sqrtf(w_sq_tot);
        const float xw_l2    = sqrtf(x_sq_tot) * w_l2;
        const bool l2_bad    = !isfinite(xw_l2) || !isfinite(w_l2) ||
                               (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
        const float under_eb = volta_scaled64_under_eb(err_l1_tot, w_l2, wf_abs, 448.0f);
        const float raw_eb   = l2_bad ? __uint_as_float(0x7f800000u)
                                      : (l2_err_coeff * (4.0f * xw_l2 * wf_abs) + under_eb +
                                         (2.0f * 5.9604645e-8f) * fabsf(value));
        const bool nz_sup    = (x_sq_tot > 0.0f && w_sq_tot > 0.0f) ||
                               (err_l1_tot > 0.0f && w_sq_tot > 0.0f);
        eb_full              = volta_guard_proj_underflow(value, raw_acc, wf, nz_sup, raw_eb);
        final_v = value;
        if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
            const float addend = volta_epilogue_addend(epilogue, row, token);
            final_v            = value + addend;
            eb_full += (2.0f * 5.9604645e-8f) * (fabsf(value) + fabsf(addend));
        }
    }
    const bool wf_fb   = volta_warp_needs_fb<32>(act, final_v, eb_full);
    const bool need_fb = (in_range && mx >= 0x4480u) || wf_fb;
    unsigned fb_mask = __ballot_sync(0xffffffffu, need_fb);
    if (__builtin_expect(fb_mask != 0u, false)) {
        while (fb_mask != 0u) {
            const int fb_lane = __ffs(fb_mask) - 1;
            fb_mask &= fb_mask - 1u;
            const int fb_row  = int(blockIdx.x) * 32 + fb_lane;
            const double ex_a = volta_epilogue_has_addend_v<Epilogue>
                                    ? static_cast<double>(
                                          volta_epilogue_addend(epilogue, fb_row, token))
                                    : 0.0;
            const float exact_v = volta_fallback_dot_f64(p, fb_row, token, ex_a);
            if (local == fb_lane) final_v = exact_v;
        }
    }
    if (in_range) {
        if constexpr (volta_epilogue_has_addend_v<Epilogue>)
            output.store(row, token, final_v);
        else
            output.store(row, token, epilogue.apply(row, token, final_v));
    }
}

} // namespace ninfer::ops::detail
