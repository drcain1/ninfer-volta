#pragma once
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

template <int Tiles, int Warps, int Accumulators, bool Paired, class Operands, class Output,
          class Epilogue>
__global__ __launch_bounds__(Warps * 32, (16 / Warps) > 0 ? (16 / Warps) : 1) void
volta_prepared_qpn(Operands p, Output output, Epilogue epilogue,
                   VoltaPreparedActivation prepared) {
    constexpr int Threads = Warps * 32;
    __shared__ float partial[Warps][Tiles * 8 * 32];
    __shared__ float s_peak[Warps][Tiles][4];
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

    bool thread_fb = false;
    {
        const int weight_row            = volta_qpn_row<Paired>(qp * 8 + r, p.rows);
        const int safe_row              = min(weight_row, p.rows - 1);
        float c[Tiles][Accumulators][8] = {};
        float c_peak[Tiles]             = {};
        if constexpr (volta_packed_v<Operands>) {
            const int chunks             = p.k / 16;
            const int base_c             = chunks / Warps;
            const int rem_c              = chunks % Warps;
            const int begin              = warp * base_c + (warp < rem_c ? warp : rem_c);
            const int end                = begin + base_c + (warp < rem_c ? 1 : 0);
            const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);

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
                        const float m0 = fmaxf(fmaxf(fabsf(c[tile][a][0]), fabsf(c[tile][a][1])),
                                               fmaxf(fabsf(c[tile][a][2]), fabsf(c[tile][a][3])));
                        const float m1 = fmaxf(fmaxf(fabsf(c[tile][a][4]), fabsf(c[tile][a][5])),
                                               fmaxf(fabsf(c[tile][a][6]), fabsf(c[tile][a][7])));
                        c_peak[tile]   = fmaxf(c_peak[tile], fmaxf(m0, m1));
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
            float qp_peak = c_peak[tile];
            qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 1));
            qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 2));
            qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 16));
            if ((lane & 19) == 0) s_peak[warp][tile][qp] = qp_peak;
        }
        __syncthreads();
        for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
            const int ltok   = e >> 5;
            const int local  = e & 31;
            const int pe     = ltok * 32 + volta_qpn_partial_col(ltok, local);
            float value      = 0;
            float peak_sum   = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                value += partial[w][pe];
                peak_sum += s_peak[w][ltok >> 3][local >> 3];
            }
            const int row    = volta_qpn_row<Paired>(local, p.rows);
            const auto& tile = prepared.tiles[token0 + ltok];
            const bool act   = (row < p.rows) && !tile.fallback;
            float out_val    = 0.f;
            float eb_proj    = 0.f;
            if (act) {
                const float inv = volta_inverse_scale(tile.scale);
                const float wf  = volta_weight_factor(p, row);
                if (__builtin_expect(tile.residuals.count != 0u, false)) {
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
                const float peak_out =
                    volta_packed_v<Operands>
                        ? fabsf(volta_apply_scales_safe_256(peak_sum, inv, wf))
                        : fabsf(volta_apply_scales_safe(peak_sum, inv, wf));
                eb_proj = (2.0f * 5.9604645e-8f) *
                          (peak_steps * peak_out +
                           (3.05f * kWMax * fabsf(wf)) * volta_tile_x_l1(tile) + fabsf(out_val));
            }
            if constexpr (Paired) {
                const float u_v     = __shfl_xor_sync(0xffffffffu, out_val, 16);
                const float u_eb    = __shfl_xor_sync(0xffffffffu, eb_proj, 16);
                const bool pair_act = (local < 16) && act;
                float sy = 0.f, seb = 0.f;
                if (pair_act) volta_swiglu_eval_err(out_val, eb_proj, u_v, u_eb, sy, seb);
                const bool fb = volta_warp_needs_fb<16>(pair_act, sy, seb);
                if (__builtin_expect(fb, false)) {
                    atomicOr(&s_row_fb_mask[ltok], (1u << local) | (1u << (local + 16)));
                    thread_fb = true;
                }
                partial[0][pe] = out_val;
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
        for (int e = warp; e < tokens * 32; e += Warps) {
            const int ltok  = e >> 5;
            const int local = e & 31;
            const bool need =
                prepared.tiles[token0 + ltok].fallback || ((s_row_fb_mask[ltok] & (1u << local)) != 0u);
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
        __syncthreads();
    }
    for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int token = token0 + ltok;
        const int row   = volta_qpn_row<Paired>(local, p.rows);
        if (row < p.rows) {
            if constexpr (Paired) {
                if (local < 16)
                    epilogue.apply_pair(
                        output, row, token,
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
            } else if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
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
    __shared__ float s_xsq[Warps][Tiles * 8];
    __shared__ float s_wsq[Warps][32];
    __shared__ unsigned s_max[Warps][Tiles * 8];
    __shared__ unsigned s_row_fb_mask[Tiles * 8];
    __shared__ unsigned s_row_check_mask[Tiles * 8];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int token0 = int(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, p.tokens - token0);
    const auto* x    = p.x + std::int64_t(token0) * p.k;
    if (threadIdx.x < tokens) {
        s_row_fb_mask[threadIdx.x]    = 0u;
        s_row_check_mask[threadIdx.x] = 0u;
    }
#pragma unroll
    for (int i = 0; i < Tiles * 8; ++i) partial[warp][i * 32 + lane] = 0.0f;

    const int chunks              = p.k / 16;
    const int max_chunks_per_warp = (chunks + Warps - 1) / Warps;
    const int m_blocks            = (max_chunks_per_warp + 3) / 4;
    const float err_depth         = float(64 + max(0, m_blocks - 1) + (Warps - 1));
    const float gamma_d =
        (1.02f * err_depth * 5.9604645e-8f) / fmaxf(0.5f, 1.0f - err_depth * 5.9604645e-8f);
    constexpr float kWMax         = volta_nvfp4_v<Operands> ? 2688.0f : 448.0f;

    bool thread_fb = false;
    {
        const int weight_row      = volta_qpn_row<Paired>(qp * 8 + r, p.rows);
        const int safe_row        = min(weight_row, p.rows - 1);
        float c[Tiles][8]         = {};
        float tok_xsq[Tiles]      = {};
        float w_sq                = 0.0f;
        unsigned tok_max[Tiles]   = {};
        unsigned tok_under[Tiles] = {};

        const int base_c             = chunks / Warps;
        const int rem_c              = chunks % Warps;
        const int begin              = warp * base_c + (warp < rem_c ? warp : rem_c);
        const int end                = begin + base_c + (warp < rem_c ? 1 : 0);
        const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);

        auto flush_partial = [&]() {
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int ltok  = tile * 8 + token;
                    partial[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + col)] +=
                        c[tile][i];
                    c[tile][i] = 0.0f;
                }
            }
        };

        auto consume_bf16 = [&](int group, const half2 (&b)[8], bool do_flush) {
            const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 wf = __half22float2(b[i]);
                w_sq            = fmaf(wf.x, wf.x, fmaf(wf.y, wf.y, w_sq));
            }
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                uint4 raw[2]    = {};
                const int token = tile * 8 + r;
                if (token < tokens) {
                    const auto* source = x + std::int64_t(token) * p.k + group * 16;
                    raw[0]             = volta_bf16_u4_to_fp16_u4_scaled64_l2(
                        __ldg(reinterpret_cast<const uint4*>(source)), tok_under[tile],
                        tok_max[tile], tok_xsq[tile]);
                    raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_l2(
                        __ldg(reinterpret_cast<const uint4*>(source + 8)), tok_under[tile],
                        tok_max[tile], tok_xsq[tile]);
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    volta_qpn_mma(c[tile], av[j], av[j + 1], bv[j], bv[j + 1]);
                }
            }
            if (do_flush) flush_partial();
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
                    volta_decode_nvfp4_u2<false>(q2[u], sb[u], b);
                    consume_bf16(cb + u, b, u == kBatch - 1);
                }
                cp += kBatch * 32;
                sp += kBatch * 32;
            }
            for (; cb < end; ++cb) {
                half2 b[8];
                volta_decode_nvfp4_u2<false>(__ldcs(cp), __ldcs(sp), b);
                consume_bf16(cb, b, (cb + 1) == end);
                cp += 32;
                sp += 32;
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
                    consume_bf16(cb + u, b, u == kBatch - 1);
                }
                cp += kBatch * 32;
            }
            for (; cb < end; ++cb) {
                half2 b[8];
                volta_decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
                consume_bf16(cb, b, (cb + 1) == end);
                cp += 32;
            }
            if (__builtin_expect(__any_sync(0xffffffffu, weight_nan != 0u), false)) {
                volta_qpn_propagate_fp8_nan<Tiles>(weight_nan, lane, qp, c);
                flush_partial();
            }
        }

        s_wsq[warp][qp * 8 + r] = w_sq;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            if (qp == 0) {
                s_max[warp][tile * 8 + r] =
                    ((tok_under[tile] & 0x80008000u) != 0u ? 0x10000u : 0u) | tok_max[tile];
                s_xsq[warp][tile * 8 + r] = tok_xsq[tile];
            }
        }
        __syncthreads();

        for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
            const int ltok  = e >> 5;
            const int local = e & 31;
            const int pe    = ltok * 32 + volta_qpn_partial_col(ltok, local);
            float value     = 0.f;
            float x_sq_tot  = 0.f;
            float w_sq_tot  = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                value += partial[w][pe];
                x_sq_tot += s_xsq[w][ltok];
                w_sq_tot += s_wsq[w][local];
            }
            unsigned mx = 0u, any_under = 0u;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                const unsigned packed = s_max[w][ltok];
                mx                    = max(mx, packed & 0xffffu);
                any_under |= (packed & 0x10000u);
            }
            const int row       = volta_qpn_row<Paired>(local, p.rows);
            const bool in_range = row < p.rows;
            const bool ok_mx    = mx < 0x4480u;
            float val           = 0.f;
            float eb_hot        = 0.f;
            if (in_range && ok_mx) {
                const float wf     = volta_weight_factor(p, row);
                val                = volta_apply_scales_safe(value, 4.0f, wf);
                const float wf_abs = fabsf(wf);
                const float xw_l2  = sqrtf(x_sq_tot) * sqrtf(w_sq_tot);
                const bool l2_bad  = !isfinite(xw_l2) ||
                                     (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
                eb_hot = l2_bad ? __uint_as_float(0x7f800000u)
                                : (gamma_d * (4.0f * xw_l2 * wf_abs) +
                                   (2.0f * 5.9604645e-8f) * fabsf(val));
            }
            if constexpr (Paired) {
                const float u_v     = __shfl_xor_sync(0xffffffffu, val, 16);
                const float u_eb    = __shfl_xor_sync(0xffffffffu, eb_hot, 16);
                const bool pair_act = (local < 16) && in_range && ok_mx;
                float sy = 0.f, seb = 0.f;
                if (pair_act) volta_swiglu_eval_err(val, eb_hot, u_v, u_eb, sy, seb);
                const bool wf_hard = volta_warp_needs_fb<16>(pair_act, sy, seb);
                const bool hard_fb = (local < 16 && in_range && !ok_mx) || wf_hard;
                if (__builtin_expect(hard_fb, false)) {
                    atomicOr(&s_row_fb_mask[ltok], (1u << local) | (1u << (local + 16)));
                    thread_fb = true;
                } else if (__builtin_expect(pair_act && any_under != 0u, false)) {
                    atomicOr(&s_row_check_mask[ltok], 1u << local);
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
                } else if (__builtin_expect(act && any_under != 0u, false)) {
                    atomicOr(&s_row_check_mask[ltok], 1u << local);
                    thread_fb = true;
                }
                partial[0][pe] = final_v;
            }
        }
    }

    const bool any_fb = __syncthreads_or(thread_fb) != 0;
    if (__builtin_expect(any_fb, false)) {
        for (int ltok = warp; ltok < tokens; ltok += Warps) {
            const unsigned cmask = s_row_check_mask[ltok];
            if (cmask == 0u) continue;
            float x_l1 = 0.0f, err_l1 = 0.0f;
            volta_scan_scaled64_stats(x + std::int64_t(ltok) * p.k, p.k, x_l1, err_l1);
            const int row         = volta_qpn_row<Paired>(lane, p.rows);
            const bool in_range   = row < p.rows;
            const bool already_fb = (s_row_fb_mask[ltok] & (1u << lane)) != 0u;
            const bool act        = in_range && !already_fb;
            float val             = 0.f;
            float eb_exact        = 0.f;
            if (act) {
                const int pe   = ltok * 32 + volta_qpn_partial_col(ltok, lane);
                val            = partial[0][pe];
                float x_sq_tot = 0.0f;
                float w_sq_tot = 0.0f;
#pragma unroll
                for (int w = 0; w < Warps; ++w) {
                    x_sq_tot += s_xsq[w][ltok];
                    w_sq_tot += s_wsq[w][lane];
                }
                const float wf_abs = fabsf(volta_weight_factor(p, row));
                float mag_val      = fabsf(val);
                float add_err      = 0.f;
                if constexpr (!Paired && volta_epilogue_has_addend_v<Epilogue>) {
                    const float addend = volta_epilogue_addend(epilogue, row, token0 + ltok);
                    mag_val            = fabsf(val) + fabsf(addend);
                    add_err            = (2.0f * 5.9604645e-8f) * (mag_val + fabsf(addend));
                }
                const float xw_l2 = sqrtf(x_sq_tot) * sqrtf(w_sq_tot);
                const bool l2_bad = !isfinite(xw_l2) ||
                                    (x_sq_tot > 0.0f && w_sq_tot > 0.0f && xw_l2 == 0.0f);
                eb_exact = l2_bad ? __uint_as_float(0x7f800000u)
                                  : (gamma_d * (4.0f * xw_l2 * wf_abs) +
                                     (2.0f * 5.9604645e-8f) * mag_val + add_err +
                                     (kWMax * wf_abs) * err_l1);
            }
            if constexpr (Paired) {
                const float u_v     = __shfl_xor_sync(0xffffffffu, val, 16);
                const float u_eb    = __shfl_xor_sync(0xffffffffu, eb_exact, 16);
                const bool pair_act = (lane < 16) && act;
                float sy = 0.f, seb = 0.f;
                if (pair_act) volta_swiglu_eval_err(val, eb_exact, u_v, u_eb, sy, seb);
                if (volta_warp_needs_fb<16>(pair_act, sy, seb)) {
                    atomicOr(&s_row_fb_mask[ltok], (1u << lane) | (1u << (lane + 16)));
                }
            } else {
                if (volta_warp_needs_fb<32>(act, val, eb_exact)) {
                    atomicOr(&s_row_fb_mask[ltok], 1u << lane);
                }
            }
        }
        __syncthreads();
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
        __syncthreads();
    }

    for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
        const int ltok  = e >> 5;
        const int local = e & 31;
        const int token = token0 + ltok;
        const int row   = volta_qpn_row<Paired>(local, p.rows);
        if (row < p.rows) {
            if constexpr (Paired) {
                if (local < 16)
                    epilogue.apply_pair(
                        output, row, token,
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local)],
                        partial[0][ltok * 32 + volta_qpn_partial_col(ltok, local + 16)]);
            } else if constexpr (volta_epilogue_has_addend_v<Epilogue>) {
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
                        unsigned* __restrict__ split_max, float* __restrict__ split_peak) {
    static_assert(volta_packed_v<Operands> && !volta_nvfp4_v<Operands>);
    constexpr int Threads = Warps * 32;
    __shared__ float partial[Warps][8 * 32];
    __shared__ float s_peak[Warps][4];
    __shared__ unsigned s_max[Warps][8];
    __shared__ float s_l1[Warps][8];
    __shared__ float s_err[Warps][8];

    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int split  = int(blockIdx.z);
    const int tokens = p.tokens;
    const auto* x    = p.x;

    const int weight_row = int(blockIdx.x) * 32 + qp * 8 + r;
    const int safe_row   = min(weight_row, p.rows - 1);
    float c[8]           = {};
    float c_peak         = 0.0f;
    unsigned tok_max     = 0u;
    float tok_l1_64      = 0.0f;
    float tok_err_l1     = 0.0f;

    const int chunks             = p.k / 16;
    const int total_warps        = SplitK * Warps;
    const int global_warp        = split * Warps + warp;
    const int base_c             = chunks / total_warps;
    const int rem_c              = chunks % total_warps;
    const int begin              = global_warp * base_c + (global_warp < rem_c ? global_warp : rem_c);
    const int end                = begin + base_c + (global_warp < rem_c ? 1 : 0);
    const std::int64_t tile_base = volta_qpn_tile_base(safe_row, p.k);

    const auto run_k_loop = [&]<bool Track>() {
        auto consume_bf16 = [&](int group, const half2 (&b)[8]) {
            const auto* bv = reinterpret_cast<const unsigned*>(b);
            uint4 raw[2]   = {};
            if (r < tokens) {
                const auto* source = x + std::int64_t(r) * p.k + group * 16;
                const uint4 s0     = __ldg(reinterpret_cast<const uint4*>(source));
                const uint4 s1     = __ldg(reinterpret_cast<const uint4*>(source + 8));
                if constexpr (Track) {
                    raw[0] = volta_bf16_u4_to_fp16_u4_scaled64_stats(s0, tok_max, tok_l1_64,
                                                                      tok_err_l1);
                    raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_stats(s1, tok_max, tok_l1_64,
                                                                      tok_err_l1);
                } else {
                    raw[0] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(s0);
                    raw[1] = volta_bf16_u4_to_fp16_u4_scaled64_notrack(s1);
                }
            }
            const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
            for (int j = 0; j < 8; j += 2) volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
            const float m0 = fmaxf(fmaxf(fabsf(c[0]), fabsf(c[1])),
                                   fmaxf(fabsf(c[2]), fabsf(c[3])));
            const float m1 = fmaxf(fmaxf(fabsf(c[4]), fabsf(c[5])),
                                   fmaxf(fabsf(c[6]), fabsf(c[7])));
            c_peak         = fmaxf(c_peak, fmaxf(m0, m1));
        };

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
                consume_bf16(cb + u, b);
            }
            cp += kBatch * 32;
        }
        for (; cb < end; ++cb) {
            half2 b[8];
            volta_decode_fp8_u4_track_nan(__ldcs(cp), b, weight_nan);
            consume_bf16(cb, b);
            cp += 32;
        }
        volta_qpn_propagate_fp8_nan_1(weight_nan, lane, qp, c);
    };

    if (blockIdx.x == 0)
        run_k_loop.template operator()<true>();
    else
        run_k_loop.template operator()<false>();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        partial[warp][token * 32 + volta_qpn_partial_col(token, qp * 8 + col)] = c[i];
    }
    float qp_peak = c_peak;
    qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 1));
    qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 2));
    qp_peak       = fmaxf(qp_peak, __shfl_xor_sync(0xffffffffu, qp_peak, 16));
    if ((lane & 19) == 0) s_peak[warp][qp] = qp_peak;
    if (blockIdx.x == 0 && qp == 0) {
        s_max[warp][r] = tok_max;
        s_l1[warp][r]  = tok_l1_64;
        s_err[warp][r] = tok_err_l1;
    }
    __syncthreads();

    if (threadIdx.x < 4) {
        float pk = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) pk += s_peak[w][threadIdx.x];
        split_peak[(split * int(gridDim.x) + int(blockIdx.x)) * 4 + int(threadIdx.x)] = pk;
    }
    if (blockIdx.x == 0 && threadIdx.x < tokens) {
        unsigned mx  = 0u;
        float l1_sum = 0.0f;
        float er_sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            mx = max(mx, s_max[w][threadIdx.x]);
            l1_sum += s_l1[w][threadIdx.x];
            er_sum += s_err[w][threadIdx.x];
        }
        const int idx         = split * tokens + int(threadIdx.x);
        float* split_l1       = reinterpret_cast<float*>(split_max + SplitK * tokens);
        float* split_err_l1   = split_l1 + SplitK * tokens;
        split_max[idx]        = mx;
        split_l1[idx]         = l1_sum * (1.001f / 64.0f);
        split_err_l1[idx]     = er_sum * 1.001f;
    }

    for (int e = threadIdx.x; e < tokens * 32; e += Threads) {
        const int local = e & 31;
        const int token = e >> 5;
        const int row   = int(blockIdx.x) * 32 + local;
        if (row < p.rows) {
            const int pe = token * 32 + volta_qpn_partial_col(token, local);
            float value  = 0.f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) value += partial[w][pe];
            partials[(std::int64_t(split) * tokens + token) * p.rows + row] = value;
        }
    }
}

template <int Warps, int SplitK, class Operands, class Output, class Epilogue>
__global__ __launch_bounds__(128, 4) void volta_direct_qpn_splitk_reduce(
    Operands p, const float* __restrict__ partials, const unsigned* __restrict__ split_max,
    const float* __restrict__ split_peak, Output output, Epilogue epilogue) {
    const int tid    = int(threadIdx.x);
    const int tokens = p.tokens;
    const int token  = int(blockIdx.y) * 4 + (tid >> 5);
    if (token >= tokens) return;
    const int local     = tid & 31;
    const int row       = int(blockIdx.x) * 32 + local;
    const bool in_range = row < p.rows;

    const float* split_l1     = reinterpret_cast<const float*>(split_max + SplitK * tokens);
    const float* split_err_l1 = split_l1 + SplitK * tokens;
    unsigned mx               = 0u;
    float x_l1                = 0.0f;
    float err_l1              = 0.0f;
#pragma unroll
    for (int s = 0; s < SplitK; ++s) {
        const int idx = s * tokens + token;
        mx            = max(mx, __ldg(split_max + idx));
        x_l1 += __ldg(split_l1 + idx);
        err_l1 += __ldg(split_err_l1 + idx);
    }
    const int qp_r = local >> 3;
    float peak_sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SplitK; ++s)
        peak_sum += __ldg(split_peak + (s * int(gridDim.x) + int(blockIdx.x)) * 4 + qp_r);

    constexpr int kTotalWarps     = SplitK * Warps;
    const int max_chunks_per_warp = (p.k / 16 + kTotalWarps - 1) / kTotalWarps;
    const float peak_steps        = 4.01f * float(max_chunks_per_warp) + 3.0f;

    float final_v = 0.f;
    float eb_full = 0.f;
    const bool act = in_range && (mx < 0x4480u);
    if (act) {
        float value = 0.f;
#pragma unroll
        for (int s = 0; s < SplitK; ++s)
            value += partials[(std::int64_t(s) * tokens + token) * p.rows + row];
        const float wf     = volta_weight_factor(p, row);
        value              = volta_apply_scales_safe(value, 4.0f, wf);
        const float wf_abs = fabsf(wf);
        eb_full            = (2.0f * 5.9604645e-8f) * wf_abs *
                                 (4.0f * peak_steps * peak_sum + (3.05f * 448.0f) * x_l1) +
                             (448.0f * wf_abs) * err_l1 +
                             (2.0f * 5.9604645e-8f) * fabsf(value);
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
