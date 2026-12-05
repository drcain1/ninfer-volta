#pragma once

#include "core/device.h"
#include "ninfer/ops/volta_fused.h"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/kv_cache/context_materialize/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::context_kv {

// Native Volta W8 QPN projection for DFlash2 context KV materialization (K=5120, N=1024 x 10).
// Grid: (1024 / 32, ceil(columns / (Tiles * 8)), 10) covering all 5 layers' K and V projections.
// Supports both RowSplit (Prepacked=false) and load-time coalesced VoltaQpn (Prepacked=true),
// with optional GroupMajor FP16 staged activations (UseGm=true).
template <int Hidden, int KVHeads, int Tiles, bool Prepacked, bool UseGm>
__global__ __launch_bounds__(128, (Tiles == 1 && UseGm) ? 8 : 4) void context_kv_volta_qpn_kernel(
    const __nv_bfloat16* __restrict__ hidden, const uint4* __restrict__ gm_hidden,
    const int* __restrict__ positions, const int* __restrict__ counts,
    const int* __restrict__ token_to_seq, DeviceLayers layers, float* __restrict__ key_scratch,
    int width, int batch, int min_count, int max_count) {
    constexpr int K         = Hidden;
    constexpr int kGroupK   = 32;
    constexpr int kGroups   = K / kGroupK; // 160
    constexpr int kSplitK   = 4;
    constexpr int kBlk      = 4; // 4 groups = 128 code bytes + 8 scale bytes per lane
    constexpr int kBlocks   = kGroups / kBlk; // 40
    constexpr int kColsCta  = 32;
    constexpr int kRowsTile = 8;
    static_assert(kGroups % (kSplitK * kBlk) == 0);

    __shared__ float cs[kSplitK][Tiles * kRowsTile * kColsCta];

    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int job         = static_cast<int>(blockIdx.z);
    const int layer_index = job >> 1;
    const bool is_value   = (job & 1) != 0;
    const auto layer      = layers.layer[layer_index];
    const int col         = static_cast<int>(blockIdx.x) * kColsCta + qp * 8 + r;
    const int columns     = max_count * batch;
    const int col_base    = static_cast<int>(blockIdx.y) * (Tiles * kRowsTile);

    // Resolve each tile's physical source column once before the K-loop so inert
    // columns (beyond counts[request]) are never dereferenced.
    int phys_col[Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int packed = col_base + tile * kRowsTile + r;
        int src          = -1;
        if (packed < columns) {
            if (token_to_seq) {
                src = packed;
            } else {
                const int c   = context_column(packed, width, max_count);
                const int req = c / width;
                const int cnt = counts[req];
                if (cnt >= min_count && cnt <= max_count && (c % width) < cnt) src = c;
            }
        }
        phys_col[tile] = src;
    }

    float c[Tiles][8];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c[tile][i] = 0.0f;
    }

    const int b0     = warp * (kBlocks / kSplitK);
    const int bend   = b0 + (kBlocks / kSplitK);
    const half2 bias = __half2half2(__ushort_as_half(0x6480)); // 1152.0f
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    const auto* codes_u4 =
        reinterpret_cast<const uint4*>(is_value ? layer.value_codes : layer.key_codes) +
        static_cast<std::int64_t>(blockIdx.x) * kBlocks * 256 + lane;
    const auto* scales_u2 =
        reinterpret_cast<const uint2*>(is_value ? layer.value_scales : layer.key_scales) +
        static_cast<std::int64_t>(blockIdx.x) * kBlocks * 32 + lane;
    const std::uint8_t* crow =
        (is_value ? layer.value_codes : layer.key_codes) + static_cast<std::int64_t>(col) * K;
    const std::uint16_t* srow =
        reinterpret_cast<const std::uint16_t*>(is_value ? layer.value_scales : layer.key_scales) +
        static_cast<std::int64_t>(col) * kGroups;

    for (int b = b0; b < bend; ++b) {
        const int gb = b * kBlk;
        if constexpr (Prepacked) {
            const std::int64_t cbase = static_cast<std::int64_t>(b) * 256;
#pragma unroll
            for (int s = 0; s < 2 * kBlk; ++s) cw[s] = __ldcs(codes_u4 + cbase + s * 32);
            const uint2 sc_pack = __ldcs(scales_u2 + static_cast<std::int64_t>(b) * 32);
            const auto* sc      = reinterpret_cast<const std::uint16_t*>(&sc_pack);
#pragma unroll
            for (int e = 0; e < kBlk; ++e) scv[e] = sc[e];
        } else {
#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const std::uint8_t* p = crow + static_cast<std::int64_t>(gb + e) * kGroupK;
                cw[2 * e]             = __ldg(reinterpret_cast<const uint4*>(p));
                cw[2 * e + 1]         = __ldg(reinterpret_cast<const uint4*>(p + 16));
            }
            const uint2 sc_pack = __ldg(reinterpret_cast<const uint2*>(srow + gb));
            const auto* sc      = reinterpret_cast<const std::uint16_t*>(&sc_pack);
#pragma unroll
            for (int e = 0; e < kBlk; ++e) scv[e] = sc[e];
        }

#pragma unroll
        for (int e = 0; e < kBlk; ++e) {
            const int g                  = gb + e;
            const half2 sc2              = __half2half2(__ushort_as_half(scv[e]));
            const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                            cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                            cw[2 * e + 1].z, cw[2 * e + 1].w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const std::uint32_t w0 = words[2 * u] ^ 0x80808080u;
                const std::uint32_t w1 = words[2 * u + 1] ^ 0x80808080u;
                half2 bv_h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t src = (j < 2) ? w0 : w1;
                    const int shift         = (j & 1) * 16;
                    const std::uint32_t bits =
                        (((src >> shift) & 0xffu) | (((src >> shift) & 0xff00u) << 8)) |
                        0x64006400u;
                    bv_h[j] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias), sc2);
                }
                const auto* bv = reinterpret_cast<const unsigned*>(bv_h);
                if constexpr (UseGm) {
                    const int group16 = g * 2 + (u >> 1);
                    const int khalf   = u & 1;
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                        if (phys_col[tile] >= 0) {
                            const std::int64_t idx =
                                ((static_cast<std::int64_t>(group16) * Tiles + tile) * 2 + khalf) *
                                    8 +
                                r;
                            raw = __ldg(gm_hidden + idx);
                        }
                        const auto* av = reinterpret_cast<const unsigned*>(&raw);
                        volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                        volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
                    }
                } else {
                    const int kbase = g * kGroupK + u * 8;
#pragma unroll
                    for (int tile = 0; tile < Tiles; ++tile) {
                        half2 a[4];
                        if (phys_col[tile] >= 0) {
                            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                                hidden + static_cast<std::int64_t>(phys_col[tile]) * K + kbase));
                            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 fv = __bfloat1622float2(pairs[j]);
                                a[j]            = __floats2half2_rn(fv.x, fv.y);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) a[j] = __half2half2(__ushort_as_half(0));
                        }
                        const auto* av = reinterpret_cast<const unsigned*>(a);
                        volta_qpn_mma(c[tile], av[0], av[1], bv[0], bv[1]);
                        volta_qpn_mma(c[tile], av[2], av[3], bv[2], bv[3]);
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
            const int cl    = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            cs[warp][(tile * kRowsTile + token) * kColsCta + qp * 8 + cl] = c[tile][i];
        }
    }
    __syncthreads();

    const MaterializeProjectionEpilogue<KVHeads> epilogue{
        layer,       positions, counts, token_to_seq, layer.offsets, key_scratch,
        layer_index, width,     batch,  min_count,    max_count,     is_value,
    };
    const int tile_cols = min(Tiles * kRowsTile, columns - col_base);
    for (int e = tid; e < tile_cols * kColsCta; e += kSplitK * 32) {
        const int packed = col_base + (e / kColsCta);
        const int row    = static_cast<int>(blockIdx.x) * kColsCta + (e % kColsCta);
        const float val  = cs[0][e] + cs[1][e] + cs[2][e] + cs[3][e];
        epilogue.store(row, packed, val);
    }
}

} // namespace ninfer::ops::detail::context_kv
