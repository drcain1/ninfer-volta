#pragma once

#include "core/device.h"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/kv_cache/context_materialize/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::context_kv {

// Native Volta W8 QPN projection for DFlash2 context KV materialization (K=5120, N=1024 x 10).
// Grid: (1024 / 32, 1, 10) = 320 CTAs covering all 5 layers' K and V projections in one launch.
template <int Tiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 4 : 2) void context_kv_volta_qpn_kernel(
    const __nv_bfloat16* __restrict__ hidden, const int* __restrict__ positions,
    const int* __restrict__ counts, const std::int64_t* __restrict__ offsets, DeviceLayers layers,
    float* __restrict__ key_scratch, int width, int batch, int min_count, int max_count) {
    constexpr int K          = 5120;
    constexpr int kGroupK    = 32;
    constexpr int kGroups    = K / kGroupK; // 160
    constexpr int kSplitK    = 4;
    constexpr int kBlk       = 4; // 4 groups = 128 code bytes + 8 scale bytes per lane
    constexpr int kColsCta   = 32;
    constexpr int kRowsTile  = 8;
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

    const std::uint8_t* crow =
        (is_value ? layer.value_codes : layer.key_codes) + static_cast<std::int64_t>(col) * K;
    const std::uint16_t* srow =
        reinterpret_cast<const std::uint16_t*>(is_value ? layer.value_scales : layer.key_scales) +
        static_cast<std::int64_t>(col) * kGroups;

    // Resolve each tile's physical source column once before the K-loop so inert
    // columns (beyond counts[request]) are never dereferenced.
    int phys_col[Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const int packed = tile * kRowsTile + r;
        int src          = -1;
        if (packed < columns) {
            const int c   = context_column(packed, width, max_count);
            const int req = c / width;
            const int cnt = counts[req];
            if (cnt >= min_count && cnt <= max_count && (c % width) < cnt) src = c;
        }
        phys_col[tile] = src;
    }

    float c[Tiles][8];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) c[tile][i] = 0.0f;
    }

    const int g0     = warp * (kGroups / kSplitK);
    const int gend   = g0 + (kGroups / kSplitK);
    const half2 bias = __half2half2(__ushort_as_half(0x6480)); // 1152.0f
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    for (int gb = g0; gb < gend; gb += kBlk) {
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

#pragma unroll
        for (int e = 0; e < kBlk; ++e) {
            const int g        = gb + e;
            const float sc_own = __half2float(__ushort_as_half(scv[e]));
            const int qp_base  = (qp << 2) | (lane & 2);
            const float sc_cl0 = __shfl_sync(0xffffffffu, sc_own, qp_base);
            const float sc_cl1 = __shfl_sync(0xffffffffu, sc_own, qp_base | 1);
            const float sc_cl4 = __shfl_sync(0xffffffffu, sc_own, qp_base | 16);
            const float sc_cl5 = __shfl_sync(0xffffffffu, sc_own, qp_base | 17);
            float grp_c[Tiles][8];
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
                for (int i = 0; i < 8; ++i) grp_c[tile][i] = 0.0f;
            }
            const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                            cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                            cw[2 * e + 1].z, cw[2 * e + 1].w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const std::uint32_t w0 = words[2 * u] ^ 0x80808080u;
                const std::uint32_t w1 = words[2 * u + 1] ^ 0x80808080u;
                half2 b[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t src = (j < 2) ? w0 : w1;
                    const int shift         = (j & 1) * 16;
                    const std::uint32_t bits =
                        (((src >> shift) & 0xffu) | (((src >> shift) & 0xff00u) << 8)) |
                        0x64006400u;
                    b[j] = __hsub2(*reinterpret_cast<const half2*>(&bits), bias);
                }
                const auto* bv  = reinterpret_cast<const unsigned*>(b);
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
                    volta_qpn_mma(grp_c[tile], av[0], av[1], bv[0], bv[1]);
                    volta_qpn_mma(grp_c[tile], av[2], av[3], bv[2], bv[3]);
                }
            }
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                c[tile][0] = fmaf(grp_c[tile][0], sc_cl0, c[tile][0]);
                c[tile][1] = fmaf(grp_c[tile][1], sc_cl1, c[tile][1]);
                c[tile][2] = fmaf(grp_c[tile][2], sc_cl0, c[tile][2]);
                c[tile][3] = fmaf(grp_c[tile][3], sc_cl1, c[tile][3]);
                c[tile][4] = fmaf(grp_c[tile][4], sc_cl4, c[tile][4]);
                c[tile][5] = fmaf(grp_c[tile][5], sc_cl5, c[tile][5]);
                c[tile][6] = fmaf(grp_c[tile][6], sc_cl4, c[tile][6]);
                c[tile][7] = fmaf(grp_c[tile][7], sc_cl5, c[tile][7]);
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

    const MaterializeProjectionEpilogue epilogue{
        layer, positions, counts,    offsets,   key_scratch, layer_index,
        width, batch,     min_count, max_count, is_value,
    };
    for (int e = tid; e < columns * kColsCta; e += kSplitK * 32) {
        const int packed = e / kColsCta;
        const int row    = static_cast<int>(blockIdx.x) * kColsCta + (e % kColsCta);
        const float val  = cs[0][e] + cs[1][e] + cs[2][e] + cs[3][e];
        epilogue.store(row, packed, val);
    }
}

} // namespace ninfer::ops::detail::context_kv
