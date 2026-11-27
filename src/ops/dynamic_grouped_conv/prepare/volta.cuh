#pragma once

#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/dynamic_grouped_conv/operands.h"

namespace ninfer::ops::detail::dynamic_grouped_conv::prepare {

// The fast contraction uses FP16 HMMA. Fall back to FP32 only if a BF16 input
// overflows FP16 range or is non-finite (normal finite BF16 values convert cleanly).
__device__ __forceinline__ uint4 pack_half(uint4 raw, bool& needs_float) {
    uint4 result;
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
    auto* out         = reinterpret_cast<__half2*>(&result);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[i]         = __floats2half2_rn(f.x, f.y);
        needs_float |= !isfinite(f.x) || !isfinite(f.y) || fabsf(f.x) > 65504.0f ||
                       fabsf(f.y) > 65504.0f;
    }
    return result;
}

// Adapted from ninfer-v100-fast de8baafa. Eight warps split K for eight
// coefficient rows, prefetching one coalesced weight tile ahead.
__global__ __launch_bounds__(256,
                             2) void volta_control_projection(const __nv_bfloat16* __restrict__ w,
                                                              const __nv_bfloat16* __restrict__ x,
                                                              float* __restrict__ out, int cols) {
    constexpr int k       = kHidden;
    constexpr int kWarps  = 8;
    constexpr int kTileK  = 64;
    constexpr int kLdsW   = kTileK + 8; // padded half stride to eliminate smem bank conflicts
    constexpr int kMaxCol = 32;
    const int row0        = static_cast<int>(blockIdx.x) * 8;
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int qp          = (lane >> 2) & 3;
    const int b_sel       = qp * 4 + (lane & 3) + ((lane & 16) ? 16 : 0);

    // Coalesced weight loader mapping inside each warp: 8 lanes cover 64 BF16 (128B cache line).
    const int w_r  = lane >> 3;      // 0..3
    const int w_c8 = (lane & 7) * 8; // 0, 8, ..., 56

    union __align__(16) Shared {
        half w_tile[kWarps][8][kLdsW];
        float c_red[kWarps][8][kMaxCol];
    };

    __shared__ Shared sh;

    bool needs_float      = false;
    float d[8]            = {};
    const int total_tiles = k / kTileK;
    const int tile_begin  = (total_tiles * warp) / kWarps;
    const int tile_end    = (total_tiles * (warp + 1)) / kWarps;

    const __nv_bfloat16* w_lo_row = w + static_cast<std::int64_t>(row0 + w_r) * k + w_c8;
    const __nv_bfloat16* w_hi_row = w + static_cast<std::int64_t>(row0 + w_r + 4) * k + w_c8;

    uint4 cur_lo{};
    uint4 cur_hi{};
    if (tile_begin < tile_end) {
        const std::int64_t off0 = static_cast<std::int64_t>(tile_begin) * kTileK;
        cur_lo                  = __ldg(reinterpret_cast<const uint4*>(w_lo_row + off0));
        cur_hi                  = __ldg(reinterpret_cast<const uint4*>(w_hi_row + off0));
    }

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        // Convert current weight tile BF16->FP16 once per element into warp-private smem.
        uint4 h_lo, h_hi;
        h_lo                                                       = pack_half(cur_lo, needs_float);
        h_hi                                                       = pack_half(cur_hi, needs_float);
        *reinterpret_cast<uint4*>(&sh.w_tile[warp][w_r][w_c8])     = h_lo;
        *reinterpret_cast<uint4*>(&sh.w_tile[warp][w_r + 4][w_c8]) = h_hi;
        __syncwarp();

        // Prefetch next K-tile's coalesced weight lines before executing 8 HMMA slices.
        if (tile + 1 < tile_end) {
            const std::int64_t next_off = static_cast<std::int64_t>(tile + 1) * kTileK;
            cur_lo = __ldg(reinterpret_cast<const uint4*>(w_lo_row + next_off));
            cur_hi = __ldg(reinterpret_cast<const uint4*>(w_hi_row + next_off));
        }

        const int k_tile_base = tile * kTileK;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint4 a_h = *reinterpret_cast<const uint4*>(&sh.w_tile[warp][r][ks * 8]);
            const int kk    = k_tile_base + ks * 8;
            uint4 activation{};
            if (b_sel < cols) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + b_sel * k + kk));
                activation      = pack_half(raw, needs_float);
            }
            volta_qpn_mma(d, a_h.x, a_h.y, activation.x, activation.y);
            volta_qpn_mma(d, a_h.z, a_h.w, activation.z, activation.w);
        }
        __syncwarp();
    }

    const bool wide = __syncthreads_or(needs_float);

    const int c_row_lo = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int c_sel    = qp * 4 + (((lane >> 1) & 1) << 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr           = (i & 2) | c_row_lo;
        const int cc           = c_sel + (i & 1) + ((i >> 2) << 4);
        sh.c_red[warp][rr][cc] = d[i];
    }
    __syncthreads();

    for (int e = tid; e < 8 * kMaxCol; e += 256) {
        const int rr  = e & 7;
        const int col = e >> 3;
        if (col < cols) {
            float total = 0.0f;
#pragma unroll
            for (int ww = 0; ww < kWarps; ++ww) { total += sh.c_red[ww][rr][col]; }
            if (wide) {
                total = 0.0f;
                for (int j = 0; j < k; ++j)
                    total = fmaf(__bfloat162float(w[(row0 + rr) * k + j]),
                                 __bfloat162float(x[col * k + j]), total);
            }
            out[row0 + rr + col * kCoefficientRows] = total;
        }
    }
}

} // namespace ninfer::ops::detail::dynamic_grouped_conv::prepare
