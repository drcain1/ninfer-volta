#pragma once

#include "targets/v100/attention/core/volta_mma.cuh"

#include <cuda_runtime.h>

namespace ninfer::ops::v100_attn {

// Exact normalized Sylvester D=256 Hadamard transform across 32 lanes (8 contiguous floats/lane).
// Bit-exact butterfly ordering with Wave 1 kv_cache.cu and pure-CPU reference_hadamard_d256_f64.
__device__ __forceinline__ void hadamard_d256_warp_contiguous(float (&values)[8], int lane) {
    constexpr unsigned kFull = 0xffffffffU;
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int i = 0; i < span; ++i) {
                const float lo          = values[base + i];
                const float hi          = values[base + i + span];
                values[base + i]        = __fadd_rn(lo, hi);
                values[base + i + span] = __fsub_rn(lo, hi);
            }
        }
    }
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int col = 0; col < 8; ++col) {
            const float val  = values[col];
            const float peer = __shfl_xor_sync(kFull, val, stride);
            values[col]      = (lane & stride) == 0 ? __fadd_rn(val, peer) : __fsub_rn(peer, val);
        }
    }
#pragma unroll
    for (float& x : values) { x = __fmul_rn(x, 0x1p-4F); }
}

// Normalized Sylvester D=256 Hadamard across 32 lanes (8 strided floats/lane: idx = col*32 + lane).
__device__ __forceinline__ void hadamard_d256_warp_strided(float (&values)[8], int lane) {
    constexpr unsigned kFull = 0xffffffffU;
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int col = 0; col < 8; ++col) {
            const float val  = values[col];
            const float peer = __shfl_xor_sync(kFull, val, stride);
            values[col]      = (lane & stride) == 0 ? __fadd_rn(val, peer) : __fsub_rn(peer, val);
        }
    }
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int i = 0; i < span; ++i) {
                const float lo          = values[base + i];
                const float hi          = values[base + i + span];
                values[base + i]        = __fadd_rn(lo, hi);
                values[base + i + span] = __fsub_rn(lo, hi);
            }
        }
    }
#pragma unroll
    for (float& x : values) { x = __fmul_rn(x, 0x1p-4F); }
}

// Exact FP64 Sylvester D=256 Hadamard across 32 lanes (8 strided doubles/lane: col*32 + lane).
__device__ __forceinline__ void hadamard_d256_warp_strided_f64(double (&values)[8], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int col = 0; col < 8; ++col) {
            const double val  = values[col];
            const double peer = shfl_xor_f64(val, stride);
            values[col]       = (lane & stride) == 0 ? (val + peer) : (peer - val);
        }
    }
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int i = 0; i < span; ++i) {
                const double lo         = values[base + i];
                const double hi         = values[base + i + span];
                values[base + i]        = lo + hi;
                values[base + i + span] = lo - hi;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { values[i] *= 0.0625; }
}

// Exact normalized Sylvester D=128 Hadamard across 32 lanes (4 contiguous floats/lane).
__device__ __forceinline__ void hadamard_d128_warp_contiguous(float (&x)[4], int lane) {
#pragma unroll
    for (int step = 1; step < 4; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((i & step) == 0) {
                const float lo = x[i];
                const float hi = x[i + step];
                x[i]           = lo + hi;
                x[i + step]    = lo - hi;
            }
        }
    }
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffU, x[i], step);
            x[i]             = (lane & step) ? (peer - x[i]) : (peer + x[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { x[i] *= 0.08838834764831845F; }
}

} // namespace ninfer::ops::v100_attn
