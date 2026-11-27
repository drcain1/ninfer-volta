#pragma once

#include "core/device.h"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/q8/q8_operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Native Volta quadpair-split-N W8 (Q8_G32_FP16 RowSplit) x BF16 GEMM.
// Reads the maintained row_split_k128_v1 weight layout directly without load-time
// repacking. Each CTA computes 32 output rows (or 16 gate + 16 up rows when
// Paired=true) across up to Tiles*8 tokens, splitting K across SplitK warps.
template <int Tiles, int SplitK, bool Paired, class Output, class Epilogue>
__global__ __launch_bounds__(SplitK * 32,
                             (16 / SplitK) > 0 ? (16 / SplitK) : 1) void
volta_q8_qpn_kernel(Q8LinearOperands p, Output output, Epilogue epilogue) {
    constexpr int kColsPerCta = 32;
    constexpr int kRowsTile   = 8;
    constexpr int kGroupK     = 32;
    constexpr int kBlk        = 4; // 4 groups = 128 code bytes + 8 scale bytes per lane
    constexpr int kThreads    = SplitK * 32;
    constexpr int kAcc        = (Tiles == 1) ? 2 : 1;
    static_assert(Tiles == 1 || Tiles == 2);
    static_assert(SplitK == 4 || SplitK == 8 || SplitK == 16);

    __shared__ float cs[SplitK][Tiles * kRowsTile * kColsPerCta];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);

    const int local_col = qp * 8 + r;
    const int col       = Paired ? (static_cast<int>(blockIdx.x) * 16 + (local_col & 15) +
                                    (local_col >= 16 ? p.rows / 2 : 0))
                                 : (static_cast<int>(blockIdx.x) * kColsPerCta + local_col);
    const bool good     = col < p.rows;

    const int groups       = p.k / kGroupK;
    const int padded_g     = p.padded_k / kGroupK;
    const int total_blocks = (groups + kBlk - 1) / kBlk;
    const int base_blocks  = total_blocks / SplitK;
    const int rem_blocks   = total_blocks % SplitK;
    const int b0           = warp * base_blocks + (warp < rem_blocks ? warp : rem_blocks);
    const int bend         = b0 + base_blocks + (warp < rem_blocks ? 1 : 0);
    const int g0           = b0 * kBlk;
    const int gend         = min(bend * kBlk, groups);

    const std::uint8_t* crow = p.codes + static_cast<std::int64_t>(good ? col : 0) * p.padded_k;
    const std::uint16_t* srow =
        reinterpret_cast<const std::uint16_t*>(p.scales) +
        static_cast<std::int64_t>(good ? col : 0) * padded_g;

    float c[Tiles][kAcc][8];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int a = 0; a < kAcc; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) c[tile][a][i] = 0.0f;
        }
    }

    const half2 bias = __half2half2(__ushort_as_half(0x6480)); // 1152.0f
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    for (int gb = g0; gb < gend; gb += kBlk) {
        const int blk  = min(kBlk, gend - gb);
        const int last = gend - 1;
#pragma unroll
        for (int e = 0; e < kBlk; ++e) {
            const int g           = min(gb + e, last);
            const std::uint8_t* q = crow + static_cast<std::int64_t>(g) * kGroupK;
            cw[2 * e]             = __ldg(reinterpret_cast<const uint4*>(q));
            cw[2 * e + 1]         = __ldg(reinterpret_cast<const uint4*>(q + 16));
        }
        if (blk == kBlk && (gb % kBlk) == 0) {
            const uint2 packed = __ldg(reinterpret_cast<const uint2*>(srow + gb));
            const auto* sc     = reinterpret_cast<const std::uint16_t*>(&packed);
#pragma unroll
            for (int e = 0; e < kBlk; ++e) scv[e] = good ? sc[e] : static_cast<std::uint16_t>(0);
        } else {
#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const int g = min(gb + e, last);
                scv[e]      = good ? srow[g] : static_cast<std::uint16_t>(0);
            }
        }

        for (int e = 0; e < blk; ++e) {
            const int g     = gb + e;
            const half2 sc2 = __half2half2(__ushort_as_half(scv[e]));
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
                    b[j] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias), sc2);
                }
                const auto* bv  = reinterpret_cast<const unsigned*>(b);
                const int kbase = g * kGroupK + u * 8;
#pragma unroll
                for (int tile = 0; tile < Tiles; ++tile) {
                    const int token = tile * kRowsTile + r;
                    half2 a[4];
                    if (token < p.tokens) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                            p.x + static_cast<std::int64_t>(token) * p.k + kbase));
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
                    volta_qpn_mma(c[tile][0], av[0], av[1], bv[0], bv[1]);
                    volta_qpn_mma(c[tile][kAcc > 1 ? 1 : 0], av[2], av[3], bv[2], bv[3]);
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
            float sum       = c[tile][0][i];
            if constexpr (kAcc > 1) sum += c[tile][1][i];
            cs[warp][(tile * kRowsTile + token) * kColsPerCta + qp * 8 + cl] = sum;
        }
    }
    __syncthreads();

    if constexpr (Paired) {
        for (int e = tid; e < p.tokens * 16; e += kThreads) {
            const int token = e >> 4;
            const int local = e & 15;
            const int row   = static_cast<int>(blockIdx.x) * 16 + local;
            if (row < p.rows / 2) {
                float gate = 0.0f, up = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) {
                    gate += cs[w][token * kColsPerCta + local];
                    up += cs[w][token * kColsPerCta + local + 16];
                }
                epilogue.apply_pair(output, row, token, gate, up);
            }
        }
    } else {
        for (int e = tid; e < p.tokens * kColsPerCta; e += kThreads) {
            const int token = e / kColsPerCta;
            const int local = e % kColsPerCta;
            const int row   = static_cast<int>(blockIdx.x) * kColsPerCta + local;
            if (row < p.rows) {
                float val = 0.0f;
#pragma unroll
                for (int w = 0; w < SplitK; ++w) val += cs[w][e];
                output.store(row, token, epilogue.apply(row, token, val));
            }
        }
    }
}

template <bool Paired = false, class Output, class Epilogue>
void launch_volta_q8_qpn(const Tensor& x, const Weight& w, Output output, Epilogue epilogue,
                         cudaStream_t stream) {
    const auto operands = q8_linear_operands(x, w);
    validate_q8_operands(operands);
    const unsigned grid = static_cast<unsigned>((operands.rows + 31) / 32);
    auto dispatch_split = [&]<int Tiles>() {
        if (operands.rows >= 16384) {
            volta_q8_qpn_kernel<Tiles, 4, Paired><<<grid, 128, 0, stream>>>(operands, output,
                                                                            epilogue);
        } else if (Tiles == 1 && operands.rows <= 8192 && operands.k >= 16384) {
            volta_q8_qpn_kernel<Tiles, 16, Paired><<<grid, 512, 0, stream>>>(operands, output,
                                                                             epilogue);
        } else {
            volta_q8_qpn_kernel<Tiles, 8, Paired><<<grid, 256, 0, stream>>>(operands, output,
                                                                            epilogue);
        }
    };
    if (operands.tokens <= 8)
        dispatch_split.template operator()<1>();
    else
        dispatch_split.template operator()<2>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
