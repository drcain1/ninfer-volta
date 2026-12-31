#pragma once

#include "targets/v100/residual/mhc/coefficients.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/reduce.cuh"

namespace ninfer::ops::v100::residual::mhc {

// All threads participate in reduction, collapse, and branch RMSNorm using standard __syncthreads();
// warp 0 finishes Sinkhorn after writing its output vectors.
template <int D, class Gamma, bool Extended, bool Expand, int Block>
__global__ __launch_bounds__(Block) void pre_finish_v100_kernel(Operands o, const float* partial,
                                                                int parts) {
    constexpr int kVector = 8;
    constexpr int kGroups = D / (Block * kVector);
    static_assert(D % (Block * kVector) == 0 && Block % 32 == 0);

    const auto m   = static_cast<std::int64_t>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    __shared__ float pre[4];
    __shared__ float sums[Block / 32];
    __shared__ float inverse;

    if constexpr (Extended) {
        if (o.external_pre_mix != nullptr && tid < 4) { pre[tid] = o.external_pre_mix[m * 4 + tid]; }
    }

    const float projection = reduce_projection<Block>(partial, parts, m);
    float logit            = 0.0F;
    if (warp == 0) { logit = activate_coefficients<D, Extended>(o, projection, m, pre); }
    __syncthreads();

    const float p0 = pre[0];
    const float p1 = pre[1];
    const float p2 = pre[2];
    const float p3 = pre[3];
    float values[kGroups][kVector];
    float square = 0.0F;

    if constexpr (Expand) {
        const float gate     = (p0 + p1) + (p2 + p3);
        const auto* emb_base = static_cast<const __nv_bfloat16*>(o.residual) + m * D;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int d    = (g * Block + tid) * kVector;
            const auto emb = common::Bf16Vector<kVector>::load(emb_base + d);
#pragma unroll
            for (int v = 0; v < kVector; ++v) {
                const float val = gate * __bfloat162float(emb.word[v]);
                values[g][v]    = val;
                square          = fmaf(val, val, square);
            }
        }
    } else {
        const auto* x_base = static_cast<const __nv_bfloat16*>(o.residual) + m * (4 * D);
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int d    = (g * Block + tid) * kVector;
            const uint4 w0 = common::load_ldg<uint4>(x_base + 0 * D + d);
            const uint4 w1 = common::load_ldg<uint4>(x_base + 1 * D + d);
            const uint4 w2 = common::load_ldg<uint4>(x_base + 2 * D + d);
            const uint4 w3 = common::load_ldg<uint4>(x_base + 3 * D + d);
            const unsigned r0[4]{w0.x, w0.y, w0.z, w0.w};
            const unsigned r1[4]{w1.x, w1.y, w1.z, w1.w};
            const unsigned r2[4]{w2.x, w2.y, w2.z, w2.w};
            const unsigned r3[4]{w3.x, w3.y, w3.z, w3.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f0   = common::bf16x2_bits_to_float2(r0[p]);
                const float2 f1   = common::bf16x2_bits_to_float2(r1[p]);
                const float2 f2   = common::bf16x2_bits_to_float2(r2[p]);
                const float2 f3   = common::bf16x2_bits_to_float2(r3[p]);
                const float vx    = fmaf(p3, f3.x, fmaf(p2, f2.x, fmaf(p1, f1.x, p0 * f0.x)));
                const float vy    = fmaf(p3, f3.y, fmaf(p2, f2.y, fmaf(p1, f1.y, p0 * f0.y)));
                values[g][2 * p]     = vx;
                values[g][2 * p + 1] = vy;
                square               = fmaf(vx, vx, fmaf(vy, vy, square));
            }
        }
    }

    square = common::block_reduce_sum<Block>(square, sums);
    if (tid == 0) { inverse = rsqrtf(square / static_cast<float>(D) + o.parameters.branch_epsilon); }
    __syncthreads();
    const float inv = inverse;

#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const int d      = (g * Block + tid) * kVector;
        const auto gamma = GammaVector<Gamma, kVector>::load(static_cast<const Gamma*>(o.gamma) + d);
        common::Bf16Vector<kVector> out;
#pragma unroll
        for (int v = 0; v < kVector; ++v) {
            out.word[v] = __float2bfloat16_rn(scalar_to_f32(gamma.word[v]) * values[g][v] * inv);
        }
        out.store(static_cast<__nv_bfloat16*>(o.output) + m * D + d);
    }

    if (warp == 0) {
        if (o.parameters.sinkhorn_iters == 20) {
            sinkhorn<20>(o, logit, m);
        } else {
            sinkhorn(o, logit, m);
        }
    }
}

} // namespace ninfer::ops::v100::residual::mhc
