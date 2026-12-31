#include "targets/v100/moe/bf16/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/moe/core/activation.cuh"
#include "targets/v100/moe/core/epilogue.cuh"
#include "targets/v100/moe/core/volta_tile.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_fp16.h>

#include <algorithm>

namespace ninfer::ops::v100::moe {
namespace {

// Small-T Direct-Route GateUp + Activation: 4 warps = 128 threads, 4 rows/CTA.
template <class Act>
__global__ __launch_bounds__(128, 8) void bf16_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t j = static_cast<std::int32_t>(blockIdx.y);
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || j >= top_k || !validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }

    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = 0.0F; }
        return;
    }

    const auto* wbase = reinterpret_cast<const __nv_bfloat16*>(mat.codes);
    const auto* grow  = wbase + static_cast<std::int64_t>(row) * hidden;
    const auto* urow  = wbase + static_cast<std::int64_t>(row + intermediate) * hidden;
    const auto* xt    = x + static_cast<std::int64_t>(t) * hidden;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (int k = lane * 8; k < hidden; k += 256) {
        const uint4 xv  = common::load_vec<uint4>(xt + k);
        const uint4 gv  = common::streaming_load(reinterpret_cast<const uint4*>(grow + k));
        const uint4 uv  = common::streaming_load(reinterpret_cast<const uint4*>(urow + k));
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
        const float2 g0 = common::bf16x2_bits_to_float2(gv.x);
        const float2 g1 = common::bf16x2_bits_to_float2(gv.y);
        const float2 g2 = common::bf16x2_bits_to_float2(gv.z);
        const float2 g3 = common::bf16x2_bits_to_float2(gv.w);
        const float2 u0 = common::bf16x2_bits_to_float2(uv.x);
        const float2 u1 = common::bf16x2_bits_to_float2(uv.y);
        const float2 u2 = common::bf16x2_bits_to_float2(uv.z);
        const float2 u3 = common::bf16x2_bits_to_float2(uv.w);
        g_acc = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, g_acc));
        g_acc = fmaf(g1.x, x1.x, fmaf(g1.y, x1.y, g_acc));
        g_acc = fmaf(g2.x, x2.x, fmaf(g2.y, x2.y, g_acc));
        g_acc = fmaf(g3.x, x3.x, fmaf(g3.y, x3.y, g_acc));
        u_acc = fmaf(u0.x, x0.x, fmaf(u0.y, x0.y, u_acc));
        u_acc = fmaf(u1.x, x1.x, fmaf(u1.y, x1.y, u_acc));
        u_acc = fmaf(u2.x, x2.x, fmaf(u2.y, x2.y, u_acc));
        u_acc = fmaf(u3.x, x3.x, fmaf(u3.y, x3.y, u_acc));
    }
    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = act(g_acc, u_acc); }
}

// Small-T Direct-Route Fused Down + Combine + Shared + Residual + Output:
// 1 CTA = 4 warps = 4 output rows per token (loops over all K experts).
__global__ __launch_bounds__(128, 8) void bf16_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.y);
    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (t >= tokens || row >= hidden) { return; }

    const std::int64_t out_idx = static_cast<std::int64_t>(t) * hidden + row;
    if (!validity.is_valid(t, tokens)) {
        if (lane == 0) { store_inactive(out_idx, residual, out, out_dtype, epilogue); }
        return;
    }

    float total = 0.0F;
    for (std::int32_t j = 0; j < top_k; ++j) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }
        const float coeff = route_weights[a];
        const auto* wrow =
            reinterpret_cast<const __nv_bfloat16*>(mat.codes) + static_cast<std::int64_t>(row) * intermediate;
        const float* mp = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        float acc       = 0.0F;
        for (int k = lane * 8; k < intermediate; k += 256) {
            const uint4 wv  = common::streaming_load(reinterpret_cast<const uint4*>(wrow + k));
            const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
            const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
            const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
            const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
            const float4 m0 = common::load_vec<float4>(mp + k);
            const float4 m1 = common::load_vec<float4>(mp + k + 4);
            acc = fmaf(w0.x, m0.x, fmaf(w0.y, m0.y, acc));
            acc = fmaf(w1.x, m0.z, fmaf(w1.y, m0.w, acc));
            acc = fmaf(w2.x, m1.x, fmaf(w2.y, m1.y, acc));
            acc = fmaf(w3.x, m1.z, fmaf(w3.y, m1.w, acc));
        }
        acc = common::warp_reduce_sum(acc);
        total = fmaf(coeff, acc, total);
    }

    if (lane == 0) {
        store_epilogue_elem(out_idx, total, shared_out, shared_coeff, t, residual, out, out_dtype,
                            epilogue);
    }
}

// Grouped Volta HMMA.884 BF16 GateUp + Activation -> mid_bf16 [I, A] (indexed by packed slot p).
template <int TileN, class Act>
__global__ __launch_bounds__(256, 3) void bf16_grouped_gate_up_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    GroupedRoutingBuffers grp, Act act, __nv_bfloat16* __restrict__ mid_bf16, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kBM     = 64; // 32 gate + 32 up
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    union alignas(16) {
        struct {
            half w[kBM][kStride];
            half x[32][kStride];
        } st;
        float out[32][kBM];
    } __shared__ smem;
    __shared__ float s_w_inv[kBM];
    __shared__ float s_x_inv[32];
    __shared__ unsigned s_x_fb[32];
    __shared__ std::int32_t s_tok[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (intermediate + 31) / 32;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r = warp_m * 32 + qp * 8 + r;
    const int x_r = warp_n * 8 + r;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job      = work / row_tiles;
        const int rt       = work % row_tiles;
        const int row0     = rt * 32;
        const int expert   = grp.job_experts[job];
        const int p0       = grp.job_starts[job];
        const int count    = grp.job_counts[job];
        const auto mat     = resolve_expert_matrix(gu_bank, expert);

        if (tid < 32) {
            s_tok[tid]  = (tid < count) ? grp.sorted_tokens[p0 + tid] : -1;
            s_x_fb[tid] = 0u;
        }
        __syncthreads();

        if (!mat.valid) {
            for (int idx = tid; idx < count * 32; idx += 256) {
                const int tl  = idx >> 5;
                const int rl  = idx & 31;
                const int row = row0 + rl;
                if (row < intermediate) {
                    mid_bf16[static_cast<std::int64_t>(p0 + tl) * intermediate + row] =
                        __float2bfloat16_rn(0.0F);
                }
            }
            __syncthreads();
            continue;
        }

        const auto* wbase = reinterpret_cast<const __nv_bfloat16*>(mat.codes);
        const int x_tok   = tid >> 3;
        const int sub     = tid & 7;
        const int c0      = sub * 8;
        const __nv_bfloat16* x_row_ptr =
            (x_tok < count) ? (x + static_cast<std::int64_t>(s_tok[x_tok]) * hidden) : nullptr;

        float c[8]{};
        for (int k0 = 0; k0 < hidden; k0 += kBK) {
            // Stage 64 rows of BF16 weight (32 gate + 32 up) with per-row power-of-2 scaling
#pragma unroll
            for (int phase = 0; phase < 2; ++phase) {
                const int lr    = phase * 32 + (tid >> 3);
                const int gr    = (phase == 0) ? (row0 + (tid >> 3)) : (row0 + intermediate + (tid >> 3));
                const int limit = (phase == 0) ? intermediate : (2 * intermediate);
                const bool ok   = (gr < limit) && (k0 + c0 < hidden);
                float v[8]{};
                float mx = 0.0F;
                if (ok) {
                    const uint4 raw = common::load_vec<uint4>(
                        wbase + static_cast<std::int64_t>(gr) * hidden + k0 + c0);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
                    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { mx = fmaxf(mx, fabsf(v[j])); }
                }
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
                }
                if (mx == 0.0F || !isfinite(mx)) {
                    if (sub == 0) { s_w_inv[lr] = 0.0F; }
                    *reinterpret_cast<uint4*>(&smem.st.w[lr][c0]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
                    const int shift       = max(-120, min(120, 8 - exp_max));
                    const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
                    const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
                    if (sub == 0) { s_w_inv[lr] = inv_scale; }
                    __align__(16) half2 h[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        h[j] = __floats2half2_rn(v[2 * j] * scale, v[2 * j + 1] * scale);
                    }
                    *reinterpret_cast<uint4*>(&smem.st.w[lr][c0]) = *reinterpret_cast<const uint4*>(h);
                }
            }
            stage_bf16_32x64_scaled(x_row_ptr, x_tok < count, k0, hidden, smem.st.x, s_x_inv,
                                    s_x_fb, tid);
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&smem.st.x[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&smem.st.w[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_scaled(c, g_acc, s_w_inv[w_r], s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local            = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local            = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            smem.out[tok_local][row_local] = c[i];
        }
        __syncthreads();

        for (int idx = tid; idx < count * 32; idx += 256) {
            const int tl  = idx >> 5;
            const int rl  = idx & 31;
            const int row = row0 + rl;
            if (row < intermediate) {
                const float val = act(smem.out[tl][rl], smem.out[tl][rl + 32]);
                mid_bf16[static_cast<std::int64_t>(p0 + tl) * intermediate + row] =
                    __float2bfloat16_rn(val);
            }
        }
        __syncthreads();
    }
}

// Grouped Volta HMMA.884 BF16 Down -> atomicAdd into routed_sum [H, T].
template <int TileN>
__global__ __launch_bounds__(256, 3) void bf16_grouped_down_hmma_kernel(
    const __nv_bfloat16* __restrict__ mid_bf16, ExpertMatrixDeviceView dn_bank,
    GroupedRoutingBuffers grp, float* __restrict__ routed_sum, std::int32_t hidden,
    std::int32_t intermediate) {
    constexpr int kBM     = 64;
    constexpr int kBK     = 64;
    constexpr int kStride = kBK + 8;

    __shared__ __align__(16) half sW[kBM][kStride];
    __shared__ __align__(16) half sX[32][kStride];
    __shared__ float s_w_inv[kBM];
    __shared__ float s_x_inv[32];
    __shared__ unsigned s_x_fb[32];
    __shared__ std::int32_t s_tok[32];
    __shared__ float s_wt[32];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int qp        = (lane >> 2) & 3;
    const int r         = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m    = warp & 1;
    const int warp_n    = warp >> 1;
    const int row_tiles = (hidden + kBM - 1) / kBM;
    const int num_jobs  = grp.meta[0];
    const int total_w   = num_jobs * row_tiles;

    const int w_r = warp_m * 32 + qp * 8 + r;
    const int x_r = warp_n * 8 + r;

    for (int work = static_cast<int>(blockIdx.x); work < total_w;
         work += static_cast<int>(gridDim.x)) {
        const int job    = work / row_tiles;
        const int rt     = work % row_tiles;
        const int row0   = rt * kBM;
        const int expert = grp.job_experts[job];
        const int p0     = grp.job_starts[job];
        const int count  = grp.job_counts[job];
        const auto mat   = resolve_expert_matrix(dn_bank, expert);
        if (!mat.valid) { continue; }

        if (tid < 32) {
            if (tid < count) {
                s_tok[tid] = grp.sorted_tokens[p0 + tid];
                s_wt[tid]  = grp.sorted_weights[p0 + tid];
            } else {
                s_tok[tid] = -1;
                s_wt[tid]  = 0.0F;
            }
            s_x_fb[tid] = 0u;
        }
        __syncthreads();

        const auto* wbase = reinterpret_cast<const __nv_bfloat16*>(mat.codes);
        const int x_tok   = tid >> 3;
        const int sub     = tid & 7;
        const int c0      = sub * 8;
        const __nv_bfloat16* m_row_ptr =
            (x_tok < count) ? (mid_bf16 + static_cast<std::int64_t>(p0 + x_tok) * intermediate)
                            : nullptr;

        float c[8]{};
        for (int k0 = 0; k0 < intermediate; k0 += kBK) {
#pragma unroll
            for (int phase = 0; phase < 2; ++phase) {
                const int lr  = phase * 32 + (tid >> 3);
                const int gr  = row0 + lr;
                const bool ok = (gr < hidden) && (k0 + c0 < intermediate);
                float v[8]{};
                float mx = 0.0F;
                if (ok) {
                    const uint4 raw = common::load_vec<uint4>(
                        wbase + static_cast<std::int64_t>(gr) * intermediate + k0 + c0);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
                    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { mx = fmaxf(mx, fabsf(v[j])); }
                }
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 8));
                }
                if (mx == 0.0F || !isfinite(mx)) {
                    if (sub == 0) { s_w_inv[lr] = 0.0F; }
                    *reinterpret_cast<uint4*>(&sW[lr][c0]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const int exp_max     = static_cast<int>((__float_as_uint(mx) >> 23) & 0xffu) - 127;
                    const int shift       = max(-120, min(120, 8 - exp_max));
                    const float scale     = __uint_as_float(static_cast<unsigned>(shift + 127) << 23);
                    const float inv_scale = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
                    if (sub == 0) { s_w_inv[lr] = inv_scale; }
                    __align__(16) half2 h[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        h[j] = __floats2half2_rn(v[2 * j] * scale, v[2 * j + 1] * scale);
                    }
                    *reinterpret_cast<uint4*>(&sW[lr][c0]) = *reinterpret_cast<const uint4*>(h);
                }
            }
            stage_bf16_32x64_scaled(m_row_ptr, x_tok < count, k0, intermediate, sX, s_x_inv, s_x_fb,
                                    tid);
            __syncthreads();

            float g_acc[8]{};
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 av = *reinterpret_cast<const uint4*>(&sX[x_r][s * 8]);
                const uint4 bv = *reinterpret_cast<const uint4*>(&sW[w_r][s * 8]);
                volta_qpn_mma(g_acc, av.x, av.y, bv.x, bv.y);
                volta_qpn_mma(g_acc, av.z, av.w, bv.z, bv.w);
            }
            volta_hmma_accum_scaled(c, g_acc, s_w_inv[w_r], s_x_inv, warp_n, lane);
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_local = warp_n * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int row_local = warp_m * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const int row       = row0 + row_local;
            if (tok_local < count && row < hidden) {
                const int tok = s_tok[tok_local];
                atomicAdd(routed_sum + static_cast<std::int64_t>(tok) * hidden + row,
                          c[i] * s_wt[tok_local]);
            }
        }
        __syncthreads();
    }
}

} // namespace

void launch_bf16_routed_moe(const __nv_bfloat16* x, std::int32_t tokens,
                            const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                            const std::int32_t* route_ids, const float* route_weights,
                            DeviceSubset subset, DeviceValidity validity,
                            MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                            const float* shared_coeff, const void* residual, void* out,
                            DType out_dtype, MoeEpilogue epilogue, const Bf16MoeScratch& sc,
                            cudaEvent_t shared_ready, cudaStream_t stream) {
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;

    if (tokens <= 8) {
        const dim3 gu_grid(static_cast<unsigned>((I + 3) / 4), static_cast<unsigned>(spec.top_k),
                           static_cast<unsigned>(tokens));
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            bf16_direct_gate_up_kernel<<<gu_grid, 128, 0, stream>>>(
                x, bank.gate_up, route_ids, subset, validity, hit_counter, act, sc.mid_fp32, H, I,
                tokens, spec.top_k);
        });
        CUDA_CHECK(cudaGetLastError());

        if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        const dim3 dn_grid(static_cast<unsigned>((H + 3) / 4), static_cast<unsigned>(tokens));
        bf16_direct_down_fused_kernel<<<dn_grid, 128, 0, stream>>>(
            sc.mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
            shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, spec.top_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int kTileN = 32;
    launch_moe_grouping(route_ids, route_weights, tokens, spec.experts, spec.top_k, kTileN, subset,
                        validity, hit_counter, sc.grp, stream);
    launch_zero_fp32_buffer(sc.routed_sum, static_cast<std::size_t>(tokens) * H, stream);

    const std::int64_t max_jobs =
        (static_cast<std::int64_t>(tokens) * spec.top_k) / kTileN + spec.experts + 16;
    const unsigned gu_blocks = static_cast<unsigned>(
        std::min<std::int64_t>(max_jobs * ((I + 31) / 32), 2048));
    dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
        bf16_grouped_gate_up_hmma_kernel<kTileN><<<gu_blocks, 256, 0, stream>>>(
            x, bank.gate_up, sc.grp, act, sc.mid_bf16, H, I);
    });
    CUDA_CHECK(cudaGetLastError());

    const unsigned dn_blocks = static_cast<unsigned>(
        std::min<std::int64_t>(max_jobs * ((H + 63) / 64), 2048));
    bf16_grouped_down_hmma_kernel<kTileN><<<dn_blocks, 256, 0, stream>>>(
        sc.mid_bf16, bank.down, sc.grp, sc.routed_sum, H, I);
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    launch_finalize_routed_sum(sc.routed_sum, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, H, tokens, stream);
}

} // namespace ninfer::ops::v100::moe
