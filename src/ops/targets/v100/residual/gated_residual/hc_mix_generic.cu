#include "targets/v100/residual/gated_residual/hc_common.cuh"
#include "targets/v100/residual/gated_residual/launch.h"

#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "ninfer/ops/linear/linear.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace ninfer::ops::v100::residual::hc {
namespace {

constexpr int kFusedGenericUpMaxM = 16;

bool is_bf16_or_fp8_row(const Weight& w) noexcept {
    return is_bf16_contig_weight(w) || is_fp8_row_weight(w);
}

__global__ __launch_bounds__(256) void hc_silu_quarter_vec8_inplace_kernel(
    __nv_bfloat16* __restrict__ u, std::int64_t vecs) {
    auto* u4 = reinterpret_cast<uint4*>(u);
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < vecs; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const uint4 bits = u4[idx];
        auto pack        = common::load_vec<common::Bf16x8Pack>(&bits);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pack.pair[p]);
            pack.pair[p]   = hc_bf16x2_rn(common::silu(f.x * 0.25F), common::silu(f.y * 0.25F));
        }
        u4[idx] = common::load_vec<uint4>(&pack);
    }
}

__global__ __launch_bounds__(256) void hc_silu_quarter_inplace_kernel(
    __nv_bfloat16* __restrict__ u, std::int64_t total) {
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        u[idx] = hc_bf16_rn(common::silu(__bfloat162float(u[idx]) * 0.25F));
    }
}

// Vectorized 4-stream gated collapse epilogue (H % 8 == 0, all tensors 16B aligned).
__global__ __launch_bounds__(256) void hc_stream_mix_epilogue_vec8_kernel(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ x_out, int H, int M) {
    const int vecs           = H / 8;
    const std::int64_t total = static_cast<std::int64_t>(M) * vecs;
    const auto* z4           = reinterpret_cast<const uint4*>(z);
    const auto* g4           = reinterpret_cast<const uint4*>(g_raw);
    auto* x4                 = reinterpret_cast<uint4*>(x_out);

    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t m = idx / vecs;
        const int v          = static_cast<int>(idx % vecs);
        float2 acc[4]{};
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t off = (m * kStreams + s) * vecs + v;
            const uint4 zb         = __ldg(&z4[off]);
            const uint4 gb         = __ldg(&g4[off]);
            const auto zp          = common::load_vec<common::Bf16x8Pack>(&zb);
            const auto gp          = common::load_vec<common::Bf16x8Pack>(&gb);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 zv = __bfloat1622float2(zp.pair[p]);
                const float2 gv = __bfloat1622float2(gp.pair[p]);
                acc[p].x        = fmaf(zv.x, common::sigmoid(gv.x), acc[p].x);
                acc[p].y        = fmaf(zv.y, common::sigmoid(gv.y), acc[p].y);
            }
        }
        common::Bf16x8Pack out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            out.pair[p] = hc_bf16x2_rn(acc[p].x * 0.25F, acc[p].y * 0.25F);
        }
        x4[idx] = common::load_vec<uint4>(&out);
    }
}

__global__ __launch_bounds__(256) void hc_inject_activate_kernel(
    const __nv_bfloat16* __restrict__ raw, float* __restrict__ out, std::int64_t total) {
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[idx] = 2.0F * common::sigmoid(__bfloat162float(raw[idx]) * 0.25F);
    }
}

// Fused single-pass injection projection + activation for BF16 or FP8_ROW W_inject [4, D].
// D = 4 * H with H % 8 == 0 => D % 32 == 0 always.
template <bool IsFp8>
__global__ __launch_bounds__(256) void hc_inject_generic_v100_kernel(
    const __nv_bfloat16* __restrict__ z, const void* __restrict__ w_inj,
    const __nv_bfloat16* __restrict__ w_inj_scales, float* __restrict__ out_j, int D, int M) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const auto* zx = z + static_cast<std::int64_t>(tok) * D;

    float dots[kStreams]{};
    if constexpr (IsFp8) {
        const auto* wi = static_cast<const std::uint8_t*>(w_inj);
        const bool aligned16 =
            ((reinterpret_cast<std::uintptr_t>(wi) & 15u) == 0u) && ((D & 15) == 0);
        if (aligned16) {
            for (int i = tid * 16; i < D; i += 256 * 16) {
                const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(zx + i));
                const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(zx + i + 8));
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const uint4 wv =
                        __ldcs(reinterpret_cast<const uint4*>(wi + static_cast<std::int64_t>(s) * D + i));
                    dots[s] = dot_fp8_bf16_k16(dots[s], wv, xv0, xv1);
                }
            }
        } else {
            for (int i = tid; i < D; i += 256) {
                const float xv = __bfloat162float(__ldg(zx + i));
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const float wv =
                        v100::decode_e4m3_f32(__ldg(wi + static_cast<std::int64_t>(s) * D + i));
                    dots[s] = fmaf(xv, wv, dots[s]);
                }
            }
        }
    } else {
        const auto* wi = static_cast<const __nv_bfloat16*>(w_inj);
        const bool aligned16 =
            ((reinterpret_cast<std::uintptr_t>(wi) & 15u) == 0u) && ((D & 7) == 0);
        if (aligned16) {
            for (int i = tid * 8; i < D; i += 256 * 8) {
                const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(zx + i));
                const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const uint4 wv = __ldcs(
                        reinterpret_cast<const uint4*>(wi + static_cast<std::int64_t>(s) * D + i));
                    const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
                    dots[s]         = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, dots[s]));
                    dots[s]         = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, dots[s]));
                    dots[s]         = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, dots[s]));
                    dots[s]         = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, dots[s]));
                }
            }
        } else {
            for (int i = tid; i < D; i += 256) {
                const float xv = __bfloat162float(__ldg(zx + i));
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const float wv =
                        __bfloat162float(__ldg(wi + static_cast<std::int64_t>(s) * D + i));
                    dots[s] = fmaf(xv, wv, dots[s]);
                }
            }
        }
    }

    __shared__ float sums[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const float v = common::warp_reduce_sum(dots[s]);
        if (lane == 0) { sums[s][warp] = v; }
    }
    __syncthreads();

    if (tid < kStreams) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total += sums[tid][w]; }
        float arg;
        if constexpr (IsFp8) {
            const bool aligned16 =
                ((reinterpret_cast<std::uintptr_t>(w_inj) & 15u) == 0u) && ((D & 15) == 0);
            arg = aligned16 ? apply_fp8_row_scale_64(total, w_inj_scales[tid])
                            : (total * (__bfloat162float(w_inj_scales[tid]) * 0.25F));
        } else {
            arg = total * 0.25F;
        }
        out_j[static_cast<std::int64_t>(tok) * kStreams + tid] = 2.0F * common::sigmoid(arg);
    }
}

// Fused Up-Projection + Sigmoid + 4-Stream Collapse GEMV for decode/spec (M <= 16).
// Eliminates g_buf [4*H, M] HBM traffic and intermediate BF16 quantization of g_raw.
// 128 threads = 4 warps = 4 output features d per CTA, handling MT tokens in registers.
template <bool IsFp8, int MT>
__global__ __launch_bounds__(128) void hc_fused_up_collapse_gemv_v100_kernel(
    const __nv_bfloat16* __restrict__ u, const __nv_bfloat16* __restrict__ z,
    const void* __restrict__ w_up, const __nv_bfloat16* __restrict__ up_scales,
    __nv_bfloat16* __restrict__ x_out, int H, int R, int M) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d    = static_cast<int>(blockIdx.x) * 4 + warp;
    const int tok0 = static_cast<int>(blockIdx.y) * MT;
    if (d >= H || tok0 >= M) { return; }

    const int active_mt = min(MT, M - tok0);
    const __nv_bfloat16* u_ptrs[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int tok = tok0 + (t < active_mt ? t : 0);
        u_ptrs[t]     = u + static_cast<std::int64_t>(tok) * R;
    }

    float collapse_acc[MT]{};

    const bool fp8_vec16 =
        IsFp8 && ((R & 15) == 0) && ((reinterpret_cast<std::uintptr_t>(w_up) & 15u) == 0u);
    const bool bf16_vec8 =
        !IsFp8 && ((R & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(w_up) & 15u) == 0u);

#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        const int w_r = s * H + d;
        float dot[MT]{};

        if constexpr (IsFp8) {
            const auto* w_row =
                static_cast<const std::uint8_t*>(w_up) + static_cast<std::int64_t>(w_r) * R;
            if (fp8_vec16) {
                const int vecs16 = R >> 4;
                const auto* cv4  = reinterpret_cast<const uint4*>(w_row);
                for (int v = lane; v < vecs16; v += 32) {
                    const uint4 cv = __ldcs(&cv4[v]);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < active_mt) {
                            const auto* xp  = reinterpret_cast<const uint4*>(u_ptrs[t]) + (v << 1);
                            const uint4 xv0 = __ldg(xp);
                            const uint4 xv1 = __ldg(xp + 1);
                            dot[t]          = dot_fp8_bf16_k16(dot[t], cv, xv0, xv1);
                        }
                    }
                }
            } else {
                for (int k = lane; k < R; k += 32) {
                    const float wf = v100::decode_e4m3_f32(__ldg(&w_row[k]));
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < active_mt) {
                            dot[t] = fmaf(wf, __bfloat162float(__ldg(&u_ptrs[t][k])), dot[t]);
                        }
                    }
                }
            }
        } else {
            const auto* w_row =
                static_cast<const __nv_bfloat16*>(w_up) + static_cast<std::int64_t>(w_r) * R;
            if (bf16_vec8) {
                const int vecs8 = R >> 3;
                const auto* wv4 = reinterpret_cast<const uint4*>(w_row);
                for (int v = lane; v < vecs8; v += 32) {
                    const uint4 wv   = __ldcs(&wv4[v]);
                    const float2 fw0 = common::bf16x2_bits_to_float2(wv.x);
                    const float2 fw1 = common::bf16x2_bits_to_float2(wv.y);
                    const float2 fw2 = common::bf16x2_bits_to_float2(wv.z);
                    const float2 fw3 = common::bf16x2_bits_to_float2(wv.w);
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < active_mt) {
                            const uint4 xv   = __ldg(reinterpret_cast<const uint4*>(u_ptrs[t]) + v);
                            const float2 fx0 = common::bf16x2_bits_to_float2(xv.x);
                            const float2 fx1 = common::bf16x2_bits_to_float2(xv.y);
                            const float2 fx2 = common::bf16x2_bits_to_float2(xv.z);
                            const float2 fx3 = common::bf16x2_bits_to_float2(xv.w);
                            dot[t] = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, dot[t]));
                            dot[t] = fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y, dot[t]));
                            dot[t] = fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y, dot[t]));
                            dot[t] = fmaf(fw3.x, fx3.x, fmaf(fw3.y, fx3.y, dot[t]));
                        }
                    }
                }
            } else {
                for (int k = lane; k < R; k += 32) {
                    const float wf = __bfloat162float(__ldg(&w_row[k]));
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        if (t < active_mt) {
                            dot[t] = fmaf(wf, __bfloat162float(__ldg(&u_ptrs[t][k])), dot[t]);
                        }
                    }
                }
            }
        }

        const __nv_bfloat16 rsc_bf = IsFp8 ? __ldg(up_scales + w_r) : __ushort_as_bfloat16(0);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < active_mt) {
                const float reduced = common::warp_reduce_sum(dot[t]);
                if (lane == 0) {
                    float logit;
                    if constexpr (IsFp8) {
                        logit = fp8_vec16 ? apply_fp8_row_scale_256(reduced, rsc_bf)
                                          : (reduced * __bfloat162float(rsc_bf));
                    } else {
                        logit = reduced;
                    }
                    const std::int64_t z_off =
                        (static_cast<std::int64_t>(tok0 + t) * kStreams + s) * H + d;
                    const float zv  = __bfloat162float(__ldg(z + z_off));
                    collapse_acc[t] = fmaf(common::sigmoid(logit), zv, collapse_acc[t]);
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < active_mt) {
                x_out[static_cast<std::int64_t>(tok0 + t) * H + d] =
                    hc_bf16_rn(collapse_acc[t] * 0.25F);
            }
        }
    }
}

template <bool Fp8>
void dispatch_fused_up_collapse_mt(const __nv_bfloat16* up, const __nv_bfloat16* zp,
                                   const void* w_ptr, const __nv_bfloat16* sc_ptr,
                                   __nv_bfloat16* xp, int H, int R, int M, unsigned grid_x,
                                   cudaStream_t stream) {
    if (M == 1) {
        hc_fused_up_collapse_gemv_v100_kernel<Fp8, 1>
            <<<dim3(grid_x, 1u), 128, 0, stream>>>(up, zp, w_ptr, sc_ptr, xp, H, R, M);
    } else if (M <= 2) {
        hc_fused_up_collapse_gemv_v100_kernel<Fp8, 2>
            <<<dim3(grid_x, 1u), 128, 0, stream>>>(up, zp, w_ptr, sc_ptr, xp, H, R, M);
    } else if (M <= 4) {
        hc_fused_up_collapse_gemv_v100_kernel<Fp8, 4>
            <<<dim3(grid_x, 1u), 128, 0, stream>>>(up, zp, w_ptr, sc_ptr, xp, H, R, M);
    } else {
        const unsigned grid_y = static_cast<unsigned>(common::div_up(M, 8));
        hc_fused_up_collapse_gemv_v100_kernel<Fp8, 8>
            <<<dim3(grid_x, grid_y), 128, 0, stream>>>(up, zp, w_ptr, sc_ptr, xp, H, R, M);
    }
}

void launch_fused_up_collapse_gemv(const Tensor& u_buf, const Tensor& z_2d, const Weight& w_up,
                                   Tensor& x_out, int H, int R, int M, cudaStream_t stream) {
    const bool is_fp8 = is_fp8_row_weight(w_up);
    const void* w_ptr =
        is_fp8 ? static_cast<const void*>(fp8_codes_ptr(w_up))
               : static_cast<const void*>(bf16_weight_ptr(w_up));
    const __nv_bfloat16* sc_ptr = is_fp8 ? fp8_scales_ptr(w_up) : nullptr;
    const auto* up              = static_cast<const __nv_bfloat16*>(u_buf.data);
    const auto* zp              = static_cast<const __nv_bfloat16*>(z_2d.data);
    auto* xp                    = static_cast<__nv_bfloat16*>(x_out.data);
    const unsigned grid_x       = static_cast<unsigned>(common::div_up(H, 4));

    if (is_fp8) {
        dispatch_fused_up_collapse_mt<true>(up, zp, w_ptr, sc_ptr, xp, H, R, M, grid_x, stream);
    } else {
        dispatch_fused_up_collapse_mt<false>(up, zp, w_ptr, sc_ptr, xp, H, R, M, grid_x, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t generic_workspace_bytes(bool combine, const common::HcMixWeightView& weights,
                                    std::int32_t H, std::int32_t min_m, std::int32_t max_m,
                                    HcMixOptions opts) {
    if (max_m <= 0) { return 0; }
    const std::int32_t first = std::max<std::int32_t>(1, std::min(min_m, max_m));
    const std::int32_t R     = weights.down.shape[0];
    const std::int32_t D     = H * kStreams;

    const bool can_fuse_up  = is_bf16_or_fp8_row(weights.up);
    const bool need_g_buf   = !can_fuse_up || (max_m > kFusedGenericUpMaxM);
    const bool can_fuse_inj = (weights.inject != nullptr) && is_bf16_or_fp8_row(*weights.inject);
    const bool need_inj_buf = (weights.inject != nullptr) && !can_fuse_inj;

    const auto ws_of = [&](const Weight& w) {
        return linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, opts.policy, first,
                                               max_m);
    };
    const std::size_t ws_down = ws_of(weights.down);
    const std::size_t ws_up   = need_g_buf ? ws_of(weights.up) : 0U;
    const std::size_t ws_inj  = need_inj_buf ? ws_of(*weights.inject) : 0U;
    const std::size_t lin_ws  = std::max({ws_down, ws_up, ws_inj});

    SizingArena layout;
    auto sc = layout.scope();
    if (combine) { (void)layout.alloc_tensor(DType::BF16, {H, kStreams, max_m}, 256); }
    (void)layout.alloc_tensor(DType::BF16, {R, max_m}, 256);
    if (need_g_buf) { (void)layout.alloc_tensor(DType::BF16, {D, max_m}, 256); }
    if (need_inj_buf) { (void)layout.alloc_tensor(DType::BF16, {kStreams, max_m}, 256); }
    if (lin_ws > 0U) { (void)layout.alloc_bytes(lin_ws, 256); }
    return layout.peak_bytes(256);
}

void run_generic(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                 const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                 const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                 Tensor* updated_residual, Tensor& x_out, float* next_injection_out,
                 const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                 const common::ChipHardwareProfile& hw, const ExecutionView& exec) {
    const int H          = v.hidden_size;
    const int D          = H * kStreams;
    const int R          = v.bottleneck;
    const int M          = v.tokens;
    const auto stream    = cuda_stream_of(exec);
    auto scope           = workspace.scope();

    Tensor norm_owned{};
    const Tensor* z_3d = &input_or_res;
    if (combine) {
        norm_owned = workspace.alloc_tensor(DType::BF16, {H, kStreams, M}, 256);
        const common::ValidatedHcGeometry gv{H, M};
        launch_hc_combine_norm(input_or_res, *block_output, injection, *next_norm_weight, epsilon,
                               *updated_residual, norm_owned, gv, hw, stream);
        z_3d = &norm_owned;
    }
    const Tensor z_2d(MemorySpan{static_cast<std::byte*>(z_3d->data), z_3d->bytes(),
                                 z_3d->memory_kind, z_3d->device_id},
                      DType::BF16, {D, M});

    const bool use_fused_up = (M <= kFusedGenericUpMaxM) && is_bf16_or_fp8_row(weights.up);
    const bool has_inject   = (weights.inject != nullptr && next_injection_out != nullptr);
    const bool use_fused_inj = has_inject && is_bf16_or_fp8_row(*weights.inject);

    Tensor u_buf = workspace.alloc_tensor(DType::BF16, {R, M}, 256);
    Tensor g_buf{};
    if (!use_fused_up) { g_buf = workspace.alloc_tensor(DType::BF16, {D, M}, 256); }
    Tensor inj_buf{};
    if (has_inject && !use_fused_inj) {
        inj_buf = workspace.alloc_tensor(DType::BF16, {kStreams, M}, 256);
    }

    linear(z_2d, weights.down, u_buf, opts.policy, workspace, exec);

    {
        const std::int64_t total = static_cast<std::int64_t>(R) * M;
        if ((total & 7) == 0) {
            const std::int64_t vecs = total >> 3;
            const int blocks        = static_cast<int>(
                std::min<std::int64_t>((vecs + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
            hc_silu_quarter_vec8_inplace_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<__nv_bfloat16*>(u_buf.data), vecs);
        } else {
            const int blocks = static_cast<int>(
                std::min<std::int64_t>((total + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
            hc_silu_quarter_inplace_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<__nv_bfloat16*>(u_buf.data), total);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    if (use_fused_up) {
        launch_fused_up_collapse_gemv(u_buf, z_2d, weights.up, x_out, H, R, M, stream);
    } else {
        linear(u_buf, weights.up, g_buf, opts.policy, workspace, exec);
        const std::int64_t vecs = static_cast<std::int64_t>(M) * (H / 8);
        const int blocks        = static_cast<int>(
            std::min<std::int64_t>((vecs + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
        hc_stream_mix_epilogue_vec8_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(z_2d.data),
            static_cast<const __nv_bfloat16*>(g_buf.data),
            static_cast<__nv_bfloat16*>(x_out.data), H, M);
        CUDA_CHECK(cudaGetLastError());
    }

    if (has_inject) {
        if (use_fused_inj) {
            if (is_fp8_row_weight(*weights.inject)) {
                hc_inject_generic_v100_kernel<true><<<M, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(z_2d.data),
                    fp8_codes_ptr(*weights.inject), fp8_scales_ptr(*weights.inject),
                    next_injection_out, D, M);
            } else {
                hc_inject_generic_v100_kernel<false><<<M, 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(z_2d.data),
                    bf16_weight_ptr(*weights.inject), nullptr, next_injection_out, D, M);
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
            linear(z_2d, *weights.inject, inj_buf, opts.policy, workspace, exec);
            const std::int64_t total = static_cast<std::int64_t>(M) * kStreams;
            const int blocks         = static_cast<int>((total + 255) / 256);
            hc_inject_activate_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(inj_buf.data), next_injection_out, total);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace

std::size_t hc_mix_workspace_bytes(const common::HcMixWeightView& weights, std::int32_t hidden_size,
                                   std::int32_t min_tokens, std::int32_t max_tokens,
                                   HcMixOptions opts, const common::ChipHardwareProfile&) {
    common::validate_hc_weight_shapes(weights, hidden_size, "HC workspace");
    const std::int32_t R = weights.down.shape[0];
    if (is_fp8_h2048_fast_hc(weights, hidden_size, R)) {
        return hc_fp8_h2048_workspace_bytes(false, weights.inject != nullptr, min_tokens,
                                            max_tokens);
    }
    return generic_workspace_bytes(false, weights, hidden_size, min_tokens, max_tokens, opts);
}

void launch_hc_mix(const Tensor& normalized, const common::HcMixWeightView& weights,
                   WorkspaceArena& workspace, Tensor& x_out, float* injection_out,
                   const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                   const common::ChipHardwareProfile& hw, const ExecutionView& exec) {
    if (is_fp8_h2048_fast_hc(weights, v.hidden_size, v.bottleneck)) {
        launch_hc_fp8_h2048(false, normalized, nullptr, nullptr, nullptr, 0.0F, weights, workspace,
                            nullptr, x_out, injection_out, v, hw, exec);
        return;
    }
    run_generic(false, normalized, nullptr, nullptr, nullptr, 0.0F, weights, workspace, nullptr,
                x_out, injection_out, v, opts, hw, exec);
}

std::size_t hc_combine_mix_workspace_bytes(const common::HcMixWeightView& weights,
                                           std::int32_t hidden_size, std::int32_t min_tokens,
                                           std::int32_t max_tokens, HcMixOptions opts,
                                           const common::ChipHardwareProfile&) {
    common::validate_hc_weight_shapes(weights, hidden_size, "HC workspace");
    const std::int32_t R = weights.down.shape[0];
    if (is_fp8_h2048_fast_hc(weights, hidden_size, R)) {
        return hc_fp8_h2048_workspace_bytes(true, weights.inject != nullptr, min_tokens,
                                            max_tokens);
    }
    return generic_workspace_bytes(true, weights, hidden_size, min_tokens, max_tokens, opts);
}

void launch_hc_combine_mix(const Tensor& residual, const Tensor& block_output,
                           const Tensor& injection, const Tensor& next_norm_weight, float epsilon,
                           const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                           Tensor& updated_residual, Tensor& x_out, float* next_injection_out,
                           const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                           const common::ChipHardwareProfile& hw, const ExecutionView& exec) {
    if (is_fp8_h2048_fast_hc(weights, v.hidden_size, v.bottleneck)) {
        launch_hc_fp8_h2048(true, residual, &block_output, &injection, &next_norm_weight, epsilon,
                            weights, workspace, &updated_residual, x_out, next_injection_out, v, hw,
                            exec);
        return;
    }
    run_generic(true, residual, &block_output, &injection, &next_norm_weight, epsilon, weights,
                workspace, &updated_residual, x_out, next_injection_out, v, opts, hw, exec);
}

} // namespace ninfer::ops::v100::residual::hc
