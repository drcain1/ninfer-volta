#include "targets/v100/residual/dynamic_grouped_conv/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::v100::residual {
namespace {

template <bool HasResidual, bool Group16>
__global__ __launch_bounds__(256) void dynamic_grouped_conv_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ base_side,
    const __nv_bfloat16* __restrict__ delta, const __nv_bfloat16* residual,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* out, std::int32_t H,
    std::int32_t W, std::int32_t B, std::int32_t G, std::int32_t group_size,
    std::int32_t delta_stride, std::int32_t delta_side_off) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= W * B) { return; }
    const std::int32_t b        = col / W;
    const std::int32_t i        = col - b * W;
    const std::int32_t vecs     = H >> 3;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t first    = static_cast<std::int32_t>(blockIdx.y) * static_cast<std::int32_t>(blockDim.x) + tid;
    const std::int32_t stride   = static_cast<std::int32_t>(blockDim.x) * static_cast<std::int32_t>(gridDim.y);
    const std::int64_t col_off  = static_cast<std::int64_t>(col) * H;

    if (valid_columns != nullptr && i >= valid_columns[b]) {
        const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
        for (std::int32_t v = first; v < vecs; v += stride) {
            if constexpr (HasResidual) {
                reinterpret_cast<uint4*>(out + col_off)[v] =
                    reinterpret_cast<const uint4*>(residual + col_off)[v];
            } else {
                reinterpret_cast<uint4*>(out + col_off)[v] = zero4;
            }
        }
        return;
    }

    const auto* x_cur  = reinterpret_cast<const uint4*>(x + col_off);
    const auto* x_prev = (i > 0) ? reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(col - 1) * H)
                                 : nullptr;
    const auto* b0_v   = reinterpret_cast<const uint4*>(base_side);
    const auto* b1_v   = reinterpret_cast<const uint4*>(base_side + H);
    const auto* d_col  = delta + static_cast<std::int64_t>(col) * delta_stride + delta_side_off;
    const auto* d0_ptr = d_col;
    const auto* d1_ptr = d_col + G;

    for (std::int32_t v = first; v < vecs; v += stride) {
        const std::int32_t h0 = v << 3;
        const uint4 xv        = __ldg(x_cur + v);
        const uint4 b0v       = __ldg(b0_v + v);
        uint4 xpv{};
        uint4 b1v{};
        if (i > 0) {
            xpv = __ldg(x_prev + v);
            b1v = __ldg(b1_v + v);
        }
        uint4 resv{};
        if constexpr (HasResidual) {
            resv = reinterpret_cast<const uint4*>(residual + col_off)[v];
        }

        const unsigned xw[4]{xv.x, xv.y, xv.z, xv.w};
        const unsigned b0w[4]{b0v.x, b0v.y, b0v.z, b0v.w};
        const unsigned xpw[4]{xpv.x, xpv.y, xpv.z, xpv.w};
        const unsigned b1w[4]{b1v.x, b1v.y, b1v.z, b1v.w};
        const unsigned rw[4]{resv.x, resv.y, resv.z, resv.w};
        unsigned ow[4];

        if (Group16 || (group_size & 7) == 0) {
            const std::int32_t g = Group16 ? (v >> 1) : (h0 / group_size);
            const float d0       = __bfloat162float(__ldg(d0_ptr + g));
            const float d1       = (i > 0) ? __bfloat162float(__ldg(d1_ptr + g)) : 0.0F;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 xf  = common::bf16x2_bits_to_float2(xw[p]);
                const float2 b0f = common::bf16x2_bits_to_float2(b0w[p]);
                float acc0       = (b0f.x + d0) * xf.x;
                float acc1       = (b0f.y + d0) * xf.y;
                if (i > 0) {
                    const float2 xpf = common::bf16x2_bits_to_float2(xpw[p]);
                    const float2 b1f = common::bf16x2_bits_to_float2(b1w[p]);
                    acc0             = fmaf(b1f.x + d1, xpf.x, acc0);
                    acc1             = fmaf(b1f.y + d1, xpf.y, acc1);
                }
                if constexpr (HasResidual) {
                    const float2 rf = common::bf16x2_bits_to_float2(rw[p]);
                    acc0 += rf.x;
                    acc1 += rf.y;
                }
                ow[p] = common::pack_bf16x2(acc0, acc1);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const std::int32_t g0 = (h0 + 2 * p) / group_size;
                const std::int32_t g1 = (h0 + 2 * p + 1) / group_size;
                const float2 xf       = common::bf16x2_bits_to_float2(xw[p]);
                const float2 b0f      = common::bf16x2_bits_to_float2(b0w[p]);
                float acc0            = (b0f.x + __bfloat162float(__ldg(d0_ptr + g0))) * xf.x;
                float acc1            = (b0f.y + __bfloat162float(__ldg(d0_ptr + g1))) * xf.y;
                if (i > 0) {
                    const float2 xpf = common::bf16x2_bits_to_float2(xpw[p]);
                    const float2 b1f = common::bf16x2_bits_to_float2(b1w[p]);
                    acc0             = fmaf(b1f.x + __bfloat162float(__ldg(d1_ptr + g0)), xpf.x, acc0);
                    acc1             = fmaf(b1f.y + __bfloat162float(__ldg(d1_ptr + g1)), xpf.y, acc1);
                }
                if constexpr (HasResidual) {
                    const float2 rf = common::bf16x2_bits_to_float2(rw[p]);
                    acc0 += rf.x;
                    acc1 += rf.y;
                }
                ow[p] = common::pack_bf16x2(acc0, acc1);
            }
        }
        reinterpret_cast<uint4*>(out + col_off)[v] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

template <bool HasResidual>
__global__ __launch_bounds__(256) void dynamic_grouped_conv_scalar_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ base_side,
    const __nv_bfloat16* __restrict__ delta, const __nv_bfloat16* residual,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* out, std::int32_t H,
    std::int32_t W, std::int32_t B, std::int32_t G, std::int32_t group_size,
    std::int32_t delta_stride, std::int32_t delta_side_off) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= W * B) { return; }
    const std::int32_t b       = col / W;
    const std::int32_t i       = col - b * W;
    const std::int64_t col_off = static_cast<std::int64_t>(col) * H;

    if (valid_columns != nullptr && i >= valid_columns[b]) {
        for (std::int32_t h = static_cast<std::int32_t>(threadIdx.x); h < H; h += 256) {
            out[col_off + h] = HasResidual ? residual[col_off + h] : __ushort_as_bfloat16(0U);
        }
        return;
    }

    const __nv_bfloat16* x_cur  = x + col_off;
    const __nv_bfloat16* x_prev = (i > 0) ? (x + static_cast<std::int64_t>(col - 1) * H) : nullptr;
    const __nv_bfloat16* b0_ptr = base_side;
    const __nv_bfloat16* b1_ptr = base_side + H;
    const __nv_bfloat16* d_col  = delta + static_cast<std::int64_t>(col) * delta_stride + delta_side_off;
    const __nv_bfloat16* d0_ptr = d_col;
    const __nv_bfloat16* d1_ptr = d_col + G;

    for (std::int32_t h = static_cast<std::int32_t>(threadIdx.x); h < H; h += 256) {
        const std::int32_t g = h / group_size;
        float acc = (__bfloat162float(b0_ptr[h]) + __bfloat162float(d0_ptr[g])) *
                    __bfloat162float(x_cur[h]);
        if (i > 0) {
            acc = fmaf(__bfloat162float(b1_ptr[h]) + __bfloat162float(d1_ptr[g]),
                       __bfloat162float(x_prev[h]), acc);
        }
        if constexpr (HasResidual) { acc += __bfloat162float(residual[col_off + h]); }
        out[col_off + h] = __float2bfloat16_rn(acc);
    }
}

} // namespace

void launch_dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                                 Tensor& out, DynamicGroupedConvOptions opts, cudaStream_t stream) {
    if (x.data == nullptr || base_kernel.data == nullptr || delta.data == nullptr ||
        out.data == nullptr || x.dtype != DType::BF16 || base_kernel.dtype != DType::BF16 ||
        delta.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !base_kernel.is_contiguous() || !delta.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument(
            "dynamic_grouped_conv: x, base_kernel, delta, out must be contiguous BF16");
    }
    if (opts.group_size <= 0 || (opts.side != 0 && opts.side != 1)) {
        throw std::invalid_argument("dynamic_grouped_conv: invalid group_size or side");
    }

    const std::int32_t H = x.ne[0];
    const std::int32_t W = x.ne[1];
    const std::int32_t B = x.ne[2];
    if (H <= 0 || W <= 0 || B <= 0 || x.ne[3] != 1 || (H % opts.group_size) != 0) {
        throw std::invalid_argument("dynamic_grouped_conv: invalid x shape [H, W, B]");
    }
    if (out.ne[0] != H || out.ne[1] != W || out.ne[2] != B || out.ne[3] != 1) {
        throw std::invalid_argument("dynamic_grouped_conv: out shape mismatch");
    }
    if (out.data == x.data) {
        throw std::invalid_argument("dynamic_grouped_conv: out must be disjoint from x");
    }

    const std::int32_t G = H / opts.group_size;
    const bool base_both =
        (base_kernel.ne[0] == H && base_kernel.ne[1] == 2 && base_kernel.ne[2] == 2 &&
         base_kernel.ne[3] == 1);
    const bool base_one =
        (base_kernel.ne[0] == H && base_kernel.ne[1] == 2 && base_kernel.ne[2] == 1 &&
         base_kernel.ne[3] == 1);
    if (!base_both && !base_one) {
        throw std::invalid_argument("dynamic_grouped_conv: base_kernel must be [H, 2, 2] or [H, 2]");
    }
    const auto* base_side = static_cast<const __nv_bfloat16*>(base_kernel.data) +
                            (base_both ? static_cast<std::int64_t>(opts.side) * 2 * H : 0LL);

    const std::int64_t total_cols = static_cast<std::int64_t>(W) * B;
    std::int32_t delta_stride     = 0;
    std::int32_t delta_side_off   = 0;
    if (delta.ne[0] == 4 * G &&
        static_cast<std::int64_t>(delta.ne[1]) * delta.ne[2] == total_cols && delta.ne[3] == 1) {
        delta_stride   = 4 * G;
        delta_side_off = opts.side * 2 * G;
    } else if (delta.ne[0] == 2 * G &&
               static_cast<std::int64_t>(delta.ne[1]) * delta.ne[2] == total_cols &&
               delta.ne[3] == 1) {
        delta_stride   = 2 * G;
        delta_side_off = 0;
    } else if (delta.ne[0] == G && delta.ne[1] == 2 &&
               static_cast<std::int64_t>(delta.ne[2]) * delta.ne[3] == total_cols) {
        delta_stride   = 2 * G;
        delta_side_off = 0;
    } else {
        throw std::invalid_argument("dynamic_grouped_conv: invalid delta shape");
    }

    const __nv_bfloat16* res_ptr = nullptr;
    if (opts.residual != nullptr && opts.residual->data != nullptr) {
        if (opts.residual->dtype != DType::BF16 || !opts.residual->is_contiguous() ||
            opts.residual->ne[0] != H || opts.residual->ne[1] != W || opts.residual->ne[2] != B ||
            opts.residual->ne[3] != 1) {
            throw std::invalid_argument("dynamic_grouped_conv: residual shape/dtype mismatch");
        }
        res_ptr = static_cast<const __nv_bfloat16*>(opts.residual->data);
    }

    const std::int32_t* val_ptr = nullptr;
    if (opts.valid_columns != nullptr && opts.valid_columns->data != nullptr) {
        if (opts.valid_columns->dtype != DType::I32 || !opts.valid_columns->is_contiguous() ||
            opts.valid_columns->ne[0] != B || opts.valid_columns->ne[1] != 1 ||
            opts.valid_columns->ne[2] != 1 || opts.valid_columns->ne[3] != 1) {
            throw std::invalid_argument("dynamic_grouped_conv: valid_columns must be I32 [B]");
        }
        val_ptr = static_cast<const std::int32_t*>(opts.valid_columns->data);
    }

    const bool aligned16 = ((H & 7) == 0) &&
                           (((reinterpret_cast<std::uintptr_t>(x.data) |
                              reinterpret_cast<std::uintptr_t>(base_side) |
                              reinterpret_cast<std::uintptr_t>(out.data) |
                              (res_ptr ? reinterpret_cast<std::uintptr_t>(res_ptr) : 0U)) &
                             15U) == 0U);

    const unsigned grid = static_cast<unsigned>(total_cols);
    const auto* xp      = static_cast<const __nv_bfloat16*>(x.data);
    const auto* dp      = static_cast<const __nv_bfloat16*>(delta.data);
    auto* op            = static_cast<__nv_bfloat16*>(out.data);
    if (aligned16) {
        const unsigned threads = grid <= 16 ? 64U : 128U;
        const dim3 stripes(
            grid, std::min(65535U, (static_cast<unsigned>(H / 8) + threads - 1U) / threads));
        if (res_ptr != nullptr) {
            if (opts.group_size == 16) {
                dynamic_grouped_conv_vec8_kernel<true, true><<<stripes, threads, 0, stream>>>(
                    xp, base_side, dp, res_ptr, val_ptr, op, H, W, B, G, opts.group_size,
                    delta_stride, delta_side_off);
            } else {
                dynamic_grouped_conv_vec8_kernel<true, false><<<stripes, threads, 0, stream>>>(
                    xp, base_side, dp, res_ptr, val_ptr, op, H, W, B, G, opts.group_size,
                    delta_stride, delta_side_off);
            }
        } else {
            if (opts.group_size == 16) {
                dynamic_grouped_conv_vec8_kernel<false, true><<<stripes, threads, 0, stream>>>(
                    xp, base_side, dp, res_ptr, val_ptr, op, H, W, B, G, opts.group_size,
                    delta_stride, delta_side_off);
            } else {
                dynamic_grouped_conv_vec8_kernel<false, false><<<stripes, threads, 0, stream>>>(
                    xp, base_side, dp, res_ptr, val_ptr, op, H, W, B, G, opts.group_size,
                    delta_stride, delta_side_off);
            }
        }
    } else {
        if (res_ptr != nullptr) {
            dynamic_grouped_conv_scalar_kernel<true><<<grid, 256U, 0, stream>>>(
                xp, base_side, dp, res_ptr, val_ptr, op, H, W, B, G, opts.group_size, delta_stride,
                delta_side_off);
        } else {
            dynamic_grouped_conv_scalar_kernel<false><<<grid, 256U, 0, stream>>>(
                xp, base_side, dp, res_ptr, val_ptr, op, H, W, B, G, opts.group_size, delta_stride,
                delta_side_off);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100::residual
