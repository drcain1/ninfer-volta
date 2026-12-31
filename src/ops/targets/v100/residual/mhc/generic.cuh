#pragma once

#include "targets/v100/residual/mhc/coefficients.cuh"
#include "targets/v100/residual/mhc/residual.cuh"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/launch.h"

#include <algorithm>

namespace ninfer::ops::v100::residual::mhc {
namespace {

using Bf16                 = __nv_bfloat16;
constexpr int kGenThreads  = 256;

template <bool Extended, bool HasAux>
__global__ __launch_bounds__(kGenThreads) void generic_post(Operands o, float* means,
                                                            int features) {
    extern __shared__ Bf16 old[];
    const int h          = o.geometry.hidden;
    const int s          = o.geometry.streams;
    const int tid        = static_cast<int>(threadIdx.x);
    const std::int64_t m = static_cast<std::int64_t>(blockIdx.x);
    const auto* x        = static_cast<const Bf16*>(o.residual) + m * s * h;
    const auto* y        = static_cast<const Bf16*>(o.block) + m * h;
    for (int start = 0; start < h; start += features) {
        const int n = min(features, h - start);
        for (int i = tid; i < s * n; i += kGenThreads) { old[i] = x[(i / n) * h + start + (i % n)]; }
        __syncthreads();
        if (tid < n) {
            const int d = start + tid;
            float block = __bfloat162float(y[d]);
            if constexpr (HasAux) {
                block += __bfloat162float(static_cast<const Bf16*>(o.aux)[m * h + d]);
            }
            float mean = 0.0F;
            for (int j = 0; j < s; ++j) {
                float v = 0.0F;
                for (int i = 0; i < s; ++i) {
                    v = fmaf(o.mix[(m * s + i) * s + j], __bfloat162float(old[i * n + tid]), v);
                }
                const auto word = __float2bfloat16_rn(fmaf(o.post[m * s + j], block, v));
                if (o.updated != nullptr) {
                    static_cast<Bf16*>(o.updated)[(m * s + j) * h + d] = word;
                }
                if constexpr (Extended) {
                    if (o.collapse_pre_mix != nullptr) {
                        mean = fmaf(o.collapse_pre_mix[m * s + j], __bfloat162float(word), mean);
                        continue;
                    }
                }
                mean += __bfloat162float(word);
            }
            if (means != nullptr) {
                float value = mean / static_cast<float>(s);
                if constexpr (Extended) {
                    if (o.collapse_pre_mix != nullptr) { value = mean; }
                    if (o.collapsed_pre_norm_out != nullptr) {
                        static_cast<Bf16*>(o.collapsed_pre_norm_out)[m * h + d] =
                            __float2bfloat16_rn(value);
                    }
                }
                means[m * h + d] = value;
            }
            if (o.mean_tap != nullptr) {
                static_cast<Bf16*>(o.mean_tap)[tap_offset(o, m) + d] =
                    __float2bfloat16_rn(mean / static_cast<float>(s));
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGenThreads) void generic_pre(Operands o, float* work, bool expand) {
    const int h          = o.geometry.hidden;
    const int s          = o.geometry.streams;
    const int k          = h * s;
    const int tid        = static_cast<int>(threadIdx.x);
    const std::int64_t m = static_cast<std::int64_t>(blockIdx.x);
    auto* gates          = work + m * s;
    auto* mix            = o.next_mix + m * s * s;
    const auto* x        = static_cast<const Bf16*>(o.residual) + m * (expand ? h : k);
    const auto* w        = static_cast<const Bf16*>(o.projection);
    __shared__ float sums[kGenThreads / 32];
    __shared__ float inv;

    float ss = 0.0F;
    for (int d = tid; d < k; d += kGenThreads) {
        const auto word = x[expand ? (d % h) : d];
        if (expand) { static_cast<Bf16*>(o.updated)[m * k + d] = word; }
        const float wf = __bfloat162float(word);
        ss             = fmaf(wf, wf, ss);
    }
    ss = common::block_reduce_sum<kGenThreads>(ss, sums);
    if (tid == 0) { inv = rsqrtf(ss / static_cast<float>(k) + o.parameters.coeff_epsilon); }
    __syncthreads();
    if (expand) { x = static_cast<const Bf16*>(o.updated) + m * k; }

    for (int a = 0; a < s * (s + 2); ++a) {
        float dot = 0.0F;
        for (int d = tid; d < k; d += kGenThreads) {
            dot = fmaf(__bfloat162float(x[d]),
                       __bfloat162float(w[static_cast<std::int64_t>(a) * k + d]), dot);
        }
        dot = common::block_reduce_sum<kGenThreads>(dot, sums);
        if (tid == 0) {
            const float z = fmaf(coefficient(o.scale, o.scale_type, min(2, a / s)), dot * inv,
                                 coefficient(o.base, o.base_type, a));
            if (a < s) {
                gates[a] = common::sigmoid(z) + o.parameters.pre_epsilon;
            } else if (a < 2 * s) {
                o.next_post[m * s + a - s] = common::sigmoid(z) * o.parameters.post_multiplier;
            } else {
                mix[a - 2 * s] = z;
            }
        }
        __syncthreads();
    }

    const float eps = o.parameters.sinkhorn_epsilon;
    for (int it = 0; it < o.parameters.sinkhorn_iters; ++it) {
        for (int i = tid; i < s; i += kGenThreads) {
            float* row = mix + i * s;
            if (it == 0) {
                float mx = row[0];
                for (int j = 1; j < s; ++j) { mx = fmaxf(mx, row[j]); }
                for (int j = 0; j < s; ++j) { row[j] = expf(row[j] - mx); }
            }
            float sum = 0.0F;
            for (int j = 0; j < s; ++j) { sum += row[j]; }
            for (int j = 0; j < s; ++j) {
                row[j] = (it == 0) ? (row[j] / sum + eps) : (row[j] / (sum + eps));
            }
        }
        __syncthreads();
        for (int j = tid; j < s; j += kGenThreads) {
            float sum = 0.0F;
            for (int i = 0; i < s; ++i) { sum += mix[i * s + j]; }
            for (int i = 0; i < s; ++i) { mix[i * s + j] /= (sum + eps); }
        }
        __syncthreads();
    }
}

template <bool Mean>
__global__ __launch_bounds__(kGenThreads) void generic_norm(Operands o, const float* work) {
    const int h          = o.geometry.hidden;
    const int s          = o.geometry.streams;
    const int tid        = static_cast<int>(threadIdx.x);
    const std::int64_t m = static_cast<std::int64_t>(blockIdx.x);
    __shared__ float sums[kGenThreads / 32];
    __shared__ float inv;
    auto value = [&](int d) -> float {
        if constexpr (Mean) { return work[m * h + d]; }
        float v = 0.0F;
        for (int i = 0; i < s; ++i) {
            v = fmaf(work[m * s + i],
                     __bfloat162float(static_cast<const Bf16*>(o.residual)[(m * s + i) * h + d]),
                     v);
        }
        return v;
    };
    float ss = 0.0F;
    for (int d = tid; d < h; d += kGenThreads) {
        const float v = value(d);
        ss            = fmaf(v, v, ss);
    }
    ss = common::block_reduce_sum<kGenThreads>(ss, sums);
    if (tid == 0) { inv = rsqrtf(ss / static_cast<float>(h) + o.parameters.branch_epsilon); }
    __syncthreads();
    for (int d = tid; d < h; d += kGenThreads) {
        static_cast<Bf16*>(o.output)[m * h + d] =
            __float2bfloat16_rn(value(d) * inv * coefficient(o.gamma, o.gamma_type, d));
    }
}

template <bool Extended, bool HasAux>
void launch_generic(Form f, Operands o, float* work, const ExecutionView& e) {
    const auto stream = cuda_stream_of(e);
    if (f == Form::Post || f == Form::PostPre || f == Form::PostMeanNorm) {
        const int s        = o.geometry.streams;
        const int features = std::max(1, std::min(kGenThreads, 8192 / s));
        if (s > 24576) {
            (void)common::prepare_shared<96 * 1024, generic_post<Extended, HasAux>>(e.device_id());
        }
        generic_post<Extended, HasAux>
            <<<o.columns, kGenThreads, static_cast<std::size_t>(2 * s * features), stream>>>(
                o, f == Form::PostMeanNorm ? work : nullptr, features);
        CUDA_CHECK(cudaGetLastError());
        o.residual = o.updated;
    }
    if (f == Form::PostMeanNorm) {
        generic_norm<true><<<o.columns, kGenThreads, 0, stream>>>(o, work);
    } else if (f != Form::Post) {
        auto* gates = o.next_pre ? o.next_pre : work;
        generic_pre<<<o.columns, kGenThreads, 0, stream>>>(o, gates, f == Form::ExpandPre);
        CUDA_CHECK(cudaGetLastError());
        if (f == Form::ExpandPre) { o.residual = o.updated; }
        generic_norm<false>
            <<<o.columns, kGenThreads, 0, stream>>>(o, o.external_pre_mix ? o.external_pre_mix : gates);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace
} // namespace ninfer::ops::v100::residual::mhc
