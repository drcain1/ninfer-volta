#include "targets/v100/residual/mhc/launch.h"

#include "targets/v100/residual/mhc/expand_finish.cuh"
#include "targets/v100/residual/mhc/generic.cuh"
#include "targets/v100/residual/mhc/post.cuh"
#include "targets/v100/residual/mhc/post_mean_norm.cuh"
#include "targets/v100/residual/mhc/post_mean_norm_split.cuh"
#include "targets/v100/residual/mhc/pre_finish.cuh"
#include "targets/v100/residual/mhc/projection_hmma.cuh"
#include "targets/v100/residual/mhc/projection_vector.cuh"

#include "cuda_bridge.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::v100::residual::mhc {
namespace {

constexpr std::int64_t kGridLimit = 2147483647;

template <int D, Form F, int Hidden, bool Tap = false, bool HasAux = false>
void launch_projection_partition(Operands o, float* scratch, cudaStream_t stream) {
    constexpr int kTokens = MhcHmmaShared::kTokens;
    const auto tiles = ((static_cast<std::int64_t>(o.columns) + kTokens - 1) / kTokens) * (D / Hidden);
    for (std::int64_t offset = 0; offset < tiles; offset += kGridLimit) {
        const auto count = static_cast<unsigned>(std::min(kGridLimit, tiles - offset));
        projection_partition_v100_kernel<D, F, Hidden, Tap, HasAux>
            <<<count, 128, 0, stream>>>(o, scratch, offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int D, class Gamma, Form F, bool Extended, bool Tap = false, bool HasAux = false>
void launch_single_pass(Operands o, cudaStream_t stream) {
    constexpr int kTokens = MhcHmmaShared::kTokens;
    const auto tiles      = (static_cast<std::int64_t>(o.columns) + kTokens - 1) / kTokens;
    for (std::int64_t offset = 0; offset < tiles; offset += kGridLimit) {
        const auto count = static_cast<unsigned>(std::min(kGridLimit, tiles - offset));
        pre_single_pass_v100_kernel<D, Gamma, F, Extended, Tap, HasAux>
            <<<count, 128, 0, stream>>>(o, offset);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int D, class Gamma, Form F, bool Extended, bool Tap = false, bool HasAux = false>
void launch_pre_v100(Operands o, Plan p, float* scratch, cudaStream_t stream) {
    constexpr int kFinishBlock = (D == 4096) ? 256 : 320;
    if (p.method == Method::VectorProjection) {
        if constexpr (F == Form::Pre || F == Form::ExpandPre) {
            constexpr int kParts   = D / 512;
            constexpr int kThreads = 256;
            projection_vector_kernel<D, F, kParts, kThreads>
                <<<dim3(kParts, kRows), kThreads, 0, stream>>>(o, scratch);
            CUDA_CHECK(cudaGetLastError());
            if constexpr (F == Form::ExpandPre && !Extended) {
                expand_finish_v100_kernel<D, Gamma, kFinishBlock>
                    <<<o.columns, kFinishBlock, 0, stream>>>(o, scratch, kParts);
            } else {
                pre_finish_v100_kernel<D, Gamma, Extended, F == Form::ExpandPre, kFinishBlock>
                    <<<o.columns, kFinishBlock, 0, stream>>>(o, scratch, kParts);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        } else {
            throw std::logic_error("mhc: invalid vector projection plan");
        }
    }

    if (p.hidden_tile == 64) {
        launch_projection_partition<D, F, 64, Tap, HasAux>(o, scratch, stream);
    } else if (p.hidden_tile == 128) {
        launch_projection_partition<D, F, 128, Tap, HasAux>(o, scratch, stream);
    } else if (p.hidden_tile == 256) {
        launch_projection_partition<D, F, 256, Tap, HasAux>(o, scratch, stream);
    } else {
        throw std::logic_error("mhc: unsupported hidden_tile");
    }

    if constexpr (F == Form::PostPre) { o.residual = o.updated; }
    if constexpr (F == Form::ExpandPre && !Extended) {
        expand_finish_v100_kernel<D, Gamma, kFinishBlock>
            <<<o.columns, kFinishBlock, 0, stream>>>(o, scratch, p.partials);
    } else {
        pre_finish_v100_kernel<D, Gamma, Extended, F == Form::ExpandPre, kFinishBlock>
            <<<o.columns, kFinishBlock, 0, stream>>>(o, scratch, p.partials);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int D, class Gamma, bool Extended, bool HasAux>
void launch_typed(Form form, Operands o, Plan p, void* scratch, const ExecutionView& e) {
    auto* partial     = static_cast<float*>(scratch);
    const auto stream = cuda_stream_of(e);

    switch (form) {
    case Form::Pre:
        if (p.method == Method::ClusterProjection) {
            launch_single_pass<D, Gamma, Form::Pre, Extended>(o, stream);
        } else {
            launch_pre_v100<D, Gamma, Form::Pre, Extended>(o, p, partial, stream);
        }
        return;
    case Form::ExpandPre:
        if (p.method == Method::ClusterProjection) {
            launch_single_pass<D, Gamma, Form::ExpandPre, Extended>(o, stream);
        } else {
            launch_pre_v100<D, Gamma, Form::ExpandPre, Extended>(o, p, partial, stream);
        }
        return;
    case Form::PostPre: {
        const auto submit = [&]<bool Tap>() {
            if (p.method == Method::ClusterProjection) {
                launch_single_pass<D, Gamma, Form::PostPre, Extended, Tap, HasAux>(o, stream);
            } else {
                launch_pre_v100<D, Gamma, Form::PostPre, Extended, Tap, HasAux>(o, p, partial, stream);
            }
        };
        if (o.mean_tap != nullptr) {
            submit.template operator()<true>();
        } else {
            submit.template operator()<false>();
        }
        return;
    }
    case Form::PostMeanNorm:
        if (p.method == Method::SplitMean) {
            if (p.partials == D / 128) {
                post_mean_norm_partial_kernel<D, 128, 1, Extended, HasAux>
                    <<<o.columns * (D / 128), 128, 0, stream>>>(o, partial);
                CUDA_CHECK(cudaGetLastError());
                post_mean_norm_finish_kernel<D, Gamma, D / 128, 128, 4>
                    <<<o.columns * (D / 512), 128, 0, stream>>>(o, partial);
            } else {
                post_mean_norm_partial_kernel<D, 128, 2, Extended, HasAux>
                    <<<o.columns * (D / 256), 128, 0, stream>>>(o, partial);
                CUDA_CHECK(cudaGetLastError());
                post_mean_norm_finish_kernel<D, Gamma, D / 256, 128, 4>
                    <<<o.columns * (D / 512), 128, 0, stream>>>(o, partial);
            }
        } else if (p.method == Method::ClusterMean || p.output_vector == 8) {
            post_mean_norm_vector_kernel<D, Gamma, D / 16, 8, Extended, HasAux>
                <<<o.columns, D / 16, 0, stream>>>(o);
        } else {
            constexpr int kVecThreads = (D == 4096) ? 1024 : 640;
            post_mean_norm_vector_kernel<D, Gamma, kVecThreads, 4, Extended, HasAux>
                <<<o.columns, kVecThreads, 0, stream>>>(o);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    case Form::Post: {
        const auto tiles = static_cast<std::int64_t>(o.columns) * (D / p.hidden_tile);
        for (std::int64_t offset = 0; offset < tiles; offset += kGridLimit) {
            const auto count = static_cast<unsigned>(std::min(kGridLimit, tiles - offset));
            if (p.output_vector == 8) {
                if (p.method == Method::StreamingPost) {
                    post_register_kernel<D, HasAux, 128, 8, true><<<count, 128, 0, stream>>>(o, offset);
                } else {
                    post_register_kernel<D, HasAux, 128, 8, false><<<count, 128, 0, stream>>>(o, offset);
                }
            } else if (p.output_vector == 4) {
                if (p.output_threads == 128) {
                    post_vector_kernel<D, HasAux, 128, 4, false><<<count, 128, 0, stream>>>(o, offset);
                } else if (p.method == Method::StreamingPost) {
                    post_vector_kernel<D, HasAux, 256, 4, true><<<count, 256, 0, stream>>>(o, offset);
                } else {
                    post_vector_kernel<D, HasAux, 256, 4, false><<<count, 256, 0, stream>>>(o, offset);
                }
            } else if (p.output_vector == 2) {
                post_register_kernel<D, HasAux, 128, 2, false><<<count, 128, 0, stream>>>(o, offset);
            } else {
                post_kernel<D, HasAux, 512><<<count, 512, 0, stream>>>(o, offset);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    }
}

} // namespace

void launch(Form form, const Dispatch& dispatch, const ExecutionView& e) {
    const auto& [o, p, scratch] = dispatch;
    const bool extended =
        (o.next_pre != nullptr) || (o.collapse_pre_mix != nullptr) ||
        (o.collapsed_pre_norm_out != nullptr);
    auto submit = [&]<bool Extended, bool HasAux>() {
        if (p.method == Method::Generic) {
            launch_generic<Extended, HasAux>(form, o, scratch, e);
            return;
        }
        auto run = [&]<int D>() {
            if (o.gamma_type == DType::FP32) {
                launch_typed<D, float, Extended, HasAux>(form, o, p, scratch, e);
            } else {
                launch_typed<D, __nv_bfloat16, Extended, HasAux>(form, o, p, scratch, e);
            }
        };
        if (o.geometry.hidden == 4096) {
            run.template operator()<4096>();
        } else {
            run.template operator()<5120>();
        }
    };
    if (extended) {
        if (o.aux != nullptr) {
            submit.template operator()<true, true>();
        } else {
            submit.template operator()<true, false>();
        }
    } else {
        if (o.aux != nullptr) {
            submit.template operator()<false, true>();
        } else {
            submit.template operator()<false, false>();
        }
    }
}

} // namespace ninfer::ops::v100::residual::mhc
