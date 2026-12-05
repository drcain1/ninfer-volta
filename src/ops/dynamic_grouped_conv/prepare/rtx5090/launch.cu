#include "core/platform.h"
#include "ops/dynamic_grouped_conv/prepare/launch.h"
#if NINFER_TARGET_V100
#    include <stdexcept>
#else
#    include "ops/dynamic_grouped_conv/prepare/tma.cuh"
#endif

namespace ninfer::ops::detail::dynamic_grouped_conv::prepare {
#if !NINFER_TARGET_V100
namespace {
template <int Hidden>
void launch_profile(const NormSource& source, const Tensor& normalized, const Tensor& base,
                    const Weight& projection, Tensor& prepared, Tensor& finish,
                    cudaStream_t stream) {
    const int tokens = normalized.ne[1] * normalized.ne[2];
    if (tokens <= (Hidden <= 4096 ? 512 : 256))
        return launch_tma_fused<Hidden, 32, 64, 64, 16, 32, 3>(source, normalized, projection, base,
                                                               prepared, finish, stream);
    if (tokens <= 512)
        return launch_tma_fused<Hidden, 64, 64, 64, 32, 32, 3>(source, normalized, projection, base,
                                                               prepared, finish, stream);
    if (tokens <= 1024)
        return launch_tma_fused<Hidden, 64, 128, 64, 32, 32, 2>(source, normalized, projection,
                                                                base, prepared, finish, stream);
    launch_tma_fused<Hidden, 64, 128, 64, 32, 32, 2, true>(source, normalized, projection, base,
                                                           prepared, finish, stream);
}
} // namespace
#endif

void launch_fused(const NormSource& source, const Tensor& normalized, const Tensor& base,
                  const Weight& projection, Tensor& prepared, Tensor& finish, cudaStream_t stream) {
#if NINFER_TARGET_V100
    (void)source;
    (void)normalized;
    (void)base;
    (void)projection;
    (void)prepared;
    (void)finish;
    (void)stream;
    throw std::logic_error("dynamic_grouped_conv prepare: fused TMA path is unsupported on V100");
#else
    if (normalized.ne[0] == 2048)
        launch_profile<2048>(source, normalized, base, projection, prepared, finish, stream);
    else if (normalized.ne[0] == 4096)
        launch_profile<4096>(source, normalized, base, projection, prepared, finish, stream);
    else
        launch_profile<5120>(source, normalized, base, projection, prepared, finish, stream);
#endif
}
} // namespace ninfer::ops::detail::dynamic_grouped_conv::prepare
