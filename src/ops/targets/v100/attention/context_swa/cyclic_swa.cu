#include "cuda_bridge.h"
#include "targets/v100/attention/context_swa/context_swa_hmma.cuh"

namespace ninfer::ops::v100_attn {

void launch_cyclic_swa_symmetric(const ContextSwaLaunchArgs& args,
                                 const CyclicRingDeviceDesc& ring, cudaStream_t stream) {
    const PagedKvDeviceDesc empty_paged{};
    auto launch = args;
    if (args.split.uses_partials && !args.split_plan && args.geom.head_dim == 128 &&
        args.geom.group_size() == 4 && args.tokens == 16 && args.batch * args.geom.kv_heads >= 64 &&
        args.mod.logit_softcap == 0.0F && !args.mod.sinks && !args.mod.output_gate &&
        context_swa_hmma_aligned<false>(args, empty_paged, ring)) {
        launch.split.pool_splits   = args.batch;
        launch.split.uses_partials = false;
    }
    dispatch_context_swa_split<false, ContextSwaVis::CyclicSymmetric>(launch, empty_paged, ring,
                                                                      stream);
}

void launch_cyclic_swa_causal(const ContextSwaLaunchArgs& args, const CyclicRingDeviceDesc& ring,
                              cudaStream_t stream) {
    const PagedKvDeviceDesc empty_paged{};
    dispatch_context_swa_split<false, ContextSwaVis::CyclicCausal>(args, empty_paged, ring, stream);
}

void launch_cyclic_swa_blockwide(const ContextSwaLaunchArgs& args, const CyclicRingDeviceDesc& ring,
                                 cudaStream_t stream) {
    const PagedKvDeviceDesc empty_paged{};
    dispatch_context_swa_split<false, ContextSwaVis::CyclicBlockWide>(args, empty_paged, ring,
                                                                      stream);
}

} // namespace ninfer::ops::v100_attn
