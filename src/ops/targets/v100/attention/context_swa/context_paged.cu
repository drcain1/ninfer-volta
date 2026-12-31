#include "cuda_bridge.h"
#include "targets/v100/attention/context_swa/context_swa_hmma.cuh"

namespace ninfer::ops::v100_attn {

void launch_context_paged_attention(const ContextSwaLaunchArgs& args,
                                    const PagedKvDeviceDesc& paged, bool causal,
                                    cudaStream_t stream) {
    const CyclicRingDeviceDesc empty_ring{};
    if (causal) {
        dispatch_context_swa_split<true, ContextSwaVis::PagedFullCausal>(args, paged, empty_ring,
                                                                         stream);
    } else {
        dispatch_context_swa_split<true, ContextSwaVis::PagedFullNonCausal>(args, paged, empty_ring,
                                                                            stream);
    }
}

} // namespace ninfer::ops::v100_attn
