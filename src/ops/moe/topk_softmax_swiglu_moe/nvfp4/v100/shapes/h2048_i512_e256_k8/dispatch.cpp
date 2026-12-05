#include "ops/moe/topk_softmax_swiglu_moe/dispatch.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/v100/h2048_i512_e256_k8.h"

namespace ninfer::ops::detail::moe_complete {
namespace {
Plan select_plan(int tokens, int, ExpertSubsetKind) {
    const auto algorithm = tokens == 1   ? RouterAlgorithm::Vector
                           : tokens <= 8 ? RouterAlgorithm::TokenTile
                                         : RouterAlgorithm::Mma;
    return {.implementation = kernel::ExpertImplementation::Nvfp4H2048,
            .router         = {.algorithm    = algorithm,
                               .programmatic = false,
                               .network_topk = true}};
}
} // namespace

const ShapePolicy& nvfp4_h2048_i512_e256_k8() {
    static constexpr int boundaries[]{2, 9, 64, 65, 128};
    static const ShapePolicy policy{
        .select                = select_plan,
        .allocation_boundaries = boundaries,
        .all_slice_tokens      = kernel::nvfp4_h2048::kSliceTokens,
        .masked_slice_tokens   = kernel::nvfp4_h2048::kSliceTokens};
    return policy;
}

} // namespace ninfer::ops::detail::moe_complete
