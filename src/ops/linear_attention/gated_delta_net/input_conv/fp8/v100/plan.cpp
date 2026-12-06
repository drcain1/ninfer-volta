#include "ops/linear_attention/gated_delta_net/input_conv/fp8/n12288_k2048.h"

namespace ninfer::ops::detail::gdn_fp8_n12288_k2048 {

int early_a8_upper_bound() { return 0; }

gdn_input::ConvPlan select_conv_plan(LinearPolicy /*policy*/, gdn_input::Batch batch) {
    using namespace gdn_input;
    return {{Compute::A16},
            ConvKernel::Materialized,
            batch.rows == 1 ? ProjectedConvKernel::TokenParallel
                            : ProjectedConvKernel::Sequential};
}

} // namespace ninfer::ops::detail::gdn_fp8_n12288_k2048
