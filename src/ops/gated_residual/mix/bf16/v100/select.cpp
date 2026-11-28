#include "ops/gated_residual/mix/bf16/implementation.h"
#include "ops/gated_residual/mix/bf16/select.h"
#include "ops/gated_residual/mix/bf16/workspace.h"

namespace ninfer::ops::detail::hc::mix::bf16 {
Plan select_plan(Kind, std::int32_t columns) {
    validate_interval(columns, columns);
    return {Down::Simt, Up::Gemv};
}

std::size_t capacity(Weights weights, std::int32_t first, std::int32_t last) {
    describe_weights(weights);
    validate_interval(first, last);
    return layout(weights.kind, last, 1).bytes;
}
} // namespace ninfer::ops::detail::hc::mix::bf16
