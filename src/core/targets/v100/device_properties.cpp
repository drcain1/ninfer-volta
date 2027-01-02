#include "ninfer/core/device.h"

namespace ninfer {

void apply_target_device_properties(std::int32_t, DeviceProperties& properties) {
    properties.adaptive_spec_defaults = AdaptiveSpecDefaults{
        .min_accept_to_expand       = 0.50,
        .max_accept_to_shrink       = 0.22,
        .max_adaptive_verify_tokens = 16U,
        .min_adaptive_draft_tokens  = 2U,
        .promote_batch_draft_budget = true,
    };
}

} // namespace ninfer
