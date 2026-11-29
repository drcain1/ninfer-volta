#include "ops/moe/routed_swiglu/cuda/dispatch.h"

#include <array>

namespace ninfer::ops::detail::moe_routed {
namespace {
using softcap::Schedule;

constexpr int kV100SliceTokens = 2048;
constexpr std::array<int, 4> kAllocationBoundaries{2, 3, 65, 129};

Plan select_plan(const SwiGLUProfile&, int tokens, int) {
    Plan plan;
    plan.implementation = Implementation::SoftcapNvfp4;
    if (tokens <= 1) {
        plan.softcap = {.schedule              = Schedule::VectorComplete,
                        .columns               = 0,
                        .single_block_grouping = true};
    } else if (tokens <= 2) {
        plan.softcap = {.schedule              = Schedule::VectorDecodeSplit,
                        .columns               = 0,
                        .single_block_grouping = true};
    } else {
        const int columns = tokens <= 128 ? 8 : 64;
        plan.softcap      = {.schedule              = Schedule::Bf16Mma,
                             .columns               = columns,
                             .single_block_grouping = tokens <= softcap::single_block_tokens};
    }
    return plan;
}
} // namespace

const ShapePolicy& nvfp4_mul_h2304_i1152_e128_k8() {
    static const ShapePolicy shape{.select                = select_plan,
                                   .allocation_boundaries = kAllocationBoundaries,
                                   .all_slice_tokens      = kV100SliceTokens,
                                   .masked_slice_tokens   = kV100SliceTokens,
                                   .scaled_shared         = false};
    return shape;
}
} // namespace ninfer::ops::detail::moe_routed
