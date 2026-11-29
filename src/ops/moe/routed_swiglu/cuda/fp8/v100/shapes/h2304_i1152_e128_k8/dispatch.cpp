#include "ops/moe/routed_swiglu/cuda/dispatch.h"

#include <array>

namespace ninfer::ops::detail::moe_routed {
namespace {
using mxfp8_softcap::Schedule;

constexpr int kV100SliceTokens = 2048;
constexpr std::array<int, 3> kAllocationBoundaries{3, 65, 129};

Plan select_plan(const SwiGLUProfile&, int tokens, int) {
    Plan out;
    out.implementation = Implementation::SoftcapMxfp8;
    if (tokens <= 2) {
        out.mxfp8 = {.schedule     = Schedule::Vector,
                     .gate_a8      = false,
                     .down_a8      = false,
                     .single_block = true};
    } else {
        out.mxfp8 = {.schedule     = tokens <= 128 ? Schedule::Grouped8 : Schedule::Grouped64,
                     .gate_a8      = false,
                     .down_a8      = false,
                     .single_block = tokens <= mxfp8_softcap::single_block_tokens};
    }
    return out;
}
} // namespace

const ShapePolicy& mxfp8_h2304_i1152_e128_k8() {
    static const ShapePolicy policy{.select                = select_plan,
                                    .allocation_boundaries = kAllocationBoundaries,
                                    .all_slice_tokens      = kV100SliceTokens,
                                    .masked_slice_tokens   = kV100SliceTokens,
                                    .scaled_shared         = false};
    return policy;
}
} // namespace ninfer::ops::detail::moe_routed
