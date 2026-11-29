#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"
#include "ops/linear/projection/bf16/v100/inkling2_schedules.cuh"

namespace ninfer::ops::detail {
namespace {
template <int K, bool SmallN = false>
Bf16Launch select_v100_bf16(std::int32_t tokens) {
    return v100_bf16::Schedules<K, SmallN>::select(tokens, Bf16ContiguousRoutes{});
}
} // namespace

Bf16Launch select_bf16_n32_k2304(std::int32_t tokens) { return select_v100_bf16<2304, true>(tokens); }
Bf16Launch select_bf16_n1024_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n768_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n8576_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n6528_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n5120_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n2048_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n18432_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n2304_k3072(std::int32_t tokens) { return select_v100_bf16<3072>(tokens); }
Bf16Launch select_bf16_n200064_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n2304_k9216(std::int32_t tokens) { return select_v100_bf16<9216>(tokens); }
Bf16Launch select_bf16_n3072_k1024(std::int32_t tokens) { return select_v100_bf16<1024>(tokens); }
Bf16Launch select_bf16_n1024_k1024(std::int32_t tokens) { return select_v100_bf16<1024>(tokens); }
Bf16Launch select_bf16_n4096_k1024(std::int32_t tokens) { return select_v100_bf16<1024>(tokens); }
Bf16Launch select_bf16_n1024_k4096(std::int32_t tokens) { return select_v100_bf16<4096>(tokens); }
Bf16Launch select_bf16_n1024_k1200(std::int32_t tokens) { return select_v100_bf16<1200>(tokens); }
Bf16Launch select_bf16_n4096_k4096(std::int32_t tokens) { return select_v100_bf16<4096>(tokens); }
Bf16Launch select_bf16_n2304_k4096(std::int32_t tokens) { return select_v100_bf16<4096>(tokens); }

} // namespace ninfer::ops::detail
