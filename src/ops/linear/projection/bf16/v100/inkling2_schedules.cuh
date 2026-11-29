#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/linear/kernels/bf16/bf16_schedule.cuh"

#include <type_traits>

namespace ninfer::ops::detail::v100_bf16 {

template <int K, bool SmallN = false, bool KTail = (K % 256 != 0)>
struct Schedules {
    template <class S>
    using Wrap = std::conditional_t<KTail, Bf16KTailSchedule<Bf16ScheduleInstance<S, K>>,
                                    Bf16ScheduleInstance<S, K>>;

    using Gemv = Wrap<Bf16A16GemvSchedule<SmallN ? 1 : 4, 1, 1, 8, 4,
                                          Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                                          Bf16PhaseOrder::Sequential, 1, 1, 4, 2>>;
    using Sliced8 = Wrap<Bf16A16SlicedKMmaSchedule<16, 8, 4, 32, 2>>;
    using Sliced16 = Wrap<Bf16A16SlicedKMmaSchedule<32, 16, 4, 32, 2>>;
    using Mma = Wrap<Bf16A16MmaSchedule<SmallN ? 32 : 64, 32, 64, SmallN ? 16 : 32, 16, 2, 2,
                                        Cache::cg, Cache::cg, Bf16MmaFragmentPipeline::PingPong,
                                        Bf16MmaRaster::TokenFast>>;

    template <class Routes>
    static auto select(int tokens, const Routes& routes) {
        if (tokens == 1) return routes.template gemv<Gemv>();
        if (tokens <= 8) return routes.template sliced<Sliced8>();
        if (tokens <= 32) return routes.template sliced<Sliced16>();
        return routes.template mma<Mma>();
    }
};

} // namespace ninfer::ops::detail::v100_bf16
