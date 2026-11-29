#include "ops/linear/bias/bf16_launch.cuh"
#include "ops/linear/bias/dispatch.h"
#include "ops/linear/projection/bf16/v100/inkling2_schedules.cuh"

namespace ninfer::ops::detail::linear_bias {
namespace {

struct V100Bf16BiasRoutes {
    template <class S>
    static Launch gemv() {
        return linear_bias::gemv<S>;
    }

    template <class S>
    static Launch sliced() {
        return linear_bias::sliced<S>;
    }

    template <class S>
    static Launch mma() {
        return linear_bias::mma<S>;
    }
};

template <int K>
Launch select_v100_bias(int columns) {
    return v100_bf16::Schedules<K>::select(columns, V100Bf16BiasRoutes{});
}

} // namespace

Launch select_n768_k2304(int columns) { return select_v100_bias<2304>(columns); }
Launch select_n1024_k1024(int columns) { return select_v100_bias<1024>(columns); }
Launch select_n4096_k1024(int columns) { return select_v100_bias<1024>(columns); }
Launch select_n1024_k4096(int columns) { return select_v100_bias<4096>(columns); }

} // namespace ninfer::ops::detail::linear_bias
