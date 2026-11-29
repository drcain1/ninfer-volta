#include "ops/linear/swiglu/bf16/paired.cuh"
#include "ops/linear/swiglu/dispatch.h"

namespace ninfer::ops::detail {
namespace {

constexpr int kInputRows    = 2304;
constexpr int kIntermediate = 9216;

template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, kInputRows>;

using Sliced8 = SwiGluBf16SlicedSchedule<
    StaticK<Bf16A16SlicedKMmaSchedule<16, 8, 4, 32, 2, Cache::cg, Cache::cg, 1, 1,
                                      Bf16MmaRaster::TokenFast>>,
    kIntermediate>;
using Sliced32 = SwiGluBf16SlicedSchedule<
    StaticK<Bf16A16SlicedKMmaSchedule<16, 32, 4, 32, 2, Cache::cg, Cache::cg, 1, 1,
                                      Bf16MmaRaster::TokenFast>>,
    kIntermediate>;

} // namespace

void launch_bf16_swiglu_n18432_k2304(const Tensor& x, const Weight& w, Tensor& y,
                                     cudaStream_t stream) {
    const auto p = bf16_a16_operands(x, w);
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(y.data), kIntermediate};
    if (p.tokens == 1) {
        swiglu_bf16_paired_gemv<kInputRows, kIntermediate>
            <<<kIntermediate / 4, 128, 0, stream>>>(p.x, p.weight, out, SwiGluProduct{});
        CUDA_CHECK(cudaGetLastError());
    } else if (p.tokens <= 8) {
        launch_bf16_a16_sliced_k_mma<Sliced8>(p, out, SwiGluBf16FragmentEpilogue<SwiGluProduct>{},
                                              stream);
    } else {
        launch_bf16_a16_sliced_k_mma<Sliced32>(p, out, SwiGluBf16FragmentEpilogue<SwiGluProduct>{},
                                               stream);
    }
}

} // namespace ninfer::ops::detail
