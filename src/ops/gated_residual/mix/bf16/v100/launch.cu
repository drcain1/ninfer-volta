#include "ops/gated_residual/mix/bf16/launch.h"
#include "ops/gated_residual/mix/bf16/kernel/output.cuh"
#include "ops/gated_residual/mix/bf16/kernel/up_gemv_mix.cuh"
#include "ops/linear/kernels/bf16/bf16_template_launch.cuh"

namespace ninfer::ops::detail::hc::mix::bf16 {
namespace {
using Schedule = Bf16ScheduleInstance<
    Bf16A16SimtSchedule<4, 2, 1, 8, 4, 2, Bf16SimtActivationAccess::DirectStream,
                        Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 4, 1, 2, 2>,
    kResidualWidth>;

template <Kind Form>
void down(Operands o, Scratch scratch, cudaStream_t stream) {
    const Bf16A16Operands p{static_cast<const __nv_bfloat16*>(o.normalized),
                            static_cast<const __nv_bfloat16*>(o.down), down_rows(Form),
                            kResidualWidth, o.columns};
    launch_bf16_a16_simt<Schedule>(
        p, DownOutput<Form>{static_cast<__nv_bfloat16*>(scratch.activation), o.injection},
        LinearIdentityEpilogue{}, stream);
}
} // namespace

void launch(Kind kind, Operands o, Plan, Scratch scratch, CudaExecutionView execution) {
    const auto stream = execution.stream();
    if (kind == Kind::Block)
        down<Kind::Block>(o, scratch, stream);
    else
        down<Kind::Final>(o, scratch, stream);

    common::for_each_token_slice(o.columns, 1, [&](int offset, int count) {
        up_gemv_mix_kernel<<<dim3(kWidth / 16, count), 128, 0, stream>>>(
            o, static_cast<const __nv_bfloat16*>(scratch.activation), offset);
        CUDA_CHECK(cudaGetLastError());
    });
}
} // namespace ninfer::ops::detail::hc::mix::bf16
