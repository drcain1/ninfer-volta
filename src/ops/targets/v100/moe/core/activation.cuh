#pragma once

#include "ninfer/ops/moe/types.h"
#include "shared/cuda/primitives/math.cuh"

#include <cfloat>
#include <cmath>

namespace ninfer::ops::v100::moe {

struct SwiGluAct {
    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        return common::silu(gate) * up;
    }
};

struct ClampedSwiGluAct {
    float limit = 0.0F;

    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        return common::silu(fminf(gate, limit)) * fmaxf(-limit, fminf(up, limit));
    }
};

struct SoftcappedSwiGluAct {
    float gate_cap = 1.0F;
    float up_cap   = 1.0F;
    float gate_inv = 1.0F;
    float up_inv   = 1.0F;

    __host__ explicit SoftcappedSwiGluAct(float gc, float uc) noexcept
        : gate_cap(gc), up_cap(uc), gate_inv(safe_inv(gc)), up_inv(safe_inv(uc)) {}

    __host__ static float safe_inv(float cap) noexcept {
        const float v = 1.0F / cap;
        return (v >= FLT_MIN && v <= FLT_MAX) ? v : 0.0F;
    }

    __device__ __forceinline__ static float apply_cap(float raw, float cap, float inv) noexcept {
        const float arg = inv != 0.0F ? (raw * inv) : __fdiv_rn(raw, cap);
        const float bounded = tanhf(arg);
        return fabsf(arg) < 0x1p-12F ? raw : (cap * bounded);
    }

    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        const float sig = common::sigmoid(gate);
        return (apply_cap(gate, gate_cap, gate_inv) * sig) * apply_cap(up, up_cap, up_inv);
    }
};

struct GeGluAct {
    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        constexpr float kSqrt2OverPi = 0.79788456080286535588F;
        const float inner            = kSqrt2OverPi * (gate + 0.044715F * gate * gate * gate);
        const float t                = tanhf(inner);
        return (0.5F * gate * (1.0F + t)) * up;
    }
};

struct Relu2Act {
    __device__ __forceinline__ float operator()(float gate, float up) const noexcept {
        const float r = gate > 0.0F ? gate : 0.0F;
        return (r * r) * up;
    }
};

#if defined(__CUDACC__)
__device__ __forceinline__ float eval_moe_activation(const MoeActivationSpec& spec, float gate,
                                                     float up) noexcept {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu:
        return SwiGluAct{}(gate, up);
    case MoeActivationKind::ClampedSwiGlu:
        return ClampedSwiGluAct{spec.clamp_limit}(gate, up);
    case MoeActivationKind::SoftcappedSwiGlu: {
        const float gc  = spec.gate_softcap;
        const float uc  = spec.up_softcap;
        const float cg  = SoftcappedSwiGluAct::apply_cap(gate, gc, 0.0F);
        const float cu  = SoftcappedSwiGluAct::apply_cap(up, uc, 0.0F);
        const float sig = common::sigmoid(gate);
        return (cg * sig) * cu;
    }
    case MoeActivationKind::GeGlu:
        return GeGluAct{}(gate, up);
    case MoeActivationKind::Relu2:
        return Relu2Act{}(gate, up);
    }
    return 0.0F;
}
#endif

template <class Fn>
inline void dispatch_moe_activation(const MoeActivationSpec& spec, Fn&& fn) {
    switch (spec.kind) {
    case MoeActivationKind::SwiGlu:
        fn(SwiGluAct{});
        return;
    case MoeActivationKind::ClampedSwiGlu:
        fn(ClampedSwiGluAct{spec.clamp_limit});
        return;
    case MoeActivationKind::SoftcappedSwiGlu:
        fn(SoftcappedSwiGluAct{spec.gate_softcap, spec.up_softcap});
        return;
    case MoeActivationKind::GeGlu:
        fn(GeGluAct{});
        return;
    case MoeActivationKind::Relu2:
        fn(Relu2Act{});
        return;
    }
}

} // namespace ninfer::ops::v100::moe
