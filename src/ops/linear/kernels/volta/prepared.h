#pragma once
#include "core/layout.h"
#include <cuda_runtime_api.h>
#include "core/weight.h"
#include <algorithm>
#include <span>

namespace ninfer::ops::detail {

// Scratch lasts until the stream finishes this projection. No persistent
// expansion or allocation occurs inside the CUDA implementation.
struct VoltaLinearScratch {
    void* activations = nullptr;
    void* metadata    = nullptr;
    void* weights     = nullptr;
    float* results    = nullptr;
};

inline constexpr int kVoltaTokenCapacity = 2048;

// Keep compact <=2048x2048 projections (e.g., Qwen4 MTP C=4 history repair: 4 HC streams x 12
// columns = 48 tokens on 2048x2048) on the zero-weight-scratch decode route; route wide/large
// matrices at T >= 33 and general prefills at T >= 64 to predecoded Tensor Core GEMM.
inline constexpr int volta_cublas_min_tokens(int n, int k) {
    return (n <= 2048 && k <= 2048) ? 64 : 33;
}

inline constexpr int volta_row_capacity(int rows) { return rows > 34816 ? 8192 : rows; }

inline constexpr int volta_token_capacity(int rows) { return rows <= 4096 ? 4096 : 2048; }

inline constexpr std::size_t kVoltaActivationTileBytes = 532;

template <class Allocator>
VoltaLinearScratch allocate_volta_linear(Allocator& arena, int n, int k, int tokens) {
    const int cublas_min = volta_cublas_min_tokens(n, k);
    n                    = volta_row_capacity(n);
    tokens               = std::min(tokens, volta_token_capacity(n));
    VoltaLinearScratch out;
    out.activations = arena.alloc_bytes(std::size_t(k) * tokens * 2, 256).data;
    out.metadata    = arena.alloc_bytes(std::size_t(tokens) * kVoltaActivationTileBytes, 256).data;
    if (tokens >= cublas_min) {
        out.weights = arena.alloc_bytes(std::size_t(n) * k * 2, 256).data;
        out.results = static_cast<float*>(arena.alloc_bytes(std::size_t(n) * tokens * 4, 256).data);
    } else if (tokens <= 8 && n <= 2048 && k >= 4096) {
        out.results =
            static_cast<float*>(arena.alloc_bytes(std::size_t(n) * tokens * 4 * 4, 256).data);
    }
    return out;
}

inline std::size_t volta_linear_capacity(int n, int k, int tokens) {
    const int cublas_min = volta_cublas_min_tokens(n, k);
    WorkspaceLayoutBuilder layout;
    (void)allocate_volta_linear(layout, n, k, tokens);
    std::size_t peak = layout.peak_bytes(1);
    if (tokens > 8 && tokens < cublas_min && n <= 2048 && k >= 4096) {
        WorkspaceLayoutBuilder small_layout;
        (void)allocate_volta_linear(small_layout, n, k, 8);
        peak = std::max(peak, small_layout.peak_bytes(1));
    }
    return peak;
}

// Alignment-aware Volta sm_70 HMMA.884 error coefficient (n_eab=0, Khattak & Mikaitis 2025 §4.1.1:
// step 0 loses <= 6u and each subsequent step loses <= 8u, plus extra FP32 RN adds and safety_u).
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr double volta_hmma_chain_err_coeff(int steps, int extra_rn_adds = 0,
                                                   int safety_u = 2) {
    const int align_u = (steps > 0) ? (8 * steps - 2) : 0;
    return static_cast<double>(align_u + extra_rn_adds + safety_u) * 6.02e-8;
}

void volta_linear_projection(const Tensor&, const Weight&, std::span<const Tensor>,
                             VoltaLinearScratch, cudaStream_t);
void volta_linear_add(const Tensor&, const Weight&, Tensor&, VoltaLinearScratch, cudaStream_t);
void volta_linear_swiglu(const Tensor&, const Weight&, Tensor&, VoltaLinearScratch, cudaStream_t);
} // namespace ninfer::ops::detail
