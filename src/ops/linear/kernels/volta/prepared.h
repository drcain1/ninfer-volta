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
    float* weight_l2  = nullptr;
};

inline constexpr int kVoltaTokenCapacity = 2048;

// Route wide projections (n >= 4096 or k >= 4096, e.g. GDN in_proj 12288x2048, QKV 10240x2048,
// GDN out_proj 2048x4096, Attn o_proj 2048x5120) to single-launch 2-level predecoded Tensor Core
// GEMM at T >= 48, while keeping compact 2048x2048 projections zero-weight-scratch (< 512 KiB)
// via direct QPN until T >= 128.
inline constexpr int volta_cublas_min_tokens(int n, int k) {
    return (n >= 4096 || k >= 4096) ? 48 : 128;
}

inline constexpr int volta_row_capacity(int rows) { return rows > 34816 ? 8192 : rows; }

inline constexpr int volta_token_capacity(int rows) { return rows <= 4096 ? 4096 : 2048; }

inline constexpr std::size_t kVoltaActivationTileBytes = 528;

template <class Allocator>
VoltaLinearScratch allocate_volta_linear(Allocator& arena, int n, int k, int tokens) {
    const int cublas_min = volta_cublas_min_tokens(n, k);
    n                    = volta_row_capacity(n);
    tokens               = std::min(tokens, volta_token_capacity(n));
    VoltaLinearScratch out;
    out.activations = arena.alloc_bytes(std::size_t(k) * tokens * 2, 256).data;
    out.metadata    = arena.alloc_bytes(std::size_t(tokens) * kVoltaActivationTileBytes, 256).data;
    if (tokens >= cublas_min) {
        out.weights   = arena.alloc_bytes(std::size_t(n) * k * 2, 256).data;
        out.results   = static_cast<float*>(arena.alloc_bytes(std::size_t(n) * tokens * 4, 256).data);
        out.weight_l2 = static_cast<float*>(arena.alloc_bytes(std::size_t(n) * 4, 256).data);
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

// Alignment-aware Volta sm_70 HMMA.884 error coefficient for `steps` consecutive k=4 instructions
// starting from 0.0f: Volta aligns the 5-term adder to 24 bits (n_eab = 0, RZ truncation per
// product; Khattak & Mikaitis 2025 §4.1.1, hardware-verified on V100), so step 0 loses <= 6u and
// each subsequent step loses <= 8u (total inner <= (8*steps - 2)*u * sum|p|, plus extra FP32 RN
// outer adds and safety_u margin; 6.02e-8 gives +1% over u = 2^-24 = 5.9604645e-8).
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr double volta_hmma_chain_err_coeff(int steps, int extra_rn_adds = 0,
                                                   int safety_u = 2) {
    const int align_u = (steps > 0) ? (8 * steps - 2) : 0;
    return static_cast<double>(align_u + extra_rn_adds + safety_u) * 6.02e-8;
}

// Canonical error coefficients for volta_2level_fp64_outer_*_gemm_f32:
// - k4rn2 (k=4 HMMA.884 from 0.0f => <= 6u alignment+RZ, paired via 1 IEEE FP32 RN FADD => <= 1u,
//   folded into FP64 outer every k=8 => <= 2.3e-13 for K <= 16384): (6 + 1 + 1 safety) * 6.02e-8 = 4.816e-7.
// - k16 (4 chained HMMA.884 steps from 0.0f => <= 30u alignment+RZ, folded into FP64 outer every
//   k=16 => <= 1.2e-13 for K <= 16384): (30 + 2 safety) * 6.02e-8 = 1.9264e-6.
inline constexpr double volta_2level_fp64_outer_k4rn2_err_coeff() {
    return volta_hmma_chain_err_coeff(1, 1, 1);
}

inline constexpr double volta_2level_fp64_outer_k16_err_coeff() {
    return volta_hmma_chain_err_coeff(4, 0, 2);
}

// Single canonical error coefficient for volta_2level_gemm_f32 (FlushTiles = 1 => BK_inner = 32 =
// 8 HMMA.884 steps => 62u alignment + ceil(K/32) FP32 RN outer adds + 2u safety).
inline constexpr double volta_2level_flush1_err_coeff(int k) {
    const int outer_adds = (k + 31) / 32;
    return volta_hmma_chain_err_coeff(8, outer_adds, 2);
}

void volta_linear_projection(const Tensor&, const Weight&, std::span<const Tensor>,
                             VoltaLinearScratch, cudaStream_t);
void volta_linear_add(const Tensor&, const Weight&, Tensor&, VoltaLinearScratch, cudaStream_t);
void volta_linear_swiglu(const Tensor&, const Weight&, Tensor&, VoltaLinearScratch, cudaStream_t);
} // namespace ninfer::ops::detail
