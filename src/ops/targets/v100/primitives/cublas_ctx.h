#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::v100 {

inline constexpr std::size_t kCublasWorkspaceBytes = 1ULL << 20; // 1 MiB graph-safe cuBLAS workspace

// Compute C[M, N] = alpha * A^T * B + beta * C (column-major: A is [K, M] = row-major [M, K],
// B is [K, N], C is [M, N]) using FP16 Tensor Core HMMA with FP32 accumulation.
// Throws std::runtime_error on cuBLAS failure.
void cublas_gemm_f16_tn(const half* a, int lda, const half* b, int ldb, float* c, int ldc, int m,
                        int n, int k, float alpha, float beta, void* workspace,
                        std::size_t workspace_bytes, int device_id, cudaStream_t stream);

void cublas_gemm_strided_batched_f16_tn(const half* a, int lda, std::int64_t stride_a,
                                        const half* b, int ldb, std::int64_t stride_b, float* c,
                                        int ldc, std::int64_t stride_c, int m, int n, int k,
                                        int batch_count, float alpha, float beta, void* workspace,
                                        std::size_t workspace_bytes, int device_id,
                                        cudaStream_t stream);

} // namespace ninfer::ops::v100
