#include "targets/v100/primitives/cublas_ctx.h"

#include "cuda_bridge.h"

#include <cublas_v2.h>

#include <array>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::ops::v100 {
namespace {

constexpr int kMaxDevices = 64;

struct HandleSlot {
    std::mutex mu;
    cublasHandle_t handle = nullptr;
};

HandleSlot& slot_for_device(int device_id) {
    static std::array<HandleSlot, kMaxDevices> slots;
    if (device_id < 0 || device_id >= kMaxDevices) {
        throw std::invalid_argument("v100 cublas: invalid device_id");
    }
    return slots[static_cast<std::size_t>(device_id)];
}

cublasHandle_t acquire_handle(int device_id) {
    auto& slot = slot_for_device(device_id);
    std::lock_guard<std::mutex> lock(slot.mu);
    if (slot.handle == nullptr) {
        int prev_dev = -1;
        CUDA_CHECK(cudaGetDevice(&prev_dev));
        if (prev_dev != device_id) { CUDA_CHECK(cudaSetDevice(device_id)); }
        cublasHandle_t h = nullptr;
        const auto st    = cublasCreate(&h);
        if (prev_dev != device_id) { (void)cudaSetDevice(prev_dev); }
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("v100 cublasCreate failed: status=" + std::to_string(st));
        }
        const auto mst = cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
        if (mst != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            throw std::runtime_error("v100 cublasSetMathMode failed: status=" +
                                     std::to_string(mst));
        }
        slot.handle = h;
    }
    return slot.handle;
}

} // namespace

void cublas_gemm_f16_tn(const half* a, int lda, const half* b, int ldb, float* c, int ldc, int m,
                        int n, int k, float alpha, float beta, void* workspace,
                        std::size_t workspace_bytes, int device_id, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    auto& slot            = slot_for_device(device_id);
    cublasHandle_t handle = acquire_handle(device_id);
    std::lock_guard<std::mutex> lock(slot.mu);
    cublasStatus_t st = cublasSetStream(handle, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("v100 cublasSetStream failed: status=" + std::to_string(st));
    }
    if (workspace != nullptr && workspace_bytes > 0) {
        st = cublasSetWorkspace(handle, workspace, workspace_bytes);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("v100 cublasSetWorkspace failed: status=" +
                                     std::to_string(st));
        }
    }
    st = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F, lda, b,
                      CUDA_R_16F, ldb, &beta, c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("v100 cublasGemmEx failed: status=" + std::to_string(st));
    }
}

void cublas_gemm_strided_batched_f16_tn(const half* a, int lda, std::int64_t stride_a,
                                        const half* b, int ldb, std::int64_t stride_b, float* c,
                                        int ldc, std::int64_t stride_c, int m, int n, int k,
                                        int batch_count, float alpha, float beta, void* workspace,
                                        std::size_t workspace_bytes, int device_id,
                                        cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || batch_count <= 0) { return; }
    auto& slot            = slot_for_device(device_id);
    cublasHandle_t handle = acquire_handle(device_id);
    std::lock_guard<std::mutex> lock(slot.mu);
    cublasStatus_t st = cublasSetStream(handle, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("v100 cublasSetStream failed: status=" + std::to_string(st));
    }
    if (workspace != nullptr && workspace_bytes > 0) {
        st = cublasSetWorkspace(handle, workspace, workspace_bytes);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("v100 cublasSetWorkspace failed: status=" +
                                     std::to_string(st));
        }
    }
    st = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, a, CUDA_R_16F, lda,
        static_cast<long long>(stride_a), b, CUDA_R_16F, ldb, static_cast<long long>(stride_b),
        &beta, c, CUDA_R_32F, ldc, static_cast<long long>(stride_c), batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("v100 cublasGemmStridedBatchedEx failed: status=" +
                                 std::to_string(st));
    }
}

} // namespace ninfer::ops::v100
