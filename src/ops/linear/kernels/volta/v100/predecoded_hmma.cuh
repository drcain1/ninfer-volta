#pragma once

#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/kernel/gemm.h"
#include "cutlass/device_kernel.h"

#include <cuda_fp16.h>
#include <stdexcept>

namespace ninfer::ops::detail {

// Two-level Volta HMMA.884 pipelined mainloop: accumulates FlushTiles consecutive BK=32 tiles
// (FlushTiles * 8 HMMA.884 RZ steps, <= 16*FlushTiles*u error) in FP32 `inner`, then folds into
// FP32 `outer` registers. When Fp64OuterSteps > 0 (must divide 8), every Fp64OuterSteps
// consecutive k=4 HMMA.884 steps starts from 0.0f (<= 2*Fp64OuterSteps*u RZ error) and folds
// directly into FP64 `accum_d` registers (e.g. Fp64OuterSteps=4 => k=16, <= 8.2*6.02e-8 = 4.9364e-7
// for any K <= 16384 at ~168 regs, STACK:0 LOCAL:0).
template <typename BaseMma, int FlushTiles, int Fp64OuterSteps = 0>
class Volta2LevelMma : public BaseMma {
public:
    using Base          = BaseMma;
    using FragmentA     = typename BaseMma::FragmentA;
    using FragmentB     = typename BaseMma::FragmentB;
    using FragmentC     = typename BaseMma::FragmentC;
    using IteratorA     = typename BaseMma::IteratorA;
    using IteratorB     = typename BaseMma::IteratorB;
    using Operator      = typename BaseMma::Operator;
    using Policy        = typename BaseMma::Policy;
    using Shape         = typename BaseMma::Shape;
    using WarpCount     = typename BaseMma::WarpCount;
    using SharedStorage = typename BaseMma::SharedStorage;

    static_assert(FlushTiles >= 1 && (FlushTiles & (FlushTiles - 1)) == 0);
    static_assert(Fp64OuterSteps == 0 ||
                  (Fp64OuterSteps > 0 &&
                   (BaseMma::kWarpGemmIterations % (Fp64OuterSteps > 0 ? Fp64OuterSteps : 1)) ==
                       0));

    CUTLASS_DEVICE
    Volta2LevelMma(SharedStorage& shared_storage, int thread_idx, int warp_idx, int lane_idx)
        : BaseMma(shared_storage, thread_idx, warp_idx, lane_idx) {}

    CUTLASS_DEVICE
    void gemm_iters_2level(int gemm_k_iterations, FragmentC& accum, IteratorA& iterator_A,
                           IteratorB& iterator_B) {
        using WarpFragmentA = typename Operator::FragmentA;
        using WarpFragmentB = typename Operator::FragmentB;

        WarpFragmentA warp_frag_A[2];
        WarpFragmentB warp_frag_B[2];

        this->warp_tile_iterator_A_.set_kgroup_index(0);
        this->warp_tile_iterator_A_.load(warp_frag_A[0]);
        ++this->warp_tile_iterator_A_;

        this->warp_tile_iterator_B_.set_kgroup_index(0);
        this->warp_tile_iterator_B_.load(warp_frag_B[0]);
        ++this->warp_tile_iterator_B_;

        FragmentA tb_frag_A;
        FragmentB tb_frag_B;

        iterator_A.clear_mask(gemm_k_iterations <= 1);
        iterator_B.clear_mask(gemm_k_iterations <= 1);

        constexpr int kElems = FragmentC::kElements;
        constexpr bool kFp64 = (Fp64OuterSteps > 0);
        FragmentC inner;
        inner.clear();
        FragmentC zero_c;
        double accum_d[kFp64 ? kElems : 1];
        if constexpr (kFp64) {
            zero_c.clear();
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kElems; ++i) {
                accum_d[i] = static_cast<double>(accum[i]);
            }
        }
        int sub = 0;

        CUTLASS_GEMM_LOOP
        for (; gemm_k_iterations > 0; --gemm_k_iterations) {
            CUTLASS_PRAGMA_UNROLL
            for (int warp_mma_k = 0; warp_mma_k < BaseMma::kWarpGemmIterations; ++warp_mma_k) {
                if (warp_mma_k == BaseMma::kWarpGemmIterations - 1) {
                    this->smem_iterator_A_.store(this->transform_A_(tb_frag_A));
                    this->smem_iterator_B_.store(this->transform_B_(tb_frag_B));
                    this->gmem_wait();
                    this->advance_smem_stages();
                }

                this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) %
                                                             BaseMma::kWarpGemmIterations);
                this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) %
                                                             BaseMma::kWarpGemmIterations);

                this->warp_tile_iterator_A_.load(warp_frag_A[(warp_mma_k + 1) % 2]);
                this->warp_tile_iterator_B_.load(warp_frag_B[(warp_mma_k + 1) % 2]);

                ++this->warp_tile_iterator_A_;
                ++this->warp_tile_iterator_B_;

                if (warp_mma_k == 0) {
                    tb_frag_A.clear();
                    iterator_A.load(tb_frag_A);
                    ++iterator_A;

                    tb_frag_B.clear();
                    iterator_B.load(tb_frag_B);
                    ++iterator_B;

                    iterator_A.clear_mask(gemm_k_iterations <= 2);
                    iterator_B.clear_mask(gemm_k_iterations <= 2);
                }

                if constexpr (kFp64) {
                    if constexpr (Fp64OuterSteps == 1) {
                        this->warp_mma(inner, warp_frag_A[warp_mma_k % 2],
                                       warp_frag_B[warp_mma_k % 2], zero_c);
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < kElems; ++i) {
                            accum_d[i] += static_cast<double>(inner[i]);
                        }
                    } else {
                        if ((warp_mma_k % Fp64OuterSteps) == 0) {
                            this->warp_mma(inner, warp_frag_A[warp_mma_k % 2],
                                           warp_frag_B[warp_mma_k % 2], zero_c);
                        } else {
                            this->warp_mma(inner, warp_frag_A[warp_mma_k % 2],
                                           warp_frag_B[warp_mma_k % 2], inner);
                        }
                        if ((warp_mma_k % Fp64OuterSteps) == (Fp64OuterSteps - 1)) {
                            CUTLASS_PRAGMA_UNROLL
                            for (int i = 0; i < kElems; ++i) {
                                accum_d[i] += static_cast<double>(inner[i]);
                            }
                        }
                    }
                } else {
                    this->warp_mma(inner, warp_frag_A[warp_mma_k % 2], warp_frag_B[warp_mma_k % 2],
                                   inner);
                }
            }

            if constexpr (!kFp64) {
                if constexpr (FlushTiles == 1) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < kElems; ++i) {
                        accum[i] += inner[i];
                    }
                    inner.clear();
                } else {
                    ++sub;
                    if (sub == FlushTiles) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < kElems; ++i) {
                            accum[i] += inner[i];
                        }
                        inner.clear();
                        sub = 0;
                    }
                }
            }
        }
        if constexpr (kFp64) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kElems; ++i) {
                accum[i] = static_cast<float>(accum_d[i]);
            }
        } else if constexpr (FlushTiles > 1) {
            if (sub != 0) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < kElems; ++i) {
                    accum[i] += inner[i];
                }
            }
        }
    }

    CUTLASS_DEVICE
    void operator()(int gemm_k_iterations, FragmentC& accum, IteratorA iterator_A,
                    IteratorB iterator_B, FragmentC const& src_accum) {
        this->prologue(iterator_A, iterator_B, gemm_k_iterations);
        this->gmem_wait();
        accum = src_accum;
        gemm_iters_2level(gemm_k_iterations, accum, iterator_A, iterator_B);
    }
};

template <int TileM, int TileN, int FlushTiles = 4, int WarpM = 32, int WarpN = 32,
          int Fp64OuterSteps = 0>
struct Volta2LevelGemmConfig {
    using BaseDeviceGemm = cutlass::gemm::device::Gemm<
        cutlass::half_t, cutlass::layout::RowMajor, cutlass::half_t, cutlass::layout::ColumnMajor,
        float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm70, cutlass::gemm::GemmShape<TileM, TileN, 32>,
        cutlass::gemm::GemmShape<WarpM, WarpN, 32>, cutlass::gemm::GemmShape<8, 8, 4>,
        cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 2>;

    using BaseKernel = typename BaseDeviceGemm::GemmKernel;
    using Mma2L      = Volta2LevelMma<typename BaseKernel::Mma, FlushTiles, Fp64OuterSteps>;
    using GemmKernel = cutlass::gemm::kernel::Gemm<
        Mma2L, typename BaseKernel::Epilogue, typename BaseKernel::ThreadblockSwizzle, false>;

    static void launch(const half* x_ptr, const half* w_ptr, float* dst, int m, int n, int k,
                       cudaStream_t stream) {
        using Swizzle = typename GemmKernel::ThreadblockSwizzle;
        cutlass::gemm::GemmCoord problem_size(m, n, k);
        Swizzle swizzle;
        cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape(
            problem_size,
            {GemmKernel::Mma::Shape::kM, GemmKernel::Mma::Shape::kN, GemmKernel::Mma::Shape::kK},
            1);
        dim3 grid = swizzle.get_grid_shape(grid_shape);
        dim3 block(GemmKernel::kThreadCount, 1, 1);

        typename GemmKernel::Params params(
            problem_size, grid_shape,
            {reinterpret_cast<cutlass::half_t*>(const_cast<half*>(x_ptr)), k},
            {reinterpret_cast<cutlass::half_t*>(const_cast<half*>(w_ptr)), k}, {dst, n}, {dst, n},
            {1.0f, 0.0f}, nullptr);

        constexpr int kSmemBytes = static_cast<int>(sizeof(typename GemmKernel::SharedStorage));
        static_assert(kSmemBytes <= 48 * 1024, "Expected <= 48 KiB SMEM for default V100 launch");

        cutlass::Kernel<GemmKernel><<<grid, block, kSmemBytes, stream>>>(params);
        CUDA_CHECK(cudaGetLastError());
    }
};

inline void launch_volta_2level_gemm_f32(const half* x_ptr, const half* w_ptr, float* dst, int m,
                                         int n, int k, cudaStream_t stream) {
    if (m <= 96) {
        Volta2LevelGemmConfig<64, 64, 4, 32, 32>::launch(x_ptr, w_ptr, dst, m, n, k, stream);
    } else if ((m >= 128 && n >= 4096) || (m >= 512 && n >= 2048)) {
        Volta2LevelGemmConfig<128, 128, 4, 64, 32>::launch(x_ptr, w_ptr, dst, m, n, k, stream);
    } else if (n >= 4096) {
        Volta2LevelGemmConfig<64, 128, 4, 32, 64>::launch(x_ptr, w_ptr, dst, m, n, k, stream);
    } else {
        Volta2LevelGemmConfig<128, 64, 4, 64, 32>::launch(x_ptr, w_ptr, dst, m, n, k, stream);
    }
}

inline void launch_volta_2level_fp64_outer_gemm_f32(const half* x_ptr, const half* w_ptr,
                                                    float* dst, int m, int n, int k,
                                                    cudaStream_t stream) {
    Volta2LevelGemmConfig<64, 64, 1, 32, 32, 4>::launch(x_ptr, w_ptr, dst, m, n, k, stream);
}

inline constexpr float volta_2level_flush4_err_coeff(int k) {
    // Inner BK=128 = 32 HMMA.884 RZ steps (<= 64u) + ceil(K/128) FP32 RN outer adds + 2u safety.
    const int outer_adds = (k + 127) / 128;
    return static_cast<float>(64 + outer_adds + 2) * 6.02e-8f;
}

inline constexpr float volta_2level_fp64_outer_k16_err_coeff() {
    // Each k=16 block (4 HMMA.884 RZ steps from 0.0f) has <= 8u RZ error + FP64 outer sum (<= 1.2e-13)
    // + 0.2u safety => 8.2 * 6.02e-8 = 4.9364e-7 for any K <= 16384.
    return 8.2f * 6.02e-8f;
}

} // namespace ninfer::ops::detail
