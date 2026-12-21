#include "ops/linear/kernels/volta/prepared.h"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/linear/kernels/volta/prepared_cutlass.cuh"
#include "ops/linear/kernels/volta/v100/thin_qpn_hmma.cuh"
#include "ops/linear/swiglu/paired_output.cuh"

namespace ninfer::ops::detail {
namespace {
static_assert(sizeof(VoltaActivationTile) == kVoltaActivationTileBytes);

template <int Count>
struct SegmentList {
    __nv_bfloat16* data = nullptr;
    int rows            = 0;
    SegmentList<Count - 1> rest;

    __host__ void set(int i, __nv_bfloat16* ptr, int r) {
        if (i == 0) {
            data = ptr;
            rows = r;
        } else {
            rest.set(i - 1, ptr, r);
        }
    }

    __host__ bool aligned8() const noexcept { return (rows & 7) == 0 && rest.aligned8(); }

    __device__ __forceinline__ void resolve(int row, __nv_bfloat16*& base, std::int64_t& ld,
                                            int& local_row) const {
        if (row < rows) {
            base      = data;
            ld        = rows;
            local_row = row;
            return;
        }
        rest.resolve(row - rows, base, ld, local_row);
    }

    __device__ __forceinline__ void store(int row, int tok_off, float value) const {
        if (row < rows) {
            data[std::int64_t(tok_off) * rows + row] = common::bf16_rn(value);
            return;
        }
        rest.store(row - rows, tok_off, value);
    }
};

template <>
struct SegmentList<1> {
    __nv_bfloat16* data = nullptr;
    int rows            = 0;

    __host__ void set(int, __nv_bfloat16* ptr, int r) {
        data = ptr;
        rows = r;
    }

    __host__ bool aligned8() const noexcept { return (rows & 7) == 0; }

    __device__ __forceinline__ void resolve(int row, __nv_bfloat16*& base, std::int64_t& ld,
                                            int& local_row) const {
        if (row < rows) {
            base      = data;
            ld        = rows;
            local_row = row;
        }
    }

    __device__ __forceinline__ void store(int row, int tok_off, float value) const {
        if (row < rows) data[std::int64_t(tok_off) * rows + row] = common::bf16_rn(value);
    }
};

template <int Count>
struct SegmentedOutput {
    SegmentList<Count> list;
    int offset = 0, row_offset = 0;

    __host__ void set(int i, __nv_bfloat16* ptr, int r) { list.set(i, ptr, r); }

    __host__ bool aligned8() const noexcept {
        return (row_offset & 7) == 0 && list.aligned8();
    }

    __device__ __forceinline__ void resolve_segment(int row, __nv_bfloat16*& base,
                                                    std::int64_t& ld, int& local_row,
                                                    int& tok_offset) const {
        tok_offset = offset;
        list.resolve(row + row_offset, base, ld, local_row);
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        list.store(row + row_offset, token + offset, value);
    }
};

template <int Tiles, int Warps, bool Paired, class Operands, class Output, class Epilogue>
void launch_prepared_qpn(Operands p, Output output, Epilogue epilogue,
                         VoltaPreparedActivation prepared, cudaStream_t stream) {
    volta_prepared_qpn<Tiles, Warps, 1, Paired>
        <<<dim3((p.rows + 31) / 32, (p.tokens + Tiles * 8 - 1) / (Tiles * 8)), Warps * 32, 0,
           stream>>>(p, output, epilogue, prepared);
}

template <int Tiles, int Warps, bool Paired, class Operands, class Output, class Epilogue>
void launch_direct_qpn(Operands p, Output output, Epilogue epilogue, cudaStream_t stream) {
    volta_direct_qpn<Tiles, Warps, Paired>
        <<<dim3((p.rows + 31) / 32, (p.tokens + Tiles * 8 - 1) / (Tiles * 8)), Warps * 32, 0,
           stream>>>(p, output, epilogue);
}

template <int Tiles, bool Paired, class Operands, class Output, class Epilogue>
void dispatch_prepared_small(Operands p, Output output, Epilogue epilogue,
                             VoltaPreparedActivation prepared, VoltaLinearScratch scratch,
                             cudaStream_t stream) {
    if constexpr (volta_packed_v<Operands>) {
        if (p.rows <= 34816) {
            if constexpr (std::is_same_v<Operands, VoltaPackedFp8>) {
                if constexpr (Tiles == 1) {
                    if constexpr (!Paired) {
                        if (p.rows <= 2048 && p.k >= 4096 && scratch.results != nullptr &&
                            scratch.metadata != nullptr && scratch.activations != nullptr) {
                            constexpr int kSplitK     = 4;
                            const unsigned row_blocks = static_cast<unsigned>((p.rows + 31) / 32);
                            auto* split_max           = static_cast<unsigned*>(scratch.metadata);
                            auto* split_peak          = static_cast<float*>(scratch.activations);
                            const unsigned tok_blocks =
                                static_cast<unsigned>((p.tokens + 3) / 4);
                            volta_direct_qpn_splitk<4, kSplitK>
                                <<<dim3(row_blocks, 1, kSplitK), 4 * 32, 0, stream>>>(
                                    p, scratch.results, split_max, split_peak);
                            volta_direct_qpn_splitk_reduce<4, kSplitK>
                                <<<dim3(row_blocks, tok_blocks), 128, 0, stream>>>(
                                    p, scratch.results, split_max, split_peak, output, epilogue);
                            return;
                        }
                    }
                    if (p.k == 6144)
                        return launch_direct_qpn<1, 16, Paired>(p, output, epilogue, stream);
                    if (p.rows >= 4096)
                        return launch_direct_qpn<1, 4, Paired>(p, output, epilogue, stream);
                    return launch_direct_qpn<1, 8, Paired>(p, output, epilogue, stream);
                } else {
                    return launch_direct_qpn<2, 8, Paired>(p, output, epilogue, stream);
                }
            } else {
                if constexpr (Tiles == 1 && Paired)
                    return launch_direct_qpn<1, 16, true>(p, output, epilogue, stream);
                return launch_direct_qpn<Tiles, 8, Paired>(p, output, epilogue, stream);
            }
        }
    }
    launch_volta_prepare_activation(p.x, p.k, p.tokens, prepared, stream);
    if constexpr (std::is_same_v<Operands, VoltaPackedFp8>) {
        if constexpr (Tiles == 1) {
            if (p.k == 6144)
                launch_prepared_qpn<1, 16, Paired>(p, output, epilogue, prepared, stream);
            else if (p.rows <= 34816)
                launch_prepared_qpn<1, 8, Paired>(p, output, epilogue, prepared, stream);
            else
                launch_prepared_qpn<1, 4, Paired>(p, output, epilogue, prepared, stream);
        } else {
            if (p.rows <= 34816)
                launch_prepared_qpn<2, 8, Paired>(p, output, epilogue, prepared, stream);
            else
                launch_prepared_qpn<2, 4, Paired>(p, output, epilogue, prepared, stream);
        }
    } else if constexpr (std::is_same_v<Operands, VoltaPackedNvfp4> && Tiles == 1 && Paired) {
        launch_prepared_qpn<1, 16, true>(p, output, epilogue, prepared, stream);
    } else {
        launch_prepared_qpn<Tiles, 8, Paired>(p, output, epilogue, prepared, stream);
    }
}

void decode_weight_once(const Tensor& x, const Weight& w, half* decoded, float* weight_l2,
                        cudaStream_t stream) {
    if (w.layout == QuantLayout::VoltaQpn) {
        if (w.qtype == QType::NVFP4)
            launch_volta_decode_weight(VoltaPackedNvfp4{nvfp4_a16_operands(x, w)}, decoded,
                                       weight_l2, stream);
        else
            launch_volta_decode_weight(VoltaPackedFp8{fp8_a16_operands(x, w)}, decoded, weight_l2,
                                       stream);
    } else if (w.qtype == QType::NVFP4) {
        launch_volta_decode_weight(nvfp4_a16_operands(x, w), decoded, weight_l2, stream);
    } else {
        launch_volta_decode_weight(fp8_a16_operands(x, w), decoded, weight_l2, stream);
    }
}

template <bool Paired, class Operands, class Output, class Epilogue>
void launch_operands(Operands p, Output output, Epilogue epilogue,
                     VoltaPreparedActivation prepared, VoltaLinearScratch scratch,
                     bool use_predecoded, cudaStream_t stream) {
    if (use_predecoded) {
        launch_volta_prepared_gemm_predecoded<Paired>(
            p, output, epilogue, prepared, static_cast<const half*>(scratch.weights),
            scratch.weight_l2, scratch.results, stream);
    } else if (p.tokens <= 8) {
        dispatch_prepared_small<1, Paired>(p, output, epilogue, prepared, scratch, stream);
    } else if constexpr (volta_packed_v<Operands>) {
        if (p.tokens > 16 &&
            launch_volta_thin_qpn_hmma<Paired>(p, output, epilogue, prepared, stream))
            return;
        dispatch_prepared_small<2, Paired>(p, output, epilogue, prepared, scratch, stream);
    } else {
        dispatch_prepared_small<2, Paired>(p, output, epilogue, prepared, scratch, stream);
    }
}

template <bool Paired, class Output, class Epilogue>
void launch(const Tensor& x, const Weight& w, Output output, Epilogue epilogue,
            VoltaLinearScratch scratch, bool use_predecoded, cudaStream_t stream) {
    VoltaPreparedActivation prepared{static_cast<half*>(scratch.activations),
                                     static_cast<VoltaActivationTile*>(scratch.metadata)};
    if (w.layout == QuantLayout::VoltaQpn) {
        if (w.qtype == QType::NVFP4)
            launch_operands<Paired>(VoltaPackedNvfp4{nvfp4_a16_operands(x, w)}, output, epilogue,
                                    prepared, scratch, use_predecoded, stream);
        else
            launch_operands<Paired>(VoltaPackedFp8{fp8_a16_operands(x, w)}, output, epilogue,
                                    prepared, scratch, use_predecoded, stream);
    } else if (w.qtype == QType::NVFP4) {
        launch_operands<Paired>(nvfp4_a16_operands(x, w), output, epilogue, prepared, scratch,
                                use_predecoded, stream);
    } else {
        launch_operands<Paired>(fp8_a16_operands(x, w), output, epilogue, prepared, scratch,
                                use_predecoded, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

template <int Count>
void project_outputs(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                     VoltaLinearScratch scratch, cudaStream_t stream) {
    SegmentedOutput<Count> output;
    for (int i = 0; i < Count; ++i)
        output.set(i, static_cast<__nv_bfloat16*>(outputs[i].data), outputs[i].ne[0]);
    const bool use_predecoded = x.ne[1] >= volta_cublas_min_tokens(w.n, w.k);
    const int row_capacity    = use_predecoded ? volta_row_capacity(w.n) : w.n;
    const int token_cap       = volta_token_capacity(volta_row_capacity(w.n));
    for (int first = 0; first < w.n; first += row_capacity) {
        Weight weight     = w;
        weight.n          = std::min(w.n - first, row_capacity);
        output.row_offset = first;
        // Only the registered full-vocabulary FP8 matrix needs row tiling.
        if (first) {
            weight.qdata  = static_cast<const unsigned char*>(w.qdata) + std::int64_t(first) * w.k;
            weight.scales = static_cast<const __nv_bfloat16*>(w.scales) + first;
        }
        if (use_predecoded)
            decode_weight_once(x, weight, static_cast<half*>(scratch.weights), scratch.weight_l2,
                               stream);
        for (int begin = 0; begin < x.ne[1]; begin += token_cap) {
            const Tensor tile = x.slice(1, begin, std::min(x.ne[1] - begin, token_cap));
            output.offset     = begin;
            launch<false>(tile, weight, output, LinearIdentityEpilogue{}, scratch, use_predecoded,
                          stream);
        }
    }
}

void volta_linear_projection(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                             VoltaLinearScratch scratch, cudaStream_t stream) {
    switch (outputs.size()) {
    case 1:
        return project_outputs<1>(x, w, outputs, scratch, stream);
    case 2:
        return project_outputs<2>(x, w, outputs, scratch, stream);
    case 3:
        return project_outputs<3>(x, w, outputs, scratch, stream);
    case 4:
        return project_outputs<4>(x, w, outputs, scratch, stream);
    case 5:
        return project_outputs<5>(x, w, outputs, scratch, stream);
    case 6:
        return project_outputs<6>(x, w, outputs, scratch, stream);
    default:
        throw std::invalid_argument("Volta projection requires one to six output segments");
    }
}

void volta_linear_add(const Tensor& x, const Weight& w, Tensor& out, VoltaLinearScratch scratch,
                      cudaStream_t stream) {
    const bool use_predecoded = x.ne[1] >= volta_cublas_min_tokens(w.n, w.k);
    if (use_predecoded)
        decode_weight_once(x, w, static_cast<half*>(scratch.weights), scratch.weight_l2, stream);
    const int token_cap = volta_token_capacity(volta_row_capacity(w.n));
    for (int begin = 0; begin < x.ne[1]; begin += token_cap) {
        const int count   = std::min(x.ne[1] - begin, token_cap);
        const Tensor tile = x.slice(1, begin, count);
        auto* data        = static_cast<__nv_bfloat16*>(out.data) + std::int64_t(begin) * w.n;
        launch<false>(tile, w, LinearBf16Output{data, w.n}, LinearResidualAddEpilogue{{data, w.n}},
                      scratch, use_predecoded, stream);
    }
}

bool volta_cublas_prepare(cudaStream_t stream) { return volta_cublas_prepare_impl(stream); }

void volta_release_cublas(int dev) { volta_release_cublas_impl(dev); }

bool volta_cublas_gemm_tn(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                          int n, int k, float alpha, cudaStream_t stream) {
    return volta_cublas_gemm_tn_impl(a, b, c, c_type, m, n, k, alpha, stream);
}

bool volta_cublas_gemm_tn_beta(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                               int n, int k, float alpha, float beta, cudaStream_t stream) {
    return volta_cublas_gemm_tn_impl(a, b, c, c_type, m, n, k, alpha, stream, -1, -1, beta);
}

void volta_2level_gemm_f32_alpha(const half* x_ptr, const half* w_ptr, float* dst, int m, int n,
                                 int k, float alpha, cudaStream_t stream) {
    launch_volta_2level_gemm_f32(x_ptr, w_ptr, dst, m, n, k, stream, alpha);
}

void volta_2level_fp64_outer_k4rn2_gemm_f32(const half* x_ptr, const half* w_ptr, float* dst, int m,
                                            int n, int k, cudaStream_t stream) {
    launch_volta_2level_fp64_outer_k4rn2_gemm_f32(x_ptr, w_ptr, dst, m, n, k, stream);
}

void volta_linear_swiglu(const Tensor& x, const Weight& w, Tensor& out, VoltaLinearScratch scratch,
                         cudaStream_t stream) {
    const bool use_predecoded = x.ne[1] >= volta_cublas_min_tokens(w.n, w.k);
    if (use_predecoded)
        decode_weight_once(x, w, static_cast<half*>(scratch.weights), scratch.weight_l2, stream);
    const int token_cap = volta_token_capacity(volta_row_capacity(w.n));
    for (int begin = 0; begin < x.ne[1]; begin += token_cap) {
        const int count   = std::min(x.ne[1] - begin, token_cap);
        const Tensor tile = x.slice(1, begin, count);
        auto* data        = static_cast<__nv_bfloat16*>(out.data) + std::int64_t(begin) * (w.n / 2);
        launch<true>(tile, w, LinearBf16Output{data, w.n / 2}, SwiGluPairEpilogue{}, scratch,
                     use_predecoded, stream);
    }
}
} // namespace ninfer::ops::detail
