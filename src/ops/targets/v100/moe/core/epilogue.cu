#include "targets/v100/moe/core/epilogue.cuh"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/packet_emit.cuh"
#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::v100::moe {
namespace {

__global__ void zero_fp32_vec4_kernel(float* __restrict__ dst, std::size_t count) {
    const std::size_t vec_cnt = count >> 2;
    auto* dst4                = reinterpret_cast<float4*>(dst);
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_cnt; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                     :
                     : "l"(dst4 + i), "f"(0.0F), "f"(0.0F), "f"(0.0F), "f"(0.0F)
                     : "memory");
    }
    const std::size_t tail = vec_cnt << 2;
    const std::size_t gid  = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tail + gid < count) { dst[tail + gid] = 0.0F; }
}

template <bool OutFp32, bool AddRes>
__global__ void combine_contributions_kernel(
    const float* __restrict__ contributions, const std::int32_t* __restrict__ route_ids,
    const float* __restrict__ route_weights, DeviceSubset subset,
    const __nv_bfloat16* __restrict__ shared_out, const float* __restrict__ shared_coeff,
    const void* residual, void* out, DeviceValidity validity,
    std::int32_t hidden, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (t >= tokens || h >= hidden) { return; }

    const std::int64_t row_off = static_cast<std::int64_t>(t) * hidden + h;
    const bool valid           = validity.is_valid(t, tokens);

    if (!valid) {
        if constexpr (AddRes) {
            if (residual != out) {
                if constexpr (OutFp32) {
                    *reinterpret_cast<uint4*>(static_cast<float*>(out) + row_off) =
                        *reinterpret_cast<const uint4*>(static_cast<const float*>(residual) +
                                                        row_off);
                } else {
                    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) =
                        *reinterpret_cast<const uint2*>(
                            static_cast<const __nv_bfloat16*>(residual) + row_off);
                }
            }
        } else {
            if constexpr (OutFp32) {
                *reinterpret_cast<uint4*>(static_cast<float*>(out) + row_off) =
                    make_uint4(0u, 0u, 0u, 0u);
            } else {
                *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) =
                    make_uint2(0u, 0u);
            }
        }
        return;
    }

    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if constexpr (AddRes) {
        if (residual == out) {
            if constexpr (OutFp32) {
                acc = *reinterpret_cast<const float4*>(static_cast<const float*>(out) + row_off);
            } else {
                const uint2 rb = *reinterpret_cast<const uint2*>(
                    static_cast<const __nv_bfloat16*>(out) + row_off);
                const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
                const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
                acc             = make_float4(r0.x, r0.y, r1.x, r1.y);
            }
        } else {
            if constexpr (OutFp32) {
                acc = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(residual) +
                                                            row_off));
            } else {
                const uint2 rb = __ldg(reinterpret_cast<const uint2*>(
                    static_cast<const __nv_bfloat16*>(residual) + row_off));
                const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
                const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
                acc             = make_float4(r0.x, r0.y, r1.x, r1.y);
            }
        }
    }

    if (contributions) {
        const std::int32_t base_a = t * top_k;
        if (route_weights) {
            for (std::int32_t j = 0; j < top_k; ++j) {
                const std::int32_t e = __ldg(route_ids + base_a + j);
                if (!subset.selects(e, t)) { continue; }
                const float w  = __ldg(route_weights + base_a + j);
                const float4 c = __ldg(reinterpret_cast<const float4*>(
                    contributions + static_cast<std::int64_t>(base_a + j) * hidden + h));
                acc.x = fmaf(w, c.x, acc.x);
                acc.y = fmaf(w, c.y, acc.y);
                acc.z = fmaf(w, c.z, acc.z);
                acc.w = fmaf(w, c.w, acc.w);
            }
        } else {
            for (std::int32_t j = 0; j < top_k; ++j) {
                const std::int32_t e = __ldg(route_ids + base_a + j);
                if (!subset.selects(e, t)) { continue; }
                const float4 c = __ldg(reinterpret_cast<const float4*>(
                    contributions + static_cast<std::int64_t>(base_a + j) * hidden + h));
                acc.x += c.x;
                acc.y += c.y;
                acc.z += c.z;
                acc.w += c.w;
            }
        }
    }
    if (shared_out) {
        const float sc  = shared_coeff ? __ldg(shared_coeff + t) : 1.0F;
        const uint2 sb  = __ldg(reinterpret_cast<const uint2*>(shared_out + row_off));
        const float2 s0 = common::bf16x2_bits_to_float2(sb.x);
        const float2 s1 = common::bf16x2_bits_to_float2(sb.y);
        acc.x           = fmaf(sc, s0.x, acc.x);
        acc.y           = fmaf(sc, s0.y, acc.y);
        acc.z           = fmaf(sc, s1.x, acc.z);
        acc.w           = fmaf(sc, s1.y, acc.w);
    }

    if constexpr (OutFp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + row_off) = acc;
    } else {
        const uint2 packed{common::pack_bf16x2(acc.x, acc.y), common::pack_bf16x2(acc.z, acc.w)};
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) = packed;
    }
}

template <bool OutFp32, bool AddRes>
__global__ void finalize_routed_sum_kernel(const float* __restrict__ routed_sum,
                                           const __nv_bfloat16* __restrict__ shared_out,
                                           const float* __restrict__ shared_coeff,
                                           const void* residual,
                                           void* out, DeviceValidity validity,
                                           std::int32_t hidden, std::int32_t tokens) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (t >= tokens || h >= hidden) { return; }

    const std::int64_t row_off = static_cast<std::int64_t>(t) * hidden + h;
    const bool valid           = validity.is_valid(t, tokens);

    if (!valid) {
        if constexpr (AddRes) {
            if (residual != out) {
                if constexpr (OutFp32) {
                    *reinterpret_cast<uint4*>(static_cast<float*>(out) + row_off) =
                        *reinterpret_cast<const uint4*>(static_cast<const float*>(residual) +
                                                        row_off);
                } else {
                    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) =
                        *reinterpret_cast<const uint2*>(
                            static_cast<const __nv_bfloat16*>(residual) + row_off);
                }
            }
        } else {
            if constexpr (OutFp32) {
                *reinterpret_cast<uint4*>(static_cast<float*>(out) + row_off) =
                    make_uint4(0u, 0u, 0u, 0u);
            } else {
                *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) =
                    make_uint2(0u, 0u);
            }
        }
        return;
    }

    float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if constexpr (AddRes) {
        if constexpr (OutFp32) {
            acc = *reinterpret_cast<const float4*>(static_cast<const float*>(residual) + row_off);
        } else {
            const uint2 rb = *reinterpret_cast<const uint2*>(
                static_cast<const __nv_bfloat16*>(residual) + row_off);
            const float2 r0 = common::bf16x2_bits_to_float2(rb.x);
            const float2 r1 = common::bf16x2_bits_to_float2(rb.y);
            acc             = make_float4(r0.x, r0.y, r1.x, r1.y);
        }
    }

    if (routed_sum) {
        const float4 rs = *reinterpret_cast<const float4*>(routed_sum + row_off);
        acc.x += rs.x;
        acc.y += rs.y;
        acc.z += rs.z;
        acc.w += rs.w;
    }
    if (shared_out) {
        const float sc  = shared_coeff ? shared_coeff[t] : 1.0F;
        const uint2 sb  = *reinterpret_cast<const uint2*>(shared_out + row_off);
        const float2 s0 = common::bf16x2_bits_to_float2(sb.x);
        const float2 s1 = common::bf16x2_bits_to_float2(sb.y);
        acc.x           = fmaf(sc, s0.x, acc.x);
        acc.y           = fmaf(sc, s0.y, acc.y);
        acc.z           = fmaf(sc, s1.x, acc.z);
        acc.w           = fmaf(sc, s1.y, acc.w);
    }

    if constexpr (OutFp32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + row_off) = acc;
    } else {
        const uint2 packed{common::pack_bf16x2(acc.x, acc.y), common::pack_bf16x2(acc.z, acc.w)};
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + row_off) = packed;
    }
}

__global__ void decode_fp8_row_pkt_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                                  const float* __restrict__ scales,
                                                  __nv_bfloat16* __restrict__ out, int k,
                                                  int tokens) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(idx / k);
        out[idx]      = __float2bfloat16_rn(decode_e4m3_f32(codes[idx]) * scales[tok]);
    }
}

__global__ void decode_mxfp8_pkt_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                                const std::uint8_t* __restrict__ scales,
                                                __nv_bfloat16* __restrict__ out, int k,
                                                int tokens) {
    const int gpr            = k / 32;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(idx / k);
        const int col = static_cast<int>(idx % k);
        const float s =
            common::ue8m0_to_float(scales[static_cast<std::int64_t>(tok) * gpr + (col >> 5)]);
        out[idx] = __float2bfloat16_rn(decode_e4m3_f32(codes[idx]) * s);
    }
}

__global__ void decode_fp8_block_pkt_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                                    const float* __restrict__ scales,
                                                    __nv_bfloat16* __restrict__ out, int k,
                                                    int tokens) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(idx / k);
        const int col = static_cast<int>(idx % k);
        const int blk = col >> 7;
        const float s = scales[static_cast<std::int64_t>(blk) * tokens + tok];
        out[idx]      = __float2bfloat16_rn(decode_e4m3_f32(codes[idx]) * s);
    }
}

template <int TileTokens>
__global__ void decode_nvfp4_pkt_to_bf16_kernel(const std::uint8_t* __restrict__ codes,
                                                const std::uint8_t* __restrict__ scales,
                                                __nv_bfloat16* __restrict__ out, int k, int tokens,
                                                float inv_input_scale) {
    const int gpr            = k / 16;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * (k / 2);
    for (std::int64_t bidx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         bidx < total; bidx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok  = static_cast<int>(bidx / (k / 2));
        const int col2 = static_cast<int>(bidx % (k / 2));
        const int grp  = col2 >> 3;
        const std::int64_t s_idx =
            (TileTokens == 1)
                ? (static_cast<std::int64_t>(tok) * gpr + grp)
                : cuda_detail::nvfp4_tiled_scale_offset<TileTokens>(tok, grp, gpr);
        const float s              = decode_e4m3_f32(scales[s_idx]) * inv_input_scale;
        const float2 vals          = decode_e2m1_byte_f32x2(codes[bidx]);
        const std::uint32_t packed = common::pack_bf16x2(vals.x * s, vals.y * s);
        *reinterpret_cast<std::uint32_t*>(out + static_cast<std::int64_t>(tok) * k + col2 * 2) =
            packed;
    }
}

} // namespace

void launch_zero_fp32_buffer(float* ptr, std::size_t count, cudaStream_t stream) {
    if (!ptr || count == 0) { return; }
    constexpr int kThr        = 256;
    const std::size_t vec_cnt = (count + 3U) >> 2;
    const int blocks =
        static_cast<int>(std::min<std::size_t>((vec_cnt + kThr - 1U) / kThr, 4096U));
    zero_fp32_vec4_kernel<<<blocks, kThr, 0, stream>>>(ptr, count);
    CUDA_CHECK(cudaGetLastError());
}

void launch_combine_contributions(const float* contributions, const std::int32_t* route_ids,
                                  const float* route_weights, DeviceSubset subset,
                                  const __nv_bfloat16* shared_out, const float* shared_coeff,
                                  const void* residual, void* out, DType out_dtype,
                                  MoeEpilogue epilogue, DeviceValidity validity,
                                  std::int32_t hidden, std::int32_t tokens, std::int32_t top_k,
                                  cudaStream_t stream) {
    const int kThr      = (tokens <= 16) ? 64 : 128;
    const dim3 grid(static_cast<unsigned>(((hidden / 4) + kThr - 1) / kThr),
                    static_cast<unsigned>(tokens));
    const bool fp32     = (out_dtype == DType::FP32);
    const bool res      = (epilogue == MoeEpilogue::AddResidual);
    const void* res_ptr = res ? (residual ? residual : out) : nullptr;
    if (fp32 && res) {
        combine_contributions_kernel<true, true><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else if (fp32 && !res) {
        combine_contributions_kernel<true, false><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else if (!fp32 && res) {
        combine_contributions_kernel<false, true><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    } else {
        combine_contributions_kernel<false, false><<<grid, kThr, 0, stream>>>(
            contributions, route_ids, route_weights, subset, shared_out, shared_coeff, res_ptr, out,
            validity, hidden, tokens, top_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_finalize_routed_sum(const float* routed_sum, const __nv_bfloat16* shared_out,
                                const float* shared_coeff, const void* residual, void* out,
                                DType out_dtype, MoeEpilogue epilogue, DeviceValidity validity,
                                std::int32_t hidden, std::int32_t tokens, cudaStream_t stream) {
    const int kThr      = (tokens <= 16) ? 64 : 128;
    const dim3 grid(static_cast<unsigned>(((hidden / 4) + kThr - 1) / kThr),
                    static_cast<unsigned>(tokens));
    const bool fp32     = (out_dtype == DType::FP32);
    const bool res      = (epilogue == MoeEpilogue::AddResidual);
    const void* res_ptr = res ? (residual ? residual : out) : nullptr;
    if (fp32 && res) {
        finalize_routed_sum_kernel<true, true><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens);
    } else if (fp32 && !res) {
        finalize_routed_sum_kernel<true, false><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens);
    } else if (!fp32 && res) {
        finalize_routed_sum_kernel<false, true><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens);
    } else {
        finalize_routed_sum_kernel<false, false><<<grid, kThr, 0, stream>>>(
            routed_sum, shared_out, shared_coeff, res_ptr, out, validity, hidden, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_epilogue_only(const __nv_bfloat16* shared_out, const float* shared_coeff,
                          const void* residual, void* out, DType out_dtype, MoeEpilogue epilogue,
                          DeviceValidity validity, std::int32_t hidden, std::int32_t tokens,
                          cudaStream_t stream) {
    launch_finalize_routed_sum(nullptr, shared_out, shared_coeff, residual, out, out_dtype,
                               epilogue, validity, hidden, tokens, stream);
}

void launch_decode_activation_packet_to_bf16(std::uint32_t runtime_kind,
                                             const std::uint8_t* codes, const void* scales,
                                             float nvfp4_divisor, std::int32_t k,
                                             std::int32_t tokens, __nv_bfloat16* out_bf16,
                                             cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    if (runtime_kind == common::kPktTagFp8RowA8) {
        decode_fp8_row_pkt_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
            codes, static_cast<const float*>(scales), out_bf16, k, tokens);
    } else if (runtime_kind == common::kPktTagMxfp8A8) {
        decode_mxfp8_pkt_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
            codes, static_cast<const std::uint8_t*>(scales), out_bf16, k, tokens);
    } else if (runtime_kind == common::kPktTagFp8BlockA8) {
        decode_fp8_block_pkt_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
            codes, static_cast<const float*>(scales), out_bf16, k, tokens);
    } else if (cuda_detail::is_nvfp4_packet_kind(runtime_kind)) {
        const float inv          = 1.0F / (nvfp4_divisor > 0.0F ? nvfp4_divisor : 1.0F);
        const std::int64_t btot  = static_cast<std::int64_t>(tokens) * (k / 2);
        const unsigned bblocks =
            static_cast<unsigned>(std::min<std::int64_t>((btot + 255) / 256, 65535));
        if (runtime_kind == cuda_detail::kPktTagNvfp4Tiled256) {
            decode_nvfp4_pkt_to_bf16_kernel<256><<<bblocks, 256, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(scales), out_bf16, k, tokens, inv);
        } else if (runtime_kind == cuda_detail::kPktTagNvfp4Tiled128) {
            decode_nvfp4_pkt_to_bf16_kernel<128><<<bblocks, 256, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(scales), out_bf16, k, tokens, inv);
        } else {
            decode_nvfp4_pkt_to_bf16_kernel<1><<<bblocks, 256, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(scales), out_bf16, k, tokens, inv);
        }
    } else {
        throw std::invalid_argument("v100 moe: unsupported opaque ActivationPacket tag");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::v100::moe
