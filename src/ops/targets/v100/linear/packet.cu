#include "targets/v100/linear/internal.h"

#include "cuda_bridge.h"
#include "common/activation_packet_encoding.h"
#include "common/linear/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/packet_emit.cuh"
#include "shared/cuda/primitives/packet_encoding.h"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/primitives/volta_hmma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::v100 {
namespace {

using common::encode_packet_tag;
using common::kPktTagBf16Alias;
using common::kPktTagBf16Copy;
using common::kPktTagFp8BlockA8;
using common::kPktTagFp8RowA8;
using common::kPktTagMxfp8A8;
using common::packet_tag_kind;
using common::packet_tag_scale;
using cuda_detail::kPktTagNvfp4Auto;
using cuda_detail::kPktTagNvfp4RowMajor;
using cuda_detail::kPktTagNvfp4Tiled128;
using cuda_detail::kPktTagNvfp4Tiled256;

// Quantize BF16 [K, T] -> FP8_ROW packet (codes [K, T] E4M3FN + scales [T] FP32).
__global__ __launch_bounds__(256) void quantize_bf16_to_fp8_row_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k, int tokens) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const auto* row = x + static_cast<std::int64_t>(tok) * k;

    float local_max = 0.0f;
    for (int i = tid; i < k; i += 256) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(row[i])));
    }
    const float max_abs = common::block_max_broadcast<256>(local_max);
    const float scale   = common::fp8_fp32_scale(max_abs);
    if (tid == 0) { scales[tok] = scale; }
    auto* dst = codes + static_cast<std::int64_t>(tok) * k;
    for (int i = tid * 2; i < k; i += 512) {
        const float v0 = __bfloat162float(row[i]);
        const float v1 = (i + 1 < k) ? __bfloat162float(row[i + 1]) : 0.0f;
        const std::uint16_t p = common::fp8_quant_fp32_pair(make_float2(v0, v1), scale);
        dst[i]                = static_cast<std::uint8_t>(p & 0xffu);
        if (i + 1 < k) { dst[i + 1] = static_cast<std::uint8_t>(p >> 8); }
    }
}

// Quantize BF16 [K, T] -> MXFP8 packet (codes [K, T] E4M3FN + scales [K/32, T] UE8M0).
__global__ __launch_bounds__(256) void quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, int k, int tokens) {
    const int groups_per_row = k / 32;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * groups_per_row;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int tok = static_cast<int>(idx / groups_per_row);
    const int grp = static_cast<int>(idx % groups_per_row);
    const auto q  = common::quantize_mxfp8_k32(x + static_cast<std::int64_t>(tok) * k + grp * 32);
    auto* dst = reinterpret_cast<uint4*>(codes + static_cast<std::int64_t>(tok) * k + grp * 32);
    dst[0]    = q.codes_lo;
    dst[1]    = q.codes_hi;
    scales[idx] = q.scale;
}

// Quantize BF16 [K, T] -> FP8_BLOCK128 packet (codes [K, T] E4M3FN + scales [K/128, T] FP32).
__global__ __launch_bounds__(256) void quantize_bf16_to_fp8_block_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    float* __restrict__ scales, int k, int tokens) {
    const int blocks_per_row = k / 128;
    const int tok            = static_cast<int>(blockIdx.y);
    const int blk            = static_cast<int>(blockIdx.x);
    if (tok >= tokens || blk >= blocks_per_row) { return; }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp != 0) { return; }

    const auto* src = x + static_cast<std::int64_t>(tok) * k + blk * 128 + lane * 4;
    float v[4];
    common::load_bf16x4(v, src);
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    mx       = common::warp_max(mx);
    const float sc = common::fp8_fp32_scale(mx);
    if (lane == 0) { scales[static_cast<std::int64_t>(blk) * tokens + tok] = sc; }
    const std::uint16_t p0 = common::fp8_quant_fp32_pair(make_float2(v[0], v[1]), sc);
    const std::uint16_t p1 = common::fp8_quant_fp32_pair(make_float2(v[2], v[3]), sc);
    const std::uint32_t w  = static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16);
    *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::int64_t>(tok) * k + blk * 128 +
                                      lane * 4) = w;
}

// Quantize BF16 [K, T] -> NVFP4 packet (RowMajor / Tiled128 / Tiled256 scales).
template <int TileTokens>
__global__ __launch_bounds__(256) void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, int k, int tokens, float input_scale) {
    const int groups_per_row = k / 16;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * groups_per_row;
    const std::int64_t idx   = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int tok = static_cast<int>(idx / groups_per_row);
    const int grp = static_cast<int>(idx % groups_per_row);
    const auto q =
        common::quantize_nvfp4_k16(x + static_cast<std::int64_t>(tok) * k + grp * 16, input_scale);
    auto* dst =
        reinterpret_cast<uint2*>(codes + static_cast<std::int64_t>(tok) * (k / 2) + grp * 8);
    *dst = make_uint2(q.codes_lo, q.codes_hi);
    if constexpr (TileTokens == 1) {
        scales[idx] = q.scale;
    } else {
        scales[cuda_detail::nvfp4_tiled_scale_offset<TileTokens>(tok, grp, groups_per_row)] =
            q.scale;
    }
}

// Decode opaque quantized packet -> BF16 [K, T] when bf16_view is empty.
__global__ __launch_bounds__(256) void decode_fp8_row_pkt_to_bf16_kernel(
    const std::uint8_t* __restrict__ codes, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int k, int tokens) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(idx / k);
        out[idx]      = __float2bfloat16_rn(decode_e4m3_f32(codes[idx]) * scales[tok]);
    }
}

__global__ __launch_bounds__(256) void decode_mxfp8_pkt_to_bf16_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int k, int tokens) {
    const int gpr            = k / 32;
    const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int tok = static_cast<int>(idx / k);
        const int col = static_cast<int>(idx % k);
        const float s = common::ue8m0_to_float(scales[static_cast<std::int64_t>(tok) * gpr + (col >> 5)]);
        out[idx]      = __float2bfloat16_rn(decode_e4m3_f32(codes[idx]) * s);
    }
}

__global__ __launch_bounds__(256) void decode_fp8_block_pkt_to_bf16_kernel(
    const std::uint8_t* __restrict__ codes, const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int k, int tokens) {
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
__global__ __launch_bounds__(256) void decode_nvfp4_pkt_to_bf16_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, int k, int tokens, float inv_input_scale) {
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
        const float s     = decode_e4m3_f32(scales[s_idx]) * inv_input_scale;
        const float2 vals = decode_e2m1_byte_f32x2(codes[bidx]);
        const std::uint32_t packed = common::pack_bf16x2(vals.x * s, vals.y * s);
        *reinterpret_cast<std::uint32_t*>(out + static_cast<std::int64_t>(tok) * k + col2 * 2) =
            packed;
    }
}

void quantize_bf16_to_bound_target(const __nv_bfloat16* src, const cuda_detail::BoundPacketTarget& t,
                                   int k, int tokens, cudaStream_t stream) {
    const std::size_t bf16_bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) * 2ULL;
    if (t.bf16_out != nullptr && t.bf16_out != src) {
        CUDA_CHECK(cudaMemcpyAsync(t.bf16_out, src, bf16_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    if (t.runtime_kind == kPktTagBf16Alias || t.runtime_kind == kPktTagBf16Copy) { return; }
    if (t.runtime_kind == kPktTagFp8RowA8) {
        quantize_bf16_to_fp8_row_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
            src, t.codes, static_cast<float*>(t.scales), k, tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t.runtime_kind == kPktTagMxfp8A8) {
        const std::int64_t total = static_cast<std::int64_t>(tokens) * (k / 32);
        const unsigned blocks    = static_cast<unsigned>((total + 255) / 256);
        quantize_bf16_to_mxfp8_kernel<<<blocks, 256, 0, stream>>>(
            src, t.codes, static_cast<std::uint8_t*>(t.scales), k, tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t.runtime_kind == kPktTagFp8BlockA8) {
        const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(tokens));
        quantize_bf16_to_fp8_block_kernel<<<grid, 32, 0, stream>>>(
            src, t.codes, static_cast<float*>(t.scales), k, tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (cuda_detail::is_nvfp4_packet_kind(t.runtime_kind)) {
        const std::int64_t total = static_cast<std::int64_t>(tokens) * (k / 16);
        const unsigned blocks    = static_cast<unsigned>((total + 255) / 256);
        if (t.runtime_kind == kPktTagNvfp4Tiled256) {
            quantize_bf16_to_nvfp4_kernel<256><<<blocks, 256, 0, stream>>>(
                src, t.codes, static_cast<std::uint8_t*>(t.scales), k, tokens, t.nvfp4_input_scale);
        } else if (t.runtime_kind == kPktTagNvfp4Tiled128) {
            quantize_bf16_to_nvfp4_kernel<128><<<blocks, 256, 0, stream>>>(
                src, t.codes, static_cast<std::uint8_t*>(t.scales), k, tokens, t.nvfp4_input_scale);
        } else {
            quantize_bf16_to_nvfp4_kernel<1><<<blocks, 256, 0, stream>>>(
                src, t.codes, static_cast<std::uint8_t*>(t.scales), k, tokens, t.nvfp4_input_scale);
        }
        CUDA_CHECK(cudaGetLastError());
        cuda_detail::zero_nvfp4_pad_scales(t.runtime_kind, static_cast<std::uint8_t*>(t.scales),
                                           tokens, t.padded_tokens, k, stream);
        return;
    }
    throw std::invalid_argument("v100 packet: unsupported runtime packet tag");
}

} // namespace

ActivationPacketPlan v100_plan_activation_packet(
    std::span<const ActivationConsumerDesc> consumers, std::int32_t min_tokens,
    std::int32_t max_tokens, ActivationPacketPlanOptions opts) {
    common::validate_token_range(min_tokens, max_tokens, "plan_activation_packet");
    if (consumers.empty()) {
        throw std::invalid_argument("plan_activation_packet: consumers must not be empty");
    }
    const std::int32_t k = consumers[0].k;
    if (k <= 0) { throw std::invalid_argument("plan_activation_packet: consumer K must be > 0"); }

    enum class QuantKind : std::uint8_t { None, Nvfp4A4, Fp8RowA8, Mxfp8A8, Fp8BlockA8 };
    bool wants_nvfp4_a4     = false;
    bool wants_fp8_row_a8   = false;
    bool wants_mxfp8_a8     = false;
    bool wants_fp8_block_a8 = false;
    float nvfp4_act_scale   = 1.0F;
    bool all_same_quant     = true;
    QuantKind first_quant   = QuantKind::None;
    bool first_quant_set    = false;
    bool all_have_n         = true;

    for (const auto& c : consumers) {
        if (c.k != k) {
            throw std::invalid_argument("plan_activation_packet: all consumers must share K");
        }
        if (c.n < 0) {
            throw std::invalid_argument("plan_activation_packet: consumer N must be >= 0");
        }
        if (c.n == 0) { all_have_n = false; }
        require_supported_linear_qtype(c.weight_qtype, c.weight_layout, "plan_activation_packet");

        QuantKind qk = QuantKind::None;
        if ((c.weight_qtype == QType::NVFP4 || c.weight_qtype == QType::NVFP4_MUL) &&
            c.policy == ActivationPolicy::AllowA4 && (k % 64) == 0 && c.activation_scale > 0.0F) {
            wants_nvfp4_a4 = true;
            if (!first_quant_set) {
                nvfp4_act_scale = c.activation_scale;
            } else if (nvfp4_act_scale != c.activation_scale) {
                all_same_quant = false;
            }
            qk = QuantKind::Nvfp4A4;
        } else if (c.weight_qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 32) == 0) {
            wants_fp8_row_a8 = true;
            qk               = QuantKind::Fp8RowA8;
        } else if (c.weight_qtype == QType::MXFP8 &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 32) == 0) {
            wants_mxfp8_a8 = true;
            qk             = QuantKind::Mxfp8A8;
        } else if ((c.weight_qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
                    c.weight_qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) &&
                   (c.policy == ActivationPolicy::AllowA8 || c.policy == ActivationPolicy::AllowA4) &&
                   (k % 128) == 0) {
            wants_fp8_block_a8 = true;
            qk                 = QuantKind::Fp8BlockA8;
        }
        if (!first_quant_set) {
            first_quant     = qk;
            first_quant_set = true;
        } else if (qk != first_quant) {
            all_same_quant = false;
        }
    }

    ActivationPacketPlan plan{};
    plan.aliases_bf16 = opts.allow_alias_bf16;
    const std::size_t raw_bf16_bytes =
        opts.allow_alias_bf16
            ? 0ULL
            : common::align_up<256>(static_cast<std::size_t>(k) *
                                    static_cast<std::size_t>(max_tokens) * 2ULL);
    // When allow_alias_bf16 is true (default model path), require BF16 so consumers on V100 read
    // the zero-copy BF16 alias directly without A8/A4 accuracy loss while still maintaining valid
    // opaque packet storage when consumers explicitly request AllowA8/AllowA4.
    const bool can_omit_bf16 =
        !opts.allow_alias_bf16 && !opts.require_bf16 && all_same_quant && all_have_n;

    if (wants_nvfp4_a4) {
        std::uint32_t tag = kPktTagNvfp4Auto;
        if (can_omit_bf16 && (k % 256) == 0) {
            if (min_tokens >= 256) {
                tag = kPktTagNvfp4Tiled256;
            } else if (min_tokens > 64 && max_tokens < 256) {
                tag = kPktTagNvfp4Tiled128;
            } else if (max_tokens <= 64) {
                tag = kPktTagNvfp4RowMajor;
            }
        } else if (can_omit_bf16) {
            tag = kPktTagNvfp4RowMajor;
        }
        const std::uint32_t worst_tag =
            (tag == kPktTagNvfp4Auto)
                ? ((k % 256) == 0 ? kPktTagNvfp4Tiled256 : kPktTagNvfp4RowMajor)
                : tag;
        plan.requires_bf16 = !can_omit_bf16;
        const std::size_t a4_bytes =
            cuda_detail::compute_cuda_packet_subbuffers(worst_tag, max_tokens, k).quant_bytes;
        plan.packet_bytes        = a4_bytes + (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(tag, nvfp4_act_scale);
        return plan;
    }
    if (wants_fp8_row_a8) {
        plan.requires_bf16 = !can_omit_bf16;
        const std::size_t a8_bytes =
            cuda_detail::compute_cuda_packet_subbuffers(kPktTagFp8RowA8, max_tokens, k).quant_bytes;
        plan.packet_bytes        = a8_bytes + (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagFp8RowA8);
        return plan;
    }
    if (wants_mxfp8_a8) {
        plan.requires_bf16 = !can_omit_bf16;
        const std::size_t a8_bytes =
            cuda_detail::compute_cuda_packet_subbuffers(kPktTagMxfp8A8, max_tokens, k).quant_bytes;
        plan.packet_bytes        = a8_bytes + (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagMxfp8A8);
        return plan;
    }
    if (wants_fp8_block_a8) {
        plan.requires_bf16 = !can_omit_bf16;
        const std::size_t a8_bytes =
            cuda_detail::compute_cuda_packet_subbuffers(kPktTagFp8BlockA8, max_tokens, k).quant_bytes;
        plan.packet_bytes        = a8_bytes + (plan.requires_bf16 ? raw_bf16_bytes : 0ULL);
        plan.opaque_encoding_tag = encode_packet_tag(kPktTagFp8BlockA8);
        return plan;
    }

    plan.requires_bf16 = true;
    plan.packet_bytes  = raw_bf16_bytes;
    plan.opaque_encoding_tag =
        encode_packet_tag(opts.allow_alias_bf16 ? kPktTagBf16Alias : kPktTagBf16Copy);
    return plan;
}

void v100_prepare_activation_packet(const Tensor& x, const ActivationPacketPlan& plan,
                                    ActivationPacket& out, WorkspaceArena&,
                                    const ExecutionView& exec) {
    common::validate_bf16_matrix_2d(x, "x", "prepare_activation_packet");
    if (!exec.valid() || !is_device_memory(x.memory_kind) || x.device_id != exec.device_id()) {
        throw std::invalid_argument("prepare_activation_packet: invalid device or stream");
    }
    const std::int32_t k      = x.ne[0];
    const std::int32_t tokens = x.ne[1];
    const auto kind           = packet_tag_kind(plan.opaque_encoding_tag);
    if (kind == kPktTagBf16Alias) {
        out.k                   = k;
        out.tokens              = tokens;
        out.opaque_encoding_tag = plan.opaque_encoding_tag;
        out.bf16_view           = x;
        return;
    }
    if (plan.aliases_bf16 && plan.requires_bf16) {
        out.bf16_view = x;
    }
    const auto target = cuda_detail::bind_fused_packet_target(
        plan, out, k, tokens, false, exec.device_id(), "prepare_activation_packet");
    quantize_bf16_to_bound_target(static_cast<const __nv_bfloat16*>(x.data), target, k, tokens,
                                  cuda_stream_of(exec));
}

void emit_bf16_to_packet(const Tensor& src_bf16, const ActivationPacketPlan& out_plan,
                         ActivationPacket& out_packet, int device_id, cudaStream_t stream,
                         const char* op_name) {
    const std::int32_t k      = src_bf16.ne[0];
    const std::int32_t tokens = src_bf16.ne[1];
    const auto target = cuda_detail::bind_fused_packet_target(
        out_plan, out_packet, k, tokens, false, device_id, op_name);
    quantize_bf16_to_bound_target(static_cast<const __nv_bfloat16*>(src_bf16.data), target, k,
                                  tokens, stream);
}

Tensor resolve_packet_as_bf16(const ActivationPacket& pkt, WorkspaceArena& workspace, int device_id,
                              cudaStream_t stream, const char* op_name) {
    if (pkt.bf16_view.data != nullptr) { return pkt.bf16_view; }
    const std::int32_t k      = pkt.k;
    const std::int32_t tokens = pkt.tokens;
    const std::uint32_t kind  = packet_tag_kind(pkt.opaque_encoding_tag);
    if (k <= 0 || tokens <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": invalid packet dimensions");
    }
    if (!pkt.opaque_storage.data || !is_device_memory(pkt.opaque_storage.kind) ||
        pkt.opaque_storage.device_id != device_id) {
        throw std::invalid_argument(std::string(op_name) + ": invalid opaque packet storage");
    }
    const auto sub = cuda_detail::compute_cuda_packet_subbuffers(kind, tokens, k);
    if (sub.quant_bytes == 0 || pkt.opaque_storage.bytes < sub.quant_bytes) {
        throw std::invalid_argument(std::string(op_name) + ": opaque packet storage too small");
    }
    const std::size_t bf16_bytes =
        common::align_up<256>(static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) * 2ULL);
    if (workspace.remaining_bytes() < bf16_bytes) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": insufficient workspace for opaque packet unpack");
    }
    auto out_span = workspace.alloc_bytes(bf16_bytes, 256ULL);
    Tensor out(out_span, DType::BF16, {k, tokens});

    const auto* codes  = reinterpret_cast<const std::uint8_t*>(pkt.opaque_storage.data);
    const void* scales = pkt.opaque_storage.subspan(sub.scale_offset, sub.scale_bytes).data;
    auto* dst          = static_cast<__nv_bfloat16*>(out.data);

    if (kind == kPktTagFp8RowA8) {
        const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
        decode_fp8_row_pkt_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
            codes, static_cast<const float*>(scales), dst, k, tokens);
    } else if (kind == kPktTagMxfp8A8) {
        const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
        decode_mxfp8_pkt_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
            codes, static_cast<const std::uint8_t*>(scales), dst, k, tokens);
    } else if (kind == kPktTagFp8BlockA8) {
        const std::int64_t total = static_cast<std::int64_t>(tokens) * k;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
        decode_fp8_block_pkt_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
            codes, static_cast<const float*>(scales), dst, k, tokens);
    } else if (cuda_detail::is_nvfp4_packet_kind(kind)) {
        const float scale = packet_tag_scale(pkt.opaque_encoding_tag);
        if (!(scale > 0.0F)) {
            throw std::invalid_argument(std::string(op_name) + ": invalid NVFP4 packet scale");
        }
        const float inv_scale    = 1.0F / scale;
        const std::int64_t total = static_cast<std::int64_t>(tokens) * (k / 2);
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
        if (kind == kPktTagNvfp4Tiled256) {
            decode_nvfp4_pkt_to_bf16_kernel<256><<<blocks, 256, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(scales), dst, k, tokens, inv_scale);
        } else if (kind == kPktTagNvfp4Tiled128) {
            decode_nvfp4_pkt_to_bf16_kernel<128><<<blocks, 256, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(scales), dst, k, tokens, inv_scale);
        } else {
            decode_nvfp4_pkt_to_bf16_kernel<1><<<blocks, 256, 0, stream>>>(
                codes, static_cast<const std::uint8_t*>(scales), dst, k, tokens, inv_scale);
        }
    } else {
        throw std::invalid_argument(std::string(op_name) + ": unsupported opaque packet tag");
    }
    CUDA_CHECK(cudaGetLastError());
    return out;
}

} // namespace ninfer::ops::v100
