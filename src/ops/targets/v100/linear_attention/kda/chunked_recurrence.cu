#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "targets/v100/linear_attention/core/ragged_index.cuh"
#include "targets/v100/linear_attention/core/state_io.cuh"
#include "targets/v100/linear_attention/kda/chunked.cuh"

#include <algorithm>
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <mutex>

namespace ninfer::ops::v100::linear_attn {
namespace {

using kda_chunk::hmma_rr;
using kda_chunk::kChunkSize;
using kda_chunk::KdaChunk16;
using kda_chunk::kHeadDim;
using kda_chunk::launch_kda_chunk_prepare_internal;
using kda_chunk::pow2_norm;
using kda_chunk::swiz_d128;
using kda_chunk::swiz_k16;
using kda_chunk::swiz_v32;

inline constexpr int kRecDV      = 32;
inline constexpr int kRecStripes = kHeadDim / kRecDV; // 4

struct alignas(256) KdaRecFastShared {
    KdaChunk16 pkt;
    union {
        uint2 s_h[kHeadDim][8];
        struct {
            float delta_buf[kChunkSize][kRecDV + 1];
            uint2 ds_h[kChunkSize][8];
        } st_b;
    } u;
    float r_buf[kChunkSize][kRecDV + 1];
    float h_buf[kChunkSize][kRecDV + 1];
    __nv_bfloat16 v_b[kChunkSize][kRecDV];
    float wmax[4];
    unsigned wflag[4];
    float ds_max[4];
    unsigned ds_bad[4];
};

struct alignas(256) KdaRecSeqShared {
    float st_f32[kRecDV][kHeadDim];
    float q_f[kHeadDim];
    float k_f[kHeadDim];
    float g_f[kHeadDim];
    float dt_b[kHeadDim];
    float v_f[kRecDV];
    float beta_val;
};

union alignas(256) KdaRecSharedUnion {
    KdaRecFastShared fast;
    KdaRecSeqShared seq;
};

static_assert(sizeof(KdaRecSharedUnion) <= 32768);

template <auto Kernel>
void ensure_rec_carveout(int dev) {
    static std::atomic<std::uint64_t> configured_mask{0};
    const auto bit = static_cast<unsigned>(dev) < 64U ? (std::uint64_t{1} << dev) : 0U;
    if (bit != 0U && (configured_mask.load(std::memory_order_acquire) & bit) != 0U) { return; }
    static std::mutex mu;
    const std::lock_guard lock(mu);
    if (bit != 0U && (configured_mask.load(std::memory_order_relaxed) & bit) != 0U) { return; }
    (void)cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (bit != 0U) { configured_mask.fetch_or(bit, std::memory_order_release); }
}

// Pure sm_70 Volta FP16 HMMA.884 KDA BT=16 recurrence kernel.
// 4 warps = 128 threads, kDV = 32 (4 stripes/head), ~28 KiB SMEM -> 3 CTAs/SM on V100.
// Runs K_d@S^T, Q_d@S^T, and K_r^T@Delta on native HMMA.884 with exact FP32 solve/mqk
// and a zero-workspace sequential FP32 fallback for extreme out-of-range inputs.
template <bool Normalize, bool Ragged, class StateT>
__global__ __launch_bounds__(128, 3) void kda_chunk_recurrence_kernel(
    const __grid_constant__ KdaKernelArgs args, const KdaChunk16* __restrict__ kda_ws,
    std::int32_t win_chunk_begin, std::int32_t win_chunk_count, std::int32_t win_idx,
    float* __restrict__ carry_base, const std::int32_t* __restrict__ cu_seqlens,
    const common::RaggedChunkHeader* ragged_header,
    const common::RaggedChunkEntry* ragged_entries) {
    __shared__ KdaRecSharedUnion smu;
    auto& sm = smu.fast;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int h      = lane >> 4;
    const int t      = lane & 3;
    const int a_row  = t + 4 * h;
    const int c_row0 = (lane & 1) + 4 * h;
    const int c_row1 = c_row0 + 2;
    const int c_col  = qp * 8 + (lane & 2);
    const int b_col4 = 2 * qp + h;
    const int sub    = (lane & 2) >> 1;

    const int head = static_cast<int>(blockIdx.x) / kRecStripes;
    const int v0   = (static_cast<int>(blockIdx.x) % kRecStripes) * kRecDV;
    const int qh   = head / (args.value_heads / args.qk_heads);
    const int w_k0 = warp * 32;

    const int win_chunk_end = win_chunk_begin + win_chunk_count;
    int seg_idx             = 0;
    int seg_count           = 1;
    if constexpr (Ragged) {
        if (win_chunk_begin >= ragged_header->total_chunks) { return; }
        const int n = ragged_header->num_chunked;
        const int first =
            win_chunk_begin == 0 ? 0 : find_ragged_chunk_index(ragged_entries, n, win_chunk_begin);
        seg_idx   = first + static_cast<int>(blockIdx.y);
        seg_count = min(n, first + win_chunk_count);
    } else {
        (void)cu_seqlens;
        (void)ragged_header;
        (void)ragged_entries;
    }

    const auto* q_ptr    = static_cast<const __nv_bfloat16*>(args.q);
    const auto* k_ptr    = static_cast<const __nv_bfloat16*>(args.k);
    const auto* v_ptr    = static_cast<const __nv_bfloat16*>(args.v);
    const auto* g_ptr    = static_cast<const __nv_bfloat16*>(args.g);
    const auto* beta_ptr = static_cast<const __nv_bfloat16*>(args.beta);
    auto* out_ptr        = static_cast<__nv_bfloat16*>(args.out);

    const std::int64_t head_elems = static_cast<std::int64_t>(head) * kHeadDim * kHeadDim;
    const std::int64_t slot_elems =
        static_cast<std::int64_t>(args.value_heads) * kHeadDim * kHeadDim;

    for (int item = seg_idx; item < seg_count;
         item += (Ragged ? static_cast<int>(gridDim.y) : 1)) {
        int seg_id          = 0;
        int seg_token_begin = 0;
        int seg_len         = args.width;
        int seg_first_chunk = 0;
        int seg_end_chunk   = (args.width + kChunkSize - 1) / kChunkSize;

        if constexpr (Ragged) {
            const auto entry = ragged_entries[item];
            seg_id           = entry.segment;
            seg_token_begin  = entry.token_begin;
            seg_len          = cu_seqlens[seg_id + 1] - seg_token_begin;
            seg_first_chunk  = entry.first_chunk;
            seg_end_chunk    = seg_first_chunk + entry.num_chunks;
        }

        const int c_begin = max(seg_first_chunk, win_chunk_begin);
        const int c_end   = min(seg_end_chunk, win_chunk_end);
        if (c_begin >= c_end) { continue; }
        const int num_chunks   = c_end - c_begin;
        const bool starts_here = (c_begin == seg_first_chunk);
        const bool ends_here   = (c_end == seg_end_chunk);
        const bool carry_in    = (!starts_here) && (carry_base != nullptr);
        const bool carry_out   = (!ends_here) && (carry_base != nullptr);

        // 1. Load initial FP32 master state into registers across all 4 warps.
        float state[4][8];
        {
            const float* carry_in_ptr = nullptr;
            const StateT* ext_in_ptr  = nullptr;
            bool valid_src            = false;
            if (carry_in) {
                const int cslot = Ragged ? (win_idx & 1) : 0;
                carry_in_ptr    = carry_base + cslot * slot_elems + head_elems;
            } else if (starts_here) {
                if constexpr (Ragged) {
                    const std::int64_t soff = args.src_offsets[seg_id];
                    valid_src               = is_valid_state_offset(soff);
                    if (valid_src) {
                        ext_in_ptr = reinterpret_cast<const StateT*>(
                                         static_cast<const std::byte*>(args.state_in) + soff) +
                                     head_elems;
                    }
                } else {
                    valid_src = (args.state_in != nullptr);
                    if (valid_src) {
                        ext_in_ptr = static_cast<const StateT*>(args.state_in) + head_elems;
                    }
                }
            } else {
                valid_src = true;
                if constexpr (Ragged) {
                    ext_in_ptr = reinterpret_cast<const StateT*>(
                                     static_cast<const std::byte*>(args.state_out) +
                                     args.dst_offsets[seg_id]) +
                                 head_elems;
                } else {
                    ext_in_ptr = static_cast<const StateT*>(args.state_out) + head_elems;
                }
            }

            float ms     = 0.0F;
            unsigned sbd = 0U;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0  = w_k0 + mi * 8 + c_row0;
                const int r1  = w_k0 + mi * 8 + c_row1;
                const auto ld = [&](int v_off, int k_row) -> float {
                    if (carry_in) {
                        return carry_in_ptr[static_cast<std::int64_t>(v0 + v_off) * kHeadDim +
                                            k_row];
                    }
                    if (!valid_src) { return 0.0F; }
                    return common::load_state_scalar(
                        ext_in_ptr + static_cast<std::int64_t>(v0 + v_off) * kHeadDim + k_row);
                };
                state[mi][0] = ld(c_col + 0, r0);
                state[mi][1] = ld(c_col + 1, r0);
                state[mi][2] = ld(c_col + 0, r1);
                state[mi][3] = ld(c_col + 1, r1);
                state[mi][4] = ld(c_col + 4, r0);
                state[mi][5] = ld(c_col + 5, r0);
                state[mi][6] = ld(c_col + 4, r1);
                state[mi][7] = ld(c_col + 5, r1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ms = fmaxf(ms, fabsf(state[mi][i]));
                    if (!isfinite(state[mi][i])) { sbd = 1U; }
                }
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                ms = fmaxf(ms, __shfl_xor_sync(0xffffffffU, ms, step));
                sbd |= __shfl_xor_sync(0xffffffffU, sbd, step);
            }
            if (lane == 0) {
                sm.wmax[warp]  = ms;
                sm.wflag[warp] = sbd;
            }
        }
        __syncthreads();

        // 2. Process all chunks in this window for this segment.
        for (int lc = 0; lc < num_chunks; ++lc) {
            const int wc       = (c_begin - win_chunk_begin) + lc;
            const int seg_tok0 = (c_begin - seg_first_chunk + lc) * kChunkSize;
            const int c_tok0   = seg_token_begin + seg_tok0;
            const int c_len    = min(kChunkSize, seg_len - seg_tok0);

            const KdaChunk16* pkt_g =
                kda_ws + static_cast<std::int64_t>(head) * win_chunk_count + wc;

            // Load KdaChunk16 (15104 B = 944 uint4) into SMEM via coalesced __ldg.
            constexpr int kPktVecs = static_cast<int>(sizeof(KdaChunk16) / 16);
            const auto* pkt_src    = reinterpret_cast<const uint4*>(pkt_g);
            auto* pkt_dst          = reinterpret_cast<uint4*>(&sm.pkt);
#pragma unroll 4
            for (int i = tid; i < kPktVecs; i += 128) { pkt_dst[i] = __ldg(pkt_src + i); }

            // Load V[16, 32] BF16 (128 uint2 = exactly 1 uint2/thread).
            {
                const int vr = tid >> 3;
                const int vc = (tid & 7) << 2;
                uint2 vv     = make_uint2(0U, 0U);
                if (vr < c_len) {
                    const std::int64_t vo =
                        (static_cast<std::int64_t>(c_tok0 + vr) * args.value_heads + head) *
                            kHeadDim +
                        v0 + vc;
                    vv = __ldg(reinterpret_cast<const uint2*>(v_ptr + vo));
                }
                *reinterpret_cast<uint2*>(&sm.v_b[vr][vc]) = vv;
            }

            // Compute state pow2 scale and quantize state -> sm.u.s_h[128][8].
            float sc_s = 1.0F, inv_s = 1.0F;
            bool ok_s = false;
            {
                const float max_s =
                    fmaxf(fmaxf(sm.wmax[0], sm.wmax[1]), fmaxf(sm.wmax[2], sm.wmax[3]));
                const unsigned bad_s = sm.wflag[0] | sm.wflag[1] | sm.wflag[2] | sm.wflag[3];
                pow2_norm(max_s, sc_s, inv_s, ok_s);
                ok_s = ok_s && (bad_s == 0U);
            }
            if (__builtin_expect(ok_s, true)) {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r0 = w_k0 + mi * 8 + c_row0;
                    const int r1 = w_k0 + mi * 8 + c_row1;
                    reinterpret_cast<half2*>(&sm.u.s_h[r0][swiz_v32(r0, qp * 2 + 0)])[sub] =
                        __floats2half2_rn(state[mi][0] * sc_s, state[mi][1] * sc_s);
                    reinterpret_cast<half2*>(&sm.u.s_h[r1][swiz_v32(r1, qp * 2 + 0)])[sub] =
                        __floats2half2_rn(state[mi][2] * sc_s, state[mi][3] * sc_s);
                    reinterpret_cast<half2*>(&sm.u.s_h[r0][swiz_v32(r0, qp * 2 + 1)])[sub] =
                        __floats2half2_rn(state[mi][4] * sc_s, state[mi][5] * sc_s);
                    reinterpret_cast<half2*>(&sm.u.s_h[r1][swiz_v32(r1, qp * 2 + 1)])[sub] =
                        __floats2half2_rn(state[mi][6] * sc_s, state[mi][7] * sc_s);
                }
            }
            __syncthreads();

            bool need_seq = (sm.pkt.ok_flags != 7U) || !ok_s;

            if (__builtin_expect(!need_seq, true)) {
                // Step A: Warps 0..1 compute P = K_d @ S^T -> R = V - P;
                //         Warps 2..3 compute H = Q_d @ S^T.
                {
                    const bool is_q    = (warp >= 2);
                    const int row_base = (warp & 1) * 8;
                    const int r_a      = row_base + a_row;
                    const half* ap     = (is_q ? sm.pkt.qd_h : sm.pkt.kd_h) + r_a * kHeadDim;
                    float acc[8]{};
#pragma unroll 4
                    for (int k = 0; k < kHeadDim; k += 8) {
                        const uint4 av = *reinterpret_cast<const uint4*>(ap + swiz_d128(r_a, k));
                        const uint2 b0 = sm.u.s_h[k + t][swiz_v32(k + t, b_col4)];
                        const uint2 b1 = sm.u.s_h[k + 4 + t][swiz_v32(k + 4 + t, b_col4)];
                        hmma_rr(acc, av.x, av.y, b0.x, b0.y);
                        hmma_rr(acc, av.z, av.w, b1.x, b1.y);
                    }
                    const int r0     = row_base + c_row0;
                    const int r1     = row_base + c_row1;
                    const float inv0 = is_q ? sm.pkt.qd_row_inv[r0] : sm.pkt.kd_row_inv[r0];
                    const float inv1 = is_q ? sm.pkt.qd_row_inv[r1] : sm.pkt.kd_row_inv[r1];

                    // Multiply row_inv and inv_s sequentially so neither underflows early.
                    const float p0 = (acc[0] * inv0) * inv_s;
                    const float p1 = (acc[1] * inv0) * inv_s;
                    const float p2 = (acc[2] * inv1) * inv_s;
                    const float p3 = (acc[3] * inv1) * inv_s;
                    const float p4 = (acc[4] * inv0) * inv_s;
                    const float p5 = (acc[5] * inv0) * inv_s;
                    const float p6 = (acc[6] * inv1) * inv_s;
                    const float p7 = (acc[7] * inv1) * inv_s;

                    if (!is_q) {
                        sm.r_buf[r0][c_col + 0] = __bfloat162float(sm.v_b[r0][c_col + 0]) - p0;
                        sm.r_buf[r0][c_col + 1] = __bfloat162float(sm.v_b[r0][c_col + 1]) - p1;
                        sm.r_buf[r1][c_col + 0] = __bfloat162float(sm.v_b[r1][c_col + 0]) - p2;
                        sm.r_buf[r1][c_col + 1] = __bfloat162float(sm.v_b[r1][c_col + 1]) - p3;
                        sm.r_buf[r0][c_col + 4] = __bfloat162float(sm.v_b[r0][c_col + 4]) - p4;
                        sm.r_buf[r0][c_col + 5] = __bfloat162float(sm.v_b[r0][c_col + 5]) - p5;
                        sm.r_buf[r1][c_col + 4] = __bfloat162float(sm.v_b[r1][c_col + 4]) - p6;
                        sm.r_buf[r1][c_col + 5] = __bfloat162float(sm.v_b[r1][c_col + 5]) - p7;
                    } else {
                        sm.h_buf[r0][c_col + 0] = p0;
                        sm.h_buf[r0][c_col + 1] = p1;
                        sm.h_buf[r1][c_col + 0] = p2;
                        sm.h_buf[r1][c_col + 1] = p3;
                        sm.h_buf[r0][c_col + 4] = p4;
                        sm.h_buf[r0][c_col + 5] = p5;
                        sm.h_buf[r1][c_col + 4] = p6;
                        sm.h_buf[r1][c_col + 5] = p7;
                    }
                }
                __syncthreads(); // sm.u.s_h is now dead; safe to write sm.u.st_b.

                // Step B: Exact FP32 Delta = solve @ R, Out = H + mqk @ Delta, and ds_h pack.
                const int col_v = lane;
                float ds_loc[4];
                float dmax    = 0.0F;
                unsigned dbad = 0U;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r       = warp * 4 + i;
                    const float* srow = sm.pkt.solve + r * kChunkSize;
                    float d           = 0.0F;
                    for (int k = 0; k <= r; ++k) { d = fmaf(srow[k], sm.r_buf[k][col_v], d); }
                    sm.u.st_b.delta_buf[r][col_v] = d;
                    const float ds                = d * sm.pkt.kr_col_inv[r];
                    ds_loc[i]                     = ds;
                    dmax                          = fmaxf(dmax, fabsf(ds));
                    if (!isfinite(ds)) { dbad = 1U; }
                }
#pragma unroll
                for (int step = 16; step > 0; step >>= 1) {
                    dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffU, dmax, step));
                    dbad |= __shfl_xor_sync(0xffffffffU, dbad, step);
                }
                if (lane == 0) {
                    sm.ds_max[warp] = dmax;
                    sm.ds_bad[warp] = dbad;
                }
                __syncthreads();

                float sc_ds = 1.0F, inv_ds = 1.0F;
                bool ok_ds = false;
                {
                    const float max_ds = fmaxf(fmaxf(sm.ds_max[0], sm.ds_max[1]),
                                               fmaxf(sm.ds_max[2], sm.ds_max[3]));
                    const unsigned bad_ds =
                        sm.ds_bad[0] | sm.ds_bad[1] | sm.ds_bad[2] | sm.ds_bad[3];
                    pow2_norm(max_ds, sc_ds, inv_ds, ok_ds);
                    ok_ds = ok_ds && (bad_ds == 0U);
                }

                if (__builtin_expect(!ok_ds, false)) {
                    need_seq = true;
                } else {
                    // Emit coalesced BF16 output + quantize ds_h in registers -> SMEM.
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int r       = warp * 4 + i;
                        const float* mrow = sm.pkt.mqk + r * kChunkSize;
                        float o           = sm.h_buf[r][col_v];
                        for (int k = 0; k <= r; ++k) {
                            o = fmaf(mrow[k], sm.u.st_b.delta_buf[k][col_v], o);
                        }
                        if (r < c_len) {
                            const std::int64_t oo =
                                (static_cast<std::int64_t>(c_tok0 + r) * args.value_heads + head) *
                                    kHeadDim +
                                v0 + col_v;
                            out_ptr[oo] = __float2bfloat16_rn(o * args.scale);
                        }
                        const float ds_hi = __shfl_down_sync(0xffffffffU, ds_loc[i], 1);
                        if ((col_v & 1) == 0) {
                            reinterpret_cast<half2*>(
                                &sm.u.st_b.ds_h[r][swiz_v32(r, col_v >> 2)])[(col_v & 2) >> 1] =
                                __floats2half2_rn(ds_loc[i] * sc_ds, ds_hi * sc_ds);
                        }
                    }
                    __syncthreads();

                    // Step C: Decay master state by gamma and apply HMMA.884 K_r^T @ ds_h * inv_ds.
                    float ms     = 0.0F;
                    unsigned sbd = 0U;
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int d_base = w_k0 + mi * 8;
                        const int r0     = d_base + c_row0;
                        const int r1     = d_base + c_row1;
                        const float g0   = sm.pkt.gamma[r0];
                        const float g1   = sm.pkt.gamma[r1];
                        state[mi][0] *= g0;
                        state[mi][1] *= g0;
                        state[mi][4] *= g0;
                        state[mi][5] *= g0;
                        state[mi][2] *= g1;
                        state[mi][3] *= g1;
                        state[mi][6] *= g1;
                        state[mi][7] *= g1;

                        float upd[8]{};
                        const int ra       = d_base + a_row;
                        const half* kr_row = sm.pkt.kr_t_h + ra * kChunkSize;
#pragma unroll
                        for (int k = 0; k < kChunkSize; k += 8) {
                            const uint4 av =
                                *reinterpret_cast<const uint4*>(kr_row + swiz_k16(ra, k));
                            const uint2 b0 = sm.u.st_b.ds_h[k + t][swiz_v32(k + t, b_col4)];
                            const uint2 b1 =
                                sm.u.st_b.ds_h[k + 4 + t][swiz_v32(k + 4 + t, b_col4)];
                            hmma_rr(upd, av.x, av.y, b0.x, b0.y);
                            hmma_rr(upd, av.z, av.w, b1.x, b1.y);
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            state[mi][i] = fmaf(upd[i], inv_ds, state[mi][i]);
                            ms           = fmaxf(ms, fabsf(state[mi][i]));
                            if (!isfinite(state[mi][i])) { sbd = 1U; }
                        }
                    }
#pragma unroll
                    for (int step = 16; step > 0; step >>= 1) {
                        ms = fmaxf(ms, __shfl_xor_sync(0xffffffffU, ms, step));
                        sbd |= __shfl_xor_sync(0xffffffffU, sbd, step);
                    }
                    if (lane == 0) {
                        sm.wmax[warp]  = ms;
                        sm.wflag[warp] = sbd;
                    }
                }
            }

            if (__builtin_expect(need_seq, false)) {
                // Cold exact FP32 sequential chunk fallback (zero extra workspace).
                __syncthreads();
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r0                   = w_k0 + mi * 8 + c_row0;
                    const int r1                   = w_k0 + mi * 8 + c_row1;
                    smu.seq.st_f32[c_col + 0][r0]  = state[mi][0];
                    smu.seq.st_f32[c_col + 1][r0]  = state[mi][1];
                    smu.seq.st_f32[c_col + 0][r1]  = state[mi][2];
                    smu.seq.st_f32[c_col + 1][r1]  = state[mi][3];
                    smu.seq.st_f32[c_col + 4][r0]  = state[mi][4];
                    smu.seq.st_f32[c_col + 5][r0]  = state[mi][5];
                    smu.seq.st_f32[c_col + 4][r1]  = state[mi][6];
                    smu.seq.st_f32[c_col + 5][r1]  = state[mi][7];
                }
                smu.seq.dt_b[tid] = args.dt_bias[head * kHeadDim + tid];
                const float a_sc  = expf(args.a_log[head]);
                const float lbe   = args.lower_bound * common::kLog2E;
                __syncthreads();

                for (int tok = 0; tok < c_len; ++tok) {
                    const std::int64_t tc = static_cast<std::int64_t>(c_tok0 + tok);
                    const std::int64_t qo = (tc * args.qk_heads + qh) * kHeadDim + tid;
                    const std::int64_t vo = (tc * args.value_heads + head) * kHeadDim;
                    smu.seq.q_f[tid]      = __bfloat162float(q_ptr[qo]);
                    smu.seq.k_f[tid]      = __bfloat162float(k_ptr[qo]);
                    smu.seq.g_f[tid]      = common::exp2_approx_ftz(
                        lbe * common::sigmoid(a_sc * (__bfloat162float(g_ptr[vo + tid]) +
                                                      smu.seq.dt_b[tid])));
                    if (tid < kRecDV) { smu.seq.v_f[tid] = __bfloat162float(v_ptr[vo + v0 + tid]); }
                    if (tid == 0) {
                        smu.seq.beta_val =
                            common::sigmoid(__bfloat162float(beta_ptr[tc * args.value_heads + head]));
                    }
                    __syncthreads();

                    if constexpr (Normalize) {
                        if (warp == 0 || warp == 1) {
                            float* vec = (warp == 0) ? smu.seq.q_f : smu.seq.k_f;
                            float sq   = 0.0F;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float val = vec[lane * 4 + j];
                                sq              = fmaf(val, val, sq);
                            }
                            const float inv = rsqrtf(common::warp_sum(sq) + common::kLinearQkL2NormEps);
#pragma unroll
                            for (int j = 0; j < 4; ++j) { vec[lane * 4 + j] *= inv; }
                        }
                        __syncthreads();
                    }

                    const int dk      = lane * 4;
                    const float4 kv   = common::load_vec<float4>(smu.seq.k_f + dk);
                    const float4 qv   = common::load_vec<float4>(smu.seq.q_f + dk);
                    const float4 av   = common::load_vec<float4>(smu.seq.g_f + dk);
                    const float bv    = smu.seq.beta_val;
                    const int dv_base = warp * 8;
                    for (int r = 0; r < 8; ++r) {
                        const int dv = dv_base + r;
                        float4 sv    = common::load_vec<float4>(smu.seq.st_f32[dv] + dk);
                        sv.x *= av.x;
                        sv.y *= av.y;
                        sv.z *= av.z;
                        sv.w *= av.w;
                        const float pred = common::warp_sum(
                            sv.x * kv.x + sv.y * kv.y + sv.z * kv.z + sv.w * kv.w);
                        const float delta = bv * (smu.seq.v_f[dv] - pred);
                        sv.x              = fmaf(delta, kv.x, sv.x);
                        sv.y              = fmaf(delta, kv.y, sv.y);
                        sv.z              = fmaf(delta, kv.z, sv.z);
                        sv.w              = fmaf(delta, kv.w, sv.w);
                        common::store_vec(smu.seq.st_f32[dv] + dk, sv);
                        const float odot = common::warp_sum(
                            sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w);
                        if (lane == 0) {
                            out_ptr[vo + v0 + dv] = __float2bfloat16_rn(odot * args.scale);
                        }
                    }
                    __syncthreads();
                }

                float ms     = 0.0F;
                unsigned sbd = 0U;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r0 = w_k0 + mi * 8 + c_row0;
                    const int r1 = w_k0 + mi * 8 + c_row1;
                    state[mi][0] = smu.seq.st_f32[c_col + 0][r0];
                    state[mi][1] = smu.seq.st_f32[c_col + 1][r0];
                    state[mi][2] = smu.seq.st_f32[c_col + 0][r1];
                    state[mi][3] = smu.seq.st_f32[c_col + 1][r1];
                    state[mi][4] = smu.seq.st_f32[c_col + 4][r0];
                    state[mi][5] = smu.seq.st_f32[c_col + 5][r0];
                    state[mi][6] = smu.seq.st_f32[c_col + 4][r1];
                    state[mi][7] = smu.seq.st_f32[c_col + 5][r1];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        ms = fmaxf(ms, fabsf(state[mi][i]));
                        if (!isfinite(state[mi][i])) { sbd = 1U; }
                    }
                }
#pragma unroll
                for (int step = 16; step > 0; step >>= 1) {
                    ms = fmaxf(ms, __shfl_xor_sync(0xffffffffU, ms, step));
                    sbd |= __shfl_xor_sync(0xffffffffU, sbd, step);
                }
                __syncthreads();
                if (lane == 0) {
                    sm.wmax[warp]  = ms;
                    sm.wflag[warp] = sbd;
                }
            }

            __syncthreads();
        }

        // 3. Publish final or intermediate carry state across all 4 warps.
        {
            float* carry_out_ptr = nullptr;
            StateT* ext_out_ptr  = nullptr;
            if (carry_out) {
                const int cslot = Ragged ? ((win_idx + 1) & 1) : 0;
                carry_out_ptr   = carry_base + cslot * slot_elems + head_elems;
            } else if constexpr (Ragged) {
                ext_out_ptr = reinterpret_cast<StateT*>(
                                  static_cast<std::byte*>(args.state_out) +
                                  args.dst_offsets[seg_id]) +
                              head_elems;
            } else {
                ext_out_ptr = static_cast<StateT*>(args.state_out) + head_elems;
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0  = w_k0 + mi * 8 + c_row0;
                const int r1  = w_k0 + mi * 8 + c_row1;
                const auto st = [&](int v_off, int k_row, float val) {
                    if (carry_out) {
                        carry_out_ptr[static_cast<std::int64_t>(v0 + v_off) * kHeadDim + k_row] =
                            val;
                    } else {
                        common::store_state_scalar(
                            ext_out_ptr + static_cast<std::int64_t>(v0 + v_off) * kHeadDim +
                                k_row,
                            val);
                    }
                };
                st(c_col + 0, r0, state[mi][0]);
                st(c_col + 1, r0, state[mi][1]);
                st(c_col + 0, r1, state[mi][2]);
                st(c_col + 1, r1, state[mi][3]);
                st(c_col + 4, r0, state[mi][4]);
                st(c_col + 5, r0, state[mi][5]);
                st(c_col + 4, r1, state[mi][6]);
                st(c_col + 5, r1, state[mi][7]);
            }
        }
        if constexpr (Ragged) { __syncthreads(); }
    }
}

template <bool Ragged>
void launch_kda_chunked_impl(const KdaKernelArgs& args, const V100KdaWorkspacePlan& ws_plan,
                             MemorySpan scratch, const std::int32_t* cu_seqlens,
                             const common::RaggedChunkHeader* header,
                             const common::RaggedChunkEntry* entries, cudaStream_t stream) {
    auto* kda_ws = reinterpret_cast<KdaChunk16*>(ws_plan.packets.bind(scratch).data);
    float* carry = ws_plan.carry_slots > 0
                       ? reinterpret_cast<float*>(ws_plan.fp32_carry.bind(scratch).data)
                       : nullptr;

    const int total_chunks = ws_plan.max_chunks;
    const unsigned seg_grid =
        Ragged ? static_cast<unsigned>(std::min({args.batch, ws_plan.window_chunks, 65535})) : 1U;
    const dim3 rec_grid(static_cast<unsigned>(args.value_heads * kRecStripes), seg_grid);

    const auto run_rec = [&]<bool Norm, class StateT>(int win_begin, int win_count, int win_idx) {
        ensure_rec_carveout<kda_chunk_recurrence_kernel<Norm, Ragged, StateT>>(scratch.device_id);
        kda_chunk_recurrence_kernel<Norm, Ragged, StateT><<<rec_grid, 128, 0, stream>>>(
            args, kda_ws, win_begin, win_count, win_idx, carry, cu_seqlens, header, entries);
        CUDA_CHECK(cudaGetLastError());
    };

    int win_idx = 0;
    for (int win_begin = 0; win_begin < total_chunks;
         win_begin += ws_plan.window_chunks, ++win_idx) {
        const int win_count = std::min(ws_plan.window_chunks, total_chunks - win_begin);
        launch_kda_chunk_prepare_internal(args, kda_ws, win_begin, win_count, Ragged, cu_seqlens,
                                          header, entries, scratch.device_id, stream);
        if (args.normalize_qk) {
            if (args.state_dtype == DType::BF16) {
                run_rec.template operator()<true, __nv_bfloat16>(win_begin, win_count, win_idx);
            } else {
                run_rec.template operator()<true, float>(win_begin, win_count, win_idx);
            }
        } else {
            if (args.state_dtype == DType::BF16) {
                run_rec.template operator()<false, __nv_bfloat16>(win_begin, win_count, win_idx);
            } else {
                run_rec.template operator()<false, float>(win_begin, win_count, win_idx);
            }
        }
    }
}

} // namespace

void launch_kda_chunked_single(const KdaKernelArgs& args, const V100KdaWorkspacePlan& ws_plan,
                               MemorySpan scratch, cudaStream_t stream) {
    launch_kda_chunked_impl<false>(args, ws_plan, scratch, nullptr, nullptr, nullptr, stream);
}

void launch_kda_chunked_ragged(const KdaKernelArgs& args, const std::int32_t* cu_seqlens,
                               const V100KdaWorkspacePlan& ws_plan, MemorySpan scratch,
                               cudaStream_t stream) {
    auto* header =
        reinterpret_cast<common::RaggedChunkHeader*>(ws_plan.ragged_header.bind(scratch).data);
    auto* short_segs =
        reinterpret_cast<std::int32_t*>(ws_plan.short_segments.bind(scratch).data);
    auto* entries =
        reinterpret_cast<common::RaggedChunkEntry*>(ws_plan.chunked_entries.bind(scratch).data);

    launch_build_ragged_chunk_index(cu_seqlens, args.batch, kV100KdaMinChunkTokens,
                                    kV100KdaChunkSize, header, short_segs, entries, stream);

    launch_kda_recurrent_ragged_short(args, cu_seqlens, header, short_segs, args.batch, stream);

    launch_kda_chunked_impl<true>(args, ws_plan, scratch, cu_seqlens, header, entries, stream);
}

} // namespace ninfer::ops::v100::linear_attn
