#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"
#include "targets/v100/attention/causal/common_dev.cuh"

#include <algorithm>

namespace ninfer::ops::v100_attn {
namespace {

template <int D, int GroupSize, int Warps, bool SingleM, common::KvCodecKind Codec>
__host__ __device__ constexpr int volta_grouped_smem_bytes() {
    constexpr int Br = SingleM ? 8 : (Warps * 16);
    // s_q[Br * D] (__half) + s_kv[32 * D] (__half) + aligned metadata
    return (Br * D + 32 * D) * 2 + 1024;
}

template <int D, int GroupSize, int Warps, bool SingleM, common::KvCodecKind Codec>
__launch_bounds__(Warps * 32, (Warps == 1 ? 4 : 2)) __global__
    void causal_volta_grouped_kernel(CausalBatchedLaunchArgs args, int q_tiles_per_head,
                                     int tok_tile) {
    static_assert(D == 128 || D == 256);
    static_assert(Warps >= 1 && Warps <= 4);
    static_assert(!SingleM || Warps == 1);

    constexpr int Br       = SingleM ? 8 : (Warps * 16);
    constexpr int MParts   = SingleM ? 1 : 2;
    constexpr int PvN      = D / 32; // 4 or 8
    constexpr int QkChunks = D / 8;  // 16 or 32
    constexpr int RowB     = D * 2;
    constexpr int KeySub   = 32;
    constexpr bool IsQuant = (Codec != common::KvCodecKind::Bf16F16 &&
                              Codec != common::KvCodecKind::Bf16Bf16);
    constexpr bool NeedVScan =
        (Codec == common::KvCodecKind::Bf16Bf16 || Codec == common::KvCodecKind::Int8G64 ||
         Codec == common::KvCodecKind::Fp8G128);

    const int worker_id = static_cast<int>(blockIdx.x);
    const int y_id      = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    const int batch = args.ragged_short ? args.ragged_hdr[0] : args.batch;
    if (batch <= 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    __shared__ int s_slice[5];
    int b = 0, local_split = 0, num_splits = 1, partial_base = 0, total_tiles = 0;
    if (!args.split.uses_partials) {
        if (worker_id >= batch) { return; }
        b            = worker_id;
        local_split  = 0;
        total_tiles  = causal_seq_visible_tiles(args, b);
        num_splits   = 1;
        partial_base = b;
    } else if (batch == 1) {
        b           = 0;
        total_tiles = causal_seq_visible_tiles(args, 0);
        if (total_tiles > 0) {
            const int by_t = total_tiles / args.split.min_tiles_per_split;
            int c          = by_t < 1 ? 1 : by_t;
            if (c > args.split.max_splits_per_seq) { c = args.split.max_splits_per_seq; }
            num_splits = c < args.split.pool_splits ? c : args.split.pool_splits;
            if (num_splits < 1) { num_splits = 1; }
        } else {
            num_splits = 0;
        }
        local_split  = worker_id;
        partial_base = 0;
        if (num_splits <= 0 || local_split >= num_splits) {
            ninfer::pdl::trigger_dependents();
            return;
        }
    } else if (batch > kMaxDynamicPoolBatch) {
        const auto sl = args.split_plan->worker(args.batch, worker_id);
        b             = sl.batch;
        local_split   = sl.local_split;
        num_splits    = sl.num_splits;
        partial_base  = sl.partial_base;
        total_tiles   = sl.tiles;
        if (b < 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
    } else {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, batch, [&](int bi) { return causal_seq_visible_tiles(args, bi); });
            const auto sl = pool.worker(worker_id);
            if (lane == 0) {
                s_slice[0] = sl.batch;
                s_slice[1] = sl.local_split;
                s_slice[2] = sl.num_splits;
                s_slice[3] = sl.partial_base;
                s_slice[4] = sl.tiles;
            }
        }
        __syncthreads();
        b            = s_slice[0];
        local_split  = s_slice[1];
        num_splits   = s_slice[2];
        partial_base = s_slice[3];
        total_tiles  = s_slice[4];
        if (b < 0 || num_splits <= 0 || local_split >= num_splits) {
            ninfer::pdl::trigger_dependents();
            return;
        }
    }

    const int base_t     = num_splits > 0 ? (total_tiles / num_splits) : 0;
    const int rem_t      = total_tiles - base_t * num_splits;
    const int tile_begin = local_split * base_t + min(local_split, rem_t);
    const int tile_end   = tile_begin + base_t + (local_split < rem_t ? 1 : 0);

    const int valid      = causal_seq_valid(args, b);
    const int q_heads    = args.geom.query_heads;
    const int width      = args.width;
    const int row_count  = (args.ragged_short ? valid : width) * GroupSize;
    const int row_base   = IsQuant ? (q_tile * tok_tile * GroupSize) : (q_tile * Br);
    const int row_end    = IsQuant ? min(row_count, row_base + tok_tile * GroupSize)
                                   : min(row_count, row_base + Br);

    const std::int64_t q_start     = causal_seq_q_start(args, b);
    const std::int64_t q_batch_off = q_start * q_heads * D;
    const __nv_bfloat16* q_ptr     = args.q + q_batch_off;
    __nv_bfloat16* out_ptr         = args.out + q_batch_off;
    const __nv_bfloat16* gate_base =
        args.mod.output_gate != nullptr ? (args.mod.output_gate + q_batch_off) : nullptr;
    float* lse_ptr = args.mod.lse_out != nullptr ? (args.mod.lse_out + q_start * q_heads) : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = warp; r < Br; r += Warps) {
                const int gr = row_base + r;
                if (gr >= row_end) { break; }
                const int tok      = gr / GroupSize;
                const int qh       = kv_head * GroupSize + (gr - tok * GroupSize);
                const std::int64_t roff = static_cast<std::int64_t>(tok) * q_heads + qh;
                __nv_bfloat16* dst = out_ptr + roff * D;
#pragma unroll
                for (int c = 0; c < D / 32; ++c) { dst[c * 32 + lane] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) { lse_ptr[roff] = -CUDART_INF_F; }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* s_q      = reinterpret_cast<__half*>(smem_raw);
    __half* s_kv     = s_q + Br * D;
    float* s_q_inv   = reinterpret_cast<float*>(s_kv + KeySub * D);
    float* s_k_inv   = s_q_inv + Br;
    float* s_v_amax  = s_k_inv + KeySub;
    const std::uint32_t qs_base = smem_u32(s_q);
    const std::uint32_t ks_base = smem_u32(s_kv);

    // Stage warp's Q rows (8 for SingleM, 16 otherwise) into XOR-swizzled FP16 SMEM
    // with inline D=256 Hadamard (if hadamard_k) + exact per-row Pow2Scale.
    constexpr int RowsPerWarp = SingleM ? 8 : 16;
    for (int i = 0; i < RowsPerWarp; ++i) {
        const int r     = warp * RowsPerWarp + i;
        const int gr    = row_base + r;
        const int tok   = gr < row_end ? (gr / GroupSize) : width;
        const int qh    = gr < row_end ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
        const bool live = (gr < row_end) && (tok < valid);
        const __nv_bfloat16* q_row =
            live ? (q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D) : nullptr;
        float qv[D / 32];
        float amax      = 0.0F;
        bool did_had_q  = false;
        if constexpr (D == 256) {
            if (args.mod.hadamard_k) {
                did_had_q = true;
                if (live) {
                    const uint4 raw = common::load_vec<uint4>(q_row + lane * 8);
                    const float2 a  = common::bf16x2_bits_to_float2(raw.x);
                    const float2 b2 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 c2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 e2 = common::bf16x2_bits_to_float2(raw.w);
                    qv[0] = a.x; qv[1] = a.y; qv[2] = b2.x; qv[3] = b2.y;
                    qv[4] = c2.x; qv[5] = c2.y; qv[6] = e2.x; qv[7] = e2.y;
                    hadamard_d256_warp_contiguous(qv, lane);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { amax = fmaxf(amax, fabsf(qv[j])); }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { qv[j] = 0.0F; }
                }
                amax               = common::warp_max<32>(amax);
                const Pow2Scale ps = make_pow2_scale(amax);
                if (lane == 0) { s_q_inv[r] = ps.inv; }
                const int sw      = (r & 3) | ((r >> 1) & 4);
                const int blk     = lane >> 3;
                const int sub8    = lane & 7;
                const int dst8    = (blk << 6) | ((sub8 ^ sw) << 3);
                const unsigned h0 = common::pack_f16x2(qv[0] * ps.scale, qv[1] * ps.scale);
                const unsigned h1 = common::pack_f16x2(qv[2] * ps.scale, qv[3] * ps.scale);
                const unsigned h2 = common::pack_f16x2(qv[4] * ps.scale, qv[5] * ps.scale);
                const unsigned h3 = common::pack_f16x2(qv[6] * ps.scale, qv[7] * ps.scale);
                common::store_vec(s_q + r * D + dst8, make_uint4(h0, h1, h2, h3));
            }
        }
        if (!did_had_q) {
#pragma unroll
            for (int c = 0; c < D / 32; ++c) {
                const int d   = c * 32 + lane;
                const float x = live ? __bfloat162float(q_row[d]) : 0.0F;
                qv[c]         = x;
                amax          = fmaxf(amax, fabsf(x));
            }
            amax               = common::warp_max<32>(amax);
            const Pow2Scale ps = make_pow2_scale(amax);
            if (lane == 0) { s_q_inv[r] = ps.inv; }
            const int sw = (r & 3) | ((r >> 1) & 4);
#pragma unroll
            for (int c = 0; c < D / 32; ++c) {
                const int d        = c * 32 + lane;
                const int dst_d    = ((d >> 6) << 6) | ((((d >> 3) & 7) ^ sw) << 3) | (d & 7);
                s_q[r * D + dst_d] = __float2half_rn(qv[c] * ps.scale);
            }
        }
    }
    __syncthreads();

    const int qp       = (lane >> 2) & 3;
    const int h        = lane >> 4;
    const int t        = lane & 3;
    const int a_row    = t + 4 * h;
    const int lane_row = (lane & 1) + 4 * h;
    const int base_r   = warp * RowsPerWarp + lane_row;

    const int qr0_row               = warp * RowsPerWarp + a_row;
    const std::uint32_t qr0_base    = qs_base + static_cast<std::uint32_t>(qr0_row * RowB);
    const std::uint32_t q_swiz_xor  = static_cast<std::uint32_t>((qr0_row & 3) | ((qr0_row >> 1) & 4)) * 16U;
    const std::uint32_t q1_swiz_xor = q_swiz_xor ^ 64U;
    const int k_local              = qp * 8 + a_row;
    const std::uint32_t k0_base    = ks_base + static_cast<std::uint32_t>(k_local * RowB);
    const std::uint32_t k_swiz_xor =
        static_cast<std::uint32_t>((k_local & 3) | ((k_local >> 1) & 4)) * 16U;

    const int v_sub               = (2 * qp + h) ^ (t & 1);
    const int v_flip              = (t & 2) ? 8 : 0;
    const std::uint32_t v_base_ev = ks_base + static_cast<std::uint32_t>((t * D + (v_sub + v_flip) * 4) * 2);
    const std::uint32_t v_base_od =
        ks_base + static_cast<std::uint32_t>((t * D + (v_sub + (8 - v_flip)) * 4) * 2);

    const std::int32_t* bpos = args.pos + q_start;
    const int p_first        = bpos[0];
    const int p_last         = bpos[valid - 1];
    const int win            = static_cast<int>(args.mod.sliding_window);
    const int k_begin =
        (win > 0 && p_first + 1 > win) ? ((p_first + 1 - win) & ~(args.split.key_tile - 1)) : 0;
    const int split_k0  = k_begin + tile_begin * args.split.key_tile;
    const int split_k1  = min(p_last + 1, k_begin + tile_end * args.split.key_tile);
    const int table_row = args.ragged_short ? args.ragged_short[b].tbl_row : args.tbl_rows[b];

    const float scale_l2 = args.mod.scale * kLog2E;
    float q_scale_a[MParts], q_scale_b[MParts];
    int tok_a[MParts], tok_b[MParts], qpos_a[MParts], qpos_b[MParts], qmin_a[MParts], qmin_b[MParts];
    bool live_a[MParts], live_b[MParts];
    int warp_max_pos = -1;
    int warp_min_pos = 0x7fffffff;
    int warp_max_min = 0;

#pragma unroll
    for (int m = 0; m < MParts; ++m) {
        const int ra  = base_r + m * 8;
        const int rb  = ra + 2;
        const int gra = row_base + ra;
        const int grb = row_base + rb;
        tok_a[m]      = gra < row_end ? (gra / GroupSize) : width;
        tok_b[m]      = grb < row_end ? (grb / GroupSize) : width;
        live_a[m]     = (gra < row_end) && (tok_a[m] < valid);
        live_b[m]     = (grb < row_end) && (tok_b[m] < valid);
        qpos_a[m]     = live_a[m] ? bpos[tok_a[m]] : -1;
        qpos_b[m]     = live_b[m] ? bpos[tok_b[m]] : -1;
        qmin_a[m]     = (win > 0 && qpos_a[m] + 1 > win) ? (qpos_a[m] + 1 - win) : 0;
        qmin_b[m]     = (win > 0 && qpos_b[m] + 1 > win) ? (qpos_b[m] + 1 - win) : 0;
        q_scale_a[m]  = scale_l2 * s_q_inv[ra];
        q_scale_b[m]  = scale_l2 * s_q_inv[rb];
        warp_max_pos  = max(warp_max_pos, max(qpos_a[m], qpos_b[m]));
        if (live_a[m]) {
            warp_min_pos = min(warp_min_pos, qpos_a[m]);
            warp_max_min = max(warp_max_min, qmin_a[m]);
        }
        if (live_b[m]) {
            warp_min_pos = min(warp_min_pos, qpos_b[m]);
            warp_max_min = max(warp_max_min, qmin_b[m]);
        }
    }
    warp_max_pos = warp_reduce_max_s32(warp_max_pos);
    warp_min_pos = common::warp_reduce_min_s32(warp_min_pos);
    warp_max_min = warp_reduce_max_s32(warp_max_min);

    float m_a[MParts], m_b[MParts], l_a[MParts], l_b[MParts];
    float acc[MParts][PvN][8];
#pragma unroll
    for (int m = 0; m < MParts; ++m) {
        m_a[m] = -CUDART_INF_F;
        m_b[m] = -CUDART_INF_F;
        l_a[m] = 0.0F;
        l_b[m] = 0.0F;
#pragma unroll
        for (int n = 0; n < PvN; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[m][n][i] = 0.0F; }
        }
    }

    float v_scale_cur  = 1.0F;
    float v_inv_cur    = 1.0F;
    bool v_scaled_init = false;

    for (int k0 = split_k0; k0 < split_k1; k0 += KeySub) {
        const int vcnt = min(KeySub, split_k1 - k0);
        // Resolve page pointers for this 32-token sub-tile (1 page when block_tokens >= 32,
        // or 2 pages when block_tokens == 16).
        const std::uint32_t lp0   = static_cast<std::uint32_t>(k0) >> args.paged.page_shift;
        const std::uint32_t lp1   = static_cast<std::uint32_t>(k0 + vcnt - 1) >> args.paged.page_shift;
        const std::uint64_t poff0 = resolve_logical_page_offset_any(args.paged, table_row, lp0);
        const std::uint64_t poff1 =
            (lp1 == lp0) ? poff0 : resolve_logical_page_offset_any(args.paged, table_row, lp1);
        if (poff0 == context::kInvalidByteOffset && poff1 == context::kInvalidByteOffset) {
            continue;
        }

        // Stage K sub-tile (32 rows)
        for (int kr = warp; kr < KeySub; kr += Warps) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0;
            if (kr < vcnt) {
                const int kp              = k0 + kr;
                const std::uint32_t lp    = static_cast<std::uint32_t>(kp) >> args.paged.page_shift;
                const std::uint64_t poff  = (lp == lp0) ? poff0 : poff1;
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = args.paged.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & args.paged.page_mask;
                }
            }
            stage_causal_k_row_warp<D, Codec>(p_ptr, args.paged, kv_head, tip, kr, lane,
                                              s_kv + kr * D, s_k_inv + kr);
        }
        __syncthreads();

        // S = Q * K^T via HMMA.884 row.col
        float s[MParts][8];
#pragma unroll
        for (int m = 0; m < MParts; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { s[m][i] = 0.0F; }
        }
#pragma unroll 4
        for (int chunk = 0; chunk < QkChunks; ++chunk) {
            const std::uint32_t blk   = static_cast<std::uint32_t>(chunk >> 3) * 128U;
            const std::uint32_t sub   = static_cast<std::uint32_t>(chunk & 7) * 16U;
            const std::uint32_t q_off  = blk + (sub ^ q_swiz_xor);
            const std::uint32_t q1_off = blk + (sub ^ q1_swiz_xor);
            const std::uint32_t k_off  = blk + (sub ^ k_swiz_xor);
            const uint4 q0             = lds128(qr0_base + q_off);
            const uint4 k0v            = lds128(k0_base + k_off);
            hmma_row_col(s[0], q0.x, q0.y, k0v.x, k0v.y);
            hmma_row_col(s[0], q0.z, q0.w, k0v.z, k0v.w);
            if constexpr (!SingleM) {
                const uint4 q1 = lds128(qr0_base + 8 * RowB + q1_off);
                hmma_row_col(s[1], q1.x, q1.y, k0v.x, k0v.y);
                hmma_row_col(s[1], q1.z, q1.w, k0v.z, k0v.w);
            }
        }

        const int col0           = qp * 8 + (lane & 2);
        const float k_inv_col[4] = {s_k_inv[col0], s_k_inv[col0 + 1], s_k_inv[col0 + 4],
                                    s_k_inv[col0 + 5]};
        __syncthreads();

        // Optional V tile dynamic range scan (skipped for Bf16F16, Nvfp4G16, K8V4!)
        float v_rescale_acc = 1.0F;
        if constexpr (NeedVScan) {
            float local_amax = 0.0F;
            for (int vr = warp; vr < vcnt; vr += Warps) {
                const int kp             = k0 + vr;
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> args.paged.page_shift;
                const std::uint64_t poff = (lp == lp0) ? poff0 : poff1;
                const std::uint8_t* p_ptr =
                    (poff != context::kInvalidByteOffset) ? (args.paged.arena_base + poff) : nullptr;
                const std::uint32_t tip = static_cast<std::uint32_t>(kp) & args.paged.page_mask;
                local_amax              = fmaxf(
                    local_amax,
                    measure_causal_v_row_amax_warp<D, Codec>(p_ptr, args.paged, kv_head, tip, lane));
            }
            local_amax = common::warp_max<32>(local_amax);
            if (lane == 0) { s_v_amax[warp] = local_amax; }
            __syncthreads();
            float tile_amax = s_v_amax[0];
#pragma unroll
            for (int w = 1; w < Warps; ++w) { tile_amax = fmaxf(tile_amax, s_v_amax[w]); }
            if (tile_amax > 0.0F) {
                const bool need_init =
                    (!v_scaled_init) && (tile_amax > 32768.0F || tile_amax < 1.0e-2F);
                const bool need_grow = (tile_amax * v_scale_cur > 32768.0F);
                v_scaled_init        = true;
                if (need_init || need_grow) {
                    const Pow2Scale vs = make_pow2_scale(tile_amax);
                    v_rescale_acc      = vs.scale * v_inv_cur;
                    v_scale_cur        = vs.scale;
                    v_inv_cur          = vs.inv;
                }
            }
        }

        // Stage V sub-tile (32 rows) into Volta V-swizzled FP16 SMEM
        for (int vr = warp; vr < KeySub; vr += Warps) {
            const std::uint8_t* p_ptr = nullptr;
            std::uint32_t tip         = 0;
            if (vr < vcnt) {
                const int kp             = k0 + vr;
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> args.paged.page_shift;
                const std::uint64_t poff = (lp == lp0) ? poff0 : poff1;
                if (poff != context::kInvalidByteOffset) {
                    p_ptr = args.paged.arena_base + poff;
                    tip   = static_cast<std::uint32_t>(kp) & args.paged.page_mask;
                }
            }
            stage_causal_v_row_warp<D, Codec>(p_ptr, args.paged, kv_head, tip, vr, lane,
                                              v_scale_cur,
                                              ks_base + static_cast<std::uint32_t>(vr * RowB));
        }

        // Softmax + register P pack
        unsigned p_reg[MParts][4];
        const bool all_in_bounds = (vcnt == KeySub) && (k0 >= warp_max_min) &&
                                   (k0 + KeySub - 1 <= warp_min_pos) &&
                                   (poff0 != context::kInvalidByteOffset) &&
                                   (poff1 != context::kInvalidByteOffset);

#pragma unroll
        for (int m = 0; m < MParts; ++m) {
            float bm_a = -CUDART_INF_F;
            float bm_b = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ci     = ((i & 4) >> 1) | (i & 1);
                const bool upper = (i & 2) != 0;
                const float sc   = (upper ? q_scale_b[m] : q_scale_a[m]) * k_inv_col[ci];
                if (all_in_bounds && (upper ? live_b[m] : live_a[m])) {
                    s[m][i] *= sc;
                } else {
                    const int kcol   = qp * 8 + (i & 4) + (lane & 2) + (i & 1);
                    const int kp     = k0 + kcol;
                    const bool qlive = upper ? live_b[m] : live_a[m];
                    const int qp_i   = upper ? qpos_b[m] : qpos_a[m];
                    const int qm_i   = upper ? qmin_b[m] : qmin_a[m];
                    const bool keep  = qlive && (kcol < vcnt) && (k_inv_col[ci] >= 0.0F) &&
                                       (kp >= qm_i) && (kp <= qp_i);
                    s[m][i]          = keep ? (s[m][i] * sc) : -CUDART_INF_F;
                }
                if (upper) {
                    bm_b = fmaxf(bm_b, s[m][i]);
                } else {
                    bm_a = fmaxf(bm_a, s[m][i]);
                }
            }
            bm_a = qp_row_max3(bm_a);
            bm_b = qp_row_max3(bm_b);

            const float nm_a    = fmaxf(m_a[m], bm_a);
            const float nm_b    = fmaxf(m_b[m], bm_b);
            const float alpha_a = isfinite(m_a[m]) ? common::exp2_approx(m_a[m] - nm_a) : 0.0F;
            const float alpha_b = isfinite(m_b[m]) ? common::exp2_approx(m_b[m] - nm_b) : 0.0F;
            float bl_a          = 0.0F;
            float bl_b          = 0.0F;

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int i      = g * 2;
                const bool upper = (g & 1) != 0;
                const float nm   = upper ? nm_b : nm_a;
                const float p0   = (isfinite(nm) && isfinite(s[m][i]))
                                       ? common::exp2_approx(s[m][i] - nm)
                                       : 0.0F;
                const float p1   = (isfinite(nm) && isfinite(s[m][i + 1]))
                                       ? common::exp2_approx(s[m][i + 1] - nm)
                                       : 0.0F;
                if (upper) {
                    bl_b += p0 + p1;
                } else {
                    bl_a += p0 + p1;
                }
                const __half2 h2 = __floats2half2_rn(p0, p1);
                p_reg[m][g]      = *reinterpret_cast<const unsigned*>(&h2);
            }
            bl_a = qp_row_sum3(bl_a);
            bl_b = qp_row_sum3(bl_b);

            l_a[m] = fmaf(l_a[m], alpha_a, bl_a);
            l_b[m] = fmaf(l_b[m], alpha_b, bl_b);
            m_a[m] = nm_a;
            m_b[m] = nm_b;

            const float acc_sa = alpha_a * v_rescale_acc;
            const float acc_sb = alpha_b * v_rescale_acc;
#pragma unroll
            for (int n = 0; n < PvN; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[m][n][i] *= (i & 2) ? acc_sb : acc_sa; }
            }
        }

        __syncthreads();

        // O += P * V via register-shuffled P and HMMA.884 row.row
#pragma unroll 2
        for (int step = 0; step < 8; ++step) {
            const int src_x  = (lane & 0x11) | ((step >> 1) << 2);
            const int src_y  = src_x | 2;
            const int lo_idx = (step & 1) ? 2 : 0;
            const int hi_idx = lo_idx + 1;

            const unsigned x0l = __shfl_sync(0xffffffffU, p_reg[0][lo_idx], src_x);
            const unsigned x0h = __shfl_sync(0xffffffffU, p_reg[0][hi_idx], src_x);
            const unsigned y0l = __shfl_sync(0xffffffffU, p_reg[0][lo_idx], src_y);
            const unsigned y0h = __shfl_sync(0xffffffffU, p_reg[0][hi_idx], src_y);
            const unsigned p0x = (lane & 2) ? x0h : x0l;
            const unsigned p0y = (lane & 2) ? y0h : y0l;

            unsigned p1x = 0U, p1y = 0U;
            if constexpr (!SingleM) {
                const unsigned x1l = __shfl_sync(0xffffffffU, p_reg[1][lo_idx], src_x);
                const unsigned x1h = __shfl_sync(0xffffffffU, p_reg[1][hi_idx], src_x);
                const unsigned y1l = __shfl_sync(0xffffffffU, p_reg[1][lo_idx], src_y);
                const unsigned y1h = __shfl_sync(0xffffffffU, p_reg[1][hi_idx], src_y);
                p1x                = (lane & 2) ? x1h : x1l;
                p1y                = (lane & 2) ? y1h : y1l;
            }

            const std::uint32_t row_off = static_cast<std::uint32_t>(4 * step * RowB);
            const std::uint32_t ve      = v_base_ev + row_off;
            const std::uint32_t vo      = v_base_od + row_off;

#pragma unroll
            for (int n2 = 0; n2 < PvN; n2 += 2) {
                const std::uint32_t off = static_cast<std::uint32_t>((n2 >> 1) * 128);
                const uint2 va          = lds64(ve + off);
                hmma_row_row(acc[0][n2], p0x, p0y, va.x, va.y);
                if constexpr (!SingleM) { hmma_row_row(acc[1][n2], p1x, p1y, va.x, va.y); }
                const uint2 vb = lds64(vo + off);
                hmma_row_row(acc[0][n2 + 1], p0x, p0y, vb.x, vb.y);
                if constexpr (!SingleM) { hmma_row_row(acc[1][n2 + 1], p1x, p1y, vb.x, vb.y); }
            }
        }
        __syncthreads();
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }

    // Epilogue
    if (num_splits == 1) {
        bool did_had_v = false;
        if constexpr (D == 256) {
            if (args.mod.hadamard_v) {
                did_had_v    = true;
                float* w_buf = reinterpret_cast<float*>(s_kv) + warp * 256;
#pragma unroll
                for (int m = 0; m < MParts; ++m) {
                    const float inv_a = l_a[m] > 0.0F ? (v_inv_cur / l_a[m]) : 0.0F;
                    const float inv_b = l_b[m] > 0.0F ? (v_inv_cur / l_b[m]) : 0.0F;
                    for (int r_sub = 0; r_sub < 8; ++r_sub) {
                        const int gr = row_base + warp * RowsPerWarp + m * 8 + r_sub;
                        if (gr >= row_end) { break; }
                        const int tok           = gr / GroupSize;
                        const int qh            = kv_head * GroupSize + (gr - tok * GroupSize);
                        const std::int64_t roff = static_cast<std::int64_t>(tok) * q_heads + qh;
                        __nv_bfloat16* dst      = out_ptr + roff * 256;
                        if (tok >= valid) {
                            common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
                            if (lse_ptr != nullptr && lane == 0) { lse_ptr[roff] = -CUDART_INF_F; }
                            continue;
                        }
                        const int target_half = (r_sub & 2) ? 1 : 0;
                        const bool my_row     = (lane_row == (r_sub & ~2));
                        if (my_row) {
                            const float inv = target_half ? inv_b : inv_a;
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                const int d0  = 32 * n + 8 * qp + (lane & 2);
                                const int i0  = target_half ? 2 : 0;
                                const int i4  = i0 + 4;
                                w_buf[d0]     = acc[m][n][i0] * inv;
                                w_buf[d0 + 1] = acc[m][n][i0 + 1] * inv;
                                w_buf[d0 + 4] = acc[m][n][i4] * inv;
                                w_buf[d0 + 5] = acc[m][n][i4 + 1] * inv;
                            }
                        }
                        __syncwarp();
                        float vals[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) { vals[j] = w_buf[lane * 8 + j]; }
                        __syncwarp();
                        hadamard_d256_warp_contiguous(vals, lane);
                        if (gate_base != nullptr) {
                            const uint4 grw =
                                common::load_vec<uint4>(gate_base + roff * 256 + lane * 8);
                            const float2 g0 = common::bf16x2_bits_to_float2(grw.x);
                            const float2 g1 = common::bf16x2_bits_to_float2(grw.y);
                            const float2 g2 = common::bf16x2_bits_to_float2(grw.z);
                            const float2 g3 = common::bf16x2_bits_to_float2(grw.w);
                            vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
                            vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
                            vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
                            vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
                        }
                        common::store_vec(dst + lane * 8,
                                          make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                     common::pack_bf16x2(vals[2], vals[3]),
                                                     common::pack_bf16x2(vals[4], vals[5]),
                                                     common::pack_bf16x2(vals[6], vals[7])));
                        if (lse_ptr != nullptr && my_row && (lane & 14) == 0) {
                            lse_ptr[roff] = target_half ? natural_lse_from_log2(m_b[m], l_b[m])
                                                        : natural_lse_from_log2(m_a[m], l_a[m]);
                        }
                    }
                }
            }
        }
        if (!did_had_v) {
#pragma unroll
            for (int m = 0; m < MParts; ++m) {
                const float inv_a = l_a[m] > 0.0F ? (v_inv_cur / l_a[m]) : 0.0F;
                const float inv_b = l_b[m] > 0.0F ? (v_inv_cur / l_b[m]) : 0.0F;
                const int gra     = row_base + base_r + m * 8;
                const int grb     = gra + 2;
#pragma unroll
                for (int n = 0; n < PvN; ++n) {
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const bool upper = (i & 2) != 0;
                        const int gr     = upper ? grb : gra;
                        if (gr >= row_end) { continue; }
                        const int tok           = upper ? tok_b[m] : tok_a[m];
                        const bool lv           = upper ? live_b[m] : live_a[m];
                        const int qh            = kv_head * GroupSize + (gr - tok * GroupSize);
                        const int d             = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                        const std::int64_t roff = static_cast<std::int64_t>(tok) * q_heads + qh;
                        __nv_bfloat16* dst      = out_ptr + roff * D + d;
                        if (!lv) {
                            common::store_vec(dst, 0U);
                        } else {
                            const float inv = upper ? inv_b : inv_a;
                            float v0        = acc[m][n][i] * inv;
                            float v1        = acc[m][n][i + 1] * inv;
                            if (gate_base != nullptr) {
                                const unsigned gw =
                                    *reinterpret_cast<const unsigned*>(gate_base + roff * D + d);
                                const float2 gf = common::bf16x2_bits_to_float2(gw);
                                v0 *= common::sigmoid(gf.x);
                                v1 *= common::sigmoid(gf.y);
                            }
                            common::store_vec(dst, common::pack_bf16x2(v0, v1));
                        }
                    }
                }
                if (lse_ptr != nullptr && (lane & 14) == 0) {
                    if (gra < row_end) {
                        const int qha = kv_head * GroupSize + (gra - tok_a[m] * GroupSize);
                        lse_ptr[static_cast<std::int64_t>(tok_a[m]) * q_heads + qha] =
                            live_a[m] ? natural_lse_from_log2(m_a[m], l_a[m]) : -CUDART_INF_F;
                    }
                    if (grb < row_end) {
                        const int qhb = kv_head * GroupSize + (grb - tok_b[m] * GroupSize);
                        lse_ptr[static_cast<std::int64_t>(tok_b[m]) * q_heads + qhb] =
                            live_b[m] ? natural_lse_from_log2(m_b[m], l_b[m]) : -CUDART_INF_F;
                    }
                }
            }
        }
    } else {
        const int slot = partial_base + local_split;
#pragma unroll
        for (int m = 0; m < MParts; ++m) {
            const int gra = row_base + base_r + m * 8;
            const int grb = gra + 2;
#pragma unroll
            for (int n = 0; n < PvN; ++n) {
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    const bool upper = (i & 2) != 0;
                    const int gr     = upper ? grb : gra;
                    const bool lv    = upper ? live_b[m] : live_a[m];
                    if (gr >= row_end || !lv) { continue; }
                    const int tok = upper ? tok_b[m] : tok_a[m];
                    const int qh  = kv_head * GroupSize + (gr - tok * GroupSize);
                    const int d   = 32 * n + 8 * qp + (i & 4) + (lane & 2);
                    const std::int64_t prow = causal_partial_row(slot, tok, qh, width, q_heads);
                    float* dst              = args.partials.acc + prow * D + d;
                    dst[0]                  = acc[m][n][i] * v_inv_cur;
                    dst[1]                  = acc[m][n][i + 1] * v_inv_cur;
                }
            }
            if ((lane & 14) == 0) {
                if (gra < row_end && live_a[m]) {
                    const int qha = kv_head * GroupSize + (gra - tok_a[m] * GroupSize);
                    const std::int64_t prow =
                        causal_partial_row(slot, tok_a[m], qha, width, q_heads);
                    args.partials.m[prow] = m_a[m];
                    args.partials.l[prow] = l_a[m];
                }
                if (grb < row_end && live_b[m]) {
                    const int qhb = kv_head * GroupSize + (grb - tok_b[m] * GroupSize);
                    const std::int64_t prow =
                        causal_partial_row(slot, tok_b[m], qhb, width, q_heads);
                    args.partials.m[prow] = m_b[m];
                    args.partials.l[prow] = l_b[m];
                }
            }
        }
    }
}

template <int D, int G, int Warps, bool SingleM, common::KvCodecKind Codec>
void launch_grouped_inst(const CausalBatchedLaunchArgs& args, int qtiles, int tok_tile,
                         cudaStream_t stream) {
    constexpr int kSmem = volta_grouped_smem_bytes<D, G, Warps, SingleM, Codec>();
    const int dyn_smem =
        common::prepare_shared<kSmem, causal_volta_grouped_kernel<D, G, Warps, SingleM, Codec>,
                               true, (kSmem > 48 * 1024)>(args.device_id);
    const dim3 grid(static_cast<unsigned>(args.split.pool_splits),
                    static_cast<unsigned>(args.geom.kv_heads * qtiles), 1U);
    causal_volta_grouped_kernel<D, G, Warps, SingleM, Codec>
        <<<grid, Warps * 32, dyn_smem, stream>>>(args, qtiles, tok_tile);
    CUDA_CHECK(cudaGetLastError());
}

template <int D, int G, common::KvCodecKind Codec>
void dispatch_grouped_warps(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    constexpr bool IsQuant =
        (Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16);
    int warps = 1, qtiles = 1, tok_tile = args.width;
    if constexpr (IsQuant) {
        const int tok_cap = std::min(8, std::max(1, 64 / G));
        tok_tile          = std::min(args.width, tok_cap);
        warps             = common::div_up(tok_tile * G, 16);
        qtiles            = common::div_up(args.width, tok_tile);
    } else {
        const int rows = args.width * G;
        warps          = rows <= 16 ? 1 : 4;
        qtiles         = common::div_up(rows, warps * 16);
    }
    if (warps == 1 && args.width * G <= 8) {
        launch_grouped_inst<D, G, 1, true, Codec>(args, qtiles, tok_tile, stream);
    } else if (warps == 1) {
        launch_grouped_inst<D, G, 1, false, Codec>(args, qtiles, tok_tile, stream);
    } else if (warps == 2) {
        launch_grouped_inst<D, G, 2, false, Codec>(args, qtiles, tok_tile, stream);
    } else if (warps == 3) {
        launch_grouped_inst<D, G, 3, false, Codec>(args, qtiles, tok_tile, stream);
    } else {
        launch_grouped_inst<D, G, 4, false, Codec>(args, qtiles, tok_tile, stream);
    }
}

template <int D, int G>
void dispatch_grouped_codec(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:
        dispatch_grouped_warps<D, G, common::KvCodecKind::Bf16F16>(args, stream);
        return;
    case common::KvCodecKind::Bf16Bf16:
        dispatch_grouped_warps<D, G, common::KvCodecKind::Bf16Bf16>(args, stream);
        return;
    case common::KvCodecKind::Fp8G128:
        dispatch_grouped_warps<D, G, common::KvCodecKind::Fp8G128>(args, stream);
        return;
    default:
        if constexpr (D == 256) {
            if (args.codec == common::KvCodecKind::Int8G64) {
                dispatch_grouped_warps<256, G, common::KvCodecKind::Int8G64>(args, stream);
                return;
            }
            if (args.codec == common::KvCodecKind::Nvfp4G16) {
                dispatch_grouped_warps<256, G, common::KvCodecKind::Nvfp4G16>(args, stream);
                return;
            }
            dispatch_grouped_warps<256, G, common::KvCodecKind::K8V4>(args, stream);
            return;
        }
        return;
    }
}

} // namespace

void launch_causal_volta_grouped(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.k_in != nullptr) { launch_causal_append_batched(args, stream); }
    const int D = args.geom.head_dim;
    const int G = args.geom.group_size();
    if (D == 256) {
        if (G == 4) dispatch_grouped_codec<256, 4>(args, stream);
        else if (G == 6) dispatch_grouped_codec<256, 6>(args, stream);
        else dispatch_grouped_codec<256, 8>(args, stream);
    } else {
        if (G == 1) dispatch_grouped_codec<128, 1>(args, stream);
        else if (G == 2) dispatch_grouped_codec<128, 2>(args, stream);
        else if (G == 4) dispatch_grouped_codec<128, 4>(args, stream);
        else dispatch_grouped_codec<128, 8>(args, stream);
    }
    if (args.split.uses_partials) {
        launch_causal_stateless_merge(args, /*log2_max=*/true, stream);
    }
}

} // namespace ninfer::ops::v100_attn
