#include "cuda_bridge.h"
#include "common/numeric/math.h"
#include "common/testing/linear/reference.h"
#include "common/testing/linear/weight_factory.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/attention/qsa.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/weight_preparer.h"
#include "../ops/common/test_support.h"

#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::common;
using namespace ninfer::ops::test_util;

namespace {

DeviceContext& v100_dev() {
    static DeviceContext ctx(0);
    return ctx;
}

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

std::uint8_t encode_fp8_e4m3(float v) { return detail::float_to_fp8_e4m3fn_rn(v); }

std::vector<std::int32_t> iota_rows(std::int32_t n) {
    std::vector<std::int32_t> r(static_cast<std::size_t>(n));
    std::iota(r.begin(), r.end(), 0);
    return r;
}

} // namespace

// Regression #1: Prepared VoltaQpn Q4_G64_FP16 shared expert (T=1 and T=9).
TEST_CASE("v100 regression: prepared Q4_G64_FP16 shared expert matches FP64 reference") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 2048;
    constexpr std::int32_t I = 512;

    auto gu = make_test_weight(dev, QType::Q4_G64_FP16, 2 * I, H, 0x1101ULL, 0.25F);
    auto dn = make_test_weight(dev, QType::Q4_G64_FP16, H, I, 0x1102ULL, 0.25F);
    prepare_test_weight(gu, exec, WeightUsage::LinearMatrix, 0U);
    prepare_test_weight(dn, exec, WeightUsage::LinearMatrix, 0U);
    dev.synchronize();
    REQUIRE(gu.weight.prepared.storage_tag != 0U);
    REQUIRE(dn.weight.prepared.storage_tag != 0U);

    RoutedMoeSpec mspec{};
    mspec.ffn.hidden         = H;
    mspec.ffn.intermediate   = I;
    mspec.ffn.gate_up_qtype  = QType::BF16;
    mspec.ffn.down_qtype     = QType::BF16;
    mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
    mspec.ffn.down_layout    = QuantLayout::Contiguous;
    mspec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};
    mspec.experts            = 1;
    mspec.top_k              = 1;

    SharedExpertSpec sspec{};
    sspec.kind               = SharedExpertKind::Unscaled;
    sspec.ffn.hidden         = H;
    sspec.ffn.intermediate   = I;
    sspec.ffn.gate_up_qtype  = QType::Q4_G64_FP16;
    sspec.ffn.down_qtype     = QType::Q4_G64_FP16;
    sspec.ffn.gate_up_layout = QuantLayout::RowSplit;
    sspec.ffn.down_layout    = QuantLayout::RowSplit;
    sspec.ffn.activation     = mspec.ffn.activation;

    SharedExpertTerm sterm{};
    sterm.kind            = SharedExpertKind::Unscaled;
    sterm.weights.gate_up = gu.weight;
    sterm.weights.down    = dn.weight;

    MoeExpertsView empty_experts{};
    ExpertRoutes empty_routes{};
    ExpertSubset empty_subset{};
    empty_subset.kind = ExpertSubsetKind::None;

    const auto gu_rows = iota_rows(I);
    const auto dn_rows = iota_rows(H);

    for (const std::int32_t T : {1, 9}) {
        CAPTURE(T);
        auto h_x = make_host_bf16(static_cast<std::size_t>(H) * T, 0x1110ULL + T);
        DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
        DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * T * 2U);
        h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);

        Tensor t_x(d_x.span(), DType::BF16, {H, T});
        Tensor t_out(d_out.span(), DType::BF16, {H, T});

        const std::size_t ws_bytes = routed_moe_workspace_capacity_bytes(
            mspec, sspec, ExpertSubsetKind::None, DType::BF16, MoeEpilogue::Write, T, T);
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
        WorkspaceArena ws(d_ws.span());

        routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm,
                   MoeEpilogue::Write, t_out, ws, exec);
        dev.synchronize();

        std::vector<std::uint16_t> h_out(static_cast<std::size_t>(H) * T);
        CUDA_CHECK(
            cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U, cudaMemcpyDeviceToHost));

        std::vector<double> ref_mid;
        reference_linear_swiglu_f64(gu.host_view, h_x.data(), T, nullptr, 0.0F, gu_rows, ref_mid);
        std::vector<std::uint16_t> mid_bf16(ref_mid.size());
        for (std::size_t i = 0; i < ref_mid.size(); ++i) {
            mid_bf16[i] = float_to_bf16_bits_rn(static_cast<float>(ref_mid[i]));
        }
        std::vector<double> ref_out;
        reference_linear_f64(dn.host_view, mid_bf16.data(), T, nullptr, nullptr, dn_rows, ref_out);

        const auto m = compare_bf16_vs_f64(h_out, ref_out);
        CHECK(m.rel_l2 < 0.03);
    }
}

// Regressions #2 & #3: Prepared FP8/Q8 SwiGLU with N=2080 (N%32==0, N%64!=0) across HMMA & cuBLAS.
TEST_CASE("v100 regression: prepared FP8 and Q8 SwiGLU with N%32==0 N%64!=0") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t N = 2080;
    constexpr std::int32_t K = 2048;
    const auto rows          = iota_rows(N / 2);

    for (const QType qt : {QType::FP8_E4M3FN_ROW_BF16, QType::Q8_G32_FP16}) {
        CAPTURE(static_cast<int>(qt));
        auto wb = make_test_weight(dev, qt, N, K, 0x2200ULL + static_cast<int>(qt), 0.25F);
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);

        for (const std::int32_t T : {2, 16, 17, 32, 33}) {
            CAPTURE(T);
            auto h_x = make_host_bf16(static_cast<std::size_t>(K) * T, 0x2220ULL + T);
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(N / 2) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);

            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {N / 2, T});

            const std::size_t ws_bytes = linear_swiglu_workspace_capacity_bytes(
                qt, wb.weight.layout, N, K, ActivationPolicy::A16Only, T, T, false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
            WorkspaceArena ws(d_ws.span());

            linear_swiglu(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, nullptr,
                          0.0F);
            dev.synchronize();

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(N / 2) * T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U,
                                  cudaMemcpyDeviceToHost));

            std::vector<double> ref;
            reference_linear_swiglu_f64(wb.host_view, h_x.data(), T, nullptr, 0.0F, rows, ref);
            const auto m = compare_bf16_vs_f64(h_out, ref);
            CHECK(m.rel_l2 < 0.02);
        }
    }
}

// Regression #4: GroupLimitedTopK with num_groups > 32 (E=128, num_groups=64, top_k_groups=1, top_k=2).
TEST_CASE("v100 regression: GroupLimitedTopK enforces group eligibility for num_groups > 32") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 64;
    constexpr std::int32_t E = 128;
    constexpr std::int32_t K = 2;
    constexpr std::int32_t T = 2;

    std::vector<std::uint16_t> h_x(static_cast<std::size_t>(H) * T, 0U);
    for (int t = 0; t < T; ++t) {
        h_x[static_cast<std::size_t>(t) * H] = float_to_bf16_bits_rn(1.0F);
    }

    std::vector<std::uint16_t> h_ctrl(static_cast<std::size_t>(E) * H, 0U);
    std::vector<float> h_bias(E, 0.0F);
    // Group 0 (e=0,1): sigmoid(0)+bias = [0.90, 0.80] -> sum 1.70 (wins group selection)
    // Group 1 (e=2,3): sigmoid(0)+bias = [0.95, 0.10] -> sum 1.05 (higher single expert 0.95)
    h_bias[0] = 0.40F;
    h_bias[1] = 0.30F;
    h_bias[2] = 0.45F;
    h_bias[3] = -0.40F;
    for (int e = 4; e < E; ++e) { h_bias[e] = -0.25F; }

    DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
    DeviceBuffer d_ctrl(dev.device_id(), h_ctrl.size() * 2U);
    DeviceBuffer d_bias(dev.device_id(), h_bias.size() * 4U);
    DeviceBuffer d_ids(dev.device_id(), static_cast<std::size_t>(K) * T * 4U);
    DeviceBuffer d_wts(dev.device_id(), static_cast<std::size_t>(K) * T * 4U);
    h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);
    h2d_sync(d_ctrl.data(), h_ctrl.data(), h_ctrl.size() * 2U);
    h2d_sync(d_bias.data(), h_bias.data(), h_bias.size() * 4U);

    MoeRoutingSpec spec{};
    spec.kind         = MoeRoutingKind::GroupLimitedTopK;
    spec.hidden       = H;
    spec.experts      = E;
    spec.top_k        = K;
    spec.num_groups   = 64;
    spec.top_k_groups = 1;
    spec.renormalize  = true;

    Weight ctrl_w{};
    ctrl_w.qtype         = QType::BF16;
    ctrl_w.layout        = QuantLayout::Contiguous;
    ctrl_w.n             = E;
    ctrl_w.k             = H;
    ctrl_w.memory_kind   = MemoryKind::Device;
    ctrl_w.device_id     = dev.device_id();
    ctrl_w.qdata         = d_ctrl.data();
    ctrl_w.payload       = d_ctrl.data();
    ctrl_w.payload_bytes = d_ctrl.size();

    MoeRoutingInputs inputs{};
    inputs.control         = ctrl_w;
    inputs.correction_bias = Tensor(d_bias.span(), DType::FP32, {E});

    ExpertRoutes routes{};
    routes.ids          = Tensor(d_ids.span(), DType::I32, {K, T});
    routes.coefficients = Tensor(d_wts.span(), DType::FP32, {K, T});

    const std::size_t ws_bytes = route_tokens_workspace_capacity_bytes(spec, 1, T);
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
    WorkspaceArena ws(d_ws.span());

    Tensor t_x(d_x.span(), DType::BF16, {H, T});
    route_tokens(t_x, spec, inputs, routes, nullptr, ws, exec);
    dev.synchronize();

    std::vector<std::int32_t> h_ids(static_cast<std::size_t>(K) * T);
    CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids.data(), h_ids.size() * 4U, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        CHECK(h_ids[t * K + 0] == 0);
        CHECK(h_ids[t * K + 1] == 1);
    }
}

// Regression #5: Q8_G32_FP16 HMMA handles large FP16 scales (scale=1024, code=64 -> 65536 > FP16 max).
TEST_CASE("v100 regression: Q8_G32_FP16 HMMA avoids FP16 scale*code overflow") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t N = 2048;
    // Exercise ordinary HMMA (K=2048), thin-M HMMA (T=17,32), AND Split-K HMMA (K=4096, T=2)
    // with varying per-row large scales (512.0 and 1024.0) to verify shuffle lane mapping.
    for (const std::int32_t K : {2048, 4096}) {
        CAPTURE(K);
        auto wb = make_test_weight(dev, QType::Q8_G32_FP16, N, K, 0x5501ULL + K, 0.25F);
        const std::uint64_t shape[]{static_cast<std::uint64_t>(N), static_cast<std::uint64_t>(K)};
        const auto geom = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, shape);
        std::fill(wb.host_bytes.begin(), wb.host_bytes.end(), std::uint8_t{0});
        const std::size_t groups   = geom.padded_columns / 32U;
        auto* codes                = reinterpret_cast<std::int8_t*>(wb.host_bytes.data());
        auto* scales               = reinterpret_cast<std::uint16_t*>(wb.host_bytes.data() + geom.scale_offset);
        const std::uint16_t sc1024 = detail::float_to_fp16_bits_rn(1024.0F);
        const std::uint16_t sc512  = detail::float_to_fp16_bits_rn(512.0F);
        for (int r = 0; r < N; ++r) {
            codes[static_cast<std::size_t>(r) * geom.padded_columns + 0] = 64;
            scales[static_cast<std::size_t>(r) * groups + 0]             = (r & 1) ? sc512 : sc1024;
        }
        h2d_sync(wb.dev_buf.data(), wb.host_bytes.data(), wb.host_bytes.size());
        prepare_test_weight(wb, exec, WeightUsage::LinearMatrix, 0U);
        dev.synchronize();
        REQUIRE(wb.weight.prepared.storage_tag != 0U);

        for (const std::int32_t T : {2, 17, 32}) {
            CAPTURE(T);
            std::vector<std::uint16_t> h_x(static_cast<std::size_t>(K) * T, 0U);
            for (int t = 0; t < T; ++t) {
                h_x[static_cast<std::size_t>(t) * K + 0] = float_to_bf16_bits_rn(1.0F);
            }
            DeviceBuffer d_x(dev.device_id(), h_x.size() * 2U);
            DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(N) * T * 2U);
            h2d_sync(d_x.data(), h_x.data(), h_x.size() * 2U);

            Tensor t_x(d_x.span(), DType::BF16, {K, T});
            Tensor t_out(d_out.span(), DType::BF16, {N, T});
            const std::size_t ws_bytes = linear_workspace_capacity_bytes(
                QType::Q8_G32_FP16, wb.weight.layout, N, K, ActivationPolicy::A16Only, T, T, false,
                false);
            DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 4U << 20));
            WorkspaceArena ws(d_ws.span());

            linear(t_x, wb.weight, t_out, ActivationPolicy::A16Only, ws, exec, {});
            dev.synchronize();

            std::vector<std::uint16_t> h_out(static_cast<std::size_t>(N) * T);
            CUDA_CHECK(
                cudaMemcpy(h_out.data(), d_out.data(), h_out.size() * 2U, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < N; ++r) {
                    const float v   = bf16_bits_to_float(h_out[static_cast<std::size_t>(t) * N + r]);
                    const float exp = (r & 1) ? 32768.0F : 65536.0F;
                    REQUIRE(std::isfinite(v));
                    REQUIRE(std::fabs(v - exp) <= 512.0F);
                }
            }
        }
    }
}

// Regression #6: Indexer produces valid distinct block IDs when scores are NaN (C=33, top_k=32).
TEST_CASE("v100 regression: sparse_block_indexer handles NaN scores without uninitialized slots") {
    auto& dev       = v100_dev();
    const auto exec = dev.compute_view();

    SparseBlockIndexerGeometry geom{};
    geom.head_dim      = 128;
    geom.index_heads   = 4;
    geom.block_tokens  = 4;
    geom.top_k         = 32;
    geom.weighted      = true;
    geom.hadamard_keys = false;

    constexpr std::uint32_t max_pages = 4;
    constexpr std::uint32_t bpp       = 16;
    const std::size_t page_bytes      = align256(static_cast<std::size_t>(bpp) * 128U * 2U);
    DeviceBuffer arena(dev.device_id(), max_pages * page_bytes);
    std::vector<std::uint16_t> h_keys(max_pages * page_bytes / 2U, 0x7F80U);
    h2d_sync(arena.data(), h_keys.data(), arena.size());

    std::vector<std::int32_t> h_pt(max_pages);
    for (std::uint32_t p = 0; p < max_pages; ++p) {
        h_pt[p] = static_cast<std::int32_t>((static_cast<std::uint64_t>(p) * page_bytes) >> 8);
    }
    DeviceBuffer pt_buf(dev.device_id(), h_pt.size() * 4U);
    h2d_sync(pt_buf.data(), h_pt.data(), pt_buf.size());

    PagedKvTrackView track{};
    track.arena_base        = arena.span();
    track.page_table        = Tensor(pt_buf.span(), DType::I32, {static_cast<int>(max_pages), 1});
    track.block_tokens      = 64;
    track.max_pages_per_seq = max_pages;
    track.residency         = context::TrackResidency::DeviceResident;
    track.num_planes        = 1;
    track.planes[0]         = PagedPlaneView{0, 0, DType::BF16, context::KvQuantFormat::None, 128,
                                             1, 1, 1};

    std::vector<std::uint16_t> h_q(128U * 4U, float_to_bf16_bits_rn(1.0F));
    std::vector<float> h_w(4U, 0.0F);
    std::int32_t h_pos = 33 * 4 - 1;
    std::int32_t h_row = 0;

    DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
    DeviceBuffer d_w(dev.device_id(), h_w.size() * 4U);
    DeviceBuffer d_pos(dev.device_id(), 4U);
    DeviceBuffer d_row(dev.device_id(), 4U);
    DeviceBuffer d_ids(dev.device_id(), 32U * 4U);
    DeviceBuffer d_cnt(dev.device_id(), 4U);
    h2d_sync(d_q.data(), h_q.data(), d_q.size());
    h2d_sync(d_w.data(), h_w.data(), d_w.size());
    h2d_sync(d_pos.data(), &h_pos, 4U);
    h2d_sync(d_row.data(), &h_row, 4U);

    Tensor t_q(d_q.span(), DType::BF16, {128, 4, 1, 1});
    Tensor t_w(d_w.span(), DType::FP32, {4, 1, 1});
    Tensor t_pos(d_pos.span(), DType::I32, {1, 1});
    Tensor t_row(d_row.span(), DType::I32, {1});

    SparseBlockSelection sel{};
    sel.block_ids    = Tensor(d_ids.span(), DType::I32, {32, 1, 1});
    sel.block_counts = Tensor(d_cnt.span(), DType::I32, {1, 1});

    const std::size_t ws_bytes = sparse_block_indexer_workspace_capacity_bytes(geom, 1, 1, 1);
    DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
    WorkspaceArena ws(d_ws.span());

    sparse_block_indexer(t_q, t_w, track, 0U, t_pos, Tensor{}, t_row, geom, ws, sel, exec);
    dev.synchronize();

    std::int32_t cnt = 0;
    std::vector<std::int32_t> ids(32);
    CUDA_CHECK(cudaMemcpy(&cnt, d_cnt.data(), 4U, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ids.data(), d_ids.data(), ids.size() * 4U, cudaMemcpyDeviceToHost));
    CHECK(cnt == 32);
    std::set<std::int32_t> uniq;
    for (int i = 0; i < cnt; ++i) {
        CHECK(ids[i] >= 0);
        CHECK(ids[i] < 33);
        uniq.insert(ids[i]);
    }
    CHECK(uniq.size() == 32U);
}

// Regression #8: Unsupported shared-expert QType throws std::invalid_argument instead of returning 0.
TEST_CASE("v100 regression: unsupported shared-expert QType throws invalid_argument") {
    auto& dev                = v100_dev();
    const auto exec          = dev.compute_view();
    constexpr std::int32_t H = 256;
    constexpr std::int32_t I = 128;

    auto gu = make_test_weight(dev, QType::INT4_ROW_FP32, 2 * I, H, 0x8801ULL, 0.25F);
    auto dn = make_test_weight(dev, QType::INT4_ROW_FP32, H, I, 0x8802ULL, 0.25F);

    RoutedMoeSpec mspec{};
    mspec.ffn.hidden         = H;
    mspec.ffn.intermediate   = I;
    mspec.ffn.gate_up_qtype  = QType::BF16;
    mspec.ffn.down_qtype     = QType::BF16;
    mspec.ffn.gate_up_layout = QuantLayout::Contiguous;
    mspec.ffn.down_layout    = QuantLayout::Contiguous;
    mspec.ffn.activation     = {MoeActivationKind::SwiGlu, 0.0F, 0.0F, 0.0F};
    mspec.experts            = 1;
    mspec.top_k              = 1;

    SharedExpertTerm sterm{};
    sterm.kind            = SharedExpertKind::Unscaled;
    sterm.weights.gate_up = gu.weight;
    sterm.weights.down    = dn.weight;

    MoeExpertsView empty_experts{};
    ExpertRoutes empty_routes{};
    ExpertSubset empty_subset{};
    empty_subset.kind = ExpertSubsetKind::None;

    DeviceBuffer d_x(dev.device_id(), static_cast<std::size_t>(H) * 2U);
    DeviceBuffer d_out(dev.device_id(), static_cast<std::size_t>(H) * 2U);
    DeviceBuffer d_ws(dev.device_id(), 1U << 20);
    Tensor t_x(d_x.span(), DType::BF16, {H, 1});
    Tensor t_out(d_out.span(), DType::BF16, {H, 1});
    WorkspaceArena ws(d_ws.span());

    CHECK_THROWS_AS(routed_moe(t_x, mspec, empty_experts, empty_routes, empty_subset, sterm,
                               MoeEpilogue::Write, t_out, ws, exec),
                    std::invalid_argument);
}

// Regression #9: QSA Fp8G128 K with UE8M0 exponent gap > 32 preserves second group's logit contribution.
TEST_CASE("v100 regression: QSA Fp8G128 K preserves second group across >32 UE8M0 scale gap") {
    auto& dev       = v100_dev();
    const auto exec = dev.compute_view();

    AttentionHeadGeometry geom{};
    geom.query_heads = 4;
    geom.kv_heads    = 1;
    geom.head_dim    = 256;

    AttentionKvFormat fmt{};
    fmt.k_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fmt.v_quant             = context::KvQuantFormat::Fp8Group128Ue8m0;
    fmt.v_unquantized_dtype = DType::FP16;
    fmt.block_tokens        = 64;

    const std::size_t rows_p = 64U;
    const std::size_t k_b    = align256(rows_p * 256U);
    const std::size_t v_b    = align256(rows_p * 256U);
    const std::size_t ks_b   = align256(rows_p * 2U);
    const std::size_t vs_b   = align256(rows_p * 2U);
    const std::size_t pbytes = k_b + v_b + ks_b + vs_b;

    auto run_with_sc0 = [&](std::uint8_t sc0_val, std::int32_t T) -> std::vector<float> {
        std::vector<std::uint8_t> h_page(pbytes, 0U);
        // Token 0 K: code[0..127]=0 with scale sc0_val, code[128]=256.0 with sc1=119 -> K[128]=1.0
        h_page[0 * 256U + 128U] = encode_fp8_e4m3(256.0F);
        h_page[k_b + v_b + 0]   = sc0_val;
        h_page[k_b + v_b + 1]   = 119U;
        // Token 1 K: all 0
        h_page[k_b + v_b + 2] = 127U;
        h_page[k_b + v_b + 3] = 127U;
        // Token 0 V = +1.0, Token 1 V = -1.0
        const std::uint8_t fp8_p1 = encode_fp8_e4m3(1.0F);
        const std::uint8_t fp8_m1 = encode_fp8_e4m3(-1.0F);
        for (int d = 0; d < 256; ++d) {
            h_page[k_b + 0 * 256U + d] = fp8_p1;
            h_page[k_b + 1 * 256U + d] = fp8_m1;
        }
        h_page[k_b + v_b + ks_b + 0] = 127U;
        h_page[k_b + v_b + ks_b + 1] = 127U;
        h_page[k_b + v_b + ks_b + 2] = 127U;
        h_page[k_b + v_b + ks_b + 3] = 127U;

        DeviceBuffer arena(dev.device_id(), pbytes);
        h2d_sync(arena.data(), h_page.data(), pbytes);
        std::int32_t pt0 = 0;
        DeviceBuffer pt_buf(dev.device_id(), 4U);
        h2d_sync(pt_buf.data(), &pt0, 4U);

        PagedKvTrackView main_track{};
        main_track.arena_base        = arena.span();
        main_track.page_table        = Tensor(pt_buf.span(), DType::I32, {1, 1});
        main_track.block_tokens      = 64;
        main_track.max_pages_per_seq = 1;
        main_track.residency         = context::TrackResidency::DeviceResident;
        main_track.num_planes        = 4;
        main_track.planes[0] = PagedPlaneView{0, 0, DType::FP8_E4M3FN, fmt.k_quant, 256, 1, 1, 1};
        main_track.planes[1] = PagedPlaneView{k_b, 0, DType::FP8_E4M3FN, fmt.v_quant, 256, 1, 1, 1};
        main_track.planes[2] =
            PagedPlaneView{k_b + v_b, 0, DType::U8, fmt.k_quant, 2, 1, 1, 1};
        main_track.planes[3] =
            PagedPlaneView{k_b + v_b + ks_b, 0, DType::U8, fmt.v_quant, 2, 1, 1, 1};

        std::vector<std::uint16_t> h_q(static_cast<std::size_t>(T) * 4U * 256U, 0U);
        for (int q = 0; q < T; ++q) {
            for (int h = 0; h < 4; ++h) {
                h_q[(static_cast<std::size_t>(q) * 4U + h) * 256U + 128U] =
                    float_to_bf16_bits_rn(256.0F);
            }
        }
        std::vector<std::uint16_t> h_gate(h_q.size(), 0U);
        std::vector<std::int32_t> h_pos(T, 1);
        std::vector<std::int32_t> h_bcounts(T, 0);
        std::vector<std::int32_t> h_bids(static_cast<std::size_t>(T) * 512U, 0);
        std::int32_t h_row = 0;

        DeviceBuffer d_q(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_gate(dev.device_id(), h_gate.size() * 2U);
        DeviceBuffer d_out(dev.device_id(), h_q.size() * 2U);
        DeviceBuffer d_pos(dev.device_id(), h_pos.size() * 4U);
        DeviceBuffer d_row(dev.device_id(), 4U);
        DeviceBuffer d_bc(dev.device_id(), h_bcounts.size() * 4U);
        DeviceBuffer d_bi(dev.device_id(), h_bids.size() * 4U);
        h2d_sync(d_q.data(), h_q.data(), d_q.size());
        h2d_sync(d_gate.data(), h_gate.data(), d_gate.size());
        h2d_sync(d_pos.data(), h_pos.data(), d_pos.size());
        h2d_sync(d_row.data(), &h_row, 4U);
        h2d_sync(d_bc.data(), h_bcounts.data(), d_bc.size());
        h2d_sync(d_bi.data(), h_bids.data(), d_bi.size());

        Tensor t_q(d_q.span(), DType::BF16, {256, 4, T, 1});
        Tensor t_gate(d_gate.span(), DType::BF16, {256, 4, T, 1});
        Tensor t_out(d_out.span(), DType::BF16, {256, 4, T, 1});
        Tensor t_pos(d_pos.span(), DType::I32, {T, 1});
        Tensor t_row(d_row.span(), DType::I32, {1});

        SparseBlockSelection sel{};
        sel.block_ids    = Tensor(d_bi.span(), DType::I32, {512, T, 1});
        sel.block_counts = Tensor(d_bc.span(), DType::I32, {T, 1});

        const std::size_t ws_bytes = qsa_sparse_gqa_workspace_capacity_bytes(geom, fmt, 1, T, T);
        DeviceBuffer d_ws(dev.device_id(), std::max<std::size_t>(ws_bytes, 256U));
        WorkspaceArena ws(d_ws.span());

        qsa_sparse_gqa(t_q, t_gate, main_track, 0U, t_pos, Tensor{}, t_row, sel, geom, ws, t_out,
                       exec);
        dev.synchronize();

        std::vector<std::uint16_t> h_out(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data(), d_out.size(), cudaMemcpyDeviceToHost));
        std::vector<float> res(h_out.size());
        for (std::size_t i = 0; i < h_out.size(); ++i) { res[i] = bf16_bits_to_float(h_out[i]); }
        return res;
    };

    // Test decode (T=1,16) AND union prefill (T=128 -> 16 tiles * 1 kv_head >= 16):
    // gap=33 (sc0=152, sc1=119) MUST match gap=0 (sc0=119, sc1=119)!
    for (const std::int32_t T : {1, 16, 128}) {
        CAPTURE(T);
        const auto ref_gap0  = run_with_sc0(119U, T);
        const auto got_gap33 = run_with_sc0(152U, T);
        CHECK(std::fabs(ref_gap0[0]) > 0.15F);
        REQUIRE(ref_gap0.size() == got_gap33.size());
        for (std::size_t i = 0; i < ref_gap0.size(); ++i) {
            CHECK(std::isfinite(got_gap33[i]));
            CHECK(std::fabs(got_gap33[i] - ref_gap0[i]) < 0.02F);
        }
    }
}
