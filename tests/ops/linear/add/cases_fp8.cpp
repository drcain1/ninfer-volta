#include "ops/linear/add/runner.h"
#include "ops/linear_common.h"
#include "core/platform.h"
#if NINFER_TARGET_V100
#include "cuda_fixture.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/volta_fused.h"
#include "ops/quantized_weight.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear_add;

struct Profile {
    std::int32_t n;
    std::int32_t k;
    std::int32_t boundary;
    std::uint32_t seed;
};

void add_profile(Suite& suite, const Profile& profile) {
    constexpr std::array a16_graph_tokens{4, 128};
    constexpr std::array a8_graph_tokens{128, 193, 257, 512, 513, 1025};
    std::vector<Invocation> invocations;
    const auto add = [&](std::int32_t tokens, ops::LinearPolicy policy) {
        const auto graphs = policy == ops::LinearPolicy::A16Only
                                ? std::span<const int>(a16_graph_tokens)
                                : std::span<const int>(a8_graph_tokens);
        const bool replay = std::find(graphs.begin(), graphs.end(), tokens) != graphs.end();
        invocations.push_back(Invocation{
            .tokens = tokens,
            .policy = policy,
            .graph  = replay ? GraphReplay::OriginalNegative : GraphReplay::None,
        });
    };
    for (const int tokens : {1, 2, 26}) { add(tokens, ops::LinearPolicy::A16Only); }
    for (const int tokens :
         {profile.boundary - 1, profile.boundary, 48, 65, 1024, 8, 16, 32, 64, 96, 128, 129}) {
        add(tokens, ops::LinearPolicy::AllowA8);
    }
    for (const int tokens : {17, 18, 191, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512, 513,
                             767, 768, 769, 1023, 1025}) {
        add(tokens, ops::LinearPolicy::AllowA8);
    }
    for (int tokens = 2; tokens <= 24; ++tokens) { add(tokens, ops::LinearPolicy::A16Only); }
    for (const int tokens : {31, 32, 33, 63, 64, 65, 127, 128, 129, 1024}) {
        add(tokens, ops::LinearPolicy::A16Only);
    }
    add_cases(suite, QType::FP8_E4M3FN_ROW_BF16,
              InvocationCase{
                  .n           = profile.n,
                  .k           = profile.k,
                  .seed        = profile.seed,
                  .invocations = invocations,
                  .fixture     = FixturePattern::Hashed,
                  .rows        = Samples::Uniform32,
                  .columns     = Samples::Uniform32,
              });

    auto test =
        test::linear_suite::make_case("fp8", profile.n, profile.k, 0, ops::LinearPolicy::A16Only,
                                      test::linear_suite::Execution::Eager, "workspace-intervals");
    test.policies = 7;
    suite.add(std::move(test), [profile] {
        int failures = 0;
        for (auto policy :
             {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA4}) {
            for (auto [first, last] :
                 {std::pair{1, 48}, std::pair{1, 1024}, std::pair{1000, 1048}}) {
                const auto capacity = ops::linear_add_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, profile.n, profile.k, policy, first, last);
                for (int t = first; t <= last; ++t) {
                    if (ops::linear_add_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16,
                                                                 profile.n, profile.k, policy, t,
                                                                 t) > capacity)
                        ++failures;
                }
            }
        }
        return failures;
    });
}

} // namespace

void ninfer::test::linear_add::add_fp8_cases(Suite& suite) {
#if NINFER_TARGET_V100
    suite.add(
        test::linear_suite::make_case("fp8", 5120, 6144, 17, ops::LinearPolicy::A16Only,
                                      test::linear_suite::Execution::Eager,
                                      "volta-residual-cancellation"),
        [] {
            // Turn 3 P1 #3 Linear Add Counterexample: packed 5120x6144 at T={4, 17, 33},
            // x[0]=1 w[0]=448, x[4*j]=2^-18 w[4*j]=3.75 (j=1..32), row_scale=2048,
            // residual=-917504 -> exact output = 32 * 3.75 * 2^-18 * 2048 = 0.9375 (not 0.0).
            constexpr int N = 5120;
            constexpr int K = 6144;
            auto packed     = ninfer::test::quantized_weight::make_patterned_weight(
                QType::FP8_E4M3FN_ROW_BF16, N, K, 9421U);
            std::fill(packed.payload.begin(), packed.payload.begin() + std::size_t(N) * K,
                      std::uint8_t(0));
            for (int r = 0; r < N; ++r) {
                packed.payload[std::size_t(r) * K + 0] = 0x7eu; // 448.0
                for (int j = 1; j <= 32; ++j)
                    packed.payload[std::size_t(r) * K + 4 * j] = 0x47u; // 3.75
                ninfer::test::quantized_weight::detail::store_u16_le(
                    packed.payload, packed.scale_plane_offset + 2 * r,
                    ninfer::test::f32_to_bf16(2048.0F));
            }
            auto& env       = ninfer::test::cuda_environment();
            const auto exec = env.context.execution_view();
            DeviceBuffer dw(env.context.device(), packed.payload.size());
            dw.copy_from_host(packed.payload.data(), packed.payload.size());
            Weight w = packed.device_weight(dw.span());
            ops::volta_prepack_fp8_qpn(w, exec);
            ninfer::test::cuda_synchronize(exec.stream());

            int failures       = 0;
            const float tiny18 = std::ldexp(1.0F, -18);
            const auto res_bf  = ninfer::test::f32_to_bf16(-917504.0F);
            for (int T : {4, 17, 33, 128, 129}) {
                std::vector<std::uint16_t> hx(std::size_t(T) * K, ninfer::test::f32_to_bf16(0.0F));
                for (int t = 0; t < T; ++t) {
                    hx[std::size_t(t) * K + 0] = ninfer::test::f32_to_bf16(1.0F);
                    for (int j = 1; j <= 32; ++j)
                        hx[std::size_t(t) * K + 4 * j] = ninfer::test::f32_to_bf16(tiny18);
                }
                std::vector<std::uint16_t> hres(std::size_t(T) * N, res_bf);
                const std::size_t ws = ops::linear_add_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, N, K, ops::LinearPolicy::A16Only, T, T);
                DeviceBuffer dx(env.context.device(), hx.size() * 2);
                DeviceBuffer dout(env.context.device(), hres.size() * 2);
                DeviceBuffer dws(env.context.device(), std::max<std::size_t>(256, ws));
                dx.copy_from_host(hx.data(), dx.size());
                Tensor tx(dx.span(), DType::BF16, {K, T});
                Tensor tout(dout.span(), DType::BF16, {N, T});
                const int modes = (T >= 128) ? 2 : 1;
                for (int mode = 0; mode < modes; ++mode) {
                    const bool captured = (mode == 1);
                    dout.copy_from_host(hres.data(), dout.size());
                    MemoryArena arena(dws.span());
                    if (!captured) {
                        ops::linear_add(tx, w, tout, ops::LinearPolicy::A16Only, arena, exec);
                    } else {
                        cudaGraph_t graph        = nullptr;
                        cudaGraphExec_t graph_ex = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                          cudaStreamCaptureModeThreadLocal));
                        ops::linear_add(tx, w, tout, ops::LinearPolicy::A16Only, arena, exec);
                        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                        CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                        CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                        ninfer::test::cuda_synchronize(exec.stream());
                        CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                        CUDA_CHECK(cudaGraphDestroy(graph));
                    }
                    ninfer::test::cuda_synchronize(exec.stream());

                    std::vector<std::uint16_t> got(std::size_t(T) * N);
                    CUDA_CHECK(
                        cudaMemcpy(got.data(), dout.data(), dout.size(), cudaMemcpyDeviceToHost));
                    for (int idx = 0; idx < T * N; ++idx) {
                        const float gv = ninfer::test::bf16_to_f32(got[idx]);
                        if (!std::isfinite(gv) || std::fabs(gv - 0.9375F) > 0.01F) {
                            std::cerr << "volta linear_add residual-cancellation T=" << T
                                      << " captured=" << captured << " idx=" << idx << " got=" << gv
                                      << " expected=0.9375\n";
                            ++failures;
                            break;
                        }
                    }
                }
            }

            // Turn 18 P1 #1 Counterexample A: HMMA.884 128-element inner alignment truncation
            // (x[0]=1 w[0]=1, x[1..127]=255*2^-22 w[1..127]=2^-9, x[128]=3/32 w[128]=1/32,
            // row_scale=2048, residual=-2048 -> exact 6.03088474 / BF16 6.03125, NOT 6.0).
            {
                auto apacked = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, N, K, 9423U);
                std::fill(apacked.payload.begin(), apacked.payload.begin() + std::size_t(N) * K,
                          std::uint8_t(0));
                for (int r = 0; r < N; ++r) {
                    apacked.payload[std::size_t(r) * K + 0] = 0x38u; // 1.0
                    for (int j = 1; j <= 127; ++j)
                        apacked.payload[std::size_t(r) * K + j] = 0x01u; // 2^-9 (E4M3 subnormal)
                    apacked.payload[std::size_t(r) * K + 128] = 0x10u;   // 1/32
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        apacked.payload, apacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(2048.0F));
                }
                DeviceBuffer adw(env.context.device(), apacked.payload.size());
                adw.copy_from_host(apacked.payload.data(), apacked.payload.size());
                Weight aw = apacked.device_weight(adw.span());
                ops::volta_prepack_fp8_qpn(aw, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                constexpr int AT      = 128;
                const float small_x   = 255.0F * std::ldexp(1.0F, -22);
                const auto ares_bf    = ninfer::test::f32_to_bf16(-2048.0F);
                const auto exp_a_bits = ninfer::test::f32_to_bf16(6.03125F);
                std::vector<std::uint16_t> ahx(std::size_t(AT) * K, 0);
                for (int t = 0; t < AT; ++t) {
                    ahx[std::size_t(t) * K + 0] = ninfer::test::f32_to_bf16(1.0F);
                    for (int j = 1; j <= 127; ++j)
                        ahx[std::size_t(t) * K + j] = ninfer::test::f32_to_bf16(small_x);
                    ahx[std::size_t(t) * K + 128] = ninfer::test::f32_to_bf16(3.0F / 32.0F);
                }
                std::vector<std::uint16_t> ahres(std::size_t(AT) * N, ares_bf);
                const std::size_t aws = ops::linear_add_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, N, K, ops::LinearPolicy::A16Only, AT, AT);
                DeviceBuffer adx(env.context.device(), ahx.size() * 2);
                DeviceBuffer adout(env.context.device(), ahres.size() * 2);
                DeviceBuffer adws(env.context.device(), std::max<std::size_t>(256, aws));
                adx.copy_from_host(ahx.data(), adx.size());
                Tensor atx(adx.span(), DType::BF16, {K, AT});
                Tensor atout(adout.span(), DType::BF16, {N, AT});
                for (int mode = 0; mode < 2; ++mode) {
                    const bool captured = (mode == 1);
                    adout.copy_from_host(ahres.data(), adout.size());
                    MemoryArena aarena(adws.span());
                    if (!captured) {
                        ops::linear_add(atx, aw, atout, ops::LinearPolicy::A16Only, aarena, exec);
                    } else {
                        cudaGraph_t graph        = nullptr;
                        cudaGraphExec_t graph_ex = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                          cudaStreamCaptureModeThreadLocal));
                        ops::linear_add(atx, aw, atout, ops::LinearPolicy::A16Only, aarena, exec);
                        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                        CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                        CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                        ninfer::test::cuda_synchronize(exec.stream());
                        CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                        CUDA_CHECK(cudaGraphDestroy(graph));
                    }
                    ninfer::test::cuda_synchronize(exec.stream());

                    std::vector<std::uint16_t> agot(std::size_t(AT) * N);
                    CUDA_CHECK(
                        cudaMemcpy(agot.data(), adout.data(), adout.size(), cudaMemcpyDeviceToHost));
                    for (int idx = 0; idx < AT * N; ++idx) {
                        if (agot[idx] != exp_a_bits) {
                            std::cerr << "volta turn18-P1#1 linear_add alignment T=" << AT
                                      << " captured=" << captured << " idx=" << idx
                                      << " got=" << ninfer::test::bf16_to_f32(agot[idx])
                                      << " expected=6.03125\n";
                            ++failures;
                            break;
                        }
                    }
                }
            }

            // Turn 19 P1 decode counterexample: direct QPN (volta_direct_qpn<1,16,false>, T=5)
            // 32-element HMMA.884 alignment truncation crossing BF16 overflow midpoint:
            // x[0]=1 w[0]=128, x[1..31]=255*2^-22 w[1..31]=0.25, x[32]=-1/16 w[32]=8,
            // x[33]=-7*2^-14 w[33]=1, row_scale=2^120, residual=2^127 -> exact 0x7f80, NOT 0x7f7f.
            {
                auto dpacked = ninfer::test::quantized_weight::make_patterned_weight(
                    QType::FP8_E4M3FN_ROW_BF16, N, K, 9425U);
                std::fill(dpacked.payload.begin(), dpacked.payload.begin() + std::size_t(N) * K,
                          std::uint8_t(0));
                for (int r = 0; r < N; ++r) {
                    dpacked.payload[std::size_t(r) * K + 0] = 0x70u; // 128.0
                    for (int j = 1; j <= 31; ++j)
                        dpacked.payload[std::size_t(r) * K + j] = 0x28u; // 0.25
                    dpacked.payload[std::size_t(r) * K + 32] = 0x50u;    // 8.0
                    dpacked.payload[std::size_t(r) * K + 33] = 0x38u;    // 1.0
                    ninfer::test::quantized_weight::detail::store_u16_le(
                        dpacked.payload, dpacked.scale_plane_offset + 2 * r,
                        ninfer::test::f32_to_bf16(std::ldexp(1.0F, 120)));
                }
                DeviceBuffer ddw(env.context.device(), dpacked.payload.size());
                ddw.copy_from_host(dpacked.payload.data(), dpacked.payload.size());
                Weight dw19 = dpacked.device_weight(ddw.span());
                ops::volta_prepack_fp8_qpn(dw19, exec);
                ninfer::test::cuda_synchronize(exec.stream());

                constexpr int DT    = 5;
                const float small_x = 255.0F * std::ldexp(1.0F, -22);
                const auto dres_bf  = ninfer::test::f32_to_bf16(std::ldexp(1.0F, 127));
                std::vector<std::uint16_t> dhx(std::size_t(DT) * K, 0);
                for (int t = 0; t < DT; ++t) {
                    const std::size_t base = std::size_t(t) * K;
                    dhx[base + 0]          = ninfer::test::f32_to_bf16(1.0F);
                    for (int j = 1; j <= 31; ++j)
                        dhx[base + j] = ninfer::test::f32_to_bf16(small_x);
                    dhx[base + 32] = ninfer::test::f32_to_bf16(-1.0F / 16.0F);
                    dhx[base + 33] = ninfer::test::f32_to_bf16(-7.0F * std::ldexp(1.0F, -14));
                }
                std::vector<std::uint16_t> dhres(std::size_t(DT) * N, dres_bf);
                const std::size_t dws = ops::linear_add_workspace_capacity_bytes(
                    QType::FP8_E4M3FN_ROW_BF16, N, K, ops::LinearPolicy::A16Only, DT, DT);
                DeviceBuffer ddx(env.context.device(), dhx.size() * 2);
                DeviceBuffer ddout(env.context.device(), dhres.size() * 2);
                DeviceBuffer ddws(env.context.device(), std::max<std::size_t>(256, dws));
                ddx.copy_from_host(dhx.data(), ddx.size());
                Tensor dtx(ddx.span(), DType::BF16, {K, DT});
                Tensor dtout(ddout.span(), DType::BF16, {N, DT});
                for (int mode = 0; mode < 2; ++mode) {
                    const bool captured = (mode == 1);
                    ddout.copy_from_host(dhres.data(), ddout.size());
                    MemoryArena darena(ddws.span());
                    if (!captured) {
                        ops::linear_add(dtx, dw19, dtout, ops::LinearPolicy::A16Only, darena, exec);
                    } else {
                        cudaGraph_t graph        = nullptr;
                        cudaGraphExec_t graph_ex = nullptr;
                        CUDA_CHECK(cudaStreamBeginCapture(exec.stream(),
                                                          cudaStreamCaptureModeThreadLocal));
                        ops::linear_add(dtx, dw19, dtout, ops::LinearPolicy::A16Only, darena, exec);
                        CUDA_CHECK(cudaStreamEndCapture(exec.stream(), &graph));
                        CUDA_CHECK(cudaGraphInstantiate(&graph_ex, graph, nullptr, nullptr, 0));
                        CUDA_CHECK(cudaGraphLaunch(graph_ex, exec.stream()));
                        ninfer::test::cuda_synchronize(exec.stream());
                        CUDA_CHECK(cudaGraphExecDestroy(graph_ex));
                        CUDA_CHECK(cudaGraphDestroy(graph));
                    }
                    ninfer::test::cuda_synchronize(exec.stream());
                    std::vector<std::uint16_t> dgot(std::size_t(DT) * N);
                    CUDA_CHECK(
                        cudaMemcpy(dgot.data(), ddout.data(), ddout.size(), cudaMemcpyDeviceToHost));
                    for (int idx = 0; idx < DT * N; ++idx) {
                        if (dgot[idx] != 0x7f80u) {
                            std::cerr << "volta turn19-P1 direct-qpn alignment T=" << DT
                                      << " captured=" << captured << " idx=" << idx << " got=0x"
                                      << std::hex << dgot[idx] << " expected=0x7f80" << std::dec
                                      << '\n';
                            ++failures;
                            break;
                        }
                    }
                }
            }
            return failures;
        });
#endif
    add_profile(suite, {5120, 6144, 17, 861U});
    add_profile(suite, {5120, 17408, 20, 863U});
}
