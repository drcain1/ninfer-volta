#include "support.h"
#include "core/decode_graph.h"
#include "core/platform.h"

namespace ninfer::test::hc {
void add_fp8_mix_cases(OpSuite& suite) {
    namespace f = mix::fp8;
    using enum ops::LinearPolicy;

    struct Case {
        int m;
        bool final, graph;
        ops::LinearPolicy policy;
        bool mixed = false;
    };

#if NINFER_TARGET_RTX5090
    constexpr std::pair<int, int> geometries[]{{5120, 640}, {2048, 256}};
#else
    constexpr std::pair<int, int> geometries[]{{2048, 256}};
#endif
    for (const auto [width, rank] : geometries) {
        const auto geometry = "/fp8/h" + std::to_string(width);
        for (auto pattern :
             {f::Pattern::Dense, f::Pattern::Mapping, f::Pattern::Saturation, f::Pattern::Zero}) {
            std::vector<Case> cases;
            for (bool final : {false, true}) {
                if (pattern == f::Pattern::Dense && width == 2048) {
#if NINFER_TARGET_SPARK
                    for (int m : {1, 4, 5, 63, 64, 65, 128, 129, 512, 513, 4096})
                        cases.push_back({m, final, m == 1 || m == 64 || m == 129, AllowA8});
                    for (int m : {3, 5, 129, 4096})
                        cases.push_back({m, final, m == 5, A16Only});
                    for (auto p : {A16Only, AllowA8}) {
                        cases.push_back({65, final, true, p, true});
                        cases.push_back({129, final, true, p, true});
                    }
#else
                    for (int m : {1,   2,    4,    5,    8,    9,    16,   17,   32,
                                  33,  128,  129,  256,  257,  320,  321,  511,  512,
                                  513, 1024, 1025, 2048, 2049, 2815, 2816, 2817, 4096})
                        cases.push_back(
                            {m, final, m == 1 || m == 17 || m == 33 || m == 4096, AllowA8});
                    for (int m : {2, 4, 5, 8, 9, 16, 17, 64, 65, 128, 129, 512, 513, 1024, 1025})
                        cases.push_back({m, final, m == 2 || m == 65, A16Only});
                    // Mixed policies exercise distinct down reductions and the BF16-to-A8 seam.
                    for (int m : {9, 16, 17, 32, 33, 96, 97})
                        cases.push_back({m, final, m == 97, AllowA8, true});
                    for (int m : {9, 32, 33, 65, 321})
                        cases.push_back({m, final, m == 9, A16Only, true});
#endif
                } else if (pattern == f::Pattern::Dense) {
                    for (int m : {1,  2,   4,   5,   16,  17,  32,  33,   34,   64,   65,
                                  66, 128, 129, 130, 320, 321, 322, 1024, 1025, 1026, 2048})
                        cases.push_back(
                            {m, final, m == 1 || m == 128 || m == 129 || m == 2048, AllowA8});
                    cases.push_back({1, final, false, A16Only});
                    cases.push_back({2, final, true, A16Only});
                    cases.push_back({4, final, true, A16Only});
                    cases.push_back({512, final, true, A16Only});
                    cases.push_back({16, final, true, A16Only, true});
                    cases.push_back({16, final, true, AllowA8, true});
                    cases.push_back({48, final, true, A16Only, true});
                    cases.push_back({48, final, true, AllowA8, true});
                } else {
                    cases.push_back({3, final, false, AllowA8});
                    cases.push_back({33, final, true, AllowA8});
                }
            }
            std::vector<OpCase> catalogue;
            for (auto c : cases)
                catalogue.push_back(
                    {std::string(c.final ? "final-mix" : "block-mix") + geometry + "/p" +
                         std::to_string(int(pattern)) + "/m" + std::to_string(c.m) +
                         (c.policy == A16Only ? "/a16" : "/a8") + (c.mixed ? "/mixed-up" : "") +
                         (c.graph ? "/graph" : "/eager"),
                     {{"format", "fp8"},
                      {"width", std::to_string(width)},
                      {"execution", c.graph ? "graph" : "eager"}}});
            suite.add(std::move(catalogue), [=](auto selected) {
                f::Weights weights(pattern, width, rank);
                const auto values    = f::input(weights);
                const auto ref       = f::reference(weights, values);
                const bool any_graph = std::any_of(selected.begin(), selected.end(),
                                                   [&](auto i) { return cases[i].graph; });
                auto next            = any_graph ? f::input(weights, 1) : std::vector<float>{};
                auto next_ref        = any_graph ? f::reference(weights, next) : f::Ref{};
                auto e               = cuda_environment().context.execution_view();
                int failed           = 0;
                for (auto i : selected) {
                    auto c = cases[i];
                    f::Fixture fixture(weights, c.m, c.final, c.policy,
                                       c.mixed ? (c.policy == A16Only ? AllowA8 : A16Only)
                                               : c.policy);
                    fixture.upload(values, e.stream());
                    DecodeGraphDefinition definition;
                    DecodeGraphExecutable graph;
                    if (c.graph) {
                        definition.capture(e.stream(), [&] { fixture.invoke(e); });
                        graph.instantiate(definition);
                        graph.launch(e.stream());
                    } else
                        fixture.invoke(e);
                    cuda_synchronize(e.stream());
                    const auto policy_name = [](ops::LinearPolicy policy) {
                        return policy == A16Only ? "a16" : "a8";
                    };
                    std::string label = std::string(c.final ? "Final" : "Block") + " FP8 HC h" +
                                        std::to_string(width) + " down=" + policy_name(c.policy) +
                                        " up=" + policy_name(fixture.up_policy) +
                                        " pattern=" + std::to_string(int(pattern)) +
                                        " M=" + std::to_string(c.m);
                    failed += fixture.check(values, ref, label, c.graph || c.m <= 32);
                    if (c.graph) {
                        fixture.upload(next, e.stream());
                        graph.launch(e.stream());
                        cuda_synchronize(e.stream());
                        failed += fixture.check(next, next_ref, label + " changed input");
                    }
                }
                failed +=
                    verify_exact("HC FP8 down preserved",
                                 from_device<std::uint8_t>(weights.dd.data(), weights.dd.bytes()),
                                 weights.down.payload);
                failed +=
                    verify_exact("HC FP8 up preserved",
                                 from_device<std::uint8_t>(weights.du.data(), weights.du.bytes()),
                                 weights.up.payload);
                failed += verify_exact(
                    "HC BF16 injection preserved",
                    from_device<std::uint16_t>(weights.dj.data(), weights.inject.bits.size()),
                    weights.inject.bits);
                return failed + weights.dd.verify_guards("down") + weights.du.verify_guards("up") +
                       weights.dj.verify_guards("inject");
            });
        }
        suite.add(
            "block-mix" + geometry + "/contract",
            [=] {
                f::Weights w(f::Pattern::Mapping, width, rank);
                auto e = cuda_environment().context.execution_view();
                f::Fixture v(w, 3, false, AllowA8);
                auto z = f::input(w);
                v.upload(z, e.stream());
                int failed        = 0;
                const auto reject = [&](auto call) {
                    try {
                        call();
                        ++failed;
                    } catch (const std::invalid_argument&) {
                    } catch (const std::out_of_range&) {}
                };
                auto saved = w.bound;
                w.bound.down.weight.n -= 1;
                reject([&] { v.invoke(e); });
                w.bound             = saved;
                w.bound.down.policy = ops::LinearPolicy::AllowA4;
                reject([&] { ops::hc_mix(v.z, w.bound, v.arena, v.x, v.j, e); });
                w.bound                 = saved;
                w.bound.injection.qtype = QType::FP8_E4M3FN_ROW_BF16;
                reject([&] { v.invoke(e); });
                w.bound  = saved;
                auto old = v.x;
                v.x.data = v.z.data;
                reject([&] { v.invoke(e); });
                v.x      = old;
                old      = v.j;
                v.j.data = v.x.data;
                reject([&] { v.invoke(e); });
                v.j = old;
                old = v.z;
                v.z.nb[1] += 16;
                reject([&] { v.invoke(e); });
                v.z        = old;
                old        = v.z;
                v.z.device = Device::cpu();
                reject([&] { v.invoke(e); });
                v.z = old;
                MemoryArena too_small(v.scratch.span().subspan(0, v.scratch.bytes() - 1));
                try {
                    ops::hc_mix(v.z, w.bound, too_small, v.x, v.j, e);
                    ++failed;
                } catch (const std::bad_alloc&) {}
                MemoryArena overlap(w.dd.span());
                reject([&] { ops::hc_mix(v.z, w.bound, overlap, v.x, v.j, e); });
                reject([&] { (void)ops::hc_mix_workspace_capacity_bytes(w.bound, 0, 3); });
                const ops::HcFp8MixProfile p{
                    ops::linear_profile(w.bound.down),
                    ops::linear_profile(w.bound.up),
                    {QType::BF16, 4, w.total, A16Only, QuantLayout::Contiguous}};
                for (auto policy : {A16Only, AllowA8}) {
                    auto bound        = w.bound;
                    bound.down.policy = bound.up.policy = policy;
                    DeviceBuffer storage(e.device(),
                                         ops::hc_mix_workspace_capacity_bytes(bound, 1, 8));
                    MemoryArena arena(storage.span());
                    for (int m : {1, 4, 5, 8}) {
                        f::Fixture small(w, m, false, policy);
                        small.upload(z, e.stream());
                        ops::hc_mix(small.z, bound, arena, small.x, small.j, e);
                        cuda_synchronize(e.stream());
                    }
                }
                const int other_rank = width == 2048 ? 640 : 256;
                auto incompatible    = p;
                incompatible.down.n  = other_rank;
                incompatible.up.k    = other_rank;
                reject([&] { (void)ops::hc_mix_workspace_capacity_bytes(incompatible, 1, 8); });
                const ops::HcFp8FinalMixProfile incompatible_final{incompatible.down,
                                                                   incompatible.up};
                reject(
                    [&] { (void)ops::hc_mix_workspace_capacity_bytes(incompatible_final, 1, 8); });
                auto bad        = w.bound;
                bad.up.weight.k = other_rank;
                reject([&] { ops::hc_mix(v.z, bad, v.arena, v.x, v.j, e); });
                reject([&] {
                    ops::hc_mix(v.z, ops::HcFp8FinalMixWeights{bad.down, bad.up}, v.arena, v.x, e);
                });
                for (auto down : {A16Only, AllowA8})
                    for (auto up : {A16Only, AllowA8}) {
                        auto block        = p;
                        block.down.policy = down;
                        block.up.policy   = up;
                        const ops::HcFp8FinalMixProfile final{block.down, block.up};
                        const auto intervals = [&](const auto& profile) {
                            for (auto [first, last] : {std::pair{1, 5},
                                                       {3, 8},
                                                       {4, 17},
                                                       {17, 33},
                                                       {32, 129},
                                                       {128, 129},
                                                       {511, 513},
                                                       {1024, 1025},
                                                       {2815, 2817},
                                                       {1, 4096}}) {
                                const auto cap =
                                    ops::hc_mix_workspace_capacity_bytes(profile, first, last);
                                std::size_t peak = 0;
                                for (int m = first; m <= last; ++m)
                                    peak = std::max(
                                        peak, ops::hc_mix_workspace_capacity_bytes(profile, m, m));
                                if (cap != peak) {
                                    std::cerr << "FP8 HC h" << width
                                              << " interval capacity M=" << first << ".." << last
                                              << ": " << cap << " vs. " << peak << '\n';
                                    ++failed;
                                }
                            }
                        };
                        intervals(block);
                        intervals(final);
                    }
#if NINFER_TARGET_V100
                // Turn 3/5 P1 #6: standalone HC decode workspace must stay <= baseline 9ef68b872
                // across ALL decode sizes including M=1,2.
                if (width == 2048) {
                    const ops::HcFp8FinalMixProfile final_p{p.down, p.up};
                    for (auto [m, max_bytes] : {std::pair<int, std::size_t>{1, 4160u},
                                                {2, 8320u},
                                                {4, 70656u},
                                                {8, 140544u},
                                                {16, 280320u},
                                                {32, 296704u}}) {
                        const auto cb = ops::hc_mix_workspace_capacity_bytes(p, m, m);
                        const auto cf = ops::hc_mix_workspace_capacity_bytes(final_p, m, m);
                        if (cb > max_bytes || cf > max_bytes) {
                            std::cerr << "V100 standalone HC workspace M=" << m << " block=" << cb
                                      << " final=" << cf << " exceeded baseline " << max_bytes
                                      << '\n';
                            ++failed;
                        }
                    }
                }
#endif
                return failed;
            },
            {{"format", "fp8"}, {"width", std::to_string(width)}});
        if (width == 2048) {
            suite.add(
                "block-mix/fp8/h2048/scaled64-boundary",
                [=] {
                    f::Weights w(f::Pattern::Dense, width, rank);
                    auto values = f::input(w);
                    const auto set_word = [&](int tok, int k, std::uint16_t bits) {
                        values[std::size_t(tok) * w.total + k] = bf16_to_f32(bits);
                    };
                    // Token 0: [2^-23, 2^-17) exact under scaled64 (previously fell back)
                    for (int k = 0; k < 256; ++k)
                        set_word(0, k * 31, std::uint16_t(0x3400u + (k & 0x2ffu)));
                    // Token 1: exact boundary extremes 2^-23 (0x3400) and 1020 (0x447f)
                    set_word(1, 0, 0x3400u);
                    set_word(1, 1, 0x347fu);
                    set_word(1, 2, 0x447fu);
                    set_word(1, 3, 0xc47fu);
                    // Token 2: upper overflow boundary 1024 (0x4480 -> +Inf fallback)
                    set_word(2, 17, 0x4480u);
                    // Token 3: lower subnormal boundary < 2^-23 (0x33ff, 0x3381, 0x0001)
                    set_word(3, 5, 0x33ffu);
                    set_word(3, 19, 0x3381u);
                    set_word(3, 1024, 0x0001u);
                    // Token 4: large + tiny mix
                    set_word(4, 33, 0x4580u); // 4096
                    set_word(4, 99, 0x3301u);
                    // Token 5: all tiny elements in [2^-23, 2^-20]
                    for (int k = 0; k < w.total; ++k)
                        set_word(5, k,
                                 std::uint16_t(((k & 1) ? 0x8000u : 0u) |
                                               (0x3400u + unsigned(k & 0x1ff))));
                    // Token 6: negative upper overflow boundary -1024 (0xc480)
                    set_word(6, 4097, 0xc480u);

                    const auto ref = f::reference(w, values);
                    auto e         = cuda_environment().context.execution_view();
                    int failed     = 0;
                    for (bool final : {false, true}) {
                        for (int m : {4, 8, 16, 33}) {
                            f::Fixture fixture(w, m, final, AllowA8);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            failed += fixture.check(
                                values, ref,
                                std::string(final ? "Final" : "Block") +
                                    " FP8 HC h2048 scaled64-boundary M=" + std::to_string(m));
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/scaled64-cancellation",
                [=] {
                    // Exact-conversion split-K cancellation: z[0]=16, z[512]=0x3401, z[1024]=-16,
                    // down row 0 weights=+1 with scale=2^25, up[0,0]=1 with scale=1.
                    f::Weights w(f::Pattern::Zero, width, rank);
                    w.down.payload[0]    = 0x38u; // +1.0 E4M3
                    w.down.payload[512]  = 0x38u;
                    w.down.payload[1024] = 0x38u;
                    quantized_weight::detail::store_u16_le(w.down.payload, w.down.scale_plane_offset,
                                                           f32_to_bf16(std::ldexp(1.F, 25)));
                    w.up.payload[0] = 0x38u;
                    quantized_weight::detail::store_u16_le(w.up.payload, w.up.scale_plane_offset,
                                                           f32_to_bf16(1.F));
                    for (int k : {0, 512, 1024})
                        w.wd[k] = quantized_weight::logical_weight_fp64(w.down, 0, k);
                    w.wu[0] = quantized_weight::logical_weight_fp64(w.up, 0, 0);
                    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());

                    std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                    for (int tok = 0; tok < f::Catalog; ++tok) {
                        values[std::size_t(tok) * w.total + 0]    = 16.F;
                        values[std::size_t(tok) * w.total + 512]  = bf16_to_f32(0x3401u);
                        values[std::size_t(tok) * w.total + 1024] = -16.F;
                    }
                    const auto ref = f::reference(w, values);
                    auto e         = cuda_environment().context.execution_view();
                    int failed     = 0;
                    for (bool final : {false, true}) {
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, final, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            failed += fixture.check(
                                values, ref,
                                std::string(final ? "Final" : "Block") +
                                    " FP8 HC h2048 scaled64-cancellation M=" + std::to_string(m));
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/repeated-chunk-amplification",
                [=] {
                    // Repeated 16-element intra-chunk cancellation across K=8192 with large
                    // up_scale amplification (and extreme exponent span on token 1):
                    // k%16==0: +1*448, k%16==4,8: 2^-18*3.75, k%16==12: -1*448, dn_sc=1/8,
                    // up[s,0]=1.0 with up_scale=4096 -> sigmoid(~0.938) ~= 0.719 (vs 0.5).
                    f::Weights w(f::Pattern::Zero, width, rank);
                    for (int k = 0; k < w.total; k += 16) {
                        w.down.payload[k + 0]  = 0x7eu; // 448.0 E4M3
                        w.down.payload[k + 4]  = 0x47u; // 3.75 E4M3
                        w.down.payload[k + 8]  = 0x47u; // 3.75 E4M3
                        w.down.payload[k + 12] = 0x7eu; // 448.0 E4M3
                    }
                    quantized_weight::detail::store_u16_le(w.down.payload,
                                                           w.down.scale_plane_offset,
                                                           f32_to_bf16(0.125F));
                    // Row 1: extreme exponent span (z[0]=2^60, z[1]=-2^60, z[32]=1 -> 1.0)
                    w.down.payload[std::size_t(1) * w.total + 0]  = 0x38u;
                    w.down.payload[std::size_t(1) * w.total + 1]  = 0x38u;
                    w.down.payload[std::size_t(1) * w.total + 32] = 0x38u;
                    quantized_weight::detail::store_u16_le(w.down.payload,
                                                           w.down.scale_plane_offset + 2,
                                                           f32_to_bf16(1.F));
                    // Amplify feature 0 across all 4 streams with weight=1.0 (0x38) and scale=4096.
                    for (int s = 0; s < 4; ++s) {
                        const int up_r = s * width + 0;
                        w.up.payload[std::size_t(up_r) * rank + 0] = 0x38u; // 1.0 E4M3
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * up_r, f32_to_bf16(4096.F));
                        w.wu[std::size_t(up_r) * rank + 0] =
                            quantized_weight::logical_weight_fp64(w.up, up_r, 0);
                    }
                    w.up.payload[std::size_t(1) * rank + 1] = 0x38u; // +1.0 E4M3
                    quantized_weight::detail::store_u16_le(w.up.payload,
                                                           w.up.scale_plane_offset + 2,
                                                           f32_to_bf16(1.F));
                    for (int r = 0; r < 2; ++r) {
                        for (int k = 0; k < w.total; ++k)
                            w.wd[std::size_t(r) * w.total + k] =
                                quantized_weight::logical_weight_fp64(w.down, r, k);
                    }
                    w.wu[std::size_t(1) * rank + 1] =
                        quantized_weight::logical_weight_fp64(w.up, 1, 1);
                    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());

                    std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                    const float tiny18 = std::ldexp(1.F, -18);
                    for (int tok = 0; tok < f::Catalog; ++tok) {
                        if ((tok & 1) == 0) {
                            for (int k = 0; k < w.total; k += 16) {
                                values[std::size_t(tok) * w.total + k + 0]  = 1.F;
                                values[std::size_t(tok) * w.total + k + 4]  = tiny18;
                                values[std::size_t(tok) * w.total + k + 8]  = tiny18;
                                values[std::size_t(tok) * w.total + k + 12] = -1.F;
                            }
                        } else {
                            values[std::size_t(tok) * w.total + 0]  = std::ldexp(1.F, 60);
                            values[std::size_t(tok) * w.total + 1]  = -std::ldexp(1.F, 60);
                            values[std::size_t(tok) * w.total + 32] = 1.F;
                        }
                    }
                    const auto ref = f::reference(w, values);
                    auto e         = cuda_environment().context.execution_view();
                    int failed     = 0;
                    for (bool final : {false, true}) {
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, final, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            failed += fixture.check(
                                values, ref,
                                std::string(final ? "Final" : "Block") +
                                    " FP8 HC h2048 repeated-chunk-amplification M=" +
                                    std::to_string(m));
                            const auto actual = from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            if (std::fabs(actual[0] - float(ref.output[0])) > 0.015F) {
                                std::cerr << "HC repeated-chunk feature 0 M=" << m
                                          << " got=" << actual[0] << " expected=" << ref.output[0]
                                          << '\n';
                                ++failed;
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/aggregate-256-rank-amplification",
                [=] {
                    // Turn 3 P1 #2 Counterexample: 256 independently perturbed down ranks sum in
                    // up row 0: z[0]=1, z[1..512]=2^-32, all 256 down ranks w[1..512]=448 scale=1,
                    // up row 0 all 256 weights=448 scale=3/16 -> feature 0 ~= 0.133957 (not 0.125).
                    f::Weights w(f::Pattern::Zero, width, rank);
                    for (int r = 0; r < rank; ++r) {
                        for (int k = 1; k <= 512; ++k)
                            w.down.payload[std::size_t(r) * w.total + k] = 0x7eu; // 448.0
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        for (int k = 1; k <= 512; ++k)
                            w.wd[std::size_t(r) * w.total + k] =
                                quantized_weight::logical_weight_fp64(w.down, r, k);
                    }
                    for (int r = 0; r < rank; ++r)
                        w.up.payload[std::size_t(0) * rank + r] = 0x7eu; // 448.0
                    for (int row = 0; row < w.total; ++row) {
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * row, f32_to_bf16(0.1875F));
                    }
                    for (int r = 0; r < rank; ++r)
                        w.wu[std::size_t(0) * rank + r] =
                            quantized_weight::logical_weight_fp64(w.up, 0, r);
                    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());

                    std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                    const float tiny32 = std::ldexp(1.F, -32);
                    for (int tok = 0; tok < f::Catalog; ++tok) {
                        values[std::size_t(tok) * w.total + 0] = 1.F;
                        for (int k = 1; k <= 512; ++k)
                            values[std::size_t(tok) * w.total + k] = tiny32;
                    }
                    const auto ref = f::reference(w, values);
                    auto e         = cuda_environment().context.execution_view();
                    int failed     = 0;
                    for (bool final : {false, true}) {
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, final, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            failed += fixture.check(
                                values, ref,
                                std::string(final ? "Final" : "Block") +
                                    " FP8 HC h2048 aggregate-256-rank M=" + std::to_string(m));
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got_f0 = actual[std::size_t(c) * width + 0];
                                const float exp_f0 = float(ref.output[std::size_t(c % f::Catalog) * width + 0]);
                                if (std::fabs(got_f0 - exp_f0) > 0.002F) {
                                    std::cerr << "HC aggregate-256-rank M=" << m << " col=" << c
                                              << " got=" << got_f0 << " expected=" << exp_f0 << '\n';
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/silu-bf16-rounding-cancellation",
                [=] {
                    // Turn 4 P1 #4 Counterexample: intermediate BF16 SiLU rounds down_0=1 and
                    // down_1=1+2^-12 to the same BF16 word, cancelling under up={-448,+448}*16.
                    // Exact FP64 oracle gives feature 0 ~= 0.208819 (not 0.125).
                    f::Weights w(f::Pattern::Zero, width, rank);
                    w.down.payload[std::size_t(0) * w.total + 0] = 0x48u; // 4.0 E4M3
                    w.down.payload[std::size_t(1) * w.total + 0] = 0x48u; // 4.0 E4M3
                    w.down.payload[std::size_t(1) * w.total + 1] = 0x48u; // 4.0 E4M3
                    for (int r : {0, 1}) {
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        for (int k : {0, 1})
                            w.wd[std::size_t(r) * w.total + k] =
                                quantized_weight::logical_weight_fp64(w.down, r, k);
                    }
                    w.up.payload[std::size_t(0) * rank + 0] = 0xfeu; // -448.0 E4M3
                    w.up.payload[std::size_t(0) * rank + 1] = 0x7eu; // +448.0 E4M3
                    quantized_weight::detail::store_u16_le(w.up.payload, w.up.scale_plane_offset,
                                                           f32_to_bf16(16.F));
                    for (int r : {0, 1})
                        w.wu[std::size_t(0) * rank + r] =
                            quantized_weight::logical_weight_fp64(w.up, 0, r);
                    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());

                    std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                    for (int tok = 0; tok < f::Catalog; ++tok) {
                        values[std::size_t(tok) * w.total + 0] = 1.F;
                        values[std::size_t(tok) * w.total + 1] = std::ldexp(1.F, -12);
                    }
                    const auto ref = f::reference(w, values);
                    auto e         = cuda_environment().context.execution_view();
                    int failed     = 0;
                    for (bool final : {false, true}) {
                        for (int m : {1, 2, 4, 8, 16, 33, 257, 1025}) {
                            f::Fixture fixture(w, m, final, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            failed += fixture.check(
                                values, ref,
                                std::string(final ? "Final" : "Block") +
                                    " FP8 HC h2048 silu-bf16-rounding M=" + std::to_string(m));
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got_f0 = actual[std::size_t(c) * width + 0];
                                const float exp_f0 =
                                    float(ref.output[std::size_t(c % f::Catalog) * width + 0]);
                                if (std::fabs(got_f0 - exp_f0) > 0.002F) {
                                    std::cerr << "HC silu-bf16-rounding M=" << m << " col=" << c
                                              << " got=" << got_f0 << " expected=" << exp_f0
                                              << '\n';
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/up-hmma-cancellation",
                [=] {
                    // Turn 4 P1 #5 Counterexample: u={2^32, 64, 2^32} at ranks {0,4,8},
                    // up row 0 weights={+1,+1,-1} with scale=1/64 -> exact logit=1,
                    // feature 0 ~= 0.182765 (not 0.125 from unguarded HMMA accumulation loss).
                    f::Weights w(f::Pattern::Zero, width, rank);
                    const std::pair<int, float> dn_spec[] = {
                        {0, std::ldexp(1.F, 32)},
                        {4, 64.F},
                        {8, std::ldexp(1.F, 32)},
                    };
                    for (auto [r, sc] : dn_spec) {
                        w.down.payload[std::size_t(r) * w.total + 0] = 0x48u; // 4.0 E4M3
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2 * r, f32_to_bf16(sc));
                        w.wd[std::size_t(r) * w.total + 0] =
                            quantized_weight::logical_weight_fp64(w.down, r, 0);
                    }
                    w.up.payload[std::size_t(0) * rank + 0] = 0x38u; // +1.0 E4M3
                    w.up.payload[std::size_t(0) * rank + 4] = 0x38u; // +1.0 E4M3
                    w.up.payload[std::size_t(0) * rank + 8] = 0xb8u; // -1.0 E4M3
                    quantized_weight::detail::store_u16_le(w.up.payload, w.up.scale_plane_offset,
                                                           f32_to_bf16(1.F / 64.F));
                    for (int r : {0, 4, 8})
                        w.wu[std::size_t(0) * rank + r] =
                            quantized_weight::logical_weight_fp64(w.up, 0, r);
                    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());

                    std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                    for (int tok = 0; tok < f::Catalog; ++tok)
                        values[std::size_t(tok) * w.total + 0] = 1.F;
                    const auto ref = f::reference(w, values);
                    auto e         = cuda_environment().context.execution_view();
                    int failed     = 0;
                    for (bool final : {false, true}) {
                        for (int m : {1, 2, 4, 8, 16, 33, 257, 1025}) {
                            f::Fixture fixture(w, m, final, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            failed += fixture.check(
                                values, ref,
                                std::string(final ? "Final" : "Block") +
                                    " FP8 HC h2048 up-hmma-cancellation M=" + std::to_string(m));
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got_f0 = actual[std::size_t(c) * width + 0];
                                const float exp_f0 =
                                    float(ref.output[std::size_t(c % f::Catalog) * width + 0]);
                                if (std::fabs(got_f0 - exp_f0) > 0.002F) {
                                    std::cerr << "HC up-hmma-cancellation M=" << m << " col=" << c
                                              << " got=" << got_f0 << " expected=" << exp_f0
                                              << '\n';
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/turn5-adversarial",
                [=] {
                    auto e     = cuda_environment().context.execution_view();
                    int failed = 0;
                    // Turn 5 P1 #1: M<=2 norm underflow before up-scale amplification
                    // (z=[1, 2^-30], down scales=2^-80, up={+1,-1}*2^111 -> feature 0 ~= 0.182765).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        w.down.payload[std::size_t(0) * w.total + 0] = 0x48u; // 4.0
                        w.down.payload[std::size_t(0) * w.total + 1] = 0x48u; // 4.0
                        w.down.payload[std::size_t(1) * w.total + 0] = 0x48u; // 4.0
                        for (int r = 0; r < rank; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r,
                                f32_to_bf16(std::ldexp(1.F, -80)));
                        }
                        w.up.payload[std::size_t(0) * rank + 0] = 0x38u; // +1.0
                        w.up.payload[std::size_t(0) * rank + 1] = 0xb8u; // -1.0
                        quantized_weight::detail::store_u16_le(w.up.payload, w.up.scale_plane_offset,
                                                               f32_to_bf16(std::ldexp(1.F, 111)));
                        w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                        w.du.copy_from_host(w.up.payload.data(), w.du.bytes());
                        std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            values[std::size_t(tok) * w.total + 0] = 1.F;
                            values[std::size_t(tok) * w.total + 1] = std::ldexp(1.F, -30);
                        }
                        const float exp_f0 = 0.25F / (1.F + std::exp(-1.F)); // 0.182764645
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, false, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got = actual[std::size_t(c) * width + 0];
                                if (!std::isfinite(got) || std::fabs(got - exp_f0) > 0.002F) {
                                    std::cerr << "HC turn5-P1#1 norm-underflow M=" << m << " col=" << c
                                              << " got=" << got << " expected=" << exp_f0 << '\n';
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    // Turn 5 P1 #2: single-bin 53-bit up-dot cancellation (A, A, A+1, A where A=2^52)
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        for (int r : {0, 4, 8, 12}) {
                            w.down.payload[std::size_t(r) * w.total + 0] = 0x48u; // 4.0
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r,
                                f32_to_bf16(std::ldexp(1.F, 52)));
                        }
                        w.down.payload[std::size_t(8) * w.total + 1] = 0x48u; // 4.0
                        w.up.payload[std::size_t(0) * rank + 0]      = 0x38u; // +1.0
                        w.up.payload[std::size_t(0) * rank + 4]      = 0xb8u; // -1.0
                        w.up.payload[std::size_t(0) * rank + 8]      = 0x38u; // +1.0
                        w.up.payload[std::size_t(0) * rank + 12]     = 0xb8u; // -1.0
                        quantized_weight::detail::store_u16_le(w.up.payload, w.up.scale_plane_offset,
                                                               f32_to_bf16(1.F));
                        w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                        w.du.copy_from_host(w.up.payload.data(), w.du.bytes());
                        std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            values[std::size_t(tok) * w.total + 0] = 1.F;
                            values[std::size_t(tok) * w.total + 1] = std::ldexp(1.F, -52);
                        }
                        const float exp_f0 = 0.25F / (1.F + std::exp(-1.F)); // 0.182764645
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, false, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got = actual[std::size_t(c) * width + 0];
                                if (!std::isfinite(got) || std::fabs(got - exp_f0) > 0.002F) {
                                    std::cerr << "HC turn5-P1#2 single-bin-up M=" << m << " col=" << c
                                              << " got=" << got << " expected=" << exp_f0 << '\n';
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    // Turn 5 P1 #5 (final 4-stream collapse cancellation: z=[2^60, 1, -2^60, 0] -> 0.125)
                    // + Turn 5 P1 #7 (HC injection cancellation: w_inj=[2^26, 1, -2^26] -> 1.124353).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        for (int r = 0; r < rank; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        }
                        for (int r = 0; r < w.total; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        }
                        std::fill(w.inject.bits.begin(), w.inject.bits.end(), f32_to_bf16(0.F));
                        w.inject.bits[1] = f32_to_bf16(std::ldexp(1.F, 26));
                        w.inject.bits[2] = f32_to_bf16(1.F);
                        w.inject.bits[3] = f32_to_bf16(-std::ldexp(1.F, 26));
                        w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                        w.du.copy_from_host(w.up.payload.data(), w.du.bytes());
                        w.dj.copy_from_host(w.inject.bits.data(), w.dj.bytes());

                        std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                        const float huge60 = std::ldexp(1.F, 60);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            const std::size_t base = std::size_t(tok) * w.total;
                            values[base + 0 * width + 0] = huge60;
                            values[base + 1 * width + 0] = 1.F;
                            values[base + 2 * width + 0] = -huge60;
                            values[base + 3 * width + 0] = 0.F;
                            values[base + 1]             = 1.F;
                            values[base + 2]             = 1.F;
                            values[base + 3]             = 1.F;
                        }
                        const float exp_j0 = 2.F / (1.F + std::exp(-0.25F)); // 1.124353
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, false, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual_x =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            const auto actual_j =
                                from_device<float>(fixture.j.data, std::size_t(4) * m);
                            for (int c = 0; c < m; ++c) {
                                const float gx = actual_x[std::size_t(c) * width + 0];
                                const float gj = actual_j[std::size_t(c) * 4 + 0];
                                if (!std::isfinite(gx) || std::fabs(gx - 0.125F) > 0.002F ||
                                    !std::isfinite(gj) || std::fabs(gj - exp_j0) > 1e-4F) {
                                    std::cerr << "HC turn5-P1#5/#7 collapse+inj M=" << m
                                              << " col=" << c << " gx=" << gx << " (exp 0.125)"
                                              << " gj=" << gj << " (exp " << exp_j0 << ")\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
            suite.add(
                "block-mix/fp8/h2048/turn6-adversarial",
                [=] {
                    auto e     = cuda_environment().context.execution_view();
                    int failed = 0;

                    auto set_unit_scales = [&](f::Weights& w) {
                        for (int r = 0; r < rank; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        }
                        for (int r = 0; r < w.total; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        }
                    };
                    auto upload_w = [](f::Weights& w) {
                        w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                        w.du.copy_from_host(w.up.payload.data(), w.du.bytes());
                    };

                    // Turn 6 P1 #1: HC exact up-dot shortcut vs cross-stream cancellation.
                    // z[0]=2^36, z[2048]=-2^36; down ranks {0,4,8,12} weight 4 at k=0 with scales
                    // {2^30, 2^30, 2^-26, 1}; up row 0 = {+1,-1,+1,+1}, up row 2048 = {0,0,0,+1},
                    // up scale = 2^-36 -> logits 1+2^-26 vs 1 -> feature 0 ~= 50.332653.
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        const int dn_ranks[4]{0, 4, 8, 12};
                        const float dn_sc[4]{std::ldexp(1.F, 30), std::ldexp(1.F, 30),
                                             std::ldexp(1.F, -26), 1.F};
                        for (int i = 0; i < 4; ++i) {
                            w.down.payload[std::size_t(dn_ranks[i]) * w.total + 0] = 0x48u; // +4.0
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * dn_ranks[i],
                                f32_to_bf16(dn_sc[i]));
                        }
                        w.up.payload[std::size_t(0) * rank + 0]      = 0x38u; // +1
                        w.up.payload[std::size_t(0) * rank + 4]      = 0xb8u; // -1
                        w.up.payload[std::size_t(0) * rank + 8]      = 0x38u; // +1
                        w.up.payload[std::size_t(0) * rank + 12]     = 0x38u; // +1
                        w.up.payload[std::size_t(width) * rank + 12] = 0x38u; // +1
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * 0,
                            f32_to_bf16(std::ldexp(1.F, -36)));
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * width,
                            f32_to_bf16(std::ldexp(1.F, -36)));
                        upload_w(w);

                        std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            values[std::size_t(tok) * w.total + 0]     = std::ldexp(1.F, 36);
                            values[std::size_t(tok) * w.total + width] = -std::ldexp(1.F, 36);
                        }
                        const double exp_f0 = 0.25 * std::ldexp(1.0, 36) *
                                              (1.0 / (1.0 + std::exp(-(1.0 + std::ldexp(1.0, -26)))) -
                                               1.0 / (1.0 + std::exp(-1.0))); // ~50.332653
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, true, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got = actual[std::size_t(c) * width + 0];
                                if (!std::isfinite(got) ||
                                    std::fabs(got - float(exp_f0)) > float(exp_f0) * 0.015F) {
                                    std::cerr << "HC turn6-P1#1 up-dot-shortcut M=" << m
                                              << " col=" << c << " got=" << got
                                              << " expected=" << exp_f0 << "\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }

                    // Turn 6 P1 #2: HC exact down-dot shortcut discarding surviving rank difference.
                    // z={1, -1, 2^-60, 2^-10} at k={0, 16, 32, 48}; down rank 0 weight 4 at all 4,
                    // rank 1 weight 4 at k=48, scales 2^60; up row 0 = {+1, -1}, scale 1 -> ~0.182765.
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        for (int k : {0, 16, 32, 48})
                            w.down.payload[std::size_t(0) * w.total + k] = 0x48u;
                        w.down.payload[std::size_t(1) * w.total + 48] = 0x48u;
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2 * 0,
                            f32_to_bf16(std::ldexp(1.F, 60)));
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2 * 1,
                            f32_to_bf16(std::ldexp(1.F, 60)));
                        w.up.payload[0] = 0x38u; // +1
                        w.up.payload[1] = 0xb8u; // -1
                        upload_w(w);

                        std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            const std::size_t base = std::size_t(tok) * w.total;
                            values[base + 0]       = 1.F;
                            values[base + 16]      = -1.F;
                            values[base + 32]      = std::ldexp(1.F, -60);
                            values[base + 48]      = std::ldexp(1.F, -10);
                        }
                        const float exp_f0 = 0.25F / (1.F + std::exp(-1.F)); // ~0.182765
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, true, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got = actual[std::size_t(c) * width + 0];
                                if (!std::isfinite(got) || std::fabs(got - exp_f0) > 0.004F) {
                                    std::cerr << "HC turn6-P1#2 down-dot-shortcut M=" << m
                                              << " col=" << c << " got=" << got
                                              << " expected=" << exp_f0 << "\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }

                    // Turn 6 P1 #3: Exact 4-stream collapse sigmoid split near 0 AND positive saturation.
                    {
                        // 3a: z[0]=2^64, z[2048]=-2^64, down r0 w[0]=4 sc=2^-58, up r0 w[0]=1 sc=2^-66
                        // -> g0 = 2^-60, g1 = 0 -> 0.25 * 2^64 * (sigmoid(2^-60) - 0.5) = 1.0.
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0] = 0x48u;
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -58)));
                        w.up.payload[0] = 0x38u;
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -66)));
                        upload_w(w);

                        std::vector<float> values(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            values[std::size_t(tok) * w.total + 0]     = std::ldexp(1.F, 64);
                            values[std::size_t(tok) * w.total + width] = -std::ldexp(1.F, 64);
                        }
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, true, A16Only);
                            fixture.upload(values, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got = actual[std::size_t(c) * width + 0];
                                if (!std::isfinite(got) || std::fabs(got - 1.F) > 0.015F) {
                                    std::cerr << "HC turn6-P1#3a sigmoid-near-0 M=" << m
                                              << " col=" << c << " got=" << got
                                              << " expected=1.0\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }

                        // 3b: positive saturation z[0]=2^90, z[2048]=-2^90, g0=64, g1=256
                        // -> 0.25 * 2^90 * (-sigmoid(-64) + sigmoid(-256)) ~= -0.0496008.
                        f::Weights ws(f::Pattern::Zero, width, rank);
                        set_unit_scales(ws);
                        ws.down.payload[0] = 0x48u; // 4
                        quantized_weight::detail::store_u16_le(
                            ws.down.payload, ws.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -84)));
                        ws.up.payload[0]                       = 0x38u; // 1 -> g0=64
                        ws.up.payload[std::size_t(width) * rank] = 0x48u; // 4 -> g1=256
                        upload_w(ws);

                        std::vector<float> vals_s(std::size_t(ws.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            vals_s[std::size_t(tok) * ws.total + 0]     = std::ldexp(1.F, 90);
                            vals_s[std::size_t(tok) * ws.total + width] = -std::ldexp(1.F, 90);
                        }
                        const double exp_sat =
                            -0.25 * std::ldexp(1.0, 90) * std::exp(-64.0); // ~-0.0496008
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(ws, m, true, A16Only);
                            fixture.upload(vals_s, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const float got = actual[std::size_t(c) * width + 0];
                                if (!std::isfinite(got) ||
                                    std::fabs(got - float(exp_sat)) >
                                        std::fabs(float(exp_sat)) * 0.02F) {
                                    std::cerr << "HC turn6-P1#3b sigmoid-pos-sat M=" << m
                                              << " col=" << c << " got=" << got
                                              << " expected=" << exp_sat << "\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }

                    // Turn 6 P2 #7: standalone HC DecodeGraphSection switchable-section capture
                    // (must contain only kernels/copies, zero cudaMemsetAsync nodes across M=1..32).
                    {
                        f::Weights w(f::Pattern::Dense, width, rank);
                        std::vector<float> catalog(std::size_t(w.total) * f::Catalog, 0.25F);
                        for (int m : {1, 2, 4, 16, 20, 32}) {
                            f::Fixture fixture(w, m, false, A16Only);
                            fixture.upload(catalog, e.stream());
                            DecodeGraphDefinition def;
                            DecodeGraphSection section;
                            def.capture(e.stream(), [&] {
                                section.capture(e.stream(), [&] { fixture.invoke(e); });
                            });
                            DecodeGraphExecutable graph;
                            graph.instantiate(def);
                            graph.launch(e.stream());
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (float v : actual) {
                                if (!std::isfinite(v)) {
                                    std::cerr << "HC turn6-P2#7 standalone DecodeGraphSection M="
                                              << m << " produced non-finite output\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});

            // Turn 7 P1 #2, #3, #4 (plus 4-stream g^5 stress test):
            // End-to-end 106-bit DD cold HC pipeline (down-dot DD -> SiLU DD -> up-dot DD -> collapse DD).
            suite.add(
                "block-mix/fp8/h2048/turn7-adversarial",
                [=] {
                    auto e     = cuda_environment().context.execution_view();
                    int failed = 0;
                    auto set_unit_scales = [&](f::Weights& w) {
                        for (int r = 0; r < rank; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r,
                                f32_to_bf16(1.F));
                        }
                        for (int r = 0; r < w.total; ++r) {
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                        }
                    };
                    auto upload_w = [&](f::Weights& w) {
                        w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                        w.du.copy_from_host(w.up.payload.data(), w.du.bytes());
                    };
                    auto check_feature0 = [&](const char* label, f::Weights& w,
                                              const std::vector<float>& vals, double expected) {
                        std::vector<double> ref_col(std::size_t(width), 0.0);
                        ref_col[0] = expected;
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, true, A16Only);
                            fixture.upload(vals, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const auto col = std::span(actual).subspan(std::size_t(c) * width,
                                                                           width);
                                if (verify_reduction(std::string("HC ") + label + " M=" +
                                                         std::to_string(m) + " col=" +
                                                         std::to_string(c),
                                                     col, ref_col, kMixOutput) != 0) {
                                    std::cerr << "HC " << label << " M=" << m << " col=" << c
                                              << " got=" << col[0] << " expected=" << expected
                                              << "\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    };

                    // Turn 7 P1 #2: large-rank DD difference (2^60 + 1 vs 2^60 -> 0.182764645).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0]                        = 0x48u; // rank 0, k=0: 4
                        w.down.payload[1]                        = 0x48u; // rank 0, k=1: 4
                        w.down.payload[std::size_t(w.total) + 0] = 0x48u; // rank 1, k=0: 4
                        for (int r : {0, 1}) {
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r,
                                f32_to_bf16(std::ldexp(1.F, 60)));
                        }
                        w.up.payload[0] = 0x38u; // +1
                        w.up.payload[1] = 0xb8u; // -1
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            vals[std::size_t(tok) * w.total + 0] = 1.F;
                            vals[std::size_t(tok) * w.total + 1] = std::ldexp(1.F, -60);
                        }
                        const double exp_v = 0.25 / (1.0 + std::exp(-1.0)); // 0.182764645
                        check_feature0("turn7-P1#2 down-dd-rank-diff", w, vals, exp_v);
                    }

                    // Turn 7 P1 #3: up-dot DD logit difference (1 + 2^-60 vs 1 -> 0.786447733).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0]                        = 0x48u; // rank 0, k=0: 4
                        w.down.payload[std::size_t(w.total) + 0] = 0x48u; // rank 1, k=0: 4
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 6)));
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2,
                            f32_to_bf16(std::ldexp(1.F, -54)));
                        w.up.payload[0]                         = 0x38u; // row 0, r0=+1
                        w.up.payload[1]                         = 0x38u; // row 0, r1=+1
                        w.up.payload[std::size_t(width) * rank] = 0x38u; // row 2048, r0=+1
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -70)));
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * width,
                            f32_to_bf16(std::ldexp(1.F, -70)));
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            vals[std::size_t(tok) * w.total + 0]     = std::ldexp(1.F, 64);
                            vals[std::size_t(tok) * w.total + width] = -std::ldexp(1.F, 64);
                        }
                        const double p1 = 1.0 / (1.0 + std::exp(-1.0));
                        const double exp_v =
                            std::ldexp(1.0, 62) * p1 * (1.0 - p1) * std::ldexp(1.0, -60);
                        check_feature0("turn7-P1#3 up-dd-logit-diff", w, vals, exp_v);
                    }

                    // Turn 7 P1 #4a: 3-stream cubic cancellation (g=[2^-30, 2^-29, 0] -> 0.03125).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0] = 0x48u; // rank 0, k=0: 4
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -85)));
                        w.up.payload[0]                         = 0x38u; // row 0: +1
                        w.up.payload[std::size_t(width) * rank] = 0x40u; // row 2048: +2
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -36)));
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * width,
                            f32_to_bf16(std::ldexp(1.F, -36)));
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            vals[std::size_t(tok) * w.total + 0]         = std::ldexp(1.F, 91);
                            vals[std::size_t(tok) * w.total + width]     = -std::ldexp(1.F, 90);
                            vals[std::size_t(tok) * w.total + 2 * width] = -std::ldexp(1.F, 90);
                        }
                        check_feature0("turn7-P1#4a cubic-3stream", w, vals, 0.03125);
                    }

                    // Turn 7 P1 #4b: 4-stream 5th-order cancellation (1, g, g^3 all cancel -> 0.0625).
                    // z = [-2, 5, -4, 1] * 2^100, g = [0, 2^-20, 2*2^-20, 3*2^-20].
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[std::size_t(3) * width] = 0x48u; // rank 0, z[3*2048]=2^100: 4
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -94))); // u[0] = 64
                        w.up.payload[std::size_t(1) * width * rank] = 0x38u; // s=1: +1 -> g=2^-20
                        w.up.payload[std::size_t(2) * width * rank] = 0x40u; // s=2: +2 -> g=2*2^-20
                        w.up.payload[std::size_t(3) * width * rank] = 0x44u; // s=3: +3 -> g=3*2^-20
                        for (int s : {1, 2, 3}) {
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * s * width,
                                f32_to_bf16(std::ldexp(1.F, -26)));
                        }
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            vals[std::size_t(tok) * w.total + 0 * width] = -2.F * std::ldexp(1.F, 100);
                            vals[std::size_t(tok) * w.total + 1 * width] = 5.F * std::ldexp(1.F, 100);
                            vals[std::size_t(tok) * w.total + 2 * width] = -4.F * std::ldexp(1.F, 100);
                            vals[std::size_t(tok) * w.total + 3 * width] = 1.F * std::ldexp(1.F, 100);
                        }
                        check_feature0("turn7-P1#4b quintic-4stream", w, vals, 0.0625);
                    }

                    // Turn 8 P1 #1: huge saturated DD logit (g_hi=2^140, g_lo=2^70 -> 0.25, NOT NaN).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0]                        = 0x48u; // rank 0: +4
                        w.down.payload[std::size_t(w.total) + 0] = 0x48u; // rank 1: +4
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 80)));
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2,
                            f32_to_bf16(std::ldexp(1.F, 10)));
                        w.up.payload[0] = 0x38u; // +1
                        w.up.payload[1] = 0x38u; // +1
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 60)));
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok)
                            vals[std::size_t(tok) * w.total + 0] = 1.F;
                        check_feature0("turn8-P1#1 saturated-dd-no-nan", w, vals, 0.25);
                    }

                    // Turn 8 P1 #2: near-zero SiLU quadratic term (SiLU(2^-60) + SiLU(-2^-60) = 2^-121).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0]                        = 0x48u; // rank 0: +4
                        w.down.payload[std::size_t(w.total) + 0] = 0xc8u; // rank 1: -4
                        for (int r : {0, 1}) {
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2 * r,
                                f32_to_bf16(std::ldexp(1.F, -60)));
                        }
                        w.up.payload[0] = 0x38u; // +1
                        w.up.payload[1] = 0x38u; // +1
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 121)));
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok)
                            vals[std::size_t(tok) * w.total + 0] = 1.F;
                        const double exp_v = 0.25 / (1.0 + std::exp(-1.0)); // 0.182764645
                        check_feature0("turn8-P1#2 silu-quadratic-near0", w, vals, exp_v);
                    }

                    // Turn 8 P1 #3: adjacent FP64 g_hi logits (g0=1+2^-52, g1=1, z=+-2^54 -> 0.196612).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0]                        = 0x48u; // rank 0: +4
                        w.down.payload[std::size_t(w.total) + 0] = 0x48u; // rank 1: +4
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 8)));
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2,
                            f32_to_bf16(std::ldexp(1.F, -44)));
                        w.up.payload[0]                         = 0x38u;
                        w.up.payload[1]                         = 0x38u;
                        w.up.payload[std::size_t(width) * rank] = 0x38u;
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, -62)));
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * width,
                            f32_to_bf16(std::ldexp(1.F, -62)));
                        upload_w(w);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            vals[std::size_t(tok) * w.total + 0]     = std::ldexp(1.F, 54);
                            vals[std::size_t(tok) * w.total + width] = -std::ldexp(1.F, 54);
                        }
                        const double p1 = 1.0 / (1.0 + std::exp(-1.0));
                        const double exp_v =
                            std::ldexp(1.0, 52) * p1 * (1.0 - p1) * std::ldexp(1.0, -52);
                        check_feature0("turn8-P1#3 adjacent-f64-logits", w, vals, exp_v);
                    }

                    // Turn 9 P1 #1: complementary-logit cancellation with unused or shared-anchor
                    // stream 0 (z=[0|1, C, C, -2C], g=[1|1.25, 1+2^-52, -(1+2^-52), 0]).
                    {
                        for (int variant = 0; variant < 3; ++variant) {
                            f::Weights w(f::Pattern::Zero, width, rank);
                            set_unit_scales(w);
                            // Down ranks 0 and 1 read stream 1 index 0 (total index = width).
                            w.down.payload[width]                        = 0x48u; // rank 0: +4
                            w.down.payload[std::size_t(w.total) + width] = 0x48u; // rank 1: +4
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 0,
                                f32_to_bf16(std::ldexp(1.F, 8)));
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2,
                                f32_to_bf16(std::ldexp(1.F, -44)));
                            // Up rows for feature 0 across streams 0..3:
                            // s=0: 1.0 (or 1.25 in variant 1), s=1: +(1+2^-52), s=2: -(1+2^-52), s=3: 0.
                            w.up.payload[0] = (variant == 1) ? 0x3au : 0x38u; // 1.25 or 1.0
                            w.up.payload[std::size_t(width) * rank + 0]     = 0x38u; // +1
                            w.up.payload[std::size_t(width) * rank + 1]     = 0x38u; // +1
                            w.up.payload[std::size_t(2 * width) * rank + 0] = 0xb8u; // -1
                            w.up.payload[std::size_t(2 * width) * rank + 1] = 0xb8u; // -1
                            for (int s = 0; s < 3; ++s) {
                                quantized_weight::detail::store_u16_le(
                                    w.up.payload, w.up.scale_plane_offset + 2 * (s * width),
                                    f32_to_bf16(std::ldexp(1.F, -62)));
                            }
                            upload_w(w);
                            std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                            for (int tok = 0; tok < f::Catalog; ++tok) {
                                const std::size_t base = std::size_t(tok) * w.total;
                                vals[base + 0]         = (variant == 2) ? 1.F : 0.F;
                                vals[base + width]     = std::ldexp(1.F, 54);
                                vals[base + 2 * width] = std::ldexp(1.F, 54);
                                vals[base + 3 * width] = -std::ldexp(1.F, 55);
                            }
                            const double exp_v =
                                (variant == 2) ? (0.25 / (1.0 + std::exp(-1.0))) : 0.0;
                            const std::string tag =
                                "turn9-P1#1 complementary-anchor-v" + std::to_string(variant);
                            check_feature0(tag.c_str(), w, vals, exp_v);
                        }
                    }

                    // Turn 10 P1: distant active stream (-1.25 or -0.75 with z=2^-30) must not
                    // pollute adjacent-logit cancellation (z=[2^-30, C, -C, 0], C=162*2^47,
                    // g=[-1.25|-0.75, 1+2^-51, 1, 0] -> ~0.49767396).
                    {
                        for (int variant = 0; variant < 2; ++variant) {
                            f::Weights w(f::Pattern::Zero, width, rank);
                            set_unit_scales(w);
                            w.down.payload[0]                        = 0x48u; // rank 0: +4
                            w.down.payload[std::size_t(w.total) + 0] = 0x48u; // rank 1: +4
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 0,
                                f32_to_bf16(std::ldexp(1.F, 92)));
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2,
                                f32_to_bf16(std::ldexp(1.F, 41)));
                            // s=0: -1.25 (0xbau) or -0.75 (0xb4u); s=1: (1, 1); s=2: (1, 0).
                            w.up.payload[0] = (variant == 0) ? 0xbau : 0xb4u;
                            w.up.payload[std::size_t(width) * rank + 0]     = 0x38u;
                            w.up.payload[std::size_t(width) * rank + 1]     = 0x38u;
                            w.up.payload[std::size_t(2 * width) * rank + 0] = 0x38u;
                            for (int s = 0; s < 3; ++s) {
                                quantized_weight::detail::store_u16_le(
                                    w.up.payload, w.up.scale_plane_offset + 2 * (s * width),
                                    f32_to_bf16(std::ldexp(1.F, -62)));
                            }
                            upload_w(w);
                            const float c_val = std::ldexp(162.F, 47);
                            std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                            for (int tok = 0; tok < f::Catalog; ++tok) {
                                const std::size_t base = std::size_t(tok) * w.total;
                                vals[base + 0]         = std::ldexp(1.F, -30);
                                vals[base + width]     = c_val;
                                vals[base + 2 * width] = -c_val;
                            }
                            const double p1 = 1.0 / (1.0 + std::exp(-1.0));
                            const double exp_v =
                                0.25 * double(c_val) * p1 * (1.0 - p1) * std::ldexp(1.0, -51);
                            const std::string tag =
                                "turn10-P1 distant-anchor-v" + std::to_string(variant);
                            check_feature0(tag.c_str(), w, vals, exp_v);
                        }
                    }

                    // Turn 11 P1: overlapping 2^-24 anchor neighborhoods (A = 1 - 2^-24,
                    // logits [A, 1+2^-51, 1, A] with z=[-C, +C, -C, +C], C=162*2^47 -> ~0.49767396),
                    // plus stream permutation and immediately-inside (1 - 2^-25) / outside
                    // (1 - 2^-23) radius variants.
                    {
                        const int perms[4][4] = {
                            {0, 1, 2, 3}, // exact Turn 11 ordering at boundary 1 - 2^-24
                            {2, 3, 1, 0}, // permuted streams at boundary 1 - 2^-24
                            {0, 1, 2, 3}, // immediately inside radius: A = 1 - 2^-25
                            {0, 1, 2, 3}, // immediately outside radius: A = 1 - 2^-23
                        };
                        const int r1_exp[4] = {-16, -16, -17, -15}; // delta = 2^-24, 2^-24, 2^-25, 2^-23
                        const float c_val   = std::ldexp(162.F, 47);
                        const double p1     = 1.0 / (1.0 + std::exp(-1.0));
                        const double exp_v =
                            0.25 * double(c_val) * p1 * (1.0 - p1) * std::ldexp(1.0, -51);
                        for (int variant = 0; variant < 4; ++variant) {
                            f::Weights w(f::Pattern::Zero, width, rank);
                            set_unit_scales(w);
                            // Three down ranks read stream 0 feature 1 (+2^54); stream 1 feature 1
                            // is -2^54 so feature 1 cancels to 0 with zero up weights.
                            w.down.payload[1]                        = 0x48u; // rank 0: +4
                            w.down.payload[std::size_t(w.total) + 1] = 0x48u; // rank 1: +4
                            w.down.payload[std::size_t(2 * w.total) + 1] = 0x48u; // rank 2: +4
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 0,
                                f32_to_bf16(std::ldexp(1.F, 8)));
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2,
                                f32_to_bf16(std::ldexp(1.F, r1_exp[variant])));
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 4,
                                f32_to_bf16(std::ldexp(1.F, -43)));
                            // Logical roles: 0 -> (1,-1,0) z=-C; 1 -> (1,0,1) z=+C;
                            //                2 -> (1,0,0)  z=-C; 3 -> (1,-1,0) z=+C.
                            const std::uint8_t up_w[4][3] = {
                                {0x38u, 0xb8u, 0x00u},
                                {0x38u, 0x00u, 0x38u},
                                {0x38u, 0x00u, 0x00u},
                                {0x38u, 0xb8u, 0x00u},
                            };
                            const float z_role[4] = {-c_val, c_val, -c_val, c_val};
                            for (int s = 0; s < 4; ++s) {
                                const int role = perms[variant][s];
                                for (int rk = 0; rk < 3; ++rk)
                                    w.up.payload[std::size_t(s * width) * rank + rk] =
                                        up_w[role][rk];
                                quantized_weight::detail::store_u16_le(
                                    w.up.payload, w.up.scale_plane_offset + 2 * (s * width),
                                    f32_to_bf16(std::ldexp(1.F, -62)));
                            }
                            upload_w(w);
                            std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                            for (int tok = 0; tok < f::Catalog; ++tok) {
                                const std::size_t base = std::size_t(tok) * w.total;
                                vals[base + 1]         = std::ldexp(1.F, 54);
                                vals[base + width + 1] = -std::ldexp(1.F, 54);
                                for (int s = 0; s < 4; ++s)
                                    vals[base + s * width] = z_role[perms[variant][s]];
                            }
                            const std::string tag =
                                "turn11-P1 connected-anchor-v" + std::to_string(variant);
                            check_feature0(tag.c_str(), w, vals, exp_v);
                        }
                    }

                    // Turn 12 P1: adjacent logits straddling |g|=0.5 (0.5+2^-51 vs 0.5, C=136*2^47
                    // -> ~0.49938289), plus sign-reversed (-0.5-2^-51 vs -0.5) and stream-permuted
                    // variants.
                    {
                        const float c_val = std::ldexp(136.F, 47);
                        const double ph   = 1.0 / (1.0 + std::exp(-0.5));
                        const double exp_v =
                            0.25 * double(c_val) * ph * (1.0 - ph) * std::ldexp(1.0, -51);
                        // Variant 0: s0=(+C, +0.5+2^-51), s1=(-C, +0.5)
                        // Variant 1: sign-reversed s0=(-C, -0.5-2^-51), s1=(+C, -0.5)
                        // Variant 2: stream-permuted s2=(-C, +0.5), s3=(+C, +0.5+2^-51)
                        // Variant 3: complementary across 0.5: s0=(+C, +0.5+2^-51),
                        //            s1=(+C, -0.5), s2=(-2C, 0) -> same diff +0.49938289
                        for (int variant = 0; variant < 4; ++variant) {
                            f::Weights w(f::Pattern::Zero, width, rank);
                            set_unit_scales(w);
                            w.down.payload[1]                        = 0x48u; // rank 0: +4
                            w.down.payload[std::size_t(w.total) + 1] = 0x48u; // rank 1: +4
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 0,
                                f32_to_bf16(std::ldexp(1.F, 7))); // u0 = 2^61 -> 0.5
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2,
                                f32_to_bf16(std::ldexp(1.F, -43))); // u1 = 2^11 -> 2^-51
                            std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                            const int s_hi = (variant == 2) ? 3 : 0;
                            const int s_lo = (variant == 2) ? 2 : 1;
                            const bool neg_hi = (variant == 1);
                            const bool neg_lo = (variant == 1 || variant == 3);
                            w.up.payload[std::size_t(s_hi * width) * rank + 0] =
                                neg_hi ? 0xb8u : 0x38u;
                            w.up.payload[std::size_t(s_hi * width) * rank + 1] =
                                neg_hi ? 0xb8u : 0x38u;
                            w.up.payload[std::size_t(s_lo * width) * rank + 0] =
                                neg_lo ? 0xb8u : 0x38u;
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * (s_hi * width),
                                f32_to_bf16(std::ldexp(1.F, -62)));
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * (s_lo * width),
                                f32_to_bf16(std::ldexp(1.F, -62)));
                            upload_w(w);
                            for (int tok = 0; tok < f::Catalog; ++tok) {
                                const std::size_t base = std::size_t(tok) * w.total;
                                vals[base + 1]         = std::ldexp(1.F, 54);
                                vals[base + width + 1] = -std::ldexp(1.F, 54);
                                if (variant == 1) {
                                    vals[base + s_hi * width] = -c_val;
                                    vals[base + s_lo * width] = c_val;
                                } else if (variant == 3) {
                                    vals[base + s_hi * width] = c_val;
                                    vals[base + s_lo * width] = c_val;
                                    vals[base + 2 * width]    = -2.F * c_val;
                                } else {
                                    vals[base + s_hi * width] = c_val;
                                    vals[base + s_lo * width] = -c_val;
                                }
                            }
                            const std::string tag =
                                "turn12-P1 half-boundary-v" + std::to_string(variant);
                            check_feature0(tag.c_str(), w, vals, exp_v);
                        }
                    }

                    // Turn 13 P1: three-stream cancellation across a multi-stream component
                    // {B-R, B} and a nearby singleton {B+R+2^-54} inside |g|<=0.5 (B=0.4375,
                    // R=2^-24, C=168*2^47, z=[+C, -2C, +C, 0] -> ~-0.9998 -> BF16 -1.0).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[1]                            = 0x48u; // rank 0: +4
                        w.down.payload[std::size_t(w.total) + 1]     = 0x48u; // rank 1: +4
                        w.down.payload[std::size_t(2 * w.total) + 1] = 0x48u; // rank 2: +4
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 8))); // u0 = 2^62
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2,
                            f32_to_bf16(std::ldexp(1.F, -15))); // u1 = 2^39
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 4,
                            f32_to_bf16(std::ldexp(1.F, -43))); // u2 = 2^11
                        // FP8 E4M3 codes: 0.875=0x36, +1=0x38, -1=0xb8, +0.25=0x28.
                        const std::uint8_t up_w[3][3] = {
                            {0x36u, 0xb8u, 0x00u}, // s=0: B - R
                            {0x36u, 0x00u, 0x00u}, // s=1: B
                            {0x36u, 0x38u, 0x28u}, // s=2: B + R + 2^-54
                        };
                        for (int s = 0; s < 3; ++s) {
                            for (int rk = 0; rk < 3; ++rk)
                                w.up.payload[std::size_t(s * width) * rank + rk] = up_w[s][rk];
                            quantized_weight::detail::store_u16_le(
                                w.up.payload, w.up.scale_plane_offset + 2 * (s * width),
                                f32_to_bf16(std::ldexp(1.F, -63)));
                        }
                        upload_w(w);
                        const float c_val = std::ldexp(168.F, 47);
                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            const std::size_t base = std::size_t(tok) * w.total;
                            vals[base + 1]         = std::ldexp(1.F, 54);
                            vals[base + width + 1] = -std::ldexp(1.F, 54);
                            vals[base + 0 * width] = c_val;
                            vals[base + 1 * width] = -2.F * c_val;
                            vals[base + 2 * width] = c_val;
                        }
                        check_feature0("turn13-P1 poly-anchored-3stream", w, vals, -0.9998210295);
                    }

                    // Turn 14 P1: three-stream cancellation across separate components at center
                    // 0.5 (Case A: C=211*2^47, W=1, D=6.5 -> +0.99996756 / BF16 +1.0) and 0.75
                    // (Case B: C=215*2^47, W=1.5, D=3 -> -1.00052864 / BF16 -1.0).
                    {
                        struct Case14 {
                            const char* label;
                            float c_mant;
                            std::uint8_t w_code; // FP8 E4M3: 1.0=0x38, 1.5=0x3c
                            std::uint8_t d_code; // FP8 E4M3: 6.5=0x4d, 3.0=0x44
                            double exp_v;
                        };
                        // Verify FP8 E4M3 encodings: 6.5 = 2^2 * (1 + 5/8) -> exp=2+7=9 (0x48) | 5 = 0x4d;
                        // 3.0 = 2^1 * (1 + 4/8) -> exp=1+7=8 (0x40) | 4 = 0x44.
                        const Case14 cases14[2] = {
                            {"turn14-P1 caseA-center-0.5", 211.F, 0x38u, 0x4du, 0.99996756},
                            {"turn14-P1 caseB-center-0.75", 215.F, 0x3cu, 0x44u, -1.00052864},
                        };
                        for (const auto& tc : cases14) {
                            f::Weights w(f::Pattern::Zero, width, rank);
                            set_unit_scales(w);
                            w.down.payload[1]                            = 0x48u; // rank 0: +4
                            w.down.payload[std::size_t(w.total) + 1]     = 0x48u; // rank 1: +4
                            w.down.payload[std::size_t(2 * w.total) + 1] = 0x48u; // rank 2: +4
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 0,
                                f32_to_bf16(std::ldexp(1.F, 8))); // u0 = 2^62
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 2,
                                f32_to_bf16(std::ldexp(1.F, -15))); // u1 = 2^39
                            quantized_weight::detail::store_u16_le(
                                w.down.payload, w.down.scale_plane_offset + 4,
                                f32_to_bf16(std::ldexp(1.F, -43))); // u2 = 2^11
                            const std::uint8_t up_w[3][3] = {
                                {tc.w_code, 0xb8u, 0x00u},
                                {tc.w_code, 0x00u, 0x00u},
                                {tc.w_code, 0x38u, tc.d_code},
                            };
                            for (int s = 0; s < 3; ++s) {
                                for (int rk = 0; rk < 3; ++rk)
                                    w.up.payload[std::size_t(s * width) * rank + rk] = up_w[s][rk];
                                quantized_weight::detail::store_u16_le(
                                    w.up.payload, w.up.scale_plane_offset + 2 * (s * width),
                                    f32_to_bf16(std::ldexp(1.F, -63)));
                            }
                            upload_w(w);
                            const float c_val = std::ldexp(tc.c_mant, 47);
                            std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                            for (int tok = 0; tok < f::Catalog; ++tok) {
                                const std::size_t base = std::size_t(tok) * w.total;
                                vals[base + 1]         = std::ldexp(1.F, 54);
                                vals[base + width + 1] = -std::ldexp(1.F, 54);
                                vals[base + 0 * width] = c_val;
                                vals[base + 1 * width] = -2.F * c_val;
                                vals[base + 2 * width] = c_val;
                            }
                            check_feature0(tc.label, w, vals, tc.exp_v);
                        }
                    }

                    // Turn 18 P1 #2: HMMA.884 16-element inner alignment truncation in FP64-outer
                    // down projection (z[0]=1 w=1, z[1..15]=255*2^-22 w=2^-9, z[16]=188*2^-14
                    // w=1/64, z[2048]=-1 w=1, z[2064]=-188*2^-14 w=0, dn_scale=2^19, up[0,0]=1,
                    // up_scale[0]=1/32 -> exact feature 0 = 0.0443402661, NOT 0.0439453125).
                    {
                        f::Weights w(f::Pattern::Zero, width, rank);
                        set_unit_scales(w);
                        w.down.payload[0] = 0x38u; // 1.0
                        for (int j = 1; j <= 15; ++j) w.down.payload[j] = 0x01u; // 2^-9
                        w.down.payload[16]    = 0x08u; // 1/64
                        w.down.payload[width] = 0x38u; // 1.0 at index 2048
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 0,
                            f32_to_bf16(std::ldexp(1.F, 19)));
                        w.up.payload[0] = 0x38u; // 1.0
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 0, f32_to_bf16(1.F / 32.F));
                        upload_w(w);

                        const float small_z = 255.F * std::ldexp(1.F, -22);
                        const float med_z   = 188.F * std::ldexp(1.F, -14);
                        const double dot =
                            (1.0 + 15.0 * double(small_z) * std::ldexp(1.0, -9) +
                             double(med_z) * (1.0 / 64.0) - 1.0) *
                            0.25 * std::ldexp(1.0, 19);
                        const double u0 = dot / (1.0 + std::exp(-dot));
                        const double g0 = u0 * (1.0 / 32.0);
                        const double p0 = 1.0 / (1.0 + std::exp(-g0));
                        std::vector<double> ref_col(std::size_t(width), 0.0);
                        ref_col[0] = 0.25 * (p0 * 1.0 + 0.5 * (-1.0));
                        for (int j = 1; j <= 15; ++j) ref_col[j] = 0.25 * 0.5 * double(small_z);

                        std::vector<float> vals(std::size_t(w.total) * f::Catalog, 0.F);
                        for (int tok = 0; tok < f::Catalog; ++tok) {
                            const std::size_t base = std::size_t(tok) * w.total;
                            vals[base + 0]         = 1.F;
                            for (int j = 1; j <= 15; ++j) vals[base + j] = small_z;
                            vals[base + 16]         = med_z;
                            vals[base + width + 0]  = -1.F;
                            vals[base + width + 16] = -med_z;
                        }
                        for (int m : {1, 2, 4, 16, 33, 1025}) {
                            f::Fixture fixture(w, m, true, A16Only);
                            fixture.upload(vals, e.stream());
                            fixture.invoke(e);
                            cuda_synchronize(e.stream());
                            const auto actual =
                                from_device_bf16(fixture.x.data, std::size_t(width) * m);
                            for (int c = 0; c < m; ++c) {
                                const auto col =
                                    std::span(actual).subspan(std::size_t(c) * width, width);
                                if (verify_reduction("HC turn18-P1#2 hmma-align M=" +
                                                         std::to_string(m) +
                                                         " col=" + std::to_string(c),
                                                     col, ref_col, kMixOutput) != 0) {
                                    std::cerr << "HC turn18-P1#2 hmma-align M=" << m << " col=" << c
                                              << " got=" << col[0] << " expected=" << ref_col[0]
                                              << "\n";
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});

            // Turn 18 P2 #4: partial second prefill chunk (M=4097, M=4099) with distinct chunk-0
            // vs tail-token inputs and forced DD alignment refinement in the tail (tests nonzero
            // tok_offset, single-token tail, odd collapse CTA, and chunk-scratch reuse).
            suite.add(
                "block-mix/fp8/h2048/turn18-partial-second-chunk",
                [=] {
                    auto e     = cuda_environment().context.execution_view();
                    int failed = 0;
                    f::Weights w(f::Pattern::Zero, width, rank);
                    for (int r = 0; r < rank; ++r) {
                        quantized_weight::detail::store_u16_le(
                            w.down.payload, w.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                    }
                    for (int r = 0; r < w.total; ++r) {
                        quantized_weight::detail::store_u16_le(
                            w.up.payload, w.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                    }
                    w.down.payload[0] = 0x38u; // 1.0
                    for (int j = 1; j <= 15; ++j) w.down.payload[j] = 0x01u; // 2^-9
                    w.down.payload[16]    = 0x08u; // 1/64
                    w.down.payload[width] = 0x38u; // 1.0 at index 2048
                    quantized_weight::detail::store_u16_le(
                        w.down.payload, w.down.scale_plane_offset + 0,
                        f32_to_bf16(std::ldexp(1.F, 19)));
                    w.up.payload[0] = 0x38u; // 1.0
                    quantized_weight::detail::store_u16_le(
                        w.up.payload, w.up.scale_plane_offset + 0, f32_to_bf16(1.F / 32.F));
                    w.dd.copy_from_host(w.down.payload.data(), w.dd.bytes());
                    w.du.copy_from_host(w.up.payload.data(), w.du.bytes());

                    const float small_z = 255.F * std::ldexp(1.F, -22);
                    const float med_z   = 188.F * std::ldexp(1.F, -14);
                    const double dot =
                        (1.0 + 15.0 * double(small_z) * std::ldexp(1.0, -9) +
                         double(med_z) * (1.0 / 64.0) - 1.0) *
                        0.25 * std::ldexp(1.0, 19);
                    const double u0 = dot / (1.0 + std::exp(-dot));
                    const double p0 = 1.0 / (1.0 + std::exp(-(u0 * (1.0 / 32.0))));
                    std::vector<double> ref_col(std::size_t(width), 0.0);
                    ref_col[0] = 0.25 * (p0 * 1.0 + 0.5 * (-1.0));
                    for (int j = 1; j <= 15; ++j) ref_col[j] = 0.25 * 0.5 * double(small_z);

                    const double benign_dot = 2.0 * 0.25 * std::ldexp(1.0, 19);
                    const double benign_u0  = benign_dot / (1.0 + std::exp(-benign_dot));
                    const double benign_p0 =
                        1.0 / (1.0 + std::exp(-(benign_u0 * (1.0 / 32.0))));
                    std::vector<double> benign_ref(std::size_t(width), 0.0);
                    benign_ref[0] = 0.25 * (benign_p0 * 2.0);
                    const std::uint16_t b_zero  = f32_to_bf16(0.F);
                    const std::uint16_t b_one   = f32_to_bf16(1.F);
                    const std::uint16_t b_mone  = f32_to_bf16(-1.F);
                    const std::uint16_t b_two   = f32_to_bf16(2.F);
                    const std::uint16_t b_small = f32_to_bf16(small_z);
                    const std::uint16_t b_med   = f32_to_bf16(med_z);
                    const std::uint16_t b_mmed  = f32_to_bf16(-med_z);

                    for (int m : {4097, 4099}) {
                        f::Fixture fixture(w, m, true, A16Only);
                        std::vector<std::uint16_t> zwords(std::size_t(w.total) * m, b_zero);
                        for (int tok = 0; tok < 4096; ++tok) {
                            zwords[std::size_t(tok) * w.total + 0] = b_two;
                        }
                        for (int tok = 4096; tok < m; ++tok) {
                            const std::size_t base = std::size_t(tok) * w.total;
                            if (tok == m - 1) {
                                zwords[base + 0] = b_one;
                                for (int j = 1; j <= 15; ++j) zwords[base + j] = b_small;
                                zwords[base + 16]         = b_med;
                                zwords[base + width + 0]  = b_mone;
                                zwords[base + width + 16] = b_mmed;
                            } else {
                                zwords[base + 0] = b_two;
                                zwords[base + 2] = f32_to_bf16(static_cast<float>(tok - 4095));
                            }
                        }
                        fixture.dz.copy_from_host(zwords.data(), zwords.size() * 2);
                        fixture.invoke(e);
                        cuda_synchronize(e.stream());
                        const auto actual =
                            from_device_bf16(fixture.x.data, std::size_t(width) * m);
                        for (int c : {0, 4095}) {
                            const auto col =
                                std::span(actual).subspan(std::size_t(c) * width, width);
                            if (verify_reduction("HC turn18-P2#4 chunk0 M=" + std::to_string(m) +
                                                     " col=" + std::to_string(c),
                                                 col, benign_ref, kMixOutput) != 0) {
                                ++failed;
                                break;
                            }
                        }
                        for (int c = 4096; c < m; ++c) {
                            const auto col =
                                std::span(actual).subspan(std::size_t(c) * width, width);
                            if (c == m - 1) {
                                if (verify_reduction("HC turn18-P2#4 tail-dd M=" +
                                                         std::to_string(m) +
                                                         " col=" + std::to_string(c),
                                                     col, ref_col, kMixOutput) != 0) {
                                    ++failed;
                                    break;
                                }
                            } else {
                                auto tail_ref = benign_ref;
                                tail_ref[2]   = 0.25 * 0.5 * double(c - 4095);
                                if (verify_reduction("HC turn18-P2#4 tail-distinct M=" +
                                                         std::to_string(m) +
                                                         " col=" + std::to_string(c),
                                                     col, tail_ref, kMixOutput) != 0) {
                                    ++failed;
                                    break;
                                }
                            }
                        }
                    }
                    return failed;
                },
                {{"format", "fp8"}, {"width", "2048"}});
        }
    }
}
} // namespace ninfer::test::hc
