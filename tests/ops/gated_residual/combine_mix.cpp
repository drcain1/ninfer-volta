#include "support.h"
#include "mix/fp8/support.h"
#include "mix/bf16/support.h"
#include "core/platform.h"
#include "core/decode_graph.h"

namespace ninfer::test::hc {
namespace {
template <class T>
std::vector<T> repeat_catalog(const std::vector<T>& values, int count, int columns) {
    const auto stride = values.size() / count;
    std::vector<T> repeated(std::size_t(columns) * stride);
    for (int start = 0; start < columns; start += count)
        std::copy_n(values.begin(), std::min(count, columns - start) * stride,
                    repeated.begin() + start * stride);
    return repeated;
}

std::vector<float> normalized_words(const Reference& norm) {
    std::vector<float> z(norm.normalized.size());
    std::transform(norm.normalized.begin(), norm.normalized.end(), z.begin(),
                   [](double v) { return bf16_to_f32(rounded_word(v)); });
    return z;
}

struct FusedCase {
    int m;
    bool unit, final, alias;
    ops::LinearPolicy policy;
    bool mixed = false;
};

int fp8_case(mix::fp8::Weights& weights, const Fixture& catalog, const Reference& norm,
             const mix::fp8::Ref& reference, FusedCase c, bool exact_output = false) {
    namespace f   = mix::fp8;
    const int h   = weights.width;
    auto e        = cuda_environment().context.execution_view();
    auto w        = weights.bound;
    w.down.policy = c.policy;
    w.up.policy   = c.mixed ? (c.policy == ops::LinearPolicy::A16Only ? ops::LinearPolicy::AllowA8
                                                                      : ops::LinearPolicy::A16Only)
                            : c.policy;
    const ops::HcFp8FinalMixWeights final{w.down, w.up};
    const auto bytes = c.final ? ops::hc_combine_norm_mix_workspace_capacity_bytes(final, c.m, c.m)
                               : ops::hc_combine_norm_mix_workspace_capacity_bytes(w, c.m, c.m);
    f::Fixture v(weights, c.m, c.final, c.policy, w.up.policy);
    GuardedDeviceBuffer scratch(bytes), residual(c.alias ? 0 : v.dz.bytes());
    MemoryArena arena(scratch.span());
    auto b = repeat_catalog(bf16_words(catalog.block), f::Catalog, c.m);
    auto j = repeat_catalog(catalog.injection, f::Catalog, c.m);
    GuardedDeviceBuffer db(b.size() * 2), dj(j.size() * 4);
    db.copy_from_host(b.data(), db.bytes());
    dj.copy_from_host(j.data(), dj.bytes());
    Tensor block(db.span(), DType::BF16, {h, c.m}), previous(dj.span(), DType::FP32, {4, c.m});
    Tensor updated(c.alias ? v.dz.span() : residual.span(), DType::BF16, {h, 4, c.m});
    v.upload(catalog.h, e.stream());
    const auto invoke = [&] {
        if (c.unit && c.final)
            ops::hc_combine_norm_mix(v.z, block, catalog.tw, catalog.epsilon, final, arena, updated,
                                     v.x, e);
        else if (c.unit)
            ops::hc_combine_norm_mix(v.z, block, catalog.tw, catalog.epsilon, w, arena, updated,
                                     v.x, v.j, e);
        else if (c.final)
            ops::hc_combine_norm_mix(v.z, block, previous, catalog.tw, catalog.epsilon, final,
                                     arena, updated, v.x, e);
        else
            ops::hc_combine_norm_mix(v.z, block, previous, catalog.tw, catalog.epsilon, w, arena,
                                     updated, v.x, v.j, e);
    };
    if (c.m == 3 || c.m == 48 || c.m == 513 || c.m == 4096) {
        DecodeGraphDefinition definition;
        definition.capture(e.stream(), invoke);
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        graph.launch(e.stream());
        cuda_synchronize(e.stream());
        if (c.alias) v.upload(catalog.h, e.stream());
        cuda_check(cudaMemsetAsync(scratch.data(), 0xa5, scratch.bytes(), e.stream()),
                   "replace fused scratch");
        graph.launch(e.stream());
        cuda_synchronize(e.stream());
    } else {
        invoke();
        cuda_synchronize(e.stream());
    }
    int failed = v.check({}, reference, "fused FP8 M=" + std::to_string(c.m), !c.alias);
    if (exact_output) {
        std::vector<std::uint16_t> words(reference.output.size());
        std::transform(reference.output.begin(), reference.output.end(), words.begin(),
                       rounded_word);
        const auto expected = repeat_catalog(words, f::Catalog, c.m);
        failed += verify_exact("BF16 normalization before mix",
                               from_device<std::uint16_t>(v.x.data, expected.size()), expected);
    }
    const auto expected = repeat_catalog(norm.residual_words, f::Catalog, c.m);
    failed += verify_exact("fused residual",
                           from_device<std::uint16_t>(updated.data, expected.size()), expected);
    return failed + (arena.used() != 0) + scratch.verify_guards("fused workspace") +
           residual.verify_guards("updated residual");
}
} // namespace

void add_combine_mix_cases(OpSuite& suite) {
    using namespace mix::fp8;
    using enum ops::LinearPolicy;
#if NINFER_TARGET_RTX5090
    constexpr int widths[]{2048, 5120};
#else
    constexpr int widths[]{2048};
#endif
    for (int width : widths) {
#if NINFER_TARGET_SPARK
        const std::vector<int> extent{1, 3, 4, 5, 47, 48, 128, 129, 513, 4096};
#else
        const std::vector<int> extent =
            width == 5120 ? std::vector<int>{3, 33}
                          : std::vector<int>{1,  2,  3,   4,   5,   6,   8,   9,    16,   32,
                                             33, 64, 128, 129, 256, 512, 513, 1024, 4096, 8192};
#endif
        for (bool unit : {false, true}) {
            std::vector<OpCase> ids;
            std::vector<FusedCase> cases;
            for (int m : extent)
                for (bool final : {false, true})
                    for (auto policy : {AllowA8, A16Only})
                        for (bool alias : {false, true}) {
                            cases.push_back({m, unit, final, alias, policy});
                            ids.push_back({"combine-norm-mix/fp8/h" + std::to_string(width) +
                                               (unit ? "/unit" : "/weighted") +
                                               (final ? "/final" : "/block") +
                                               (policy == AllowA8 ? "/a8" : "/a16") +
                                               (alias ? "/alias" : "/disjoint") + "/m" +
                                               std::to_string(m),
                                           {{"width", std::to_string(width)},
                                            {"format", "fp8"},
                                            {"suite", "fused"}}});
                        }
            if (width == 2048 && !unit) {
                for (auto down : {AllowA8, A16Only})
                    for (int m : {3, 33, 65, 513}) {
                        cases.push_back({m, false, false, true, down, true});
                        ids.push_back({"combine-norm-mix/fp8/h2048/mixed/" +
                                           std::string(down == AllowA8 ? "a8-a16" : "a16-a8") +
                                           "/m" + std::to_string(m),
                                       {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}}});
                    }
            }
            suite.add(std::move(ids), [=](auto selected) {
                mix::fp8::Weights weights(mix::fp8::Pattern::Dense, width, width / 8);
                hc::Fixture catalog(unit ? Form::AddNorm : Form::CombineNorm, Catalog, false,
                                    width);
                catalog.set(hc::Pattern::Random);
                catalog.upload(cuda_environment().context.execution_view().stream());
                const auto norm = reference(catalog);
                auto mix_ref    = mix::fp8::reference(weights, normalized_words(norm));
                int failed      = 0;
                for (auto i : selected)
                    failed += fp8_case(weights, catalog, norm, mix_ref, cases[i]);
                return failed;
            });
        }
    }
    suite.add("combine-norm-mix/fp8/normalized-word",
              [] {
                  // Zero up weights give exactly 1/2 gates. The first two rounded streams
                  // nearly cancel, making omission of the normalized BF16 cast observable.
                  mix::fp8::Weights w(mix::fp8::Pattern::Zero, 2048, 256);
                  hc::Fixture n(Form::CombineNorm, Catalog, false, 2048);
                  n.set(hc::Pattern::Gain);
                  std::fill_n(n.weight.begin() + 2048, 2048, -2.F);
                  std::fill(n.weight.begin() + 4096, n.weight.end(), -1.F);
                  n.upload(cuda_environment().context.execution_view().stream());
                  const auto norm = reference(n);
                  const auto ref  = mix::fp8::reference(w, normalized_words(norm));
                  int failed      = 0;
                  for (int m : {1, 16, 513})
                      failed += fp8_case(w, n, norm, ref, {m, false, false, true, AllowA8}, true);
                  return failed;
              },
              {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    for (auto pattern : {hc::Pattern::Midpoint, hc::Pattern::Zero}) {
        suite.add("combine-norm-mix/fp8/" +
                      std::string(pattern == hc::Pattern::Zero ? "zero" : "midpoint"),
                  [=] {
                      mix::fp8::Weights weights(mix::fp8::Pattern::Dense, 2048, 256);
                      hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
                      catalog.set(pattern);
                      catalog.upload(cuda_environment().context.execution_view().stream());
                      const auto norm = reference(catalog);
                      const auto ref  = mix::fp8::reference(weights, normalized_words(norm));
                      int failed      = 0;
                      for (int m : {1, 16, 513})
                          failed += fp8_case(weights, catalog, norm, ref,
                                             {m, false, false, true, AllowA8});
                      return failed;
                  },
                  {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    }
    suite.add(
        "combine-norm-mix/fp8/scaled64-boundary",
        [] {
            mix::fp8::Weights weights(mix::fp8::Pattern::Dense, 2048, 256);
            int failed = 0;
            for (float gain : {1.F / 1048576.F, 1.F / 67108864.F, 2048.F}) {
                hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
                catalog.set(hc::Pattern::Random);
                // Put adversarial gain on a subset of channels so normal + boundary values coexist.
                for (int c = 0; c < 8192; c += 257) catalog.weight[c] = gain;
                catalog.upload(cuda_environment().context.execution_view().stream());
                const auto norm = reference(catalog);
                const auto ref  = mix::fp8::reference(weights, normalized_words(norm));
                for (int m : {4, 8, 16, 33})
                    failed += fp8_case(weights, catalog, norm, ref,
                                       {m, false, false, true, AllowA8});
            }
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/scaled64-cancellation",
        [] {
            // Exact-conversion split-K cancellation through fused combine-norm + HC down/up:
            // RMS=1.0 on stream 0 with weight = (1+gain) produces exact BF16 words
            // z_norm[0]=16 (0x4180), z_norm[512]=0x3401, z_norm[1024]=-16 (0xc180).
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            weights.down.payload[0]    = 0x38u; // +1.0 E4M3
            weights.down.payload[512]  = 0x38u;
            weights.down.payload[1024] = 0x38u;
            quantized_weight::detail::store_u16_le(weights.down.payload,
                                                   weights.down.scale_plane_offset,
                                                   f32_to_bf16(std::ldexp(1.F, 25)));
            weights.up.payload[0] = 0x38u;
            quantized_weight::detail::store_u16_le(weights.up.payload,
                                                   weights.up.scale_plane_offset,
                                                   f32_to_bf16(1.F));
            for (int k : {0, 512, 1024})
                weights.wd[k] = quantized_weight::logical_weight_fp64(weights.down, 0, k);
            weights.wu[0] = quantized_weight::logical_weight_fp64(weights.up, 0, 0);
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());

            hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
            catalog.set(hc::Pattern::Zero);
            catalog.epsilon = 1e-12F;
            std::fill(catalog.h.begin(), catalog.h.end(), 1.F);
            for (int c = 0; c < Catalog; ++c) {
                const std::size_t base = std::size_t(c) * 8192;
                // Keep sum(h^2) on stream 0 exactly 2048 (+ 2^-46) so inv_rms == 1.0:
                // replace 4 unit entries (1,2,3,512) with (2, 0, 0, 0x3401): 4+0+0 == 1+1+1+1.
                catalog.h[base + 1]    = 2.F;
                catalog.h[base + 2]    = 0.F;
                catalog.h[base + 3]    = 0.F;
                catalog.h[base + 512]  = bf16_to_f32(0x3401u);
                catalog.h[base + 1024] = -1.F;
            }
            std::fill(catalog.weight.begin(), catalog.weight.end(), 0.F);
            // Grouped RMSNorm applies (1.0 + weight), so weight=15 gives scale 16 and weight=0
            // preserves h[512] = 0x3401 verbatim.
            catalog.weight[0]    = 15.F;
            catalog.weight[512]  = 0.F;
            catalog.weight[1024] = 15.F;
            catalog.upload(cuda_environment().context.execution_view().stream());
            const auto norm = reference(catalog);
            if (rounded_word(norm.normalized[0]) != 0x4180u ||
                rounded_word(norm.normalized[512]) != 0x3401u ||
                rounded_word(norm.normalized[1024]) != 0xc180u) {
                std::cerr << "combine-norm-mix/fp8/scaled64-cancellation fixture mismatch: "
                          << std::hex << rounded_word(norm.normalized[0]) << ' '
                          << rounded_word(norm.normalized[512]) << ' '
                          << rounded_word(norm.normalized[1024]) << std::dec << '\n';
                return 1;
            }
            const auto ref = mix::fp8::reference(weights, normalized_words(norm));
            int failed     = 0;
            for (int m : {4, 16})
                failed += fp8_case(weights, catalog, norm, ref, {m, false, false, true, A16Only});
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/repeated-chunk-amplification",
        [] {
            // Repeated 16-element intra-chunk cancellation across K=8192 with large up_scale:
            // k%16==0: (+1 * 448), k%16==4,8: (2^-18 * 3.75), k%16==12: (-1 * 448),
            // down scale = 1/8, up[s,0] = 1.0 with up_scale = 4096 -> sigmoid(~0.938) ~= 0.719
            // (vs 0.5 if chunk-boundary peak_acc misses the intra-chunk cancellation).
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            for (int k = 0; k < 8192; k += 16) {
                weights.down.payload[k + 0]  = 0x7eu; // 448.0 E4M3
                weights.down.payload[k + 4]  = 0x47u; // 3.75 E4M3
                weights.down.payload[k + 8]  = 0x47u; // 3.75 E4M3
                weights.down.payload[k + 12] = 0x7eu; // 448.0 E4M3
            }
            quantized_weight::detail::store_u16_le(weights.down.payload,
                                                   weights.down.scale_plane_offset,
                                                   f32_to_bf16(0.125F));
            // Turn 3 P2 #8: use up weight 0x38 (1.0) across all 4 streams (logit ~= 0.938,
            // sigmoid ~= 0.719 vs 0.500 on cancellation) and check exact output feature 0.
            for (int s = 0; s < 4; ++s) {
                const int up_r = s * 2048 + 0;
                weights.up.payload[std::size_t(up_r) * 256 + 0] = 0x38u; // 1.0 E4M3
                quantized_weight::detail::store_u16_le(weights.up.payload,
                                                       weights.up.scale_plane_offset + 2 * up_r,
                                                       f32_to_bf16(4096.F));
                weights.wu[std::size_t(up_r) * 256 + 0] =
                    quantized_weight::logical_weight_fp64(weights.up, up_r, 0);
            }
            for (int k = 0; k < 8192; ++k)
                weights.wd[k] = quantized_weight::logical_weight_fp64(weights.down, 0, k);
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());

            hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
            catalog.set(hc::Pattern::Zero);
            catalog.epsilon = 1e-12F;
            const float tiny18 = std::ldexp(1.F, -18);
            for (int c = 0; c < Catalog; ++c) {
                for (int s = 0; s < 4; ++s) {
                    const std::size_t sbase = (std::size_t(c) * 4 + s) * 2048;
                    for (int d = 0; d < 2048; d += 16) {
                        // Sum of squares per 16 elems = 1+4+4+4+1+1+1 = 16 -> exact RMS=1.0.
                        catalog.h[sbase + d + 0]  = 1.F;
                        catalog.h[sbase + d + 1]  = 2.F;
                        catalog.h[sbase + d + 2]  = 2.F;
                        catalog.h[sbase + d + 3]  = 2.F;
                        catalog.h[sbase + d + 4]  = tiny18;
                        catalog.h[sbase + d + 5]  = 1.F;
                        catalog.h[sbase + d + 6]  = 1.F;
                        catalog.h[sbase + d + 8]  = tiny18;
                        catalog.h[sbase + d + 12] = -1.F;
                    }
                }
            }
            std::fill(catalog.weight.begin(), catalog.weight.end(), 0.F);
            catalog.upload(cuda_environment().context.execution_view().stream());
            const auto norm = reference(catalog);
            if (rounded_word(norm.normalized[0]) != f32_to_bf16(1.F) ||
                rounded_word(norm.normalized[4]) != f32_to_bf16(tiny18) ||
                rounded_word(norm.normalized[12]) != f32_to_bf16(-1.F)) {
                std::cerr << "combine-norm-mix/fp8/repeated-chunk-amplification fixture mismatch\n";
                return 1;
            }
            const auto ref = mix::fp8::reference(weights, normalized_words(norm));
            if (std::fabs(ref.output[0] - 0.7186) > 0.01) {
                std::cerr << "combine-norm-mix/fp8/repeated-chunk-amplification reference sanity "
                             "failed: ref[0]="
                          << ref.output[0] << '\n';
                return 1;
            }
            int failed = 0;
            for (int m : {4, 16})
                failed += fp8_case(weights, catalog, norm, ref, {m, false, false, true, A16Only},
                                   /*exact_output=*/true);
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/aggregate-256-rank-amplification",
        [] {
            // Turn 3 P1 #2 Counterexample through fused combine-norm + hc_up_hmma_fused:
            // z_norm[0]=1, z_norm[1..512]=2^-32, all 256 down ranks w[1..512]=448 scale=1,
            // up row 0 all 256 weights=448 scale=3/16 -> feature 0 ~= 0.133957 (not 0.125).
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            for (int r = 0; r < 256; ++r) {
                for (int k = 1; k <= 512; ++k)
                    weights.down.payload[std::size_t(r) * 8192 + k] = 0x7eu; // 448.0
                quantized_weight::detail::store_u16_le(
                    weights.down.payload, weights.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                for (int k = 1; k <= 512; ++k)
                    weights.wd[std::size_t(r) * 8192 + k] =
                        quantized_weight::logical_weight_fp64(weights.down, r, k);
            }
            for (int r = 0; r < 256; ++r)
                weights.up.payload[std::size_t(0) * 256 + r] = 0x7eu; // 448.0
            for (int row = 0; row < 8192; ++row) {
                quantized_weight::detail::store_u16_le(
                    weights.up.payload, weights.up.scale_plane_offset + 2 * row,
                    f32_to_bf16(0.1875F));
            }
            for (int r = 0; r < 256; ++r)
                weights.wu[std::size_t(0) * 256 + r] =
                    quantized_weight::logical_weight_fp64(weights.up, 0, r);
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());

            hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
            catalog.set(hc::Pattern::Zero);
            catalog.epsilon    = 1e-12F;
            const float tiny32 = std::ldexp(1.F, -32);
            for (int c = 0; c < Catalog; ++c) {
                const std::size_t base = std::size_t(c) * 8192;
                // Stream 0 sum(h^2) = 1 + 511*4 + 3*1 = 2048 -> inv_rms == 1.0.
                catalog.h[base + 0] = 1.F;
                for (int k = 1; k <= 512; ++k) catalog.h[base + k] = tiny32;
                for (int k = 513; k <= 1023; ++k) catalog.h[base + k] = 2.F;
                for (int k = 1024; k <= 1026; ++k) catalog.h[base + k] = 1.F;
            }
            std::fill(catalog.weight.begin(), catalog.weight.end(), 0.F);
            // Grouped RMSNorm applies (1 + weight), so weight=-1 zeroes entries k=513..2047.
            for (int k = 513; k < 2048; ++k) catalog.weight[k] = -1.F;
            catalog.upload(cuda_environment().context.execution_view().stream());
            const auto norm = reference(catalog);
            if (rounded_word(norm.normalized[0]) != f32_to_bf16(1.F) ||
                rounded_word(norm.normalized[1]) != f32_to_bf16(tiny32) ||
                rounded_word(norm.normalized[513]) != f32_to_bf16(0.F)) {
                std::cerr << "combine-norm-mix/fp8/aggregate-256-rank fixture mismatch\n";
                return 1;
            }
            const auto ref = mix::fp8::reference(weights, normalized_words(norm));
            if (std::fabs(ref.output[0] - 0.133957) > 0.002) {
                std::cerr << "combine-norm-mix/fp8/aggregate-256-rank ref mismatch: "
                          << ref.output[0] << '\n';
                return 1;
            }
            int failed = 0;
            for (int m : {4, 16})
                failed += fp8_case(weights, catalog, norm, ref, {m, false, false, true, A16Only},
                                   /*exact_output=*/true);
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/contract",
        [] {
            namespace f = mix::fp8;
            f::Weights w(f::Pattern::Mapping, 2048, 256);
            hc::Fixture n(Form::CombineNorm, 1, true, 2048);
            n.set(hc::Pattern::Midpoint);
            const auto e = cuda_environment().context.execution_view();
            n.upload(e.stream());
            f::Fixture v(w, 1, false, AllowA8);
            const auto required = ops::hc_combine_norm_mix_workspace_capacity_bytes(w.bound, 1, 1);
            GuardedDeviceBuffer storage(required);
            MemoryArena valid(storage.span()), short_arena(storage.span().subspan(0, required - 1)),
                aliased(w.dd.span());
            const auto submit = [&](MemoryArena& arena, Tensor& out) {
                ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w.bound, arena, n.tr,
                                         out, v.j, e);
            };
            const auto rejected = [&](auto call) {
                try {
                    call();
                } catch (const std::invalid_argument&) { return 0; } catch (const std::bad_alloc&) {
                    return 0;
                }
                return 1;
            };
            int failed = rejected([&] { submit(aliased, v.x); }) +
                         rejected([&] { submit(short_arena, v.x); }) +
                         rejected([&] { submit(valid, n.tb); });
            cuda_synchronize(e.stream());
            failed +=
                verify_exact("invalid fused call preserves residual",
                             from_device<std::uint16_t>(n.th.data, n.h.size()), bf16_words(n.h));
            const ops::HcFp8MixProfile p{ops::linear_profile(w.bound.down),
                                         ops::linear_profile(w.bound.up),
                                         {QType::BF16, 4, 8192, A16Only, QuantLayout::Contiguous}};
            for (auto [first, last] : {std::pair{1, 9},
                                       {8, 33},
                                       {47, 49},
                                       {63, 65},
                                       {95, 97},
                                       {128, 513},
                                       {512, 1025},
                                       {1, 8192}}) {
                const auto bytes =
                    ops::hc_combine_norm_mix_workspace_capacity_bytes(p, first, last);
                for (int m : {first, last, 8, 9, 47, 48, 63, 64, 65, 96, 97, 128, 129, 512, 513})
                    if (m >= first && m <= last)
                        failed += ops::hc_combine_norm_mix_workspace_capacity_bytes(w.bound, m, m) >
                                  bytes;
            }
#if NINFER_TARGET_V100
            // Turn 3/5 P1 #6: fused HC decode workspace must stay <= baseline 9ef68b872 across ALL
            // decode sizes including M=1,2.
            {
                const ops::HcFp8FinalMixProfile fp{p.down, p.up};
                struct Cap {
                    int m;
                    std::size_t block_base;
                    std::size_t final_base;
                };
                for (auto c : {Cap{1, 36928u, 36928u}, Cap{2, 73856u, 73856u},
                               Cap{4, 135680u, 135232u}, Cap{8, 271104u, 270464u},
                               Cap{16, 541952u, 540928u}, Cap{32, 820992u, 820992u}}) {
                    const auto cb = ops::hc_combine_norm_mix_workspace_capacity_bytes(p, c.m, c.m);
                    const auto cf = ops::hc_combine_norm_mix_workspace_capacity_bytes(fp, c.m, c.m);
                    if (cb > c.block_base || cf > c.final_base) {
                        std::cerr << "V100 fused HC workspace M=" << c.m << " block=" << cb
                                  << " (base " << c.block_base << ") final=" << cf << " (base "
                                  << c.final_base << ")\n";
                        ++failed;
                    }
                }
            }
#endif
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/silu-bf16-rounding-cancellation",
        [] {
            // Turn 4 P1 #4 Counterexample through fused combine-norm + hc_up_hmma_fused / small / prefill.
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            weights.down.payload[std::size_t(0) * 8192 + 0] = 0x48u; // 4.0
            weights.down.payload[std::size_t(1) * 8192 + 0] = 0x48u; // 4.0
            weights.down.payload[std::size_t(1) * 8192 + 1] = 0x48u; // 4.0
            for (int r : {0, 1}) {
                quantized_weight::detail::store_u16_le(
                    weights.down.payload, weights.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                for (int k : {0, 1})
                    weights.wd[std::size_t(r) * 8192 + k] =
                        quantized_weight::logical_weight_fp64(weights.down, r, k);
            }
            weights.up.payload[std::size_t(0) * 256 + 0] = 0xfeu; // -448.0
            weights.up.payload[std::size_t(0) * 256 + 1] = 0x7eu; // +448.0
            quantized_weight::detail::store_u16_le(weights.up.payload,
                                                   weights.up.scale_plane_offset,
                                                   f32_to_bf16(16.F));
            for (int r : {0, 1})
                weights.wu[std::size_t(0) * 256 + r] =
                    quantized_weight::logical_weight_fp64(weights.up, 0, r);
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());

            hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
            catalog.set(hc::Pattern::Zero);
            catalog.epsilon = 1e-12F;
            for (int c = 0; c < Catalog; ++c) {
                const std::size_t sbase = (std::size_t(c) * 4 + 0) * 2048;
                // Stream 0: h[0]=1, h[1]=2^-12, h[2..2047]=1 -> RMS=1.0 -> z_norm[0]=1, z_norm[1]=2^-12.
                catalog.h[sbase + 0] = 1.F;
                catalog.h[sbase + 1] = std::ldexp(1.F, -12);
                for (int d = 2; d < 2048; ++d) catalog.h[sbase + d] = 1.F;
            }
            std::fill(catalog.weight.begin(), catalog.weight.end(), 0.F);
            catalog.upload(cuda_environment().context.execution_view().stream());
            const auto norm = reference(catalog);
            const auto ref  = mix::fp8::reference(weights, normalized_words(norm));
            if (std::fabs(ref.output[0] - 0.208819) > 0.002) {
                std::cerr << "combine-norm-mix silu-bf16-rounding ref sanity failed: ref[0]="
                          << ref.output[0] << '\n';
                return 1;
            }
            int failed = 0;
            for (int m : {1, 2, 4, 8, 16, 33, 1025})
                failed += fp8_case(weights, catalog, norm, ref, {m, false, false, true, A16Only},
                                   /*exact_output=*/true);
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/up-hmma-cancellation",
        [] {
            // Turn 4 P1 #5 Counterexample through fused combine-norm + hc_up_hmma_fused / small / prefill.
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            const std::pair<int, float> dn_spec[] = {
                {0, std::ldexp(1.F, 32)},
                {4, 64.F},
                {8, std::ldexp(1.F, 32)},
            };
            for (auto [r, sc] : dn_spec) {
                weights.down.payload[std::size_t(r) * 8192 + 0] = 0x48u; // 4.0
                quantized_weight::detail::store_u16_le(
                    weights.down.payload, weights.down.scale_plane_offset + 2 * r, f32_to_bf16(sc));
                weights.wd[std::size_t(r) * 8192 + 0] =
                    quantized_weight::logical_weight_fp64(weights.down, r, 0);
            }
            weights.up.payload[std::size_t(0) * 256 + 0] = 0x38u; // +1.0
            weights.up.payload[std::size_t(0) * 256 + 4] = 0x38u; // +1.0
            weights.up.payload[std::size_t(0) * 256 + 8] = 0xb8u; // -1.0
            quantized_weight::detail::store_u16_le(weights.up.payload,
                                                   weights.up.scale_plane_offset,
                                                   f32_to_bf16(1.F / 64.F));
            for (int r : {0, 4, 8})
                weights.wu[std::size_t(0) * 256 + r] =
                    quantized_weight::logical_weight_fp64(weights.up, 0, r);
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());

            hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
            catalog.set(hc::Pattern::Zero);
            catalog.epsilon = 1e-12F;
            for (int c = 0; c < Catalog; ++c) {
                const std::size_t sbase = (std::size_t(c) * 4 + 0) * 2048;
                for (int d = 0; d < 2048; ++d) catalog.h[sbase + d] = 1.F;
            }
            std::fill(catalog.weight.begin(), catalog.weight.end(), 0.F);
            catalog.upload(cuda_environment().context.execution_view().stream());
            const auto norm = reference(catalog);
            const auto ref  = mix::fp8::reference(weights, normalized_words(norm));
            if (std::fabs(ref.output[0] - 0.182765) > 0.002) {
                std::cerr << "combine-norm-mix up-hmma-cancellation ref sanity failed: ref[0]="
                          << ref.output[0] << '\n';
                return 1;
            }
            int failed = 0;
            for (int m : {1, 2, 4, 8, 16, 33, 1025})
                failed += fp8_case(weights, catalog, norm, ref, {m, false, false, true, A16Only},
                                   /*exact_output=*/true);
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/turn5-collapse-and-inject",
        [] {
            // Turn 5 P1 #5 (fused final 4-stream collapse cancellation: z_norm=[2^60, 1, -2^60, 0] -> 0.125)
            // + Turn 5 P1 #7 (fused HC injection cancellation: w_inj=[2^26, 1, -2^26] -> 1.124353).
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            for (int r = 0; r < 256; ++r) {
                quantized_weight::detail::store_u16_le(
                    weights.down.payload, weights.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
            }
            for (int r = 0; r < 8192; ++r) {
                quantized_weight::detail::store_u16_le(
                    weights.up.payload, weights.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
            }
            std::fill(weights.inject.bits.begin(), weights.inject.bits.end(), f32_to_bf16(0.F));
            weights.inject.bits[1] = f32_to_bf16(std::ldexp(1.F, 26));
            weights.inject.bits[2] = f32_to_bf16(1.F);
            weights.inject.bits[3] = f32_to_bf16(-std::ldexp(1.F, 26));
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());
            weights.dj.copy_from_host(weights.inject.bits.data(), weights.dj.bytes());

            hc::Fixture catalog(Form::CombineNorm, Catalog, false, 2048);
            catalog.set(hc::Pattern::Zero);
            catalog.epsilon = 1e-12F;
            for (int c = 0; c < Catalog; ++c) {
                for (int s = 0; s < 3; ++s) {
                    const std::size_t sbase = (std::size_t(c) * 4 + s) * 2048;
                    for (int d = 0; d < 2048; ++d) catalog.h[sbase + d] = 1.F;
                }
            }
            std::fill(catalog.weight.begin(), catalog.weight.end(), 0.F);
            const float huge60           = std::ldexp(1.F, 60);
            catalog.weight[0 * 2048 + 0] = huge60;
            catalog.weight[2 * 2048 + 0] = -huge60;
            const auto e                 = cuda_environment().context.execution_view();
            catalog.upload(e.stream());

            int failed         = 0;
            const float exp_j0 = 2.F / (1.F + std::exp(-0.25F)); // 1.124353
            for (int m : {1, 2, 4, 8, 16, 33, 1025}) {
                hc::Fixture n(Form::CombineNorm, m, false, 2048);
                n.epsilon = catalog.epsilon;
                n.weight  = catalog.weight;
                for (int c = 0; c < m; ++c) {
                    const int src = c % Catalog;
                    std::copy_n(catalog.h.data() + std::size_t(src) * 8192, 8192,
                                n.h.data() + std::size_t(c) * 8192);
                    std::copy_n(catalog.block.data() + std::size_t(src) * 2048, 2048,
                                n.block.data() + std::size_t(c) * 2048);
                    std::copy_n(catalog.injection.data() + std::size_t(src) * 4, 4,
                                n.injection.data() + std::size_t(c) * 4);
                }
                n.upload(e.stream());
                mix::fp8::Fixture v(weights, m, false, A16Only);
                const auto cap =
                    ops::hc_combine_norm_mix_workspace_capacity_bytes(weights.bound, m, m);
                GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                MemoryArena arena(storage.span());
                ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, weights.bound, arena,
                                         n.tr, v.x, v.j, e);
                cuda_synchronize(e.stream());
                const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                const auto aj = from_device<float>(v.j.data, std::size_t(4) * m);
                for (int c = 0; c < m; ++c) {
                    const float gx = ax[std::size_t(c) * 2048 + 0];
                    const float gj = aj[std::size_t(c) * 4 + 0];
                    if (!std::isfinite(gx) || std::fabs(gx - 0.125F) > 0.002F ||
                        !std::isfinite(gj) || std::fabs(gj - exp_j0) > 1e-4F) {
                        std::cerr << "combine-norm-mix turn5 collapse+inj M=" << m << " col=" << c
                                  << " gx=" << gx << " (exp 0.125) gj=" << gj << " (exp " << exp_j0
                                  << ")\n";
                        ++failed;
                        break;
                    }
                }
            }
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    suite.add(
        "combine-norm-mix/fp8/turn6-rmsnorm-and-switchable-graph",
        [] {
            using enum ops::LinearPolicy;
            auto e = cuda_environment().context.execution_view();
            int failed = 0;

            // Turn 6 P1 #4: Fused HC RMSNorm FP32 sum-of-squares overflow on finite BF16 h = 2^60.
            // Also Turn 6 P2 #7: DecodeGraphSection switchable capture across M={1,2,4,16,20,32}.
            mix::fp8::Weights weights(mix::fp8::Pattern::Zero, 2048, 256);
            for (int r = 0; r < 256; ++r) {
                quantized_weight::detail::store_u16_le(
                    weights.down.payload, weights.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
            }
            for (int r = 0; r < 8192; ++r) {
                quantized_weight::detail::store_u16_le(
                    weights.up.payload, weights.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
            }
            std::fill(weights.inject.bits.begin(), weights.inject.bits.end(), f32_to_bf16(0.F));
            weights.dd.copy_from_host(weights.down.payload.data(), weights.dd.bytes());
            weights.du.copy_from_host(weights.up.payload.data(), weights.du.bytes());
            weights.dj.copy_from_host(weights.inject.bits.data(), weights.dj.bytes());

            const float huge60 = std::ldexp(1.F, 60);
            for (int m : {1, 2, 4, 16, 20, 32, 33, 1025}) {
                hc::Fixture n(Form::CombineNorm, m, false, 2048);
                n.epsilon = 1e-5F;
                std::fill(n.h.begin(), n.h.end(), huge60);
                std::fill(n.block.begin(), n.block.end(), 0.F);
                std::fill(n.injection.begin(), n.injection.end(), 1.F);
                std::fill(n.weight.begin(), n.weight.end(), 0.F);
                n.upload(e.stream());

                mix::fp8::Fixture v(weights, m, false, A16Only);
                const auto cap =
                    ops::hc_combine_norm_mix_workspace_capacity_bytes(weights.bound, m, m);
                GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                MemoryArena arena(storage.span());
                auto run = [&] {
                    arena.reset();
                    ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, weights.bound,
                                             arena, n.tr, v.x, v.j, e);
                };
                if (m <= 32) {
                    DecodeGraphDefinition def;
                    DecodeGraphSection section;
                    def.capture(e.stream(), [&] { section.capture(e.stream(), run); });
                    DecodeGraphExecutable graph;
                    graph.instantiate(def);
                    graph.launch(e.stream());
                } else {
                    run();
                }
                cuda_synchronize(e.stream());

                const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                for (int c = 0; c < m; ++c) {
                    const float gx = ax[std::size_t(c) * 2048 + 0];
                    if (!std::isfinite(gx) || std::fabs(gx - 0.5F) > 0.004F) {
                        std::cerr << "combine-norm-mix turn6-P1#4/P2#7 M=" << m << " col=" << c
                                  << " gx=" << gx << " (expected 0.5)\n";
                        ++failed;
                        break;
                    }
                }
            }

            // Turn 7 P1 #5: RMSNorm affine underflow before large finite gain restores magnitude.
            // Stream 0: h[:]=2^60, h[1]=2^-100, gain[:]=-1, gain[0]=0, gain[1]=2^127, other streams 0.
            // h[1]*inv ~= 2^-160 underflows FP32, but (h[1]*inv)*(1+gain[1]) ~= 2^-33 in FP64.
            // Amplified via down rank 0 (w[1]=4, sc=2^33) -> up row 0 (w[0]=4, sc=1) -> ~0.23726.
            {
                mix::fp8::Weights w5(mix::fp8::Pattern::Zero, 2048, 256);
                for (int r = 0; r < 256; ++r) {
                    quantized_weight::detail::store_u16_le(
                        w5.down.payload, w5.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                }
                for (int r = 0; r < 8192; ++r) {
                    quantized_weight::detail::store_u16_le(
                        w5.up.payload, w5.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                }
                w5.down.payload[1] = 0x48u; // rank 0, k=1: 4
                quantized_weight::detail::store_u16_le(w5.down.payload,
                                                       w5.down.scale_plane_offset + 0,
                                                       f32_to_bf16(std::ldexp(1.F, 33)));
                w5.up.payload[0] = 0x48u; // row 0, rank 0: 4
                std::fill(w5.inject.bits.begin(), w5.inject.bits.end(), f32_to_bf16(0.F));
                w5.dd.copy_from_host(w5.down.payload.data(), w5.dd.bytes());
                w5.du.copy_from_host(w5.up.payload.data(), w5.du.bytes());
                w5.dj.copy_from_host(w5.inject.bits.data(), w5.dj.bytes());

                const double inv0   = std::ldexp(1.0, -60) * std::sqrt(2048.0 / 2047.0);
                const double z0_val = 2048.0 / 2047.0; // approx sqrt(2048/2047)
                (void)z0_val;
                const double z1_val  = std::ldexp(1.0, -33) * std::sqrt(2048.0 / 2047.0);
                const double u0_val  = (z1_val * std::ldexp(1.0, 33)) / (1.0 + std::exp(-z1_val * std::ldexp(1.0, 33)));
                const double g0_val  = 4.0 * u0_val;
                const double exp_x0  = 0.25 * (1.0 / (1.0 + std::exp(-g0_val))) * (std::ldexp(1.0, 60) * inv0);

                for (int m : {1, 2, 4, 16, 20, 32, 33, 1025}) {
                    hc::Fixture n(Form::CombineNorm, m, false, 2048);
                    n.epsilon = 1e-5F;
                    std::fill(n.h.begin(), n.h.end(), 0.F);
                    std::fill(n.block.begin(), n.block.end(), 0.F);
                    std::fill(n.injection.begin(), n.injection.end(), 1.F);
                    std::fill(n.weight.begin(), n.weight.end(), -1.F);
                    n.weight[0] = 0.F;
                    n.weight[1] = std::ldexp(1.F, 127);
                    for (int c = 0; c < m; ++c) {
                        const std::size_t base = std::size_t(c) * 4 * 2048;
                        for (int d = 0; d < 2048; ++d) n.h[base + d] = huge60;
                        n.h[base + 1] = std::ldexp(1.F, -100);
                    }
                    n.upload(e.stream());

                    mix::fp8::Fixture v(w5, m, false, A16Only);
                    const auto cap =
                        ops::hc_combine_norm_mix_workspace_capacity_bytes(w5.bound, m, m);
                    GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                    MemoryArena arena(storage.span());
                    ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w5.bound, arena,
                                             n.tr, v.x, v.j, e);
                    cuda_synchronize(e.stream());

                    const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                    std::vector<double> ref_col(2048, 0.0);
                    ref_col[0] = exp_x0;
                    for (int c = 0; c < m; ++c) {
                        const auto col = std::span(ax).subspan(std::size_t(c) * 2048, 2048);
                        if (verify_reduction("combine-norm-mix turn7-P1#5 M=" + std::to_string(m) +
                                                 " col=" + std::to_string(c),
                                             col, ref_col, kMixOutput) != 0) {
                            std::cerr << "combine-norm-mix turn7-P1#5 affine-underflow M=" << m
                                      << " col=" << c << " gx=" << col[0] << " (expected " << exp_x0
                                      << ")\n";
                            ++failed;
                            break;
                        }
                    }
                }
            }

            // Turn 8 P1 #5: ordinary-range RMSNorm inverse rounding (h[:]=32, eps=1e-5,
            // gain[:]=-1, gain[0]=3/256, gain[1]=2/256, down=[+4,-4] sc=128, up=[+4] sc=1).
            // FP64 inv keeps 1024 + 1e-5 -> z[0] and z[1] both round to 1.0078125 -> x[0]=0.1259765625.
            {
                mix::fp8::Weights w8(mix::fp8::Pattern::Zero, 2048, 256);
                for (int r = 0; r < 256; ++r) {
                    quantized_weight::detail::store_u16_le(
                        w8.down.payload, w8.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                }
                for (int r = 0; r < 8192; ++r) {
                    quantized_weight::detail::store_u16_le(
                        w8.up.payload, w8.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                }
                w8.down.payload[0] = 0x48u; // rank 0, k=0: +4
                w8.down.payload[1] = 0xc8u; // rank 0, k=1: -4
                quantized_weight::detail::store_u16_le(
                    w8.down.payload, w8.down.scale_plane_offset + 0, f32_to_bf16(128.F));
                w8.up.payload[0] = 0x48u; // row 0, rank 0: +4
                std::fill(w8.inject.bits.begin(), w8.inject.bits.end(), f32_to_bf16(0.F));
                w8.dd.copy_from_host(w8.down.payload.data(), w8.dd.bytes());
                w8.du.copy_from_host(w8.up.payload.data(), w8.du.bytes());
                w8.dj.copy_from_host(w8.inject.bits.data(), w8.dj.bytes());

                std::vector<double> ref_col(2048, 0.0);
                ref_col[0] = 0.1259765625;
                ref_col[1] = 0.1259765625;
                for (int m : {1, 2, 4, 16, 20, 32, 33, 1025}) {
                    hc::Fixture n(Form::CombineNorm, m, false, 2048);
                    n.epsilon = 1e-5F;
                    std::fill(n.h.begin(), n.h.end(), 0.F);
                    std::fill(n.block.begin(), n.block.end(), 0.F);
                    std::fill(n.injection.begin(), n.injection.end(), 1.F);
                    std::fill(n.weight.begin(), n.weight.end(), -1.F);
                    n.weight[0] = 3.F / 256.F;
                    n.weight[1] = 2.F / 256.F;
                    for (int c = 0; c < m; ++c) {
                        const std::size_t base = std::size_t(c) * 4 * 2048;
                        for (int d = 0; d < 2048; ++d) n.h[base + d] = 32.F;
                    }
                    n.upload(e.stream());

                    mix::fp8::Fixture v(w8, m, false, A16Only);
                    const auto cap =
                        ops::hc_combine_norm_mix_workspace_capacity_bytes(w8.bound, m, m);
                    GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                    MemoryArena arena(storage.span());
                    ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w8.bound, arena,
                                             n.tr, v.x, v.j, e);
                    cuda_synchronize(e.stream());

                    const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                    for (int c = 0; c < m; ++c) {
                        const auto col = std::span(ax).subspan(std::size_t(c) * 2048, 2048);
                        if (verify_reduction("combine-norm-mix turn8-P1#5 M=" + std::to_string(m) +
                                                 " col=" + std::to_string(c),
                                             col, ref_col, kMixOutput) != 0) {
                            std::cerr << "combine-norm-mix turn8-P1#5 inv-rounding M=" << m
                                      << " col=" << c << " gx0=" << col[0] << " gx1=" << col[1]
                                      << " (expected 0.1259765625)\n";
                            ++failed;
                            break;
                        }
                    }
                }

                // Turn 9 P1 #2: subnormal FP32 inverse (inv_d < 2^-126) where FP32 affine lands
                // 5 ULPs away from the BF16 midpoint 0.998046875 while FP64 rounds to 1.0.
                std::fill(ref_col.begin(), ref_col.end(), 0.0);
                ref_col[0] = 0.125;
                ref_col[1] = 0.125;
                for (int m : {1, 2, 4, 16, 20, 32, 33, 1025}) {
                    hc::Fixture n(Form::CombineNorm, m, false, 2048);
                    n.epsilon = 1e-5F;
                    std::fill(n.h.begin(), n.h.end(), 0.F);
                    std::fill(n.block.begin(), n.block.end(), 0.F);
                    std::fill(n.injection.begin(), n.injection.end(), 1.F);
                    std::fill(n.weight.begin(), n.weight.end(), -1.F);
                    n.weight[0] = std::ldexp(242.F, -32);
                    n.weight[1] = std::ldexp(1.F, -9);
                    for (int c = 0; c < m; ++c) {
                        const std::size_t base = std::size_t(c) * 4 * 2048;
                        n.h[base + 0]          = std::ldexp(236.F, 120);
                        n.h[base + 1]          = std::ldexp(236.F, 120);
                        for (int d = 2; d <= 1760; ++d) n.h[base + d] = std::ldexp(255.F, 120);
                        n.h[base + 1761] = std::ldexp(148.F, 120);
                        n.h[base + 1762] = std::ldexp(5.15625F, 120);
                        n.h[base + 1763] = std::ldexp(0.2421875F, 120);
                    }
                    n.upload(e.stream());

                    mix::fp8::Fixture v(w8, m, false, A16Only);
                    const auto cap =
                        ops::hc_combine_norm_mix_workspace_capacity_bytes(w8.bound, m, m);
                    GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                    MemoryArena arena(storage.span());
                    ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w8.bound, arena,
                                             n.tr, v.x, v.j, e);
                    cuda_synchronize(e.stream());

                    const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                    for (int c = 0; c < m; ++c) {
                        const auto col = std::span(ax).subspan(std::size_t(c) * 2048, 2048);
                        if (verify_reduction("combine-norm-mix turn9-P1#2 M=" + std::to_string(m) +
                                                 " col=" + std::to_string(c),
                                             col, ref_col, kMixOutput) != 0) {
                            std::cerr << "combine-norm-mix turn9-P1#2 subnormal-inv M=" << m
                                      << " col=" << c << " gx0=" << col[0] << " gx1=" << col[1]
                                      << " (expected 0.125)\n";
                            ++failed;
                            break;
                        }
                    }
                }
            }

            // Turn 18 P1 #2 (fused CombineNorm) & P2 #4 (partial second prefill chunk M=4097,4099):
            // Construct bit-exact z via h[s,1024]=h[s,1025]=32 (weight=-1 -> z=0) so inv~=1 and
            // BF16 normalized z matches the standalone HMMA.884 alignment counterexample exactly.
            {
                mix::fp8::Weights w18(mix::fp8::Pattern::Zero, 2048, 256);
                for (int r = 0; r < 256; ++r) {
                    quantized_weight::detail::store_u16_le(
                        w18.down.payload, w18.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                }
                for (int r = 0; r < 8192; ++r) {
                    quantized_weight::detail::store_u16_le(
                        w18.up.payload, w18.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
                }
                w18.down.payload[0] = 0x38u; // 1.0
                for (int j = 1; j <= 15; ++j) w18.down.payload[j] = 0x01u; // 2^-9
                w18.down.payload[16]   = 0x08u; // 1/64
                w18.down.payload[2048] = 0x38u; // 1.0 at stream 1 feature 0
                quantized_weight::detail::store_u16_le(
                    w18.down.payload, w18.down.scale_plane_offset + 0,
                    f32_to_bf16(std::ldexp(1.F, 19)));
                w18.up.payload[0] = 0x38u; // 1.0
                quantized_weight::detail::store_u16_le(
                    w18.up.payload, w18.up.scale_plane_offset + 0, f32_to_bf16(1.F / 32.F));
                std::fill(w18.inject.bits.begin(), w18.inject.bits.end(), f32_to_bf16(0.F));
                w18.dd.copy_from_host(w18.down.payload.data(), w18.dd.bytes());
                w18.du.copy_from_host(w18.up.payload.data(), w18.du.bytes());
                w18.dj.copy_from_host(w18.inject.bits.data(), w18.dj.bytes());

                const float small_z = 255.F * std::ldexp(1.F, -22);
                const float med_z   = 188.F * std::ldexp(1.F, -14);
                const double dot =
                    (1.0 + 15.0 * double(small_z) * std::ldexp(1.0, -9) +
                     double(med_z) * (1.0 / 64.0) - 1.0) *
                    0.25 * std::ldexp(1.0, 19);
                const double u0 = dot / (1.0 + std::exp(-dot));
                const double p0 = 1.0 / (1.0 + std::exp(-(u0 * (1.0 / 32.0))));
                std::vector<double> ref_col(2048, 0.0);
                ref_col[0] = 0.25 * (p0 * 1.0 + 0.5 * (-1.0));
                for (int j = 1; j <= 15; ++j) ref_col[j] = 0.25 * 0.5 * double(small_z);

                const double b_dot = 2.0 * 0.25 * std::ldexp(1.0, 19);
                const double b_u0  = b_dot / (1.0 + std::exp(-b_dot));
                const double b_p0  = 1.0 / (1.0 + std::exp(-(b_u0 * (1.0 / 32.0))));
                std::vector<double> benign_ref(2048, 0.0);
                benign_ref[0] = 0.25 * (b_p0 * 2.0);

                for (int m : {1, 2, 4, 16, 33, 1025}) {
                    hc::Fixture n(Form::CombineNorm, m, false, 2048);
                    n.epsilon = 1e-5F;
                    std::fill(n.h.begin(), n.h.end(), 0.F);
                    std::fill(n.block.begin(), n.block.end(), 0.F);
                    std::fill(n.injection.begin(), n.injection.end(), 1.F);
                    std::fill(n.weight.begin(), n.weight.end(), 0.F);
                    for (int s = 0; s < 4; ++s) {
                        n.weight[std::size_t(s) * 2048 + 1024] = -1.F;
                        n.weight[std::size_t(s) * 2048 + 1025] = -1.F;
                    }
                    for (int c = 0; c < m; ++c) {
                        const std::size_t base  = std::size_t(c) * 4 * 2048;
                        n.h[base + 1024]        = 32.F;
                        n.h[base + 1025]        = 32.F;
                        n.h[base + 2048 + 1024] = 32.F;
                        n.h[base + 2048 + 1025] = 32.F;
                        n.h[base + 0]           = 1.F;
                        for (int j = 1; j <= 15; ++j) n.h[base + j] = small_z;
                        n.h[base + 16]        = med_z;
                        n.h[base + 2048 + 0]  = -1.F;
                        n.h[base + 2048 + 16] = -med_z;
                    }
                    n.upload(e.stream());

                    mix::fp8::Fixture v(w18, m, false, A16Only);
                    const auto cap =
                        ops::hc_combine_norm_mix_workspace_capacity_bytes(w18.bound, m, m);
                    GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                    MemoryArena arena(storage.span());
                    ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w18.bound, arena,
                                             n.tr, v.x, v.j, e);
                    cuda_synchronize(e.stream());

                    const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                    for (int c = 0; c < m; ++c) {
                        const auto col = std::span(ax).subspan(std::size_t(c) * 2048, 2048);
                        if (verify_reduction("combine-norm-mix turn18-P1#2 M=" + std::to_string(m) +
                                                 " col=" + std::to_string(c),
                                             col, ref_col, kMixOutput) != 0) {
                            std::cerr << "combine-norm-mix turn18-P1#2 M=" << m << " col=" << c
                                      << " gx0=" << col[0] << " (expected " << ref_col[0] << ")\n";
                            ++failed;
                            break;
                        }
                    }
                }
            }
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});

    // Turn 18 P2 #4: fused CombineNorm partial second prefill chunk (M=4097, M=4099) with
    // distinct chunk-0 vs tail-token inputs and forced DD alignment refinement in the tail.
    suite.add(
        "combine-norm-mix/fp8/turn18-partial-second-chunk",
        [] {
            using enum ops::LinearPolicy;
            auto e     = cuda_environment().context.execution_view();
            int failed = 0;

            mix::fp8::Weights w18(mix::fp8::Pattern::Zero, 2048, 256);
            for (int r = 0; r < 256; ++r) {
                quantized_weight::detail::store_u16_le(
                    w18.down.payload, w18.down.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
            }
            for (int r = 0; r < 8192; ++r) {
                quantized_weight::detail::store_u16_le(
                    w18.up.payload, w18.up.scale_plane_offset + 2 * r, f32_to_bf16(1.F));
            }
            w18.down.payload[0] = 0x38u; // 1.0
            for (int j = 1; j <= 15; ++j) w18.down.payload[j] = 0x01u; // 2^-9
            w18.down.payload[16]   = 0x08u; // 1/64
            w18.down.payload[2048] = 0x38u; // 1.0 at stream 1 feature 0
            quantized_weight::detail::store_u16_le(w18.down.payload,
                                                   w18.down.scale_plane_offset + 0,
                                                   f32_to_bf16(std::ldexp(1.F, 19)));
            w18.up.payload[0] = 0x38u; // 1.0
            quantized_weight::detail::store_u16_le(
                w18.up.payload, w18.up.scale_plane_offset + 0, f32_to_bf16(1.F / 32.F));
            std::fill(w18.inject.bits.begin(), w18.inject.bits.end(), f32_to_bf16(0.F));
            w18.dd.copy_from_host(w18.down.payload.data(), w18.dd.bytes());
            w18.du.copy_from_host(w18.up.payload.data(), w18.du.bytes());
            w18.dj.copy_from_host(w18.inject.bits.data(), w18.dj.bytes());

            const float small_z = 255.F * std::ldexp(1.F, -22);
            const float med_z   = 188.F * std::ldexp(1.F, -14);
            const double dot =
                (1.0 + 15.0 * double(small_z) * std::ldexp(1.0, -9) +
                 double(med_z) * (1.0 / 64.0) - 1.0) *
                0.25 * std::ldexp(1.0, 19);
            const double u0 = dot / (1.0 + std::exp(-dot));
            const double p0 = 1.0 / (1.0 + std::exp(-(u0 * (1.0 / 32.0))));
            std::vector<double> ref_col(2048, 0.0);
            ref_col[0] = 0.25 * (p0 * 1.0 + 0.5 * (-1.0));
            for (int j = 1; j <= 15; ++j) ref_col[j] = 0.25 * 0.5 * double(small_z);

            const double b_dot = 2.0 * 0.25 * std::ldexp(1.0, 19);
            const double b_u0  = b_dot / (1.0 + std::exp(-b_dot));
            const double b_p0  = 1.0 / (1.0 + std::exp(-(b_u0 * (1.0 / 32.0))));
            std::vector<double> benign_ref(2048, 0.0);
            benign_ref[0] = 0.25 * (b_p0 * 2.0);

            for (int m : {4097, 4099}) {
                hc::Fixture n(Form::CombineNorm, m, false, 2048);
                n.epsilon = 1e-5F;
                std::fill(n.h.begin(), n.h.end(), 0.F);
                std::fill(n.block.begin(), n.block.end(), 0.F);
                std::fill(n.injection.begin(), n.injection.end(), 1.F);
                std::fill(n.weight.begin(), n.weight.end(), 0.F);
                for (int s = 0; s < 4; ++s) {
                    n.weight[std::size_t(s) * 2048 + 1024] = -1.F;
                    n.weight[std::size_t(s) * 2048 + 1025] = -1.F;
                }
                for (int c = 0; c < m; ++c) {
                    const std::size_t base  = std::size_t(c) * 4 * 2048;
                    n.h[base + 1024]        = 32.F;
                    n.h[base + 1025]        = 32.F;
                    n.h[base + 2048 + 1024] = 32.F;
                    n.h[base + 2048 + 1025] = 32.F;
                    if (c == m - 1) {
                        n.h[base + 0] = 1.F;
                        for (int j = 1; j <= 15; ++j) n.h[base + j] = small_z;
                        n.h[base + 16]        = med_z;
                        n.h[base + 2048 + 0]  = -1.F;
                        n.h[base + 2048 + 16] = -med_z;
                    } else if (c < 4096) {
                        n.h[base + 0] = 2.F;
                    } else {
                        n.h[base + 0] = 2.F;
                        n.h[base + 2] = 0.5F * static_cast<float>(c - 4095);
                    }
                }
                n.upload(e.stream());

                mix::fp8::Fixture v(w18, m, false, A16Only);
                const auto cap =
                    ops::hc_combine_norm_mix_workspace_capacity_bytes(w18.bound, m, m);
                GuardedDeviceBuffer storage(std::max<std::size_t>(256, cap));
                MemoryArena arena(storage.span());
                ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, w18.bound, arena, n.tr,
                                         v.x, v.j, e);
                cuda_synchronize(e.stream());

                const auto ax = from_device_bf16(v.x.data, std::size_t(2048) * m);
                for (int c : {0, 4095}) {
                    const auto col = std::span(ax).subspan(std::size_t(c) * 2048, 2048);
                    if (verify_reduction("combine-norm-mix turn18-P2#4 chunk0 M=" +
                                             std::to_string(m) + " col=" + std::to_string(c),
                                         col, benign_ref, kMixOutput) != 0) {
                        ++failed;
                        break;
                    }
                }
                for (int c = 4096; c < m; ++c) {
                    const auto col = std::span(ax).subspan(std::size_t(c) * 2048, 2048);
                    if (c == m - 1) {
                        if (verify_reduction("combine-norm-mix turn18-P2#4 tail-dd M=" +
                                                 std::to_string(m) + " col=" + std::to_string(c),
                                             col, ref_col, kMixOutput) != 0) {
                            ++failed;
                            break;
                        }
                    } else {
                        auto tail_ref = benign_ref;
                        tail_ref[2]   = 0.25 * 0.5 * (0.5 * double(c - 4095));
                        if (verify_reduction("combine-norm-mix turn18-P2#4 tail-distinct M=" +
                                                 std::to_string(m) + " col=" + std::to_string(c),
                                             col, tail_ref, kMixOutput) != 0) {
                            ++failed;
                            break;
                        }
                    }
                }
            }
            return failed;
        },
        {{"width", "2048"}, {"format", "fp8"}, {"suite", "fused"}});
    for (bool final : {false, true}) {
        suite.add(final ? "combine-norm-mix/bf16/unit-final/alias" : "combine-norm-mix/bf16/alias",
                  [=] {
                      namespace f = mix::bf16;
                      auto e      = cuda_environment().context.execution_view();
                      hc::Fixture n(final ? Form::AddNorm : Form::CombineNorm, 3, true);
                      n.set(hc::Pattern::Midpoint);
                      n.upload(e.stream());
                      const auto norm = reference(n);
                      f::Weights w(final ? f::Kind::Final : f::Kind::Block, f::Pattern::Dense);
                      f::Fixture v(w, 3);
                      const ops::HcBf16MixWeights block{w.down, w.up};
                      const ops::HcBf16FinalMixWeights last{w.down, w.up};
                      GuardedDeviceBuffer scratch(
                          final ? ops::hc_combine_norm_mix_workspace_capacity_bytes(last, 3, 3)
                                : ops::hc_combine_norm_mix_workspace_capacity_bytes(block, 3, 3));
                      MemoryArena arena(scratch.span());
                      if (final)
                          ops::hc_combine_norm_mix(n.th, n.tb, n.tw, n.epsilon, last, arena, n.tr,
                                                   v.x, e);
                      else
                          ops::hc_combine_norm_mix(n.th, n.tb, n.tj, n.tw, n.epsilon, block, arena,
                                                   n.tr, v.x, v.j, e);
                      cuda_synchronize(e.stream());
                      return f::verify(v, f::reference(w, normalized_words(norm)), "fused BF16") +
                             verify_exact("fused BF16 residual",
                                          from_device<std::uint16_t>(n.tr.data, n.h.size()),
                                          norm.residual_words);
                  },
                  {{"format", "bf16"}, {"width", "2560"}, {"suite", "fused"}});
    }
}
} // namespace ninfer::test::hc
