# NInfer Volta (`sm_70`)

Native C++/CUDA LLM inference for **NVIDIA Tesla V100 32 GB (`sm_70`)**, ported from upstream [NInfer](https://github.com/Neroued/ninfer) (synced through `10fed7e8`, release `9f9ac047`).

Built to push both **MTP / DFlash2 / DSpark speculative decoding with CUDA graphs** and **long-context prefill** close to the V100's compute and HBM2 ceilings—supporting **Qwen4-35B-A3B** (262K context, `786K–859K` FP8 KV or **`1.33M` opt-in RHT+INT4 KV**, direct upstream `.ninfer` artifact with zero repacking), **Inkling-2-Mini** (320K context, zero repacking), and **Qwen3.5/3.8 27B** (232K context) inside a single 32 GB card with no Python inference runtime.

## Highlights

Measured on a single **Tesla V100 PCIe 32 GB power-capped at 170 W** (`1053 MHz` HBM2, Host RAM PLE, CUDA graphs, `prefill-chunk 8192`) running **Qwen4-35B-A3B** (`9f9ac047`):

- **~5.6–5.7k tok/s prefill (still >5.1k tok/s at 85K tokens):** **`5,575–5,731 tok/s`** at 5.6K (`p4k`), **`5,353–5,418 tok/s`** at 23K (`p16k`), **`5,227–5,292 tok/s`** at 46K (`p32k`), and **`5,100–5,145 tok/s`** at 85K (`p60k`), with **`4,024 tok/s`** at `p512` and **`90 ms`** TTFT at `p45` *(250 W PCIe / 300 W SXM2 cards have additional boost headroom during compute-heavy prefill)*.
- **Fast speculative, single-token & concurrent `C=4` decode:** **`223.0 tok/s`** code / **`190.4 tok/s`** prose (`12.83–12.95 ms/round`, `-7.4%` to `-8.3%` vs `9e15703e`) / **`14.89 ms/rd`** at 16K (`-8.0%`) / **`316.7 tok/s`** `C=4` on `qwen4_35b_a3b_unbound` MTP `K=3` (**`226.6` code / `13.14 ms/rd` / `327.4 tok/s` `C=4`** with opt-in INT4 KV); **`231.6 tok/s`** code (`13.71 ms/rd`, `-8.6%`) / **`174.9 tok/s`** prose (`12.24 ms/rd`, `-7.8%`) / **`144.3 tok/s`** at 16K / **`316.0 tok/s`** `C=4` on `qwen4_35b_a3b` DFlash2 `K=7` (up to `455 tok/s` on copy/refactor workloads); **`126.4 tok/s`** ordinary `T=1` (**+10.2%**, `7.89 ms/step`, **`111.8 tok/s`** at 16K, **`290.6 tok/s`** `C=4`); and **`438–498 tok/s`** on verbatim/copy workloads with zero-drafter standalone `--lookup-ngram 5`.
- **Up to 1.33M KV tokens on one 32 GB V100:** **`786K–859K`** lossless FP8 KV tokens (`952K` plain `T=1`) at `prefill-chunk 8192`, or **`1,328,196` KV tokens (+68.9%)** with opt-in register-only **RHT+INT4 G32 KV cache** (`--kv-dtype int4`) at lossless Wikipedia PPL (`6.4848` vs `6.4780` FP8).
- **Direct upstream `.ninfer` artifacts:** Qwen4-35B-A3B and Inkling-2-Mini run straight off upstream `.ninfer` files with zero repacking (in-place GPU `VoltaQpn` prepacking at load time).
- **Zero-spill, sanitized & lossless:** All **718/718** functions across the 14 packed Qwen4 + Q4 + PLE Volta production `.cu.o` objects are audited with `cuobjdump` for **`STACK:0 LOCAL:0`** with zero `cudaMemsetAsync(` calls in production linear/GDN/HC paths, verified clean under `compute-sanitizer` (`memcheck`/`initcheck`/`racecheck`), passing 16/16 FP64-reference core GPU op regression suites (`7,000+` cases, `0` failures), and lossless on FP8 defaults (`6.3534` PPL on `qwen4_35b_a3b`, `6.4780` on `qwen4_35b_a3b_unbound`).

## Why NVFP4 on Volta (`sm_70`)?

Compared to traditional 4-bit and 6-bit integer quantizations, **NVFP4** (`E2M1` weights + `FP8 E4M3` micro-block scale per 16 weights + FP32 tensor scale) comes close to a "have your cake and eat it too" sweet spot:

| Format | Effective Size | Value Grid | Scale Block | Practical Trade-off |
| :--- | :---: | :--- | :--- | :--- |
| **Q4** (`Q4_K` / `Q4_G64`) | ~4.25–4.5 bpw | Uniform integers (`-8..+7`) | 1 scale per 32–256 weights | Small & fast, but wastes codes on sparse tails and outliers degrade the whole block |
| **Q6** (`Q6_K`) | ~6.5 bpw | Uniform integers (64 levels) | 1 scale per 16–256 weights | Near-lossless, but ~45% more VRAM and HBM2 bandwidth than 4-bit |
| **NVFP4** (`E2M1` + `E4M3`) | **~4.5 bpw** | **Non-uniform float** (`0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`) | **1 FP8 E4M3 scale per 16 weights** | **Q4 footprint/bandwidth** with precision much closer to Q5/Q6/FP8 |

1. **Matches real weight distributions:** Neural-net weights cluster tightly around zero with occasional outliers. `E2M1` concentrates its levels near zero while still reaching `±6`, and tiny **16-weight** blocks with real **FP8 E4M3** scales (3 mantissa bits, not just powers of 2 like MXFP4's `E8M0`) isolate outliers to 15 neighbors instead of 63–255. In Qwen4, NVFP4 is used for the 256 routed MoE experts while sensitive dense layers (attention, shared expert, router, `lm_head`) stay in **FP8**.
2. **How Volta decodes NVFP4 without Blackwell FP4 hardware:** Blackwell (`sm_100`/`sm_120`) has native FP4 tensor cores (`e2m1`), whereas Volta only has **FP16 tensor cores (`HMMA.884`)**. On Volta, we still get the full **~3.5× HBM2 bandwidth reduction vs FP16** (~1.8× vs FP8) by streaming packed 4-bit weights from VRAM and unpacking them **in registers** while waiting on memory—using zero lookup tables and zero branches ([v100_softcap_common.cuh](src/ops/moe/routed_swiglu/cuda/v100_softcap_common.cuh)):
   - Every `E2M1` nibble (`1` sign, `2` exp, `1` mantissa, bias `1`) shares the exact bit layout of IEEE-754 **FP16** (`1` sign, `5` exp, `10` mantissa, bias `15`), including subnormal `0.5`.
   - `nvfp4_word_to_half2x4` unpacks 8 weights (`uint32`) into 4 `half2` pairs via integer shift/mask/OR, a single **`HMUL2` by `16384.0h` (`2^14`)** to rebias `1 → 15` and normalize `0.5`, and a second **`HMUL2`** by the bit-shifted `E4M3` micro-block scale (`max 6 × 448 = 2,688 < 65,504` → **100% bit-exact in FP16**).
   - Input activations are pre-permuted into matching `(0,4),(1,5),(2,6),(3,7)` nibble order (`prepare_bf16_to_fp16`), feeding directly into **`HMMA.884` (FP32 accumulate)** with zero shuffles.
   - **W4A16 precision bonus:** Because Volta multiplies exact unpacked FP16 weights against **FP16 activations (W4A16)** rather than quantizing activations to FP4 (W4A4), it preserves full activation precision while keeping NVFP4's 4.5-bit weight footprint.

## Architecture & Volta `sm_70` Kernel Stack

Upstream NInfer targets Blackwell / Hopper (`sm_100`/`sm_120`) and drops `sm_70`. This port implements native Volta (`mma.sync.aligned.m8n8k4`) tensor-core kernels and runtime scheduling without assuming hardware FP4, FP8, BF16 tensor cores, or TMA. Every active Volta kernel is audited with `cuobjdump` for **`STACK:0 LOCAL:0`**.

### Qwen4-35B-A3B (`Qwen4MoeForCausalLM`)
- **NVFP4 MoE (`nvfp4/v100/h2048_i512_e256_k8.cu`, `routing/route.cu`)**:
  - *Decode*: SplitK=4 fused router + shared `gate_up`/`down` + register-bitonic `select_experts` + `group_small` (zero `cudaMemsetAsync`), double-prefetched `vector_gate_t1`, 16-lane half-warp `vector_down_t1<8>`, and non-persistent 1-tile-per-CTA 8-CTA/SM (`REG:64`, 96 KiB SMEM carveout) `grouped_gate_up_decode_v100` / `grouped_down_decode_v100` with bank-conflict-free SMEM swizzles.
  - *Prefill (B1 / B4)*: 96 KiB SMEM dual-tile `BN=32`/`BN=64` kernels fusing FP16 product emission directly into `grouped_gate_up_prefill` (dropping the intermediate `product_fp32` buffer), `av/bv` register-pipelined `BN=64` (`kBK=64`) and software-pipelined `rs128<false>` (`Down`) small-batch paths, side-stream shared-expert overlap, `kSliceTokens = 8192`, and 4-bit exact FP64 cold fallback guards.
- **QSA 1M-Context Sparse Attention (`qsa/sparse_gqa/v100/`, `qsa/indexer/v100/`, `qsa/prepare/v100/`)**:
  - Hardware `HMMA.884` `sparse_gqa` + 8-query KV-sharing `BlockUnion`, branchless 6-instruction FP8 E4M3 + UE8M0 dequantization, transposed `V_t[256][N+8]` (`LDS.128`), and `Q64` 512-thread QSA indexer (B2) with lazy Hölder stats and quad-coalesced SMEM epilogue.
- **GDN Linear Attention (`gdn/recurrence/v100/chunk64.cu`, `gdn/input_conv/v100/qpn_conv_control.cu`)**:
  - *Prefill (B3)*: lossless 8-warp (4+4 role-split) `BT=64` `HMMA.884` recurrence + deduplicated Q/K `prepare64_kernel` (all 12 instantiations `STACK:0 LOCAL:0`, zero fast-path `ControlFallback64` writes, `1,452 µs` at `T=4096` H=16/32) with FP32 cross-window carry and SMEM-overlaid exact FP64 sequential cold fallback.
  - *Decode*: 6-CTA/SM 8-lane subwarp `M=1` recurrence, software-pipelined (`kBatch=2`) 4-warp `400`-CTA (`5.0` CTAs/SM) single and batched `qpn_conv_control` (sharing FP8 weights across concurrent batch rows with `64x` activation scaling, E4M3 NaN tracking, and zero scratch for `1 <= T <= 8`), and asynchronous `gdn_fold_stream_` overlap via `cudaEventWaitExternal`.
- **Hyper-Connections, Prefill GEMM, PLE, Drafter SWA & Proposal Heads**:
  - Fused `hc::mix` FP8 (`2`-kernel GEMV for `m <= 2` with 256-thread 132-CTA `hc_fused_combine_down`, 4-stream prefetched `hc_fused_reduce_up_gemv`, and zero `cudaMemsetAsync`; `3`-kernel FP16 `HMMA.884` with `64x` input scaling, `kDownSplitSmall=32`, and 96 KiB SMEM carveout for `3 <= m <= 16`; `hc_down_prefill`/`hc_up_prefill` for `17 <= m <= 1024`; 96 KiB SMEM `hc_prefill_prep` + 1 MiB RAII scratch cuBLAS workspace `hc_down` (`-38%`) + fused 8-warp `128×64×32` padded-SMEM `hc_up_collapse_prefill` (`-25.5%`, `-131 MiB` workspace) for `m >= 1025`, plus cold-path FP64 RMSNorm overflow/underflow guards in `norm.cuh`/`norm_word.cuh`).
  - Tensor Core prefill linear GEMM (`prepared_cutlass.cuh`): `cublasGemmEx` (`CUBLAS_GEMM_DEFAULT_TENSOR_OP` / `ALGO3` for `shared_gu`/`shared_dn` / `ALGO13`) with RAII scratch workspace support at `T >= 33` (eliminating the `T=33..127` prefill cliff), `VoltaGemm<128/256>` CUTLASS fallback under CUDA-graph capture, vectorized `volta_finish_gemm_vec8`, and FP64 cold fallback.
  - 3-chain dilation-3 PLE conv (`8,340 B` SMEM), ZFS ARC- & cgroup-aware Host RAM PLE (`ple_placement = "auto"` keeps the 10.7 GiB NF4 table in host RAM on 32 GiB hosts), plus optional external full-BF16 Engram tables (`--ngram-table`, adapted from [WaveCut/ninfer-all](https://github.com/iamwavecut/ninfer-all) & PR #1 by `@mylordmonkeyman`).
  - Load-time in-place `VoltaQpn` FP8/Q8/Q4 prepacking (`prepack_policy.h`, `linear/topk/fp8/v100/`, cross-iteration software-pipelined `volta_direct_qpn` & `SplitK=5` `o_proj`, biased-ALU cross-tile-prefetched `Q4_G64_FP16` optimized proposal head (`-9.6%`) with sound Higham & `126u` 16-step HMMA bounds, `1x`-weight `thin_qpn_hmma` at `17 <= T <= 32`, `SegmentList` zero-spill segmented projections), hardware `HMMA.884` causal drafter SWA (`16–25 µs/call`), MTP decaying prefix inheritance, and standalone/hybrid **Context-Lookup N-Gram Drafting** (`--lookup-ngram`).
- **Workspace Slimming & Opt-In RHT+INT4 G32 KV Cache (B4 / P3.2)**:
  - Slimmed transient workspaces (`950.4 MiB` total device workspace) allow **`--prefill-chunk 8192`** with zero KV regression on Qwen4 Unbound (`786,432` FP8 KV tokens, `>= 534 MiB` free).
  - Hardened register-only **Randomized Hadamard Transform + symmetric group-32 INT4 KV cache** (`--kv-dtype int4`, opt-in) across both dense and QSA attention, plus zero-conflict SMEM swizzle & `8*sms` `W=1` split-K for INT8 dense attention.

### Shared Volta Kernels (Inkling-2-Mini & Qwen3.5/3.8 27B)
- **Dense Attention & Prefill GEMM**: 8-warp `128 rows/CTA` `volta_prefill::prefill_kernel` (`Bc=64` overlayed K/V, register-shuffled `P`, ~55 TFLOPS on V100), hybrid CUTLASS `128×128×32` / `128×256×32` `VoltaGemm` (~85.4 TFLOPS), and vectorized `volta_finish_gemm_vec4`.
- **Inkling-2-Mini**: Softcap `NVFP4_MUL`/`MXFP8` MoE (`BM=128, BN=64` prefill + 128B `__ldcs` decode), 12-warp `96×64` relative-position attention (`hmma_tiled.cuh`), fused `HMMA.884` `loop_message`, `markov::logits` (`804 GB/s`), and zero-workspace BF16 `HMMA.884` (`bf16_a16_volta_hmma.cuh`).

*Key `nsys`-verified Volta `sm_70` findings:* keeping decode NVFP4 MoE single-buffered (`8.8–9.3 KiB` SMEM, 8 CTAs/SM) with 96 KiB SMEM carveout beats double-buffering; constant-offset padded SMEM beats dynamic XOR-swizzle `LOP3.LUT` on `sm_70` (`hc_up_collapse_prefill`, `REG:96`, 2 CTAs/SM); passing just `1 MiB` of temporary scratch workspace to cuBLAS unlocks Split-K on tall-K GEMMs (`hc_down`, `-38%`); `kWarps=4` single-wave CTA grids on 80 SMs beat 2-wave `kWarps=8` grids across GDN/QSA/Split-K projections; and SIMT GEMV beats `HMMA.884` at `m <= 2` in Hyper-Connections while `HMMA.884` dominates at `m >= 3`.

## Benchmarks

### Qwen4-35B-A3B (`9f9ac047` vs `9e15703e`, identical prompts)

Measured on a single **Tesla V100 PCIe 32 GB (170 W cap, `1053 MHz` HBM2)** via `ninfer-serve` (`max_context = 262,144`, `C=4`, Host RAM PLE `10.7 GiB`, `host_capacity = 0B`, Vision `1 GiB`, CUDA graphs, greedy `temperature=0`, `prefill-chunk 8192`):

| Configuration (`chunk=8192`, `9f9ac047` vs `9e15703e`) | KV Tokens | Free VRAM | `p45` (~188t) | `p512` (~764t) | `p4k` (~5.6K) | `p16k` (~23K) | `p32k` (~46K) | `p60k` (~85K) | Code Decode (`ms/rd`) | Prose Decode (`ms/rd`) | 16K Decode (`ms/rd`) | `C=4` Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior `9e15703e` Unbound MTP `K=3` (`fp8`) | `786,432` | `534 MiB` | `90.1 ms` | `3,993` | `5,453` | `5,285` | `5,158` | `5,045` | `209.6` (`13.99`) | `153.1` (`13.99`) | `138.5` (`16.19`) | `304.8` |
| **Unbound MTP `K=3` `optimized` (`fp8`)** | **`786,432`** | **`534 MiB`** | **`89.8 ms`** | **`4,024`** | **`5,575`** | **`5,383`** | **`5,263`** | **`5,145`** | **`223.0` (`12.95`)** | **`190.4` (`12.83`)** | **`133.3` (`14.89`)** | **`316.7`** |
| **Qwen4 DFlash2 `K=7` `optimized` (`fp8`)** | **`858,521`** | **`520 MiB`** | **`93.1 ms`** | **`3,944`** | **`5,585`** | **`5,353`** | **`5,227`** | **`5,100`** | **`231.6` (`13.71`)** | **`174.9` (`12.24`)** | **`144.3` (`14.05`)** | **`316.0`** |
| **Unbound Plain `T=1` (`--spec none`, `fp8`)** | **`951,696`** | **`544 MiB`** | **`90.2 ms`** | **`3,995`** | **`5,577`** | **`5,418`** | **`5,292`** | — | **`126.4` (`7.89`)** | **`126.4` (`7.89`)** | **`111.8` (`8.92`)** | **`290.6`** |
| **Unbound MTP `K=3` (`--kv-dtype int4`)** | **`1,328,196`** | **`534 MiB`** | **`90.9 ms`** | **`3,993`** | **`5,731`** | **`5,215`** | **`4,945`** | — | **`226.6` (`13.14`)** | **`168.2` (`12.87`)** | **`132.6` (`14.37`)** | **`327.4`** |

- **Long-context & Vision (`ninfer-serve`, `qwen4_35b_a3b`, `1053 MHz`):** Verified live up to **121K cold prefill** (`152.8 tok/s` decode at 121K) and **Vision 256×256 PNG** (`153.5 tok/s`, 4/4 quadrants exact).
- **Perplexity (`ninfer-perplexity`, `wikipedia_en.txt`, `2,835` scored tokens, `prefill-chunk 8192`, `linear-state-dtype fp32`, Host RAM PLE):**
  - `qwen4_35b_a3b_unbound.ninfer`: FP8 KV **PPL `6.4780`** (`KV ~430,080`, within `6.4592–6.4913` MoE atomicAdd-tie spread); opt-in RHT+INT4 KV **PPL `6.4848`** (`KV ~520,192`, **`3,983 tok/s`**).
  - `qwen4_35b_a3b.ninfer`: FP8 KV **PPL `6.3534`** (`KV ~430,080`, **`2,763 tok/s`**); `ninfer-ppl-1m-v1 / quick` (`261,161` scored tokens across 4 domains): **PPL `4.6149`** (`1,851 tok/s`).

**Context-Lookup N-Gram Drafting (`ninfer-serve`, `qwen4_35b_a3b`, Host RAM PLE, CUDA graphs, FP8 KV, greedy `temperature=0`, `1053 MHz` — 100% exact-match output across all 5 modes):**

| Serving Mode | Verbatim JSON | C++ Code Refactor | Open Prose | GPU Weights | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `--spec none` (`T=1` baseline) | `116.7 tok/s` (`8.57 ms/st`) | `116.8 tok/s` (`8.56 ms/st`) | `117.8 tok/s` (`8.49 ms/st`) | `19.6 GiB` | Ordinary single-token decode |
| `--spec none --lookup-ngram 5` (`K=7`) | **`437.8 tok/s`** (**3.75×**) | **`325.6 tok/s`** (**2.79×**) | **`117.7 tok/s`** (`0.0%` reg) | `19.6 GiB` | Zero drafter weights (`+600 MiB` KV) |
| `--spec none --lookup-ngram 5 --lookup-draft-tokens 15` | **`497.7 tok/s`** (**4.26×**) | **`330.8 tok/s`** (**2.83×**) | **`117.4 tok/s`** (`-0.3%`) | `19.6 GiB` | **~500 tok/s** with zero neural drafter |
| `--spec dflash2 -k 7 --proposal-head full` | **`466.4 tok/s`** (`16.57 ms/rd`) | **`454.8 tok/s`** (`16.49 ms/rd`) | **`210.0 tok/s`** (`15.18 ms/rd`) | `20.2 GiB` | Best general-purpose DFlash2 default |
| `--spec dflash2 -k 7 --proposal-head full --lookup-ngram 5` | **`491.8 tok/s`** (`15.25 ms/rd`) | `416.0 tok/s` (`15.32 ms/rd`) | `203.8 tok/s` (`14.89 ms/rd`) | `20.2 GiB` | Skips neural drafter on verbatim hits (`-1.3 ms/rd`) |

See [examples/configs/v100-qwen4-35b-a3b.toml](examples/configs/v100-qwen4-35b-a3b.toml) for the full 4-lane serving config.

---

### Inkling-2-Mini (48-layer Looped MoE + PE-Lang Vision + DSpark `K=7`)

Measured on **stock 877.5 MHz HBM2** (170 W, `inkling2_mini.ninfer`, `fp8` global KV + `bf16` SWA KV, CUDA graphs, adaptive DSpark `K=7`, `C=4`, `max_context = 327,680`, ~`511.5K` device KV tokens, `0 B` host cache, `31,842 MiB` peak VRAM):

| Workload / Context Band | Throughput / TTFT | Decode / Notes |
| :--- | ---: | :--- |
| Short Prose (`53` tok) / Code Edit (`217` tok) | `120.1 ms` TTFT | **`73.4 tok/s`** prose / **`151.0 tok/s`** code (`32.9 ms/rd`) |
| Cold Prefill (`1.6K` / `9.1K` / `16.6K` / `33.3K`) | **`2,438 / 2,690 / 2,610 / 2,439 tok/s`** | **`96–106 tok/s`** decode; `TTFT 0.65 / 3.38 / 6.37 / 13.65 s` |
| Vision 256×256 PNG + DSpark `K=7` | `168.8 ms` TTFT | **`159.2 tok/s`** (4/4 quadrants) |
| Concurrent `C=2` / `C=4` | **`107.4` / `157.2 tok/s`** wall | `180.4 tok/s` active sum at `C=4` |
| **`0 → 232K` / `0 → 310K` Cumulative Prefill** | **`3m 06s` / `4m 55s`** | `680 tok/s` marginal at `271K→310K`; `310,168 / 310,212` reused (`3.01 s` warm TTFT, 0 cache losses) |

- **Perplexity (`8K/4K`):** `wikipedia_en.txt` **PPL `5.4466`** (FP8 KV) / **`5.4509`** (BF16 KV, `2,306 tok/s`); `ninfer-ppl-1m-v1 / quick` (`291,842` tok): **PPL `3.9146`** (`1,337 tok/s`). See [examples/configs/v100-inkling2-mini.toml](examples/configs/v100-inkling2-mini.toml).

---

### Qwen3.8 27B (`Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4`)

Measured on **stock 877.5 MHz HBM2** (170 W, `int8` KV, `bf16` linear state, `8.59 GiB` pinned host cache, `prefill-chunk 2048`, DFlash2 `K=7` CUDA graphs, `C=2`, `232K` max context, ~`269.5K` device KV tokens):

| Workload / Context Band | Prefill / TTFT | Decode / Notes |
| :--- | ---: | :--- |
| Short (`40` tok) / 1K (`1,044` tok) | `127.9 ms` / `1,043 ms` (`1,001 tok/s`) | **`98.8`** / **`104.8 tok/s`** (peak `153.4 tok/s`, `34.7 ms/rd`) |
| 6K / 24K Cold | **`1,113`** / **`1,032 tok/s`** | **`91.0`** / **`81.9 tok/s`** |
| Concurrent `C=2` (2×256 tok) | — | **`156.7 tok/s`** aggregate (`78.0 + 78.8`, `31,982 MiB` peak VRAM) |
| **`0 → 230K` Cumulative Prefill** | **`6m 52s`** *(1.71× vs `68f0d17c`)* | `1,023 tok/s` (`0→32K`) → `379 tok/s` (`200K→230K`); `89.2 tok/s` decode at 230K; 0 cache losses across 61-req eviction stress |

- **Perplexity (`8K/4K`, INT8 KV, BF16 state):** `wikipedia_en.txt` **PPL `5.8397`** (`1,068 tok/s`); `ninfer-ppl-1m-v1 / quick` (`261,167` tok): **PPL `4.2388`** (`588 tok/s`).

## Requirements

- **GPU**: NVIDIA Tesla V100 32 GB (`sm_70`)
- **NVIDIA Driver**: **CUDA 12.8+ Linux driver (`>= 570.xx`, e.g. R570–R580; tested on `580.178.04`)** — required at runtime because `Core` uses `cudaMemcpyBatchAsync` (introduced in CUDA 12.8; older CUDA 12.x drivers `<= 565.xx` will fail, and R580 is the final driver series with Volta `sm_70` support)
- **Host RAM**: ~24–32 GiB recommended (Qwen4 Host RAM PLE uses ~10.7 GiB; Qwen3.8 232K with 8.59 GiB host prefix cache peaks at ~11.18 GiB RSS)
- **Toolchain**: Linux x86_64, CMake 3.28+, Ninja, C++20 compiler (GCC 13 tested), **CUDA Toolkit 12.8 or 12.9** (enforced by `cmake/NinferPlatform.cmake`: `Core` requires CUDA 12.8 APIs and CUDA 13.0+ drops `sm_70` compilation)
- **System libraries**: `libcurl >= 7.85`, `liburing >= 2.5`, `hwloc >= 2.5`, `libjpeg`, FFmpeg (see [build-system guide](docs/maintainer/build-system.md))
- **Linux kernel / container notes**: **Linux kernel 5.1+ (`5.x` / `6.x`, tested on `6.12`)** required for `io_uring` (`io_uring_register_files`, `io_uring_register_buffers`, `IORING_OP_READ_FIXED`; `4.x` kernels are unsupported), with `kernel.io_uring_disabled=0`, unlimited `memlock`, and `io_uring` allowed in your container seccomp profile under Podman/Docker

## Build

```bash
git clone https://github.com/drcain1/ninfer-volta.git
cd ninfer-volta
cmake --preset v100-release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DNINFER_ENABLE_DISTRIBUTED=OFF
cmake --build --preset v100-release --parallel 2
```

Binaries (`ninfer`, `ninfer-serve`, `ninfer-perplexity`) are built in `build/v100-release/apps/` alongside shared libraries in `build/v100-release/lib/`. On 32 GiB hosts, `--parallel 2` avoids memory pressure during large CUDA template compilations. Use `v100-dev` to build unit and model tests (see [tests/README.md](tests/README.md)).

## Model Artifacts

- **Qwen4-35B-A3B & Inkling-2-Mini:** Work directly with standard upstream v3 `.ninfer` artifacts (**no repacking required**; Volta weights are prepacked in place on GPU at load time).
- **Qwen3.5/3.8 27B:** Uses `pack_volta` v3 `.ninfer` artifacts (see [weight conversion](docs/weight-conversion.md) and [v2 upgrade tool](tools/upgrade_ninfer_v2_to_v3.py); existing `pack_volta` artifacts with DFlash2 weights work directly):

```bash
python3 -m tools.artifact.pack_volta model-v3.ninfer model-volta-v3.ninfer
```

## Serving

### Qwen4-35B-A3B (recommended)

4-lane adaptive **DFlash2 `K=7` + Vision + CUDA graphs** at **262K context** (`858.5K` FP8 KV tokens, direct upstream `.ninfer` artifact):

```bash
./build/v100-release/apps/ninfer-serve \
  --config examples/configs/v100-qwen4-35b-a3b.toml \
  /path/to/qwen4_35b_a3b.ninfer
```

Or with explicit CLI flags:

```bash
./build/v100-release/apps/ninfer-serve /path/to/qwen4_35b_a3b.ninfer \
  --host 127.0.0.1 --port 8080 --model-id qwen4-35b-a3b \
  --max-context 262144 --context-capacity auto \
  --kv-dtype fp8 --linear-state-dtype fp32 --ple-placement auto \
  --host-cache-capacity 0B --memory-headroom 512MiB \
  --prefill-chunk 8192 --max-concurrency 4 --prefix-reuse --cuda-graph \
  --spec dflash2 --draft-tokens 7 --proposal-head optimized \
  --preserve-thinking --vision --vision-memory-budget 1GiB \
  --pending-timeout 600s --gpu-timing
```

Useful Qwen4 options:
- **MTP-only artifacts (`qwen4_35b_a3b_unbound.ninfer`):** replace `--spec dflash2 --draft-tokens 7` with `--spec mtp --draft-tokens 3`.
- **Opt-in RHT+INT4 KV cache (+68.9% KV capacity, ~1.33M tokens on Unbound):** change `--kv-dtype fp8` to `--kv-dtype int4`.
- **Zero-drafter n-gram lookup drafting:** replace `--spec ...` with `--spec none --lookup-ngram 5 --lookup-draft-tokens 15`.

### Inkling-2-Mini

```bash
./build/v100-release/apps/ninfer-serve \
  --config examples/configs/v100-inkling2-mini.toml \
  /path/to/inkling2_mini.ninfer
```

### Qwen3.8 27B

```bash
./build/v100-release/apps/ninfer-serve /path/to/model-volta-v3.ninfer \
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b \
  --max-context 232000 --context-capacity auto --kv-dtype int8 \
  --linear-state-dtype bf16 --prefill-chunk 2048 --max-concurrency 2 \
  --host-cache-capacity 9221505024B --prefix-reuse \
  --cuda-graph --spec dflash2 --draft-tokens 7 --spec-length-policy fixed \
  --proposal-head optimized --preserve-thinking --vision \
  --pending-timeout 600s --gpu-timing
```

See [CLI](docs/cli.md), [serving](docs/serving.md), and [startup configuration](docs/startup-configuration.md) for the full option set.

## Verification & Scope

- **Zero register spills (`STACK:0 LOCAL:0`)** audited via `cuobjdump` across all **718/718** functions in the 14 packed Qwen4 + Q4 + PLE Volta `sm_70` production `.cu.o` objects (NVFP4 MoE, GDN `BT=64` / `recurrent` / `qpn_conv_control`, QSA `HMMA.884` / `BlockUnion` / `Q64` indexer / RHT+INT4 KV, `hc::mix` FP8, `VoltaQpn` linear & Q4 proposal heads, PLE conv, INT8/INT4 dense attention), with zero `cudaMemsetAsync(` calls in production linear, GDN, and gated-residual ops.
- **Sanitizer & safety verified:** `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck --racecheck-report hazard`, `0` errors / `0` hazards / `0` warnings) across `gated_residual` FP8, `q4` `VoltaQpn`, `linear_add`/`linear_swiglu` FP8, GDN `qpn_conv_control`, and NVFP4 `moe_block_scaled`; unified `prepack_policy.h` KV/workspace planning (`ninfer_qwen4_loading_test` PASS); cold-path FP64 RMSNorm guards; and alignment-hardened 16-step Q4 `VoltaQpn`. (Strict worst-case synthetic-adversarial FP64-certified build remains preserved at commit `f12e2d3a6`.)
- **FP64-reference op & real-model suites green (0 failures, 0 skipped):** 16/16 core GPU op suites (`7,000+` cases: `ninfer_gated_residual_test`, `ninfer_moe_block_scaled_test`, `ninfer_moe_test`, `ninfer_moe_softcap_test`, `ninfer_linear_projection_test` `fp8`/`nvfp4`/`q4`, `ninfer_linear_add_test`, `ninfer_linear_swiglu_test`, `ninfer_linear_pair_test`, `ninfer_linear_bias_test`, `ninfer_linear_topk_test`, `ninfer_gdn_input_proj_conv_record_test`, `ninfer_gdn_input_proj_conv_snapshot_test`, `ninfer_gated_delta_net_test`, `ninfer_gdn_control_test`, `ninfer_qsa_sparse_gqa_test`, `ninfer_qsa_indexer_test`) plus `ninfer_qwen4_loading_test`, `ninfer_ple_test`, `ninfer_softmax_attention_test`, `ninfer_sliding_window_attention_test`, `ninfer_relative_softmax_attention_test`, and real-model Qwen4 / Inkling-2-Mini / Qwen3.8 loading, CUDA-graph speculative, and lossless `ninfer-perplexity` suites.

**Known limitations / out of scope:**
- Qualified strictly on **single-GPU NVIDIA Tesla V100 32 GB** (`-DNINFER_ENABLE_DISTRIBUTED=OFF`).
- V100 16 GB, multi-GPU tensor/expert parallelism (e.g., 2×16 GB SXM2 TP2), and multi-GPU-only models (`GLM-5.3-Flash`, `Qwen3.6-35B-A3B`) are not currently ported or tested on `sm_70`.

## Credits & License

Built on [Neroued/NInfer](https://github.com/Neroued/ninfer), with Volta porting work building on [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100), `ninfer-v100-fast`, and Infernix, plus prefill optimization inspiration from `u/ddominico` and optional external BF16 Engram support adapted from [WaveCut/ninfer-all](https://github.com/iamwavecut/ninfer-all). Exact provenance and retained third-party notices are in [third_party/volta/NOTICE](third_party/volta/NOTICE).

Licensed under [Apache 2.0](LICENSE).
