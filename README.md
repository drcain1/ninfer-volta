# NInfer

NInfer is a C++ LLM inference engine built around hardware efficiency and clean system boundaries. It runs the same native runtime from a single GPU to multi-node clusters and disaggregated Prefill/Decode deployments, serving standard OpenAI and Anthropic APIs.

## Core Ideas

- **Native C++ end to end**: HTTP serving, request scheduling, context memory management, distributed coordination, and GPU execution live in one cohesive native codebase with no Python control plane in the runtime path.
- **Portable core, hardware-specific execution**: Model programs and runtime planes stay target-agnostic while each hardware target optimizes its own kernels, memory layouts, and communication backends directly against physical limits.
- **Unified single-node and cluster serving**: `ninfer-serve` handles direct inference and multi-node execution; `ninfer-router` provides a pure-CPU front door for multi-instance routing and disaggregated Prefill/Decode pools.
- **Predictable deployment**: Offline conversion packages models into self-contained `.ninfer` artifacts, and startup validates topology and physical memory budgets (`--dry-run`) before allocating GPUs.

## Supported Targets & Models

| Target (`NINFER_TARGET`) | Hardware / Architecture | Produced Binaries |
|---|---|---|
| `rtx5090` | NVIDIA RTX 5090 (`sm_120a`, `x86_64`) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `spark` | NVIDIA DGX Spark / GB10 (`sm_121a`, `aarch64`) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `v100` | NVIDIA Tesla V100 (`sm_70`, `x86_64`, CUDA 12.8.1) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `cpu-only` | Any Linux host (`x86_64` / `aarch64`, no GPU toolkit) | `ninfer-router`, `ninfer-worker`, CPU test suite |

Supported open-source model families: **Qwen4** (`Qwen4-35B-A3B`, including companion n-gram tables and DFlash/DFlash2), **Qwen3.5 / 3.6 / 3.8** (dense and MoE, including vision and MTP), **GLM-5.3-Flash** (`glm5next`, including vision and MTP/DFlash2), and **DeepSeek-V4.1-Flash** (`deepseek_v41`, including vision, CSA2/Engram, and DSpark). See [Adding New Models](docs/architecture/model-onboarding.md) and [Operator & Platform Extension](docs/architecture/op-and-platform-extension.md) to extend support to additional architectures or GPU targets.

## Quick Start

Requires Linux, CMake `>= 3.25`, Ninja, a C++20 compiler, and standard system development packages (see [Build & Deployment](docs/deployment.md) for prerequisites, container builds via [Dockerfile](Dockerfile), and pure-CPU builds).

### Build

```bash
# GPU target (rtx5090 or spark)
cmake --preset rtx5090-release
cmake --build --preset rtx5090-release --parallel

# Pure-CPU build and unit test suite
cmake --preset cpu-only-release
cmake --build --preset cpu-only-release --parallel
ctest --preset cpu-only-release --output-on-failure
```

### Convert a Model

Install the Python converter dependencies (`pip install -r tools/convert/requirements.txt`), inspect built-in official recipes with `--list-recipes`, and convert a checkpoint:

```bash
python3 -m tools.convert --list-recipes

python3 -m tools.convert \
  --model /path/to/checkpoint \
  --recipe <official_recipe_or_path.py> \
  --out /path/to/model.ninfer
```

### Validate and Serve

Copy a starting-point configuration from [examples/configs/](examples/configs/README.md), validate it with `--dry-run`, and start serving:

```bash
cp examples/configs/rtx5090/qwen4-35b-a3b.toml serve.local.toml
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml --dry-run
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml
```

Query the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

## Benchmarks

Evaluation covers cold-cache operator microbenchmarks, direct engine sweeps (`ninfer-bench`), and native end-to-end serving suites (`python3 -m tools.bench.serve`). See [docs/performance/methodology.md](docs/performance/methodology.md) and [tools/bench/README.md](tools/bench/README.md) for methodology and CLI usage; target reports with documented clock and power conditions live under `docs/performance/<target>/`.

## Tesla V100 (`sm_70`)

This fork targets NVIDIA Tesla V100 (`sm_70`) on CUDA 12.8.1 while staying aligned with upstream NInfer v2.

### Build, Test, and Serve

```bash
# Configure and build all targets with -Werror
cmake --preset v100-release
cmake --build --preset v100-release --parallel

# Run full CPU, GPU, operator, synthetic, and cuobjdump spill-gate tests
ctest --preset v100-release --output-on-failure

# Validate V100 config and start serving
cp examples/configs/v100/qwen4-35b-a3b.toml serve.local.toml
./build/v100-release/apps/ninfer-serve --config serve.local.toml --dry-run
./build/v100-release/apps/ninfer-serve --config serve.local.toml
```

Container build (CUDA 12.8.1):

```bash
docker build -t ninfer:v100 \
  --build-arg NINFER_TARGET=v100 \
  --build-arg CUDA_DEVEL_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  --build-arg CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04 .
```

### Measured 5-Cycle A/B vs `archive/v1-volta` (`9f9ac047`)

Measured on Tesla V100-PCIE-32GB (HBM2 1053 MHz, Qwen4-35B-A3B, FP8 KV, FP32 GDN, host n-gram table, `--prefill-chunk 8192`, cold prefix cache, 5 alternating cycles per side, 0 errors):

| Workload | `archive/v1-volta` (`9f9ac047`) | V100 v2 (`volta`) | Delta |
|---|---:|---:|---:|
| Prefill `p512` (501 tok) | 2,251.7 tok/s | 3,311.4 tok/s | +47.1% |
| Prefill `p4k` (3,964 tok) | 5,730.1 tok/s | 5,665.8 tok/s | -1.1% |
| Prefill `p16k` (16,655 tok) | 5,342.9 tok/s | 5,483.7 tok/s | +2.6% |
| Prefill `p32k` (33,425 tok) | 5,185.8 tok/s | 5,290.7 tok/s | +2.0% |
| Decode `B=1` plain | 124.5 tok/s | 125.1 tok/s | +0.5% |
| Decode `C=4` plain | 312.7 tok/s | 266.5 tok/s | -14.8% |
| MTP `K=3` (code / prose) | 208.7 / 210.3 tok/s | 196.0 / 194.6 tok/s | -6.1% / -7.4% |
| DFlash2 `K=7` (code / prose) | 244.3 / 203.2 tok/s | 200.6 / 166.1 tok/s | -17.9% / -18.3% |
| DFlash2 `K=7` `C=4` decode | 328.5 tok/s | 277.4 tok/s | -15.6% |
| Cold startup (plain / DFlash2 / MTP) | 78.5 / 84.9 / 91.9 s | 67.0 / 70.1 / 78.6 s | -14.6% / -17.4% / -14.4% |

Notes: v2 DFlash2 matches or exceeds v1 token acceptance per round; the v1 lead on speculative workloads comes from v1's cost-model adaptive `K` scheduler vs v2's fixed `K=7` (`--spec-adaptive 0`), and `C=4` plain runs at 99.8% GPU utilization (`284.5 tok/s` direct engine).

### Upgrading from Legacy V100 (`archive/v1-volta`)

See [docs/migration.md](docs/migration.md) for the full v1 to v2 flag table. Common V100 flag renames:

- `--ple-placement` -> `--ngram-placement`
- `--memory-headroom` -> `--device-headroom` and `--host-headroom`
- `--spec-backend dflash2` -> `--speculative dflash`
- `--proposal-head optimized` -> `--proposal-head dedicated`
- `--no-prefix-reuse` -> `--prefix-cache 0`

## Documentation

Full index: **[docs/README.md](docs/README.md)**

- [Build, Deployment & Operations](docs/deployment.md)
- [Web Dashboard](dashboard/README.md)
- [Configuration Reference](docs/configuration.md)
- [Weight Conversion](docs/weight-conversion.md) and [Artifact Format](docs/artifact-format.md)
- [Architecture Overview](docs/architecture/layered-architecture.md)
- [Upgrading from Legacy NInfer (`archive/v1`)](docs/migration.md)

## Contributing & License

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an Issue or pull request.

NInfer is licensed under the [Apache License 2.0](LICENSE).
