# Banz Gaudi 2 Engine

[![CI](https://github.com/LiquidLava1990/banz-gaudi2-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/LiquidLava1990/banz-gaudi2-engine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LiquidLava1990/banz-gaudi2-engine?display_name=tag)](https://github.com/LiquidLava1990/banz-gaudi2-engine/releases/tag/v1.6.1)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![Hardware: Intel Gaudi 2](https://img.shields.io/badge/Hardware-Intel%20Gaudi%202-0071C5.svg)](#verified-intel-gaudi-2-silicon-benchmarks)

**Bare-metal LLM and Vision inference engine for Intel Gaudi 2. Zero PyTorch. Zero vLLM. Zero SynapseAI.**

Banz F1 replaces the Python/PyTorch/SynapseAI serving stack with a unified C++20 **Common Core** (`engine/include/banz/core/`), single-CCB `PreparedChain v2` compiler (`24-SOB SM1` barrier collapse), LUT-free Gaudi 2 TPC-C kernels, native 182-dword MME descriptor codegen, direct `900 Gbps/card` 1-Chain In-Chain RoCEv2 collectives, unified decoder serving (`banz_decoder_serve`), hot-expert second copies (`holders_r14.txt`), tiered `64 GiB` host-RAM KV offload, prefix-sticky self-healing DP4 routing, and a Rust OpenAI/Anthropic HTTP/SSE server.

- **Common Core governance:** `994` switches read (`985` registered + `9` announced `ds52` switches, `330` lever keys, `0` problems), `0` model-name violations across `313` core files, `0/8` uncorrected volatile ECC on live 8-card silicon.
- **Standalone core repo:** Looking only for the bare-metal graph compiler, Common Core headers, TPC-C/MME kernels, ARC tooling, and offline unit tests? See **[banz-gaudi2-core](https://github.com/LiquidLava1990/banz-gaudi2-core)** *(formerly `banz-gaudi-compiler`)*.
- **Public benchmark suite:** End-to-end coding/agent grades below were run with **[real-work-llm-bench](https://github.com/LiquidLava1990/real-work-llm-bench)** (`--max-tokens 4096 --effort low --judge local`, SHA256-locked prompts, sandbox-executed grading).

---

## Supported and Benchmarked Models

The engine and compiler are completely **weight-agnostic**. Live Wave 48 benchmarks for DeepSeek-V4.1-Flash-1214 and Muse-Glimmer-1.5-30B ran on abliterated checkpoints; upstream base checkpoints, fine-tuned weights, or any `--overlay` `.safetensors` patch packed with `tools/banz_pack.py` (or runtime steering via `engine/include/banz/runtime_patch.hpp`) share identical tensor shapes and identical silicon speed. No abliteration patch, refusal-modification script, or weight overlay binary is distributed in this repository.

| Model | Topology | Packed Size | Context & Vision | Highlight Live Silicon Result |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash-1214** | 4x Gaudi 2 (TP4/EP4) | ~73.5 GiB/rank packed + Engram + Vision | `262K` ctx, `64 GiB` host KV offload, **Vision 4/4 PASS** | **`160.3 tok/s`** 4K 1c (`+8.7%`, `0.62s` TTFT), **`232.7 tok/s`** 4K 4c (`+15.0%`), **`379.7 tok/s`** 4K 8c, **`486.6 tok/s`** 4K 12c, **`570.1 tok/s`** 4K 16c, **`90.4 tok/s`** 40K 1c (`+29.1%`), **`133.5 tok/s`** 40K 2c (`+13.0%`) |
| **Muse-Glimmer-1.5-30B** | 4x Gaudi 2 (DP4, TP1/card) | `27.2 GiB`/card FP8 (`per_nblk128`) + 5-layer DFlash2 block drafter + Vision | `262K` ctx, `rows=2049`, `prompt-rows=512`, **Vision 5/5 PASS** (`358-1142 ms`) | **`853.3 tok/s`** 4K 16c, **`715.3 tok/s`** 4K 8c, **`525.0 tok/s`** 14K 8c DP4 (`+22.8%` 40K 1c and `-42.9%` 4K 4c TTFT vs prior baseline) |
| **Qwen4-35B-A3B** | 1x Gaudi 2/worker (TP1/DP4) | FP8 + DFlash2 + Vision | `524K` served ctx, **Vision PASS** | **`357.3 tok/s`** greedy math, **`305.9 tok/s`** sampled math, **`256.5 tok/s`** sampled code (`1,342.8 tok/s` bare `B=32`) |
| **GLM-5.3-Flash / GLM-5.3** | 4x Gaudi 2 (TP4) | FP8 / W4A16 | `256K` served ctx (`high` thinking) | **`237.8 / 204.0 tok/s`** live DFlash2 solo, **`796.1 tok/s`** bare `B=32`, **`212.4 / 195.8 tok/s`** sparse 4K/8K (`B=16`) |

---

## Verified Intel Gaudi 2 Silicon Benchmarks

Measured directly on real Intel Gaudi 2 silicon (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM2E bandwidth/card, `0/8` uncorrected volatile ECC). See [BENCHMARKS.md](./BENCHMARKS.md) for full tables and reproduction commands.

### Live Production Summary (`ds53` DeepSeek TP4 & Wave 48 Glimmer DP4, `0/8` ECC)

| Workload | `4K` | `14K` | `40K` | Health & Parity |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash-1214 TP4** (`ds53`, `arm_champ_full`, live) | `1c 160.3`, `4c 232.7`, `8c 379.7`, `12c 486.6`, `16c 570.1 tok/s` | `1c 92.7`, `4c 183.6 tok/s` | `1c 90.4`, `2c 133.5 tok/s` | `8/8` exact parity, Vision `4/4 PASS`, `reruns=0`, `0/8` ECC |
| **Muse-Glimmer-1.5-30B DP4** (`G4`, graded `real-work-llm-bench`, `0` faults) | `1c 73.6`, `4c 154.8`, `8c 715.3`, `16c 853.3 tok/s` | `1c 35.1`, `4c 109.2`, `8c 525.0 tok/s` | `1c 14.4`, `4c 82.2 tok/s` | Vision `5/5 PASS`, `30.2-33.1 GiB/card` free HBM, `0` router errors, `0` failovers, `20/47` graded |

> **Promoted `ds53` defaults (`deploy/dsv41/ds53_tp4.env`):** Enables `BANZ_CORE_TIGHT_STEP_BUCKETS=1` (`200 MiB` `hbm_shared` LRU, `0` forbidden host spills), `BANZ_CORE_CM_ECB_PATCH=1` (`6.1-14.2 us` patch vs `793-868 us` build on live silicon), `BANZ_CORE_MULTISTEP_CHAIN=1` (flat decode chain, `25 -> 4` doorbells at `b=6`), and the Rust warm-turn tokenize cache fix (`90.5 -> 5.4 ms` at `16c`, `16.8x`). Wave-5 opt-in switches verified on real silicon (`DSpine2-b8` `0.142 -> 2.948` mean accept + Vision `4/4`, `BANZ_DSV41_KV_QUANT=1` + `BANZ_DSV41_MME_IDX=1` + `BANZ_CORE_HOT_SKEW_ALLOC=1`, and fused `banz_route_rows4_prune_f32.o` hitting `4K 4c 245.1 / 8c 385.7 tok/s`) remain **off by default** (see [BENCHMARKS.md](./BENCHMARKS.md)).

---

## Why Banz F1 vs Traditional Gaudi 2 Stacks

| Dimension | PyTorch + vLLM + SynapseAI | **Banz F1 Engine (Bare-Metal Common Core)** |
| :--- | :--- | :--- |
| **Runtime Dependencies** | PyTorch, Python GIL, `libSynapse.so` | **Zero PyTorch, zero vLLM, zero `synLaunch`** |
| **Step Dispatch Overhead** | `5-15 ms/step` + graph-cache stalls | **Single-CCB `PreparedChain v2` + `24-SOB SM1`** (`256 B` CCB, outer bars `683 -> 21`, `< 0.06 ms/step` host) |
| **Model Reuse** | Per-model forks | **Unified Common Core (`engine/include/banz/core/`)**, `985/985` registered switches, `0` model-name violations |
| **Dynamic Sparse MoE** | Host sync or TPC fallback | **Wave MME (`2,248.7 GB/s` = `91.8%` HBM roof)** + hot-expert second copies (`holders_r14.txt`) + on-card route planning |
| **Penalized Sampling** | Host full-vocab logit readback | **On-card 24-TPC CoW penalty masking** (`device_penalty_mask=on`, `2.30x` at `B=8`, `2.85x` at `B=16`) |
| **Multi-Card Collectives** | HCCL / host-synchronized hops | **Direct RoCEv2 (`900 Gbps/card`, `>= 64 KiB`)**, deterministic fixed-order FP32 reduce, `compute1` ARC doorbell |
| **HTTP Control Plane** | Python asyncio / uvicorn | **Rust (Axum/Tokio)** OpenAI & Anthropic SSE + radix prefix cache + `64 GiB` host KV offload + sticky DP4 router |

---

## Key Components

1. **Common Core (`engine/include/banz/core/`, `engine/src/core/`):** Shared attention, experts, drafts (DFlash2/MTP/suffix/DSpine2), fused decoder (`banz_decoder_serve`), chain/SCAL dispatch, KV paging, and serve-loop utilities used by every model family with zero model-name leakage (`tools/check_model_names.py`).
2. **Direct-SCAL Compiler & Kernels (`engine/`, `kernels/`, `tpc_kernels/`, `arc_fw/`):** Native 182-dword MME descriptor codegen (`16/16` embedded golden shapes), LUT-free Gaudi 2 TPC-C kernels (`meta4=0x00`, `.rodata=0`, `0` inner spills), `core_fused_post_norm_row_quant_f8` and row-quant fusions, FP4 MLA KV kernels, direct RoCEv2 collectives, and ARC firmware verification/tooling.
3. **Production Model Runners & Addons (`tools/`, `addons/dsv41/`):** `banz_dsv41_runner` (TP4/EP4 DeepSeek + Vision + Engram + hot-expert holders), `banz_decoder_serve` (unified FP8 decoder + 5-layer DFlash2 block drafter + Vision), `banz_qwen4_runner` / `banz_qwen4_tp_runner`, `banz_glm53_runner`, and `banz_unified_runner`.
4. **Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):** Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models`, `/health`, and Prometheus `/metrics`, with radix prefix caching, tiered host RAM KV offload, structured outputs, tool parsers, and watchdog supervision.
5. **Onboarding, Configs, Packing & Routing (`deploy/`, `models/`, `tools/`):**
   - Portable live switch sets: `deploy/dsv41/ds51_tp4.env` + `deploy/dsv41/holders_r14.txt`, and `deploy/muse_glimmer/mg9_dp4.env` + `deploy/muse_glimmer/scal-mg-1024-224.json` + `deploy/muse_glimmer/router_settings.json`.
   - Model specs including `models/deepseek_v4_1_flash_1214.json` and `models/card_ready/muse_glimmer.spec.json` (with 5-layer `block_drafter`).
   - Weight-agnostic packer `tools/banz_pack.py` (supports `--overlay` `.safetensors`), inspector `tools/banz_forge.py`, prefix-sticky router `tools/banz_dp4_router.py`, and fidelity suite `tools/banz_fidelity_eval.py`.

---

## Quickstart

See [QUICKSTART.md](./QUICKSTART.md) for complete setup, kernel compilation, weight packing, DeepSeek-V4.1-Flash TP4 and Muse-Glimmer-1.5-30B DP4 launch commands, and benchmark verification.

```bash
# 1. Build compiler library, runners, and CPU CTest suite
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure -E "^(test_weight_upload|core_engine_dry_.*|dirty_state_sim_.*)$"

# 2. Verify static governance gates
python3 tools/check_model_names.py
python3 tools/lever_register.py check

# 3. Build and test the Rust OpenAI/Anthropic HTTP/SSE server
cd server && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace --jobs 8 && cargo build --release --jobs 8 && cd ..

# 4. Pack any checkpoint (upstream base, fine-tuned, or with --overlay <file.safetensors>)
python3 tools/banz_pack.py --model /data/models/My-Model --spec models/my_model.json \
  --tp 1 --pack --out /data/packs/my_model_tp1 --jobs 8
```

---

## Documentation Index

- [QUICKSTART.md](./QUICKSTART.md) - Fresh Gaudi 2 setup, build, packing, DeepSeek TP4 & Muse-Glimmer DP4 launch recipes
- [BENCHMARKS.md](./BENCHMARKS.md) - Complete Wave 47-48 `real-work-llm-bench`, Vision, single-card lift, and historical roofline tables
- [ARCHITECTURE.md](./ARCHITECTURE.md) - Common Core, compiler, unified decoder, Rust control plane, DP4 router, and lever registry
- [CHANGELOG.md](./CHANGELOG.md) - Versioned release history (`v1.6.1`, `v1.6.0`, `v1.5.0`, `v1.4.0`, `v1.3.0`, `v1.2.0`, `v1.1.0`, `v1.0.0`)
- [SPEED_LEVERS.md](./SPEED_LEVERS.md) and [levers/SPEED_LEVERS.md](./levers/SPEED_LEVERS.md) - Generated 985-switch lever index (`levers/register.json`)
- [docs/DESK.md](./docs/DESK.md), [docs/FOUNDRY.md](./docs/FOUNDRY.md), [docs/NEW_MODEL.md](./docs/NEW_MODEL.md)
- [SECURITY.md](./SECURITY.md) - Vulnerability reporting policy
- [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) - Commercial dual-licensing terms

---

## Licensing

`banz-gaudi2-engine` *(formerly `banz-f1-engine`)* is dual-licensed under the **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)** (see [LICENSE](./LICENSE)) and a **Commercial License** (see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md)). Third-party permissive components retain their original Apache-2.0 / MIT terms (see [NOTICE](./NOTICE)).
