# Verified Intel Gaudi 2 Silicon Benchmarks & Fidelity Report

All throughput, latency, context-scaling, Vision, roofline, and grading numbers below were measured directly on real **Intel Gaudi 2** silicon hardware (`96 GiB HBM2E/card`, `2.45 TB/s` peak HBM2E bandwidth per card, `24 TPC cores`, `4 MME cores` in 2 Master/Slave pairs, `48 MiB` on-chip SRAM, `21 x 100 Gbps` internal scale-up RoCEv2 NICs per card, `0/8` uncorrected volatile ECC).

> **Model note:** The live Wave 48 benchmarks for DeepSeek-V4.1-Flash-1214 and Muse-Glimmer-1.5-30B ran on abliterated checkpoints. Because `banz-gaudi2-engine` is weight-agnostic, upstream base checkpoints, fine-tuned weights, and `--overlay` packs share identical tensor shapes and identical silicon throughput. No abliteration patch or weight overlay is included in this repository.

---

## 1. Promoted `ds53` DeepSeek-V4.1-Flash-1214 TP4 Live Silicon Results (Modules `0-3`, `0/8` ECC)

- **Config:** `deploy/dsv41/best_config.env` + `deploy/dsv41/ds53_tp4.env` (`BANZ_CORE_TIGHT_STEP_BUCKETS=1`, `BANZ_CORE_CM_ECB_PATCH=1`, `BANZ_CORE_MULTISTEP_CHAIN=1`, `BANZ_CORE_ASYNC_HOST_PIPE=1`, `BANZ_DSV41_MTP_MAX_SLOTS=24`, `MAX_SEQS=24`).
- **Health & Parity:** `status=ok`, `boot_check=pass`, `reruns=0`, `refused_twice=0`, `8/8` exact smoke parity, **Vision `4/4 PASS`**, `sbe=0 dbe=0` across all 8 cards.
- **Measured Host Overheads (Live Silicon / Rust Suite):** In-place compact MoE ECB patching measured **`6.1-14.2 us` patch vs `793-868 us` build** (`0` wrong, `0` refused); Rust warm-turn tokenize cache fix measured **`90.5 -> 5.4 ms` at `16c` (`16.8x`)**.

| Prompt Context | Concurrency | `ds51` (W48) | `ds52` | Promoted `ds53` (Live) | Slow-Lane tok/s | Mid TTFT | vs `ds51` | vs `ds52` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`4K`** | `1c` | `147.5` | `159.3` | **`160.3`** | `181.4` | `0.62s` | **`+8.7%`** | **`+0.6%`** |
| **`4K`** | `4c` | `202.3` | `235.6` | **`232.7`** | `72.9` | `0.70s` | **`+15.0%`** | `-1.2%` |
| **`4K`** | `8c` | `368.9` | `373.3` | **`379.7`** | `48.0` | `1.05s` | **`+2.9%`** | **`+1.7%`** |
| **`4K`** | `12c` | `-` | `459.7` | **`486.6`** | `45.9` | `0.03s` | `-` | **`+5.9%`** |
| **`4K`** | `16c` | `-` | `525.9` | **`570.1`** | `33.7` | `0.03s` | `-` | **`+8.4%`** |
| **`14K`** | `1c` | `111.5` | `94.7` | **`92.7`** | `182.3` | `2.04s` | `-16.9%` | `-2.1%` |
| **`14K`** | `4c` | `185.6` | `179.6` | **`183.6`** | `47.6` | `5.52s` | `-1.1%` | **`+2.2%`** |
| **`40K`** | `1c` | `70.0` | `71.8` | **`90.4`** | `171.0` | `4.54s` | **`+29.1%`** | **`+25.9%`** |
| **`40K`** | `2c` | `118.1` | `130.5` | **`133.5`** | `91.7` | `4.93s` | **`+13.0%`** | **`+2.3%`** |

### Tested on Real Silicon and Kept Off by Default (`ds53` Wave-5 & `ds52` A/B Matrix)

| Switch / Arm | Real Silicon Result (`--max-tokens 1500`) | Parity / Vision | Reason Kept Off |
| :--- | :--- | :--- | :--- |
| `BANZ_CORE_DSPINE2=1` + `BANZ_CORE_DSPINE2_MME=1` (`arm7_dspine2_fixed`, L18a/L18b/L19) | `mean_accept 0.142 -> 2.948` (`10,564` checks, `31,132` accepted), `15.0 ms/draft`, smoke `66.0 / 96.9 / 128.8 tok/s` | `5/8`, **`4/4`** (5K OK) | L18b/L19 fixed accuracy, Vision & prefill, but `15.0 ms` drafter + 9-row verify is slower than built-in DSpark |
| `BANZ_DSV41_KV_QUANT=1` + `BANZ_DSV41_MME_IDX=1` + `BANZ_CORE_HOT_SKEW_ALLOC=1` (`arm6_kvq_mmeidx_skew`, L16/L20) | `+3.53 GiB/card` free HBM (`11.05 GB`), 128 skewed FP8 slots, `4K 154.9/218.1/139.9/97.8/109.2`, `40K 15.1/20.4` | **`8/8`**, **`4/4`** | Extra per-tile FP4-to-BF16 unpack launch inside `MME_IDX=1` hurts `8c-16c` and `40K` |
| `BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB=0.94`, `MIN_TOPK=4`, `DSA_TOPK=512` (`arm8_fused_prune_ab`, L21 fused) | `4K 1c 149.3`, `4c 245.1 (+4.0% vs ds52)`, `8c 385.7 (+3.3% vs ds52)` (`+19.7%` 4c vs unfused `arm4`) | `4/8`, **`4/4`** | Lossy routing (drops trailing experts); kept opt-in off for exact-parity default |
| `BANZ_CORE_MOE_ONCARD_ROUTE=1` (`arm2b_l14_route`) | `1c 117.5`, `4c 218.2`, `8c 334.8 tok/s` | `8/8`, `4/4` | `-25.6%` (`1c`) / `-10.5%` (`8c`) vs host ECB-patched route |
| `BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB=0.94`, `MIN_TOPK=4`, `DSA_TOPK=384` (`arm4_l17_optin` unfused) | `1c 143.9`, `4c 204.7`, `8c 356.6 tok/s` | `4/8`, `4/4` | Separate sync prune launch cost more than dropped experts saved (replaced by L21 fused) |
| `BANZ_DSV41_MME_ATTN_FP8=1` (W48 coherent check) | `735 ms` QK / `782 ms` QK+PV vs `596-603 ms` BF16 | Coherent | `+23%` to `+31%` slower at `5K` TTFT than BF16 |
| `BANZ_DSV41_ROCE_KSOB_SRAM=1` / `BANZ_CORE_DIRECT_CHAIN_TREE=1` | `0.004-0.015 ms` / negative at `8c-16c` | Offline | Insufficient gain / regression at high concurrency |

---

## 2. Wave 48 Live Production Fleets (`real-work-llm-bench`, `0/8` ECC)

Graded using **[real-work-llm-bench](https://github.com/LiquidLava1990/real-work-llm-bench)** (`--max-tokens 4096 --effort low --judge local`, `0` faults, `0` errors). Longer coding prompts that exceeded the `4096` token test cap were marked length-limited rather than runtime failures.

### Common Core & Build Certification

| Check | Result |
| :--- | :--- |
| `tools/check_model_names.py` | **`0` problem(s)** (`312` core files, `3,713` mentions) |
| `tools/lever_register.py check` | **`985/985` switches registered**, `330` lever keys, **`0` problem(s)** |
| 8-card `hl-smi` ECC health | **`sbe=0`, `dbe=0`** across all 8 modules (`0..7`) |
| CPU CTest (`BANZ_CORE_DSPINE2=0`) | Pre-push CI green (including `test_dsv41_driver`, `test_kernel_binders`, `suffix_index_models`, `core_decoder_fused_quants`, `test_core_decoder_chain_fused_1card/2card`, and non-root `dsv41_prewarm`) |

### DeepSeek-V4.1-Flash-1214 TP4 (`ds51`, Modules `0-3`, `262K` ctx, `64 GiB` host KV offload)

- **Config:** `deploy/dsv41/best_config.env` + `deploy/dsv41/ds51_tp4.env` + `deploy/dsv41/holders_r14.txt` (SHA256 `d78c9d244e5b5c6ef878a66ce83ad4819a7fbee0ef7e7f9b868ec3724f5e090e`).
- **Health & Parity:** `status=ok`, `boot_check=pass`, `7.26 GiB/card` free HBM, `reruns=0`, `refused_twice=0`, `8/8` exact smoke parity.
- **Live Vision (`4/4 PASS`):** `red 458.6 ms`, `blue 741.4 ms`, `green 383.1 ms`, `split 825.2 ms`.

| Prompt Context | Concurrency | Aggregate tok/s | Slow-Lane tok/s | Mid TTFT | Graded Pass |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`4K`** | `1c` | **`147.5`** | `189.9` | `0.62s` | `1/1` |
| **`4K`** | `4c` | **`202.3`** | `68.0` | `0.69s` | `2/4` |
| **`4K`** | `8c` | **`368.9`** | `45.7` | `1.45s` | `2/8` |
| **`14K`** | `1c` | **`111.5`** | `183.3` | `2.01s` | `1/1` |
| **`14K`** | `4c` | **`185.6`** | `54.9` | `5.35s` | `2/4` |
| **`40K`** | `1c` | **`70.0`** | `183.4` | `4.49s` | `1/1` |
| **`40K`** | `2c` | **`118.1`** | `64.3` | `4.99s` | `2/2` |

**Total graded:** `11/21` (`sse_tool_input 5/5`, `lever_release_order 4/4`; remaining failures hit the `4096` token cap).

### Muse-Glimmer-1.5-30B DP4 (`G4`, Modules `4-7`, `262K` ctx, `rows=2049`, `prompt-rows=512`)

- **Config:** `deploy/muse_glimmer/mg9_dp4.env`, `deploy/muse_glimmer/scal-mg-1024-224.json`, `models/card_ready/muse_glimmer.spec.json` (`fp8_all`, `warm=1100`, `MATRIX_CUT=0`).
- **Health:** Router `status=ok` (`4/4` healthy backends, `errors_total=0`, `failovers_total=0`, `reruns=0`), worker free HBM `30.2-33.1 GiB/card`.
- **Live Vision (`5/5 PASS`):** `red 753.8 ms`, `blue 743.5 ms`, `green 946.9 ms`, `split 1142.2 ms`, `red_repeat 357.9 ms`.

#### Single-Card `G4` Lift vs Previous Baseline (`mg9`)

| Workload | Previous Baseline | Promoted `G4` | Change |
| :--- | ---: | ---: | :--- |
| **`4K 1c`** | `93.7 tok/s` | **`99.9 tok/s`** | **`+6.6%`** |
| **`4K 4c`** | `249.8 tok/s` (`64.7` slow, `4.45s` mid TTFT) | **`273.0 tok/s`** (`71.5` slow, **`2.54s`** mid TTFT) | **`+9.3%` tok/s, `-42.9%` mid TTFT** |
| **`14K 1c`** | `73.9 tok/s` (`5.03s` TTFT) | **`77.4 tok/s`** (`4.97s` TTFT) | **`+4.7%`** |
| **`40K 1c`** | `40.0 tok/s` (`14.00s` TTFT) | **`49.1 tok/s`** (`14.11s` TTFT) | **`+22.8%`** |

#### Live DP4 Router Throughput (`real-work-llm-bench`, `0` faults, `0` errors)

| Prompt Context | Concurrency | Aggregate tok/s | Slow-Lane tok/s | Mid TTFT | Graded Pass |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`4K`** | `1c` | **`73.6`** | `178.8` | `1.75s` | `1/1` |
| **`4K`** | `4c` | **`154.8`** | `111.4` | `2.01s` | `2/4` |
| **`4K`** | `8c` | **`715.3`** | `76.7` | `1.97s` | `2/8` |
| **`4K`** | `16c` | **`853.3`** | `45.2` | `1.54s` | `6/16` |
| **`14K`** | `1c` | **`35.1`** | `120.2` | `4.96s` | `1/1` |
| **`14K`** | `4c` | **`109.2`** | `101.3` | `6.26s` | `3/4` |
| **`14K`** | `8c` | **`525.0`** | `33.9` | `5.02s` | `2/8` |
| **`40K`** | `1c` | **`14.4`** | `103.0` | `14.05s` | `1/1` |
| **`40K`** | `4c` | **`82.2`** | `96.3` | `17.35s` | `2/4` |

**Total graded:** `20/47` (longer prompts hit the `4096` token cap).

---

## 3. Experimental / Deferred: DeepSeek `DSpine2-b8` 8-Token Drafter

- Gated behind `BANZ_CORE_DSPINE2=1` (default **`0`** / off in production).
- Executed `242` live TP4 card drafts/verifies (`1,936` drafted tokens) with `0` ECC and coherent output (`c1_probe`, `234` tok).
- Current scalar-TPC + CPU-exchange lowering measured `15` accepted (`0.062` mean accept) and `83,956.9 ms` total card time (`~347 ms/draft`), which cannot beat production `ds51` (`~5.5 ms/tok`). Deferred until MME + direct-RoCE lowering lands.

---

## 4. Historical Champion Stack & Hardware Roofline Reference

### Hardware Roofline Microbenchmarks

| Subsystem | Gaudi 2 Target / Ceiling | Measured Silicon Result | Notes |
| :--- | :--- | :--- | :--- |
| **Isolated Wave MME Microbenchmark** | `2.45 TB/s` HBM2E peak | **`2,248.7 - 2,273 GB/s` (`91.8% - 99.4%` roof)** | Single-ECB `FP8_143` MoE weights (`EB=0`, microbenchmark only; E2E decode is `32.5% - 40.4%`) |
| **End-to-End Hardware Engine Utilization** | `0` idle bubbles | **`0-Engine Idle = 0.30 ms (4.0%)`** at Qwen4 `B=1` | Real 50 MHz `DEVICE_TICK` trace (`3,574` ticks); `12.5%` simultaneous `MME||TPC` overlap |
| **Single-CCB `PreparedChain` v2 DAG** | `1` outer barrier ideal | **`256 B` CCB, `outer_bar=1`, `fences=0`** (`< 0.05 ms/step`) | `auto_sram_activations` + `qman_delta_compaction` + `mme_b2b_no_eb` (`508-746` EBs elided bit-exact) |
| **Native 182-Dword MME Compiler** | Bit-exact 182-dword HW | **`16/16` embedded golden shapes `100%` bit-exact** | Covers all 7 Gaudi 2 MME geometries, zero skipped tests, zero `libSynapse.so` |

### Qwen4-35B-A3B (1x Gaudi 2 TP1 / DP4, FP8, `524K` Context, Vision PASS)

| Concurrency | Mode / Configuration | Measured Throughput | Notes |
| :--- | :--- | :--- | :--- |
| **`B=1` Live Fused Spec** | Greedy math / Sampled math / Sampled code | **`357.3 / 305.9 / 256.5 tok/s`** | Any-slot + long-ctx fused spec, Top-64 + `0`-spill Top-16 drafter |
| **`B=1` (Bare `K=0`)** | Fused TPC PR-MoE + `pchain_v2_dag` | **`142.9 tok/s`** (`6.998 ms/tok`) | Bit-exact non-spec decode |
| **`B=8` / `B=16` / `B=32` (Bare `K=0`)** | Concurrent batched decode | **`655.3 / 925.5 / 1,342.8 tok/s`** | On-card 24-TPC CoW penalty masking |

### GLM-5.3-Flash (4x Gaudi 2 TP4, FP8, `256K` Context)

| Concurrency | Mode / Configuration | Measured Throughput | Notes |
| :--- | :--- | :--- | :--- |
| **`B=1` (Bare `K=0`)** | `op9` + Direct RoCEv2 | **`81.8 tok/s`** (`12.22 ms/step`) | `1.66 ms` AllReduce, `100%` deterministic |
| **`C=1` (DFlash2)** | Live HTTP `high` thinking (JSON / Code) | **`237.8 / 204.0 tok/s`** | `118-127 ms` TTFT |
| **`B=16` / `B=32` (Bare `P=64`)** | WaveLoop + 27.8 MiB SRAM | **`562.7 / 796.1 tok/s`** | `0/8` ECC, bit-exact |
| **`B=16` (4K / 8K Sparse)** | Zero-Sync Chain + 4-Tok SplitKV | **`212.4 / 195.8 tok/s`** | `75.3 ms` at 4K, `81.7 ms` at 8K |

### DeepSeek-V4.1-Flash Previous EP4 Reference (`best_config.env` Baseline)

- `156.7 tok/s` 1-user exact code, `143.8 tok/s` 1-user exact math, `357.5 tok/s` 8-user coherent decode, `3,736.6 tok/s` 8K cold prefill, `109K+` recall PASS, `12.79 GiB/card` free HBM, Vision Turn-1/Turn-2 PASS.

### Honest Fidelity Matrix (`tools/banz_fidelity_eval.py`)

| Model & Configuration | Suite A (AST, Math, JSON, Tools) | `4K-64K` NIAH | Total & ECC |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B TP1 (`524K` ctx)** | `8/8 (100.0%)` | `12/12 (100.0%)` | `20/20 PASS` (`152.9s` w/ `per_nblk128`), `0/8` ECC |
| **GLM-5.3-Flash TP4 (`256K` ctx)** | `8/8 (100.0%)` | `6/6` verbatim 32K/64K (`12/12` 4K-64K) | `100.0% PASS`, `0/8` ECC |

---

## 4. Reproducing Checks & Benchmarks

```bash
# 1. Offline C++20 compiler, MME descriptor (16/16), governance gates, and Rust tests
ctest --test-dir build/linux-x86_64 --output-on-failure -E "^(test_weight_upload|core_engine_dry_.*|dirty_state_sim_.*)$"
python3 tools/check_model_names.py
python3 tools/lever_register.py check
cargo test --workspace --manifest-path server/Cargo.toml

# 2. Honest FP8 fidelity suite (Suite A + 4K/16K/32K/64K NIAH)
python3 tools/banz_fidelity_eval.py --url http://127.0.0.1:8000 --suite all

# 3. HTTP/SSE throughput and concurrency sweep
python3 tools/banz_bench_suite.py --url http://127.0.0.1:8000 --concurrency 1,4,8,16
```
