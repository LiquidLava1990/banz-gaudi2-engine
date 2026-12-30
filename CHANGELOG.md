# Changelog

All notable changes to `banz-gaudi2-engine` *(formerly `banz-f1-engine`)* are documented in this file.

## [v1.6.1] - Production Fast-Path Hardening, Locked Reasoning Effort & Concurrent Vision Splice

### Fixed
- **Global Server-Side Reasoning Effort Lock (`--lock-reasoning-effort`, `dsv41/serve.rs`, `deepseek.rs`, `muse/render.rs`, `http_server.rs`, `muse_serve.rs`, `main.rs`):**
  - Enforced an unconditional post-render thinking tail (`ASSISTANT + THINKING_START`) on DeepSeek when effort locking is enabled so single-message `system`, `developer`, `latest_reminder`, `latest_reminder + tools`, and trailing `assistant` turns cannot bypass thinking mode.
  - Mapped `latest_reminder` to `system` when locked, stripped `task`/`wo_eos`/inline effort overrides, and preserved untouched indentation, YAML, and blank lines verbatim.
  - Replaced quadratic directive scanning with single-pass O(N) output-stack strippers (`strip_dsv41_effort_line` and `strip_effort_line`) using Unicode `char::is_whitespace` so mixed NBSP/VT directives cannot survive normalization.
- **Concurrent Vision Splicing Fix (`banz_decoder_serve.cpp`, `banz_mg_vision_hook.hpp`, `decoder_crew.cpp`, `decoder_rank.cpp`):**
  - Added `DecoderCrew::step_picked_watched` so vision requests co-batched into greedy on-card pick steps always splice image embeddings.
  - Added `StepWatch::stream_rows` passing the actual laid-out/padded row slice (`run.rows`) and firing layer `-1` splicing immediately before layer 0 `pre_mixer_norm`, fixing rare mixed-batch row-shift mis-indexing (16/16 single-card mixed-batch vision and 24/24 under 32-way chaos load).
  - Removed unused `stream_maker` / `MakeStream` helper.
- **Core Fast-Path Stability & CI Portability:** Includes all `banz-gaudi2-core v2.2.1` fixes (coalescing `HostEcbArena::release`, partial-staging leak cleanup, 16 MiB slabs, 78% proactive watermark, TP >= 2 `all_agree` retry sync, >64 MiB chain auto-splitting, `CardRoom::give_back`, and AVX-512 guard in `tests/test_core_stage_store.cpp`).

### Verified
- Strict high-concurrency soak (`soak_fastpath_deep`): PASS (`DS-LOCK-B1 14/14`, `MG-LOCK-B2 3/3`, `DS-PREFIX` 364.7 tok/s R3, `MG-PREFIX` 948.0 tok/s R3, 0 reruns, 0 fallbacks, 0 dropped chains, 0 errors).
- 8-phase production chaos hammer (24-way DeepSeek, 32-way Muse, 32-way dual-model router, mid-stream disconnects, 16-way prompt stampedes, mixed Anthropic/OpenAI/tool calls, 1-token vs 12K-token co-batch, malformed 4xx inputs): PASS across all 8 phases (192/192 Muse with 24/24 vision, 96/96 DeepSeek with 12/12 vision, 64/64 front router, 0 HTTP 503s, 0 errors, 28.6 to 29.4 GiB free HBM/card).
- Unit tests: 6 C++ suites (41,240+ checks, 0 failures) + `test_core_stage_store` (83/83) + Rust `resin-recipe` and `banz-f1-server` tests (0 failures).

## [v1.6.0] - `ds53` Record Silicon Champion (`570.1` 4K 16c, `90.4` 40K 1c), Wave-5 `DSpine2` Hardware Shuffle Fix, Bit-Exact FP4 KV + `MME_IDX=1` & Fused Router Tail Pruning

### Added
- **Promoted `ds53` DeepSeek-V4.1-Flash-1214 TP4 Profile (`deploy/dsv41/ds53_tp4.env`):**
  - Real Cards 0-3 silicon results (`arm_champ_full`, `8/8` exact parity, Vision `4/4 PASS`, `reruns=0`, `0/8` ECC): `4K 1c 160.3 (+8.7% vs ds51)`, `4K 4c 232.7 (+15.0%)`, `4K 8c 379.7 (+2.9%)`, `4K 12c 486.6 (+5.9% vs ds52)`, **`4K 16c 570.1 (+8.4% vs ds52)`**, `14K 1c 92.7`, `14K 4c 183.6 (+2.2%)`, **`40K 1c 90.4 (+29.1% vs ds51, +25.9% vs ds52)`**, `40K 2c 133.5 (+13.0% vs ds51)` tok/s.
- **Wave-5 Opt-In Engineering Modules (Verified on Real Silicon, Off by Default):**
  - **`L18a` (`cmake/ds53_l18a.cmake`):** Word-by-word audit of `389/389` MME descriptors and `56/56` barriers (`0` faults) plus direct-step layer tap guard.
  - **`L18b` (`kernels/tpc/banz_dsv41_dspine2_b8_common.h`):** Fixed Gaudi 2 `v_f32_shuffle_b` lane-duplication bug inside `sum_quarter()` that corrupted `6,474/16,400` head marks on hardware; live `mean_accept` jumped from `0.142` to **`2.948`** (`10,564` checks, `31,132` accepted). Drafter call measured `15.0 ms` alone (`66.0 / 96.9 / 128.8 tok/s` smoke, `5/8` parity), so `BANZ_CORE_DSPINE2` stays `0` by default.
  - **`L19` (`engine/include/banz/core/session/bucket_plans.hpp`, `tools/banz_dsv41_session.hpp`):** Fixed `DSpine2` chunked prefill and Vision (`embed`) HTTP 500s (`4/4 PASS` on live silicon) and pinned check-bucket chains in `hbm_slab`.
  - **`L20` (`engine/include/banz/core/key_search/mme_idx.hpp`, `mme_indexer.hpp`):** Enabled bit-exact `BANZ_DSV41_MME_IDX=1` scoring directly over 4-bit KV pages (`BANZ_DSV41_KV_QUANT=1`), verified `8/8` exact and Vision `4/4` with `+3.53 GiB/card` free HBM (`11.05 GB`). Extra per-tile unpack launch slows `4K 8c-16c` and `40K`, so both stay opt-in off.
  - **`L21` (`kernels/src/banz_dsv4_router_f32.c`, `banz_route_rows4_prune_f32.o`):** Fused trailing-expert pruning directly inside the router launch (`0` extra launches). Real silicon `4K`: `149.3 / 245.1 (+4.0% vs ds52, +19.7% vs unfused) / 385.7 (+3.3% vs ds52)` tok/s (`4/8` parity, Vision `4/4`). Kept opt-in off (`BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB=0`).

### Fixed
- Guarded optional `BANZ_DSPINE2_PACK_DIR` CTests in `cmake/ds52_{l08,l11,l13}.cmake` so CPU CI runs cleanly without local packs.
- Registered `banz_dsv4_router_prune_f32.c` in `tools/banz_forge.py` (`ALL PASSED`) and regenerated `engine/src/kernel_arg_layouts.inc` (`test_kernel_binders`).

---

## [v1.5.0] - `ds52` Silicon-Promoted DeepSeek-V4.1-Flash TP4 Champion (`+16.5%` 4K 4c, `+10.5%` 40K 2c), ECB Template Patching, Flat Decode Chain & Rust `16.8x` Warm-Turn Tokenize

### Added
- **Promoted `ds52` DeepSeek-V4.1-Flash-1214 TP4 Profile (`deploy/dsv41/ds52_tp4.env`):**
  - `BANZ_CORE_TIGHT_STEP_BUCKETS=1`: `200 MiB` `hbm_shared` hot-decode LRU with cold eviction (`0` forbidden host spills).
  - `BANZ_CORE_CM_ECB_PATCH=1`: In-place compact MoE ECB template patching (`15,774/15,774` byte-exact images; live silicon measured `6.1-14.2 us` patch vs `793-868 us` build).
  - `BANZ_CORE_MULTISTEP_CHAIN=1`: Flat decode multistep chain (`25 -> 4` doorbells at `b=6`).
  - `server/`: Rust warm-turn tokenize cache fix (`90.5 -> 5.4 ms` at `16c`, `16.8x` faster, `627/627` Cargo workspace tests, `0` clippy warnings).
  - Real Cards 0-3 silicon results (`arm_champ_full`, `8/8` exact parity, Vision `4/4 PASS`, `reruns=0`, `0/8` ECC): `4K 1c 159.3 (+8.0%)`, `4K 4c 235.6 (+16.5%)`, `4K 8c 373.3 (+1.2%)`, `4K 12c 459.7`, `4K 16c 525.9`, `14K 1c 94.7`, `14K 4c 179.6`, `40K 1c 71.8 (+2.6%)`, `40K 2c 130.5 (+10.5%)` tok/s.
- **Opt-In Default-Off Research & Engineering Modules (Zero Impact When Off):**
  - `DSpine2-b8` accuracy fixes (`L08`/`L11`) plus MME vocab head (`L13`) and MME candidate rescore (`L15`, `574/574` winner parity) under `BANZ_CORE_DSPINE2=0` / `BANZ_CORE_DSPINE2_MME=0`.
  - Split 24-TPC on-card expert router (`core_moe_route_24tpc_part1/2.c`, both `.text < 32 KB`) under `BANZ_CORE_MOE_ONCARD_ROUTE=0`.
  - Skewed per-layer FP8 hot-expert allocator (`BANZ_CORE_HOT_SKEW_ALLOC=0`, `0` parity diffs; documents real `1.50 GiB` largest free block once serving).
  - Opt-in MoE tail pruning (`kernels/src/banz_dsv4_router_prune_f32.c`, `.text = 6,144 B`) and adaptive DSA sparse top-k (`BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB=0`, `BANZ_DSV41_MOE_MIN_TOPK=4`, `BANZ_DSV41_DSA_TOPK=512`).
  - Piecewise concurrency simulator v5 (`tools/sim_ds52/gaudi2_ds_conc_sim_v5.py`).

### Fixed
- Fixed `BANZ_DSV41_MME_ATTN_FP8_PV_COLSCALE` defaulting on to an unimplemented kernel mode (`L02`); kept `BANZ_DSV41_MME_ATTN_FP8=0`.
- Fixed `DSpine2-b8` prefill `id=0` and `aux_fuse_slot` query-head bugs (`L08`/`L11`) and runner `dspine2_committed.hpp` GCC 13 template warnings.
- Updated `tools/lever_register.py` (`994` switches read, `985` registered, `330` lever keys, `0` problems) and `guards/model_name_exceptions.txt` (`0` problems).
- Hardened `cmake/ds52_*.cmake` and `test_compact_ecb_patch.cpp` for portable CPU CI with no private host paths.

---

## [v1.4.0] - Common Core Architecture, Muse-Glimmer-1.5-30B DP4 (`G4`), DeepSeek-V4.1-Flash TP4 (`ds51`), Vision & Clean Code v12 Hardening

### Added
- **Unified Common Core (`engine/include/banz/core/`, `engine/src/core/`):**
  - Model-agnostic execution, attention, decoder, draft, expert, chain, and serve primitives with static CI governance (`tools/check_model_names.py`: `0` violations across `312` core files; `tools/lever_register.py check`: `985/985` switches registered, `330` lever keys).
- **Muse-Glimmer-1.5-30B DP4 Production Profile (`G4`, `262K` ctx, Vision `5/5 PASS`):**
  - Added portable `deploy/muse_glimmer/mg9_dp4.env`, `deploy/muse_glimmer/scal-mg-1024-224.json`, `deploy/muse_glimmer/scal-host1024.json`, `deploy/muse_glimmer/router_settings.json`, and updated `models/card_ready/muse_glimmer.spec.json` with the 5-layer `block_drafter` spec.
  - Verified live silicon (`0` errors, `0` failovers, `30.2-33.1 GiB/card` free HBM, `0/8` ECC): single-card `G4` lifted `4K 1c` `+6.6%` (`99.9 tok/s`), `4K 4c` `+9.3%` (`273.0 tok/s`, mid TTFT `-42.9%` to `2.54s`), `14K 1c` `+4.7%` (`77.4 tok/s`), and `40K 1c` `+22.8%` (`49.1 tok/s`). Live DP4 router achieved `853.3 tok/s` (`4K 16c`), `715.3 tok/s` (`4K 8c`), `525.0 tok/s` (`14K 8c`), and `20/47` graded on `real-work-llm-bench`.
- **DeepSeek-V4.1-Flash-1214 TP4 Production Profile (`ds51`, `262K` ctx, `64 GiB` host KV offload, Vision `4/4 PASS`):**
  - Added portable `deploy/dsv41/ds51_tp4.env` and `deploy/dsv41/holders_r14.txt` (SHA256 verified hot-expert second copies for the 14 busiest experts/layer).
  - Verified live silicon (`7.26 GiB/card` free HBM, `reruns=0`, `8/8` exact parity, `0/8` ECC): `4K` `1c 147.5` (`189.9` slow, `0.62s`), `4c 202.3`, `8c 368.9 tok/s`; `14K` `1c 111.5`, `4c 185.6 tok/s`; `40K` `1c 70.0`, `2c 118.1 tok/s`; `11/21` graded on `real-work-llm-bench`.
- **Experimental `DSpine2-b8` Core Hooks (Off by Default):**
  - Gated under `BANZ_CORE_DSPINE2=1` (default `0`). Executed `242` live TP4 drafts with `0` ECC; kept off in production pending MME + direct-RoCE lowering.

### Fixed
- **CPU CI & Functional Simulator Completeness:**
  - `addons/dsv41/src/dsv41_driver.cpp`: Refuse a second `RankDriver::compile()` call when already compiled (`test_dsv41_driver`).
  - `engine/tests/functional_port.hpp` & `engine/src/core/player/kernel_spans.cpp`: Added software simulation and span descriptor for `core_fused_post_norm_row_quant_f8` (`core_decoder_fused_quants`, `test_core_decoder_chain_fused_1card/2card`).
  - `tests/test_suffix_index_models.py`: Recognized shared `read_spec_switches()` delegation in `engine/include/banz/core/serve/runtime_serve.hpp`.
  - Regenerated `engine/src/kernel_arg_layouts.inc` (`test_kernel_binders`).
  - Updated `.github/workflows/ci.yml` with governance gates, portable temp paths, and current CPU CTest coverage.
- **Public Release Hygiene & Clean Code v12:**
  - Removed internal scratch notes from the repository root, scrubbed private host paths/IPs/internal references, and fixed all `13` Python subprocess timeout/stdin Clean Code v12 findings (`0` remaining; pre-existing legacy function-size/complexity items deferred).

---

## [v1.3.0] - DeepSeek-V4.1-Flash EP4 Champion, Qwen4 W4C+W4D Fused Spec (`524K`), FP4 MLA KV + Host Offload & Self-Healing DP4 Router

### Added
- **DeepSeek-V4.1-Flash 4-Card EP4 Champion Stack:**
  - Merged `CORE_PLUS_SINKHORN` fused TPC ops (`banz_dsv4_dec_hc_stage_q32_bf16`, `banz_dsv4_dec_dq_sinkhorn_bf16`, `banz_dsv4_ep4_reduce_sinkhorn_f8`, `banz_dsv4_ep4_router_pack_qman`), `1-Chain In-Chain RoCE AR v3` (`ChainOpKind::kRoceInChainAr`), Dynamic Paged KV Pool (`2.34 GiB/card` sizing fix), 50 MHz hardware profiler, and `deploy/dsv41/best_config.env` (`BANZ_DSV41_MME_IDX=0`, `EPLB=0`).
  - Live silicon verified: **`156.7 tok/s`** 1U exact code, **`143.8 tok/s`** 1U exact math, **`357.5 tok/s`** 8U coherent decode, **`3,736.6 tok/s`** 8K cold prefill, **`109K+`** recall PASS, **`12.79 GiB/card`** free HBM, and multi-turn **Vision Turn-1/Turn-2 PASS**.
- **Audited 0-Spill FP4 MLA KV Kernels & 64 GiB Host-RAM KV Offload:**
  - Added 5 audited `0`-spill bit-exact FP4 MLA KV kernels (`banz_dsv41_idx_k_gather_fp4`, `banz_dsv41_idx_score_fp4`, `banz_dsv41_kv_write_fp4`, `banz_dsv4_kv_gather_fp4`, `mla_dsa_attn_decode_sink_fp4`) and host-RAM KV offload (`tools/banz_dsv41_kv_host.hpp`), with opt-in flags defaulting to `0` cleanly, plus multi-turn Vision Turn-2 fix (`109/109` CTests + ASan/UBSan + TSan PASS).
- **Qwen4-35B-A3B W4C+W4D Fused Speculative Decode (`524K` Context, Vision PASS):**
  - Sampled + any-slot + long-context fused speculative decode (`W4C`) plus drafter fix, Top-64, and `0`-spill Top-16 kernel (`banz_qwen4_df2_topk16_bf16.c`, `W4D`).
  - Live DP4 silicon verified: **`357.3 tok/s`** greedy math, **`305.9 tok/s`** sampled math, **`256.5 tok/s`** sampled code, **`524K`** served context, and Vision PASS.
- **Self-Healing DP4 Router & Keeper:**
  - Upgraded `tools/banz_dp4_router.py`, `tools/banz_router_v110.py`, `scripts/banz_keeper.py`, `deploy/start_champions.sh`, and `deploy/rolling_restart_qwen4.sh` with `5s` dead-worker failover, drain-before-restart, `240s` DeepSeek boot grace, and `tools/test_router_self_heal.py`.

---

## [v1.2.0] - PreparedChain v2 DAG, Auto-SRAM, MME B2B No-EB, GLM-5.3 +45% TP4 Lift & Qwen4 140 t/s Bare Decode

### Added
- **PreparedChain v2 DAG Scheduler, Auto-SRAM Activation Pinning & QMAN Delta Compaction:**
  - `PreparedChain` v2 DAG with `auto_sram_activations=on`, `qman_delta_compaction=on`, and `mme_b2b_no_eb=on` (post-SRAM footprint restamping + full `mme_inflight` tracking, eliding `508-746` MME engine barriers/step bit-exact).
  - Real 50 MHz hardware clock trace (`3,574 DEVICE_TICK`s at Qwen4 `B=1`) confirms **`0-Engine Idle` is down to `0.30 ms` (`4.0%`)**, with `12.5%` simultaneous `MME||TPC` overlap.
  - Added `engine/include/banz/runtime_patch.hpp` + `tpc_kernels/banz_steer_project_bf16.c` for zero-weight-mutation runtime steering hooks.
- **Qwen4-35B-A3B TP1 Speed & Fidelity Lift (1x Gaudi 2, `131K` Context, `reasoning_effort=xhigh`):**
  - Bare `K=0` decode jumped **`+18.8%`** (`118.0 -> 140.2 tok/s`, `7.13 ms/tok`, `32.5%` real E2E HBM2E).
  - Batched bare decode reached **`B=8` `659 tok/s` (`12.14 ms`, `40.4%` E2E HBM2E)**, **`B=16` `875 tok/s` (`18.28 ms`, `38.6%` E2E HBM2E)**, and **`B=32` `1,070 tok/s` (`29.89 ms`)**.
  - DFlash2 `K=8` cycle time cut **`-11%`** (`18.2 -> 16.27 ms/cycle`), reaching **`324 tok/s`** live post-think JSON (`185 tok/s` `<think>`, `490.3 tok/s` non-think `K=12` peak).
  - Live `xhigh` Fidelity Gate (`tools/banz_fidelity_eval.py`): **`8/8 (100.0%)` Suite A + `9/9 (100.0%)` Suite B NIAH** (`0` errors, `0/8` ECC).
- **GLM-5.3-Flash TP4 Real Silicon Lift (4x Gaudi 2, `256K` Context, `reasoning_effort=high`):**
  - Wired `cache_shared_bf16=on` (`-84` FP8 dequant ops/step), unlocked `shm_mapped_ar=on` with `op9`/`op9_dedup`, added Shared MLP (`MME`) || Routed MoE (`TPC`) overlap, and stacked `mhc_sink_norm_parallel + hc_fn_splitk_bgemm + mla_batch16_t1 + kda_mega + df2_oncard_topk64 + auto_sram + qman_delta`.
  - Bare `B=1` jumped **`+34.4%`** (`17.86 -> 13.29 ms`, **`75.2 tok/s`**, AllReduce `-75%` `1.70 -> 0.42 ms`); bare `B=16` jumped **`+45.3%`** (`56.15 -> 38.65 ms`, **`413.9 tok/s`**, AllReduce `-80%`).
  - On-card ARC `op9` v5 `compact_v5` (`fw_v1.2b`, `c2` repair-free) + QMAN/MME B2B fixes reached **`454.6 tok/s` (`35.20 ms`, p99 `35.31 ms`, `+10.3%` over prod)** at `B=16`, cutting TP4 AllReduce wait by **`-61%`** by bypassing factory spare-TPC binning skew.
  - Live HTTP DFlash2 structured JSON jumped **`+31%`** (`146 -> 191 tok/s` post-think, `180 tok/s` full wall).
- **Hardened Safety Gates & Rust Zero-Trace SSE Server:**
  - Closed all 5 independent P0 safety gates: `op9` heterogeneous dedup `T<=32` fail-closed, `mme_b2b_no_eb` post-SRAM footprint restamping + multi-inflight tracking, and GLM in-chain RoCE `MON_ARM+FENCE` receive barrier + `pl_red` lifetime hold + transactional snapshot/restore.
  - Wave-24 Rust Zero-Trace SSE server (`485/485` tests passing, zero clippy warnings).

---

## [v1.1.0] - Custom MME ARC ABI v4 (`fw_v1.2a`), 85 LUT-Free ELFs, On-Card CoW Penalty Masking & Honest FP8 Fidelity Suite

### Added
- **Volatile Custom MME Engine ARC ABI v4 (`fw_v1.2a`) + 2 Fused LUT-Free MoE TPC ELFs (`-84` ops/step) + 48 MiB SRAM:**
  - Single-CCB `PreparedChain` (`256 B` CCB, `outer_bar=1`, `fences=0`) with `ChainOpKind::kWaveMmeOp9` (opt-in `wave_mme_arc_op9=on`, fail-closed without `--allow-experimental`).
  - Added `tpc_kernels/banz_moe_gu_scale_swiglu_f8_bf16.c` and `tpc_kernels/banz_moe_dn_scale_scatter_bf16.c` (`85/85` LUT-free TPC-C ELFs total).
  - **GLM-5.3-Flash TP4 (`wave_mme_arc_op9=on`):** **`+46.6%` (`256.9` vs `175.2` agg tok/s) at `C=12`**, **`+45.4%` (`237.9` vs `163.7`) at `C=8`**, **`+27.5%` (`146.5` vs `114.9`) at `C=4`**, `-36.9%` `B=1` TTFT, `100%` TP4 deterministic, `8/8 (100.0%)` Suite A fidelity in `7.40s`, `0` extra weight HBM.
  - **Qwen4-35B-A3B TP1:** Single-pass `per_nblk128` + `fw_v1.2a` passes **`20/20 (100.0%)`** honest FP8 fidelity in `152.9s` (`1.31x` faster vs `200.6s` default, `0` errors, `0/8` ECC).
  - **Bare-Metal Silicon Roofs:** Zero-firmware single-chain Wave MME reaches **`2,248.7 GB/s` (`91.8%` HBM roof)** on 42L GLM shapes; volatile `~11 KB` custom MME ARC `fw_v1.2a` verified **`10,485,760/10,485,760` bit-exact** (`TELEM=0`), **`1,576 GB/s`** DFlash2 `T=8 U=64`, `0/8` ECC.
- **On-Card CoW Penalty Masking (`tpc_kernels/banz_apply_penalties_bf16.c` + `tools/banz_device_penalty.hpp` + `tests/test_banz_device_penalty.cpp`):**
  - Default `device_penalty_mask=on` applies repetition, frequency, and presence penalties on Gaudi 2's 24 TPC cores before Top-64 sampling (`372,389/372,389` unit checks).
  - **Qwen4 `B=16` penalized decode:** **`362.5-364.4 tok/s` wall (`555.1 tok/s` decode = `2.85x` faster vs host penalty fallback, `98.6-99.1%` recovery)**.
  - **GLM-5.3 TP4 penalized non-spec decode:** **`+14.3% to +17.7%`** across `C=1..12` (`90%` recovery, bit-exact `>8192` token truncation fallback).
- **Cold Prefill ECB Pointer Swap (`tools/banz_dsa_cow_ecb_swap.hpp`):**
  - Default `dsa_ecb_ptr_swap=on` improves GLM-5.3 TP4 cold unseen prefill to **`1,193-1,213 tok/s` (`+13.4%`, TTFT `13.5s`) at 16.4-16.7K**, **`919 tok/s` (`+13.0%`) at 32.2K**, and **`+10.1%` at 63.4K** (`4/4` bit-exact).
- **Wide DFlash2 Speculative Decode (`K=8` / `K=12` / `auto 8<->12`):**
  - Qwen4-35B-A3B reaches **`345.9 tok/s`** (`2.89 ms/tok`, `AL=6.29`) at `K=8`, peaking at **`490.3 tok/s` (`+22.7%`, `AL=11.04`, `60/60` lossless)** at `K=12` on structured outputs (`auto 8<->12` opt-in `+3.3%` mean).
- **Honest FP8 Fidelity Evaluation Suite (`tools/banz_fidelity_eval.py` + `tools/test_banz_fidelity_eval.py`):**
  - End-to-end verification across AST-sandboxed coding tasks, exact math, JSON schema adherence, tool calls, and 4K/16K/32K/64K NIAH retrieval (**`20/20` Qwen4**, **`8/8` Suite A + `6/6` verbatim 32K/64K NIAH GLM-5.3**).
- **13th CPU CTest Suite & Embedded Golden MME Shapes:**
  - Added `engine/tests/test_edma_sram_prefetch.cpp` (`13/13` CTest suites), embedded all `16/16` hardware golden MME shapes across all 7 Gaudi 2 geometries in `tests/test_banz_native_mme_desc.cpp` (zero `[SKIP]`), and expanded `tests/test_banz_wave_mme_moe.cpp` to `447/447` checks.
- **Security & Governance:** Added `SECURITY.md` and `.github/CODEOWNERS`.

### Changed
- **Environment-Driven Module Isolation (`engine/src/hw_direct_scal.cpp`):** Replaced hardcoded module ID checks with clean environment-driven `BANZ_ALLOWED_MODULES` and `BANZ_DENIED_MODULES` controls.
- **Rust Server Quality (`server/`):** Zero clippy warnings under `cargo clippy --workspace --all-targets -- -D warnings` with **`475/475` Cargo workspace tests passing**.
- **Forge & Unified Runner (`tools/banz_forge.py`, `tools/banz_unified_runner.cpp`):** Upgraded ELF catalog to `85/85` LUT-free kernels, added `wave_mme_arc_op9` (`fw_v1.2a` ABI v4) lever planning and fail-closed validation, and updated `scripts/build_on_gaudi.sh` for all 85 kernels.
- **Ubuntu 24.04 GitHub Actions CI (`.github/workflows/ci.yml`):** Expanded CI to run all 13 CTest suites, compile all runners and standalone C++20 test binaries, run `cargo clippy -D warnings` + 475 Rust tests, `banz_forge.py` / `banz_autotune.py` / `banz_codegen_tpc.py` self-tests, and `pytest` across Synth Lab, Fidelity Eval, Forge, VUART, Unified Runner, and DP4 Router.

---

## [v1.0.0] - Initial Public Release

### Added
- **Full-Stack Bare-Metal Gaudi 2 Inference Engine:** Clean-room Direct-SCAL graph compiler (`engine/`), Native 182-dword MME descriptor compiler, Direct RoCEv2 scale-up collective engine (`900 Gbps/card`, deterministic FP32 reduce, `compute1` ARC LBW doorbell), and 82 LUT-free Gaudi 2 TPC-C kernels.
- **C++20 Production Model Runners (`tools/`):** Spec-driven `banz_unified_runner.cpp`, Qwen4 TP1/DP4/TP2 runners, and GLM-5.3-Flash TP4 runner.
- **Production Rust OpenAI & Anthropic HTTP/SSE Server (`server/`):** Axum-based OpenAI + Anthropic endpoints, Radix Prefix Cache, optional host RAM KV offload, structured outputs, tool-call parsing, auth, and supervisor recovery.
- **Model Onboarding, Routing & Hardware Observability (`tools/`):** `banz_forge.py`, `banz_pack.py`, `banz_synth_model_lab.py`, `banz_dp4_router.py`, and `banz_vuart_watch.py`.
- **Dual Licensing:** GNU AGPL-3.0-or-later (`LICENSE`) plus Commercial License (`COMMERCIAL_LICENSE.md`) and third-party attributions (`NOTICE`).
