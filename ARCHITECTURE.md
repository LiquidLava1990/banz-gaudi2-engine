# banz-gaudi2-engine Full-Stack Architecture

`banz-gaudi2-engine` *(formerly `banz-f1-engine`)* is a vertically integrated, clean-room inference stack built specifically for Intel Gaudi 2 hardware, eliminating PyTorch, vLLM, and SynapseAI runtime overhead from HTTP ingress down to hardware QMAN/MME/ARC/TPC/RoCE command queues.

---

## 1. End-to-End System Topology

```text
Clients (OpenAI SDK / Anthropic SDK / Coding & Agent Harnesses)
  |
  +--> [Optional] Sticky DP4 Router (tools/banz_dp4_router.py)
  |      - Prefix-hash session affinity across multi-card TP1 replicas (e.g. Muse-Glimmer DP4)
  |      - Alias mapping (deploy/muse_glimmer/router_settings.json)
  |      - Constant-time Bearer / x-api-key auth, 5s dead-worker failover & health probing
  |
  +--> Rust HTTP/SSE Control Plane (server/ - banz-f1-server)
  |      - Axum + Tokio async server (/v1/chat/completions, /v1/messages, /metrics, /health)
  |      - Chat templates, reasoning effort, vision image encoding, & tool parsers
  |      - Radix Prefix Cache (server/src/radix_prefix.rs) + Paged KV Manager
  |      - Tiered Host RAM KV Offload (--host-kv-gib 64, server/src/host_kv_offload.rs)
  |      - Continuous Batching / NanoFlow Scheduler (server/src/nanoflow_scheduler.rs)
  |      - Grammar / JSON Vocab Bitmasking & Stop Holdback
  |      - Supervisor & Watchdog (server/src/supervisor.rs)
  |
  +--> NDJSON / stdio IPC Bridge (server/src/runner_bridge.rs)
  |      - Framed request/token/prefix-cache/vision control protocol
  |      - Process isolation between HTTP control plane and accelerator memory
  |
  +--> C++20 Model Runners & Addons (tools/ + addons/dsv41/)
  |      - banz_dsv41_runner (DeepSeek-V4.1-Flash-1214 TP4/EP4, Engram, Vision, holders_r14.txt)
  |      - banz_decoder_serve (Unified FP8 decoder runtime: Muse-Glimmer-1.5-30B + 5-layer DFlash2 + Vision)
  |      - tools/banz_qwen4_runner.cpp & tools/banz_qwen4_tp_runner.cpp (GDN + DFlash2 + Vision)
  |      - tools/banz_glm53_runner.cpp (TP4 KDA/MLA/DSA/mHC)
  |      - tools/banz_unified_runner.cpp (JSON ModelSpec-driven runner)
  |      - .bnzw v2 mmap weight loader (engine/src/bnzw_loader.cpp)
  |
  +--> Common Core & Direct-SCAL Compiler (engine/include/banz/core/ + engine/src/ + kernels/ + tpc_kernels/)
         - Model-agnostic Common Core (312 core files, 0 model-name violations)
         - Lever & Switch Registry (levers/register.json: 985 switches, 330 lever keys)
         - Single-CCB PreparedChain v2 compiler (256 B CCB, outer_bar=1, fences=0)
         - Native 182-dword MME Descriptor Compiler (16/16 golden shapes, zero libSynapse.so)
         - LUT-Free Gaudi 2 TPC-C Kernels (meta4=0x00, rodata=0, 0 inner spills)
         - Fused row-quant kernels including core_fused_post_norm_row_quant_f8
         - Direct RoCEv2 Scale-Up Collectives (900 Gbps/card, deterministic FP32 reduce)
         - Hot-expert second copies (BANZ_CORE_HOLDER_LIST / holders_r14.txt)
         - Experimental DSpine2 8-token drafter hooks (gated behind BANZ_CORE_DSPINE2=1, off by default)
```

---

## 2. Common Core & Lever Governance

All shared execution primitives live under `engine/include/banz/core/` and `engine/src/core/`:

- **`core/attention/`**: Matrix attention, piece attention, split-KV, ring KV, and MME attention dispatch.
- **`core/decoder/`**: Unified row-decoder graph builder, fused norm/gate/post-norm row-quant joins, chain compiler, and on-card argmax sampling (`banz_decoder_serve`).
- **`core/drafts/`**: Speculative decoding accept/verify logic, suffix drafting (`BANZ_CORE_SUFFIX_INDEX`), block drafters (DFlash2), and gated `DSpine2-b8` staging (`BANZ_CORE_DSPINE2=1`, off by default pending MME + direct-RoCE lowering).
- **`core/experts/`**: Compact MoE loops, hot-expert second-copy placement, on-card route planning, and MME dispatch.
- **`core/serve/`**: Shared serve loop, `read_spec_switches()`, radix/prefix reuse hooks, and seat scheduling.
- **Static governance gates (run in CI):**
  - `tools/check_model_names.py` enforces zero hardcoded model names inside core folders.
  - `tools/lever_register.py check` enforces every `BANZ_` switch read in code is registered in `levers/register.json` (`985/985`).

---

## 3. Control Plane: Rust Server (`server/`)

The control plane is implemented in Rust (edition 2024) for predictable tail latency, memory safety, and zero GIL contention:

- **Protocol Compatibility:** Serves native OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) SSE streaming APIs, including tool calling, thinking/reasoning blocks, multimodal image inputs, usage accounting, and Prometheus `/metrics`.
- **Radix Prefix Cache & Host KV Offload (`server/src/radix_prefix.rs`, `server/src/host_kv_offload.rs`):** Maintains a prefix tree of tokenized prompt blocks mapped to HBM KV pages and an optional `--host-kv-gib` host RAM tier (`64 GiB` in live DeepSeek TP4 serving) backed by pinned DMA buffers.
- **DP4 Prefix-Sticky Routing (`tools/banz_dp4_router.py`):** Routes requests across independent single-card workers (such as 4x Muse-Glimmer-1.5-30B TP1 replicas) with prefix affinity, alias resolution, `5s` dead-worker failover, and zero single-point-of-failure stalls.

---

## 4. Weight-Agnostic Packing, Overlays & Runtime Patches

- **`.bnzw` v2 Packed Weights (`tools/banz_pack.py` + `engine/src/bnzw_loader.cpp`):** Converts HuggingFace `.safetensors` checkpoints into pre-sharded, 256-byte-aligned FP8/INT4/MXFP4/BF16 binary shards with CRC32 verification and direct HBM loading.
- **Overlay & Runtime Patch Support:** `tools/banz_pack.py` supports `--overlay <file.safetensors>` to substitute matching tensors at pack time, and `engine/include/banz/runtime_patch.hpp` supports zero-weight-mutation runtime steering hooks. The engine itself is weight-agnostic and ships no model weights or abliteration overlays.
- **Hot-Expert Second Copies (`deploy/dsv41/holders_r14.txt`):** Places verified second copies of the 14 busiest MoE experts per layer behind each layer's primary records (`BANZ_CORE_HOLDER_LIST` + `BANZ_CORE_HOLDER_DIGEST`) to cut contention during concurrent TP4 serving.

---

## 5. Hardware Control & Firmware Architecture Note

On Intel Gaudi 2, the device management/boot subsystem runs signed Linux + Zephyr firmware on the management CPU (with an unsigned initrd accessible via BMC), which is distinct from the 44 RSA-signed ARC engine scheduler cores (`compute`, `edma`, `nic`, `rotator`). Gaudi 2 MME silicon exposes no hidden INT4 or 4-bit hardware datapath behind firmware lockouts. Banz F1 already owns the full user-space datapath via direct `libscal.so` submission, native 182-dword MME descriptors, LUT-free TPC-C kernels, 5 compute EDMA engines, and 21 direct 100 Gbps RoCEv2 NICs.

---

## 6. Repository Split

- **`banz-gaudi2-engine`** (this repository, formerly `banz-f1-engine`): Full serving stack (Common Core + compiler + kernels + runners + Rust HTTP/SSE server + DP4 router + portable deploy configs + docs).
- **`banz-gaudi2-core`** (formerly `banz-gaudi-compiler`): Standalone Common Core, compiler, kernels, ARC tooling, model specs, and CPU test suite without `server/` or `deploy/`.
