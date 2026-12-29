# Quickstart Guide: Fresh Intel Gaudi 2 Machine to Serving

This guide takes you from a fresh Ubuntu 22.04/24.04 Intel Gaudi 2 host to building the engine, compiling TPC-C kernels, packing weights, launching **DeepSeek-V4.1-Flash-1214 TP4** or **Muse-Glimmer-1.5-30B DP4**, and running benchmark/fidelity checks.

> **Weight-agnostic note:** Banz F1 ships zero model weights and zero abliteration patches. Pass any compatible HuggingFace checkpoint (upstream base, fine-tuned, or with `--overlay <file.safetensors>`) to `tools/banz_pack.py`.

---

## 1. Prerequisites & Driver Verification

Install the Intel Gaudi 2 Linux kernel driver (`habanalabs`) and runtime libraries (`libscal.so`, `libhbl.so.1`, `libibverbshl.so.1`, and `tpc-clang` from the Intel Gaudi Software Suite).

```bash
ls -l /dev/accel/accel*
hl-smi
ls -l /usr/lib/habanalabs/libscal.so* /usr/lib/habanalabs/libhbl.so* /opt/habanalabs/bin/tpc-clang

sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config libssl-dev \
  python3 python3-pip python3-pytest python3-numpy python3-regex python3-jinja2 binutils curl git

# Rust toolchain (edition 2024 / rustc >= 1.85)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

---

## 2. Clone and Build

Cap parallel compile jobs to `<= 8` threads on high-core-count Gaudi hosts if running alongside live services.

```bash
git clone https://github.com/LiquidLava1990/banz-gaudi2-engine.git
cd banz-gaudi2-engine
export REPO="$PWD"
```

### Step 2a: Build C++20 Engine, Common Core, and CPU CTest Suite

```bash
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure -E "^(test_weight_upload|core_engine_dry_.*|dirty_state_sim_.*)$"

# Verify governance gates
python3 tools/check_model_names.py
python3 tools/lever_register.py check
```

### Step 2b: Compile LUT-Free TPC-C Kernels (on Gaudi host with `tpc-clang`)

```bash
mkdir -p build/tpc_elfs
for src in kernels/src/*.c kernels/tpc/*.c tpc_kernels/*.c; do
  [ -f "$src" ] || continue
  base="$(basename "$src" .c)"
  extra_flags=""
  if [[ "$base" == "banz_mxfp4_weight_unpack_sram" ]]; then
    extra_flags="-mllvm --pre-RA-sched=vliw-td"
  elif [[ "$base" == "banz_splitkv_int4_attn_bf16" ]]; then
    extra_flags="-DSKV_NO_L0CS"
  fi
  /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 $extra_flags \
    -Wall -Wextra -Werror -Ikernels/src -Ikernels/common -Itpc_kernels \
    -c "$src" -o "build/tpc_elfs/${base}.o"
done
```

### Step 2c: Build & Test the Rust OpenAI/Anthropic HTTP/SSE Server

```bash
cd server
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --jobs 8
cargo build --release --jobs 8
cd ..
```

---

## 3. Pack Weights (`.bnzw` v2)

```bash
# Optional: inspect an unknown checkpoint and generate a validated ModelSpec JSON
python3 tools/banz_forge.py inspect /data/models/My-Model --out models/my_model.json

# Pack a checkpoint into 256-byte-aligned .bnzw shards (add --overlay patch.safetensors if needed)
python3 tools/banz_pack.py \
  --model /data/models/Muse-Glimmer-1.5-30B \
  --tp 1 --pack --out /data/packs/muse_glimmer_fp8_tp1 --jobs 8

# Verify pack checksums and alignment
python3 tools/banz_pack.py --verify /data/packs/muse_glimmer_fp8_tp1
```

---

## 4. Launch Production Topologies

### Option A: DeepSeek-V4.1-Flash-1214 TP4 (`262K` ctx, `64 GiB` host KV offload, Vision)

Use the portable production switch files `deploy/dsv41/best_config.env` + `deploy/dsv41/ds51_tp4.env` + `deploy/dsv41/holders_r14.txt`:

```bash
export REPO="$PWD"
export BANZ_ALLOWED_MODULES="0,1,2,3"
export HABANA_VISIBLE_MODULES="0,1,2,3"
export LD_LIBRARY_PATH="$REPO/build/linux-x86_64:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
source "$REPO/deploy/dsv41/best_config.env"
source "$REPO/deploy/dsv41/ds51_tp4.env"

./server/target/release/banz-f1-server \
  --serve --live --backend runner \
  --bind 0.0.0.0:18275 \
  --model deepseek_v4.1_flash_1214 \
  --spec "$REPO/models/deepseek_v4_1_flash_1214.json" \
  --tokenizer /data/models/DeepSeek-V4.1-Flash-1214/tokenizer.json \
  --weights /data/packs/deepseek_v4_1_flash_1214_tp4 \
  --tp 4 --rank 0 \
  --runner-bin "$REPO/deploy/dsv41_runner_wrap.sh" \
  --max-context-tokens 262144 \
  --host-kv-gib 64 \
  --prefill-budget-tokens 8192 \
  --enable-prefix-prefill-skip \
  --preserve-thinking \
  --reasoning-effort high \
  --max-repeat-window 512 \
  --default-max-output-tokens 16384
```

### Option B: Muse-Glimmer-1.5-30B DP4 (`262K` ctx, `G4` promoted config, Vision)

Use the portable `G4` switch file `deploy/muse_glimmer/mg9_dp4.env`, `deploy/muse_glimmer/scal-mg-1024-224.json`, `models/card_ready/muse_glimmer.spec.json` (includes 5-layer `block_drafter`), and `deploy/muse_glimmer/router_settings.json`.

Start one TP1 worker per card on ports `18264..18267` (`mod=4..7` shown as an example):

```bash
export REPO="$PWD"
export LD_LIBRARY_PATH="$REPO/build/linux-x86_64:/usr/lib/habanalabs:${LD_LIBRARY_PATH:-}"
source "$REPO/deploy/muse_glimmer/mg9_dp4.env"

for i in 0 1 2 3; do
  MOD=$((4 + i))
  PORT=$((18264 + i))
  BANZ_ALLOWED_MODULES="$MOD" HABANA_VISIBLE_MODULES="$MOD" \
  ./server/target/release/banz-f1-server \
    --serve --live --backend runner \
    --bind "127.0.0.1:${PORT}" \
    --model muse_glimmer_1.5_30b \
    --spec "$REPO/models/card_ready/muse_glimmer.spec.json" \
    --tokenizer /data/models/Muse-Glimmer-1.5-30B/tokenizer.json \
    --runner-bin "$REPO/build/linux-x86_64/banz_decoder_serve" \
    --tp 1 \
    --runner-args "--strict-spec,--spec,$REPO/models/card_ready/muse_glimmer.spec.json,--pack,/data/packs/muse_glimmer_fp8_tp1,--elfs,$REPO/build/tpc_elfs,--tp,1,--context,262144,--rows,2049,--chats,16,--draft-pack,/data/packs/muse_glimmer_dflash2,--prompt-rows,512,--keep-rows,16384,--vision-dir,/data/packs/muse_glimmer_fp8_tp1/vision" \
    --max-context-tokens 262144 \
    --max-batch 16 \
    --reasoning-effort xhigh \
    --default-top-p 0.95 \
    --default-top-k 64 \
    --default-max-output-tokens 32768 &
done

# Front all 4 workers with the prefix-sticky self-healing DP4 router
python3 -B "$REPO/tools/banz_dp4_router.py" \
  --host 0.0.0.0 --port 18276 \
  --backends http://127.0.0.1:18264,http://127.0.0.1:18265,http://127.0.0.1:18266,http://127.0.0.1:18267 \
  --settings "$REPO/deploy/muse_glimmer/router_settings.json" \
  --read-timeout 1800 \
  --health-interval 2.0 \
  --sticky-allow-colocate-over-idle-for-full-hit \
  --sticky-large-slack 3 \
  --read-bucket-kib 16 \
  --prefix-max-entries 8192
```

---

## 5. Verify Endpoints, Vision & Graded Benchmarks

```bash
# Health checks
curl -sf http://127.0.0.1:18275/health
curl -sf http://127.0.0.1:18276/health

# Honest FP8 fidelity suite (AST coding, math, JSON, tools, 4K-64K NIAH)
python3 tools/banz_fidelity_eval.py --url http://127.0.0.1:18276 --suite all

# OpenAI Chat Completions smoke test
curl -sS http://127.0.0.1:18275/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek_v4.1_flash_1214",
    "messages": [{"role": "user", "content": "Write an iterative Python function fib(n)."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```
