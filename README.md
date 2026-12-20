# qwen4-m5-engine

A bare-metal **C / Objective-C++ + Metal 4 (MSL 4.0)** LLM inference engine written from scratch to run **one model on one chip**: **Qwen4-35B-A3B (+ 20B Engram)** on an **Apple M5 MacBook Air (16 GB Unified Memory)**.

No `llama.cpp`, no `MLX`, no `Core ML`, no `PyTorch` at runtime — just bare-metal Metal 4 kernels compiled directly via macOS 26 Command Line Tools (no full Xcode install required).

## Optimization Progress

![Optimization Progress](docs/perf_progress.svg)

## Measured Performance (Apple M5 MacBook Air, 16 GB RAM, macOS 26.6)

| Metric | Measured Result |
| :--- | :--- |
| **Model** | Qwen4-35B-A3B + 20B Engram + Native `blk.40` MTP (~55B active+table params, ~3B active/tok) |
| **Reading (Warm Batched Prefill)** | **388.4 tok/s** on 148-tok `--bench` (**463.7 tok/s** on 252-tok prompt) via hybrid `64×64×32`+`32×32×64` NAX, `16×64×64` Q2 MoE, register-pinned GDN |
| **Writing (`--bench`, Open-Ended Tech)** | **80.85 tok/s** lossless (`v12`) · **84.54 tok/s** `--fast-vocab` (`v12`) · **96.83 tok/s** Criticality-Gated FSD (`v13`, **2.45×** vs `v0` `39.54`, `4/4` functional PASS, `Exact-Target PPL = 1.48–1.51`) |
| **Writing (Multi-Workload Warm Suite)** | **94.8–100.0 tok/s** technical prose · **97.9–106.3 tok/s** C codegen · **115.0–129.6 tok/s** code refactoring · **98.2–109.4 tok/s** JSON edit · **119.7–125.9 tok/s** math reasoning |
| **Metal GPU Memory Allocated** | **10.58 GB** with `blk.40` MTP (**10.14 GB** core only) — fits inside M5's 11.84 GB working set, zero swap |
| **Host Process RSS** | **0.18 – 0.28 GB** |
| **20B Engram Table (11.52 GB `IQ4_NL`)** | **0 MB RAM** — streamed directly from NVMe (`F_NOCACHE` + parallel GCD `pread`, overlapped with Layer 0 & MTP drafting) |

### Warm Multi-Workload Writing & Quality Evaluation (`--eval-quality` & `--bench-suite`)

All accuracy checks run deterministic greedy decoding (`temp = 0`) and score generated tokens against the **exact full-8-expert, full-248K-vocab target model** (`Exact-Target PPL` & `Top-1%`) plus 4 functional tests (Math `17*24+83=491`, C Quicksort syntax, Code Refactoring `dot_prod`/`norm_vec`/`NULL`, Verbatim JSON Edit):

| Mode | `--bench` (Tech) | Math (`491`) | C Quicksort | Code Refactor | JSON Edit | Functional | Exact-Target PPL (Top-1%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0` Baseline (1-tok)** | 39.54 tok/s | — | — | — | — | — | 1.386 (100.0%) |
| **`v11` Hybrid Spec (Lossless)** | 73.57 tok/s | — | 89.3–93.6 tok/s | 101.45 tok/s | 85.58 tok/s | 4/4 PASS | 1.386 (100.0%) |
| **`v12` DirectMoE + 2-Pass MTP (Lossless)** | **80.85 tok/s** | — | **97.94 tok/s** | **114.99 tok/s** | **98.16 tok/s** | 4/4 PASS | 1.386 (100.0%) |
| **`v12` + `--fast-vocab`** | **84.54 tok/s** | — | **104.93 tok/s** | **122.52 tok/s** | **107.27 tok/s** | 4/4 PASS | 1.386 (100.0%) |
| **`v13` Training-Free FSD (`--fsd-gap 1.50 --draft 7 --fast-vocab`)** | **96.83 tok/s** | **125.86 tok/s** | **106.34 tok/s** | **129.63 tok/s** | **109.41 tok/s** | **4/4 PASS** | **1.507 (86.5%)** |
| **`v13` MTP-Only Criticality-Gated FSD (`--fsd-gap 1.80 --fsd-crit 1.65`)** | **2.64 tok/step** (+25%) | **4.34 tok/step** | **3.53 tok/step** | **5.30 tok/step** | **4.43 tok/step** | **4/4 PASS** | **1.480 (87.5%)** |

> **Key empirical finding on Qwen4-35B-A3B:** Aggressive verification-time MoE expert pruning (`--moe-budget 16..20`, `--moe-topk 6`, `--moe-topp 0.85`) degraded Exact-Target PPL (`1.386 → 1.97–2.32`) and lowered `blk.40` MTP agreement. Keeping all 8 target experts intact while applying **MTP-only Criticality-Gated Training-Free FSD** (`--fsd-gap 1.80 --fsd-crit 1.65`, keeping N-gram prompt-copy drafts strictly exact top-1 and enforcing strict top-1 whenever target `top1 - top2 >= 1.65`) preserved **4/4 functional PASS** and **`PPL = 1.480` (`87.5%` exact top-1)** while boosting accepted tokens/step by **+13% to +25%**.

```sh
# Lossless default (100% bit-exact greedy parity)
./build/qwen4_m5 --bench -t 0

# Fast Criticality-Gated Training-Free FSD (opt-in, preserves 4/4 functional checks & PPL ~1.48)
./build/qwen4_m5 --fast-vocab --fsd-gap 1.80 --fsd-crit 1.65 --draft 7 --mtp-margin 0.50 --eval-quality
```

## Two-pass MTP proposal head

For Q4 draft vocabularies with at least 8,192 rows and a multiple of 128
rows, the engine first scores 512 of 2,048 channels. Within each group of
32 tokens it keeps the four highest scores. It then recomputes those rows
and all of the first 512 token IDs with all 2,048 channels. Keeping the
lowest IDs helps preserve punctuation and whitespace in code.

This changes which tokens the draft model proposes and may change its
confidence margin. With the default settings the target checks every proposal against all
248,320 rows. Use `--mtp-dense` to compare with the previous Q4 proposal
head. The numbers in the original performance table predate this change.
To compare the phases on a machine with sufficient free memory, use
`--profile-spec` with and without `--mtp-dense`. See the
[benchmark notes](benchmarks/README.md) for resource limits.

## Experimental reduced target vocabulary

`--fast-vocab` is opt-in and **can change greedy output**. It scores the
first 131,072 rows, the last 512 rows (including end-of-turn tokens), and
up to eight additional blocks of 256 rows containing prompt tokens.
It falls back to full scoring when the prompt needs more blocks, when
a verification input falls outside the selected rows, or when the batch
has more than 12 inputs. Prefill, single-token decode and non-greedy
sampling still use the full target vocabulary. This option does not
reduce the model's resident weight allocation.

For a separate comparison on a Mac with enough available memory, run

```sh
./build/bench_guard ./build/qwen4_m5 --bench -n 96 -t 0 --fast-vocab
```

In a staged replay of 45 verification batches for the technical prompt,
all 95 greedy predictions matched the saved v11 sequence. The combined GPU
time of the output mixer, projection and argmax was 58.7 ms with the option
and 109.8 ms with the full vocabulary. These timings exclude drafting and
the transformer layers. Other prompts, particularly multilingual tasks,
can need tokens outside the selected rows. Leave the flag off when exact
greedy decoding is required.

## Verified prompt copying on M5

Use `--spec copy` for long passages that should stay close to the input. The default
`hybrid` mode remains suitable for chat and short edits. Both modes use the same
target weights and vocabulary. The copy mode can stream in larger bursts.

```sh
./build/qwen4_m5 --spec copy -t 0 -n 512 -p "$(cat request.txt)"
./build/qwen4_m5 --serve --spec copy --port 8080
python3 benchmarks/compare_copy.py --repeats 3
python3 benchmarks/compare_copy.py --edit
./build/qwen4_m5 --bench-suite --bench-ids --spec copy -t 0
```

After 24 matching tokens in the current prompt, the engine can verify 32–128
inputs in one batched NAX pass. It checks each draft against the target, stops
at the first mismatch and commits only the retained recurrent state. Short
matches use the existing hybrid path. The optional input cache holds up to
2,048 tokens of embeddings and Engram vectors (32 MiB). Large verification
buffers grow on first use and increase measured Metal allocation from 10.72
to 11.04 GB. They remain allocated until the engine is destroyed.

The comparison script alternates execution order and checks greedy output
bytes. Rates exclude prefill and the first token. The copy workload requests
512 tokens from 55 numbered records. The edit workload requests 256 tokens
with one replacement in record 10, exercising partial acceptance.

| Decode workload | Hybrid tok/s | Copy tok/s | Speedup |
|---|---:|---:|---:|
| Verbatim records, median of three paired runs | 131.79 | 271.66 | 2.06× |
| One edit, one paired run | 132.34 | 190.62 | 1.44× |

The five original suite cases produced the same 704 greedy token IDs as
revision `3ce6fbe` in one local run. Open-ended writing measured 61.77 tok/s
versus 62.37 tok/s before the change. Large batches use different floating-point
reductions, so token equality on these inputs does not guarantee parity on
every prompt.

## Architecture & M5-Specific Design

1. **Lossless Hybrid Speculative Decoding (`blk.40` MTP + 16-Gram Lookup + Zero-SRAM Verify)**
   - **Native Qwen4 MTP (`blk.40`, `qwen4_mtp.m5bin` 472 MB):** Single QSA+MoE draft layer packed with `Q4_0` routed experts + top-65K frequency-ordered `Q4_0` draft LM head (auto-expands to full 248K for multilingual prompts) → **1.26 ms/draft** while asynchronously prefetching NVMe Engram rows on GCD.
   - **Zero-SRAM, Zero-Spill Multi-Token Verify (`Verify B=4` in `25.5 ms` GPU, 3.3× faster than NAX `m16`):** Compile-time-unrolled `template<uint TB>` L1-resident `half4` 2-row-wide Q4_0 GEMV (`130 GB/s` = 85% of M5's 153 GB/s bus on LM head!), Split-K=2 Q8_0 GEMV, fused shared-expert Gate+Up+SwiGLU, and **indirect compacted MoE dispatch** with register-pinned `uint4` Q2 weights (launches only ~25 active experts instead of 256).
   - **Non-Destructive Recurrent Rollback & Lazy MTP KV Sync:** `gdn_delta_rule_verify` and `ple_dilated_conv_add_verify` read untouched `S_in` and write post-`B` `S_out` (**0.000 ms pointer swap** on full accept; exact GPU rollback on partial accept). Accepted `(emb, h_trunk)` pairs are lazily queued from RAM and flushed inside the next MTP draft `d=0` command buffer.
   - **Adaptive Depth-Ramped Confidence Gating:** Stops early on uncertain open-ended tokens to avoid sparse-MoE active-expert bloat, while extending to `K=5..7` on confident code/prose stretches. Exact greedy parity (`temp = 0`) and exact rejection sampling (`temp > 0`).

2. **Fused On-Chip SRAM MoE Layer (`moe_router_topk`, `moe_fused_gate_up_swiglu`, `moe_fused_down_reduce`, `moe_grouped_*`)**
   - 32.2B routed experts (256 experts × 40 layers) are packed into a custom branchless **`M5_Q2_G128`** format (2.25 bits/weight via 4-iteration Alternating Least Squares MSE optimization → **9.06 GB** total).
   - **Decode:** Input activations (`2048 × fp32` = 8 KB) stay pinned in M5 threadgroup SRAM during gate/up/SwiGLU, and all `9 × 512` active expert intermediates (**18 KB < 32 KB** threadgroup SRAM) stay pinned on-chip during the `down_proj` weighted reduction — zero atomics, single output write.
   - **Prefill:** Expert-grouped bucketing (`B = 256`) loads each active expert's `M5_Q2_G128` weights once for all tokens routed to it, while the shared expert and all dense projections run directly on **M5 GPU Neural Accelerators** via Metal 4 `mpp::tensor_ops::matmul2d`.

3. **Custom Fused Gated DeltaNet Kernel (`gdn_conv1d_silu`, `gdn_delta_rule_fused`, `gdn_delta_rule_batch`, `gdn_delta_rule_verify`)**
   - 30 of the 40 layers are Gated DeltaNet linear-attention layers (`32` V-heads, `16` QK-heads in tiled order `hv & 15`, `head_dim = 128`, fixed 60 MB FP32 state across all 30 layers regardless of context length).
   - One Metal threadgroup per V-head (128 threads = 1 column per thread) performs L2 normalization, delta-rule state update with coalesced 512-byte cache-line strides, and Qwen4's **sigmoid-gated** RMSNorm in one fused pass.

4. **Zero-RAM NVMe Engram & Embedding Streamer (`src/engram.c`)**
   - The **20B Layer-1 Engram table (11.52 GB `IQ4_NL`)** and **248K token embeddings (286 MB `IQ4_NL`)** are opened with **`fcntl(fd, F_NOCACHE, 1)`** so macOS's unified buffer cache never loads them into RAM or evicts GPU weights.
   - Because Engram row hashes depend only on raw token IDs (8 bigram + 8 trigram rows with EOS window reset), a background prefetch worker dispatches all 16 NVMe `pread()` calls concurrently via GCD **before Layer 0 starts on GPU** (and in parallel with MTP drafting during speculative decode), overlapping NVMe I/O so the 2048-float Engram vector is ready before Layer 1 begins.

5. **Full Qwen4 Graph Support**
   - **Hyper-Connections (`hc = 4`, `hc_lr = 256`):** Grouped RMSNorm, low-rank gated mixing, and `2 * sigmoid(inject)` residual scatter across all 40 layers + final HC output head.
   - **QSA Sparse Attention (10 layers):** Interleaved `[Q | gate]` projections, Q/K RMSNorm, partial split-half RoPE (`rope_dim = 64`, `theta = 1e7`), 4-token block mean-pooled MQA indexer (top-512 blocks = 2,048-token budget), and sigmoid output gating.

## Repository Layout

```text
qwen4-m5-engine/
├── Makefile
├── src/
│   ├── m5_format.h      # M5 binary format spec (Q4M5 / 4ENG / 4EMB / 4VOC) & quant structs
│   ├── kernels.metal    # Bare-metal Metal 4 (MSL 4.0) kernels + NAX matmul2d + zero-SRAM verify
│   ├── engine.h / .mm   # Objective-C++ Metal 4 runtime (zero-copy mmap, hybrid MTP+N-gram spec)
│   ├── engram.h / .c    # Zero-RAM F_NOCACHE NVMe Engram + embedding streamer & GCD prefetch
│   ├── tokenizer.h / .c # Standalone C GPT-2 byte-level BPE tokenizer
│   ├── server.h / .mm   # Bare-metal POSIX HTTP + SSE streaming chat server (warm speculative)
│   └── main.mm          # CLI inference runner, --bench, --bench-suite, --profile-spec & --serve
├── web/
│   └── index.html       # Zero-dependency dark-mode streaming Chat Web-App with per-reply tok/s
├── tools/
│   ├── pack_m5.c        # Multi-threaded C converter: GGUF -> M5-native core, Engram & MTP binaries
│   └── gen_chart.py     # Generates docs/perf_progress.svg from benchmarks/history.json
└── tests/
    └── test_kernels.mm  # 16 numerical tests of Metal kernels on M5
```

## Build & Run

Only macOS 26 Command Line Tools (`clang` / `clang++`) are required — Metal 4 shaders compile at runtime via macOS's built-in Metal compiler (no full Xcode installation needed).

```bash
# 1. Build packer, engine, and run all 16 Metal 4 GPU kernel unit tests
make all test

# 2. Download Qwen4-35B-A3B UD-Q4_K_S core + 20B IQ4_NL Engram GGUF shards into models/
mkdir -p models
curl -L -o models/qwen4-core-src.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
curl -L -o models/qwen4-engram-src.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf

# 3. Pack into M5-native binaries (10.56 GB GPU core + 11.52 GB NVMe Engram + 286 MB NVMe embed + 8 MB vocab)
#    Optional: --quant q4 (~19.6 GB, 24-32+ GB Macs), --quant q8 (~37.1 GB, 48-64+ GB Macs), or --dense-q8 (~11.8 GB)
./build/pack_m5 models/qwen4-core-src.gguf models/qwen4-engram-src.gguf models/

# 3b. Pack Qwen4's native blk.40 MTP draft layer (472 MB Q4_0 experts -> enables hybrid speculative decode!)
./build/pack_m5 --mtp-only models/qwen4-core-src.gguf models/

# 4. Launch lightweight local Chat Web-App (streaming SSE + speculative decode + per-reply tok/s!)
./build/qwen4_m5 --serve --port 8080
# Then open http://127.0.0.1:8080 in your browser (or run `make serve`)

# 5. Or run CLI inference, warm --bench, 5-workload --bench-suite, or --profile-spec
./build/qwen4_m5 -m models -p "Explain in three crisp sentences how Mixture-of-Experts models save compute." -n 128 -t 0.0
./build/qwen4_m5 -m models --bench -n 96 -t 0.0
./build/qwen4_m5 -m models --bench-suite -t 0.0
./build/qwen4_m5 -m models --profile-spec
```

## OpenAI-Compatible API & OpenCode Setup

`--serve` exposes both the local Chat UI (`http://127.0.0.1:8080`) and an **OpenAI-compatible API** (`GET /v1/models`, `POST /v1/chat/completions`) with:
- Streaming SSE and non-streaming JSON responses
- Native Qwen4 XML (`<function=...><parameter=...>`) and JSON tool calling (`tools` / `tool_calls` / `role: "tool"`)
- Automatic KV/GDN prefix reuse across multi-turn tool loops

```bash
# 1. Start the bare-metal M5 server (Agentic Fast+Smart mode is ON by default:
#    16K ctx, --spec copy, --fast-vocab, MTP-only Criticality-Gated FSD 1.80/1.65,
#    and automatic 100% strict decoding inside <tool_call> blocks!)
./build/qwen4_m5 --serve --port 8080

# (Optional: pass --lossless for 100% strict greedy everywhere)
./build/qwen4_m5 --serve --port 8080 --lossless

# 2. Copy the OpenCode config (or install OpenCode: brew install anomalyco/tap/opencode)
mkdir -p ~/.config/opencode
cp examples/opencode.json ~/.config/opencode/opencode.json
opencode
```

## Live Logs, Prometheus `/metrics`, and Docker Observability Stack (OTel + Prometheus + Grafana)

Because Docker containers on macOS run inside a Linux VM and cannot access Apple M5's Metal 4 GPU directly, `qwen4_m5` runs natively on macOS (at full Metal 4 speed) and exposes live structured logs plus a zero-dependency Prometheus `/metrics` endpoint (`GET /metrics`, `GET /health`), while Docker Compose runs the optional **OpenTelemetry Collector + Prometheus + Grafana** stack:

```bash
# Native M5 server with live request/prefill/tool_call/decode logs:
./scripts/run.sh          # or: make up

# Native M5 server + Docker OTel Collector + Prometheus + Grafana dashboard:
./scripts/run.sh --observability   # or: make up-observability
# -> Grafana:    http://127.0.0.1:3000  (admin / admin, auto-provisioned Qwen4 M5 dashboard)
# -> Prometheus: http://127.0.0.1:9090
# -> Metrics:    http://127.0.0.1:8080/metrics
```
