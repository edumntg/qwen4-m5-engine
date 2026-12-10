# qwen4-m5-engine

A bare-metal **C / Objective-C++ + Metal 4 (MSL 4.0)** LLM inference engine written from scratch to run **one model on one chip**: **Qwen4-35B-A3B (+ 20B Engram)** on an **Apple M5 MacBook Air (16 GB Unified Memory)**.

No `llama.cpp`, no `MLX`, no `Core ML`, no `PyTorch` at runtime — just bare-metal Metal 4 kernels compiled directly via macOS 26 Command Line Tools (no full Xcode install required).

## Optimization Progress

![Optimization Progress](docs/perf_progress.svg)

## Measured Performance (Apple M5 MacBook Air, 16 GB RAM, macOS 26.6)

| Metric | Measured Result |
| :--- | :--- |
| **Model** | Qwen4-35B-A3B + 20B Engram (~55B active+table params, ~3B active/tok) |
| **Reading (Warm Batched Prefill, 148 tok)** | **388.4 tok/s** (381.1 ms E2E, **447.6 tok/s GPU** via hybrid `64×64×32`+`32×32×64` NAX, `16×64×64` Q2 MoE, register-pinned GDN) |
| **Writing (Autoregressive Decode)** | **52.7 – 53.4 tok/s** (~18.7 ms/tok via FP16 router, fused HC combine+norm, wide/split-K GEMV, GPU argmax) |
| **Metal GPU Memory Allocated** | **10.14 GB** (fits inside M5's 11.84 GB working set, zero swap) |
| **Host Process RSS** | **0.07 GB** |
| **20B Engram Table (11.52 GB `IQ4_NL`)** | **0 MB RAM** — streamed directly from NVMe (`F_NOCACHE` + parallel GCD `pread`, ~0.27 ms/tok overlapped with Layer 0) |

## Architecture & M5-Specific Design

1. **Fused On-Chip SRAM MoE Layer (`moe_router_topk`, `moe_fused_gate_up_swiglu`, `moe_fused_down_reduce`, `moe_grouped_*`)**
   - 32.2B routed experts (256 experts × 40 layers) are packed into a custom branchless **`M5_Q2_G128`** format (2.25 bits/weight via 4-iteration Alternating Least Squares MSE optimization → **9.06 GB** total).
   - **Decode:** Input activations (`2048 × fp32` = 8 KB) stay pinned in M5 threadgroup SRAM during gate/up/SwiGLU, and all `9 × 512` active expert intermediates (**18 KB < 32 KB** threadgroup SRAM) stay pinned on-chip during the `down_proj` weighted reduction — zero atomics, single output write.
   - **Prefill:** Expert-grouped bucketing (`B = 128`) loads each active expert's `M5_Q2_G128` weights once for all tokens routed to it, while the shared expert and all dense projections run directly on **M5 GPU Neural Accelerators** via Metal 4 `mpp::tensor_ops::matmul2d`.

2. **Custom Fused Gated DeltaNet Kernel (`gdn_conv1d_silu`, `gdn_delta_rule_fused`, `gdn_delta_rule_batch`)**
   - 30 of the 40 layers are Gated DeltaNet linear-attention layers (`32` V-heads, `16` QK-heads in tiled order `hv & 15`, `head_dim = 128`, fixed 60 MB FP32 state across all 30 layers regardless of context length).
   - One Metal threadgroup per V-head (128 threads = 1 column per thread) performs L2 normalization, delta-rule state update with coalesced 512-byte cache-line strides, and Qwen4's **sigmoid-gated** RMSNorm in one fused pass.

3. **Zero-RAM NVMe Engram & Embedding Streamer (`src/engram.c`)**
   - The **20B Layer-1 Engram table (11.52 GB `IQ4_NL`)** and **248K token embeddings (286 MB `IQ4_NL`)** are opened with **`fcntl(fd, F_NOCACHE, 1)`** so macOS's unified buffer cache never loads them into RAM or evicts GPU weights.
   - Because Engram row hashes depend only on raw token IDs (8 bigram + 8 trigram rows with EOS window reset), a background prefetch worker dispatches all 16 NVMe `pread()` calls concurrently via GCD **before Layer 0 starts on GPU**, overlapping NVMe I/O with Layer 0 so the 2048-float Engram vector is ready in shared memory before Layer 1 begins.

4. **Full Qwen4 Graph Support**
   - **Hyper-Connections (`hc = 4`, `hc_lr = 256`):** Grouped RMSNorm, low-rank gated mixing, and `2 * sigmoid(inject)` residual scatter across all 40 layers + final HC output head.
   - **QSA Sparse Attention (10 layers):** Interleaved `[Q | gate]` projections, Q/K RMSNorm, partial split-half RoPE (`rope_dim = 64`, `theta = 1e7`), 4-token block mean-pooled MQA indexer (top-512 blocks = 2,048-token budget), and sigmoid output gating.

## Repository Layout

```text
qwen4-m5-engine/
├── Makefile
├── src/
│   ├── m5_format.h      # M5 binary format spec (Q4M5 / 4ENG / 4EMB / 4VOC) & quant structs
│   ├── kernels.metal    # Bare-metal Metal 4 (MSL 4.0) kernels + mpp::tensor_ops::matmul2d
│   ├── engine.h / .mm   # Objective-C++ Metal 4 runtime (zero-copy mmap, static shared arena)
│   ├── engram.h / .c    # Zero-RAM F_NOCACHE NVMe Engram + embedding streamer & GCD prefetch
│   ├── tokenizer.h / .c # Standalone C GPT-2 byte-level BPE tokenizer
│   ├── server.h / .mm   # Bare-metal POSIX HTTP + SSE streaming chat server (warm multi-turn)
│   └── main.mm          # CLI inference runner, benchmark harness & --serve launcher
├── web/
│   └── index.html       # Zero-dependency dark-mode streaming Chat Web-App with per-reply tok/s
├── tools/
│   └── pack_m5.c        # Multi-threaded C converter: GGUF -> M5-native packed binaries
└── tests/
    └── test_kernels.mm  # Numerical verification of every Metal 4 kernel on M5 GPU
```

## Build & Run

Only macOS 26 Command Line Tools (`clang` / `clang++`) are required — Metal 4 shaders compile at runtime via macOS's built-in Metal compiler (no full Xcode installation needed).

```bash
# 1. Build packer, engine, and run Metal 4 GPU kernel unit tests
make all test

# 2. Download Qwen4-35B-A3B UD-Q4_K_S core + 20B IQ4_NL Engram GGUF shards into models/
mkdir -p models
curl -L -o models/qwen4-core-src.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf
curl -L -o models/qwen4-engram-src.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf

# 3. Pack into M5-native binaries (10.56 GB GPU core + 11.52 GB NVMe Engram + 286 MB NVMe embed + 8 MB vocab)
./build/pack_m5 models/qwen4-core-src.gguf models/qwen4-engram-src.gguf models/

# 4. Launch lightweight local Chat Web-App (streaming SSE + per-reply tok/s, weights stay warm!)
./build/qwen4_m5 --serve --port 8080
# Then open http://127.0.0.1:8080 in your browser (or run `make serve`)

# 5. Or run CLI inference / warm benchmark directly
./build/qwen4_m5 -m models -p "Explain in three crisp sentences how Mixture-of-Experts models save compute." -n 128 -t 0.0
./build/qwen4_m5 -m models --bench -n 96 -t 0.0
```
