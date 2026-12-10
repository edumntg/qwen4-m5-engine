# qwen4-m5-engine

A bare-metal **C / Objective-C++ + Metal 4 (MSL 4.0)** LLM inference engine written from scratch to run **one model on one chip**: **Qwen4-35B-A3B (+ 20B Engram)** on an **Apple M5 MacBook Air (16 GB Unified Memory)**.

No `llama.cpp`, no `MLX`, no `Core ML`, no `PyTorch` at runtime — just bare-metal Metal 4 kernels compiled directly on macOS 26 (no full Xcode install required).

## Architecture & M5-Specific Design

Qwen4-35B-A3B is a 56.8B-parameter hybrid architecture (35B MoE core + 20B Layer-1 Engram n-gram table + 2B MTP head) with ~3B active parameters per token. This engine exploits every piece of the M5 silicon and Qwen4's exact graph:

1. **Fused On-Chip SRAM MoE Layer (`moe_router_topk` + `moe_fused_gate_up_swiglu` + `moe_fused_down_reduce`)**
   - 32.2B routed experts (256 experts × 40 layers) are packed into a custom branchless **`M5_Q2_G128`** format (2.25 bits/weight via 4-iteration Alternating Least Squares MSE optimization → **9.06 GB** total).
   - Input activations (`2048 × fp32` = 8 KB) stay pinned in M5 threadgroup SRAM while all 8 routed experts + 1 shared expert (`M5_Q4_0`) unpack straight into registers and fuse `SwiGLU`.
   - All 9 × 512 intermediates (**18 KB < 32 KB** M5 threadgroup SRAM) stay pinned on-chip during `down_proj` weighted reduction — zero atomics, single output write.

2. **Custom Fused Gated DeltaNet Kernel (`gdn_conv1d_silu` + `gdn_delta_rule_fused`)**
   - 30 of the 40 layers are Gated DeltaNet linear-attention layers (`32` V-heads, `16` QK-heads, `head_dim = 128`, fixed 31 MB recurrent state regardless of sequence length).
   - One Metal threadgroup per V-head (128 threads = 1 column per thread) performs L2 normalization, delta-rule state update with coalesced 512-byte cache-line strides, and Qwen4's **sigmoid-gated** RMSNorm in one fused pass.

3. **Zero-RAM NVMe Engram & Embedding Streamer (`src/engram.c`)**
   - The **20B Layer-1 Engram table (11.52 GB `IQ4_NL`)** and **248K token embeddings (286 MB `IQ4_NL`)** are opened with **`fcntl(fd, F_NOCACHE, 1)`** so macOS's unified buffer cache never loads them into RAM or evicts GPU weights.
   - Because Engram row hashes depend only on raw token IDs (8 bigram + 8 trigram rows), a background pthreads worker issues 16 direct NVMe `pread()` calls **before Layer 0 starts on GPU**, overlapping NVMe I/O with Layer 0 so the 2048-float Engram vector is waiting in shared memory before Layer 1 begins.

4. **Full Qwen4 Graph Support**
   - **Hyper-Connections (`hc = 4`, `hc_lr = 256`):** Grouped RMSNorm, low-rank gated mixing, and `2 * sigmoid(inject)` residual scatter across all 40 layers + final HC output head.
   - **QSA Sparse Attention (10 layers):** Interleaved `[Q | gate]` projections, Q/K RMSNorm, partial split-half RoPE (`rope_dim = 64`, `theta = 1e7`), 4-token block mean-pooled MQA indexer (top-512 blocks = 2,048-token budget), and sigmoid output gating.
   - **M5 GPU Neural Accelerators (Metal 4 `mpp::tensor_ops::matmul2d`):** Hardware matrix-engine GEMM kernel (`gemm_q4_0_nax`) targeting Apple GPU Family 10's per-core Neural Accelerators.

## Repository Layout

```text
qwen4-m5-engine/
├── Makefile
├── src/
│   ├── m5_format.h      # M5 binary format spec (M5Q4 / 4ENG / 4EMB / 4VOC) & quant structs
│   ├── kernels.metal    # Bare-metal Metal 4 (MSL 4.0) kernels + mpp::tensor_ops::matmul2d
│   ├── engine.h / .mm   # Objective-C++ Metal 4 runtime (zero-copy mmap, static shared arena)
│   ├── engram.h / .c    # Zero-RAM F_NOCACHE NVMe Engram + embedding streamer & prefetch worker
│   ├── tokenizer.h / .c # Standalone C GPT-2 byte-level BPE tokenizer
│   └── main.mm          # CLI inference runner & benchmark harness
├── tools/
│   └── pack_m5.c        # Multi-threaded C converter: GGUF -> M5-native packed binaries
└── tests/
    └── test_kernels.mm  # Numerical verification of every Metal 4 kernel on M5 GPU
```

## Build & Run

Only macOS 26 Command Line Tools (`clang` / `clang++`) are required — Metal 4 shaders compile at runtime via macOS's built-in Metal compiler (no full Xcode installation needed).

```bash
# Build packer, engine, and run Metal 4 GPU kernel unit tests
make all test

# Pack downloaded Qwen4-35B-A3B GGUF weights into M5-native binaries (~10.5 GB core + 11.52 GB Engram)
./build/pack_m5 models/qwen4-core-src.gguf models/qwen4-engram-src.gguf models/

# Run inference
./build/qwen4_m5 -m models -p "Explain how Mixture-of-Experts models save compute." -n 128
```

## Benchmarks (Apple M5 MacBook Air, 16 GB Unified Memory)

*(Measured directly on hardware — populated after end-to-end verification.)*
