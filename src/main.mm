// src/main.mm
// Bare-metal CLI runner & benchmark for Qwen4-35B-A3B (+ 20B Engram) on Apple M5.

#include "engine.h"
#include "tokenizer.h"
#include "m5_format.h"
#include "server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -m <dir>     Model directory (contains qwen4_core.m5bin, qwen4_engram.bin, qwen4_embed.bin, qwen4_vocab.bin)\n"
        "  -s <path>    Path to kernels.metal (default: src/kernels.metal)\n"
        "  -p <prompt>  User prompt text\n"
        "  -n <int>     Max new tokens to generate (default: 128)\n"
        "  -t <float>   Temperature (default: 0.6, 0 for greedy)\n"
        "  --top-k <n>  Top-k sampling (default: 20)\n"
        "  --top-p <f>  Top-p sampling (default: 0.95)\n"
        "  --ctx <int>  Max QSA KV context length (default: 4096)\n"
        "  --raw        Do not wrap prompt in Qwen4 chat template\n"
        "  --no-think   Append empty <think></think> block for fast direct answers\n"
        "  --bench      Run a warm 128-token prefill + 64-token decode benchmark\n"
        "  --profile    Run detailed per-component GPU stage profiler\n"
        "  --serve      Launch lightweight local Chat Web-App (streaming SSE + tok/s)\n"
        "  --port <n>   HTTP port for --serve (default: 8080)\n"
        "  --web <path> Path to web UI HTML file (default: web/index.html)\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_dir = "models";
    const char *metal_src = "src/kernels.metal";
    const char *web_html  = "web/index.html";
    const char *prompt    = "Explain in three crisp sentences how Mixture-of-Experts models save compute.";
    int raw_mode = 0;
    int no_think = 1;
    int bench_mode = 0;
    int profile_mode = 0;
    int serve_mode = 0;
    int serve_port = 8080;

    q4_gen_params_t gp = {
        .temperature    = 0.6f,
        .top_p          = 0.95f,
        .top_k          = 20,
        .max_new_tokens = 128,
        .max_ctx        = 4096,
        .seed           = 42
    };

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) metal_src = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) gp.max_new_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) gp.temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) gp.top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) gp.top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) gp.max_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--raw") == 0) raw_mode = 1;
        else if (strcmp(argv[i], "--think") == 0) no_think = 0;
        else if (strcmp(argv[i], "--no-think") == 0) no_think = 1;
        else if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
        else if (strcmp(argv[i], "--profile") == 0) profile_mode = 1;
        else if (strcmp(argv[i], "--serve") == 0) serve_mode = 1;
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--web") == 0 && i + 1 < argc) web_html = argv[++i];
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]); return 0;
        }
    }

    char vocab_path[1024];
    snprintf(vocab_path, sizeof(vocab_path), "%s/qwen4_vocab.bin", model_dir);
    q4_tokenizer_t tok;
    if (q4_tokenizer_load(&tok, vocab_path) != 0) return 1;

    q4_engine_t *eng = q4_engine_create(model_dir, metal_src, gp.max_ctx);
    if (!eng) return 1;

    if (serve_mode) {
        int rc = q4_server_run(eng, &tok, web_html, serve_port, gp.max_ctx);
        q4_engine_destroy(eng);
        q4_tokenizer_free(&tok);
        return rc;
    }

    if (profile_mode) {
        q4_engine_profile(eng);
        q4_engine_destroy(eng);
        q4_tokenizer_free(&tok);
        return 0;
    }

    if (bench_mode) {
        const char *long_prompt =
            "<|im_start|>user\n"
            "Write a clear, concise technical explanation of how modern Apple Silicon unified memory, "
            "hardware matrix neural accelerators, sparse Mixture-of-Experts routing, linear recurrent "
            "attention layers such as Gated DeltaNet, and NVMe-streamed n-gram embedding tables work "
            "together to enable large 35-billion-parameter language models to run interactively inside "
            "a 16 GB laptop without spilling weights into system swap or exceeding the memory bandwidth "
            "budget of mobile chips. Cover memory bandwidth bottlenecks during autoregressive token "
            "generation versus compute-bound prompt processing during batched prefill, and explain why "
            "keeping intermediate activations inside on-chip SRAM avoids redundant global memory traffic."
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

        int32_t *btoks = (int32_t *)malloc(sizeof(int32_t) * (size_t)gp.max_ctx);
        int np = q4_tokenizer_encode(&tok, long_prompt, btoks, gp.max_ctx - 1);

        // Warmup pass so all touched weight pages are resident in unified memory
        q4_engine_warmup_pages(eng);
        q4_engine_prefill(eng, btoks, np, 0, -1, -1);
        q4_engine_reset(eng);

        printf("\n[bench] Warm batched prefill (%d tokens via M5 NAX) + %d decode tokens...\n",
               np, gp.max_new_tokens);
        printf("------------------------------------------------------------------------\n");

        double t0 = now_ms();
        const float *lg = q4_engine_prefill(eng, btoks, np, 0, -1, -1);
        double pf_ms = now_ms() - t0;

        uint64_t rng = gp.seed;
        int pos = np, ng = 0;
        char piece[512];
        double td0 = now_ms();
        for (int step = 0; step < gp.max_new_tokens && pos < gp.max_ctx; ++step) {
            int32_t nxt = (gp.temperature <= 1e-5f || gp.top_k == 1)
                ? q4_engine_greedy_token(eng)
                : q4_sample_token(lg, &gp, &rng);
            btoks[pos] = nxt;
            ng++;
            if (nxt == (int32_t)tok.eos_id || nxt == tok.id_im_end || nxt == tok.id_endoftext) break;
            int len = q4_tokenizer_decode_token(&tok, nxt, piece, sizeof(piece));
            if (len > 0) { fwrite(piece, 1, (size_t)len, stdout); fflush(stdout); }
            if (step + 1 < gp.max_new_tokens && pos + 1 < gp.max_ctx) {
                lg = q4_engine_forward_token(eng, nxt, btoks[pos - 1], (pos >= 2) ? btoks[pos - 2] : -1, pos, 1);
            }
            pos++;
        }
        double dc_ms = now_ms() - td0;
        double rss_gb = 0, gpu_gb = 0, eng_ms = 0; uint64_t eng_reads = 0;
        q4_engine_memory_stats(eng, &rss_gb, &gpu_gb);
        q4_engine_engram_stats(eng, &eng_reads, &eng_ms);
        printf("\n------------------------------------------------------------------------\n");
        printf("[bench] Reading (Prefill): %d tok in %.1f ms (%.1f tok/s)\n", np, pf_ms, (double)np / (pf_ms * 1e-3));
        if (ng > 1) {
            printf("[bench] Writing (Decode):  %d tok in %.1f ms (%.2f tok/s)\n", ng - 1, dc_ms, (double)(ng - 1) / (dc_ms * 1e-3));
        }
        printf("[bench] Engram: %llu NVMe reads in %.1f ms (0 MB RAM)\n", (unsigned long long)eng_reads, eng_ms);
        printf("[bench] Memory: RSS %.2f GB | Metal GPU %.2f GB\n", rss_gb, gpu_gb);
        free(btoks);
        q4_engine_destroy(eng);
        q4_tokenizer_free(&tok);
        return 0;
    }

    // Format prompt with Qwen4 chat template unless --raw
    char formatted[32768];
    if (raw_mode) {
        snprintf(formatted, sizeof(formatted), "%s", prompt);
    } else if (no_think) {
        snprintf(formatted, sizeof(formatted),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 prompt);
    } else {
        snprintf(formatted, sizeof(formatted),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                 prompt);
    }

    int32_t *tokens = (int32_t *)malloc(sizeof(int32_t) * (size_t)gp.max_ctx);
    int n_prompt = q4_tokenizer_encode(&tok, formatted, tokens, gp.max_ctx - 1);
    if (n_prompt <= 0) {
        fprintf(stderr, "[main] Tokenization produced 0 tokens\n");
        return 1;
    }

    printf("\n[prompt] %d tokens | temp=%.2f top_k=%d top_p=%.2f\n",
           n_prompt, gp.temperature, gp.top_k, gp.top_p);
    printf("------------------------------------------------------------------------\n");
    fflush(stdout);

    // 1. Batched Prefill on M5 GPU Neural Accelerators
    double t_pf0 = now_ms();
    const float *logits = q4_engine_prefill(eng, tokens, n_prompt, 0, -1, -1);
    double prefill_ms = now_ms() - t_pf0;

    // 2. Autoregressive decode
    uint64_t rng = gp.seed;
    int pos = n_prompt;
    int n_gen = 0;
    double t_dec0 = now_ms();
    char piece[512];

    for (int step = 0; step < gp.max_new_tokens && pos < gp.max_ctx; ++step) {
        int32_t next_id = (gp.temperature <= 1e-5f || gp.top_k == 1)
            ? q4_engine_greedy_token(eng)
            : q4_sample_token(logits, &gp, &rng);
        tokens[pos] = next_id;
        n_gen++;

        if (next_id == (int32_t)tok.eos_id || next_id == tok.id_im_end || next_id == tok.id_endoftext) {
            break;
        }
        int len = q4_tokenizer_decode_token(&tok, next_id, piece, sizeof(piece));
        if (len > 0) {
            fwrite(piece, 1, (size_t)len, stdout);
            fflush(stdout);
        }

        if (step + 1 < gp.max_new_tokens && pos + 1 < gp.max_ctx) {
            int32_t p1 = tokens[pos - 1];
            int32_t p2 = (pos >= 2) ? tokens[pos - 2] : -1;
            logits = q4_engine_forward_token(eng, next_id, p1, p2, pos, 1);
        }
        pos++;
    }
    double decode_ms = now_ms() - t_dec0;

    double rss_gb = 0.0, gpu_gb = 0.0, engram_ms = 0.0;
    uint64_t engram_reads = 0;
    q4_engine_memory_stats(eng, &rss_gb, &gpu_gb);
    q4_engine_engram_stats(eng, &engram_reads, &engram_ms);

    printf("\n------------------------------------------------------------------------\n");
    printf("[perf] Prefill: %d tok in %.1f ms (%.1f tok/s)\n",
           n_prompt, prefill_ms, (double)n_prompt / (prefill_ms * 1e-3));
    if (n_gen > 1) {
        printf("[perf] Decode:  %d tok in %.1f ms (%.2f tok/s)\n",
               n_gen - 1, decode_ms, (double)(n_gen - 1) / (decode_ms * 1e-3));
    }
    printf("[perf] Engram:  %llu NVMe reads in %.1f ms (%.2f ms/tok overlapped, 0 MB RAM)\n",
           (unsigned long long)engram_reads, engram_ms,
           engram_ms / (double)(n_prompt + n_gen));
    printf("[mem]  Process RSS: %.2f GB | Metal GPU Allocated: %.2f GB\n", rss_gb, gpu_gb);

    free(tokens);
    q4_engine_destroy(eng);
    q4_tokenizer_free(&tok);
    return 0;
}
