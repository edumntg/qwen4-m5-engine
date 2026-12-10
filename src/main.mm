// src/main.mm
// Bare-metal CLI runner & benchmark for Qwen4-35B-A3B (+ 20B Engram) on Apple M5.

#include "engine.h"
#include "tokenizer.h"
#include "m5_format.h"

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
        "  --no-think   Append empty <think></think> block for fast direct answers\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_dir = "models";
    const char *metal_src = "src/kernels.metal";
    const char *prompt    = "Explain in three crisp sentences how Mixture-of-Experts models save compute.";
    int raw_mode = 0;
    int no_think = 1;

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

    // 1. Prefill
    double t_pf0 = now_ms();
    const float *logits = NULL;
    for (int i = 0; i < n_prompt; ++i) {
        int32_t p1 = (i >= 1) ? tokens[i - 1] : -1;
        int32_t p2 = (i >= 2) ? tokens[i - 2] : -1;
        int need_logits = (i == n_prompt - 1);
        logits = q4_engine_forward_token(eng, tokens[i], p1, p2, i, need_logits);
    }
    double prefill_ms = now_ms() - t_pf0;

    // 2. Autoregressive decode
    uint64_t rng = gp.seed;
    int pos = n_prompt;
    int n_gen = 0;
    double t_dec0 = now_ms();
    char piece[512];

    for (int step = 0; step < gp.max_new_tokens && pos < gp.max_ctx; ++step) {
        int32_t next_id = q4_sample_token(logits, &gp, &rng);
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
