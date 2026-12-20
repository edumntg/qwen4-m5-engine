// src/main.mm
// Bare-metal CLI runner & benchmark for Qwen4-35B-A3B (+ 20B Engram) on Apple M5.

#include "engine.h"
#include "tokenizer.h"
#include "m5_format.h"
#include "server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <sys/sysctl.h>

static void print_routes(const q4_spec_stats_t &s) {
    if (!s.unique_experts) return;
    double slots = (double)s.verify_rows * Q4_NUM_LAYERS * Q4_NUM_EXPERTS_PER_TOK;
    printf("[routes] Fast verify kept %llu/%llu rows, %llu distinct layer-expert pairs "
           "(%.1f%% repeated selections), %llu used only by discarded rows (%.1f%%)\n",
           s.retained_rows, s.verify_rows, s.unique_experts, 100.0 * (1 - s.unique_experts / slots),
           s.discarded_experts, 100.0 * s.discarded_experts / s.unique_experts);
}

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
        "  --bench      Benchmark warm prefill and decode (-n controls length)\n"
        "  --bench-suite Run five warm workloads (-t 0 for greedy)\n"
        "  --expert-cache <slots> Cache 8-256 experts per layer on demand (slower, less memory)\n"
        "  --bench-routes Count expert reuse and discarded work in fast verification\n"
        "  --bench-ids  Print generated token IDs for --bench or --bench-suite\n"
        "  --profile    Run detailed per-component GPU stage profiler\n"
        "  --profile-spec Profile small-batch verify (B=2..12) & native Qwen4 MTP latency\n"
        "  --spec <m>   Speculative decoding mode: off, ngram (0), mtp (1), hybrid (2, default), copy (3)\n"
        "  --draft <k>  Max speculative draft tokens per step (default: 5, max: 11)\n"
        "  --mtp-q2     Use Q2_G128 draft head if packed (otherwise Q4_0)\n"
        "  --fork-draft Verify a second final MTP candidate in greedy mode\n"
        "  --fast-vocab Approximate greedy verification with a smaller vocabulary (can change output)\n"
        "  --moe-budget <E> MoE-Spec max unique experts per layer during verify (0 = unlimited)\n"
        "  --moe-topk <K>   Max active routed experts per token during verify (1..8, default 8)\n"
        "  --moe-topp <P>   Dynamic top-p cumulative expert mass threshold (0.5..1.0, default 1.0)\n"
        "  --fsd-gap <tau>  Training-free Fuzzy Speculative Decoding max logit gap (0 = lossless)\n"
        "  --fsd-crit <m>   Criticality-gated FSD target margin cutoff (default 1.8)\n"
        "  --eval-quality   Run quantitative accuracy (baseline PPL + 4 functional checks) & speed suite\n"
        "  --mtp-dense  Disable two-pass Q4 draft vocabulary screening\n"
        "  --mtp-vocab <n> Limit MTP draft rows only (0 for full vocabulary)\n"
        "  --mtp-pos-off <0|1> MTP RoPE position offset (default: 0)\n"
        "  --mtp-margin <f>    Adaptive MTP confidence early-stop margin (default: 1.4, 0 = off)\n"
        "  --serve      Launch local Chat UI + OpenAI API (16GB-safe Fast+Smart default)\n"
        "  --resident   Force all 256 experts resident in GPU RAM in --serve (needs 24GB+ or closed apps)\n"
        "  --lossless   Disable Fast+Smart defaults in --serve (strict 100%% lossless greedy)\n"
        "  --port <n>   HTTP port for --serve (default: 8080)\n"
        "  --web <path> Path to web UI HTML file (default: web/index.html)\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_dir = "models";
    int model_explicit = 0;
    const char *metal_src = "src/kernels.metal";
    const char *web_html  = "web/index.html";
    const char *prompt    = "Explain in three crisp sentences how Mixture-of-Experts models save compute.";
    int raw_mode = 0;
    int no_think = 1;
    int bench_mode = 0, cache_slots = 0;
    int bench_suite = 0, bench_ids = 0, bench_routes = 0, eval_quality = 0;
    int profile_mode = 0;
    int profile_spec = 0;
    int serve_mode = 0;
    int serve_port = 8080;
    int resident_flag = 0;
    int cache_explicit = 0;
    int lossless_flag = 0;
    int ctx_explicit = 0;
    int spec_explicit = 0;
    int fsd_explicit = 0;
    int margin_explicit = 0;
    int spec_mode  = 2;     // -1=off, 0=ngram, 1=mtp, 2=hybrid
    int max_draft  = 5;
    int mtp_q2_lm  = 0;
    bool fork_draft = false;
    int mtp_screen = 1, fast_vocab = 0;
    int mtp_pos_off = 0;
    float mtp_margin = 1.4f;
    int mtp_vocab = -1;
    int moe_budget = 0;
    int moe_topk   = 8;
    float moe_topp = 1.0f;
    float fsd_gap  = 0.0f;
    float fsd_crit = 1.8f;

    q4_gen_params_t gp = {
        .temperature    = 0.6f,
        .top_p          = 0.95f,
        .top_k          = 20,
        .max_new_tokens = 128,
        .max_ctx        = 4096,
        .seed           = 42
    };

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) { model_dir = argv[++i]; model_explicit = 1; }
        else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) metal_src = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) gp.max_new_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) gp.temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) gp.top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) gp.top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) { gp.max_ctx = atoi(argv[++i]); ctx_explicit = 1; }
        else if (strcmp(argv[i], "--raw") == 0) raw_mode = 1;
        else if (strcmp(argv[i], "--think") == 0) no_think = 0;
        else if (strcmp(argv[i], "--no-think") == 0) no_think = 1;
        else if (strcmp(argv[i], "--bench") == 0) bench_mode = 1;
        else if (strcmp(argv[i], "--expert-cache") == 0) {
            char *end = nullptr;
            long slots = ++i < argc ? strtol(argv[i], &end, 10) : 0;
            if (slots < 8 || slots > Q4_NUM_EXPERTS || *end) {
                fprintf(stderr, "--expert-cache expects 8 to 256 slots per layer\n");
                return 1;
            }
            cache_slots = (int)slots;
            cache_explicit = 1;
        }
        else if (strcmp(argv[i], "--bench-routes") == 0) bench_routes = 1;
        else if (strcmp(argv[i], "--bench-ids") == 0) bench_ids = 1;
        else if (strcmp(argv[i], "--bench-suite") == 0) bench_suite = 1;
        else if (strcmp(argv[i], "--eval-quality") == 0) eval_quality = 1;
        else if (strcmp(argv[i], "--profile") == 0) profile_mode = 1;
        else if (strcmp(argv[i], "--profile-spec") == 0) profile_spec = 1;
        else if (strcmp(argv[i], "--no-spec") == 0) spec_mode = -1;
        else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            spec_explicit = 1;
            if (strcmp(m, "off") == 0 || strcmp(m, "-1") == 0) spec_mode = -1;
            else if (strcmp(m, "ngram") == 0 || strcmp(m, "0") == 0) spec_mode = 0;
            else if (strcmp(m, "mtp") == 0 || strcmp(m, "1") == 0) spec_mode = 1;
            else if (strcmp(m, "copy") == 0 || strcmp(m, "3") == 0) spec_mode = 3;
            else spec_mode = 2;
        }
        else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) max_draft = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fork-draft") == 0) fork_draft = true;
        else if (strcmp(argv[i], "--fast-vocab") == 0) fast_vocab = 1;
        else if (strcmp(argv[i], "--moe-budget") == 0 && i + 1 < argc) moe_budget = atoi(argv[++i]);
        else if (strcmp(argv[i], "--moe-topk") == 0 && i + 1 < argc) moe_topk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--moe-topp") == 0 && i + 1 < argc) moe_topp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--fsd-gap") == 0 && i + 1 < argc) { fsd_gap = (float)atof(argv[++i]); fsd_explicit = 1; }
        else if (strcmp(argv[i], "--fsd-crit") == 0 && i + 1 < argc) fsd_crit = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--mtp-dense") == 0) mtp_screen = 0;
        else if (strcmp(argv[i], "--mtp-q2") == 0) mtp_q2_lm = 1;
        else if (strcmp(argv[i], "--mtp-pos-off") == 0 && i + 1 < argc) mtp_pos_off = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp-margin") == 0 && i + 1 < argc) { mtp_margin = (float)atof(argv[++i]); margin_explicit = 1; }
        else if (strcmp(argv[i], "--mtp-vocab") == 0 && i + 1 < argc) mtp_vocab = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0) serve_mode = 1;
        else if (strcmp(argv[i], "--resident") == 0) resident_flag = 1;
        else if (strcmp(argv[i], "--lossless") == 0) lossless_flag = 1;
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--web") == 0 && i + 1 < argc) web_html = argv[++i];
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]); return 0;
        }
    }

    // In --serve mode (OpenCode / coding agents / Chat UI), protect 16 GB Macs from
    // Metal GPU memory pressure / WindowServer freezes while keeping Fast+Smart speed:
    //   - On <= 20 GB RAM Macs: auto-enable --expert-cache 128 (~6.4 GB GPU instead of 10.9 GB!)
    //     so macOS + OpenCode Desktop + Chrome + Docker have ~9.5 GB headroom.
    //   - Default ctx=8192 (pass --ctx 16384 or --resident if you have 24+ GB RAM).
    //   - MTP-Only Criticality-Gated FSD (1.80 / 1.65, auto-disabled inside <tool_call>!).
    if (serve_mode) {
        if (!model_explicit && access("models_uncensored/qwen4_core.m5bin", R_OK) == 0) {
            model_dir = "models_uncensored";
            fprintf(stderr, "[server] Auto-selected default uncensored model directory: %s\n", model_dir);
        }
        uint64_t mem_bytes = 0;
        size_t mem_len = sizeof(mem_bytes);
        sysctlbyname("hw.memsize", &mem_bytes, &mem_len, NULL, 0);
        double ram_gb = (double)mem_bytes / (1024.0 * 1024.0 * 1024.0);
        if (!cache_explicit && !resident_flag && ram_gb > 0.0 && ram_gb <= 20.5) {
            cache_slots = 160; // ~7.8 GB Metal GPU (fast prefill/decode + leaves ~8.2 GB free on 16 GB M5 Air!)
            fprintf(stderr, "[server] 16GB RAM guard: auto-enabled --expert-cache %d (~7.8 GB GPU). Pass --resident to override.\n",
                    cache_slots);
        }
        if (!ctx_explicit) gp.max_ctx = 32768; // Only +495 MB KV cache (30 GDN layers are O(1)!), plenty for OpenCode Desktop
        if (!lossless_flag) {
            if (!spec_explicit)   spec_mode = 2; // hybrid (avoids +320 MB copy arena on 16 GB Macs)
            if (!fast_vocab)      fast_vocab = 1;
            if (!fsd_explicit)  { fsd_gap = 1.80f; fsd_crit = 1.65f; }
            if (!margin_explicit) mtp_margin = 0.50f;
            fprintf(stderr, "[server] Agentic Fast+Smart mode enabled (ctx=%d, expert_cache=%d, fast_vocab=1, fsd=%.2f/%.2f, strict inside <tool_call>). Pass --lossless to disable.\n",
                    gp.max_ctx, cache_slots, fsd_gap, fsd_crit);
        }
    }

    char vocab_path[1024];
    snprintf(vocab_path, sizeof(vocab_path), "%s/qwen4_vocab.bin", model_dir);
    q4_tokenizer_t tok;
    if (q4_tokenizer_load(&tok, vocab_path) != 0) return 1;

    if (cache_slots && (profile_mode || profile_spec)) {
        fprintf(stderr, "Use --bench with --expert-cache. Stage profiling requires resident experts.\n");
        q4_tokenizer_free(&tok);
        return 1;
    }
    q4_engine_t *eng = cache_slots ? q4_engine_create_cached(model_dir, metal_src, gp.max_ctx, cache_slots)
                                   : q4_engine_create(model_dir, metal_src, gp.max_ctx);
    if (!eng) return 1;
    q4_engine_set_mtp_config(eng, mtp_pos_off, mtp_q2_lm, mtp_margin);
    q4_engine_set_mtp_screen(eng, mtp_screen);
    if (fork_draft) q4_engine_enable_fork_draft(eng);
    if (fast_vocab) {
        fprintf(stderr, "[engine] Experimental reduced vocabulary for greedy verification. Output can change.\n");
        q4_engine_enable_fast_vocab(eng);
    }
    if (mtp_vocab >= 0) q4_engine_set_mtp_vocab(eng, (uint32_t)mtp_vocab);
    if (moe_budget > 0 || moe_topk < 8 || moe_topp < 1.0f) {
        q4_engine_set_moe_budget(eng, moe_budget, moe_topk, moe_topp);
    }
    if (fsd_gap > 0.0f) {
        q4_engine_set_fsd_gap(eng, fsd_gap);
        q4_engine_set_fsd_crit(eng, fsd_crit);
    }

    if (spec_mode == 3) {
        q4_engine_enable_copy(eng);
        fprintf(stderr, "[engine] Extended prompt copy enabled (hybrid, up to %d inputs)\n", Q4_SPEC_MAX_B);
        spec_mode = 2;
    }

    if (profile_spec) {
        q4_engine_profile_spec(eng);
        q4_engine_destroy(eng);
        q4_tokenizer_free(&tok);
        return 0;
    }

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

    if (eval_quality) {
        struct QCase { const char *name; const char *prompt; int n_tok; };
        const QCase qcases[5] = {
            { "1. Open-Ended Tech (--bench)",
              "Write a clear, concise technical explanation of how modern Apple Silicon unified memory, "
              "hardware matrix neural accelerators, sparse Mixture-of-Experts routing, linear recurrent "
              "attention layers such as Gated DeltaNet, and NVMe-streamed n-gram embedding tables work "
              "together to enable large 35-billion-parameter language models to run interactively inside "
              "a 16 GB laptop without spilling weights into system swap or exceeding the memory bandwidth "
              "budget of mobile chips. Cover memory bandwidth bottlenecks during autoregressive token "
              "generation versus compute-bound prompt processing during batched prefill, and explain why "
              "keeping intermediate activations inside on-chip SRAM avoids redundant global memory traffic.", 96 },
            { "2. Math Reasoning (17*24+83=491)",
              "Compute 17 * 24 + 83 step by step, then state the final integer answer clearly.", 240 },
            { "3. C Code Generation (Quicksort)",
              "Write a clean C implementation of quicksort with Lomuto partition and a short main function.", 160 },
            { "4. Code Refactoring (Grounded)",
              "Refactor this C function to add null-pointer checks and rename variables to snake_case, keeping the exact same algorithm and comments:\n\n"
              "/* Compute dot product of two float arrays */\n"
              "float dotProd(const float *arrA, const float *arrB, int numElems) {\n"
              "    float totalSum = 0.0f;\n"
              "    for (int idx = 0; idx < numElems; ++idx) {\n"
              "        totalSum += arrA[idx] * arrB[idx];\n"
              "    }\n"
              "    return totalSum;\n"
              "}\n\n"
              "/* Normalize vector in place */\n"
              "void normVec(float *arrA, int numElems) {\n"
              "    float magSq = dotProd(arrA, arrA, numElems);\n"
              "    if (magSq <= 0.0f) return;\n"
              "    float invMag = 1.0f / sqrtf(magSq);\n"
              "    for (int idx = 0; idx < numElems; ++idx) {\n"
              "        arrA[idx] *= invMag;\n"
              "    }\n"
              "}\n\nOutput only the refactored C code.", 160 },
            { "5. Verbatim JSON Edit (Grounded)",
              "Repeat the following JSON configuration verbatim, changing only \"port\": 8080 to \"port\": 9090 and \"debug\": false to \"debug\": true:\n\n"
              "{\n"
              "  \"engine\": \"qwen4-m5-bare-metal\",\n"
              "  \"device\": \"Apple M5 (16 GB Unified Memory)\",\n"
              "  \"port\": 8080,\n"
              "  \"debug\": false,\n"
              "  \"architecture\": {\n"
              "    \"layers\": 40,\n"
              "    \"gdn_layers\": 30,\n"
              "    \"qsa_layers\": 10,\n"
              "    \"experts_total\": 256,\n"
              "    \"experts_active\": 8,\n"
              "    \"engram_nvme_gb\": 11.52,\n"
              "    \"engram_ram_mb\": 0\n"
              "  },\n"
              "  \"speculative\": {\n"
              "    \"mode\": \"hybrid\",\n"
              "    \"mtp_layer\": \"blk.40\",\n"
              "    \"lossless\": true\n"
              "  }\n"
              "}\n\nOutput only the JSON.", 210 }
        };

        int32_t *btoks = (int32_t *)malloc(sizeof(int32_t) * (size_t)gp.max_ctx);
        int32_t *bench_gen = (int32_t *)malloc(sizeof(int32_t) * 256);
        int bench_np = 0, bench_ng = 0;
        q4_engine_warmup_pages(eng);
        char wfmt[8192];
        snprintf(wfmt, sizeof(wfmt), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", qcases[0].prompt);
        int wnp = q4_tokenizer_encode(&tok, wfmt, btoks, gp.max_ctx - 1);
        q4_engine_prefill(eng, btoks, wnp, 0, -1, -1);
        q4_engine_reset(eng);

        gp.temperature = 0.0f;
        gp.top_k = 1;
        printf("\n=== QUALITY + SPEED EVAL (spec=%d K=%d margin=%.2f fast_vocab=%d moe_budget=%d topk=%d topp=%.2f fsd_gap=%.2f fsd_crit=%.2f) ===\n",
               spec_mode, max_draft, mtp_margin, fast_vocab, moe_budget, moe_topk, moe_topp, fsd_gap, fsd_crit);

        int passed_checks = 0;
        double sum_wtps = 0.0;
        for (int ci = 0; ci < 5; ++ci) {
            q4_engine_reset(eng);
            snprintf(wfmt, sizeof(wfmt), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", qcases[ci].prompt);
            int np = q4_tokenizer_encode(&tok, wfmt, btoks, gp.max_ctx - 1);
            const float *lg = q4_engine_prefill(eng, btoks, np, 0, -1, -1);
            uint64_t rng = gp.seed;
            int pos = np, ng = 0;
            q4_spec_stats_t sstats;
            memset(&sstats, 0, sizeof(sstats));
            char out_text[16384];
            size_t out_len = 0;
            out_text[0] = '\0';
            char piece[512];

            double td0 = now_ms();
            int32_t first_tok = (gp.temperature <= 1e-5f || gp.top_k == 1)
                ? q4_engine_greedy_token(eng) : q4_sample_token(lg, &gp, &rng);
            btoks[pos] = first_tok;
            ng++;
            if (first_tok != (int32_t)tok.eos_id && first_tok != tok.id_im_end && first_tok != tok.id_endoftext) {
                int l1 = q4_tokenizer_decode_token(&tok, first_tok, piece, sizeof(piece));
                if (l1 > 0 && out_len + (size_t)l1 < sizeof(out_text) - 1) { memcpy(out_text + out_len, piece, (size_t)l1); out_len += (size_t)l1; out_text[out_len] = '\0'; }
                while (ng < qcases[ci].n_tok && pos + 1 < gp.max_ctx) {
                    if (spec_mode >= 0) {
                        int rem = qcases[ci].n_tok - ng;
                        int kd = (max_draft < rem) ? max_draft : rem;
                        int32_t emitted[Q4_SPEC_MAX_B];
                        int n_emit = q4_engine_spec_step_limited(eng, btoks, pos, &gp, &rng, kd, spec_mode, rem, emitted, &sstats);
                        pos += n_emit;
                        int hit_eos = 0;
                        for (int j = 0; j < n_emit && ng < qcases[ci].n_tok; ++j) {
                            int32_t nt = emitted[j];
                            btoks[pos - n_emit + 1 + j] = nt;
                            ng++;
                            if (nt == (int32_t)tok.eos_id || nt == tok.id_im_end || nt == tok.id_endoftext) { hit_eos = 1; break; }
                            int l2 = q4_tokenizer_decode_token(&tok, nt, piece, sizeof(piece));
                            if (l2 > 0 && out_len + (size_t)l2 < sizeof(out_text) - 1) { memcpy(out_text + out_len, piece, (size_t)l2); out_len += (size_t)l2; out_text[out_len] = '\0'; }
                        }
                        if (hit_eos) break;
                    } else {
                        lg = q4_engine_forward_token(eng, btoks[pos], btoks[pos - 1], (pos >= 2) ? btoks[pos - 2] : -1, pos, 1);
                        pos++;
                        int32_t nxt = (gp.temperature <= 1e-5f || gp.top_k == 1)
                            ? q4_engine_greedy_token(eng) : q4_sample_token(lg, &gp, &rng);
                        btoks[pos] = nxt;
                        ng++;
                        if (nxt == (int32_t)tok.eos_id || nxt == tok.id_im_end || nxt == tok.id_endoftext) break;
                        int l2 = q4_tokenizer_decode_token(&tok, nxt, piece, sizeof(piece));
                        if (l2 > 0 && out_len + (size_t)l2 < sizeof(out_text) - 1) { memcpy(out_text + out_len, piece, (size_t)l2); out_len += (size_t)l2; out_text[out_len] = '\0'; }
                    }
                }
            }
            double dc_ms = now_ms() - td0;
            double wtps = (ng > 1) ? ((double)(ng - 1) / (dc_ms * 1e-3)) : 0.0;
            sum_wtps += wtps;

            const char *verdict = "INFO";
            if (ci == 0) {
                bench_np = np; bench_ng = ng;
                for (int j = 0; j < ng && j < 256; ++j) bench_gen[j] = btoks[np + j];
            } else if (ci == 1) {
                bool ok = strstr(out_text, "491") != NULL;
                if (ok) passed_checks++;
                verdict = ok ? "PASS" : "FAIL";
            } else if (ci == 2) {
                bool ok = strstr(out_text, "partition") != NULL &&
                          (strstr(out_text, "quicksort") != NULL || strstr(out_text, "quickSort") != NULL) &&
                          strstr(out_text, "#include") != NULL;
                if (ok) passed_checks++;
                verdict = ok ? "PASS" : "FAIL";
            } else if (ci == 3) {
                bool ok = strstr(out_text, "dot_prod") != NULL &&
                          strstr(out_text, "norm_vec") != NULL &&
                          strstr(out_text, "NULL") != NULL;
                if (ok) passed_checks++;
                verdict = ok ? "PASS" : "FAIL";
            } else if (ci == 4) {
                bool ok = strstr(out_text, "\"port\": 9090") != NULL &&
                          strstr(out_text, "\"debug\": true") != NULL &&
                          strstr(out_text, "\"engram_nvme_gb\": 11.52") != NULL &&
                          strstr(out_text, "\"lossless\": true") != NULL;
                if (ok) passed_checks++;
                verdict = ok ? "PASS" : "FAIL";
            }

            printf("  [%4s] %-34s | Write: %6.2f tok/s (%3d tok in %6.1f ms)",
                   verdict, qcases[ci].name, wtps, ng - 1, dc_ms);
            if (spec_mode >= 0 && sstats.n_steps > 0) {
                printf(" | %.2f tok/step (acc=%.0f%% d=%.0f v=%.0f)",
                       (double)sstats.n_emitted / (double)sstats.n_steps,
                       sstats.n_proposed > 0 ? 100.0 * sstats.n_accepted / sstats.n_proposed : 0.0,
                       sstats.draft_ms, sstats.verify_ms);
            }
            printf("\n");
        }

        // Exact full-top-8 baseline NLL/PPL evaluation of the generated --bench text!
        q4_engine_set_moe_budget(eng, 0, 8, 1.0f);
        q4_engine_set_fsd_gap(eng, 0.0f);
        q4_engine_reset(eng);
        snprintf(wfmt, sizeof(wfmt), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", qcases[0].prompt);
        bench_np = q4_tokenizer_encode(&tok, wfmt, btoks, gp.max_ctx - 1);
        const float *lg = q4_engine_prefill(eng, btoks, bench_np, 0, -1, -1);
        double nll_sum = 0.0;
        int exact_top1 = 0, scored = 0;
        for (int j = 0; j < bench_ng; ++j) {
            int32_t gt = bench_gen[j];
            if (gt < 0 || gt >= Q4_VOCAB_SIZE) break;
            float mx = lg[0]; int32_t argm = 0;
            for (int v = 1; v < Q4_VOCAB_SIZE; ++v) if (lg[v] > mx) { mx = lg[v]; argm = v; }
            double lse = 0.0;
            for (int v = 0; v < Q4_VOCAB_SIZE; ++v) lse += exp((double)(lg[v] - mx));
            double logp = (double)(lg[gt] - mx) - log(lse);
            nll_sum -= logp;
            if (argm == gt) exact_top1++;
            scored++;
            if (j + 1 < bench_ng) {
                btoks[bench_np + j] = gt;
                int p = bench_np + j;
                lg = q4_engine_forward_token(eng, gt, btoks[p - 1], (p >= 2) ? btoks[p - 2] : -1, p, 1);
            }
        }
        double avg_nll = scored > 0 ? (nll_sum / (double)scored) : 0.0;
        printf("  ----------------------------------------------------------------------------\n");
        printf("  SUMMARY: Functional %d/4 PASS | Exact-Target PPL=%.3f (NLL=%.3f, Top1=%.1f%%) | Avg Write=%.2f tok/s\n",
               passed_checks, exp(avg_nll), avg_nll, scored > 0 ? 100.0 * exact_top1 / scored : 0.0, sum_wtps / 5.0);

        free(bench_gen);
        free(btoks);
        q4_engine_destroy(eng);
        q4_tokenizer_free(&tok);
        return 0;
    }

    if (bench_suite) {
        struct SuiteCase { const char *name; const char *prompt; int n_tok; };
        const SuiteCase cases[5] = {
            { "1. Open-Ended Tech (--bench)",
              "Write a clear, concise technical explanation of how modern Apple Silicon unified memory, "
              "hardware matrix neural accelerators, sparse Mixture-of-Experts routing, linear recurrent "
              "attention layers such as Gated DeltaNet, and NVMe-streamed n-gram embedding tables work "
              "together to enable large 35-billion-parameter language models to run interactively inside "
              "a 16 GB laptop without spilling weights into system swap or exceeding the memory bandwidth "
              "budget of mobile chips. Cover memory bandwidth bottlenecks during autoregressive token "
              "generation versus compute-bound prompt processing during batched prefill, and explain why "
              "keeping intermediate activations inside on-chip SRAM avoids redundant global memory traffic.", 96 },
            { "2. Technical Prose (TCP)",
              "Explain the TCP 3-way handshake concisely.", 128 },
            { "3. C Code Generation (Quicksort)",
              "Write a clean C implementation of quicksort with Lomuto partition and a short main function.", 160 },
            { "4. Code Refactoring (Grounded)",
              "Refactor this C function to add null-pointer checks and rename variables to snake_case, keeping the exact same algorithm and comments:\n\n"
              "/* Compute dot product of two float arrays */\n"
              "float dotProd(const float *arrA, const float *arrB, int numElems) {\n"
              "    float totalSum = 0.0f;\n"
              "    for (int idx = 0; idx < numElems; ++idx) {\n"
              "        totalSum += arrA[idx] * arrB[idx];\n"
              "    }\n"
              "    return totalSum;\n"
              "}\n\n"
              "/* Normalize vector in place */\n"
              "void normVec(float *arrA, int numElems) {\n"
              "    float magSq = dotProd(arrA, arrA, numElems);\n"
              "    if (magSq <= 0.0f) return;\n"
              "    float invMag = 1.0f / sqrtf(magSq);\n"
              "    for (int idx = 0; idx < numElems; ++idx) {\n"
              "        arrA[idx] *= invMag;\n"
              "    }\n"
              "}\n\nOutput only the refactored C code.", 160 },
            { "5. Exact Verbatim Extraction (Grounded)",
              "Repeat the following JSON configuration verbatim, changing only \"port\": 8080 to \"port\": 9090 and \"debug\": false to \"debug\": true:\n\n"
              "{\n"
              "  \"engine\": \"qwen4-m5-bare-metal\",\n"
              "  \"device\": \"Apple M5 (16 GB Unified Memory)\",\n"
              "  \"port\": 8080,\n"
              "  \"debug\": false,\n"
              "  \"architecture\": {\n"
              "    \"layers\": 40,\n"
              "    \"gdn_layers\": 30,\n"
              "    \"qsa_layers\": 10,\n"
              "    \"experts_total\": 256,\n"
              "    \"experts_active\": 8,\n"
              "    \"engram_nvme_gb\": 11.52,\n"
              "    \"engram_ram_mb\": 0\n"
              "  },\n"
              "  \"speculative\": {\n"
              "    \"mode\": \"hybrid\",\n"
              "    \"mtp_layer\": \"blk.40\",\n"
              "    \"lossless\": true\n"
              "  }\n"
              "}\n\nOutput only the JSON.", 210 }
        };

        int32_t *btoks = (int32_t *)malloc(sizeof(int32_t) * (size_t)gp.max_ctx);
        q4_engine_warmup_pages(eng);
        // Warmup prefill + 1 verify so all weight pages are resident
        char wfmt[8192];
        snprintf(wfmt, sizeof(wfmt), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", cases[0].prompt);
        int wnp = q4_tokenizer_encode(&tok, wfmt, btoks, gp.max_ctx - 1);
        q4_engine_prefill(eng, btoks, wnp, 0, -1, -1);
        q4_engine_reset(eng);

        printf("\n=== WARM MULTI-WORKLOAD WRITING BENCHMARK (spec=%d K=%d margin=%.2f temp=%.1f) ===\n",
               spec_mode, max_draft, mtp_margin, gp.temperature);
        for (int ci = 0; ci < 5; ++ci) {
            q4_engine_reset(eng);
            snprintf(wfmt, sizeof(wfmt), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", cases[ci].prompt);
            int np = q4_tokenizer_encode(&tok, wfmt, btoks, gp.max_ctx - 1);
            double t0 = now_ms();
            const float *lg = q4_engine_prefill(eng, btoks, np, 0, -1, -1);
            double pf_ms = now_ms() - t0;

            uint64_t rng = gp.seed;
            int pos = np, ng = 0;
            q4_spec_stats_t sstats;
            memset(&sstats, 0, sizeof(sstats));
            sstats.count_routes = bench_routes;
            double td0 = now_ms();
            int32_t first_tok = (gp.temperature <= 1e-5f || gp.top_k == 1)
                ? q4_engine_greedy_token(eng) : q4_sample_token(lg, &gp, &rng);
            btoks[pos] = first_tok;
            ng++;
            if (first_tok != (int32_t)tok.eos_id && first_tok != tok.id_im_end && first_tok != tok.id_endoftext) {
                while (ng < cases[ci].n_tok && pos + 1 < gp.max_ctx) {
                    if (spec_mode >= 0) {
                        int rem = cases[ci].n_tok - ng;
                        int kd = (max_draft < rem) ? max_draft : rem;
                        int32_t emitted[Q4_SPEC_MAX_B];
                        int n_emit = q4_engine_spec_step_limited(eng, btoks, pos, &gp, &rng, kd, spec_mode, rem, emitted, &sstats);
                        pos += n_emit;
                        int hit_eos = 0;
                        for (int j = 0; j < n_emit && ng < cases[ci].n_tok; ++j) {
                            int32_t nt = emitted[j];
                            btoks[pos - n_emit + 1 + j] = nt;
                            ng++;
                            if (nt == (int32_t)tok.eos_id || nt == tok.id_im_end || nt == tok.id_endoftext) { hit_eos = 1; break; }
                        }
                        if (hit_eos) break;
                    } else {
                        lg = q4_engine_forward_token(eng, btoks[pos], btoks[pos - 1], (pos >= 2) ? btoks[pos - 2] : -1, pos, 1);
                        pos++;
                        int32_t nxt = (gp.temperature <= 1e-5f || gp.top_k == 1)
                            ? q4_engine_greedy_token(eng) : q4_sample_token(lg, &gp, &rng);
                        btoks[pos] = nxt;
                        ng++;
                        if (nxt == (int32_t)tok.eos_id || nxt == tok.id_im_end || nxt == tok.id_endoftext) break;
                    }
                }
            }
            double dc_ms = now_ms() - td0;
            double wtps = (ng > 1) ? ((double)(ng - 1) / (dc_ms * 1e-3)) : 0.0;
            printf("  %-40s | Read: %5.1f tok/s | Write: %6.2f tok/s (%3d tok in %6.1f ms)",
                   cases[ci].name, (double)np / (pf_ms * 1e-3), wtps, ng - 1, dc_ms);
            if (spec_mode >= 0 && sstats.n_steps > 0) {
                printf(" | %.2f tok/step (acc=%.0f%% ng=%d mtp=%d d=%.0f v=%.0f c=%.0f)",
                       (double)sstats.n_emitted / (double)sstats.n_steps,
                       sstats.n_proposed > 0 ? 100.0 * sstats.n_accepted / sstats.n_proposed : 0.0,
                       sstats.n_ngram_steps, sstats.n_mtp_drafts,
                       sstats.draft_ms, sstats.verify_ms, sstats.commit_ms);
            }
            if (bench_ids) {
                printf("\n[ids %d]", ci + 1);
                for (int j = 0; j < ng; ++j) printf(" %d", btoks[np + j]);
            }
            printf("\n");
            print_routes(sstats);
        }
        double rss_gb = 0, gpu_gb = 0;
        q4_engine_memory_stats(eng, &rss_gb, &gpu_gb);
        printf("  Memory: RSS %.2f GB | Metal GPU %.2f GB\n", rss_gb, gpu_gb);
        free(btoks);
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
        q4_spec_stats_t sstats;
        memset(&sstats, 0, sizeof(sstats));
        sstats.count_routes = bench_routes;
        uint64_t misses0, requests0;
        double io0;
        q4_engine_cache_stats(eng, &misses0, &requests0, &io0);
        double td0 = now_ms();

        // First token comes directly from prefill logits
        int32_t first_tok = (gp.temperature <= 1e-5f || gp.top_k == 1)
            ? q4_engine_greedy_token(eng)
            : q4_sample_token(lg, &gp, &rng);
        btoks[pos] = first_tok;
        ng++;
        if (first_tok != (int32_t)tok.eos_id && first_tok != tok.id_im_end && first_tok != tok.id_endoftext) {
            int len = q4_tokenizer_decode_token(&tok, first_tok, piece, sizeof(piece));
            if (len > 0) { fwrite(piece, 1, (size_t)len, stdout); fflush(stdout); }

            while (ng < gp.max_new_tokens && pos + 1 < gp.max_ctx) {
                if (spec_mode >= 0) {
                    int rem = gp.max_new_tokens - ng;
                    int kd = (max_draft < rem) ? max_draft : rem;
                    int32_t emitted[Q4_SPEC_MAX_B];
                    int n_emit = q4_engine_spec_step_limited(eng, btoks, pos, &gp, &rng, kd, spec_mode, rem, emitted, &sstats);
                    pos += n_emit;
                    int hit_eos = 0;
                    for (int j = 0; j < n_emit && ng < gp.max_new_tokens; ++j) {
                        int32_t nt = emitted[j];
                        btoks[pos - n_emit + 1 + j] = nt;
                        ng++;
                        if (nt == (int32_t)tok.eos_id || nt == tok.id_im_end || nt == tok.id_endoftext) {
                            hit_eos = 1; break;
                        }
                        int l2 = q4_tokenizer_decode_token(&tok, nt, piece, sizeof(piece));
                        if (l2 > 0) { fwrite(piece, 1, (size_t)l2, stdout); fflush(stdout); }
                    }
                    if (hit_eos) break;
                } else {
                    lg = q4_engine_forward_token(eng, btoks[pos], btoks[pos - 1], (pos >= 2) ? btoks[pos - 2] : -1, pos, 1);
                    pos++;
                    int32_t nxt = (gp.temperature <= 1e-5f || gp.top_k == 1)
                        ? q4_engine_greedy_token(eng)
                        : q4_sample_token(lg, &gp, &rng);
                    btoks[pos] = nxt;
                    ng++;
                    if (nxt == (int32_t)tok.eos_id || nxt == tok.id_im_end || nxt == tok.id_endoftext) break;
                    int l2 = q4_tokenizer_decode_token(&tok, nxt, piece, sizeof(piece));
                    if (l2 > 0) { fwrite(piece, 1, (size_t)l2, stdout); fflush(stdout); }
                }
            }
        }
        double dc_ms = now_ms() - td0;
        double rss_gb = 0, gpu_gb = 0, eng_ms = 0; uint64_t eng_reads = 0;
        q4_engine_memory_stats(eng, &rss_gb, &gpu_gb);
        q4_engine_engram_stats(eng, &eng_reads, &eng_ms);
        printf("\n------------------------------------------------------------------------\n");
        if (bench_ids) {
            printf("[ids 1]");
            for (int j = 0; j < ng; ++j) printf(" %d", btoks[np+j]);
            printf("\n");
        }
        printf("[bench] Reading (Prefill): %d tok in %.1f ms (%.1f tok/s)\n", np, pf_ms, (double)np / (pf_ms * 1e-3));
        if (ng > 1) {
            printf("[bench] Writing (Decode):  %d tok in %.1f ms (%.2f tok/s)\n", ng - 1, dc_ms, (double)(ng - 1) / (dc_ms * 1e-3));
        }
        if (spec_mode >= 0 && sstats.n_steps > 0) {
            printf("[spec]  mode=%d K=%d | steps=%d proposed=%d accepted=%d (%.1f%%) | %.2f tok/step | draft=%.1fms verify=%.1fms commit=%.1fms (ngram=%d mtp=%d)\n",
                   spec_mode, max_draft, sstats.n_steps, sstats.n_proposed, sstats.n_accepted,
                   sstats.n_proposed > 0 ? 100.0 * (double)sstats.n_accepted / (double)sstats.n_proposed : 0.0,
                   (double)sstats.n_emitted / (double)sstats.n_steps,
                   sstats.draft_ms, sstats.verify_ms, sstats.commit_ms,
                   sstats.n_ngram_steps, sstats.n_mtp_drafts);
        }
        print_routes(sstats);
        if (cache_slots) {
            uint64_t misses, requests;
            double io;
            q4_engine_cache_stats(eng, &misses, &requests, &io);
            printf("[cache] %d slots per layer, %llu misses in %llu requests, %.1f ms reading experts during decode\n",
                   cache_slots, misses-misses0, requests-requests0, io-io0);
        }
        printf("[bench] Engram: %llu NVMe reads in %.1f ms (streamed table)\n", (unsigned long long)eng_reads, eng_ms);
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

    // 2. Autoregressive / Lossless Speculative decode
    uint64_t rng = gp.seed;
    int pos = n_prompt;
    int n_gen = 0;
    q4_spec_stats_t sstats;
    memset(&sstats, 0, sizeof(sstats));
    double t_dec0 = now_ms();
    char piece[512];

    int32_t first_id = (gp.temperature <= 1e-5f || gp.top_k == 1)
        ? q4_engine_greedy_token(eng)
        : q4_sample_token(logits, &gp, &rng);
    tokens[pos] = first_id;
    n_gen++;
    if (first_id != (int32_t)tok.eos_id && first_id != tok.id_im_end && first_id != tok.id_endoftext) {
        int len = q4_tokenizer_decode_token(&tok, first_id, piece, sizeof(piece));
        if (len > 0) { fwrite(piece, 1, (size_t)len, stdout); fflush(stdout); }

        while (n_gen < gp.max_new_tokens && pos + 1 < gp.max_ctx) {
            if (spec_mode >= 0) {
                int rem = gp.max_new_tokens - n_gen;
                int kd = (max_draft < rem) ? max_draft : rem;
                int32_t emitted[Q4_SPEC_MAX_B];
                int n_emit = q4_engine_spec_step_limited(eng, tokens, pos, &gp, &rng, kd, spec_mode, rem, emitted, &sstats);
                pos += n_emit;
                int hit_eos = 0;
                for (int j = 0; j < n_emit && n_gen < gp.max_new_tokens; ++j) {
                    int32_t nt = emitted[j];
                    tokens[pos - n_emit + 1 + j] = nt;
                    n_gen++;
                    if (nt == (int32_t)tok.eos_id || nt == tok.id_im_end || nt == tok.id_endoftext) {
                        hit_eos = 1; break;
                    }
                    int l2 = q4_tokenizer_decode_token(&tok, nt, piece, sizeof(piece));
                    if (l2 > 0) { fwrite(piece, 1, (size_t)l2, stdout); fflush(stdout); }
                }
                if (hit_eos) break;
            } else {
                int32_t p1 = tokens[pos - 1];
                int32_t p2 = (pos >= 2) ? tokens[pos - 2] : -1;
                logits = q4_engine_forward_token(eng, tokens[pos], p1, p2, pos, 1);
                pos++;
                int32_t next_id = (gp.temperature <= 1e-5f || gp.top_k == 1)
                    ? q4_engine_greedy_token(eng)
                    : q4_sample_token(logits, &gp, &rng);
                tokens[pos] = next_id;
                n_gen++;
                if (next_id == (int32_t)tok.eos_id || next_id == tok.id_im_end || next_id == tok.id_endoftext) break;
                int l2 = q4_tokenizer_decode_token(&tok, next_id, piece, sizeof(piece));
                if (l2 > 0) { fwrite(piece, 1, (size_t)l2, stdout); fflush(stdout); }
            }
        }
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
    if (spec_mode >= 0 && sstats.n_steps > 0) {
        printf("[spec] mode=%d K=%d | steps=%d proposed=%d accepted=%d (%.1f%%) | %.2f tok/step | draft=%.1fms verify=%.1fms commit=%.1fms\n",
               spec_mode, max_draft, sstats.n_steps, sstats.n_proposed, sstats.n_accepted,
               sstats.n_proposed > 0 ? 100.0 * (double)sstats.n_accepted / (double)sstats.n_proposed : 0.0,
               (double)sstats.n_emitted / (double)sstats.n_steps,
               sstats.draft_ms, sstats.verify_ms, sstats.commit_ms);
    }
    printf("[perf] Engram:  %llu NVMe reads in %.1f ms (%.2f ms/tok overlapped, streamed table)\n",
           (unsigned long long)engram_reads, engram_ms,
           engram_ms / (double)(n_prompt + n_gen));
    printf("[mem]  Process RSS: %.2f GB | Metal GPU Allocated: %.2f GB\n", rss_gb, gpu_gb);

    free(tokens);
    q4_engine_destroy(eng);
    q4_tokenizer_free(&tok);
    return 0;
}
