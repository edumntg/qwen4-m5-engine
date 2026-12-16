// Build as a standalone executable to reuse the private production encoders.
// The staged engine is never exposed to callers of the normal inference API.
#include "../src/engine.mm"
#include "../src/tokenizer.h"

static void check(bool ok, const char *what) {
    if (!ok) { fprintf(stderr, "%s\n", what); exit(1); }
}

static double submit(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc) {
    [enc endEncoding];
    double ms = gpu_ms(cb);
    check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription.UTF8String);
    return ms;
}

struct Pass {
    uint32_t rows;
    id<MTLBuffer> residual = nil, normalized = nil;
    double layers = 0, head = 0;
};

// Routers are converted to FP16 at engine creation. Small tensors include
// the next layer's normalization weights consumed by the current layer.
static bool staged(const m5_tensor_entry_t &w) {
    return w.nbytes >= 512 * 1024 && !strstr(w.name, ".ffn_gate_inp.weight");
}

static void stage_layer(q4_engine_t *e, int layer, id<MTLBuffer> arena) {
    auto header = (const m5_core_header_t *)e->core_mmap;
    auto entries = (const m5_tensor_entry_t *)(header + 1);
    size_t cursor = 0;
    for (uint32_t i = 0; i < header->n_tensors; ++i) {
        const auto &w = entries[i];
        int index = -1;
        if (!staged(w)) continue;
        sscanf(w.name, "blk.%d.", &index);
        if (index != layer) continue;
        check(cursor <= arena.length && w.nbytes <= arena.length - cursor &&
              w.offset <= e->core_size && w.nbytes <= e->core_size - w.offset, "Invalid tensor range");
        check(pread(e->core_fd, (uint8_t *)arena.contents + cursor, w.nbytes, w.offset) ==
              (ssize_t)w.nbytes, "Short weight read");
        TensorRef ref;
        ref.buf = arena;
        ref.offset = cursor;
        ref.dtype = w.dtype;
        memcpy(ref.dims, w.dims, sizeof(ref.dims));
        bind_tensor(e, w.name, ref);
        cursor = (cursor + w.nbytes + 255) & ~size_t(255);
    }
    check(cursor != 0, "Missing layer tensors");
}

// Exercise the same head as production with unsorted and duplicate prompt
// blocks. A shortened vocabulary may change the winner, but every included
// logit must be identical to the dense reference at its original ID.
static void check_short_head(q4_engine_t *e, uint32_t rows) {
    auto logits = (const float *)e->b_logits.contents;
    std::vector<float> full(logits, logits + rows * Q4_VOCAB_SIZE);
    const int32_t prompt[] = {210000, fast_prefix + 1, 210001, Q4_EOS_TOKEN_ID};
    include_prompt_blocks(e, prompt, 4);
    check(e->vocab_blocks.size() == 2 && can_shorten_vocab(e, prompt, 4), "Prompt blocks");
    const int32_t absent = fast_prefix + vocab_block_size;
    check(!can_shorten_vocab(e, &absent, 1), "Missing draft block");
    auto cb = [e->queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    encode_verify_head(e, enc, rows, true);
    submit(cb, enc);
    std::vector<int32_t> original;
    for (int id = 0; id < Q4_VOCAB_SIZE; ++id)
        if (id < fast_prefix || id >= control_start || id / 256 == 210000 / 256 ||
            id / 256 == fast_prefix / 256) original.push_back(id);
    for (uint32_t r = 0; r < rows; ++r) {
        for (size_t j = 0; j < original.size(); ++j)
            check(logits[r*original.size()+j] == full[r*Q4_VOCAB_SIZE+original[j]], "Packed logit mismatch");
    }
    auto ids = (int32_t *)e->b_argmax_out.contents;
    for (int id : {fast_prefix-1, fast_prefix+1, 210000, Q4_EOS_TOKEN_ID, Q4_PAD_TOKEN_ID, Q4_VOCAB_SIZE-1}) {
        ids[0] = std::lower_bound(original.begin(), original.end(), id) - original.begin();
        restore_vocab_ids(e, 1);
        check(ids[0] == id, "Packed ID mismatch");
    }
    for (int j = 0; j <= max_vocab_blocks; ++j) {
        int32_t id = fast_prefix + j*vocab_block_size;
        include_prompt_blocks(e, &id, 1);
    }
    check(!can_shorten_vocab(e, prompt, 4), "Expected full-vocabulary fallback");
    e->vocab_blocks.clear();
}

static void check_hc_tiles(q4_engine_t *e) {
    const auto &up = e->layers[0].hc_attn_up;
    check(up.dtype == M5_DTYPE_Q4_0, "Expected Q4 HC up weights");
    constexpr uint32_t stride = Q4_HC_LOWRANK + Q4_HC_COUNT;
    auto lo = (float *)e->b_hc_lo_inj.contents;
    auto xn = (__fp16 *)e->b_xn.contents;
    for (uint32_t i = 0; i < Q4_SPEC_FAST_B * stride; ++i) lo[i] = (int(i % 37) - 18) / 19.f;
    for (int i = 0; i < Q4_SPEC_FAST_B * Q4_HC_DIM; ++i) xn[i] = (i % 67 - 33) / 37.f;
    for (uint32_t rows = 6; rows <= Q4_SPEC_FAST_B; ++rows) {
        size_t bytes = rows * Q4_HIDDEN * sizeof(__fp16);
        std::vector<unsigned char> reference(bytes);
        auto cb = [e->queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        encode_hc_up_rows(e, enc, up, stride, 0, rows);
        submit(cb, enc);
        memcpy(reference.data(), e->b_f16_tmp.contents, bytes);
        memset(e->b_f16_tmp.contents, 0xff, bytes);
        cb = [e->queue commandBuffer];
        enc = [cb computeCommandEncoder];
        encode_hc_up_verify(e, enc, up, stride, rows);
        submit(cb, enc);
        check(!memcmp(reference.data(), e->b_f16_tmp.contents, bytes), "HC tile mismatch");
    }
    puts("Q4 HC up matched the full dispatch for B=6 through 12.");
}

static void profile(q4_engine_t *e, const int32_t *tokens, int n) {
    // The last eight tokens are a fixed continuation. Every pass starts from
    // the same recurrent state. The prefill pass advances it once per layer.
    const int prefix = n - 8;
    Pass passes[] = {{(uint32_t)prefix}, {2}, {3}, {4}, {6}, {8}};
    for (auto &p : passes) {
        p.residual = alloc_shared(e->dev, p.rows * Q4_HC_DIM * 4);
        p.normalized = alloc_shared(e->dev, p.rows * Q4_HC_DIM * 2);
        int off = &p == passes ? 0 : prefix;
        embed_lookup_batch(&e->engram, tokens + off, p.rows, (float *)e->b_emb.contents);
        auto cb = [e->queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:e->pso_hc_init_b];
        [enc setBuffer:e->b_emb offset:0 atIndex:0];
        [enc setBuffer:p.residual offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(Q4_HIDDEN / 256, p.rows, 1)
             threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        submit(cb, enc);
    }
    std::vector<float> ple(n * Q4_HIDDEN);
    engram_lookup_batch(&e->engram, tokens, n, -1, -1, ple.data());
    // Enough for the output head or a full MoE layer, whichever is larger.
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> arena = alloc_shared(e->dev, 288UL << 20);
    // Compare the same four-row suffix with and without a deferred prefix.
    // Save the layer inputs before the eight-row pass overwrites them.
    auto residual = alloc_shared(e->dev, 4 * Q4_HC_DIM * sizeof(float));
    auto normalized = alloc_shared(e->dev, 4 * Q4_HC_DIM * sizeof(uint16_t));
    std::vector<unsigned char> input(residual.length), norm_input(normalized.length);
    std::vector<unsigned char> expected(residual.length), state(32*128*128*sizeof(float));
    for (int il = 0; il < Q4_NUM_LAYERS; ++il) {
        @autoreleasepool {
            stage_layer(e, il, arena);
            if (il == 0) check_hc_tiles(e);
            if (q4_is_gdn_layer(il)) {
                memset(e->gdn_conv_states[il].contents, 0, e->gdn_conv_states[il].length);
                memset(e->gdn_ssm_states[il].contents, 0, e->gdn_ssm_states[il].length);
            }
            auto norm = il == 0 ? nullptr : il+1 < Q4_NUM_LAYERS ? &e->layers[il+1].hc_attn_norm : &e->output_hc_norm;
            for (auto &p : passes) {
                bool prefill = &p == passes;
                e->b_res_hc = p.residual;
                e->b_xn = p.normalized;
                bool split = !prefill && p.rows == 8 && q4_is_gdn_layer(il);
                if (split) {
                    memcpy(input.data(), (char *)p.residual.contents + residual.length, residual.length);
                    memcpy(norm_input.data(), (char *)p.normalized.contents + normalized.length, normalized.length);
                }
                if (il == Q4_PLE_LAYER_ID)
                    memcpy(e->b_ple_emb.contents, ple.data() + (prefill ? 0 : prefix * Q4_HIDDEN),
                           p.rows * Q4_HIDDEN * sizeof(float));
                auto cb = [e->queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                if (prefill) encode_layer_batch(e, enc, il, 0, p.rows, il > 1, norm);
                else encode_layer_verify_fast(e, enc, il, prefix, p.rows, il > 1, norm);
                p.layers += submit(cb, enc);
                if (!split) continue;

                // The last three accepted raw rows become the convolution history.
                auto conv = e->gdn_conv_states[il];
                memcpy(conv.contents, (char *)e->v_gdn_raw_qkv[il].contents + Q4_GDN_CONV_DIM*4, conv.length);
                e->b_res_hc = residual;
                e->b_xn = normalized;
                for (int skip : {4, 0}) {
                    memcpy(residual.contents, input.data(), residual.length);
                    memcpy(normalized.contents, norm_input.data(), normalized.length);
                    cb = [e->queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                    e->pending_delta = skip;
                    if (!skip) {
                        // Materialize just the prefix, still saved at rows 0..3.
                        encode_delta_verify(e, enc, il, 4);
                        std::swap(e->gdn_ssm_states[il], e->gdn_ssm_alt[il]);
                    }
                    encode_layer_verify_fast(e, enc, il, prefix+4, 4, il > 1, norm);
                    submit(cb, enc);
                    auto final_state = e->gdn_ssm_alt[il];
                    if (skip) {
                        memcpy(expected.data(), residual.contents, residual.length);
                        memcpy(state.data(), final_state.contents, state.size());
                    } else {
                        check(!memcmp(expected.data(), residual.contents, residual.length), "Replay residual mismatch");
                        check(!memcmp(state.data(), final_state.contents, state.size()), "Replay state mismatch");
                    }
                }
            }
        }
    }
    puts("All GDN layers matched eager state and residuals bit-for-bit.");
    stage_layer(e, -1, arena);
    double gpu;
    q4_engine_memory_stats(e, nullptr, &gpu);
    printf("Staged verification, prefix=%d tokens, Metal %.2f GiB. GPU times exclude weight reads.\n", prefix, gpu);
    int32_t reference[8];
    constexpr int last = sizeof(passes) / sizeof(passes[0]) - 1;
    for (int i = last; i > 0; --i) {
        auto &p = passes[i];
        e->b_res_hc = p.residual;
        e->b_xn = p.normalized;
        auto cb = [e->queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        encode_hc_mix_verify_fast(e, enc, e->output_hc_norm, e->output_hc_down, e->output_hc_up, p.rows, true, false);
        encode_verify_head(e, enc, p.rows, false);
        p.head = submit(cb, enc);
        auto ids = (const int32_t *)e->b_argmax_out.contents;
        if (i == last) memcpy(reference, ids, sizeof(reference));
        printf("B=%u layers=%.3f ms head=%.3f ms total=%.3f ms ids", p.rows, p.layers, p.head, p.layers+p.head);
        for (unsigned j = 0; j < p.rows; ++j) printf(" %d", ids[j]);
        puts("");
        check(!memcmp(ids, reference, p.rows * sizeof(int32_t)), "Inconsistent greedy prefix across batch sizes");
        check_short_head(e, p.rows);
    }
    puts("Reduced head matched all retained logits and control IDs.");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        q4_tokenizer_t tok;
        check(q4_tokenizer_load(&tok, "models/qwen4_vocab.bin") == 0, "Missing vocabulary");
        int32_t tokens[257];
        const char *text = argc > 1 ? argv[1] :
            "Explain how a CPU and GPU can share physical memory. A computer with unified memory can";
        int n = q4_tokenizer_encode(&tok, text, tokens, 257);
        check(n >= 10 && n <= 256, "Provide 10 to 256 tokens");
        auto e = load_engine("models", argc > 2 ? argv[2] : "src/kernels.metal", (n+63) & ~63, staged);
        check(e != nullptr, "Engine initialization failed");
        profile(e, tokens, n);
        q4_engine_destroy(e);
        q4_tokenizer_free(&tok);
    }
}
