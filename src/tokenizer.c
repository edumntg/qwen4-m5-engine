#include "tokenizer.h"
#include "m5_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// FNV-1a 64-bit hash
static inline uint64_t fnv1a(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t next_pow2(uint32_t x) {
    uint32_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

// ============================================================================
// GPT-2 Byte-Level Unicode Mapping (bytes 0..255 <-> UTF-8 codepoints)
// ============================================================================
static char   BYTE_TO_UTF8[256][4];
static int    BYTE_TO_UTF8_LEN[256];
static int    UNICODE_TO_BYTE[512]; // codepoint -> byte (0..255), or -1
static int    BYTE_TABLES_INIT = 0;

static void init_byte_tables(void) {
    if (BYTE_TABLES_INIT) return;
    for (int i = 0; i < 512; ++i) UNICODE_TO_BYTE[i] = -1;

    int is_direct[256] = {0};
    for (int b = 33;  b <= 126; ++b) is_direct[b] = 1;
    for (int b = 161; b <= 172; ++b) is_direct[b] = 1;
    for (int b = 174; b <= 255; ++b) is_direct[b] = 1;

    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        int cp = is_direct[b] ? b : next_cp++;
        UNICODE_TO_BYTE[cp] = b;
        if (cp < 0x80) {
            BYTE_TO_UTF8[b][0] = (char)cp;
            BYTE_TO_UTF8[b][1] = 0;
            BYTE_TO_UTF8_LEN[b] = 1;
        } else {
            BYTE_TO_UTF8[b][0] = (char)(0xC0 | (cp >> 6));
            BYTE_TO_UTF8[b][1] = (char)(0x80 | (cp & 0x3F));
            BYTE_TO_UTF8[b][2] = 0;
            BYTE_TO_UTF8_LEN[b] = 2;
        }
    }
    BYTE_TABLES_INIT = 1;
}

static int32_t tok_lookup(const q4_tokenizer_t *tok, const char *s, size_t len) {
    uint32_t slot = (uint32_t)fnv1a(s, len) & tok->tok_ht_mask;
    for (;;) {
        uint32_t k = tok->tok_ht_keys[slot];
        if (k == 0) return -1;
        uint32_t id = k - 1;
        if (tok->token_lens[id] == len && memcmp(tok->tokens[id], s, len) == 0) {
            return (int32_t)id;
        }
        slot = (slot + 1) & tok->tok_ht_mask;
    }
}

static uint32_t merge_lookup(const q4_tokenizer_t *tok,
                             const char *a, size_t alen,
                             const char *b, size_t blen) {
    if (tok->n_merges == 0) return UINT32_MAX;
    size_t total = alen + 1 + blen;
    char stack_buf[512];
    char *tmp = (total < sizeof(stack_buf)) ? stack_buf : (char *)malloc(total);
    memcpy(tmp, a, alen);
    tmp[alen] = ' ';
    memcpy(tmp + alen + 1, b, blen);

    uint32_t slot = (uint32_t)fnv1a(tmp, total) & tok->merge_ht_mask;
    uint32_t res = UINT32_MAX;
    for (;;) {
        uint32_t k = tok->merge_ht_keys[slot];
        if (k == 0) break;
        uint32_t rank = k - 1;
        if (tok->merge_lens[rank] == total && memcmp(tok->merge_strs[rank], tmp, total) == 0) {
            res = rank;
            break;
        }
        slot = (slot + 1) & tok->merge_ht_mask;
    }
    if (tmp != stack_buf) free(tmp);
    return res;
}

int q4_tokenizer_load(q4_tokenizer_t *tok, const char *vocab_path) {
    init_byte_tables();
    memset(tok, 0, sizeof(*tok));
    tok->id_im_start    = -1;
    tok->id_im_end      = -1;
    tok->id_endoftext   = -1;
    tok->id_think_start = -1;
    tok->id_think_end   = -1;

    FILE *f = fopen(vocab_path, "rb");
    if (!f) {
        perror("q4_tokenizer_load: fopen");
        return -1;
    }
    m5_vocab_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != M5_VOCAB_MAGIC) {
        fprintf(stderr, "q4_tokenizer_load: invalid vocab header\n");
        fclose(f);
        return -1;
    }

    tok->n_vocab  = hdr.n_vocab;
    tok->n_merges = hdr.n_merges;
    tok->bos_id   = hdr.bos_id;
    tok->eos_id   = hdr.eos_id;
    tok->pad_id   = hdr.pad_id;

    uint64_t tok_blob_bytes = 0, merge_blob_bytes = 0;
    if (fread(&tok_blob_bytes, sizeof(uint64_t), 1, f) != 1 ||
        fread(&merge_blob_bytes, sizeof(uint64_t), 1, f) != 1) {
        fclose(f);
        return -1;
    }

    tok->token_lens = (uint32_t *)malloc(sizeof(uint32_t) * tok->n_vocab);
    tok->tokens     = (char **)malloc(sizeof(char *) * tok->n_vocab);
    tok->token_blob = (char *)malloc(tok_blob_bytes + 1);
    if (fread(tok->token_lens, sizeof(uint32_t), tok->n_vocab, f) != tok->n_vocab ||
        fread(tok->token_blob, 1, tok_blob_bytes, f) != tok_blob_bytes) {
        fclose(f);
        q4_tokenizer_free(tok);
        return -1;
    }
    tok->token_blob[tok_blob_bytes] = '\0';

    uint32_t ht_sz = next_pow2(tok->n_vocab * 2 + 16);
    tok->tok_ht_mask = ht_sz - 1;
    tok->tok_ht_keys = (uint32_t *)calloc(ht_sz, sizeof(uint32_t));

    size_t pos = 0;
    for (uint32_t i = 0; i < tok->n_vocab; ++i) {
        tok->tokens[i] = tok->token_blob + pos;
        uint32_t len = tok->token_lens[i];
        uint32_t slot = (uint32_t)fnv1a(tok->tokens[i], len) & tok->tok_ht_mask;
        while (tok->tok_ht_keys[slot] != 0) slot = (slot + 1) & tok->tok_ht_mask;
        tok->tok_ht_keys[slot] = i + 1;
        pos += len + 1; // null-terminated in blob
    }

    if (tok->n_merges > 0) {
        tok->merge_lens = (uint32_t *)malloc(sizeof(uint32_t) * tok->n_merges);
        tok->merge_strs = (char **)malloc(sizeof(char *) * tok->n_merges);
        tok->merge_blob = (char *)malloc(merge_blob_bytes + 1);
        if (fread(tok->merge_lens, sizeof(uint32_t), tok->n_merges, f) != tok->n_merges ||
            fread(tok->merge_blob, 1, merge_blob_bytes, f) != merge_blob_bytes) {
            fclose(f);
            q4_tokenizer_free(tok);
            return -1;
        }
        tok->merge_blob[merge_blob_bytes] = '\0';

        uint32_t mht_sz = next_pow2(tok->n_merges * 2 + 16);
        tok->merge_ht_mask = mht_sz - 1;
        tok->merge_ht_keys = (uint32_t *)calloc(mht_sz, sizeof(uint32_t));

        pos = 0;
        for (uint32_t i = 0; i < tok->n_merges; ++i) {
            tok->merge_strs[i] = tok->merge_blob + pos;
            uint32_t len = tok->merge_lens[i];
            uint32_t slot = (uint32_t)fnv1a(tok->merge_strs[i], len) & tok->merge_ht_mask;
            while (tok->merge_ht_keys[slot] != 0) slot = (slot + 1) & tok->merge_ht_mask;
            tok->merge_ht_keys[slot] = i + 1;
            pos += len + 1;
        }
    }
    fclose(f);

    tok->id_im_start    = tok_lookup(tok, "<|im_start|>", 12);
    tok->id_im_end      = tok_lookup(tok, "<|im_end|>", 10);
    tok->id_endoftext   = tok_lookup(tok, "<|endoftext|>", 13);
    tok->id_think_start = tok_lookup(tok, "<think>", 7);
    tok->id_think_end   = tok_lookup(tok, "</think>", 8);
    return 0;
}

void q4_tokenizer_free(q4_tokenizer_t *tok) {
    free(tok->tokens);
    free(tok->token_lens);
    free(tok->token_blob);
    free(tok->tok_ht_keys);
    free(tok->merge_strs);
    free(tok->merge_lens);
    free(tok->merge_blob);
    free(tok->merge_ht_keys);
    memset(tok, 0, sizeof(*tok));
}

// BPE encode a single chunk of raw UTF-8 bytes (no special tokens inside)
typedef struct {
    char  *str;
    size_t len;
    int    prev;
    int    next;
    int    alive;
} bpe_node_t;

static int bpe_encode_chunk(const q4_tokenizer_t *tok, const char *chunk, size_t len,
                            int32_t *out, int max_out) {
    if (len == 0) return 0;

    // Convert raw bytes to GPT-2 byte-level UTF-8 symbols
    bpe_node_t *nodes = (bpe_node_t *)malloc(sizeof(bpe_node_t) * len);
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = (uint8_t)chunk[i];
        int ulen = BYTE_TO_UTF8_LEN[b];
        nodes[i].str = (char *)malloc((size_t)ulen + 1);
        memcpy(nodes[i].str, BYTE_TO_UTF8[b], (size_t)ulen + 1);
        nodes[i].len   = (size_t)ulen;
        nodes[i].prev  = (int)i - 1;
        nodes[i].next  = (i + 1 < len) ? (int)i + 1 : -1;
        nodes[i].alive = 1;
    }

    // Repeatedly merge the lowest-rank adjacent pair
    for (;;) {
        uint32_t best_rank = UINT32_MAX;
        int best_i = -1;
        for (int i = 0; i != -1; i = nodes[i].next) {
            int j = nodes[i].next;
            if (j == -1) break;
            uint32_t r = merge_lookup(tok, nodes[i].str, nodes[i].len, nodes[j].str, nodes[j].len);
            if (r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_i == -1) break;

        int j = nodes[best_i].next;
        size_t new_len = nodes[best_i].len + nodes[j].len;
        char *merged = (char *)malloc(new_len + 1);
        memcpy(merged, nodes[best_i].str, nodes[best_i].len);
        memcpy(merged + nodes[best_i].len, nodes[j].str, nodes[j].len);
        merged[new_len] = '\0';

        free(nodes[best_i].str);
        free(nodes[j].str);
        nodes[best_i].str = merged;
        nodes[best_i].len = new_len;
        nodes[j].alive = 0;
        nodes[j].str = NULL;

        int k = nodes[j].next;
        nodes[best_i].next = k;
        if (k != -1) nodes[k].prev = best_i;
    }

    int count = 0;
    for (int i = 0; i != -1; i = nodes[i].next) {
        if (count >= max_out) break;
        int32_t id = tok_lookup(tok, nodes[i].str, nodes[i].len);
        if (id >= 0) {
            out[count++] = id;
        }
    }

    for (size_t i = 0; i < len; ++i) {
        if (nodes[i].alive) free(nodes[i].str);
    }
    free(nodes);
    return count;
}

static int is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }

// Lightweight Qwen/GPT-2 pre-tokenization splitter (splits on whitespace, letters, digits, punctuation)
static int bpe_encode_plain(const q4_tokenizer_t *tok, const char *s, size_t len,
                            int32_t *out, int max_out) {
    int count = 0;
    size_t i = 0;
    while (i < len && count < max_out) {
        size_t start = i;
        unsigned char c = (unsigned char)s[i];
        if (c == '\r' || c == '\n') {
            i++;
            while (i < len && (s[i] == '\r' || s[i] == '\n')) i++;
        } else if (c == ' ' || c == '\t') {
            i++;
            // Attach leading space to a following word (letters/UTF-8), matching GPT-2/Qwen BPE
            if (i < len && (is_ascii_letter((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) {
                while (i < len && (is_ascii_letter((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) i++;
            } else if (i < len && !is_ascii_digit((unsigned char)s[i]) && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
                // Space + punctuation run
                while (i < len && !is_ascii_letter((unsigned char)s[i]) && !is_ascii_digit((unsigned char)s[i]) &&
                       (unsigned char)s[i] < 0x80 && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') i++;
            } else {
                while (i < len && (s[i] == ' ' || s[i] == '\t')) i++;
            }
        } else if (is_ascii_letter(c) || c >= 0x80) {
            while (i < len && (is_ascii_letter((unsigned char)s[i]) || (unsigned char)s[i] >= 0x80)) i++;
        } else if (is_ascii_digit(c)) {
            // Qwen splits numbers into single digits
            i++;
        } else {
            while (i < len && !is_ascii_letter((unsigned char)s[i]) && !is_ascii_digit((unsigned char)s[i]) &&
                   (unsigned char)s[i] < 0x80 && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') i++;
        }
        count += bpe_encode_chunk(tok, s + start, i - start, out + count, max_out - count);
    }
    return count;
}

int q4_tokenizer_encode(const q4_tokenizer_t *tok, const char *text,
                        int32_t *out_ids, int max_tokens) {
    static const char *SPECIALS[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>"
    };
    const int n_spec = (int)(sizeof(SPECIALS) / sizeof(SPECIALS[0]));

    size_t len = strlen(text);
    size_t pos = 0;
    int count = 0;

    while (pos < len && count < max_tokens) {
        // Find earliest special token from pos
        size_t best_pos = len;
        int best_spec = -1;
        for (int s = 0; s < n_spec; ++s) {
            const char *found = strstr(text + pos, SPECIALS[s]);
            if (found) {
                size_t p = (size_t)(found - text);
                if (p < best_pos) {
                    best_pos = p;
                    best_spec = s;
                }
            }
        }

        if (best_pos > pos) {
            count += bpe_encode_plain(tok, text + pos, best_pos - pos, out_ids + count, max_tokens - count);
        }
        if (best_spec >= 0 && count < max_tokens) {
            size_t slen = strlen(SPECIALS[best_spec]);
            int32_t id = tok_lookup(tok, SPECIALS[best_spec], slen);
            if (id >= 0) {
                out_ids[count++] = id;
            }
            pos = best_pos + slen;
        } else {
            pos = best_pos;
        }
    }
    return count;
}

int q4_tokenizer_decode_token(const q4_tokenizer_t *tok, int32_t id,
                              char *out_buf, int buf_cap) {
    if (id < 0 || (uint32_t)id >= tok->n_vocab || buf_cap <= 0) return 0;
    // Special tokens like <|im_end|> return empty or literal
    if (id == tok->id_im_start || id == tok->id_im_end || id == tok->id_endoftext) {
        return 0;
    }

    const uint8_t *s = (const uint8_t *)tok->tokens[id];
    uint32_t len = tok->token_lens[id];
    int out_len = 0;
    uint32_t i = 0;
    while (i < len && out_len < buf_cap - 1) {
        int cp = 0;
        if (s[i] < 0x80) {
            cp = s[i];
            i += 1;
        } else if ((s[i] & 0xE0) == 0xC0 && i + 1 < len) {
            cp = ((s[i] & 0x1F) << 6) | (s[i + 1] & 0x3F);
            i += 2;
        } else if ((s[i] & 0xF0) == 0xE0 && i + 2 < len) {
            // Pass through 3-byte UTF-8 directly (e.g. non-byte-mapped special strings)
            if (out_len + 3 < buf_cap) {
                out_buf[out_len++] = (char)s[i];
                out_buf[out_len++] = (char)s[i+1];
                out_buf[out_len++] = (char)s[i+2];
            }
            i += 3;
            continue;
        } else {
            out_buf[out_len++] = (char)s[i++];
            continue;
        }

        if (cp >= 0 && cp < 512 && UNICODE_TO_BYTE[cp] >= 0) {
            out_buf[out_len++] = (char)UNICODE_TO_BYTE[cp];
        } else if (cp < 0x80) {
            out_buf[out_len++] = (char)cp;
        }
    }
    out_buf[out_len] = '\0';
    return out_len;
}
