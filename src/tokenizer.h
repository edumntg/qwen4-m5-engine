#ifndef QWEN4_TOKENIZER_H
#define QWEN4_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t n_vocab;
    uint32_t n_merges;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;

    // Raw token strings (GPT-2 byte-level encoded)
    char    **tokens;
    uint32_t *token_lens;
    char     *token_blob;

    // Token -> ID hash table
    uint32_t *tok_ht_keys; // 1-based token id (0 = empty)
    uint32_t  tok_ht_mask;

    // Merge pair ("a b") -> rank hash table
    char     *merge_blob;
    char    **merge_strs;
    uint32_t *merge_lens;
    uint32_t *merge_ht_keys; // 1-based merge rank (0 = empty)
    uint32_t  merge_ht_mask;

    // Special token IDs (scanned literally before BPE)
    int32_t   id_im_start;
    int32_t   id_im_end;
    int32_t   id_endoftext;
    int32_t   id_think_start;
    int32_t   id_think_end;
} q4_tokenizer_t;

int  q4_tokenizer_load(q4_tokenizer_t *tok, const char *vocab_path);
void q4_tokenizer_free(q4_tokenizer_t *tok);

// Encode UTF-8 text (with special tokens like <|im_start|>, <|im_end|>) into token IDs.
// Returns number of tokens written, or -1 on error.
int  q4_tokenizer_encode(const q4_tokenizer_t *tok, const char *text,
                         int32_t *out_ids, int max_tokens);

// Decode a single token ID into raw UTF-8 bytes. Returns byte length written to out_buf.
int  q4_tokenizer_decode_token(const q4_tokenizer_t *tok, int32_t id,
                               char *out_buf, int buf_cap);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_TOKENIZER_H
