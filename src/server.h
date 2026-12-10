#ifndef QWEN4_M5_SERVER_H
#define QWEN4_M5_SERVER_H

#include "engine.h"
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

// Run bare-metal HTTP + SSE streaming chat server (zero external dependencies).
// Serves web_html_path at GET / and exposes /api/info, /api/chat (SSE), /api/reset.
int q4_server_run(q4_engine_t *eng,
                  q4_tokenizer_t *tok,
                  const char *web_html_path,
                  int port,
                  int max_ctx);

#ifdef __cplusplus
}
#endif

#endif // QWEN4_M5_SERVER_H
