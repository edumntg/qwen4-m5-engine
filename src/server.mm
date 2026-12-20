// src/server.mm
// Bare-metal POSIX HTTP + Server-Sent Events (SSE) chat server for Qwen4-35B-A3B on Apple M5.
// Keeps the 10.14 GB GPU model resident & warm in unified memory across multi-turn chats.
// Zero external dependencies (no Node, no Python, no third-party HTTP libraries).

#import <Foundation/Foundation.h>
#include "server.h"
#include "m5_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <time.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

#include <string>
#include <vector>

static double srv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void srv_timestamp(char *buf, size_t sz) {
    time_t now = time(NULL);
    struct tm tmv;
    localtime_r(&now, &tmv);
    strftime(buf, sz, "%H:%M:%S", &tmv);
}

struct ServerMetrics {
    uint64_t req_seq                 = 0;
    uint64_t requests_v1_total       = 0;
    uint64_t requests_chat_total     = 0;
    uint64_t requests_errors_total   = 0;
    uint64_t requests_in_flight      = 0;
    uint64_t prompt_tokens_total     = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t tool_calls_total        = 0;
    uint64_t prefix_cache_hits_total = 0;
    double   last_prefill_tps        = 0.0;
    double   last_decode_tps         = 0.0;
    double   last_tok_per_step       = 0.0;
    double   last_spec_acc_ratio     = 0.0;
    double   last_prefill_ms         = 0.0;
    double   last_decode_ms          = 0.0;
};

static bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static void json_append_escaped(std::string &out, const char *s, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char tmp[8];
                    snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    out += tmp;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
}

// Compute length of complete UTF-8 prefix so multibyte sequences (accents, emojis) never split mid-SSE event.
static size_t utf8_complete_prefix_len(const std::string &buf) {
    size_t n = buf.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char)buf[i];
        size_t need = 1;
        if ((c & 0x80u) == 0x00u)      need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else { i += 1; continue; } // stray continuation byte -> emit
        if (i + need > n) break;   // wait for remaining bytes from next token
        i += need;
    }
    return i;
}

static void append_utf8_codepoint(std::string &out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Minimal JSON field extractors (handles full UTF-8 + \uXXXX + surrogate pairs)
static const char *json_find_key(const std::string &body, const char *key) {
    std::string needle = std::string("\"") + key + "\"";
    size_t pos = 0;
    while ((pos = body.find(needle, pos)) != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < body.size() && isspace((unsigned char)body[p])) p++;
        if (p < body.size() && body[p] == ':') {
            p++;
            while (p < body.size() && isspace((unsigned char)body[p])) p++;
            return body.c_str() + p;
        }
        pos += needle.size();
    }
    return NULL;
}

static bool json_get_string(const std::string &body, const char *key, std::string &out) {
    const char *p = json_find_key(body, key);
    if (!p || *p != '"') return false;
    p++;
    out.clear();
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    int h0 = hex_val(p[1]), h1 = p[1] ? hex_val(p[2]) : -1;
                    int h2 = (p[1] && p[2]) ? hex_val(p[3]) : -1;
                    int h3 = (p[1] && p[2] && p[3]) ? hex_val(p[4]) : -1;
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        p += 4;
                        // Handle UTF-16 surrogate pair
                        if (cp >= 0xD800 && cp <= 0xDBFF && p[1] == '\\' && p[2] == 'u') {
                            int l0 = hex_val(p[3]), l1 = p[3] ? hex_val(p[4]) : -1;
                            int l2 = (p[3] && p[4]) ? hex_val(p[5]) : -1;
                            int l3 = (p[3] && p[4] && p[5]) ? hex_val(p[6]) : -1;
                            if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                                uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                    p += 6;
                                }
                            }
                        }
                        append_utf8_codepoint(out, cp);
                    }
                    break;
                }
                default: out.push_back(*p); break;
            }
            p++;
        } else {
            out.push_back(*p++);
        }
    }
    return true;
}

static bool json_get_double(const std::string &body, const char *key, double &out) {
    const char *p = json_find_key(body, key);
    if (!p) return false;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return false;
    out = v;
    return true;
}

static bool json_get_bool(const std::string &body, const char *key, bool &out) {
    const char *p = json_find_key(body, key);
    if (!p) return false;
    if (strncmp(p, "true", 4) == 0)  { out = true;  return true; }
    if (strncmp(p, "false", 5) == 0) { out = false; return true; }
    return false;
}

static bool read_http_request(int fd, std::string &method, std::string &path, std::string &body) {
    std::string raw;
    char tmp[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (raw.size() < 16 * 1024 * 1024) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        raw.append(tmp, (size_t)n);

        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = raw.substr(0, header_end);
                // Case-insensitive search for Content-Length
                std::string low = hdrs;
                for (char &c : low) c = (char)tolower((unsigned char)c);
                size_t cl = low.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = (size_t)strtoull(hdrs.c_str() + cl + 15, NULL, 10);
                }
                if (raw.size() >= header_end + 4 + content_len) break;
            }
        } else {
            if (raw.size() >= header_end + 4 + content_len) break;
        }
    }
    if (header_end == std::string::npos) return false;

    size_t line_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;

    method = req_line.substr(0, sp1);
    path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qm = path.find('?');
    if (qm != std::string::npos) path = path.substr(0, qm);

    body = raw.substr(header_end + 4, content_len);
    return true;
}

static void send_http_response(int fd, int status, const char *status_text,
                               const char *content_type, const char *body, size_t len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, status_text, content_type, len);
    send_all(fd, hdr, (size_t)hlen);
    if (len > 0) send_all(fd, body, len);
}

static std::string nsstr_to_std(NSString *s) {
    if (!s || ![s isKindOfClass:[NSString class]]) return "";
    const char *u = [s UTF8String];
    return u ? std::string(u) : "";
}

static std::string json_serialize_obj(id obj) {
    if (!obj) return "";
    NSError *err = nil;
    NSData *d = [NSJSONSerialization dataWithJSONObject:obj options:0 error:&err];
    if (!d || err) return "";
    return std::string((const char *)d.bytes, d.length);
}

static std::string extract_message_content(id contentObj) {
    if (!contentObj || contentObj == [NSNull null]) return "";
    if ([contentObj isKindOfClass:[NSString class]]) return nsstr_to_std((NSString *)contentObj);
    if ([contentObj isKindOfClass:[NSArray class]]) {
        std::string out;
        for (id part in (NSArray *)contentObj) {
            if ([part isKindOfClass:[NSString class]]) {
                out += nsstr_to_std((NSString *)part);
            } else if ([part isKindOfClass:[NSDictionary class]]) {
                NSDictionary *pd = (NSDictionary *)part;
                NSString *txt = pd[@"text"];
                if ([txt isKindOfClass:[NSString class]]) out += nsstr_to_std(txt);
            }
        }
        return out;
    }
    return "";
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

static bool parse_qwen_tool_call(const std::string &raw, int call_idx, ParsedToolCall &out) {
    char idbuf[64];
    snprintf(idbuf, sizeof(idbuf), "call_%lld_%d", (long long)time(NULL), call_idx);

    // 1. Native Qwen3.5/Qwen4 XML format: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
    size_t fn_pos = raw.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t name_start = fn_pos + 10;
        size_t name_end = raw.find('>', name_start);
        if (name_end != std::string::npos && name_end > name_start) {
            std::string name = raw.substr(name_start, name_end - name_start);
            while (!name.empty() && isspace((unsigned char)name.back())) name.pop_back();
            NSMutableDictionary *args = [NSMutableDictionary dictionary];
            size_t pos = name_end + 1;
            const std::string p_open = "<parameter=";
            const std::string p_close = "</parameter>";
            while ((pos = raw.find(p_open, pos)) != std::string::npos) {
                size_t k_start = pos + p_open.size();
                size_t k_end = raw.find('>', k_start);
                if (k_end == std::string::npos) break;
                std::string key = raw.substr(k_start, k_end - k_start);
                size_t v_start = k_end + 1;
                size_t v_end = raw.find(p_close, v_start);
                if (v_end == std::string::npos) break;
                std::string val = raw.substr(v_start, v_end - v_start);
                if (!val.empty() && val.front() == '\n') val.erase(0, 1);
                if (!val.empty() && val.back() == '\n') val.pop_back();

                NSString *nsKey = [NSString stringWithUTF8String:key.c_str()];
                if (nsKey) {
                    // Try parsing as JSON value (number, bool, object, array), else keep as string
                    id parsedVal = nil;
                    if (!val.empty() && (val[0] == '{' || val[0] == '[' || val == "true" || val == "false" || val == "null" ||
                                         (val[0] >= '0' && val[0] <= '9') || val[0] == '-')) {
                        NSData *vd = [NSData dataWithBytes:val.data() length:val.size()];
                        NSError *verr = nil;
                        id vobj = [NSJSONSerialization JSONObjectWithData:vd options:NSJSONReadingFragmentsAllowed error:&verr];
                        if (vobj && !verr) parsedVal = vobj;
                    }
                    if (!parsedVal) {
                        parsedVal = [NSString stringWithUTF8String:val.c_str()];
                        if (!parsedVal) parsedVal = @"";
                    }
                    args[nsKey] = parsedVal;
                }
                pos = v_end + p_close.size();
            }
            out.id = idbuf;
            out.name = name;
            out.arguments = json_serialize_obj(args);
            if (out.arguments.empty()) out.arguments = "{}";
            return !out.name.empty();
        }
    }

    // 2. Fallback JSON format: {"name": "...", "arguments": {...}}
    size_t a = raw.find('{');
    size_t b = raw.rfind('}');
    if (a == std::string::npos || b == std::string::npos || b < a) return false;
    std::string sub = raw.substr(a, b - a + 1);
    NSData *data = [NSData dataWithBytes:sub.data() length:sub.size()];
    NSError *err = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
    if (![obj isKindOfClass:[NSDictionary class]] || err) return false;
    NSDictionary *d = (NSDictionary *)obj;
    std::string name = nsstr_to_std(d[@"name"]);
    if (name.empty()) return false;
    id argsObj = d[@"arguments"];
    std::string args_str = "{}";
    if ([argsObj isKindOfClass:[NSString class]]) {
        args_str = nsstr_to_std((NSString *)argsObj);
        if (args_str.empty()) args_str = "{}";
    } else if ([argsObj isKindOfClass:[NSDictionary class]] || [argsObj isKindOfClass:[NSArray class]]) {
        args_str = json_serialize_obj(argsObj);
    }
    out.id = idbuf;
    out.name = name;
    out.arguments = args_str;
    return true;
}

static std::string build_qwen_chatml_from_openai(NSDictionary *req, bool &think_enabled) {
    NSArray *messages = req[@"messages"];
    NSArray *tools    = req[@"tools"];
    bool has_tools = [tools isKindOfClass:[NSArray class]] && tools.count > 0;

    std::string sys_prompt;
    size_t start_idx = 0;
    if ([messages isKindOfClass:[NSArray class]] && messages.count > 0) {
        NSDictionary *m0 = messages[0];
        if ([m0 isKindOfClass:[NSDictionary class]]) {
            std::string r0 = nsstr_to_std(m0[@"role"]);
            if (r0 == "system" || r0 == "developer") {
                sys_prompt = extract_message_content(m0[@"content"]);
                start_idx = 1;
            }
        }
    }

    std::string out;
    if (!sys_prompt.empty() || has_tools) {
        out += "<|im_start|>system\n";
        if (!sys_prompt.empty()) {
            out += sys_prompt;
        } else {
            out += "You are a helpful coding assistant.";
        }
        if (has_tools) {
            out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (id t in tools) {
                if ([t isKindOfClass:[NSDictionary class]]) {
                    out += json_serialize_obj(t);
                    out += "\n";
                }
            }
            out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        }
        out += "<|im_end|>\n";
    }

    if ([messages isKindOfClass:[NSArray class]]) {
        for (NSUInteger i = start_idx; i < messages.count; ++i) {
            id item = messages[i];
            if (![item isKindOfClass:[NSDictionary class]]) continue;
            NSDictionary *m = (NSDictionary *)item;
            std::string role = nsstr_to_std(m[@"role"]);
            std::string content = extract_message_content(m[@"content"]);

            if (role == "system" || role == "developer") {
                out += "<|im_start|>system\n" + content + "<|im_end|>\n";
            } else if (role == "user") {
                out += "<|im_start|>user\n" + content + "<|im_end|>\n";
            } else if (role == "tool") {
                out += "<|im_start|>tool\n" + content + "\n<|im_end|>\n";
            } else if (role == "assistant") {
                out += "<|im_start|>assistant\n<think>";
                if (!think_enabled) out += "</think>";
                if (!content.empty()) out += content;
                NSArray *tcs = m[@"tool_calls"];
                if ([tcs isKindOfClass:[NSArray class]] && tcs.count > 0) {
                    for (id tc in tcs) {
                        if (![tc isKindOfClass:[NSDictionary class]]) continue;
                        NSDictionary *fn = tc[@"function"];
                        if (![fn isKindOfClass:[NSDictionary class]]) continue;
                        std::string fname = nsstr_to_std(fn[@"name"]);
                        std::string fargs = nsstr_to_std(fn[@"arguments"]);
                        if (!content.empty()) out += "\n";
                        out += "<tool_call>\n<function=" + fname + ">\n";
                        if (!fargs.empty()) {
                            NSData *ad = [NSData dataWithBytes:fargs.data() length:fargs.size()];
                            NSError *aerr = nil;
                            id aobj = [NSJSONSerialization JSONObjectWithData:ad options:0 error:&aerr];
                            if ([aobj isKindOfClass:[NSDictionary class]] && !aerr) {
                                for (id k in (NSDictionary *)aobj) {
                                    std::string ks = nsstr_to_std(k);
                                    id v = ((NSDictionary *)aobj)[k];
                                    std::string vs = [v isKindOfClass:[NSString class]] ? nsstr_to_std(v) : json_serialize_obj(v);
                                    out += "<parameter=" + ks + ">\n" + vs + "\n</parameter>\n";
                                }
                            }
                        }
                        out += "</function>\n</tool_call>";
                    }
                }
                out += "<|im_end|>\n";
            }
        }
    }

    out += "<|im_start|>assistant\n<think>";
    if (!think_enabled) {
        out += "</think>";
    }
    return out;
}

static std::string read_file_string(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return "";
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string data;
    if (sz > 0) {
        data.resize((size_t)sz);
        if (fread(&data[0], 1, (size_t)sz, f) != (size_t)sz) data.clear();
    }
    fclose(f);
    return data;
}

int q4_server_run(q4_engine_t *eng,
                  q4_tokenizer_t *tok,
                  const char *web_html_path,
                  int port,
                  int max_ctx) {
    signal(SIGPIPE, SIG_IGN);

    // Warm up mmap weight pages + routed experts once at startup so even Turn 1 is fast!
    printf("[server] Warming 10.56 GB M5 unified memory weight pages...\n");
    fflush(stdout);
    double tw0 = srv_now_ms();
    q4_engine_warmup_pages(eng);
    int32_t warm_toks[64];
    for (int i = 0; i < 64; ++i) warm_toks[i] = 760 + (i * 17) % 1024;
    q4_engine_prefill(eng, warm_toks, 64, 0, -1, -1);
    q4_engine_reset(eng);
    printf("[server] Warmup ready in %.0f ms.\n", srv_now_ms() - tw0);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("[server] socket"); return 1; }
    int yes = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    const char *bind_env = getenv("Q4_BIND_HOST");
    bool bind_all = (bind_env && strcmp(bind_env, "0.0.0.0") == 0);
    addr.sin_addr.s_addr = htonl(bind_all ? INADDR_ANY : INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("[server] bind");
        close(sfd);
        return 1;
    }
    if (listen(sfd, 16) < 0) {
        perror("[server] listen");
        close(sfd);
        return 1;
    }

    double rss_gb = 0, gpu_gb = 0;
    q4_engine_memory_stats(eng, &rss_gb, &gpu_gb);
    printf("\n========================================================================\n");
    printf("  Qwen4-35B-A3B (+ 20B Engram) — Bare-Metal M5 Chat UI\n");
    printf("  Open:    http://127.0.0.1:%d  (Chat UI)\n", port);
    printf("  API:     http://127.0.0.1:%d/v1 (OpenAI-compatible for OpenCode / Cline / Aider)\n", port);
    printf("  Metrics: http://127.0.0.1:%d/metrics (Prometheus / OTel)\n", port);
    printf("  Bind:    %s:%d\n", bind_all ? "0.0.0.0" : "127.0.0.1", port);
    printf("  Mem:   Metal GPU %.2f GB | Host RSS %.2f GB | Engram streamed\n", gpu_gb, rss_gb);
    printf("  Press Ctrl+C to stop.\n");
    printf("========================================================================\n\n");
    fflush(stdout);

    // Persistent multi-turn session state (KV cache + GDN states stay alive across turns!)
    std::vector<int32_t> history((size_t)max_ctx, 0);
    int cur_pos = 0;
    bool last_turn_ended_with_im_end = true;
    uint64_t rng = 42;

    std::vector<int32_t> turn_toks((size_t)max_ctx, 0);
    q4_state_snapshot_t *sys_snap = nullptr;
    std::vector<int32_t> sys_toks;
    ServerMetrics metrics;
    char ts_buf[16];

    for (;;) {
        struct sockaddr_in caddr;
        socklen_t clen = sizeof(caddr);
        int cfd = accept(sfd, (struct sockaddr *)&caddr, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("[server] accept");
            break;
        }
        int one = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            close(cfd);
            continue;
        }

        if (method == "OPTIONS") {
            const char *opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, opt, strlen(opt));
            close(cfd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            const char *ok = "{\"status\":\"ok\"}";
            send_http_response(cfd, 200, "OK", "application/json", ok, strlen(ok));
            close(cfd);
            continue;
        }

        if (method == "GET" && path == "/metrics") {
            double r_gb = 0, g_gb = 0, eng_ms = 0;
            uint64_t eng_reads = 0;
            q4_engine_memory_stats(eng, &r_gb, &g_gb);
            q4_engine_engram_stats(eng, &eng_reads, &eng_ms);
            char mbuf[4096];
            int mlen = snprintf(mbuf, sizeof(mbuf),
                "# HELP qwen4_requests_total Total inference requests served\n"
                "# TYPE qwen4_requests_total counter\n"
                "qwen4_requests_total{endpoint=\"v1_chat_completions\"} %llu\n"
                "qwen4_requests_total{endpoint=\"api_chat\"} %llu\n"
                "# HELP qwen4_requests_errors_total Total failed requests\n"
                "# TYPE qwen4_requests_errors_total counter\n"
                "qwen4_requests_errors_total %llu\n"
                "# HELP qwen4_requests_in_flight Currently active inference requests\n"
                "# TYPE qwen4_requests_in_flight gauge\n"
                "qwen4_requests_in_flight %llu\n"
                "# HELP qwen4_prompt_tokens_total Total prompt tokens processed\n"
                "# TYPE qwen4_prompt_tokens_total counter\n"
                "qwen4_prompt_tokens_total %llu\n"
                "# HELP qwen4_completion_tokens_total Total completion tokens generated\n"
                "# TYPE qwen4_completion_tokens_total counter\n"
                "qwen4_completion_tokens_total %llu\n"
                "# HELP qwen4_tool_calls_total Total tool calls emitted\n"
                "# TYPE qwen4_tool_calls_total counter\n"
                "qwen4_tool_calls_total %llu\n"
                "# HELP qwen4_prefix_cache_hits_total Total KV/GDN prefix cache hits\n"
                "# TYPE qwen4_prefix_cache_hits_total counter\n"
                "qwen4_prefix_cache_hits_total %llu\n"
                "# HELP qwen4_prefill_tokens_per_second Last request prefill throughput (tok/s)\n"
                "# TYPE qwen4_prefill_tokens_per_second gauge\n"
                "qwen4_prefill_tokens_per_second %.2f\n"
                "# HELP qwen4_decode_tokens_per_second Last request decode throughput (tok/s)\n"
                "# TYPE qwen4_decode_tokens_per_second gauge\n"
                "qwen4_decode_tokens_per_second %.2f\n"
                "# HELP qwen4_spec_tokens_per_step Last request speculative tokens per verify step\n"
                "# TYPE qwen4_spec_tokens_per_step gauge\n"
                "qwen4_spec_tokens_per_step %.3f\n"
                "# HELP qwen4_spec_acceptance_ratio Last request speculative draft acceptance ratio\n"
                "# TYPE qwen4_spec_acceptance_ratio gauge\n"
                "qwen4_spec_acceptance_ratio %.4f\n"
                "# HELP qwen4_last_prefill_ms Last request prefill latency (ms)\n"
                "# TYPE qwen4_last_prefill_ms gauge\n"
                "qwen4_last_prefill_ms %.2f\n"
                "# HELP qwen4_last_decode_ms Last request decode latency (ms)\n"
                "# TYPE qwen4_last_decode_ms gauge\n"
                "qwen4_last_decode_ms %.2f\n"
                "# HELP qwen4_context_tokens_used Current context tokens in KV/GDN state\n"
                "# TYPE qwen4_context_tokens_used gauge\n"
                "qwen4_context_tokens_used %d\n"
                "# HELP qwen4_context_tokens_max Configured maximum context length\n"
                "# TYPE qwen4_context_tokens_max gauge\n"
                "qwen4_context_tokens_max %d\n"
                "# HELP qwen4_gpu_memory_gb Metal GPU allocated memory (GB)\n"
                "# TYPE qwen4_gpu_memory_gb gauge\n"
                "qwen4_gpu_memory_gb %.3f\n"
                "# HELP qwen4_rss_memory_gb Host process RSS memory (GB)\n"
                "# TYPE qwen4_rss_memory_gb gauge\n"
                "qwen4_rss_memory_gb %.3f\n"
                "# HELP qwen4_engram_nvme_reads_total Total NVMe Engram table reads\n"
                "# TYPE qwen4_engram_nvme_reads_total counter\n"
                "qwen4_engram_nvme_reads_total %llu\n"
                "# HELP qwen4_engram_nvme_ms_total Cumulative NVMe Engram read time (ms)\n"
                "# TYPE qwen4_engram_nvme_ms_total counter\n"
                "qwen4_engram_nvme_ms_total %.2f\n",
                (unsigned long long)metrics.requests_v1_total,
                (unsigned long long)metrics.requests_chat_total,
                (unsigned long long)metrics.requests_errors_total,
                (unsigned long long)metrics.requests_in_flight,
                (unsigned long long)metrics.prompt_tokens_total,
                (unsigned long long)metrics.completion_tokens_total,
                (unsigned long long)metrics.tool_calls_total,
                (unsigned long long)metrics.prefix_cache_hits_total,
                metrics.last_prefill_tps,
                metrics.last_decode_tps,
                metrics.last_tok_per_step,
                metrics.last_spec_acc_ratio,
                metrics.last_prefill_ms,
                metrics.last_decode_ms,
                cur_pos, max_ctx,
                g_gb, r_gb,
                (unsigned long long)eng_reads, eng_ms);
            send_http_response(cfd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", mbuf, (size_t)mlen);
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            char mbuf[768];
            long long now_ts = (long long)time(NULL);
            int mlen = snprintf(mbuf, sizeof(mbuf),
                "{\"object\":\"list\",\"data\":["
                "{\"id\":\"qwen4-35b-a3b-uncensored\",\"object\":\"model\",\"created\":%lld,"
                "\"owned_by\":\"local\",\"context_length\":%d},"
                "{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":%lld,"
                "\"owned_by\":\"local\",\"context_length\":%d}"
                "]}",
                now_ts, max_ctx, now_ts, max_ctx);
            send_http_response(cfd, 200, "OK", "application/json", mbuf, (size_t)mlen);
            close(cfd);
            continue;
        }

        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            @autoreleasepool {
                NSError *jerr = nil;
                NSData *jdata = [NSData dataWithBytes:body.data() length:body.size()];
                id parsed = [NSJSONSerialization JSONObjectWithData:jdata options:0 error:&jerr];
                if (![parsed isKindOfClass:[NSDictionary class]] || jerr) {
                    const char *err = "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}";
                    send_http_response(cfd, 400, "Bad Request", "application/json", err, strlen(err));
                    close(cfd);
                    continue;
                }
                NSDictionary *req = (NSDictionary *)parsed;
                std::string req_model = nsstr_to_std(req[@"model"]);
                if (req_model.empty()) req_model = "qwen4-35b-a3b";

                bool stream = false;
                if ([req[@"stream"] respondsToSelector:@selector(boolValue)]) {
                    stream = [req[@"stream"] boolValue];
                }
                bool has_req_tools = [req[@"tools"] isKindOfClass:[NSArray class]] && [(NSArray *)req[@"tools"] count] > 0;
                // In agentic tool-calling requests, default to mild sampling (0.4) if caller omitted temperature,
                // because Qwen4 at pure greedy 0.0 on 9K+ tool prompts can enter multi-sentence repetition loops.
                double temp_d = has_req_tools ? 0.4 : 0.0, top_p_d = 0.95, top_k_d = 20.0;
                int max_new = 2048;
                if ([req[@"temperature"] respondsToSelector:@selector(doubleValue)]) temp_d = [req[@"temperature"] doubleValue];
                if ([req[@"top_p"] respondsToSelector:@selector(doubleValue)])       top_p_d = [req[@"top_p"] doubleValue];
                if ([req[@"top_k"] respondsToSelector:@selector(doubleValue)])       top_k_d = [req[@"top_k"] doubleValue];
                if ([req[@"max_completion_tokens"] respondsToSelector:@selector(intValue)]) {
                    max_new = [req[@"max_completion_tokens"] intValue];
                } else if ([req[@"max_tokens"] respondsToSelector:@selector(intValue)]) {
                    max_new = [req[@"max_tokens"] intValue];
                }
                if (max_new < 1) max_new = 1;
                if (max_new > max_ctx - 32) max_new = max_ctx - 32;

                bool think = false;
                if ([req[@"think"] respondsToSelector:@selector(boolValue)]) think = [req[@"think"] boolValue];

                std::vector<std::string> stop_seqs;
                id stopObj = req[@"stop"];
                if ([stopObj isKindOfClass:[NSString class]]) {
                    std::string s = nsstr_to_std((NSString *)stopObj);
                    if (!s.empty()) stop_seqs.push_back(s);
                } else if ([stopObj isKindOfClass:[NSArray class]]) {
                    for (id sitem in (NSArray *)stopObj) {
                        std::string s = nsstr_to_std(sitem);
                        if (!s.empty()) stop_seqs.push_back(s);
                    }
                }

                uint64_t req_id = ++metrics.req_seq;
                metrics.requests_v1_total++;
                metrics.requests_in_flight++;
                NSArray *req_msgs = [req[@"messages"] isKindOfClass:[NSArray class]] ? req[@"messages"] : nil;
                NSArray *req_tools = [req[@"tools"] isKindOfClass:[NSArray class]] ? req[@"tools"] : nil;
                srv_timestamp(ts_buf, sizeof(ts_buf));
                printf("[%s] [req #%llu] POST %s | model=%s msgs=%lu tools=%lu stream=%s temp=%.2f max_tokens=%d\n",
                       ts_buf, (unsigned long long)req_id, path.c_str(), req_model.c_str(),
                       (unsigned long)(req_msgs ? req_msgs.count : 0),
                       (unsigned long)(req_tools ? req_tools.count : 0),
                       stream ? "true" : "false", temp_d, max_new);
                fflush(stdout);

                std::string full_prompt = build_qwen_chatml_from_openai(req, think);
                int n_prompt = q4_tokenizer_encode(tok, full_prompt.c_str(), turn_toks.data(), max_ctx - 1);
                if (n_prompt <= 0) {
                    metrics.requests_errors_total++;
                    metrics.requests_in_flight--;
                    const char *err = "{\"error\":{\"message\":\"Tokenization failed\",\"type\":\"invalid_request_error\"}}";
                    send_http_response(cfd, 400, "Bad Request", "application/json", err, strlen(err));
                    close(cfd);
                    continue;
                }
                if (n_prompt >= max_ctx - 8) {
                    metrics.requests_errors_total++;
                    metrics.requests_in_flight--;
                    srv_timestamp(ts_buf, sizeof(ts_buf));
                    printf("[%s] [req #%llu] ERROR prompt (%d tok) exceeds max_ctx (%d)\n",
                           ts_buf, (unsigned long long)req_id, n_prompt, max_ctx);
                    fflush(stdout);
                    const char *err = "{\"error\":{\"message\":\"Prompt exceeds context length. Restart server with larger --ctx (e.g. --ctx 16384).\",\"type\":\"invalid_request_error\"}}";
                    send_http_response(cfd, 400, "Bad Request", "application/json", err, strlen(err));
                    close(cfd);
                    continue;
                }
                if (n_prompt + max_new >= max_ctx) {
                    max_new = max_ctx - n_prompt - 2;
                    if (max_new < 1) max_new = 1;
                }

                // 2-Level KV/GDN Prefix Cache for OpenCode:
                //   1. Exact active session prefix hit (history[0..cur_pos-1] == turn_toks[0..cur_pos-1])
                //   2. Ephemeral short-request guard (e.g. OpenCode auto-title tools=0 request):
                //      snapshot main session before running, restore right after so 9K-tok cache survives!
                //   3. System-prompt + tools prefix snapshot (sys_snap): even a brand-new OpenCode chat
                //      reuses the ~8,900-token system+tools prefill in ~15 ms!
                bool prefix_hit = (cur_pos > 0 && cur_pos < n_prompt);
                if (prefix_hit) {
                    for (int i = 0; i < cur_pos; ++i) {
                        if (history[(size_t)i] != turn_toks[(size_t)i]) { prefix_hit = false; break; }
                    }
                }

                bool sys_hit = false;
                bool ephemeral_guard = false;
                q4_state_snapshot_t *saved_main_snap = nullptr;
                std::vector<int32_t> saved_main_hist;
                int saved_main_pos = 0;
                bool saved_main_im_end = true;

                if (!prefix_hit) {
                    // Protect a large active session from short background requests (e.g. title generation)
                    if (cur_pos >= 512 && n_prompt < cur_pos / 2) {
                        saved_main_snap = q4_engine_save_state(eng, cur_pos);
                        if (saved_main_snap) {
                            ephemeral_guard = true;
                            saved_main_pos = cur_pos;
                            saved_main_im_end = last_turn_ended_with_im_end;
                            saved_main_hist.assign(history.begin(), history.begin() + cur_pos);
                        }
                    }

                    // Check if a brand-new chat matches our cached system+tools prefix snapshot
                    if (!ephemeral_guard && sys_snap && !sys_toks.empty() && (int)sys_toks.size() < n_prompt) {
                        bool match = true;
                        for (size_t i = 0; i < sys_toks.size(); ++i) {
                            if (sys_toks[i] != turn_toks[i]) { match = false; break; }
                        }
                        if (match && q4_engine_load_state(eng, sys_snap) == 0) {
                            sys_hit = true;
                            for (size_t i = 0; i < sys_toks.size(); ++i) history[i] = sys_toks[i];
                            cur_pos = (int)sys_toks.size();
                            last_turn_ended_with_im_end = true;
                        }
                    }

                    if (!sys_hit) {
                        q4_engine_reset(eng);
                        cur_pos = 0;
                        last_turn_ended_with_im_end = true;
                    }
                }

                // If this is a fresh large prompt with a <|im_start|>system...<|im_end|>\n block,
                // prefill the system+tools block first and cache its snapshot for future new chats!
                int sys_cache_len = 0;
                if (!prefix_hit && !sys_hit && !ephemeral_guard && n_prompt >= 1024 &&
                    full_prompt.compare(0, 18, "<|im_start|>system") == 0) {
                    size_t sys_end = full_prompt.find("<|im_end|>\n");
                    if (sys_end != std::string::npos) {
                        std::string sys_str = full_prompt.substr(0, sys_end + 11);
                        std::vector<int32_t> tmp_sys((size_t)n_prompt, 0);
                        int ns = q4_tokenizer_encode(tok, sys_str.c_str(), tmp_sys.data(), n_prompt - 1);
                        if (ns >= 512 && ns < n_prompt) {
                            bool exact = true;
                            for (int i = 0; i < ns; ++i) {
                                if (tmp_sys[(size_t)i] != turn_toks[(size_t)i]) { exact = false; break; }
                            }
                            if (exact) sys_cache_len = ns;
                        }
                    }
                }

                int delta_start = cur_pos;
                int n_delta = n_prompt - delta_start;
                int32_t prev1 = (cur_pos >= 1) ? history[(size_t)(cur_pos - 1)] : -1;
                int32_t prev2 = (cur_pos >= 2) ? history[(size_t)(cur_pos - 2)] : -1;

                q4_gen_params_t gp = {
                    .temperature    = (float)temp_d,
                    .top_p          = (float)top_p_d,
                    .top_k          = (int)top_k_d,
                    .max_new_tokens = max_new,
                    .max_ctx        = max_ctx,
                    .seed           = rng
                };

                char cmpl_id[64];
                long long created_ts = (long long)time(NULL);
                snprintf(cmpl_id, sizeof(cmpl_id), "chatcmpl-%lld-%u", created_ts, (unsigned)(rng & 0xFFFFu));

                if (stream) {
                    const char *sse_hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache, no-transform\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "X-Accel-Buffering: no\r\n"
                        "Connection: close\r\n\r\n";
                    if (!send_all(cfd, sse_hdr, strlen(sse_hdr))) {
                        close(cfd);
                        continue;
                    }
                }

                double t_pf0 = srv_now_ms();
                const float *logits = nullptr;
                if (sys_cache_len > 0) {
                    q4_engine_prefill(eng, turn_toks.data(), sys_cache_len, 0, -1, -1);
                    for (int i = 0; i < sys_cache_len; ++i) history[(size_t)i] = turn_toks[(size_t)i];
                    cur_pos = sys_cache_len;
                    if (sys_snap) q4_engine_free_state(sys_snap);
                    sys_snap = q4_engine_save_state(eng, sys_cache_len);
                    sys_toks.assign(turn_toks.begin(), turn_toks.begin() + sys_cache_len);
                    srv_timestamp(ts_buf, sizeof(ts_buf));
                    printf("[%s] [req #%llu] cached system+tools prefix snapshot (%d tok)\n",
                           ts_buf, (unsigned long long)req_id, sys_cache_len);
                    fflush(stdout);
                    int rem_pf = n_prompt - sys_cache_len;
                    int32_t sp1 = history[(size_t)(sys_cache_len - 1)];
                    int32_t sp2 = history[(size_t)(sys_cache_len - 2)];
                    logits = q4_engine_prefill(eng, turn_toks.data() + sys_cache_len, rem_pf, sys_cache_len, sp1, sp2);
                    for (int i = 0; i < rem_pf; ++i) history[(size_t)(sys_cache_len + i)] = turn_toks[(size_t)(sys_cache_len + i)];
                    cur_pos = n_prompt;
                } else {
                    logits = q4_engine_prefill(eng, turn_toks.data() + delta_start, n_delta, cur_pos, prev1, prev2);
                    for (int i = 0; i < n_delta; ++i) history[(size_t)(cur_pos + i)] = turn_toks[(size_t)(delta_start + i)];
                    cur_pos += n_delta;
                }
                double pf_ms = srv_now_ms() - t_pf0;
                double pf_tps = (pf_ms > 0.01) ? ((double)n_delta / (pf_ms * 1e-3)) : 0.0;
                if (prefix_hit || sys_hit) metrics.prefix_cache_hits_total++;
                const char *pf_tag = prefix_hit ? "cache-hit" : (sys_hit ? "sys-cache-hit" : (ephemeral_guard ? "ephemeral" : "fresh"));
                srv_timestamp(ts_buf, sizeof(ts_buf));
                printf("[%s] [req #%llu] prefill %s %d/%d tok in %.1f ms (%.1f tok/s) -> serving...\n",
                       ts_buf, (unsigned long long)req_id, pf_tag,
                       n_delta, n_prompt, pf_ms, pf_tps);
                fflush(stdout);

                double t_dec0 = srv_now_ms();
                int n_gen = 0;
                bool client_ok = true;
                bool finished = false;
                bool hit_length = false;
                last_turn_ended_with_im_end = false;
                q4_spec_stats_t sstats;
                memset(&sstats, 0, sizeof(sstats));

                std::string utf8_pending;
                std::string text_accum;
                std::string pending_visible;
                std::string tool_buf;
                bool in_tool_call = false;
                float saved_fsd_gap = q4_engine_get_fsd_gap(eng);
                // Keep 100% lossless target verification for agentic tool-calling requests so
                // relaxed FSD can never nudge <tool_call> decisions into prose loops!
                if (has_req_tools && saved_fsd_gap > 0.0f) q4_engine_set_fsd_gap(eng, 0.0f);
                int spec_k_draft = (!has_req_tools && saved_fsd_gap > 0.0f) ? 7 : 5;
                std::vector<ParsedToolCall> tool_calls;
                char piece[512];

                auto send_sse_chunk = [&](const std::string &delta_json, const char *finish_reason, bool with_usage) -> bool {
                    std::string ev = "data: {\"id\":\"";
                    ev += cmpl_id;
                    ev += "\",\"object\":\"chat.completion.chunk\",\"created\":";
                    ev += std::to_string(created_ts);
                    ev += ",\"model\":\"";
                    json_append_escaped(ev, req_model.data(), req_model.size());
                    ev += "\",\"choices\":[{\"index\":0,\"delta\":";
                    ev += delta_json;
                    ev += ",\"finish_reason\":";
                    if (finish_reason) {
                        ev += "\"";
                        ev += finish_reason;
                        ev += "\"";
                    } else {
                        ev += "null";
                    }
                    ev += "}]";
                    if (with_usage) {
                        char ubuf[160];
                        snprintf(ubuf, sizeof(ubuf),
                                 ",\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}",
                                 n_prompt, n_gen, n_prompt + n_gen);
                        ev += ubuf;
                    }
                    ev += "}\n\n";
                    if (!send_all(cfd, ev.data(), ev.size())) {
                        client_ok = false;
                        return false;
                    }
                    return true;
                };

                if (stream) {
                    send_sse_chunk("{\"role\":\"assistant\",\"content\":\"\"}", NULL, false);
                }

                auto emit_visible_text = [&](const std::string &txt) -> bool {
                    if (txt.empty()) return true;
                    text_accum += txt;
                    // General anti-repetition loop guard: detects repeated phrases/paragraphs of ANY length (24..800 chars)
                    if (text_accum.size() >= 64) {
                        size_t n = text_accum.size();
                        const size_t key_len = 24;
                        std::string tail_key = text_accum.substr(n - key_len);
                        size_t prev = text_accum.rfind(tail_key, n - key_len - 1);
                        if (prev != std::string::npos) {
                            size_t pat = (n - key_len) - prev;
                            if (pat >= 24 && pat <= 800 && n >= pat * 2 + 16) {
                                if (text_accum.compare(n - pat, pat, text_accum, n - 2 * pat, pat) == 0) {
                                    // Stop cleanly on 2nd exact full-paragraph repeat (>=80 chars) or 3rd short repeat
                                    if (pat >= 80 || (n >= pat * 3 && text_accum.compare(n - pat, pat, text_accum, n - 3 * pat, pat) == 0)) {
                                        finished = true;
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                    if (!stream) return true;
                    std::string dj = "{\"content\":\"";
                    json_append_escaped(dj, txt.data(), txt.size());
                    dj += "\"}";
                    return send_sse_chunk(dj, NULL, false);
                };

                auto emit_tool_call_sse = [&](const ParsedToolCall &tc, int tc_index) -> bool {
                    if (!stream) return true;
                    std::string dj = "{\"tool_calls\":[{\"index\":";
                    dj += std::to_string(tc_index);
                    dj += ",\"id\":\"";
                    json_append_escaped(dj, tc.id.data(), tc.id.size());
                    dj += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                    json_append_escaped(dj, tc.name.data(), tc.name.size());
                    dj += "\",\"arguments\":\"";
                    json_append_escaped(dj, tc.arguments.data(), tc.arguments.size());
                    dj += "\"}}]}";
                    return send_sse_chunk(dj, NULL, false);
                };

                const std::string tc_open  = "<tool_call>";
                const std::string tc_close = "</tool_call>";

                auto process_decoded_str = [&](const std::string &chunk) -> bool {
                    pending_visible += chunk;
                    // Check custom stop sequences
                    for (const auto &ss : stop_seqs) {
                        size_t sp = pending_visible.find(ss);
                        if (sp != std::string::npos) {
                            if (!in_tool_call && sp > 0) emit_visible_text(pending_visible.substr(0, sp));
                            pending_visible.clear();
                            finished = true;
                            return false;
                        }
                    }

                    for (;;) {
                        if (!in_tool_call) {
                            size_t op = pending_visible.find(tc_open);
                            if (op != std::string::npos) {
                                if (op > 0) {
                                    if (!emit_visible_text(pending_visible.substr(0, op))) return false;
                                }
                                pending_visible.erase(0, op + tc_open.size());
                                in_tool_call = true;
                                if (saved_fsd_gap > 0.0f) q4_engine_set_fsd_gap(eng, 0.0f); // 100% strict inside <tool_call>
                                tool_buf.clear();
                                continue;
                            }
                            // Hold back a short suffix if it might be the start of "<tool_call>"
                            size_t keep = 0;
                            size_t max_k = std::min(pending_visible.size(), tc_open.size() - 1);
                            for (size_t k = max_k; k > 0; --k) {
                                if (pending_visible.compare(pending_visible.size() - k, k, tc_open, 0, k) == 0) {
                                    keep = k;
                                    break;
                                }
                            }
                            if (pending_visible.size() > keep) {
                                size_t emit_n = pending_visible.size() - keep;
                                // If we already parsed a tool call, stop immediately if the model starts
                                // generating non-whitespace prose instead of another <tool_call>.
                                if (!tool_calls.empty()) {
                                    bool has_non_ws = false;
                                    for (size_t k = 0; k < emit_n; ++k) {
                                        if (!isspace((unsigned char)pending_visible[k])) { has_non_ws = true; break; }
                                    }
                                    if (has_non_ws) {
                                        pending_visible.clear();
                                        finished = true;
                                        return false;
                                    }
                                    pending_visible.erase(0, emit_n);
                                    break;
                                }
                                if (!emit_visible_text(pending_visible.substr(0, emit_n))) return false;
                                pending_visible.erase(0, emit_n);
                            }
                            break;
                        } else {
                            size_t cp = pending_visible.find(tc_close);
                            if (cp != std::string::npos) {
                                tool_buf += pending_visible.substr(0, cp);
                                pending_visible.erase(0, cp + tc_close.size());
                                in_tool_call = false;
                                if (!has_req_tools && saved_fsd_gap > 0.0f) q4_engine_set_fsd_gap(eng, saved_fsd_gap);
                                ParsedToolCall ptc;
                                if (parse_qwen_tool_call(tool_buf, (int)tool_calls.size(), ptc)) {
                                    int tc_idx = (int)tool_calls.size();
                                    tool_calls.push_back(ptc);
                                    srv_timestamp(ts_buf, sizeof(ts_buf));
                                    std::string arg_prev = ptc.arguments.size() > 80 ? (ptc.arguments.substr(0, 80) + "...") : ptc.arguments;
                                    printf("[%s] [req #%llu] tool_call #%d: %s(%s)\n",
                                           ts_buf, (unsigned long long)req_id, tc_idx, ptc.name.c_str(), arg_prev.c_str());
                                    fflush(stdout);
                                    if (!emit_tool_call_sse(ptc, tc_idx)) return false;
                                } else {
                                    // Malformed tool call fallback: emit raw text
                                    if (!emit_visible_text(tc_open + tool_buf + tc_close)) return false;
                                }
                                tool_buf.clear();
                                continue;
                            } else {
                                // Keep buffering tool call JSON until </tool_call>
                                if (pending_visible.size() > tc_close.size()) {
                                    size_t move_n = pending_visible.size() - tc_close.size();
                                    tool_buf += pending_visible.substr(0, move_n);
                                    pending_visible.erase(0, move_n);
                                }
                                break;
                            }
                        }
                    }
                    return true;
                };

                auto handle_oai_token = [&](int32_t tid) -> bool {
                    int plen = q4_tokenizer_decode_token(tok, tid, piece, sizeof(piece));
                    if (plen > 0) {
                        utf8_pending.append(piece, (size_t)plen);
                        size_t ready = utf8_complete_prefix_len(utf8_pending);
                        if (ready > 0) {
                            std::string chunk = utf8_pending.substr(0, ready);
                            utf8_pending.erase(0, ready);
                            return process_decoded_str(chunk);
                        }
                    }
                    return true;
                };

                int32_t first_id = (gp.temperature <= 1e-5f || gp.top_k == 1)
                    ? q4_engine_greedy_token(eng)
                    : q4_sample_token(logits, &gp, &rng);
                history[(size_t)cur_pos] = first_id;
                n_gen++;

                if (first_id == (int32_t)tok->eos_id || first_id == tok->id_im_end || first_id == tok->id_endoftext) {
                    last_turn_ended_with_im_end = true;
                    finished = true;
                } else {
                    handle_oai_token(first_id);
                }

                while (!finished && client_ok && n_gen < gp.max_new_tokens && cur_pos + 1 < max_ctx) {
                    int rem = gp.max_new_tokens - n_gen;
                    int kd = (spec_k_draft < rem) ? spec_k_draft : rem;
                    int32_t emitted[Q4_SPEC_MAX_B];
                    int n_emit = q4_engine_spec_step_limited(eng, history.data(), cur_pos, &gp, &rng, kd, 2, rem, emitted, &sstats);
                    int prev_pos = cur_pos;
                    cur_pos += n_emit;
                    for (int j = 0; j < n_emit && n_gen < gp.max_new_tokens; ++j) {
                        int32_t nt = emitted[j];
                        history[(size_t)(prev_pos + 1 + j)] = nt;
                        n_gen++;
                        if (nt == (int32_t)tok->eos_id || nt == tok->id_im_end || nt == tok->id_endoftext) {
                            last_turn_ended_with_im_end = true;
                            finished = true;
                            break;
                        }
                        if (!handle_oai_token(nt)) break;
                    }
                }
                if (!finished && n_gen >= gp.max_new_tokens) hit_length = true;

                // Advance final token so KV/GDN state is clean for next turn's prefix match
                if (cur_pos + 1 < max_ctx) {
                    int32_t p1 = (cur_pos >= 1) ? history[(size_t)(cur_pos - 1)] : -1;
                    int32_t p2 = (cur_pos >= 2) ? history[(size_t)(cur_pos - 2)] : -1;
                    q4_engine_forward_token(eng, history[(size_t)cur_pos], p1, p2, cur_pos, 0);
                    cur_pos++;
                }

                // If this was an ephemeral background request (e.g. OpenCode auto-title), restore main session!
                if (ephemeral_guard && saved_main_snap) {
                    q4_engine_load_state(eng, saved_main_snap);
                    q4_engine_free_state(saved_main_snap);
                    saved_main_snap = nullptr;
                    for (int i = 0; i < saved_main_pos; ++i) history[(size_t)i] = saved_main_hist[(size_t)i];
                    cur_pos = saved_main_pos;
                    last_turn_ended_with_im_end = saved_main_im_end;
                    srv_timestamp(ts_buf, sizeof(ts_buf));
                    printf("[%s] [req #%llu] restored main session KV/GDN cache (%d tok preserved!)\n",
                           ts_buf, (unsigned long long)req_id, cur_pos);
                    fflush(stdout);
                }

                // Always restore FSD gap after request completes (in case generation ended mid-<tool_call>)
                if (saved_fsd_gap > 0.0f) q4_engine_set_fsd_gap(eng, saved_fsd_gap);

                // Flush remaining UTF-8 / text buffer
                if (client_ok) {
                    if (!utf8_pending.empty()) {
                        process_decoded_str(utf8_pending);
                        utf8_pending.clear();
                    }
                    if (!pending_visible.empty()) {
                        if (in_tool_call) {
                            tool_buf += pending_visible;
                            emit_visible_text(tc_open + tool_buf);
                        } else {
                            emit_visible_text(pending_visible);
                        }
                        pending_visible.clear();
                    }
                }

                const char *finish_reason = !tool_calls.empty() ? "tool_calls" : (hit_length ? "length" : "stop");
                double dec_ms = srv_now_ms() - t_dec0;
                int dec_steps = (n_gen > 1) ? (n_gen - 1) : n_gen;
                double dec_tps = (dec_steps > 0 && dec_ms > 0.1) ? ((double)dec_steps / (dec_ms * 1e-3)) : 0.0;

                if (stream) {
                    if (client_ok) {
                        send_sse_chunk("{}", finish_reason, true);
                        const char *done = "data: [DONE]\n\n";
                        send_all(cfd, done, strlen(done));
                    }
                } else {
                    std::string resp = "{\"id\":\"";
                    resp += cmpl_id;
                    resp += "\",\"object\":\"chat.completion\",\"created\":";
                    resp += std::to_string(created_ts);
                    resp += ",\"model\":\"";
                    json_append_escaped(resp, req_model.data(), req_model.size());
                    resp += "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
                    if (text_accum.empty() && !tool_calls.empty()) {
                        resp += "null";
                    } else {
                        resp += "\"";
                        json_append_escaped(resp, text_accum.data(), text_accum.size());
                        resp += "\"";
                    }
                    if (!tool_calls.empty()) {
                        resp += ",\"tool_calls\":[";
                        for (size_t i = 0; i < tool_calls.size(); ++i) {
                            if (i > 0) resp += ",";
                            resp += "{\"id\":\"";
                            json_append_escaped(resp, tool_calls[i].id.data(), tool_calls[i].id.size());
                            resp += "\",\"type\":\"function\",\"function\":{\"name\":\"";
                            json_append_escaped(resp, tool_calls[i].name.data(), tool_calls[i].name.size());
                            resp += "\",\"arguments\":\"";
                            json_append_escaped(resp, tool_calls[i].arguments.data(), tool_calls[i].arguments.size());
                            resp += "\"}}";
                        }
                        resp += "]";
                    }
                    resp += "},\"finish_reason\":\"";
                    resp += finish_reason;
                    resp += "\"}],\"usage\":{\"prompt_tokens\":";
                    resp += std::to_string(n_prompt);
                    resp += ",\"completion_tokens\":";
                    resp += std::to_string(n_gen);
                    resp += ",\"total_tokens\":";
                    resp += std::to_string(n_prompt + n_gen);
                    resp += "}}";
                    send_http_response(cfd, 200, "OK", "application/json", resp.data(), resp.size());
                }

                double tok_step = sstats.n_steps > 0 ? (double)sstats.n_emitted / (double)sstats.n_steps : 1.0;
                double acc_ratio = sstats.n_proposed > 0 ? (double)sstats.n_accepted / (double)sstats.n_proposed : 0.0;
                metrics.requests_in_flight--;
                metrics.prompt_tokens_total     += (uint64_t)n_delta;
                metrics.completion_tokens_total += (uint64_t)dec_steps;
                metrics.tool_calls_total        += (uint64_t)tool_calls.size();
                metrics.last_prefill_tps         = pf_tps;
                metrics.last_decode_tps          = dec_tps;
                metrics.last_tok_per_step        = tok_step;
                metrics.last_spec_acc_ratio      = acc_ratio;
                metrics.last_prefill_ms          = pf_ms;
                metrics.last_decode_ms           = dec_ms;

                double r_gb_end = 0, g_gb_end = 0;
                q4_engine_memory_stats(eng, &r_gb_end, &g_gb_end);
                srv_timestamp(ts_buf, sizeof(ts_buf));
                printf("[%s] [req #%llu] done | decode %d tok in %.1f ms (%.2f tok/s, %.2f tok/step, acc=%.0f%%) | finish=%s tools=%zu | ctx=%d/%d | gpu=%.2f GB%s\n",
                       ts_buf, (unsigned long long)req_id, dec_steps, dec_ms, dec_tps, tok_step,
                       acc_ratio * 100.0, finish_reason, tool_calls.size(), cur_pos, max_ctx, g_gb_end,
                       client_ok ? "" : " [client-closed]");
                fflush(stdout);
            }
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/" || path == "/index.html")) {
            std::string html = read_file_string(web_html_path);
            if (html.empty()) {
                const char *nf = "<h1>Missing web/index.html</h1>";
                send_http_response(cfd, 404, "Not Found", "text/html; charset=utf-8", nf, strlen(nf));
            } else {
                send_http_response(cfd, 200, "OK", "text/html; charset=utf-8", html.data(), html.size());
            }
            close(cfd);
            continue;
        }

        if (method == "GET" && path == "/api/info") {
            double r_gb = 0, g_gb = 0, eng_ms = 0;
            uint64_t eng_reads = 0;
            q4_engine_memory_stats(eng, &r_gb, &g_gb);
            q4_engine_engram_stats(eng, &eng_reads, &eng_ms);
            char jbuf[512];
            int jlen = snprintf(jbuf, sizeof(jbuf),
                "{\"model\":\"Qwen4-35B-A3B (+ 20B Engram)\","
                "\"chip\":\"Apple M5 (Metal 4 NAX)\","
                "\"gpu_gb\":%.2f,\"rss_gb\":%.2f,"
                "\"ctx_used\":%d,\"ctx_max\":%d,"
                "\"engram_reads\":%llu,\"engram_ms\":%.1f}",
                g_gb, r_gb, cur_pos, max_ctx,
                (unsigned long long)eng_reads, eng_ms);
            send_http_response(cfd, 200, "OK", "application/json", jbuf, (size_t)jlen);
            close(cfd);
            continue;
        }

        if (method == "POST" && path == "/api/reset") {
            q4_engine_reset(eng);
            cur_pos = 0;
            last_turn_ended_with_im_end = true;
            const char *ok = "{\"ok\":true,\"ctx_used\":0}";
            send_http_response(cfd, 200, "OK", "application/json", ok, strlen(ok));
            printf("[server] Conversation reset (KV & GDN states cleared).\n");
            fflush(stdout);
            close(cfd);
            continue;
        }

        if (method == "POST" && path == "/api/chat") {
            std::string user_msg;
            if (!json_get_string(body, "message", user_msg) || user_msg.empty()) {
                const char *err = "{\"error\":\"Missing message\"}";
                send_http_response(cfd, 400, "Bad Request", "application/json", err, strlen(err));
                close(cfd);
                continue;
            }

            double temp_d = 0.0, top_p_d = 0.95, top_k_d = 20.0, max_tok_d = 512.0;
            bool think = false, do_reset = false;
            json_get_double(body, "temperature", temp_d);
            json_get_double(body, "top_p", top_p_d);
            json_get_double(body, "top_k", top_k_d);
            json_get_double(body, "max_tokens", max_tok_d);
            json_get_bool(body, "think", think);
            json_get_bool(body, "reset", do_reset);

            if (do_reset) {
                q4_engine_reset(eng);
                cur_pos = 0;
                last_turn_ended_with_im_end = true;
            }

            int max_new = (int)max_tok_d;
            if (max_new < 1) max_new = 1;
            if (max_new > max_ctx - 32) max_new = max_ctx - 32;

            q4_gen_params_t gp = {
                .temperature    = (float)temp_d,
                .top_p          = (float)top_p_d,
                .top_k          = (int)top_k_d,
                .max_new_tokens = max_new,
                .max_ctx        = max_ctx,
                .seed           = rng
            };

            // Build incremental Qwen4 chat turn prompt
            std::string turn_str;
            if (cur_pos > 0) {
                if (!last_turn_ended_with_im_end) turn_str += "<|im_end|>";
                turn_str += "\n";
            }
            turn_str += "<|im_start|>user\n";
            turn_str += user_msg;
            turn_str += "<|im_end|>\n<|im_start|>assistant\n";
            if (!think) {
                turn_str += "<think>\n\n</think>\n\n";
            }

            int n_turn = q4_tokenizer_encode(tok, turn_str.c_str(), turn_toks.data(), max_ctx - 1);
            if (n_turn <= 0) {
                const char *err = "{\"error\":\"Tokenization failed\"}";
                send_http_response(cfd, 400, "Bad Request", "application/json", err, strlen(err));
                close(cfd);
                continue;
            }

            // Auto-reset if context window would overflow
            if (cur_pos + n_turn + 8 >= max_ctx) {
                q4_engine_reset(eng);
                cur_pos = 0;
                last_turn_ended_with_im_end = true;
                turn_str = "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
                if (!think) turn_str += "<think>\n\n</think>\n\n";
                n_turn = q4_tokenizer_encode(tok, turn_str.c_str(), turn_toks.data(), max_ctx - 1);
            }

            // Begin SSE stream immediately
            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache, no-transform\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "X-Accel-Buffering: no\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(cfd, sse_hdr, strlen(sse_hdr))) {
                close(cfd);
                continue;
            }

            int32_t prev1 = (cur_pos >= 1) ? history[(size_t)(cur_pos - 1)] : -1;
            int32_t prev2 = (cur_pos >= 2) ? history[(size_t)(cur_pos - 2)] : -1;

            uint64_t eng_r0 = 0, eng_r1 = 0;
            double eng_m0 = 0, eng_m1 = 0;
            q4_engine_engram_stats(eng, &eng_r0, &eng_m0);

            // 1. Batched M5 NAX Prefill of the new turn
            double t_pf0 = srv_now_ms();
            const float *logits = q4_engine_prefill(eng, turn_toks.data(), n_turn, cur_pos, prev1, prev2);
            double pf_ms = srv_now_ms() - t_pf0;
            double pf_tps = (pf_ms > 0.01) ? ((double)n_turn / (pf_ms * 1e-3)) : 0.0;

            for (int i = 0; i < n_turn; ++i) history[(size_t)(cur_pos + i)] = turn_toks[(size_t)i];
            cur_pos += n_turn;

            {
                char ev[256];
                int elen = snprintf(ev, sizeof(ev),
                    "data: {\"type\":\"prefill\",\"tokens\":%d,\"ms\":%.1f,\"tps\":%.1f,\"ctx_used\":%d}\n\n",
                    n_turn, pf_ms, pf_tps, cur_pos);
                send_all(cfd, ev, (size_t)elen);
            }

            // 2. Streaming Lossless Hybrid Speculative Decode (N-gram + Native Qwen4 blk.40 MTP!)
            double t_dec0 = srv_now_ms();
            int n_gen = 0;
            bool client_ok = true;
            last_turn_ended_with_im_end = false;
            q4_spec_stats_t sstats;
            memset(&sstats, 0, sizeof(sstats));

            std::string utf8_pending;
            char piece[512];

            auto emit_sse_token = [&](int32_t tid) -> bool {
                int plen = q4_tokenizer_decode_token(tok, tid, piece, sizeof(piece));
                if (plen > 0) {
                    utf8_pending.append(piece, (size_t)plen);
                    size_t ready = utf8_complete_prefix_len(utf8_pending);
                    if (ready > 0) {
                        double elapsed_ms = srv_now_ms() - t_dec0;
                        double live_tps = (n_gen > 1 && elapsed_ms > 1.0)
                            ? ((double)(n_gen - 1) / (elapsed_ms * 1e-3)) : 0.0;

                        std::string ev = "data: {\"type\":\"token\",\"text\":\"";
                        json_append_escaped(ev, utf8_pending.data(), ready);
                        char tail[128];
                        snprintf(tail, sizeof(tail), "\",\"gen_tokens\":%d,\"decode_tps\":%.2f}\n\n",
                                 n_gen, live_tps);
                        ev += tail;
                        utf8_pending.erase(0, ready);

                        if (!send_all(cfd, ev.data(), ev.size())) {
                            client_ok = false;
                            return false;
                        }
                    }
                }
                return true;
            };

            // First token comes directly from prefill logits
            int32_t first_id = (gp.temperature <= 1e-5f || gp.top_k == 1)
                ? q4_engine_greedy_token(eng)
                : q4_sample_token(logits, &gp, &rng);
            history[(size_t)cur_pos] = first_id;
            n_gen++;

            bool finished = false;
            if (first_id == (int32_t)tok->eos_id || first_id == tok->id_im_end || first_id == tok->id_endoftext) {
                last_turn_ended_with_im_end = true;
                finished = true;
            } else {
                emit_sse_token(first_id);
            }

            while (!finished && client_ok && n_gen < gp.max_new_tokens && cur_pos + 1 < max_ctx) {
                int rem = gp.max_new_tokens - n_gen;
                int kd = (5 < rem) ? 5 : rem;
                int32_t emitted[Q4_SPEC_MAX_B];
                int n_emit = q4_engine_spec_step_limited(eng, history.data(), cur_pos, &gp, &rng, kd, 2, rem, emitted, &sstats);
                int prev_pos = cur_pos;
                cur_pos += n_emit;
                for (int j = 0; j < n_emit && n_gen < gp.max_new_tokens; ++j) {
                    int32_t nt = emitted[j];
                    history[(size_t)(prev_pos + 1 + j)] = nt;
                    n_gen++;
                    if (nt == (int32_t)tok->eos_id || nt == tok->id_im_end || nt == tok->id_endoftext) {
                        last_turn_ended_with_im_end = true;
                        finished = true;
                        break;
                    }
                    if (!emit_sse_token(nt)) break;
                }
            }

            // Advance final un-forwarded token at history[cur_pos] so next turn starts cleanly
            if (cur_pos + 1 < max_ctx) {
                int32_t p1 = (cur_pos >= 1) ? history[(size_t)(cur_pos - 1)] : -1;
                int32_t p2 = (cur_pos >= 2) ? history[(size_t)(cur_pos - 2)] : -1;
                q4_engine_forward_token(eng, history[(size_t)cur_pos], p1, p2, cur_pos, 0);
                cur_pos++;
            }

            // Flush any remaining UTF-8 bytes
            if (client_ok && !utf8_pending.empty()) {
                std::string ev = "data: {\"type\":\"token\",\"text\":\"";
                json_append_escaped(ev, utf8_pending.data(), utf8_pending.size());
                ev += "\"}\n\n";
                send_all(cfd, ev.data(), ev.size());
            }

            double dec_ms = srv_now_ms() - t_dec0;
            int dec_steps = (n_gen > 1) ? (n_gen - 1) : n_gen;
            double dec_tps = (dec_steps > 0 && dec_ms > 0.1) ? ((double)dec_steps / (dec_ms * 1e-3)) : 0.0;

            double r_gb = 0, g_gb = 0;
            q4_engine_memory_stats(eng, &r_gb, &g_gb);
            q4_engine_engram_stats(eng, &eng_r1, &eng_m1);

            if (client_ok) {
                char done_ev[512];
                int dlen = snprintf(done_ev, sizeof(done_ev),
                    "data: {\"type\":\"done\","
                    "\"prefill_tokens\":%d,\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,"
                    "\"decode_tokens\":%d,\"decode_ms\":%.1f,\"decode_tps\":%.2f,"
                    "\"ctx_used\":%d,\"ctx_max\":%d,"
                    "\"gpu_gb\":%.2f,\"rss_gb\":%.2f,"
                    "\"engram_reads\":%llu,\"engram_ms\":%.1f}\n\n",
                    n_turn, pf_ms, pf_tps,
                    dec_steps, dec_ms, dec_tps,
                    cur_pos, max_ctx,
                    g_gb, r_gb,
                    (unsigned long long)(eng_r1 - eng_r0), eng_m1 - eng_m0);
                send_all(cfd, done_ev, (size_t)dlen);
            }

            metrics.requests_chat_total++;
            metrics.prompt_tokens_total     += (uint64_t)n_turn;
            metrics.completion_tokens_total += (uint64_t)dec_steps;
            metrics.last_prefill_tps         = pf_tps;
            metrics.last_decode_tps          = dec_tps;
            metrics.last_tok_per_step        = sstats.n_steps > 0 ? (double)sstats.n_emitted / (double)sstats.n_steps : 1.0;
            metrics.last_spec_acc_ratio      = sstats.n_proposed > 0 ? (double)sstats.n_accepted / (double)sstats.n_proposed : 0.0;
            metrics.last_prefill_ms          = pf_ms;
            metrics.last_decode_ms           = dec_ms;

            srv_timestamp(ts_buf, sizeof(ts_buf));
            printf("[%s] [chat] prefill %d tok (%.1f tok/s) | decode %d tok (%.2f tok/s, %.2f tok/step) | ctx %d/%d%s\n",
                   ts_buf, n_turn, pf_tps, dec_steps, dec_tps,
                   sstats.n_steps > 0 ? (double)sstats.n_emitted / (double)sstats.n_steps : 1.0,
                   cur_pos, max_ctx,
                   client_ok ? "" : " [stopped]");
            fflush(stdout);
            close(cfd);
            continue;
        }

        const char *nf = "{\"error\":\"Not found\"}";
        send_http_response(cfd, 404, "Not Found", "application/json", nf, strlen(nf));
        close(cfd);
    }

    close(sfd);
    return 0;
}
