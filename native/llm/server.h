/* server.h - llama.cpp-compatible /completion HTTP server for pigpt. */
#ifndef PIGPT_SERVER_H
#define PIGPT_SERVER_H

#include "qwen.h"

typedef struct {
    qwen *m;
    void *tok;
    int (*encode)(void *tok, const char *text, int *out, int max);
    int (*piece)(void *tok, int id, char *buf, int cap); /* bytes written */
    int (*is_eog)(void *tok, int id);
    int *cached; /* tokens currently in the KV cache (prompt cache) */
    uint32_t n_cached;
} srv_ctx;

int pigpt_serve(srv_ctx *c, const char *host, int port);

#endif
