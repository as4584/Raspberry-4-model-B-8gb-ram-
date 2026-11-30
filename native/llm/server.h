/* server.h - llama.cpp-compatible /completion HTTP server for pigpt (any model behind srv_model). */
#ifndef PIGPT_SERVER_H
#define PIGPT_SERVER_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    void *m;
    uint32_t ctx;
    uint32_t *pos;                                            /* KV position; the prompt cache rewinds it */
    const float *(*prefill)(void *m, const int *toks, uint32_t n); /* logits of the last token */
    const float *(*step)(void *m, int tok);                   /* one decode step, logits */
    int (*pick)(void *m, const float *logits);                /* greedy next token */
    void (*reset_stats)(void *m);
    int (*describe)(void *m, char *buf, size_t cap);          /* per-token timing summary for the log (optional) */
} srv_model;

typedef struct {
    srv_model mdl;
    void *tok;
    int (*encode)(void *tok, const char *text, int *out, int max);
    int (*piece)(void *tok, int id, char *buf, int cap); /* bytes written */
    int (*is_eog)(void *tok, int id);
    int *cached; /* tokens currently in the KV cache (prompt cache) */
    uint32_t n_cached;
} srv_ctx;

int pigpt_serve(srv_ctx *c, const char *host, int port);

#endif
