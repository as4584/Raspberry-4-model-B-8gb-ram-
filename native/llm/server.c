/* server.c - minimal llama.cpp-compatible HTTP server for pigpt (single slot, loopback).
 *
 *   POST /completion  {"prompt": "...", "n_predict": 48, "stop": ["..."], "stream": false}
 *   GET  /health
 *
 * Prompt caching is always on: the KV cache keeps the tokens of the previous request, and a new
 * prompt only prefills what follows the longest common prefix (the business prompt and the
 * earlier turns of a call cost nothing). Greedy decoding; "temperature" etc. are accepted and
 * ignored. With "stream": true the reply is Server-Sent Events, one chunk per token, as
 * llama-server sends them.
 */
#include "server.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

/* ---------- tiny JSON helpers (just what /completion needs) ---------- */

static const char *skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
        p++;
    return p;
}

/* parse a JSON string at p (pointing at the opening quote) into out; returns end or NULL */
static const char *parse_str(const char *p, char *out, size_t cap)
{
    if (*p != '"')
        return NULL;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        unsigned c = (unsigned char)*p++;
        if (c == '\\') {
            char e = *p++;
            switch (e) {
            case 'n': c = '\n'; break;
            case 't': c = '\t'; break;
            case 'r': c = '\r'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'u': {
                unsigned cp = 0;
                for (int i = 0; i < 4; i++) {
                    char h = *p++;
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    else return NULL;
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') { /* surrogate pair */
                    unsigned lo = 0;
                    p += 2;
                    for (int i = 0; i < 4; i++) {
                        char h = *p++;
                        lo <<= 4;
                        if (h >= '0' && h <= '9') lo |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') lo |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') lo |= (unsigned)(h - 'A' + 10);
                    }
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                char tmp[4];
                int k = 0;
                if (cp < 0x80) tmp[k++] = (char)cp;
                else if (cp < 0x800) { tmp[k++] = (char)(0xC0 | (cp >> 6)); tmp[k++] = (char)(0x80 | (cp & 63)); }
                else if (cp < 0x10000) { tmp[k++] = (char)(0xE0 | (cp >> 12)); tmp[k++] = (char)(0x80 | ((cp >> 6) & 63)); tmp[k++] = (char)(0x80 | (cp & 63)); }
                else { tmp[k++] = (char)(0xF0 | (cp >> 18)); tmp[k++] = (char)(0x80 | ((cp >> 12) & 63)); tmp[k++] = (char)(0x80 | ((cp >> 6) & 63)); tmp[k++] = (char)(0x80 | (cp & 63)); }
                for (int i = 0; i < k && n + 1 < cap; i++)
                    out[n++] = tmp[i];
                continue;
            }
            default: c = (unsigned char)e; break;
            }
        }
        if (n + 1 < cap)
            out[n++] = (char)c;
    }
    if (*p != '"')
        return NULL;
    out[n] = 0;
    return p + 1;
}

/* find "key": in a flat-ish JSON object; returns pointer to the value or NULL */
static const char *find_key(const char *json, const char *key)
{
    size_t kl = strlen(key);
    for (const char *p = json; (p = strchr(p, '"')); p++) {
        if (!strncmp(p + 1, key, kl) && p[1 + kl] == '"') {
            const char *q = skip_ws(p + 2 + kl);
            if (*q == ':')
                return skip_ws(q + 1);
        }
    }
    return NULL;
}

static void json_escape(const char *s, size_t n, char *out, size_t cap)
{
    size_t k = 0;
    for (size_t i = 0; i < n && k + 7 < cap; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            out[k++] = '\\';
            out[k++] = (char)c;
        } else if (c == '\n') {
            out[k++] = '\\';
            out[k++] = 'n';
        } else if (c == '\r') {
            out[k++] = '\\';
            out[k++] = 'r';
        } else if (c == '\t') {
            out[k++] = '\\';
            out[k++] = 't';
        } else if (c < 0x20) {
            k += (size_t)snprintf(out + k, cap - k, "\\u%04x", c);
        } else
            out[k++] = (char)c;
    }
    out[k] = 0;
}

/* ---------- HTTP ---------- */

static int send_all(int fd, const char *b, size_t n)
{
    while (n) {
        ssize_t w = send(fd, b, n, MSG_NOSIGNAL);
        if (w <= 0)
            return -1;
        b += w;
        n -= (size_t)w;
    }
    return 0;
}

static void reply(int fd, int code, const char *ctype, const char *body)
{
    char head[256];
    int hl = snprintf(head, sizeof head,
                      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code,
                      code == 200 ? "OK" : code == 404 ? "Not Found" : "Bad Request", ctype, strlen(body));
    send_all(fd, head, (size_t)hl);
    send_all(fd, body, strlen(body));
}

static int read_request(int fd, char *buf, size_t cap, char **body)
{
    size_t n = 0;
    long clen = -1;
    char *hdr_end = NULL;
    while (n + 1 < cap) {
        ssize_t r = recv(fd, buf + n, cap - 1 - n, 0);
        if (r <= 0)
            return -1;
        n += (size_t)r;
        buf[n] = 0;
        if (!hdr_end && (hdr_end = strstr(buf, "\r\n\r\n"))) {
            const char *cl = strcasestr(buf, "Content-Length:");
            clen = cl && cl < hdr_end ? strtol(cl + 15, NULL, 10) : 0;
        }
        if (hdr_end && (long)(n - (size_t)(hdr_end + 4 - buf)) >= clen)
            break;
    }
    if (!hdr_end)
        return -1;
    *body = hdr_end + 4;
    return 0;
}

int pigpt_serve(srv_ctx *c, const char *host, int port)
{
    int ls = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    inet_pton(AF_INET, host, &a.sin_addr);
    if (bind(ls, (struct sockaddr *)&a, sizeof a) || listen(ls, 8)) {
        fprintf(stderr, "bind %s:%d failed: %s\n", host, port, strerror(errno));
        return 1;
    }
    fprintf(stderr, "pigpt serving on http://%s:%d (POST /completion, GET /health)\n", host, port);
    static char req[1 << 20], prompt[1 << 19], stops[8][128], piece[512], esc[4096], out[1 << 17];
    static int toks[8192];
    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0)
            continue;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        char *body;
        if (read_request(fd, req, sizeof req, &body)) {
            close(fd);
            continue;
        }
        if (!strncmp(req, "GET /health", 11)) {
            reply(fd, 200, "application/json", "{\"status\":\"ok\"}");
            close(fd);
            continue;
        }
        if (strncmp(req, "POST /completion", 16)) {
            reply(fd, 404, "application/json", "{\"error\":\"not found\"}");
            close(fd);
            continue;
        }
        const char *v = find_key(body, "prompt");
        if (!v || !parse_str(v, prompt, sizeof prompt)) {
            reply(fd, 400, "application/json", "{\"error\":\"prompt must be a string\"}");
            close(fd);
            continue;
        }
        int n_predict = 64, stream = 0, nstop = 0;
        if ((v = find_key(body, "n_predict")))
            n_predict = atoi(v);
        if (n_predict < 0 || n_predict > 1024)
            n_predict = 1024;
        if ((v = find_key(body, "stream")))
            stream = !strncmp(v, "true", 4);
        if ((v = find_key(body, "stop")) && *v == '[') {
            v = skip_ws(v + 1);
            while (*v == '"' && nstop < 8) {
                const char *e = parse_str(v, stops[nstop], sizeof stops[nstop]);
                if (!e)
                    break;
                if (stops[nstop][0])
                    nstop++;
                v = skip_ws(e);
                if (*v == ',')
                    v = skip_ws(v + 1);
            }
        }
        uint64_t t0 = v3d_now_ns();
        int nt = c->encode(c->tok, prompt, toks, 8192);
        if (nt <= 0 || (uint32_t)nt + (uint32_t)n_predict >= c->m->ctx) {
            reply(fd, 400, "application/json", "{\"error\":\"prompt too long for the context\"}");
            close(fd);
            continue;
        }
        /* prompt cache: keep the common prefix (always re-feed at least the last prompt token) */
        uint32_t keep = 0;
        while (keep < c->n_cached && keep < (uint32_t)nt - 1 && c->cached[keep] == toks[keep])
            keep++;
        c->m->pos = keep;
        memset(&c->m->st, 0, sizeof c->m->st);
        const float *lg = qwen_prefill(c->m, toks + keep, (uint32_t)nt - keep);
        memcpy(c->cached, toks, (size_t)nt * sizeof *toks);
        c->n_cached = (uint32_t)nt;
        uint64_t t1 = v3d_now_ns();
        qwen_stats pre = c->m->st;
        memset(&c->m->st, 0, sizeof c->m->st);
        if (stream) {
            const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                            "Connection: close\r\n\r\n";
            send_all(fd, h, strlen(h));
        }
        size_t olen = 0;
        int produced = 0, stopped_word = 0, eos = 0;
        uint64_t tfirst = 0;
        while (lg && produced < n_predict) {
            int next = qwen_pick(c->m, lg, 16);
            if (!tfirst)
                tfirst = v3d_now_ns();
            if (c->is_eog(c->tok, next)) {
                eos = 1;
                break;
            }
            int pl = c->piece(c->tok, next, piece, sizeof piece - 1);
            if (pl < 0)
                pl = 0;
            if (olen + (size_t)pl < sizeof out - 1) {
                memcpy(out + olen, piece, (size_t)pl);
                olen += (size_t)pl;
                out[olen] = 0;
            }
            produced++;
            for (int k = 0; k < nstop; k++) {
                char *hit = strstr(out, stops[k]);
                if (hit) {
                    olen = (size_t)(hit - out);
                    out[olen] = 0;
                    stopped_word = 1;
                }
            }
            if (stream && !stopped_word && pl) {
                json_escape(piece, (size_t)pl, esc, sizeof esc);
                char chunk[4400];
                int cl = snprintf(chunk, sizeof chunk, "data: {\"content\":\"%s\",\"stop\":false}\n\n", esc);
                if (send_all(fd, chunk, (size_t)cl))
                    break;
            }
            if (stopped_word)
                break;
            c->cached[c->n_cached++] = next;
            lg = qwen_step(c->m, next, 1);
        }
        uint64_t t2 = v3d_now_ns();
        double pms = (t1 - t0) / 1e6, gms = (t2 - t1) / 1e6;
        static char js[1 << 18];
        json_escape(out, olen, js, sizeof js);
        char *resp = malloc(strlen(js) + 1024);
        sprintf(resp,
                "{\"content\":\"%s\",\"stop\":true,\"stopped_eos\":%s,\"stopped_word\":%s,\"tokens_predicted\":%d,"
                "\"tokens_evaluated\":%d,\"tokens_cached\":%u,\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.2f,"
                "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"first_token_ms\":%.2f}}",
                stream ? "" : js, eos ? "true" : "false", stopped_word ? "true" : "false", produced, nt, keep,
                nt - (int)keep, pms, produced, gms, tfirst ? (tfirst - t0) / 1e6 : 0.0);
        if (stream) {
            char *chunk = malloc(strlen(resp) + 16);
            int cl = sprintf(chunk, "data: %s\n\n", resp);
            send_all(fd, chunk, (size_t)cl);
            free(chunk);
        } else
            reply(fd, 200, "application/json", resp);
        free(resp);
        close(fd);
        const qwen_stats *ds = &c->m->st;
        double dn = ds->tokens ? (double)ds->tokens : 1.0;
        fprintf(stderr,
                "request: %d prompt tokens (%u cached, %d new) %.0f ms [lm_head gpu %.1f ms], %d generated %.0f ms; "
                "per decode token at pos %u: gpu %.1f, x-quant %.2f, readback %.2f, attn %.2f ms\n",
                nt, keep, nt - (int)keep, pms, pre.gpu_ns / 1e6, produced, gms, c->m->pos, ds->gpu_ns / 1e6 / dn,
                ds->quant_ns / 1e6 / dn, ds->read_ns / 1e6 / dn, ds->attn_ns / 1e6 / dn);
    }
}
