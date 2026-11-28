/* main.c - pigpt: run a Qwen2 GGUF on the Raspberry Pi 4 GPU.
 *
 *   pigpt -m model.gguf -p "text" [-n 64] [--chat] [--ctx 2048]   generate (greedy)
 *   pigpt -m model.gguf -p "text" --check 3                        GPU vs CPU-reference logits
 *
 * Tokenization uses llama.cpp's vocabulary code (libllama, vocab-only load).
 */
#include "qwen.h"
#include "server.h"

#include "llama.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void) { return (double)v3d_now_ns() / 1e6; }

typedef struct {
    struct llama_model *model;
    const struct llama_vocab *vocab;
} tokenizer;

static int tok_open(tokenizer *t, const char *path)
{
    llama_backend_init();
    struct llama_model_params p = llama_model_default_params();
    p.vocab_only = true;
    t->model = llama_model_load_from_file(path, p);
    if (!t->model)
        return -1;
    t->vocab = llama_model_get_vocab(t->model);
    return 0;
}

static int tok_encode(tokenizer *t, const char *text, int *out, int max)
{
    return llama_tokenize(t->vocab, text, (int32_t)strlen(text), out, max, false, true);
}

static void tok_print(tokenizer *t, int id)
{
    char buf[256];
    int n = llama_token_to_piece(t->vocab, id, buf, sizeof buf, 0, false);
    if (n > 0)
        fwrite(buf, 1, (size_t)n, stdout);
    fflush(stdout);
}

/* Token ids the GPU lm_head scores: special tokens, raw bytes, and pieces made only of Latin-script
 * text (ASCII, Latin-1, Latin Extended-A, common punctuation) - enough for English and Spanish. */
static int keep_piece(const unsigned char *s, int n)
{
    for (int i = 0; i < n;) {
        unsigned c = s[i], cp, len;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu);
            len = 3;
        } else
            return 0; /* partial or 4-byte sequence */
        int ok = (cp >= 0x20 && cp < 0x7F) || cp == '\n' || cp == '\t' || cp == '\r' ||
                 (cp >= 0xA0 && cp <= 0x17F) || (cp >= 0x2010 && cp <= 0x2027) || cp == 0x20AC;
        if (!ok)
            return 0;
        i += (int)len;
    }
    return 1;
}

static int32_t *latin_vocab(tokenizer *t, uint32_t vocab, uint32_t *n_out)
{
    int32_t *ids = malloc(vocab * sizeof *ids);
    uint32_t n = 0;
    char buf[256];
    for (uint32_t id = 0; id < vocab; id++) {
        int len = llama_token_to_piece(t->vocab, (int)id, buf, sizeof buf, 0, true);
        int special = llama_vocab_get_attr(t->vocab, (int)id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED);
        if (special || id < 256 || (len > 0 && keep_piece((const unsigned char *)buf, len)))
            ids[n++] = (int32_t)id;
    }
    *n_out = n;
    return ids;
}

/* --vocab-report FILE: which token ids does real text use? (sizes the lm_head subset) */
static int vocab_report(tokenizer *t, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    static char buf[1 << 22];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    uint32_t vocab = (uint32_t)llama_vocab_n_tokens(t->vocab);
    uint32_t *count = calloc(vocab, 4);
    static int toks[1 << 20];
    int nt = llama_tokenize(t->vocab, buf, (int32_t)n, toks, 1 << 20, false, false);
    if (nt < 0) {
        printf("tokenize failed (%d)\n", nt);
        return 1;
    }
    uint32_t distinct = 0, maxid = 0;
    for (int i = 0; i < nt; i++) {
        if (!count[toks[i]]++)
            distinct++;
        if ((uint32_t)toks[i] > maxid)
            maxid = (uint32_t)toks[i];
    }
    uint32_t n_keep;
    int32_t *latin = latin_vocab(t, vocab, &n_keep);
    printf("%d tokens, %u distinct, max id %u; latin-script vocab %u\n", nt, distinct, maxid, n_keep);
    const uint32_t cuts[] = {16000, 24000, 32000, 40000, 48000, 64000, 80000, 100000};
    for (unsigned c = 0; c < sizeof cuts / sizeof *cuts; c++) {
        uint32_t below = 0, occ_out = 0, ids_out = 0;
        for (uint32_t i = 0; i < n_keep; i++)
            below += (uint32_t)latin[i] < cuts[c];
        for (uint32_t id = cuts[c]; id < vocab; id++)
            if (count[id]) {
                ids_out++;
                occ_out += count[id];
            }
        printf("cut %6u: %6u latin ids kept; corpus tokens above cut: %u distinct, %u occurrences (%.3f%%)\n", cuts[c],
               below, ids_out, occ_out, 100.0 * occ_out / nt);
    }
    free(latin);
    free(count);
    return 0;
}

/* server callbacks */
static int cb_encode(void *t, const char *text, int *out, int max) { return tok_encode(t, text, out, max); }
static int cb_piece(void *t, int id, char *buf, int cap)
{
    return llama_token_to_piece(((tokenizer *)t)->vocab, id, buf, cap, 0, false);
}
static int cb_eog(void *t, int id) { return llama_vocab_is_eog(((tokenizer *)t)->vocab, id); }

static void usage(void)
{
    fprintf(stderr, "usage: pigpt -m model.gguf -p prompt [-n tokens] [--chat] [--ctx n] [--check n] [-q]\n"
                    "       pigpt -m model.gguf --serve [--port 8189] [--host 127.0.0.1] [--ctx n]\n");
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *prompt = NULL;
    int n_gen = 64, chat = 0, check = 0, quiet = 0, full_vocab = 0, gpu_prefill = 0, serve = 0, port = 8189;
    const char *host = "127.0.0.1";
    /* OpenMP workers sleep between parallel regions: spinning ones slowed the GPU decode by ~5%
     * (measured) and would steal cores from speech recognition / TTS during a call */
    setenv("OMP_WAIT_POLICY", "passive", 0);
    const char *report = NULL;
    uint32_t ctx = 2048;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc)
            model_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc)
            prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc)
            n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)
            ctx = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check") && i + 1 < argc)
            check = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chat"))
            chat = 1;
        else if (!strcmp(argv[i], "--full-vocab"))
            full_vocab = 1;
        else if (!strcmp(argv[i], "--gpu-prefill"))
            gpu_prefill = 1;
        else if (!strcmp(argv[i], "--serve"))
            serve = 1;
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc)
            host = argv[++i];
        else if (!strcmp(argv[i], "--vocab-report") && i + 1 < argc)
            report = argv[++i];
        else if (!strcmp(argv[i], "-q"))
            quiet = 1;
        else {
            usage();
            return 2;
        }
    }
    if (model_path && report) {
        tokenizer tr;
        if (tok_open(&tr, model_path))
            return 1;
        return vocab_report(&tr, report);
    }
    if (model_path && serve) {
        tokenizer ts;
        if (tok_open(&ts, model_path))
            return 1;
        qwen ms;
        char e2[256];
        uint32_t nk = 0;
        int32_t *kp = latin_vocab(&ts, (uint32_t)llama_vocab_n_tokens(ts.vocab), &nk);
        if (qwen_load(&ms, model_path, ctx, kp, nk, e2, sizeof e2)) {
            fprintf(stderr, "load failed: %s\n", e2);
            return 1;
        }
        free(kp);
        srv_ctx sc = {&ms, &ts, cb_encode, cb_piece, cb_eog, calloc(ctx, sizeof(int)), 0};
        return pigpt_serve(&sc, host, port);
    }
    if (!model_path || !prompt) {
        usage();
        return 2;
    }
    if (check)
        full_vocab = 1; /* compare against the reference over the whole vocabulary */
    tokenizer tk;
    if (tok_open(&tk, model_path)) {
        fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }
    static char text[16384];
    if (chat)
        snprintf(text, sizeof text, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
    else
        snprintf(text, sizeof text, "%s", prompt);
    static int toks[4096];
    int n_prompt = tok_encode(&tk, text, toks, 4096);
    if (n_prompt <= 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    double t0 = now_ms();
    qwen m;
    char err[256];
    uint32_t n_keep = 0;
    int32_t *keep = full_vocab ? NULL : latin_vocab(&tk, (uint32_t)llama_vocab_n_tokens(tk.vocab), &n_keep);
    if (qwen_load(&m, model_path, ctx, keep, n_keep, err, sizeof err)) {
        fprintf(stderr, "load failed: %s\n", err);
        return 1;
    }
    double t1 = now_ms();
    if (!quiet)
        fprintf(stderr, "loaded %u layers, d=%u, vocab=%u (GPU lm_head %u rows) in %.0f ms; prompt %d tokens\n",
                m.n_layer, m.d, m.vocab, m.lm_n, t1 - t0, n_prompt);

    if (check) { /* GPU path vs float reference, token by token over the prompt */
        qwen_ref *ref = qwen_ref_new(&m);
        int n = check < n_prompt ? check : n_prompt, agree = 0;
        for (int i = 0; i < n; i++) {
            const float *lg = qwen_step(&m, toks[i], 1);
            static float g[200000];
            memcpy(g, lg, m.vocab * 4u);
            const float *lr = qwen_ref_step(ref, &m, toks[i]);
            int ag = qwen_argmax(g, m.vocab), ar = qwen_argmax(lr, m.vocab);
            double maxd = 0, rms = 0, rr = 0;
            for (uint32_t v = 0; v < m.vocab; v++) {
                double dd = fabs((double)g[v] - lr[v]);
                if (dd > maxd)
                    maxd = dd;
                rms += dd * dd;
                rr += (double)lr[v] * lr[v];
            }
            agree += ag == ar;
            {
                const float *hr = qwen_ref_hidden(ref);
                double dh = 0, nh = 0;
                for (uint32_t i2 = 0; i2 < m.d; i2++) {
                    dh += ((double)m.h[i2] - hr[i2]) * ((double)m.h[i2] - hr[i2]);
                    nh += (double)hr[i2] * hr[i2];
                }
                /* logits of the GPU hidden state through the exact (Q8_0) reference head */
                static float lx[200000];
                for (uint32_t v2 = 0; v2 < m.vocab; v2++) {
                    float row[1024];
                    const uint8_t *rw = m.embd + (size_t)v2 * (m.d / 32) * 34;
                    float s2 = 0;
                    for (uint32_t gg = 0; gg < m.d / 32; gg++) {
                        uint16_t hh;
                        memcpy(&hh, rw + gg * 34, 2);
                        float dd = q4_f16_to_f32(hh);
                        for (int j = 0; j < 32; j++)
                            row[gg * 32 + j] = (float)(int8_t)rw[gg * 34 + 2 + j] * dd;
                    }
                    for (uint32_t i2 = 0; i2 < m.d; i2++)
                        s2 += row[i2] * m.h[i2];
                    lx[v2] = s2;
                }
                double rx = 0;
                for (uint32_t v2 = 0; v2 < m.vocab; v2++)
                    rx += ((double)lx[v2] - lr[v2]) * ((double)lx[v2] - lr[v2]);
                printf("    hidden rel rms %.5f; gpu hidden through Q8 head: top1 %d, logit rel rms %.5f\n",
                       sqrt(dh / nh), qwen_argmax(lx, m.vocab), sqrt(rx / rr));
            }
            printf("token %2d (%6d): top1 gpu %6d ref %6d %s  logit max|d| %.4f  rel rms %.5f\n", i, toks[i], ag, ar,
                   ag == ar ? "same" : "DIFF", maxd, sqrt(rms / rr));
        }
        printf("top-1 agreement %d/%d\n", agree, n);
        qwen_ref_free(ref);
        qwen_free(&m);
        return 0;
    }

    /* prefill: only the last prompt token needs logits */
    double tp0 = now_ms();
    const float *lg = NULL;
    if (gpu_prefill)
        for (int i = 0; i < n_prompt; i++)
            lg = qwen_step(&m, toks[i], i == n_prompt - 1);
    else
        lg = qwen_prefill(&m, toks, (uint32_t)n_prompt);
    double tp1 = now_ms();
    qwen_stats ps = m.st;
    if (!quiet && !gpu_prefill)
        fprintf(stderr, "prefill phases: gemm %.0f ms, attention %.0f ms, gpu submit %.0f ms, gpu wait %.0f ms, "
                        "gpu readback %.0f ms, other %.0f ms\n",
                ps.pf_gemm_ns / 1e6, ps.pf_attn_ns / 1e6, ps.pf_submit_ns / 1e6, ps.pf_wait_ns / 1e6,
                ps.pf_read_ns / 1e6,
                (tp1 - tp0) - (ps.pf_gemm_ns + ps.pf_attn_ns + ps.pf_submit_ns + ps.pf_wait_ns + ps.pf_read_ns) / 1e6);
    memset(&m.st, 0, sizeof m.st);
    int next = qwen_pick(&m, lg, 16), produced = 0;
    double tfirst = tp1;
    double td0 = now_ms();
    for (int i = 0; i < n_gen; i++) {
        if (llama_vocab_is_eog(tk.vocab, next))
            break;
        tok_print(&tk, next);
        produced++;
        if (i == n_gen - 1)
            break;
        lg = qwen_step(&m, next, 1);
        if (!lg)
            break;
        next = qwen_pick(&m, lg, 16);
    }
    double td1 = now_ms();
    printf("\n");
    if (!quiet) {
        fprintf(stderr, "prefill: %d tokens in %.0f ms (%.1f tok/s); first token after %.0f ms\n", n_prompt, tp1 - tp0,
                n_prompt * 1000.0 / (tp1 - tp0), tfirst - tp0);
        int steps = produced > 1 ? produced - 1 : 0;
        if (steps)
            fprintf(stderr, "decode: %d tokens in %.0f ms (%.2f tok/s, %.1f ms/token)\n", steps, td1 - td0,
                    steps * 1000.0 / (td1 - td0), (td1 - td0) / steps);
        const qwen_stats *s = &m.st;
        if (s->tokens)
            fprintf(stderr, "gpu per token: qkv %.2f  o %.2f  gate_up %.2f  down %.2f  lm_head %.2f ms\n",
                    s->slot_gpu_ns[0] / 1e6 / s->tokens, s->slot_gpu_ns[1] / 1e6 / s->tokens,
                    s->slot_gpu_ns[2] / 1e6 / s->tokens, s->slot_gpu_ns[3] / 1e6 / s->tokens,
                    s->slot_gpu_ns[4] / 1e6 / s->tokens);
        if (s->tokens)
            fprintf(stderr,
                    "per decode token: gpu %.1f ms, x-quant %.2f ms, readback %.2f ms, attention+rope %.2f ms, %llu "
                    "dispatches\n",
                    s->gpu_ns / 1e6 / s->tokens, s->quant_ns / 1e6 / s->tokens, s->read_ns / 1e6 / s->tokens,
                    s->attn_ns / 1e6 / s->tokens, (unsigned long long)(s->dispatches / s->tokens));
        (void)ps;
    }
    qwen_free(&m);
    llama_model_free(tk.model);
    return 0;
}
