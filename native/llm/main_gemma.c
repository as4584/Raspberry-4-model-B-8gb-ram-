/* main_gemma.c - pigpt-gemma: Gemma 4 E2B on the Raspberry Pi 4 GPU (see gemma.h).
 *
 *   pigpt-gemma -m M.gguf -p "text" [-n 64]                    generate (greedy), timing to stderr
 *   pigpt-gemma -m M.gguf -p "text" --check 4                  GPU decode vs the float reference, per token
 *   pigpt-gemma -m M.gguf -p "text" --top 5 [--ref]            exact next-token distribution after the prompt
 *   pigpt-gemma -m M.gguf -p "text" --force "continuation"     teacher-forced top-1 agreement
 *   pigpt-gemma -m M.gguf -p "system part" --turn "caller turn" [-n 48]
 *                                                              a turn after a cached prompt: TTFT and decode
 * A string prompt is tokenized as llama-server does: BOS, then the text with special tokens parsed.
 * Tokenization uses llama.cpp's vocabulary code (libllama, vocab-only load).
 */
#include "gemma.h"
#include "server.h"

#include "llama.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

/* bos: prepend BOS when the vocabulary asks for it (as llama-server does for a string prompt) */
static int tok_encode(tokenizer *t, const char *text, int *out, int max, int bos)
{
    int n = 0;
    if (bos && llama_vocab_get_add_bos(t->vocab))
        out[n++] = llama_vocab_bos(t->vocab);
    int k = llama_tokenize(t->vocab, text, (int32_t)strlen(text), out + n, max - n, false, true);
    return k < 0 ? k : n + k;
}

static const char *tok_show(tokenizer *t, int id, char *buf, int cap)
{
    char raw[128];
    int n = llama_token_to_piece(t->vocab, id, raw, sizeof raw, 0, true), o = 0;
    for (int i = 0; i < n && o < cap - 3; i++) {
        if (raw[i] == '\n') {
            buf[o++] = '\\';
            buf[o++] = 'n';
        } else
            buf[o++] = raw[i];
    }
    buf[o] = 0;
    return buf;
}

static void tok_print(tokenizer *t, int id)
{
    char buf[256];
    int n = llama_token_to_piece(t->vocab, id, buf, sizeof buf, 0, false);
    if (n > 0)
        fwrite(buf, 1, (size_t)n, stdout);
    fflush(stdout);
}

/* Latin-script token subset for the GPU lm_head (same rule as main.c): special tokens, raw bytes, and
 * pieces made only of ASCII, Latin-1, Latin Extended-A and common punctuation. */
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
            return 0;
        int ok = (cp >= 0x20 && cp < 0x7F) || cp == '\n' || cp == '\t' || cp == '\r' || (cp >= 0xA0 && cp <= 0x17F) ||
                 (cp >= 0x2010 && cp <= 0x2027) || cp == 0x20AC;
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

/* server callbacks */
static int cb_encode(void *t, const char *text, int *out, int max) { return tok_encode(t, text, out, max, 1); }
static int cb_piece(void *t, int id, char *buf, int cap) { return llama_token_to_piece(((tokenizer *)t)->vocab, id, buf, cap, 0, false); }
static int cb_eog(void *t, int id) { return llama_vocab_is_eog(((tokenizer *)t)->vocab, id); }
static const float *g_prefill(void *m, const int *t, uint32_t n) { return gemma_prefill(m, t, n); }
static const float *g_step(void *m, int tok) { return gemma_step(m, tok, 1); }
static int g_pick(void *m, const float *lg) { return gemma_pick(m, lg, 16); }
static void g_reset_stats(void *m) { memset(&((gemma *)m)->st, 0, sizeof((gemma *)m)->st); }
static int g_describe(void *m, char *b, size_t cap)
{
    const gemma_stats *s = &((gemma *)m)->st;
    const double n = s->tokens ? (double)s->tokens : 1.0;
    return snprintf(b, cap, "per decode token: step %.1f ms (gpu %.1f, attention %.2f, ple %.2f)", s->cpu_ns / 1e6 / n,
                    s->gpu_ns / 1e6 / n, s->attn_ns / 1e6 / n, s->ple_ns / 1e6 / n);
}

static void silent_log(enum ggml_log_level level, const char *text, void *ud)
{
    (void)level;
    (void)text;
    (void)ud;
}

static int argmax(const float *v, uint32_t n)
{
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++)
        if (v[i] > v[b])
            b = i;
    return (int)b;
}

static void print_stats(const gemma *m)
{
    const gemma_stats *s = &m->st;
    if (!s->tokens)
        return;
    const double n = (double)s->tokens;
    fprintf(stderr,
            "per decode token: gpu %.1f ms (qkv %.1f o %.1f gate_up %.1f down %.1f pgate %.2f pproj %.2f lm %.1f), "
            "x-quant %.2f, readback %.2f, attention %.2f, ple %.2f, rest of step %.2f ms; step %.1f ms; %.0f dispatches\n",
            s->gpu_ns / 1e6 / n, s->slot_gpu_ns[GS_QKV] / 1e6 / n, s->slot_gpu_ns[GS_O] / 1e6 / n,
            s->slot_gpu_ns[GS_GU] / 1e6 / n, s->slot_gpu_ns[GS_DOWN] / 1e6 / n, s->slot_gpu_ns[GS_PGATE] / 1e6 / n,
            s->slot_gpu_ns[GS_PPROJ] / 1e6 / n, s->slot_gpu_ns[GS_LM] / 1e6 / n, s->quant_ns / 1e6 / n,
            s->read_ns / 1e6 / n, s->attn_ns / 1e6 / n, s->ple_ns / 1e6 / n,
            (s->cpu_ns - s->gpu_ns - s->quant_ns - s->read_ns - s->attn_ns - s->ple_ns) / 1e6 / n, s->cpu_ns / 1e6 / n,
            (double)s->dispatches / n);
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *prompt = NULL, *force = NULL, *turn = NULL, *host = "127.0.0.1";
    int n_gen = 64, check = 0, quiet = 0, top = 0, use_ref = 0, full_vocab = 0, serve = 0, port = 8189;
    uint32_t ctx = 2048;
    /* OpenMP settings must be in the environment when libgomp loads (it reads them in a constructor, before
     * main), so set them and re-exec once. Workers spin briefly before sleeping: with an immediate sleep the
     * o_proj GEMV right after the 4-core attention ran at 31 ms per token instead of 18 (2000 spins: 252.7
     * ms/step; 20000: 254.7; 200000: 262.9, spinning workers then steal memory bandwidth from the GPU). */
    if (!getenv("PIGPT_OMP_SET")) {
        setenv("OMP_WAIT_POLICY", "passive", 0);
        setenv("GOMP_SPINCOUNT", "2000", 0);
        setenv("PIGPT_OMP_SET", "1", 1);
        execv("/proc/self/exe", argv); /* returns only on failure: carry on with the defaults */
    }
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
        else if (!strcmp(argv[i], "--top") && i + 1 < argc)
            top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--force") && i + 1 < argc)
            force = argv[++i];
        else if (!strcmp(argv[i], "--turn") && i + 1 < argc)
            turn = argv[++i];
        else if (!strcmp(argv[i], "--ref"))
            use_ref = 1;
        else if (!strcmp(argv[i], "--full-vocab"))
            full_vocab = 1;
        else if (!strcmp(argv[i], "-q"))
            quiet = 1;
        else if (!strcmp(argv[i], "--serve"))
            serve = 1;
        else if (!strcmp(argv[i], "--port") && i + 1 < argc)
            port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc)
            host = argv[++i];
        else {
            fprintf(stderr, "usage: pigpt-gemma -m model.gguf -p prompt [-n N] [--check N | --top K [--ref] | --force TEXT | "
                            "--turn TEXT] [--ctx N] [--full-vocab] [-q]\n");
            return 2;
        }
    }
    if (!model_path || (!prompt && !serve))
        return 2;
    if (quiet)
        llama_log_set(silent_log, NULL);
    tokenizer tk;
    if (tok_open(&tk, model_path)) {
        fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }
    if (serve) { /* llama.cpp-compatible /completion server (prompt cache, greedy) */
        static gemma ms;
        char e2[256];
        uint32_t nk = 0;
        int32_t *kp = latin_vocab(&tk, (uint32_t)llama_vocab_n_tokens(tk.vocab), &nk);
        if (gemma_load(&ms, model_path, ctx, kp, nk, e2, sizeof e2)) {
            fprintf(stderr, "load failed: %s\n", e2);
            return 1;
        }
        free(kp);
        srv_ctx sc = {{&ms, ctx, &ms.pos, g_prefill, g_step, g_pick, g_reset_stats, g_describe},
                      &tk, cb_encode, cb_piece, cb_eog, calloc(ctx, sizeof(int)), 0};
        return pigpt_serve(&sc, host, port);
    }
    static int toks[8192];
    int n_prompt = tok_encode(&tk, prompt, toks, 8192, 1);
    if (n_prompt <= 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    if (check)
        full_vocab = 1;
    double t0 = now_ms();
    gemma m;
    char err[256];
    uint32_t n_keep = 0;
    int32_t *keep = full_vocab ? NULL : latin_vocab(&tk, (uint32_t)llama_vocab_n_tokens(tk.vocab), &n_keep);
    if (gemma_load(&m, model_path, ctx, keep, n_keep, err, sizeof err)) {
        fprintf(stderr, "load failed: %s\n", err);
        return 1;
    }
    free(keep);
    if (!quiet)
        fprintf(stderr, "loaded %u layers (%u with own KV), d=%u, vocab=%u, GPU lm_head %u rows, in %.0f ms; prompt %d tokens\n",
                m.n_layer, m.n_kv_layers, m.d, m.vocab, m.lm_n, now_ms() - t0, n_prompt);

    if (top > 0) { /* exact (Q6_K head, soft-capped) next-token distribution */
        float *lx = malloc(m.vocab * sizeof(float));
        if (use_ref) {
            gemma_ref *ref = gemma_ref_new(&m);
            const float *lr = NULL;
            for (int i = 0; i < n_prompt; i++)
                lr = gemma_ref_step(ref, &m, toks[i]);
            memcpy(lx, lr, m.vocab * sizeof(float));
            gemma_ref_free(ref);
        } else {
            gemma_prefill(&m, toks, (uint32_t)n_prompt);
            for (uint32_t v = 0; v < m.vocab; v++)
                lx[v] = gemma_exact_logit(&m, (int)v);
        }
        float mx = -INFINITY;
        for (uint32_t v = 0; v < m.vocab; v++)
            mx = fmaxf(mx, lx[v]);
        double z = 0;
        for (uint32_t v = 0; v < m.vocab; v++)
            z += exp((double)lx[v] - mx);
        for (int k = 0; k < top; k++) {
            int b = argmax(lx, m.vocab);
            char s[96];
            printf("top %2d: %6d %-16s p %.4f  logit %.3f\n", k + 1, b, tok_show(&tk, b, s, sizeof s), exp((double)lx[b] - mx) / z,
                   lx[b]);
            lx[b] = -INFINITY;
        }
        free(lx);
        gemma_free(&m);
        return 0;
    }

    if (check) { /* GPU decode steps vs the float reference, token by token over the prompt */
        gemma_ref *ref = gemma_ref_new(&m);
        float *g = malloc(m.vocab * sizeof(float));
        int n = check < n_prompt ? check : n_prompt, agree = 0;
        for (int i = 0; i < n; i++) {
            gemma_step(&m, toks[i], 1);
            for (uint32_t v = 0; v < m.vocab; v++) /* GPU hidden state through the exact head */
                g[v] = gemma_exact_logit(&m, (int)v);
            const float *lr = gemma_ref_step(ref, &m, toks[i]);
            const float *hr = gemma_ref_hidden(ref);
            double dh = 0, nh = 0, dl = 0, nl = 0;
            for (uint32_t j = 0; j < m.d; j++) {
                dh += ((double)m.h[j] - hr[j]) * ((double)m.h[j] - hr[j]);
                nh += (double)hr[j] * hr[j];
            }
            for (uint32_t v = 0; v < m.vocab; v++) {
                dl += ((double)g[v] - lr[v]) * ((double)g[v] - lr[v]);
                nl += (double)lr[v] * lr[v];
            }
            const int ag = argmax(g, m.vocab), ar = argmax(lr, m.vocab);
            agree += ag == ar;
            char a[96], b[96];
            printf("token %2d (%6d): top1 gpu %6d '%s' ref %6d '%s' %s | hidden rel rms %.5f, logit rel rms %.5f\n", i, toks[i], ag,
                   tok_show(&tk, ag, a, sizeof a), ar, tok_show(&tk, ar, b, sizeof b), ag == ar ? "same" : "DIFF", sqrt(dh / nh),
                   sqrt(dl / nl));
        }
        printf("top-1 agreement %d/%d\n", agree, n);
        free(g);
        gemma_ref_free(ref);
        gemma_free(&m);
        return 0;
    }

    if (force) { /* teacher-forced: the engine's greedy pick vs each token of a given continuation */
        static int ft[4096];
        int nf = tok_encode(&tk, force, ft, 4096, 0), same = 0;
        const float *lf = gemma_prefill(&m, toks, (uint32_t)n_prompt);
        for (int i = 0; i < nf && lf; i++) {
            const int pick = gemma_pick(&m, lf, 16);
            if (pick == ft[i])
                same++;
            else {
                char a[96], b[96];
                printf("  pos %2d: want %6d '%s' got %6d '%s'  exact logits %.3f vs %.3f\n", i, ft[i], tok_show(&tk, ft[i], a, sizeof a),
                       pick, tok_show(&tk, pick, b, sizeof b), gemma_exact_logit(&m, ft[i]), gemma_exact_logit(&m, pick));
            }
            if (i + 1 < nf)
                lf = gemma_step(&m, ft[i], 1);
        }
        printf("forced agreement %d/%d\n", same, nf);
        gemma_free(&m);
        return 0;
    }

    /* generation (optionally: the prompt first, then a timed turn on top of the cached prompt) */
    double tp0 = now_ms();
    const float *lg = gemma_prefill(&m, toks, (uint32_t)n_prompt);
    double tp1 = now_ms();
    if (!quiet)
        fprintf(stderr, "prefill: %d tokens in %.0f ms (%.1f tok/s): gemm %.0f, attention %.0f, ple %.0f ms\n", n_prompt, tp1 - tp0,
                n_prompt * 1000.0 / (tp1 - tp0), m.st.pf_gemm_ns / 1e6, m.st.pf_attn_ns / 1e6, m.st.pf_ple_ns / 1e6);
    double tt0 = tp1;
    int n_turn = 0;
    if (turn) {
        static int tt[4096];
        n_turn = tok_encode(&tk, turn, tt, 4096, 0);
        tt0 = now_ms();
        lg = gemma_prefill(&m, tt, (uint32_t)n_turn);
    }
    memset(&m.st, 0, sizeof m.st);
    int next = gemma_pick(&m, lg, 16), produced = 0;
    const double tfirst = now_ms();
    double td0 = tfirst;
    for (int i = 0; i < n_gen; i++) {
        if (llama_vocab_is_eog(tk.vocab, next))
            break;
        tok_print(&tk, next);
        produced++;
        if (i == n_gen - 1)
            break;
        lg = gemma_step(&m, next, 1);
        if (!lg)
            break;
        next = gemma_pick(&m, lg, 16);
    }
    const double td1 = now_ms();
    printf("\n");
    if (!quiet) {
        if (turn)
            fprintf(stderr, "turn: %d tokens; first token %.0f ms after the turn arrived\n", n_turn, tfirst - tt0);
        const int steps = produced > 1 ? produced - 1 : 0;
        if (steps)
            fprintf(stderr, "decode: %d tokens in %.0f ms (%.2f tok/s, %.1f ms/token) at position ~%u\n", steps, td1 - td0,
                    steps * 1000.0 / (td1 - td0), (td1 - td0) / steps, m.pos);
        print_stats(&m);
    }
    gemma_free(&m);
    llama_model_free(tk.model);
    return 0;
}
