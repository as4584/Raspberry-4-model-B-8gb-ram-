/* gemma.h - Gemma 4 E2B (llama.cpp arch "gemma4") on the Raspberry Pi 4 GPU.
 *
 * Same split as qwen.h: every large matrix (q|k|v, o, gate|up, down, the per-layer-input gate and
 * projection, lm_head) runs as a Q4 GEMV on the V3D QPUs; norms, RoPE, attention, the per-layer
 * embedding (PLE) projection and the KV cache stay on the CPU. Google's quantization-aware Q4_0
 * weights map 1:1 onto the GPU format. The Q6_K token embedding is kept for the CPU lookup and the
 * exact re-scoring; a Latin-script subset of it is requantized to Q4 for the GPU lm_head.
 *
 * The forward pass follows llama.cpp's src/models/gemma4.cpp (v1.0.0, b1b770d):
 *   x = embd[t] * sqrt(D);  ple[l] = (rmsnorm_l(Wple x) * pnorm + ple_embd[t][l] * sqrt(P)) / sqrt(2)
 *   per layer: h = rms(x)*an; q,k,v = W h; q,k = rms per head * qn,kn; v = rms per head; rope(q,k)
 *              a = Wo attn(q, K, V) (scale 1, sliding window 512 on SWA layers; layers >= 15 reuse the
 *              KV of layer 13 (SWA) / 14 (full)); x = x + rms(a)*pan
 *              f = Wd (gelu(Wg rms(x)*fn) * Wu rms(x)*fn); x = x + rms(f)*pfn
 *              g = gelu(Wpg x) * ple[l]; x = x + rms(Wpp g)*pn; x *= out_scale
 *   logits = 30 tanh((embd . rms(x)*on) / 30)
 */
#ifndef GEMMA_H
#define GEMMA_H

#include "gguf.h"
#include "q4.h"
#include "v3d.h"

#include <stdint.h>

#define GEMMA_MAX_LAYERS 48
#define GEMMA_PREFILL_MAX 32

typedef struct {
    q4_shape sh;
    uint32_t w_off, s_off; /* byte offsets in the weight / scale BOs */
    uint32_t unif_off;     /* this GEMV's dispatch header in the uniform BO */
    int slot;              /* x-stream / output region shared by the matrices of one kind */
} gmat;

typedef struct {
    const float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm, *post_norm, *q_norm, *k_norm;
    float out_scale;
    int full;     /* full-attention layer (else sliding window) */
    int has_kv;   /* computes and stores its own K/V */
    int kv_src;   /* layer whose K/V cache it reads (itself when has_kv) */
    uint32_t hd;  /* head dim: 256 (SWA) or 512 (full) */
    uint32_t ffn; /* 6144 or 12288 */
    gmat qkv, o, gu, down, pgate, pproj;
    const uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd, *wpg, *wpp; /* Q4_0 rows in the GGUF mapping (CPU prefill) */
} glayer;

enum { GS_QKV, GS_O, GS_GU, GS_DOWN, GS_PGATE, GS_PPROJ, GS_LM, GS_N };

typedef struct {
    double gpu_ns, quant_ns, read_ns, attn_ns, ple_ns, cpu_ns; /* per-phase totals since reset */
    double slot_gpu_ns[GS_N];
    double pf_gemm_ns, pf_attn_ns, pf_ple_ns;
    uint64_t tokens, dispatches;
} gemma_stats;

typedef struct {
    uint32_t n_layer, d, n_head, ple, vocab, ctx, n_swa, n_kv_layers, ffn_max, qdim_max;
    float eps, softcap, rope_base, rope_base_swa;
    gguf_file g;
    v3d_dev dev;
    v3d_bo code, wbo, sbo, ubo, xbo, obo;
    uint32_t x_off[GS_N], o_off[GS_N];
    glayer L[GEMMA_MAX_LAYERS];
    gmat lm;
    int32_t *lm_ids; /* token id of each lm_head row (rows >= lm_n are padding) */
    uint32_t lm_n;
    const float *out_norm, *ple_norm, *rope_freqs;
    const uint8_t *embd, *ple_embd; /* Q6_K rows */
    const uint16_t *ple_proj;       /* F16 [n_layer*ple][d] */
    uint16_t *kc[GEMMA_MAX_LAYERS], *vc[GEMMA_MAX_LAYERS]; /* fp16 [ctx][hd] for layers with their own KV */
    uint32_t pos;
    float *cs_swa, *cs_full; /* rope cos/sin: [ctx][hd/2][2] */
    float *x, *h, *qkv, *att, *gu, *act, *ple_in, *pg, *logits, *tmp, *sc;
    float *att_part; /* 4 x 8 x 512: per-core partial attention outputs */
    gemma_stats st;
} gemma;

/* keep_ids (optional, sorted, n_keep entries): the GPU lm_head scores only these tokens - e.g. the
 * Latin-script part of the vocabulary - and gemma_pick re-scores its best candidates exactly. */
int gemma_load(gemma *m, const char *gguf_path, uint32_t ctx, const int32_t *keep_ids, uint32_t n_keep, char *err,
               size_t errlen);
void gemma_free(gemma *m);
void gemma_reset(gemma *m);

/* One token at m->pos; returns the GPU lm_head logits (rows of lm_ids, before soft-capping) when
 * want_logits, else NULL. */
const float *gemma_step(gemma *m, int token, int want_logits);

/* Prompt processing on the CPU (batched GEMM, chunks of GEMMA_PREFILL_MAX); logits of the last token. */
const float *gemma_prefill(gemma *m, const int *tokens, uint32_t n);

/* Greedy next token: top `cand` GPU rows re-scored exactly (Q6_K head, float hidden state). */
int gemma_pick(gemma *m, const float *logits, int cand);

/* Exact soft-capped logit of token v from the last step's final hidden state. */
float gemma_exact_logit(const gemma *m, int v);

/* Pure-CPU float reference (dequantized weights; slow, for validation). Own KV cache. */
typedef struct gemma_ref gemma_ref;
gemma_ref *gemma_ref_new(const gemma *m);
const float *gemma_ref_step(gemma_ref *r, const gemma *m, int token); /* soft-capped logits, whole vocab */
const float *gemma_ref_hidden(const gemma_ref *r);
void gemma_ref_free(gemma_ref *r);

#endif
