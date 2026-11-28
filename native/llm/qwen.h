/* qwen.h - Qwen2-architecture LLM (e.g. Qwen2.5-0.5B) on the Raspberry Pi 4 GPU.
 *
 * Every large matrix (q/k/v, o, gate/up, down, lm_head) runs as a Q4 GEMV on the V3D QPUs;
 * norms, RoPE, attention and the KV cache stay on the CPU. Weights come straight from a GGUF
 * file: Q4_0 tensors map 1:1 onto the GPU format (no requantization); a Q8_0 token embedding
 * is kept for the CPU lookup and requantized to Q4 for the GPU lm_head.
 */
#ifndef QWEN_H
#define QWEN_H

#include "gguf.h"
#include "q4.h"
#include "v3d.h"

#include <stdint.h>

#define QWEN_MAX_LAYERS 32

typedef struct {
    q4_shape sh;
    uint32_t w_off, s_off; /* byte offsets in the weight / scale BOs */
    uint32_t unif_off;     /* byte offset of this GEMV's dispatch header in the uniform BO */
    int slot;              /* x-stream / output region shared by matrices of one kind */
} qmat;

typedef struct {
    const float *attn_norm, *ffn_norm; /* F32 tensors in the GGUF mapping */
    float bqkv[1152];                  /* q|k|v biases (sized for 0.5B; checked at load) */
    qmat qkv, o, gu, down;
    const uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd; /* Q4_0 rows in the GGUF mapping (CPU prefill) */
} qlayer;

/* Prefill split: the GPU runs the first gpu_items items of a matrix (whole row groups) for every
 * prompt token while the CPU's batched GEMM does the remaining rows. */
typedef struct {
    uint32_t gu_items, down_items; /* 0 = CPU only */
} qsplit;

enum { SLOT_QKV, SLOT_O, SLOT_GU, SLOT_DOWN, SLOT_LM, SLOT_N };

typedef struct {
    double gpu_ns, cpu_ns, quant_ns, read_ns, attn_ns; /* per-phase totals since reset */
    double slot_gpu_ns[5];                             /* GPU time per matrix kind (SLOT_*) */
    double pf_submit_ns, pf_gemm_ns, pf_wait_ns, pf_read_ns, pf_attn_ns, pf_other_ns; /* prefill phases */
    uint64_t tokens, dispatches;
} qwen_stats;

typedef struct {
    uint32_t n_layer, d, n_head, n_kv, hd, ffn, vocab, ctx, qkv_rows;
    float eps, rope_base;
    gguf_file g;
    v3d_dev dev;
    v3d_bo code, wbo, sbo, ubo, xbo, obo, pxbo, pobo; /* pxbo/pobo: per-token streams for split prefill */
    uint32_t pf_unif_off, pf_x_stride, pf_o_stride;
    qsplit split;
    uint32_t x_off[SLOT_N], o_off[SLOT_N];
    qlayer L[QWEN_MAX_LAYERS];
    qmat lm;
    int32_t *lm_ids;    /* token id of each lm_head row (rows >= lm_n are padding) */
    uint32_t lm_n;      /* real rows in the GPU lm_head (= vocab without a subset) */
    const float *out_norm;
    const uint8_t *embd; /* token_embd rows (Q8_0 or Q4_0) */
    uint32_t embd_type;
    uint16_t *kc, *vc; /* fp16, per (layer, KV head): K in 4-position blocks [t/4][hd][4], V [t][hd] */
    uint32_t attn_par_min; /* decode attention runs the KV heads on separate cores above this many positions */
    float *att_sc;         /* attention score scratch, att_sc_per floats per OpenMP thread */
    size_t att_sc_per;
    uint32_t pos;
    float *rope_cos, *rope_sin; /* [ctx][hd/2] */
    float *x, *h, *qkv, *att, *gu, *act, *logits, *tmp;
    qwen_stats st;
} qwen;

/* keep_ids (optional, sorted, n_keep entries): the GPU lm_head scores only these tokens - e.g. the
 * Latin-script part of the vocabulary - and qwen_pick re-scores its best candidates exactly. */
int qwen_load(qwen *m, const char *gguf_path, uint32_t ctx, const int32_t *keep_ids, uint32_t n_keep, char *err,
              size_t errlen);
void qwen_free(qwen *m);
void qwen_reset(qwen *m); /* empty the KV cache */

/* Feed one token at position m->pos; returns the lm_head logits (lm rows, see lm_ids) when want_logits,
 * else NULL (prompt tokens whose logits are not needed skip the lm_head). */
const float *qwen_step(qwen *m, int token, int want_logits);

/* Prompt processing: feed n tokens at once (CPU batched GEMM on all cores, chunks of up to
 * QWEN_PREFILL_MAX). Returns the logits of the last token (like qwen_step with want_logits). */
#define QWEN_PREFILL_MAX 64
const float *qwen_prefill(qwen *m, const int *tokens, uint32_t n);

/* Pure-CPU float reference of qwen_step (slow; for validation). Uses its own KV cache. */
typedef struct qwen_ref qwen_ref;
qwen_ref *qwen_ref_new(const qwen *m);
const float *qwen_ref_step(qwen_ref *r, const qwen *m, int token);
void qwen_ref_free(qwen_ref *r);
const float *qwen_ref_hidden(const qwen_ref *r); /* final normed hidden state of the last step */

int qwen_argmax(const float *v, uint32_t n);

/* Greedy next token from qwen_step's logits (over m->lm_ids): takes the top `cand` rows of the Q4
 * GPU logits and re-scores them with the exact embedding (Q8_0) on the CPU. */
int qwen_pick(qwen *m, const float *logits, int cand);

#endif
