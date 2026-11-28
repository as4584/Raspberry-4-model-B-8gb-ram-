/* qwen.c - see qwen.h. */
#include "qwen.h"

#include "cpu_gemm.h"

#define ATT_MAXG 8 /* most query heads per KV head the attention kernels hold in registers */

#include <arm_neon.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- fp16 / ggml block helpers ---------- */

static float h2f(const uint8_t *p)
{
    uint16_t h;
    memcpy(&h, p, 2);
    return q4_f16_to_f32(h);
}

/* Q4_0 block (18 B): f16 d, qs[16]; element j<16 = qs[j] & 15, j>=16 = qs[j-16] >> 4; value (u-8)*d */
static inline uint32_t q40_nib(const uint8_t *blk, uint32_t j)
{
    const uint8_t *qs = blk + 2;
    return j < 16 ? (qs[j] & 15u) : (uint32_t)(qs[j - 16] >> 4);
}

/* llama.cpp's reference Q4_0 quantization of 32 floats */
static void quant_block_q40(const float *x, uint8_t *blk)
{
    float amax = 0, max = 0;
    for (int j = 0; j < 32; j++)
        if (fabsf(x[j]) > amax) {
            amax = fabsf(x[j]);
            max = x[j];
        }
    float d = max / -8.0f, id = d ? 1.0f / d : 0.0f;
    uint16_t hd = q4_f32_to_f16(d);
    memcpy(blk, &hd, 2);
    for (int j = 0; j < 16; j++) {
        int a = (int)(x[j] * id + 8.5f), b = (int)(x[j + 16] * id + 8.5f);
        a = a < 0 ? 0 : a > 15 ? 15 : a;
        b = b < 0 ? 0 : b > 15 ? 15 : b;
        blk[2 + j] = (uint8_t)(a | (b << 4));
    }
}

/* ---------- packing Q4_0 rows into the k_gemv_q4x4 layout ---------- */

typedef struct {
    const uint8_t *part[3]; /* row-major Q4_0 data of up to 3 stacked tensors */
    uint32_t rows[3];
    uint32_t n;
    size_t row_bytes;
} rowsrc;

static const uint8_t *row_ptr(const rowsrc *rs, uint32_t r)
{
    for (uint32_t i = 0; i < rs->n; i++) {
        if (r < rs->rows[i])
            return rs->part[i] + (size_t)r * rs->row_bytes;
        r -= rs->rows[i];
    }
    return NULL;
}

/* rpl 4: one 64-row group per item; rpl 8: two, alternating per block (b0g0 b0g1 b1g0 ...) */
static void pack_q40(const q4_shape *sh, const rowsrc *rs, uint32_t *w, uint32_t *s)
{
    const uint32_t nbs = sh->blocks_per_slice, ng = sh->rpl / 4;
    for (uint32_t it = 0; it < sh->items; it++) {
        uint32_t rg = it / sh->slices, sl = it % sh->slices;
        uint32_t *wi = w + (size_t)it * (sh->item_w_bytes / 4), *si = s + (size_t)it * (sh->item_s_bytes / 4);
        for (uint32_t bq = 0; bq < nbs * ng; bq++) {
            uint32_t bb = bq / ng, gg = bq % ng, g = sl * nbs + bb;
            for (uint32_t l = 0; l < 16; l++) {
                const uint8_t *b[4];
                for (int k = 0; k < 4; k++)
                    b[k] = row_ptr(rs, rg * 64 * ng + gg * 64 + l + 16u * (uint32_t)k) + (size_t)g * 18;
                for (uint32_t m = 0; m < 8; m++) {
                    uint32_t P = 0, Q = 0;
                    for (uint32_t n = 0; n < 4; n++) {
                        uint32_t j = 4 * m + n;
                        P |= q40_nib(b[0], j) << (4 * n) | q40_nib(b[1], j) << (16 + 4 * n);
                        Q |= q40_nib(b[2], j) << (4 * n) | q40_nib(b[3], j) << (16 + 4 * n);
                    }
                    size_t base = (size_t)bq * 256 + (m / 2) * 64 + l * 4 + (m % 2) * 2;
                    wi[base] = P;
                    wi[base + 1] = Q;
                }
                uint16_t d[4];
                for (int k = 0; k < 4; k++)
                    memcpy(&d[k], b[k], 2);
                si[bq * 32 + l * 2] = (uint32_t)d[0] | (uint32_t)d[1] << 16;
                si[bq * 32 + l * 2 + 1] = (uint32_t)d[2] | (uint32_t)d[3] << 16;
            }
        }
    }
}

/* ---------- model loading ---------- */

static int err_out(char *err, size_t n, const char *msg, const char *arg)
{
    if (err && n)
        snprintf(err, n, "%s%s%s", msg, arg ? ": " : "", arg ? arg : "");
    return -1;
}

static const gguf_tensor *need(const gguf_file *g, const char *name, uint32_t type, uint64_t d0, uint64_t d1)
{
    const gguf_tensor *t = gguf_find(g, name);
    if (!t || t->type != type || t->dims[0] != d0 || t->dims[1] != d1)
        return NULL;
    return t;
}

static int add_mat(qwen *m, qmat *mt, uint32_t rows, uint32_t cols, uint32_t slices, uint32_t rpl, int slot,
                   uint32_t *w_used, uint32_t *s_used, uint32_t *u_used)
{
    if (q4_shape_init(&mt->sh, rows, cols, slices, rpl))
        return -1;
    mt->w_off = *w_used;
    mt->s_off = *s_used;
    mt->unif_off = *u_used;
    mt->slot = slot;
    *w_used += (mt->sh.w_bytes + 255u) & ~255u;
    *s_used += (mt->sh.s_bytes + 255u) & ~255u;
    *u_used += 64; /* 15-word header, 64 B aligned */
    return 0;
}

int qwen_load(qwen *m, const char *path, uint32_t ctx, const int32_t *keep_ids, uint32_t n_keep, char *err,
              size_t errlen)
{
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->g, path))
        return err_out(err, errlen, "cannot read GGUF", path);
    gguf_file *g = &m->g;
    if (gguf_get_u32(g, "qwen2.block_count", &m->n_layer) || gguf_get_u32(g, "qwen2.embedding_length", &m->d) ||
        gguf_get_u32(g, "qwen2.attention.head_count", &m->n_head) ||
        gguf_get_u32(g, "qwen2.attention.head_count_kv", &m->n_kv) ||
        gguf_get_u32(g, "qwen2.feed_forward_length", &m->ffn) ||
        gguf_get_f32(g, "qwen2.attention.layer_norm_rms_epsilon", &m->eps) ||
        gguf_get_f32(g, "qwen2.rope.freq_base", &m->rope_base))
        return err_out(err, errlen, "not a qwen2 GGUF (missing metadata)", NULL);
    if (m->n_layer > QWEN_MAX_LAYERS || !m->n_head || m->d % m->n_head || m->n_head % m->n_kv)
        return err_out(err, errlen, "unsupported model geometry", NULL);
    m->hd = m->d / m->n_head;
    if (m->hd != 64 || m->n_head / m->n_kv > ATT_MAXG || ctx > 8192 || ctx < 16 || ctx % 4)
        return err_out(err, errlen, "this build needs head_dim 64, <= 8 query heads per KV head and 16 <= ctx <= 8192 "
                                    "(a multiple of 4)", NULL);
    m->qkv_rows = m->d + 2 * m->n_kv * m->hd;
    m->ctx = ctx;
    /* Decode attention stays on one core below this many positions: waking OpenMP workers for it
     * made the following o_proj GEMV ~70% slower on the GPU (6.0 vs 3.4 ms/token over 24 layers). */
    m->attn_par_min = getenv("PIGPT_ATTN_PAR") ? (uint32_t)atoi(getenv("PIGPT_ATTN_PAR")) : 1024;
    const gguf_tensor *emb = gguf_find(g, "token_embd.weight");
    if (!emb || emb->dims[0] != m->d || (emb->type != GGUF_T_Q8_0 && emb->type != GGUF_T_Q4_0))
        return err_out(err, errlen, "token_embd.weight must be Q8_0 or Q4_0", NULL);
    m->vocab = (uint32_t)emb->dims[1];
    m->embd = emb->data;
    m->embd_type = emb->type;
    if (gguf_find(g, "output.weight"))
        return err_out(err, errlen, "untied output.weight not supported yet", NULL);
    if (m->qkv_rows > sizeof m->L[0].bqkv / sizeof(float) || m->hd % 2)
        return err_out(err, errlen, "model too large for this build", NULL);
    const gguf_tensor *on = need(g, "output_norm.weight", GGUF_T_F32, m->d, 1);
    if (!on)
        return err_out(err, errlen, "missing output_norm.weight", NULL);
    m->out_norm = (const float *)on->data;

    /* layout of every GPU matrix */
    uint32_t w_used = 0, s_used = 0, u_used = 0;
    const uint32_t D = m->d, F = m->ffn;
    for (uint32_t l = 0; l < m->n_layer; l++) {
        qlayer *L = &m->L[l];
        /* kernels per matrix (measured, tests/test_gemv): q|k|v keeps one 64-row group per item
         * (9 two-group items would idle QPUs); the rest reuse each x block for two groups */
        uint32_t cfg[4][2] = {{1, 4}, {1, 8}, {1, 8}, {2, 8}}; /* {slices, rpl}: qkv, o, gate_up, down */
        const char *ce[4] = {"PIGPT_QKV", "PIGPT_O", "PIGPT_GU", "PIGPT_DOWN"}; /* experiments: "S,rpl" */
        for (int i = 0; i < 4; i++)
            if (getenv(ce[i]))
                sscanf(getenv(ce[i]), "%u,%u", &cfg[i][0], &cfg[i][1]);
        if (add_mat(m, &L->qkv, m->qkv_rows, D, cfg[0][0], cfg[0][1], SLOT_QKV, &w_used, &s_used, &u_used) ||
            add_mat(m, &L->o, D, D, cfg[1][0], cfg[1][1], SLOT_O, &w_used, &s_used, &u_used) ||
            add_mat(m, &L->gu, 2 * F, D, cfg[2][0], cfg[2][1], SLOT_GU, &w_used, &s_used, &u_used) ||
            add_mat(m, &L->down, D, F, cfg[3][0], cfg[3][1], SLOT_DOWN, &w_used, &s_used, &u_used))
            return err_out(err, errlen, "matrix shape does not fit the GPU kernel", NULL);
    }
    m->lm_n = keep_ids && n_keep ? n_keep : m->vocab;
    const uint32_t lm_rows = (m->lm_n + 127u) & ~127u;
    m->lm_ids = malloc(lm_rows * sizeof *m->lm_ids);
    if (!m->lm_ids)
        return err_out(err, errlen, "out of memory", NULL);
    for (uint32_t i = 0; i < lm_rows; i++)
        m->lm_ids[i] = i < m->lm_n ? (keep_ids && n_keep ? keep_ids[i] : (int32_t)i) : -1;
    for (uint32_t i = 0; i < m->lm_n; i++)
        if (m->lm_ids[i] < 0 || (uint32_t)m->lm_ids[i] >= m->vocab)
            return err_out(err, errlen, "keep_ids out of range", NULL);
    if (add_mat(m, &m->lm, lm_rows, D, 1, 8, SLOT_LM, &w_used, &s_used, &u_used))
        return err_out(err, errlen, "vocab does not fit the GPU kernel", NULL);

    if (v3d_open(&m->dev))
        return err_out(err, errlen, "cannot open /dev/dri/renderD128 (v3d)", NULL);
    uint32_t kb4, kb8;
    const uint64_t *k4 = q4_kernel(&m->L[0].qkv.sh, &kb4), *k8 = q4_kernel(&m->lm.sh, &kb8);
    /* per-slot x streams and outputs (largest user of each slot) */
    uint32_t xw[SLOT_N] = {0}, ow[SLOT_N] = {0};
    for (uint32_t l = 0; l <= m->n_layer; l++) {
        const qmat *ms[4] = {&m->L[l].qkv, &m->L[l].o, &m->L[l].gu, &m->L[l].down};
        int nm = 4;
        if (l == m->n_layer) {
            ms[0] = &m->lm;
            nm = 1;
        }
        for (int i = 0; i < nm; i++) {
            uint32_t sw = q4_stream_words(&ms[i]->sh), oo = ms[i]->sh.rows * ms[i]->sh.slices;
            if (sw > xw[ms[i]->slot])
                xw[ms[i]->slot] = sw;
            if (oo > ow[ms[i]->slot])
                ow[ms[i]->slot] = oo;
        }
    }
    uint32_t xo = 0, oo = 0;
    for (int s = 0; s < SLOT_N; s++) {
        m->x_off[s] = xo;
        m->o_off[s] = oo;
        xo += (xw[s] * 4u + 4095u) & ~4095u;
        oo += (ow[s] * 4u + 4095u) & ~4095u;
    }
    /* split prefill: GPU share of gate_up / down in whole row groups (~30%: the GPU runs one token
     * per dispatch at ~2.3x the CPU GEMM's time per row, measured). PIGPT_SPLIT=0 disables. */
    {
        const char *e = getenv("PIGPT_SPLIT");
        float f = e ? (float)atof(e) : 0.0f; /* off: CPU GEMM and GPU share one memory bus; measured slower */
        uint32_t gug = m->L[0].gu.sh.items / m->L[0].gu.sh.slices, dg = m->L[0].down.sh.items / m->L[0].down.sh.slices;
        m->split.gu_items = (uint32_t)(f * (float)gug + 0.5f) * m->L[0].gu.sh.slices;
        m->split.down_items = (uint32_t)(f * (float)dg + 0.5f) * m->L[0].down.sh.slices;
    }
    m->pf_x_stride = (q4_stream_words(&m->L[0].down.sh) * 4u + 255u) & ~255u;
    if ((q4_stream_words(&m->L[0].gu.sh) * 4u + 255u) / 256u * 256u > m->pf_x_stride)
        m->pf_x_stride = (q4_stream_words(&m->L[0].gu.sh) * 4u + 255u) & ~255u;
    m->pf_o_stride = (m->L[0].gu.sh.rows * m->L[0].gu.sh.slices * 4u + 255u) & ~255u;
    if (m->L[0].down.sh.rows * m->L[0].down.sh.slices * 4u > m->pf_o_stride)
        m->pf_o_stride = (m->L[0].down.sh.rows * m->L[0].down.sh.slices * 4u + 255u) & ~255u;
    m->pf_unif_off = u_used;
    if (v3d_bo_new(&m->dev, &m->code, 65536) || v3d_bo_new(&m->dev, &m->wbo, w_used) ||
        v3d_bo_new(&m->dev, &m->sbo, s_used) || v3d_bo_new(&m->dev, &m->ubo, u_used + 64u * QWEN_PREFILL_MAX + 4096) ||
        v3d_bo_new(&m->dev, &m->xbo, xo) || v3d_bo_new(&m->dev, &m->obo, oo) ||
        v3d_bo_new(&m->dev, &m->pxbo, m->pf_x_stride * QWEN_PREFILL_MAX) ||
        v3d_bo_new(&m->dev, &m->pobo, m->pf_o_stride * QWEN_PREFILL_MAX))
        return err_out(err, errlen, "GPU memory allocation failed", NULL);
    v3d_submit_list_only(&m->dev, &m->obo); /* the BO every job writes */
    memcpy(m->code.cpu, k4, kb4);
    memcpy((uint8_t *)m->code.cpu + 32768, k8, kb8); /* rpl-8 kernel at +32 KiB */

    /* pack weights: build in normal memory, then one sequential copy into the WC mapping */
    char name[96];
    for (uint32_t l = 0; l < m->n_layer; l++) {
        qlayer *L = &m->L[l];
        const gguf_tensor *t[8];
        const char *nm[8] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                             "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", NULL};
        const uint64_t d0[7] = {D, D, D, D, D, D, F}, d1[7] = {D, m->n_kv * m->hd, m->n_kv * m->hd, D, F, F, D};
        for (int i = 0; i < 7; i++) {
            snprintf(name, sizeof name, "blk.%u.%s", l, nm[i]);
            if (!(t[i] = need(g, name, GGUF_T_Q4_0, d0[i], d1[i])))
                return err_out(err, errlen, "missing or non-Q4_0 tensor", name);
        }
        struct { qmat *mt; rowsrc rs; } jobs[4] = {
            {&L->qkv, {{t[0]->data, t[1]->data, t[2]->data}, {D, m->n_kv * m->hd, m->n_kv * m->hd}, 3, D / 32 * 18}},
            {&L->o, {{t[3]->data}, {D}, 1, D / 32 * 18}},
            {&L->gu, {{t[4]->data, t[5]->data}, {F, F}, 2, D / 32 * 18}},
            {&L->down, {{t[6]->data}, {D}, 1, F / 32 * 18}},
        };
        for (int j = 0; j < 4; j++) {
            const q4_shape *sh = &jobs[j].mt->sh;
            uint32_t *wtmp = calloc(1, sh->w_bytes), *stmp = calloc(1, sh->s_bytes);
            if (!wtmp || !stmp)
                return err_out(err, errlen, "out of memory", NULL);
            pack_q40(sh, &jobs[j].rs, wtmp, stmp);
            memcpy((uint8_t *)m->wbo.cpu + jobs[j].mt->w_off, wtmp, sh->w_bytes);
            memcpy((uint8_t *)m->sbo.cpu + jobs[j].mt->s_off, stmp, sh->s_bytes);
            free(wtmp);
            free(stmp);
        }
        L->wq = t[0]->data;
        L->wk = t[1]->data;
        L->wv = t[2]->data;
        L->wo = t[3]->data;
        L->wg = t[4]->data;
        L->wu = t[5]->data;
        L->wd = t[6]->data;
        const gguf_tensor *an, *fn, *bq, *bk, *bv;
        snprintf(name, sizeof name, "blk.%u.attn_norm.weight", l);
        an = need(g, name, GGUF_T_F32, D, 1);
        snprintf(name, sizeof name, "blk.%u.ffn_norm.weight", l);
        fn = need(g, name, GGUF_T_F32, D, 1);
        snprintf(name, sizeof name, "blk.%u.attn_q.bias", l);
        bq = need(g, name, GGUF_T_F32, D, 1);
        snprintf(name, sizeof name, "blk.%u.attn_k.bias", l);
        bk = need(g, name, GGUF_T_F32, m->n_kv * m->hd, 1);
        snprintf(name, sizeof name, "blk.%u.attn_v.bias", l);
        bv = need(g, name, GGUF_T_F32, m->n_kv * m->hd, 1);
        if (!an || !fn || !bq || !bk || !bv)
            return err_out(err, errlen, "missing norm/bias tensors in layer", NULL);
        L->attn_norm = (const float *)an->data;
        L->ffn_norm = (const float *)fn->data;
        memcpy(L->bqkv, bq->data, D * 4u);
        memcpy(L->bqkv + D, bk->data, m->n_kv * m->hd * 4u);
        memcpy(L->bqkv + D + m->n_kv * m->hd, bv->data, m->n_kv * m->hd * 4u);
    }
    { /* lm_head = tied token embedding rows (lm_ids), requantized to Q4_0 (padding rows zero) */
        const size_t rb = D / 32 * 18;
        const uint32_t rows = m->lm.sh.rows;
        uint8_t *q4 = calloc((size_t)rows, rb);
        if (!q4)
            return err_out(err, errlen, "out of memory", NULL);
        float tmp[32];
        for (uint32_t r = 0; r < m->lm_n; r++) {
            const uint32_t id = (uint32_t)m->lm_ids[r];
            if (m->embd_type == GGUF_T_Q4_0) {
                memcpy(q4 + (size_t)r * rb, m->embd + (size_t)id * rb, rb);
                continue;
            }
            for (uint32_t gi = 0; gi < D / 32; gi++) {
                const uint8_t *b8 = m->embd + ((size_t)id * (D / 32) + gi) * 34;
                float dd = h2f(b8);
                for (int j = 0; j < 32; j++)
                    tmp[j] = (float)(int8_t)b8[2 + j] * dd;
                quant_block_q40(tmp, q4 + (size_t)r * rb + gi * 18);
            }
        }
        for (uint32_t r = m->lm_n; r < rows; r++) /* padding: d = 0, nibbles 8 -> logit 0 */
            for (uint32_t gi = 0; gi < D / 32; gi++)
                memset(q4 + (size_t)r * rb + gi * 18 + 2, 0x88, 16);
        const uint8_t *src = q4;
        rowsrc rs = {{src}, {rows}, 1, rb};
        uint32_t *wtmp = calloc(1, m->lm.sh.w_bytes), *stmp = calloc(1, m->lm.sh.s_bytes);
        if (!wtmp || !stmp)
            return err_out(err, errlen, "out of memory", NULL);
        pack_q40(&m->lm.sh, &rs, wtmp, stmp);
        memcpy((uint8_t *)m->wbo.cpu + m->lm.w_off, wtmp, m->lm.sh.w_bytes);
        memcpy((uint8_t *)m->sbo.cpu + m->lm.s_off, stmp, m->lm.sh.s_bytes);
        free(wtmp);
        free(stmp);
        free(q4);
    }
    /* dispatch headers */
    for (uint32_t l = 0; l <= m->n_layer; l++) {
        qmat *ms[4] = {&m->L[l].qkv, &m->L[l].o, &m->L[l].gu, &m->L[l].down};
        int nm = 4;
        if (l == m->n_layer) {
            ms[0] = &m->lm;
            nm = 1;
        }
        for (int i = 0; i < nm; i++)
            q4_uniforms(&ms[i]->sh, (uint32_t *)((uint8_t *)m->ubo.cpu + ms[i]->unif_off), m->wbo.gpu + ms[i]->w_off,
                        m->sbo.gpu + ms[i]->s_off, m->xbo.gpu + m->x_off[ms[i]->slot],
                        m->obo.gpu + m->o_off[ms[i]->slot]);
    }
    { /* Every x slot starts as a valid stream (zero input). A job can run on a slot before the CPU
       * has written it (the prefill's GPU warm-up), and the stream carries the TMU config words:
       * an all-zero slot hung the GPU (driver reset after ~1 s). */
        const qmat *rep[SLOT_N] = {&m->L[0].qkv, &m->L[0].o, &m->L[0].gu, &m->L[0].down, &m->lm};
        float *z = calloc(m->ffn > m->d ? m->ffn : m->d, sizeof(float));
        if (!z)
            return err_out(err, errlen, "out of memory", NULL);
        for (int s = 0; s < SLOT_N; s++)
            q4_quant_x(&rep[s]->sh, z, (uint32_t *)((uint8_t *)m->xbo.cpu + m->x_off[rep[s]->slot]), NULL, NULL);
        free(z);
        __asm__ volatile("dsb sy" ::: "memory");
    }
    /* CPU state */
    const size_t kv = (size_t)m->n_layer * ctx * m->n_kv * m->hd;
    m->kc = calloc(kv, 2);
    m->vc = calloc(kv, 2);
    m->att_sc_per = (size_t)ATT_MAXG * (ctx + 32);
    m->att_sc = malloc((size_t)omp_get_max_threads() * m->att_sc_per * sizeof(float));
    m->rope_cos = malloc((size_t)ctx * (m->hd / 2) * 4);
    m->rope_sin = malloc((size_t)ctx * (m->hd / 2) * 4);
    if (!m->rope_cos || !m->rope_sin)
        return err_out(err, errlen, "out of memory", NULL);
    for (uint32_t p = 0; p < ctx; p++)
        for (uint32_t i = 0; i < m->hd / 2; i++) {
            double theta = (double)p * pow((double)m->rope_base, -2.0 * (double)i / (double)m->hd);
            m->rope_cos[(size_t)p * (m->hd / 2) + i] = (float)cos(theta);
            m->rope_sin[(size_t)p * (m->hd / 2) + i] = (float)sin(theta);
        }
    m->x = calloc(D, 4);
    m->h = calloc(D, 4);
    m->qkv = calloc(m->qkv_rows, 4);
    m->att = calloc(D, 4);
    m->gu = calloc(2 * F, 4);
    m->act = calloc(F, 4);
    m->logits = calloc(m->lm.sh.rows, 4);
    m->tmp = calloc(m->lm.sh.rows > 4 * F ? m->lm.sh.rows : 4 * F, 4);
    if (!m->kc || !m->vc || !m->att_sc || !m->x || !m->h || !m->qkv || !m->att || !m->gu || !m->act || !m->logits || !m->tmp)
        return err_out(err, errlen, "out of memory", NULL);
    __asm__ volatile("dsb sy" ::: "memory");
    return 0;
}

void qwen_free(qwen *m)
{
    if (m->dev.fd > 0) {
        v3d_bo_free(&m->dev, &m->pobo);
        v3d_bo_free(&m->dev, &m->pxbo);
        v3d_bo_free(&m->dev, &m->obo);
        v3d_bo_free(&m->dev, &m->xbo);
        v3d_bo_free(&m->dev, &m->ubo);
        v3d_bo_free(&m->dev, &m->sbo);
        v3d_bo_free(&m->dev, &m->wbo);
        v3d_bo_free(&m->dev, &m->code);
        v3d_close(&m->dev);
    }
    free(m->kc);
    free(m->vc);
    free(m->att_sc);
    free(m->x);
    free(m->h);
    free(m->qkv);
    free(m->att);
    free(m->gu);
    free(m->act);
    free(m->logits);
    free(m->lm_ids);
    free(m->tmp);
    free(m->rope_cos);
    free(m->rope_sin);
    gguf_close(&m->g);
    memset(m, 0, sizeof *m);
}

void qwen_reset(qwen *m)
{
    m->pos = 0;
    memset(&m->st, 0, sizeof m->st);
}

/* ---------- CPU ops ---------- */

static void rmsnorm(float *o, const float *x, const float *w, uint32_t n, float eps)
{
    float ss = 0;
    for (uint32_t i = 0; i < n; i++)
        ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++)
        o[i] = x[i] * r * w[i];
}

/* NEOX-style rotation (pairs i, i + hd/2) at position pos, as llama.cpp uses for qwen2 */
static void rope_head(const qwen *m, float *v, uint32_t pos)
{
    const uint32_t half = m->hd / 2;
    const float *c = m->rope_cos + (size_t)pos * half, *sn = m->rope_sin + (size_t)pos * half;
    for (uint32_t i = 0; i < half; i++) {
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c[i] - x1 * sn[i];
        v[i + half] = x0 * sn[i] + x1 * c[i];
    }
}

/* exp(x) for float32x4 (Cephes-style: 2^n * p(r)), rel. error ~2e-7 over the softmax range */
static inline float32x4_t exp_ps(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, r);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, r);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, r);
    y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), y, vmulq_f32(r, r));
    int32x4_t n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(n));
}

static inline float32x4_t silu_ps(float32x4_t g) /* g / (1 + e^-g); reciprocal estimate + 2 Newton steps */
{
    const float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), exp_ps(vnegq_f32(g)));
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return vmulq_f32(g, r);
}

/* act[i] = silu(g[i]) * u[i]. Four independent vectors per step: the exp polynomial is one long
 * dependency chain, and one vector at a time ran at 8.4 ns/element vs 4.9 (tests/bench_swiglu.c). */
static void swiglu(float *act, const float *g, const float *u, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t s0 = silu_ps(vld1q_f32(g + i)), s1 = silu_ps(vld1q_f32(g + i + 4));
        const float32x4_t s2 = silu_ps(vld1q_f32(g + i + 8)), s3 = silu_ps(vld1q_f32(g + i + 12));
        vst1q_f32(act + i, vmulq_f32(s0, vld1q_f32(u + i)));
        vst1q_f32(act + i + 4, vmulq_f32(s1, vld1q_f32(u + i + 4)));
        vst1q_f32(act + i + 8, vmulq_f32(s2, vld1q_f32(u + i + 8)));
        vst1q_f32(act + i + 12, vmulq_f32(s3, vld1q_f32(u + i + 12)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vld1q_f32(g + i);
        float32x4_t e = exp_ps(vnegq_f32(gv));
        float32x4_t sig = vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), e));
        vst1q_f32(act + i, vmulq_f32(vmulq_f32(gv, sig), vld1q_f32(u + i)));
    }
    for (; i < n; i++)
        act[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

/* Attention, one KV head and the G query heads that share it at a time (G = 7 for Qwen2.5-0.5B).
 *
 * K is cached per (layer, KV head) in blocks of 4 positions, kb[t/4][d][4] (fp16): one 16-byte load
 * is 2 dims x 4 positions and each converted vector feeds G heads' lane-FMAs from registers. V is
 * cached per (layer, KV head) as [t][64]. The earlier head-at-a-time loop kept 16 q vectors live,
 * spilled to the stack and ran at ~90 ns per head-position (tests/bench_attn.c). hd == 64. */
static inline float32x4_t h4lo(uint16x8_t v) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v))); }
static inline float32x4_t h4hi(uint16x8_t v) { return vcvt_high_f32_f16(vreinterpretq_f16_u16(v)); }

/* sc[h][4b..4b+3] = scale * q_h . k_t for nblk blocks; lanes past the last position are don't-care */
static inline __attribute__((always_inline)) void att_scores(const float *q, const uint16_t *kb, uint32_t nblk,
                                                             float scale, float *sc, uint32_t ss, uint32_t G)
{
    for (uint32_t b = 0; b < nblk; b++) {
        const uint16_t *k = kb + (size_t)b * 256;
        float32x4_t a[ATT_MAXG], c[ATT_MAXG];
        for (uint32_t h = 0; h < G; h++)
            a[h] = c[h] = vdupq_n_f32(0);
        for (uint32_t d = 0; d < 64; d += 4) {
            const uint16x8_t k01 = vld1q_u16(k + 4 * d), k23 = vld1q_u16(k + 4 * d + 8);
            const float32x4_t k0 = h4lo(k01), k1 = h4hi(k01), k2 = h4lo(k23), k3 = h4hi(k23);
            for (uint32_t h = 0; h < G; h++) {
                const float32x4_t qh = vld1q_f32(q + h * 64 + d);
                a[h] = vfmaq_laneq_f32(a[h], k0, qh, 0);
                c[h] = vfmaq_laneq_f32(c[h], k1, qh, 1);
                a[h] = vfmaq_laneq_f32(a[h], k2, qh, 2);
                c[h] = vfmaq_laneq_f32(c[h], k3, qh, 3);
            }
        }
        for (uint32_t h = 0; h < G; h++)
            vst1q_f32(sc + h * ss + 4 * b, vmulq_n_f32(vaddq_f32(a[h], c[h]), scale));
    }
}

/* s[0..n-1] = softmax(s[0..n-1]) */
static void softmax_n(float *s, uint32_t n)
{
    float32x4_t mx4 = vdupq_n_f32(-INFINITY);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4)
        mx4 = vmaxq_f32(mx4, vld1q_f32(s + i));
    float mx = vmaxvq_f32(mx4);
    for (; i < n; i++)
        mx = fmaxf(mx, s[i]);
    float32x4_t sum4 = vdupq_n_f32(0);
    const float32x4_t m4 = vdupq_n_f32(mx);
    for (i = 0; i + 4 <= n; i += 4) {
        const float32x4_t e = exp_ps(vsubq_f32(vld1q_f32(s + i), m4));
        vst1q_f32(s + i, e);
        sum4 = vaddq_f32(sum4, e);
    }
    float sum = vaddvq_f32(sum4);
    for (; i < n; i++) {
        s[i] = expf(s[i] - mx);
        sum += s[i];
    }
    const float inv = 1.0f / sum;
    const float32x4_t inv4 = vdupq_n_f32(inv);
    for (i = 0; i + 4 <= n; i += 4)
        vst1q_f32(s + i, vmulq_f32(vld1q_f32(s + i), inv4));
    for (; i < n; i++)
        s[i] *= inv;
}

/* out[h] = sum_{t<n} p[h][t] v[t] for G heads. Positions go in tiles of 32 so a tile's V rows (4 KB)
 * stay in L1 while the 8 chunks of 8 dims pass over them. */
static inline __attribute__((always_inline)) void att_values(const float *p, uint32_t ps, const uint16_t *v, uint32_t n,
                                                             float *out, uint32_t G)
{
    memset(out, 0, (size_t)G * 64 * sizeof(float));
    for (uint32_t t0 = 0; t0 < n; t0 += 32) {
        const uint32_t t1 = t0 + 32 < n ? t0 + 32 : n;
        for (uint32_t d0 = 0; d0 < 64; d0 += 8) {
            float32x4_t o[ATT_MAXG], e[ATT_MAXG];
            for (uint32_t h = 0; h < G; h++) {
                o[h] = vld1q_f32(out + h * 64 + d0);
                e[h] = vld1q_f32(out + h * 64 + d0 + 4);
            }
            uint32_t t = t0;
            for (; t + 4 <= t1; t += 4) {
                const uint16_t *r = v + (size_t)t * 64 + d0;
                const uint16x8_t r0 = vld1q_u16(r), r1 = vld1q_u16(r + 64), r2 = vld1q_u16(r + 128),
                                 r3 = vld1q_u16(r + 192);
                const float32x4_t a0 = h4lo(r0), b0 = h4hi(r0), a1 = h4lo(r1), b1 = h4hi(r1);
                const float32x4_t a2 = h4lo(r2), b2 = h4hi(r2), a3 = h4lo(r3), b3 = h4hi(r3);
                for (uint32_t h = 0; h < G; h++) {
                    const float32x4_t ph = vld1q_f32(p + h * ps + t);
                    o[h] = vfmaq_laneq_f32(o[h], a0, ph, 0);
                    e[h] = vfmaq_laneq_f32(e[h], b0, ph, 0);
                    o[h] = vfmaq_laneq_f32(o[h], a1, ph, 1);
                    e[h] = vfmaq_laneq_f32(e[h], b1, ph, 1);
                    o[h] = vfmaq_laneq_f32(o[h], a2, ph, 2);
                    e[h] = vfmaq_laneq_f32(e[h], b2, ph, 2);
                    o[h] = vfmaq_laneq_f32(o[h], a3, ph, 3);
                    e[h] = vfmaq_laneq_f32(e[h], b3, ph, 3);
                }
            }
            for (; t < t1; t++) {
                const uint16x8_t r0 = vld1q_u16(v + (size_t)t * 64 + d0);
                const float32x4_t a0 = h4lo(r0), b0 = h4hi(r0);
                for (uint32_t h = 0; h < G; h++) {
                    const float32x4_t ph = vdupq_n_f32(p[h * ps + t]);
                    o[h] = vfmaq_f32(o[h], a0, ph);
                    e[h] = vfmaq_f32(e[h], b0, ph);
                }
            }
            for (uint32_t h = 0; h < G; h++) {
                vst1q_f32(out + h * 64 + d0, o[h]);
                vst1q_f32(out + h * 64 + d0 + 4, e[h]);
            }
        }
    }
}

static inline __attribute__((always_inline)) void att_group_g(const qwen *m, uint32_t l, uint32_t g, const float *q,
                                                              uint32_t n, float *out, float *sc, uint32_t G)
{
    const size_t base = ((size_t)l * m->n_kv + g) * m->ctx * 64;
    const uint32_t nblk = (n + 3) / 4;
    const uint32_t ss = ((4 * nblk + 15) / 16 | 1) * 16; /* odd number of cache lines: rows spread over L1 sets */
    att_scores(q, m->kc + base, nblk, 1.0f / sqrtf(64.0f), sc, ss, G);
    for (uint32_t h = 0; h < G; h++)
        softmax_n(sc + (size_t)h * ss, n);
    att_values(sc, ss, m->vc + base, n, out, G);
}

/* the query heads of KV head g (q, out: G x 64) at layer l over positions 0..n-1; sc: att_sc_per floats */
static void att_group(const qwen *m, uint32_t l, uint32_t g, const float *q, uint32_t n, float *out, float *sc)
{
    const uint32_t G = m->n_head / m->n_kv;
    if (G == 7) /* Qwen2.5-0.5B: 14 query heads over 2 KV heads; a constant G keeps the heads in registers */
        att_group_g(m, l, g, q, n, out, sc, 7);
    else
        att_group_g(m, l, g, q, n, out, sc, G);
}

/* decode: attention of query q (all heads) at position m->pos over the cache of layer l */
static void attention(qwen *m, uint32_t l, const float *q, float *out)
{
    const uint32_t G = m->n_head / m->n_kv, n = m->pos + 1;
    if (n > m->attn_par_min) {
#pragma omp parallel for schedule(static)
        for (uint32_t g = 0; g < m->n_kv; g++)
            att_group(m, l, g, q + g * G * 64, n, out + g * G * 64, m->att_sc + omp_get_thread_num() * m->att_sc_per);
        return;
    }
    for (uint32_t g = 0; g < m->n_kv; g++)
        att_group(m, l, g, q + g * G * 64, n, out + g * G * 64, m->att_sc);
}

static void store_kv(qwen *m, uint32_t l, uint32_t pos, const float *k, const float *v)
{
    for (uint32_t g = 0; g < m->n_kv; g++) {
        const size_t base = ((size_t)l * m->n_kv + g) * m->ctx * 64;
        uint16_t *kd = m->kc + base + (size_t)(pos & ~3u) * 64 + (pos & 3u), *vd = m->vc + base + (size_t)pos * 64;
        for (uint32_t d = 0; d < 64; d += 4) {
            const uint16x4_t kh = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k + g * 64 + d)));
            vst1_lane_u16(kd + 4 * d, kh, 0);
            vst1_lane_u16(kd + 4 * d + 4, kh, 1);
            vst1_lane_u16(kd + 4 * d + 8, kh, 2);
            vst1_lane_u16(kd + 4 * d + 12, kh, 3);
            vst1_u16(vd + d, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v + g * 64 + d))));
        }
    }
}

/* scalar float attention for the reference path (float cache) */
static void attention_ref(const qwen *m, uint32_t l, uint32_t pos, const float *kc, const float *vc, const float *q,
                          float *out)
{
    const uint32_t hd = m->hd, kvd = m->n_kv * hd, group = m->n_head / m->n_kv, n = pos + 1;
    const float scale = 1.0f / sqrtf((float)hd);
    const float *kb = kc + (size_t)l * m->ctx * kvd, *vb = vc + (size_t)l * m->ctx * kvd;
    float *scores = malloc((size_t)n * 4);
    for (uint32_t h = 0; h < m->n_head; h++) {
        const uint32_t kvh = h / group;
        const float *qh = q + h * hd;
        float mx = -INFINITY;
        for (uint32_t t = 0; t < n; t++) {
            const float *kt = kb + (size_t)t * kvd + kvh * hd;
            float sc = 0;
            for (uint32_t i = 0; i < hd; i++)
                sc += qh[i] * kt[i];
            sc *= scale;
            scores[t] = sc;
            if (sc > mx)
                mx = sc;
        }
        float sum = 0;
        for (uint32_t t = 0; t < n; t++) {
            scores[t] = expf(scores[t] - mx);
            sum += scores[t];
        }
        float *oh = out + h * hd;
        memset(oh, 0, hd * 4u);
        for (uint32_t t = 0; t < n; t++) {
            const float *vt = vb + (size_t)t * kvd + kvh * hd;
            float p = scores[t] / sum;
            for (uint32_t i = 0; i < hd; i++)
                oh[i] += p * vt[i];
        }
    }
    free(scores);
}

static void embed_row(const qwen *m, int tok, float *out)
{
    const uint32_t nb = m->d / 32;
    if (m->embd_type == GGUF_T_Q8_0) {
        const uint8_t *row = m->embd + (size_t)tok * nb * 34;
        for (uint32_t g = 0; g < nb; g++) {
            float d = h2f(row + g * 34);
            for (int j = 0; j < 32; j++)
                out[g * 32 + j] = (float)(int8_t)row[g * 34 + 2 + j] * d;
        }
    } else {
        const uint8_t *row = m->embd + (size_t)tok * nb * 18;
        for (uint32_t g = 0; g < nb; g++) {
            float d = h2f(row + g * 18);
            for (uint32_t j = 0; j < 32; j++)
                out[g * 32 + j] = ((float)q40_nib(row + g * 18, j) - 8.0f) * d;
        }
    }
}

/* ---------- GPU matvec ---------- */

/* Copy n floats out of a write-combined (uncached) GPU mapping. Each uncached load is its own bus
 * transaction, so throughput follows the number in flight: eight 64-byte loads per step read at
 * ~1.38 GB/s vs ~0.68 GB/s for memcpy (tests/probe_wcread.c). */
static void wc_read(float *dst, const float *src, size_t n)
{
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        const float32x4x4_t a = vld1q_f32_x4(src + i), b = vld1q_f32_x4(src + i + 16);
        const float32x4x4_t c = vld1q_f32_x4(src + i + 32), d = vld1q_f32_x4(src + i + 48);
        const float32x4x4_t e = vld1q_f32_x4(src + i + 64), f = vld1q_f32_x4(src + i + 80);
        const float32x4x4_t g = vld1q_f32_x4(src + i + 96), h = vld1q_f32_x4(src + i + 112);
        vst1q_f32_x4(dst + i, a);
        vst1q_f32_x4(dst + i + 16, b);
        vst1q_f32_x4(dst + i + 32, c);
        vst1q_f32_x4(dst + i + 48, d);
        vst1q_f32_x4(dst + i + 64, e);
        vst1q_f32_x4(dst + i + 80, f);
        vst1q_f32_x4(dst + i + 96, g);
        vst1q_f32_x4(dst + i + 112, h);
    }
    if (i < n)
        memcpy(dst + i, src + i, (n - i) * sizeof(float));
}

static void gemv(qwen *m, const qmat *mt, const float *in, float *out)
{
    uint64_t t0 = v3d_now_ns();
    uint32_t *xs = (uint32_t *)((uint8_t *)m->xbo.cpu + m->x_off[mt->slot]);
    q4_quant_x(&mt->sh, in, xs, NULL, NULL);
    __asm__ volatile("dsb sy" ::: "memory");
    uint64_t t1 = v3d_now_ns();
    v3d_dispatch(&m->dev, m->code.gpu + (mt->sh.rpl == 8 ? 32768u : 0u), m->ubo.gpu + mt->unif_off, 8);
    v3d_wait_spin(&m->dev, 5000000000ll);
    uint64_t t2 = v3d_now_ns();
    const uint32_t R = mt->sh.rows, S = mt->sh.slices;
    const float *o = (const float *)((const uint8_t *)m->obo.cpu + m->o_off[mt->slot]);
    if (S == 1) {
        wc_read(out, o, R);
    } else {
        wc_read(m->tmp, o, (size_t)R * S); /* one sequential pass over write-combined memory */
        uint32_t r = 0;
        for (; r + 4 <= R; r += 4) {
            float32x4_t s = vld1q_f32(m->tmp + r);
            for (uint32_t k = 1; k < S; k++)
                s = vaddq_f32(s, vld1q_f32(m->tmp + (size_t)k * R + r));
            vst1q_f32(out + r, s);
        }
        for (; r < R; r++) {
            float s = 0;
            for (uint32_t k = 0; k < S; k++)
                s += m->tmp[k * R + r];
            out[r] = s;
        }
    }
    uint64_t t3 = v3d_now_ns();
    m->st.quant_ns += (double)(t1 - t0);
    m->st.gpu_ns += (double)(t2 - t1);
    m->st.slot_gpu_ns[mt->slot] += (double)(t2 - t1);
    m->st.read_ns += (double)(t3 - t2);
    m->st.dispatches++;
}

const float *qwen_step(qwen *m, int token, int want_logits)
{
    if (m->pos >= m->ctx || token < 0 || (uint32_t)token >= m->vocab)
        return NULL;
    const uint32_t D = m->d, F = m->ffn, hd = m->hd, kvd = m->n_kv * hd;
    embed_row(m, token, m->x);
    for (uint32_t l = 0; l < m->n_layer; l++) {
        qlayer *L = &m->L[l];
        rmsnorm(m->h, m->x, L->attn_norm, D, m->eps);
        gemv(m, &L->qkv, m->h, m->qkv);
        uint64_t t0 = v3d_now_ns();
        for (uint32_t i = 0; i < m->qkv_rows; i++)
            m->qkv[i] += L->bqkv[i];
        float *q = m->qkv, *k = m->qkv + D, *v = m->qkv + D + kvd;
        for (uint32_t h = 0; h < m->n_head; h++)
            rope_head(m, q + h * hd, m->pos);
        for (uint32_t h = 0; h < m->n_kv; h++)
            rope_head(m, k + h * hd, m->pos);
        store_kv(m, l, m->pos, k, v);
        attention(m, l, q, m->att);
        uint64_t t1 = v3d_now_ns();
        m->st.attn_ns += (double)(t1 - t0);
        gemv(m, &L->o, m->att, m->h);
        for (uint32_t i = 0; i < D; i++)
            m->x[i] += m->h[i];
        rmsnorm(m->h, m->x, L->ffn_norm, D, m->eps);
        gemv(m, &L->gu, m->h, m->gu);
        swiglu(m->act, m->gu, m->gu + F, F);
        gemv(m, &L->down, m->act, m->h);
        for (uint32_t i = 0; i < D; i++)
            m->x[i] += m->h[i];
    }
    m->pos++;
    m->st.tokens++;
    if (!want_logits)
        return NULL;
    rmsnorm(m->h, m->x, m->out_norm, D, m->eps);
    gemv(m, &m->lm, m->h, m->logits);
    return m->logits;
}

/* ---------- batched prefill (CPU) ---------- */

typedef struct {
    float *X, *H, *QKV, *ATT, *GU, *A;
    q8blk *XQ;
    uint32_t cap;
} prefill_buf;

static prefill_buf PB;

static int pb_need(const qwen *m, uint32_t T)
{
    if (PB.cap >= T)
        return 0;
    free(PB.X);
    free(PB.H);
    free(PB.QKV);
    free(PB.ATT);
    free(PB.GU);
    free(PB.A);
    free(PB.XQ);
    PB.X = malloc((size_t)T * m->d * 4);
    PB.H = malloc((size_t)T * m->d * 4);
    PB.QKV = malloc((size_t)T * m->qkv_rows * 4);
    PB.ATT = malloc((size_t)T * m->d * 4);
    PB.GU = malloc((size_t)T * 2 * m->ffn * 4);
    PB.A = malloc((size_t)T * m->ffn * 4);
    PB.XQ = malloc((size_t)T * (m->ffn / 32) * sizeof(q8blk));
    PB.cap = T;
    return !PB.X || !PB.H || !PB.QKV || !PB.ATT || !PB.GU || !PB.A || !PB.XQ;
}

/* Queue the GPU's share (first `items` items) of matrix mt for every token row of in[T][K]. */
static void split_gpu_submit(qwen *m, const qmat *mt, uint32_t items, const float *in, uint32_t T)
{
    const uint64_t t0 = v3d_now_ns();
    const uint32_t K = mt->sh.cols;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t *xs = (uint32_t *)((uint8_t *)m->pxbo.cpu + (size_t)t * m->pf_x_stride);
        q4_quant_x(&mt->sh, in + (size_t)t * K, xs, NULL, NULL);
        uint32_t *u = (uint32_t *)((uint8_t *)m->ubo.cpu + m->pf_unif_off + 64u * t);
        q4_uniforms(&mt->sh, u, m->wbo.gpu + mt->w_off, m->sbo.gpu + mt->s_off, m->pxbo.gpu + t * m->pf_x_stride,
                    m->pobo.gpu + t * m->pf_o_stride);
        u[0] = items;
        __asm__ volatile("dsb sy" ::: "memory");
        v3d_dispatch(&m->dev, m->code.gpu + (mt->sh.rpl == 8 ? 32768u : 0u), m->ubo.gpu + m->pf_unif_off + 64u * t,
                     8);
    }
    m->st.pf_submit_ns += (double)(v3d_now_ns() - t0);
}

/* Wait for the queued split jobs and copy rows [0, rows) of each token's result into Y[t*ldy]. */
static void split_gpu_collect(qwen *m, const qmat *mt, uint32_t rows, uint32_t T, float *Y, uint32_t ldy)
{
    const uint64_t t0 = v3d_now_ns();
    v3d_wait_spin(&m->dev, 5000000000ll);
    const uint64_t t1 = v3d_now_ns();
    m->st.pf_wait_ns += (double)(t1 - t0);
    const uint32_t R = mt->sh.rows, S = mt->sh.slices;
    for (uint32_t t = 0; t < T; t++) {
        const float *o = (const float *)((const uint8_t *)m->pobo.cpu + (size_t)t * m->pf_o_stride);
        float *y = Y + (size_t)t * ldy;
        if (S == 1) {
            memcpy(y, o, rows * 4u);
        } else {
            for (uint32_t k = 0; k < S; k++)
                memcpy(m->tmp + k * rows, o + (size_t)k * R, rows * 4u);
            for (uint32_t r = 0; r < rows; r++) {
                float acc = 0;
                for (uint32_t k = 0; k < S; k++)
                    acc += m->tmp[k * rows + r];
                y[r] = acc;
            }
        }
    }
    m->st.pf_read_ns += (double)(v3d_now_ns() - t1);
}

static void gemm_t(qwen *m, const q40_rows *W, uint32_t R, uint32_t K, const q8blk *X, uint32_t T, float *Y,
                   uint32_t ldy)
{
    const uint64_t t0 = v3d_now_ns();
    gemm_q40_q8(W, R, K, X, T, Y, ldy);
    m->st.pf_gemm_ns += (double)(v3d_now_ns() - t0);
}

static const float *prefill_chunk(qwen *m, const int *tok, uint32_t T, int want_logits)
{
    const uint32_t D = m->d, F = m->ffn, hd = m->hd, kvd = m->n_kv * hd, Q = m->qkv_rows, pos0 = m->pos;
    if (pos0 + T > m->ctx || pb_need(m, T))
        return NULL;
    for (uint32_t t = 0; t < T; t++)
        embed_row(m, tok[t], PB.X + (size_t)t * D);
    for (uint32_t l = 0; l < m->n_layer; l++) {
        qlayer *L = &m->L[l];
        if (want_logits && l + 1 == m->n_layer) {
            /* The GPU sat idle through the CPU prefill and its first job after >= 100 ms idle runs
             * ~2 ms slow. A throwaway q|k|v GEMV now (stale input, output unused) overlaps this layer's
             * CPU work so the lm_head below starts warm. */
            v3d_dispatch(&m->dev, m->code.gpu + (m->L[0].qkv.sh.rpl == 8 ? 32768u : 0u),
                         m->ubo.gpu + m->L[0].qkv.unif_off, 8);
        }
#pragma omp parallel for schedule(static) if (T >= 32) /* a region costs ~50 us; serial wins for a turn */
        for (uint32_t t = 0; t < T; t++)
            rmsnorm(PB.H + (size_t)t * D, PB.X + (size_t)t * D, L->attn_norm, D, m->eps);
        q8_quant_rows(PB.H, T, D, PB.XQ);
        q40_rows wqkv = {{L->wq, L->wk, L->wv}, {D, kvd, kvd}, 3};
        gemm_t(m, &wqkv, Q, D, PB.XQ, T, PB.QKV, Q);
#pragma omp parallel for schedule(static) if (T >= 32)
        for (uint32_t t = 0; t < T; t++) {
            float *row = PB.QKV + (size_t)t * Q;
            for (uint32_t i = 0; i < Q; i++)
                row[i] += L->bqkv[i];
            for (uint32_t h = 0; h < m->n_head; h++)
                rope_head(m, row + h * hd, pos0 + t);
            for (uint32_t h = 0; h < m->n_kv; h++)
                rope_head(m, row + D + h * hd, pos0 + t);
            store_kv(m, l, pos0 + t, row + D, row + D + kvd);
        }
        const uint64_t ta0 = v3d_now_ns();
        { /* causal attention: token t sees positions <= pos0 + t; (token, KV head) pairs in parallel */
            const uint32_t G = m->n_head / m->n_kv;
#pragma omp parallel for schedule(dynamic, 1)
            for (uint32_t tg = 0; tg < T * m->n_kv; tg++) {
                const uint32_t t = tg / m->n_kv, g = tg % m->n_kv;
                att_group(m, l, g, PB.QKV + (size_t)t * Q + g * G * hd, pos0 + t + 1, PB.ATT + (size_t)t * D + g * G * hd,
                          m->att_sc + omp_get_thread_num() * m->att_sc_per);
            }
        }
        m->st.pf_attn_ns += (double)(v3d_now_ns() - ta0);
        q8_quant_rows(PB.ATT, T, D, PB.XQ);
        q40_rows wo = {{L->wo}, {D}, 1};
        gemm_t(m, &wo, D, D, PB.XQ, T, PB.H, D);
#pragma omp parallel for schedule(static) if (T >= 32)
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < D; i++)
                PB.X[(size_t)t * D + i] += PB.H[(size_t)t * D + i];
#pragma omp parallel for schedule(static) if (T >= 32)
        for (uint32_t t = 0; t < T; t++)
            rmsnorm(PB.H + (size_t)t * D, PB.X + (size_t)t * D, L->ffn_norm, D, m->eps);
        q8_quant_rows(PB.H, T, D, PB.XQ);
        { /* gate|up: GPU rows [0, g) for every token while the CPU does [g, 2F) */
            const uint32_t gi = m->split.gu_items, g = gi / L->gu.sh.slices * 16u * L->gu.sh.rpl;
            if (gi)
                split_gpu_submit(m, &L->gu, gi, PB.H, T);
            const size_t rb = (size_t)(D / 32) * 18;
            q40_rows wgu = g < F ? (q40_rows){{L->wg + g * rb, L->wu}, {F - g, F}, 2}
                                 : (q40_rows){{L->wu + (g - F) * rb}, {2 * F - g}, 1};
            gemm_t(m, &wgu, 2 * F - g, D, PB.XQ, T, PB.GU + g, 2 * F);
            if (gi)
                split_gpu_collect(m, &L->gu, g, T, PB.GU, 2 * F);
        }
#pragma omp parallel for schedule(static)
        for (uint32_t t = 0; t < T; t++)
            swiglu(PB.A + (size_t)t * F, PB.GU + (size_t)t * 2 * F, PB.GU + (size_t)t * 2 * F + F, F);
        q8_quant_rows(PB.A, T, F, PB.XQ);
        {
            const uint32_t di = m->split.down_items, g = di / L->down.sh.slices * 16u * L->down.sh.rpl;
            if (di)
                split_gpu_submit(m, &L->down, di, PB.A, T);
            const size_t rb = (size_t)(F / 32) * 18;
            q40_rows wd = {{L->wd + g * rb}, {D - g}, 1};
            gemm_t(m, &wd, D - g, F, PB.XQ, T, PB.H + g, D);
            if (di)
                split_gpu_collect(m, &L->down, g, T, PB.H, D);
        }
#pragma omp parallel for schedule(static) if (T >= 32)
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < D; i++)
                PB.X[(size_t)t * D + i] += PB.H[(size_t)t * D + i];
    }
    m->pos = pos0 + T;
    m->st.tokens += T;
    if (!want_logits)
        return NULL;
    rmsnorm(m->h, PB.X + (size_t)(T - 1) * D, m->out_norm, D, m->eps);
    gemv(m, &m->lm, m->h, m->logits);
    return m->logits;
}

const float *qwen_prefill(qwen *m, const int *tokens, uint32_t n)
{
    const float *lg = NULL;
    for (uint32_t i = 0; i < n; i += QWEN_PREFILL_MAX) {
        uint32_t T = n - i < QWEN_PREFILL_MAX ? n - i : QWEN_PREFILL_MAX, before = m->pos;
        lg = prefill_chunk(m, tokens + i, T, i + T == n);
        if (m->pos != before + T)
            return NULL; /* context full or out of memory */
    }
    return lg;
}

int qwen_pick(qwen *m, const float *logits, int cand)
{
    enum { MAXC = 64 };
    if (cand < 1)
        cand = 1;
    if (cand > MAXC)
        cand = MAXC;
    int idx[MAXC];
    float val[MAXC];
    int n = 0;
    for (uint32_t r = 0; r < m->lm_n; r++) { /* top-`cand` rows by Q4 logit */
        float v = logits[r];
        if (n < cand || v > val[n - 1]) {
            int k = n < cand ? n++ : n - 1;
            while (k > 0 && val[k - 1] < v) {
                val[k] = val[k - 1];
                idx[k] = idx[k - 1];
                k--;
            }
            val[k] = v;
            idx[k] = (int)r;
        }
    }
    float row[4096];
    int best = m->lm_ids[idx[0]];
    float bestv = -INFINITY;
    for (int c = 0; c < n; c++) { /* exact logit from the stored embedding */
        int id = m->lm_ids[idx[c]];
        embed_row(m, id, row);
        float s = 0;
        for (uint32_t i = 0; i < m->d; i++)
            s += row[i] * m->h[i];
        if (s > bestv) {
            bestv = s;
            best = id;
        }
    }
    return best;
}

int qwen_argmax(const float *v, uint32_t n)
{
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++)
        if (v[i] > v[best])
            best = i;
    return (int)best;
}

/* ---------- float reference (slow; validation only) ---------- */

struct qwen_ref {
    float *kc, *vc, *x, *h, *qkv, *att, *gu, *act, *logits, *row;
    uint32_t pos;
};

qwen_ref *qwen_ref_new(const qwen *m)
{
    qwen_ref *r = calloc(1, sizeof *r);
    size_t kv = (size_t)m->n_layer * m->ctx * m->n_kv * m->hd;
    r->kc = calloc(kv, 4);
    r->vc = calloc(kv, 4);
    r->x = calloc(m->d, 4);
    r->h = calloc(m->d, 4);
    r->qkv = calloc(m->qkv_rows, 4);
    r->att = calloc(m->d, 4);
    r->gu = calloc(2 * m->ffn, 4);
    r->act = calloc(m->ffn, 4);
    r->logits = calloc(m->vocab, 4);
    r->row = calloc(m->ffn > m->d ? m->ffn : m->d, 4);
    return r;
}

const float *qwen_ref_hidden(const qwen_ref *r) { return r->h; }

void qwen_ref_free(qwen_ref *r)
{
    if (!r)
        return;
    free(r->kc);
    free(r->vc);
    free(r->x);
    free(r->h);
    free(r->qkv);
    free(r->att);
    free(r->gu);
    free(r->act);
    free(r->logits);
    free(r->row);
    free(r);
}

/* y[0..rows) += W x for a Q4_0 tensor (float math, dequantized) */
static void ref_mv_q40(const gguf_tensor *t, const float *x, float *y)
{
    const uint32_t K = (uint32_t)t->dims[0], R = (uint32_t)t->dims[1], nb = K / 32;
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *row = t->data + (size_t)r * nb * 18;
        float acc = 0;
        for (uint32_t g = 0; g < nb; g++) {
            float d = h2f(row + g * 18), s = 0;
            for (uint32_t j = 0; j < 32; j++)
                s += ((float)q40_nib(row + g * 18, j) - 8.0f) * x[g * 32 + j];
            acc += s * d;
        }
        y[r] = acc;
    }
}

const float *qwen_ref_step(qwen_ref *r, const qwen *m, int token)
{
    const uint32_t D = m->d, F = m->ffn, hd = m->hd, kvd = m->n_kv * hd;
    embed_row(m, token, r->x);
    char name[96];
    for (uint32_t l = 0; l < m->n_layer; l++) {
        const qlayer *L = &m->L[l];
        rmsnorm(r->h, r->x, L->attn_norm, D, m->eps);
        const gguf_tensor *t;
        snprintf(name, sizeof name, "blk.%u.attn_q.weight", l);
        t = gguf_find(&m->g, name);
        ref_mv_q40(t, r->h, r->qkv);
        snprintf(name, sizeof name, "blk.%u.attn_k.weight", l);
        t = gguf_find(&m->g, name);
        ref_mv_q40(t, r->h, r->qkv + D);
        snprintf(name, sizeof name, "blk.%u.attn_v.weight", l);
        t = gguf_find(&m->g, name);
        ref_mv_q40(t, r->h, r->qkv + D + kvd);
        for (uint32_t i = 0; i < m->qkv_rows; i++)
            r->qkv[i] += L->bqkv[i];
        for (uint32_t h = 0; h < m->n_head; h++)
            rope_head(m, r->qkv + h * hd, r->pos);
        for (uint32_t h = 0; h < m->n_kv; h++)
            rope_head(m, r->qkv + D + h * hd, r->pos);
        size_t at = ((size_t)l * m->ctx + r->pos) * kvd;
        memcpy(r->kc + at, r->qkv + D, kvd * 4u);
        memcpy(r->vc + at, r->qkv + D + kvd, kvd * 4u);
        attention_ref(m, l, r->pos, r->kc, r->vc, r->qkv, r->att);
        snprintf(name, sizeof name, "blk.%u.attn_output.weight", l);
        ref_mv_q40(gguf_find(&m->g, name), r->att, r->h);
        for (uint32_t i = 0; i < D; i++)
            r->x[i] += r->h[i];
        rmsnorm(r->h, r->x, L->ffn_norm, D, m->eps);
        snprintf(name, sizeof name, "blk.%u.ffn_gate.weight", l);
        ref_mv_q40(gguf_find(&m->g, name), r->h, r->gu);
        snprintf(name, sizeof name, "blk.%u.ffn_up.weight", l);
        ref_mv_q40(gguf_find(&m->g, name), r->h, r->gu + F);
        for (uint32_t i = 0; i < F; i++) {
            float gt = r->gu[i];
            r->act[i] = gt / (1.0f + expf(-gt)) * r->gu[F + i];
        }
        snprintf(name, sizeof name, "blk.%u.ffn_down.weight", l);
        ref_mv_q40(gguf_find(&m->g, name), r->act, r->h);
        for (uint32_t i = 0; i < D; i++)
            r->x[i] += r->h[i];
    }
    rmsnorm(r->h, r->x, m->out_norm, D, m->eps);
    for (uint32_t v = 0; v < m->vocab; v++) {
        embed_row(m, (int)v, r->row);
        float s = 0;
        for (uint32_t i = 0; i < D; i++)
            s += r->row[i] * r->h[i];
        r->logits[v] = s;
    }
    r->pos++;
    return r->logits;
}
