/* gemma.c - see gemma.h. */
#include "gemma.h"

#include "cpu_gemm.h"

#include <arm_neon.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- fp16 / ggml block helpers (as in qwen.c) ---------- */

static float h2f(const uint8_t *p)
{
    uint16_t h;
    memcpy(&h, p, 2);
    return q4_f16_to_f32(h);
}

static inline uint32_t q40_nib(const uint8_t *blk, uint32_t j)
{
    const uint8_t *qs = blk + 2;
    return j < 16 ? (qs[j] & 15u) : (uint32_t)(qs[j - 16] >> 4);
}

static void quant_block_q40(const float *x, uint8_t *blk) /* llama.cpp's reference Q4_0 quantization */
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

/* Q6_K: 256 values per 210-byte block (ql[128], qh[64], int8 scales[16], f16 d), ggml's layout */
#define Q6K_BYTES 210u
static void deq_q6k(const uint8_t *row, uint32_t K, float *y)
{
    for (uint32_t b = 0; b < K / 256; b++) {
        const uint8_t *blk = row + (size_t)b * Q6K_BYTES, *ql = blk, *qh = blk + 128;
        const int8_t *sc = (const int8_t *)(blk + 192);
        const float d = h2f(blk + 208);
        float *yy = y + (size_t)b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                yy[n + l] = d * (float)sc[is] * (float)q1;
                yy[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                yy[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                yy[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

/* ---------- packing Q4_0 rows into the GPU layout (as in qwen.c) ---------- */

typedef struct {
    const uint8_t *part[3];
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
                for (uint32_t mm = 0; mm < 8; mm++) {
                    uint32_t P = 0, Q = 0;
                    for (uint32_t n = 0; n < 4; n++) {
                        uint32_t j = 4 * mm + n;
                        P |= q40_nib(b[0], j) << (4 * n) | q40_nib(b[1], j) << (16 + 4 * n);
                        Q |= q40_nib(b[2], j) << (4 * n) | q40_nib(b[3], j) << (16 + 4 * n);
                    }
                    size_t base = (size_t)bq * 256 + (mm / 2) * 64 + l * 4 + (mm % 2) * 2;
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

/* ---------- loading ---------- */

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

static const float *need_f32(const gguf_file *g, const char *fmt, uint32_t l, uint64_t n)
{
    char name[96];
    snprintf(name, sizeof name, fmt, l);
    const gguf_tensor *t = need(g, name, GGUF_T_F32, n, 1);
    return t ? (const float *)t->data : NULL;
}

/* Pick the GEMV split for an R x K matrix: rpl 8 (each x block serves two 64-row groups) when it
 * gives a multiple of 8 items (one or more per QPU), else more K slices, else rpl 4. */
static int choose_shape(q4_shape *sh, uint32_t R, uint32_t K)
{
    static const uint32_t opts[][2] = {{8, 1}, {8, 2}, {8, 4}, {4, 1}, {4, 2}, {4, 4}, {8, 8}, {4, 8}};
    for (unsigned i = 0; i < sizeof opts / sizeof *opts; i++)
        if (!q4_shape_init(sh, R, K, opts[i][1], opts[i][0]) && sh->items % 8 == 0)
            return 0;
    return q4_shape_init(sh, R, K, 1, R % 128 ? 4 : 8);
}

static int add_mat(gmat *mt, uint32_t rows, uint32_t cols, int slot, uint32_t *w_used, uint32_t *s_used, uint32_t *u_used)
{
    /* experiments: PG_QKV / PG_O / PG_GU / PG_DOWN / PG_PGATE / PG_PPROJ / PG_LM = "slices,rpl" */
    static const char *env[GS_N] = {"PG_QKV", "PG_O", "PG_GU", "PG_DOWN", "PG_PGATE", "PG_PPROJ", "PG_LM"};
    unsigned s = 0, r = 0;
    const char *e = getenv(env[slot]);
    if (e && sscanf(e, "%u,%u", &s, &r) == 2 && !q4_shape_init(&mt->sh, rows, cols, s, r))
        ;
    else if (slot == GS_DOWN && !q4_shape_init(&mt->sh, rows, cols, 8, 8))
        ; /* measured on the Pi: 8 K slices beat 2 for down (51 vs 59 ms per token over 35 layers) */
    else if (choose_shape(&mt->sh, rows, cols))
        return -1;
    mt->w_off = *w_used;
    mt->s_off = *s_used;
    mt->unif_off = *u_used;
    mt->slot = slot;
    *w_used += (mt->sh.w_bytes + 255u) & ~255u;
    *s_used += (mt->sh.s_bytes + 255u) & ~255u;
    *u_used += 64;
    return 0;
}

static int upload(gemma *m, const gmat *mt, const rowsrc *rs)
{
    const q4_shape *sh = &mt->sh;
    uint32_t *wtmp = calloc(1, sh->w_bytes), *stmp = calloc(1, sh->s_bytes);
    if (!wtmp || !stmp)
        return -1;
    pack_q40(sh, rs, wtmp, stmp);
    memcpy((uint8_t *)m->wbo.cpu + mt->w_off, wtmp, sh->w_bytes);
    memcpy((uint8_t *)m->sbo.cpu + mt->s_off, stmp, sh->s_bytes);
    free(wtmp);
    free(stmp);
    return 0;
}

int gemma_load(gemma *m, const char *path, uint32_t ctx, const int32_t *keep_ids, uint32_t n_keep, char *err,
               size_t errlen)
{
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->g, path))
        return err_out(err, errlen, "cannot read GGUF", path);
    gguf_file *g = &m->g;
    uint32_t kd = 0, kd_swa = 0, shared = 0;
    if (gguf_get_u32(g, "gemma4.block_count", &m->n_layer) || gguf_get_u32(g, "gemma4.embedding_length", &m->d) ||
        gguf_get_u32(g, "gemma4.attention.head_count", &m->n_head) ||
        gguf_get_u32(g, "gemma4.embedding_length_per_layer_input", &m->ple) ||
        gguf_get_u32(g, "gemma4.attention.sliding_window", &m->n_swa) ||
        gguf_get_u32(g, "gemma4.attention.shared_kv_layers", &shared) ||
        gguf_get_u32(g, "gemma4.attention.key_length", &kd) ||
        gguf_get_u32(g, "gemma4.attention.key_length_swa", &kd_swa) ||
        gguf_get_f32(g, "gemma4.attention.layer_norm_rms_epsilon", &m->eps) ||
        gguf_get_f32(g, "gemma4.rope.freq_base", &m->rope_base) ||
        gguf_get_f32(g, "gemma4.rope.freq_base_swa", &m->rope_base_swa))
        return err_out(err, errlen, "not a gemma4 GGUF (missing metadata)", NULL);
    if (gguf_get_f32(g, "gemma4.final_logit_softcapping", &m->softcap))
        m->softcap = 0;
    m->n_kv_layers = m->n_layer - shared;
    if (m->n_layer > GEMMA_MAX_LAYERS || m->n_kv_layers < 2 || m->n_head != 8 || kd != 512 || kd_swa != 256 ||
        ctx < 16 || ctx > 8192 || ctx % 4)
        return err_out(err, errlen, "this build expects Gemma 4 E2B geometry (8 heads, head dims 256/512)", NULL);
    m->ctx = ctx;
    const uint32_t D = m->d, P = m->ple, NL = m->n_layer;
    const gguf_tensor *emb = gguf_find(g, "token_embd.weight");
    if (!emb || emb->type != GGUF_T_Q6_K || emb->dims[0] != D)
        return err_out(err, errlen, "token_embd.weight must be Q6_K", NULL);
    m->vocab = (uint32_t)emb->dims[1];
    m->embd = emb->data;
    if (gguf_find(g, "output.weight"))
        return err_out(err, errlen, "untied output.weight not supported yet", NULL);
    const gguf_tensor *pe = need(g, "per_layer_token_embd.weight", GGUF_T_Q6_K, (uint64_t)NL * P, m->vocab);
    const gguf_tensor *pp = need(g, "per_layer_model_proj.weight", GGUF_T_F16, D, (uint64_t)NL * P);
    const gguf_tensor *on = need(g, "output_norm.weight", GGUF_T_F32, D, 1);
    const gguf_tensor *pn = need(g, "per_layer_proj_norm.weight", GGUF_T_F32, P, 1);
    const gguf_tensor *rf = need(g, "rope_freqs.weight", GGUF_T_F32, kd / 2, 1);
    if (!pe || !pp || !on || !pn || !rf)
        return err_out(err, errlen, "missing per-layer-embedding / norm / rope tensors", NULL);
    m->ple_embd = pe->data;
    m->ple_proj = (const uint16_t *)pp->data;
    m->out_norm = (const float *)on->data;
    m->ple_norm = (const float *)pn->data;
    m->rope_freqs = (const float *)rf->data;

    /* per-layer geometry: full attention where the attention tensors are 512 wide */
    char name[96];
    for (uint32_t l = 0; l < NL; l++) {
        glayer *L = &m->L[l];
        snprintf(name, sizeof name, "blk.%u.attn_q.weight", l);
        const gguf_tensor *tq = gguf_find(g, name);
        snprintf(name, sizeof name, "blk.%u.ffn_gate.weight", l);
        const gguf_tensor *tg = gguf_find(g, name);
        if (!tq || !tg || tq->dims[0] != D || tg->dims[0] != D)
            return err_out(err, errlen, "missing attn_q / ffn_gate", NULL);
        L->hd = (uint32_t)tq->dims[1] / m->n_head;
        L->full = L->hd == kd;
        L->ffn = (uint32_t)tg->dims[1];
        L->has_kv = l < m->n_kv_layers;
        L->kv_src = L->has_kv ? (int)l : (int)m->n_kv_layers - (L->full ? 1 : 2);
        if ((L->hd != kd && L->hd != kd_swa) || m->L[L->kv_src].full != L->full)
            return err_out(err, errlen, "unexpected layer geometry", NULL);
        if (L->ffn > m->ffn_max)
            m->ffn_max = L->ffn;
        if (m->n_head * L->hd > m->qdim_max)
            m->qdim_max = m->n_head * L->hd;
    }

    /* GPU matrix layout */
    uint32_t w_used = 0, s_used = 0, u_used = 0;
    for (uint32_t l = 0; l < NL; l++) {
        glayer *L = &m->L[l];
        const uint32_t qd = m->n_head * L->hd, qkv_rows = qd + (L->has_kv ? 2 * L->hd : 0);
        if (add_mat(&L->qkv, qkv_rows, D, GS_QKV, &w_used, &s_used, &u_used) ||
            add_mat(&L->o, D, qd, GS_O, &w_used, &s_used, &u_used) ||
            add_mat(&L->gu, 2 * L->ffn, D, GS_GU, &w_used, &s_used, &u_used) ||
            add_mat(&L->down, D, L->ffn, GS_DOWN, &w_used, &s_used, &u_used) ||
            add_mat(&L->pgate, P, D, GS_PGATE, &w_used, &s_used, &u_used) ||
            add_mat(&L->pproj, D, P, GS_PPROJ, &w_used, &s_used, &u_used))
            return err_out(err, errlen, "matrix shape does not fit the GPU kernel", NULL);
    }
    m->lm_n = keep_ids && n_keep ? n_keep : m->vocab;
    const uint32_t lm_rows = (m->lm_n + 1023u) & ~1023u; /* 8 rpl-8 items per QPU step, no K slices */
    m->lm_ids = malloc(lm_rows * sizeof *m->lm_ids);
    if (!m->lm_ids)
        return err_out(err, errlen, "out of memory", NULL);
    for (uint32_t i = 0; i < lm_rows; i++)
        m->lm_ids[i] = i < m->lm_n ? (keep_ids && n_keep ? keep_ids[i] : (int32_t)i) : -1;
    for (uint32_t i = 0; i < m->lm_n; i++)
        if (m->lm_ids[i] < 0 || (uint32_t)m->lm_ids[i] >= m->vocab)
            return err_out(err, errlen, "keep_ids out of range", NULL);
    if (add_mat(&m->lm, lm_rows, D, GS_LM, &w_used, &s_used, &u_used))
        return err_out(err, errlen, "vocab does not fit the GPU kernel", NULL);

    if (v3d_open(&m->dev))
        return err_out(err, errlen, "cannot open /dev/dri/renderD128 (v3d)", NULL);
    q4_shape s4, s8;
    q4_shape_init(&s4, 64, 1024, 1, 4);
    q4_shape_init(&s8, 128, 1024, 1, 8);
    uint32_t kb4, kb8;
    const uint64_t *k4 = q4_kernel(&s4, &kb4), *k8 = q4_kernel(&s8, &kb8);
    uint32_t xw[GS_N] = {0}, ow[GS_N] = {0};
    for (uint32_t l = 0; l <= NL; l++) {
        const gmat *ms[6];
        int nm = 6;
        if (l < NL) {
            const glayer *L = &m->L[l];
            const gmat *t[6] = {&L->qkv, &L->o, &L->gu, &L->down, &L->pgate, &L->pproj};
            memcpy(ms, t, sizeof t);
        } else {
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
    for (int s = 0; s < GS_N; s++) {
        m->x_off[s] = xo;
        m->o_off[s] = oo;
        xo += (xw[s] * 4u + 4095u) & ~4095u;
        oo += (ow[s] * 4u + 4095u) & ~4095u;
    }
    if (v3d_bo_new(&m->dev, &m->code, 65536) || v3d_bo_new(&m->dev, &m->wbo, w_used) ||
        v3d_bo_new(&m->dev, &m->sbo, s_used) || v3d_bo_new(&m->dev, &m->ubo, u_used + 4096) ||
        v3d_bo_new(&m->dev, &m->xbo, xo) || v3d_bo_new(&m->dev, &m->obo, oo))
        return err_out(err, errlen, "GPU memory allocation failed", NULL);
    v3d_submit_list_only(&m->dev, &m->obo);
    memcpy(m->code.cpu, k4, kb4);
    memcpy((uint8_t *)m->code.cpu + 32768, k8, kb8); /* rpl-8 kernel at +32 KiB */

    /* weights */
    for (uint32_t l = 0; l < NL; l++) {
        glayer *L = &m->L[l];
        const uint32_t hd = L->hd, qd = m->n_head * hd, F = L->ffn;
        const gguf_tensor *tq, *tk = NULL, *tv = NULL, *to, *tg, *tu, *td, *tpg, *tpp;
        snprintf(name, sizeof name, "blk.%u.attn_q.weight", l);
        tq = need(g, name, GGUF_T_Q4_0, D, qd);
        if (L->has_kv) {
            snprintf(name, sizeof name, "blk.%u.attn_k.weight", l);
            tk = need(g, name, GGUF_T_Q4_0, D, hd);
            snprintf(name, sizeof name, "blk.%u.attn_v.weight", l);
            tv = need(g, name, GGUF_T_Q4_0, D, hd);
        }
        snprintf(name, sizeof name, "blk.%u.attn_output.weight", l);
        to = need(g, name, GGUF_T_Q4_0, qd, D);
        snprintf(name, sizeof name, "blk.%u.ffn_gate.weight", l);
        tg = need(g, name, GGUF_T_Q4_0, D, F);
        snprintf(name, sizeof name, "blk.%u.ffn_up.weight", l);
        tu = need(g, name, GGUF_T_Q4_0, D, F);
        snprintf(name, sizeof name, "blk.%u.ffn_down.weight", l);
        td = need(g, name, GGUF_T_Q4_0, F, D);
        snprintf(name, sizeof name, "blk.%u.inp_gate.weight", l);
        tpg = need(g, name, GGUF_T_Q4_0, D, P);
        snprintf(name, sizeof name, "blk.%u.proj.weight", l);
        tpp = need(g, name, GGUF_T_Q4_0, P, D);
        if (!tq || (L->has_kv && (!tk || !tv)) || !to || !tg || !tu || !td || !tpg || !tpp)
            return err_out(err, errlen, "missing or non-Q4_0 matrix in layer", NULL);
        const size_t rbD = D / 32 * 18;
        rowsrc rqkv = L->has_kv ? (rowsrc){{tq->data, tk->data, tv->data}, {qd, hd, hd}, 3, rbD}
                                : (rowsrc){{tq->data}, {qd}, 1, rbD};
        rowsrc ro = {{to->data}, {D}, 1, qd / 32 * 18}, rgu = {{tg->data, tu->data}, {F, F}, 2, rbD};
        rowsrc rd = {{td->data}, {D}, 1, F / 32 * 18}, rpg = {{tpg->data}, {P}, 1, rbD}, rpp = {{tpp->data}, {D}, 1, P / 32 * 18};
        if (upload(m, &L->qkv, &rqkv) || upload(m, &L->o, &ro) || upload(m, &L->gu, &rgu) || upload(m, &L->down, &rd) ||
            upload(m, &L->pgate, &rpg) || upload(m, &L->pproj, &rpp))
            return err_out(err, errlen, "out of memory", NULL);
        L->wq = tq->data;
        L->wk = tk ? tk->data : NULL;
        L->wv = tv ? tv->data : NULL;
        L->wo = to->data;
        L->wg = tg->data;
        L->wu = tu->data;
        L->wd = td->data;
        L->wpg = tpg->data;
        L->wpp = tpp->data;
        L->attn_norm = need_f32(g, "blk.%u.attn_norm.weight", l, D);
        L->post_attn_norm = need_f32(g, "blk.%u.post_attention_norm.weight", l, D);
        L->ffn_norm = need_f32(g, "blk.%u.ffn_norm.weight", l, D);
        L->post_ffw_norm = need_f32(g, "blk.%u.post_ffw_norm.weight", l, D);
        L->post_norm = need_f32(g, "blk.%u.post_norm.weight", l, D);
        L->q_norm = need_f32(g, "blk.%u.attn_q_norm.weight", l, hd);
        L->k_norm = L->has_kv ? need_f32(g, "blk.%u.attn_k_norm.weight", l, hd) : NULL;
        const float *os = need_f32(g, "blk.%u.layer_output_scale.weight", l, 1);
        L->out_scale = os ? *os : 1.0f;
        if (!L->attn_norm || !L->post_attn_norm || !L->ffn_norm || !L->post_ffw_norm || !L->post_norm || !L->q_norm ||
            (L->has_kv && !L->k_norm))
            return err_out(err, errlen, "missing norm tensors in layer", NULL);
    }
    { /* lm_head: Latin-subset rows of the tied Q6_K embedding, requantized to Q4_0 */
        const size_t rb = D / 32 * 18, er = (size_t)(D / 256) * Q6K_BYTES;
        const uint32_t rows = m->lm.sh.rows;
        uint8_t *q4 = calloc((size_t)rows, rb);
        if (!q4)
            return err_out(err, errlen, "out of memory", NULL);
#pragma omp parallel for schedule(static)
        for (uint32_t r = 0; r < m->lm_n; r++) {
            float row[4096];
            deq_q6k(m->embd + (size_t)m->lm_ids[r] * er, D, row);
            for (uint32_t gi = 0; gi < D / 32; gi++)
                quant_block_q40(row + gi * 32, q4 + (size_t)r * rb + gi * 18);
        }
        for (uint32_t r = m->lm_n; r < rows; r++)
            for (uint32_t gi = 0; gi < D / 32; gi++)
                memset(q4 + (size_t)r * rb + gi * 18 + 2, 0x88, 16);
        rowsrc rs = {{q4}, {rows}, 1, rb};
        int bad = upload(m, &m->lm, &rs);
        free(q4);
        if (bad)
            return err_out(err, errlen, "out of memory", NULL);
    }
    for (uint32_t l = 0; l <= NL; l++) { /* dispatch headers */
        gmat *ms[6];
        int nm = 6;
        if (l < NL) {
            glayer *L = &m->L[l];
            gmat *t[6] = {&L->qkv, &L->o, &L->gu, &L->down, &L->pgate, &L->pproj};
            memcpy(ms, t, sizeof t);
        } else {
            ms[0] = &m->lm;
            nm = 1;
        }
        for (int i = 0; i < nm; i++)
            q4_uniforms(&ms[i]->sh, (uint32_t *)((uint8_t *)m->ubo.cpu + ms[i]->unif_off), m->wbo.gpu + ms[i]->w_off,
                        m->sbo.gpu + ms[i]->s_off, m->xbo.gpu + m->x_off[ms[i]->slot], m->obo.gpu + m->o_off[ms[i]->slot]);
    }
    { /* every x slot starts as a valid (zero-input) stream: an all-zero slot hangs the GPU */
        const gmat *rep[GS_N] = {&m->L[0].qkv, &m->L[0].o, &m->L[0].gu, &m->L[0].down, &m->L[0].pgate, &m->L[0].pproj, &m->lm};
        float *z = calloc(m->ffn_max > m->qdim_max ? m->ffn_max : m->qdim_max, sizeof(float));
        if (!z)
            return err_out(err, errlen, "out of memory", NULL);
        for (int s = 0; s < GS_N; s++)
            q4_quant_x(&rep[s]->sh, z, (uint32_t *)((uint8_t *)m->xbo.cpu + m->x_off[rep[s]->slot]), NULL, NULL);
        free(z);
        __asm__ volatile("dsb sy" ::: "memory");
    }
    /* CPU state */
    for (uint32_t l = 0; l < m->n_kv_layers; l++) {
        m->kc[l] = calloc((size_t)ctx * m->L[l].hd, 2);
        m->vc[l] = calloc((size_t)ctx * m->L[l].hd, 2);
        if (!m->kc[l] || !m->vc[l])
            return err_out(err, errlen, "out of memory", NULL);
    }
    m->cs_swa = malloc((size_t)ctx * kd_swa * sizeof(float)); /* [pos][hd/2][cos, sin] */
    m->cs_full = malloc((size_t)ctx * kd * sizeof(float));
    if (!m->cs_swa || !m->cs_full)
        return err_out(err, errlen, "out of memory", NULL);
    for (uint32_t p = 0; p < ctx; p++) { /* ggml_rope_ext, NEOX: theta_i = p * base^(-2i/n_rot) / factor_i */
        for (uint32_t i = 0; i < kd_swa / 2; i++) {
            const double th = (double)p * pow((double)m->rope_base_swa, -2.0 * i / (double)kd_swa);
            m->cs_swa[((size_t)p * (kd_swa / 2) + i) * 2] = (float)cos(th);
            m->cs_swa[((size_t)p * (kd_swa / 2) + i) * 2 + 1] = (float)sin(th);
        }
        for (uint32_t i = 0; i < kd / 2; i++) {
            const double th = (double)p * pow((double)m->rope_base, -2.0 * i / (double)kd) / (double)m->rope_freqs[i];
            m->cs_full[((size_t)p * (kd / 2) + i) * 2] = (float)cos(th);
            m->cs_full[((size_t)p * (kd / 2) + i) * 2 + 1] = (float)sin(th);
        }
    }
    const uint32_t QKV = m->qdim_max + 2 * kd;
    m->x = calloc(D, 4);
    m->h = calloc(D, 4);
    m->qkv = calloc(QKV, 4);
    m->att = calloc(m->qdim_max, 4);
    m->gu = calloc(2 * m->ffn_max, 4);
    m->act = calloc(m->ffn_max, 4);
    m->ple_in = calloc((size_t)NL * P, 4);
    m->pg = calloc(P, 4);
    m->logits = calloc(m->lm.sh.rows, 4);
    size_t tmpn = (size_t)m->lm.sh.rows;
    if (tmpn < (size_t)8 * m->ffn_max)
        tmpn = (size_t)8 * m->ffn_max;
    m->tmp = calloc(tmpn, 4);
    m->sc = calloc((size_t)m->n_head * ctx + 64, 4);
    m->att_part = calloc((size_t)4 * 8 * 512, 4);
    if (!m->x || !m->h || !m->qkv || !m->att || !m->gu || !m->act || !m->ple_in || !m->pg || !m->logits || !m->tmp || !m->sc || !m->att_part)
        return err_out(err, errlen, "out of memory", NULL);
    __asm__ volatile("dsb sy" ::: "memory");
    return 0;
}

void gemma_free(gemma *m)
{
    if (m->dev.fd > 0) {
        v3d_bo_free(&m->dev, &m->obo);
        v3d_bo_free(&m->dev, &m->xbo);
        v3d_bo_free(&m->dev, &m->ubo);
        v3d_bo_free(&m->dev, &m->sbo);
        v3d_bo_free(&m->dev, &m->wbo);
        v3d_bo_free(&m->dev, &m->code);
        v3d_close(&m->dev);
    }
    for (uint32_t l = 0; l < GEMMA_MAX_LAYERS; l++) {
        free(m->kc[l]);
        free(m->vc[l]);
    }
    free(m->cs_swa);
    free(m->cs_full);
    free(m->x);
    free(m->h);
    free(m->qkv);
    free(m->att);
    free(m->gu);
    free(m->act);
    free(m->ple_in);
    free(m->pg);
    free(m->logits);
    free(m->tmp);
    free(m->sc);
    free(m->att_part);
    free(m->lm_ids);
    gguf_close(&m->g);
    memset(m, 0, sizeof *m);
}

void gemma_reset(gemma *m)
{
    m->pos = 0;
    memset(&m->st, 0, sizeof m->st);
}

/* ---------- CPU ops ---------- */

static void rmsnorm(float *o, const float *x, const float *w, uint32_t n, float eps)
{
    float32x4_t s4 = vdupq_n_f32(0);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        s4 = vfmaq_f32(s4, v, v);
    }
    float ss = vaddvq_f32(s4);
    for (; i < n; i++)
        ss += x[i] * x[i];
    const float r = 1.0f / sqrtf(ss / (float)n + eps);
    if (w)
        for (i = 0; i < n; i++)
            o[i] = x[i] * r * w[i];
    else
        for (i = 0; i < n; i++)
            o[i] = x[i] * r;
}

/* NEOX rotation of one head (pairs i, i + hd/2) with a [hd/2][cos, sin] table row */
static void rope_head(float *v, const float *cs, uint32_t hd)
{
    const uint32_t half = hd / 2;
    for (uint32_t i = 0; i < half; i++) {
        const float c = cs[2 * i], s = cs[2 * i + 1], x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

static inline float32x4_t exp_ps(float32x4_t x) /* as in qwen.c */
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

/* ggml_gelu (tanh form): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) = x * sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)) */
static inline float32x4_t gelu_ps(float32x4_t x)
{
    const float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
    const float32x4_t z = vmulq_n_f32(vfmaq_n_f32(x, x3, 0.044715f), 1.5957691216057308f); /* 2*sqrt(2/pi) */
    const float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), exp_ps(vnegq_f32(z)));
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return vmulq_f32(x, r);
}

static inline float gelu_f(float x)
{
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

/* act[i] = gelu(g[i]) * u[i] (GEGLU) */
static void geglu(float *act, const float *g, const float *u, uint32_t n)
{
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t a = gelu_ps(vld1q_f32(g + i)), b = gelu_ps(vld1q_f32(g + i + 4));
        vst1q_f32(act + i, vmulq_f32(a, vld1q_f32(u + i)));
        vst1q_f32(act + i + 4, vmulq_f32(b, vld1q_f32(u + i + 4)));
    }
    for (; i < n; i++)
        act[i] = gelu_f(g[i]) * u[i];
}

static void softmax_n(float *s, uint32_t n)
{
    float mx = -INFINITY;
    for (uint32_t i = 0; i < n; i++)
        mx = fmaxf(mx, s[i]);
    float32x4_t sum4 = vdupq_n_f32(0);
    const float32x4_t m4 = vdupq_n_f32(mx);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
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
    for (i = 0; i < n; i++)
        s[i] *= inv;
}

static inline float32x4_t h4lo(uint16x8_t v) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v))); }
static inline float32x4_t h4hi(uint16x8_t v) { return vcvt_high_f32_f16(vreinterpretq_f16_u16(v)); }

/* Part of the attention of 8 query heads (q: 8 x hd) over one KV head: positions t0 .. t0+n-1 of a fp16
 * [t][hd] cache, scale 1 (Gemma 4 normalizes q and k instead). Leaves unnormalized results for a later
 * merge of parts: mx[h] = max score, sm[h] = sum exp(s - mx), out[h] = sum exp(s - mx) v. sc: 8*n. */
static void attend8_part(const float *q, const uint16_t *kc, const uint16_t *vc, uint32_t hd, uint32_t t0, uint32_t n,
                         float *sc, float *out, float *mx, float *sm)
{
    for (uint32_t t = 0; t < n; t++) {
        const uint16_t *k = kc + (size_t)(t0 + t) * hd;
        float32x4_t a[8];
        for (int h = 0; h < 8; h++)
            a[h] = vdupq_n_f32(0);
        for (uint32_t d = 0; d < hd; d += 8) {
            const uint16x8_t kk = vld1q_u16(k + d);
            const float32x4_t k0 = h4lo(kk), k1 = h4hi(kk);
            for (int h = 0; h < 8; h++) {
                a[h] = vfmaq_f32(a[h], k0, vld1q_f32(q + h * hd + d));
                a[h] = vfmaq_f32(a[h], k1, vld1q_f32(q + h * hd + d + 4));
            }
        }
        for (int h = 0; h < 8; h++)
            sc[(size_t)h * n + t] = vaddvq_f32(a[h]);
    }
    for (int h = 0; h < 8; h++) { /* local softmax numerators */
        float *s = sc + (size_t)h * n, m = -INFINITY;
        for (uint32_t t = 0; t < n; t++)
            m = fmaxf(m, s[t]);
        const float32x4_t m4 = vdupq_n_f32(m);
        float32x4_t s4 = vdupq_n_f32(0);
        uint32_t t = 0;
        for (; t + 4 <= n; t += 4) {
            const float32x4_t e = exp_ps(vsubq_f32(vld1q_f32(s + t), m4));
            vst1q_f32(s + t, e);
            s4 = vaddq_f32(s4, e);
        }
        float sum = vaddvq_f32(s4);
        for (; t < n; t++)
            sum += (s[t] = expf(s[t] - m));
        mx[h] = m;
        sm[h] = sum;
    }
    /* values in position tiles that stay in L1 (8 KB of V per tile) while every 8-dim chunk passes over them */
    memset(out, 0, (size_t)8 * hd * sizeof(float));
    const uint32_t tile = 4096 / hd;
    for (uint32_t ta = 0; ta < n; ta += tile) {
        const uint32_t tb = ta + tile < n ? ta + tile : n;
        for (uint32_t d = 0; d < hd; d += 8) {
            float32x4_t o[8], e[8];
            for (int h = 0; h < 8; h++) {
                o[h] = vld1q_f32(out + h * hd + d);
                e[h] = vld1q_f32(out + h * hd + d + 4);
            }
            for (uint32_t t = ta; t < tb; t++) {
                const uint16x8_t vv = vld1q_u16(vc + (size_t)(t0 + t) * hd + d);
                const float32x4_t v0 = h4lo(vv), v1 = h4hi(vv);
                for (int h = 0; h < 8; h++) {
                    const float p = sc[(size_t)h * n + t];
                    o[h] = vfmaq_n_f32(o[h], v0, p);
                    e[h] = vfmaq_n_f32(e[h], v1, p);
                }
            }
            for (int h = 0; h < 8; h++) {
                vst1q_f32(out + h * hd + d, o[h]);
                vst1q_f32(out + h * hd + d + 4, e[h]);
            }
        }
    }
}

/* full attention of 8 heads over n positions in one call (normalized) */
static void attend8(const float *q, const uint16_t *kc, const uint16_t *vc, uint32_t hd, uint32_t t0, uint32_t n, float *sc,
                    float *out)
{
    float mx[8], sm[8];
    attend8_part(q, kc, vc, hd, t0, n, sc, out, mx, sm);
    for (int h = 0; h < 8; h++) {
        const float inv = 1.0f / sm[h];
        for (uint32_t d = 0; d < hd; d++)
            out[h * hd + d] *= inv;
    }
}

static void store_kv(gemma *m, uint32_t l, uint32_t pos, const float *k, const float *v)
{
    const uint32_t hd = m->L[l].hd;
    uint16_t *kd = m->kc[l] + (size_t)pos * hd, *vd = m->vc[l] + (size_t)pos * hd;
    for (uint32_t d = 0; d < hd; d += 4) {
        vst1_u16(kd + d, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k + d))));
        vst1_u16(vd + d, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v + d))));
    }
}

/* q|k|v row of layer l at position pos: per-head norms, rope; stores K/V when the layer owns them */
static void qkv_post(gemma *m, uint32_t l, float *row, uint32_t pos)
{
    const glayer *L = &m->L[l];
    const uint32_t hd = L->hd, qd = m->n_head * hd;
    const float *cs = L->full ? m->cs_full + (size_t)pos * hd : m->cs_swa + (size_t)pos * hd;
    for (uint32_t h = 0; h < m->n_head; h++) {
        rmsnorm(row + h * hd, row + h * hd, L->q_norm, hd, m->eps);
        rope_head(row + h * hd, cs, hd);
    }
    if (L->has_kv) {
        float *k = row + qd, *v = row + qd + hd;
        rmsnorm(v, v, NULL, hd, m->eps);
        rmsnorm(k, k, L->k_norm, hd, m->eps);
        rope_head(k, cs, hd);
        store_kv(m, l, pos, k, v);
    }
}

/* Decode attention: positions split over 4 cores (flash-style merge of the parts) once there are enough
 * of them; at ~780 positions the single-core version cost 52 ms per token over 35 layers. */
static void attention_decode(gemma *m, uint32_t l, const float *q, uint32_t pos, float *out)
{
    const glayer *L = &m->L[l];
    const uint32_t src = (uint32_t)L->kv_src, hd = L->hd;
    const uint32_t t0 = L->full || pos < m->n_swa ? 0 : pos - m->n_swa + 1, n = pos - t0 + 1;
    if (n < 96) {
        attend8(q, m->kc[src], m->vc[src], hd, t0, n, m->sc, out);
        return;
    }
    float mx[4][8], sm[4][8];
    const uint32_t chunk = (n + 3) / 4;
#pragma omp parallel for num_threads(4) schedule(static, 1)
    for (int i = 0; i < 4; i++) {
        const uint32_t a = (uint32_t)i * chunk, b = a + chunk < n ? a + chunk : n;
        attend8_part(q, m->kc[src], m->vc[src], hd, t0 + a, b - a, m->sc + (size_t)i * 8 * chunk,
                     m->att_part + (size_t)i * 8 * hd, mx[i], sm[i]);
    }
    for (int h = 0; h < 8; h++) {
        float M = -INFINITY, S = 0, w[4];
        for (int i = 0; i < 4; i++)
            M = fmaxf(M, mx[i][h]);
        for (int i = 0; i < 4; i++) {
            w[i] = expf(mx[i][h] - M);
            S += sm[i][h] * w[i];
        }
        const float inv = 1.0f / S;
        for (int i = 0; i < 4; i++)
            w[i] *= inv;
        const float *p0 = m->att_part + (size_t)h * hd, *p1 = p0 + 8 * hd, *p2 = p1 + 8 * hd, *p3 = p2 + 8 * hd;
        for (uint32_t d = 0; d < hd; d += 4) {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(p0 + d), w[0]);
            acc = vfmaq_n_f32(acc, vld1q_f32(p1 + d), w[1]);
            acc = vfmaq_n_f32(acc, vld1q_f32(p2 + d), w[2]);
            acc = vfmaq_n_f32(acc, vld1q_f32(p3 + d), w[3]);
            vst1q_f32(out + h * hd + d, acc);
        }
    }
}

static void attention_at(gemma *m, uint32_t l, const float *q, uint32_t pos, float *out, float *sc)
{
    const glayer *L = &m->L[l];
    const uint32_t src = (uint32_t)L->kv_src;
    const uint32_t t0 = L->full || pos < m->n_swa ? 0 : pos - m->n_swa + 1;
    attend8(q, m->kc[src], m->vc[src], L->hd, t0, pos - t0 + 1, sc, out);
}

/* y[r] = sum_k W[r][k] x[k] for an F16 [R][K] matrix (K % 8 == 0) */
static void f16_mv(const uint16_t *W, uint32_t R, uint32_t K, const float *x, float *y)
{
#pragma omp parallel for schedule(static)
    for (uint32_t r = 0; r < R; r++) {
        const uint16_t *w = W + (size_t)r * K;
        float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
        for (uint32_t k = 0; k < K; k += 8) {
            const uint16x8_t ww = vld1q_u16(w + k);
            a = vfmaq_f32(a, h4lo(ww), vld1q_f32(x + k));
            b = vfmaq_f32(b, h4hi(ww), vld1q_f32(x + k + 4));
        }
        y[r] = vaddvq_f32(vaddq_f32(a, b));
    }
}

/* Y[t][r] = sum_k W[r][k] X[t][k] for T token rows: each fp16 weight row is read once for all T tokens
 * (the per-token version re-read the 27.5 MB PLE projection for every prompt token). */
static void f16_mm(const uint16_t *W, uint32_t R, uint32_t K, const float *X, uint32_t T, float *Y)
{
#pragma omp parallel for schedule(static)
    for (uint32_t r = 0; r < R; r++) {
        const uint16_t *w = W + (size_t)r * K;
        for (uint32_t t0 = 0; t0 < T; t0 += 4) {
            const uint32_t nt = T - t0 < 4 ? T - t0 : 4;
            float32x4_t a[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
            for (uint32_t k = 0; k < K; k += 8) {
                const uint16x8_t ww = vld1q_u16(w + k);
                const float32x4_t w0 = h4lo(ww), w1 = h4hi(ww);
                for (uint32_t j = 0; j < nt; j++) {
                    const float *x = X + (size_t)(t0 + j) * K + k;
                    a[j] = vfmaq_f32(vfmaq_f32(a[j], w0, vld1q_f32(x)), w1, vld1q_f32(x + 4));
                }
            }
            for (uint32_t j = 0; j < nt; j++)
                Y[(size_t)(t0 + j) * R + r] = vaddvq_f32(a[j]);
        }
    }
}

static void embed_row(const gemma *m, int tok, float *out)
{
    deq_q6k(m->embd + (size_t)tok * (m->d / 256) * Q6K_BYTES, m->d, out);
    const float s = sqrtf((float)m->d);
    for (uint32_t i = 0; i < m->d; i++)
        out[i] *= s;
}

/* per-layer inputs of one token: ple[l][j] (n_layer x ple) from its PLE projection proj (Wple x) */
static void ple_combine(const gemma *m, int tok, const float *proj, float *ple)
{
    const uint32_t P = m->ple, NL = m->n_layer, D = m->d;
    deq_q6k(m->ple_embd + (size_t)tok * (NL * P / 256) * Q6K_BYTES, NL * P, ple);
    const float eps = m->eps * (float)D, r2 = 1.0f / sqrtf(2.0f), ts = sqrtf((float)P) * r2;
    for (uint32_t l = 0; l < NL; l++) {
        const float *pj = proj + (size_t)l * P;
        float *pl = ple + (size_t)l * P;
        float ss = 0;
        for (uint32_t j = 0; j < P; j++)
            ss += pj[j] * pj[j];
        const float r = 1.0f / sqrtf(ss / (float)P + eps);
        for (uint32_t j = 0; j < P; j++)
            pl[j] = pj[j] * r * m->ple_norm[j] * r2 + pl[j] * ts;
    }
}

/* ---------- GPU matvec (as in qwen.c) ---------- */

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

static void gemv(gemma *m, const gmat *mt, const float *in, float *out)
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
        wc_read(m->tmp, o, (size_t)R * S);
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

static void add_normed(float *x, const float *y, const float *w, uint32_t n, float eps, float *tmp)
{
    rmsnorm(tmp, y, w, n, eps);
    for (uint32_t i = 0; i < n; i++)
        x[i] += tmp[i];
}

const float *gemma_step(gemma *m, int token, int want_logits)
{
    if (m->pos >= m->ctx || token < 0 || (uint32_t)token >= m->vocab)
        return NULL;
    const uint64_t ts0 = v3d_now_ns();
    const uint32_t D = m->d, P = m->ple;
    embed_row(m, token, m->x);
    uint64_t tp = v3d_now_ns();
    f16_mv(m->ple_proj, m->n_layer * P, D, m->x, m->tmp);
    ple_combine(m, token, m->tmp, m->ple_in);
    m->st.ple_ns += (double)(v3d_now_ns() - tp);
    float *nrm = m->tmp + (size_t)m->n_layer * P; /* tmp holds the PLE projection until here */
    for (uint32_t l = 0; l < m->n_layer; l++) {
        glayer *L = &m->L[l];
        const uint32_t F = L->ffn;
        rmsnorm(m->h, m->x, L->attn_norm, D, m->eps);
        gemv(m, &L->qkv, m->h, m->qkv);
        uint64_t t0 = v3d_now_ns();
        qkv_post(m, l, m->qkv, m->pos);
        attention_decode(m, l, m->qkv, m->pos, m->att);
        m->st.attn_ns += (double)(v3d_now_ns() - t0);
        gemv(m, &L->o, m->att, m->h);
        add_normed(m->x, m->h, L->post_attn_norm, D, m->eps, nrm);
        rmsnorm(m->h, m->x, L->ffn_norm, D, m->eps);
        gemv(m, &L->gu, m->h, m->gu);
        geglu(m->act, m->gu, m->gu + F, F);
        gemv(m, &L->down, m->act, m->h);
        add_normed(m->x, m->h, L->post_ffw_norm, D, m->eps, nrm);
        gemv(m, &L->pgate, m->x, m->pg);
        for (uint32_t j = 0; j < P; j++)
            m->pg[j] = gelu_f(m->pg[j]) * m->ple_in[(size_t)l * P + j];
        gemv(m, &L->pproj, m->pg, m->h);
        add_normed(m->x, m->h, L->post_norm, D, m->eps, nrm);
        if (L->out_scale != 1.0f)
            for (uint32_t i = 0; i < D; i++)
                m->x[i] *= L->out_scale;
    }
    m->pos++;
    m->st.tokens++;
    if (want_logits) {
        rmsnorm(m->h, m->x, m->out_norm, D, m->eps);
        gemv(m, &m->lm, m->h, m->logits);
    }
    m->st.cpu_ns += (double)(v3d_now_ns() - ts0); /* whole step */
    return want_logits ? m->logits : NULL;
}

/* ---------- batched prefill (CPU) ---------- */

typedef struct {
    float *X, *H, *QKV, *ATT, *GU, *A, *PLE, *PJ, *SC;
    q8blk *XQ;
    uint32_t cap;
} prefill_buf;

static prefill_buf PB;

static int pb_need(const gemma *m, uint32_t T)
{
    if (PB.cap >= T)
        return 0;
    free(PB.X);
    free(PB.H);
    free(PB.QKV);
    free(PB.ATT);
    free(PB.GU);
    free(PB.A);
    free(PB.PLE);
    free(PB.PJ);
    free(PB.SC);
    free(PB.XQ);
    const uint32_t QKV = m->qdim_max + 2 * 512;
    PB.X = malloc((size_t)T * m->d * 4);
    PB.H = malloc((size_t)T * m->d * 4);
    PB.QKV = malloc((size_t)T * QKV * 4);
    PB.ATT = malloc((size_t)T * m->qdim_max * 4);
    PB.GU = malloc((size_t)T * 2 * m->ffn_max * 4);
    PB.A = malloc((size_t)T * m->ffn_max * 4);
    PB.PLE = malloc((size_t)T * m->n_layer * m->ple * 4);
    PB.PJ = malloc((size_t)T * m->n_layer * m->ple * 4);
    PB.SC = malloc((size_t)omp_get_max_threads() * m->n_head * m->ctx * 4);
    PB.XQ = malloc((size_t)T * (m->ffn_max / 32) * sizeof(q8blk));
    PB.cap = T;
    return !PB.X || !PB.H || !PB.QKV || !PB.ATT || !PB.GU || !PB.A || !PB.PLE || !PB.PJ || !PB.SC || !PB.XQ;
}

static void gemm_t(gemma *m, const q40_rows *W, uint32_t R, uint32_t K, const q8blk *X, uint32_t T, float *Y, uint32_t ldy)
{
    const uint64_t t0 = v3d_now_ns();
    gemm_q40_q8(W, R, K, X, T, Y, ldy);
    m->st.pf_gemm_ns += (double)(v3d_now_ns() - t0);
}

static const float *prefill_chunk(gemma *m, const int *tok, uint32_t T, int want_logits)
{
    const uint32_t D = m->d, P = m->ple, NL = m->n_layer, pos0 = m->pos, QW = m->qdim_max + 2 * 512;
    if (pos0 + T > m->ctx || pb_need(m, T))
        return NULL;
    const uint64_t tp = v3d_now_ns();
    for (uint32_t t = 0; t < T; t++)
        embed_row(m, tok[t], PB.X + (size_t)t * D);
    f16_mm(m->ple_proj, NL * P, D, PB.X, T, PB.PJ);
    for (uint32_t t = 0; t < T; t++)
        ple_combine(m, tok[t], PB.PJ + (size_t)t * NL * P, PB.PLE + (size_t)t * NL * P);
    m->st.pf_ple_ns += (double)(v3d_now_ns() - tp);
    for (uint32_t l = 0; l < NL; l++) {
        glayer *L = &m->L[l];
        const uint32_t hd = L->hd, qd = m->n_head * hd, F = L->ffn, Q = qd + (L->has_kv ? 2 * hd : 0);
        for (uint32_t t = 0; t < T; t++)
            rmsnorm(PB.H + (size_t)t * D, PB.X + (size_t)t * D, L->attn_norm, D, m->eps);
        q8_quant_rows(PB.H, T, D, PB.XQ);
        q40_rows wqkv = L->has_kv ? (q40_rows){{L->wq, L->wk, L->wv}, {qd, hd, hd}, 3} : (q40_rows){{L->wq}, {qd}, 1};
        gemm_t(m, &wqkv, Q, D, PB.XQ, T, PB.QKV, QW);
        for (uint32_t t = 0; t < T; t++)
            qkv_post(m, l, PB.QKV + (size_t)t * QW, pos0 + t);
        const uint64_t ta = v3d_now_ns();
#pragma omp parallel for schedule(dynamic, 1)
        for (uint32_t t = 0; t < T; t++)
            attention_at(m, l, PB.QKV + (size_t)t * QW, pos0 + t, PB.ATT + (size_t)t * qd,
                         PB.SC + (size_t)omp_get_thread_num() * m->n_head * m->ctx);
        m->st.pf_attn_ns += (double)(v3d_now_ns() - ta);
        q8_quant_rows(PB.ATT, T, qd, PB.XQ);
        q40_rows wo = {{L->wo}, {D}, 1};
        gemm_t(m, &wo, D, qd, PB.XQ, T, PB.H, D);
        for (uint32_t t = 0; t < T; t++)
            add_normed(PB.X + (size_t)t * D, PB.H + (size_t)t * D, L->post_attn_norm, D, m->eps, m->tmp);
        for (uint32_t t = 0; t < T; t++)
            rmsnorm(PB.H + (size_t)t * D, PB.X + (size_t)t * D, L->ffn_norm, D, m->eps);
        q8_quant_rows(PB.H, T, D, PB.XQ);
        q40_rows wgu = {{L->wg, L->wu}, {F, F}, 2};
        gemm_t(m, &wgu, 2 * F, D, PB.XQ, T, PB.GU, 2 * F);
#pragma omp parallel for schedule(static)
        for (uint32_t t = 0; t < T; t++)
            geglu(PB.A + (size_t)t * F, PB.GU + (size_t)t * 2 * F, PB.GU + (size_t)t * 2 * F + F, F);
        q8_quant_rows(PB.A, T, F, PB.XQ);
        q40_rows wd = {{L->wd}, {D}, 1};
        gemm_t(m, &wd, D, F, PB.XQ, T, PB.H, D);
        for (uint32_t t = 0; t < T; t++)
            add_normed(PB.X + (size_t)t * D, PB.H + (size_t)t * D, L->post_ffw_norm, D, m->eps, m->tmp);
        q8_quant_rows(PB.X, T, D, PB.XQ);
        q40_rows wpg = {{L->wpg}, {P}, 1};
        gemm_t(m, &wpg, P, D, PB.XQ, T, PB.A, P);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t j = 0; j < P; j++)
                PB.A[(size_t)t * P + j] = gelu_f(PB.A[(size_t)t * P + j]) * PB.PLE[((size_t)t * NL + l) * P + j];
        q8_quant_rows(PB.A, T, P, PB.XQ);
        q40_rows wpp = {{L->wpp}, {D}, 1};
        gemm_t(m, &wpp, D, P, PB.XQ, T, PB.H, D);
        for (uint32_t t = 0; t < T; t++) {
            float *x = PB.X + (size_t)t * D;
            add_normed(x, PB.H + (size_t)t * D, L->post_norm, D, m->eps, m->tmp);
            if (L->out_scale != 1.0f)
                for (uint32_t i = 0; i < D; i++)
                    x[i] *= L->out_scale;
        }
    }
    m->pos = pos0 + T;
    m->st.tokens += T;
    if (!want_logits)
        return NULL;
    rmsnorm(m->h, PB.X + (size_t)(T - 1) * D, m->out_norm, D, m->eps);
    gemv(m, &m->lm, m->h, m->logits);
    return m->logits;
}

const float *gemma_prefill(gemma *m, const int *tokens, uint32_t n)
{
    const float *lg = NULL;
    for (uint32_t i = 0; i < n; i += GEMMA_PREFILL_MAX) {
        const uint32_t T = n - i < GEMMA_PREFILL_MAX ? n - i : GEMMA_PREFILL_MAX, before = m->pos;
        lg = prefill_chunk(m, tokens + i, T, i + T == n);
        if (m->pos != before + T)
            return NULL;
    }
    return lg;
}

/* ---------- output ---------- */

static float softcap(const gemma *m, float v) { return m->softcap ? m->softcap * tanhf(v / m->softcap) : v; }

float gemma_exact_logit(const gemma *m, int v)
{
    float row[4096];
    deq_q6k(m->embd + (size_t)v * (m->d / 256) * Q6K_BYTES, m->d, row);
    float s = 0;
    for (uint32_t i = 0; i < m->d; i++)
        s += row[i] * m->h[i];
    return softcap(m, s);
}

int gemma_pick(gemma *m, const float *logits, int cand)
{
    enum { MAXC = 64 };
    if (cand < 1)
        cand = 1;
    if (cand > MAXC)
        cand = MAXC;
    int idx[MAXC];
    float val[MAXC];
    int n = 0;
    for (uint32_t r = 0; r < m->lm_n; r++) {
        const float v = logits[r];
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
    int best = m->lm_ids[idx[0]];
    float bestv = -INFINITY;
    for (int c = 0; c < n; c++) {
        const int id = m->lm_ids[idx[c]];
        const float s = gemma_exact_logit(m, id);
        if (s > bestv) {
            bestv = s;
            best = id;
        }
    }
    return best;
}

/* ---------- float reference (slow; validation only) ---------- */

struct gemma_ref {
    float *kc[GEMMA_MAX_LAYERS], *vc[GEMMA_MAX_LAYERS];
    float *x, *h, *qkv, *att, *gu, *act, *ple, *pj, *pg, *logits, *row, *sc, *nrm;
    uint32_t pos;
};

gemma_ref *gemma_ref_new(const gemma *m)
{
    gemma_ref *r = calloc(1, sizeof *r);
    for (uint32_t l = 0; l < m->n_kv_layers; l++) {
        r->kc[l] = calloc((size_t)m->ctx * m->L[l].hd, 4);
        r->vc[l] = calloc((size_t)m->ctx * m->L[l].hd, 4);
    }
    r->x = calloc(m->d, 4);
    r->h = calloc(m->d, 4);
    r->qkv = calloc(m->qdim_max + 1024, 4);
    r->att = calloc(m->qdim_max, 4);
    r->gu = calloc(2 * m->ffn_max, 4);
    r->act = calloc(m->ffn_max, 4);
    r->ple = calloc((size_t)m->n_layer * m->ple, 4);
    r->pj = calloc((size_t)m->n_layer * m->ple, 4);
    r->pg = calloc(m->ple, 4);
    r->logits = calloc(m->vocab, 4);
    r->row = calloc(4096, 4);
    r->sc = calloc(m->ctx, 4);
    r->nrm = calloc(m->d, 4);
    return r;
}

const float *gemma_ref_hidden(const gemma_ref *r) { return r->h; }

void gemma_ref_free(gemma_ref *r)
{
    if (!r)
        return;
    for (uint32_t l = 0; l < GEMMA_MAX_LAYERS; l++) {
        free(r->kc[l]);
        free(r->vc[l]);
    }
    free(r->x);
    free(r->h);
    free(r->qkv);
    free(r->att);
    free(r->gu);
    free(r->act);
    free(r->ple);
    free(r->pj);
    free(r->pg);
    free(r->logits);
    free(r->row);
    free(r->sc);
    free(r->nrm);
    free(r);
}

/* y = W x for Q4_0 rows (float math, dequantized) */
static void ref_mv_q40(const uint8_t *W, uint32_t R, uint32_t K, const float *x, float *y)
{
    const uint32_t nb = K / 32;
#pragma omp parallel for schedule(static)
    for (uint32_t r = 0; r < R; r++) {
        const uint8_t *row = W + (size_t)r * nb * 18;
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

static void ref_attend(const gemma *m, const gemma_ref *r, uint32_t l, const float *q, float *out)
{
    const glayer *L = &m->L[l];
    const uint32_t hd = L->hd, src = (uint32_t)L->kv_src, pos = r->pos;
    const uint32_t t0 = L->full || pos < m->n_swa ? 0 : pos - m->n_swa + 1, n = pos - t0 + 1;
    for (uint32_t h = 0; h < m->n_head; h++) {
        const float *qh = q + h * hd;
        for (uint32_t t = 0; t < n; t++) {
            const float *k = r->kc[src] + (size_t)(t0 + t) * hd;
            float s = 0;
            for (uint32_t i = 0; i < hd; i++)
                s += qh[i] * k[i];
            r->sc[t] = s;
        }
        float mx = -INFINITY, sum = 0;
        for (uint32_t t = 0; t < n; t++)
            mx = fmaxf(mx, r->sc[t]);
        for (uint32_t t = 0; t < n; t++)
            sum += (r->sc[t] = expf(r->sc[t] - mx));
        float *oh = out + h * hd;
        memset(oh, 0, hd * 4u);
        for (uint32_t t = 0; t < n; t++) {
            const float *v = r->vc[src] + (size_t)(t0 + t) * hd, p = r->sc[t] / sum;
            for (uint32_t i = 0; i < hd; i++)
                oh[i] += p * v[i];
        }
    }
}

const float *gemma_ref_step(gemma_ref *r, const gemma *m, int token)
{
    const uint32_t D = m->d, P = m->ple, NL = m->n_layer;
    embed_row(m, token, r->x);
    f16_mv(m->ple_proj, NL * P, D, r->x, r->pj);
    ple_combine(m, token, r->pj, r->ple);
    for (uint32_t l = 0; l < NL; l++) {
        const glayer *L = &m->L[l];
        const uint32_t hd = L->hd, qd = m->n_head * hd, F = L->ffn;
        const float *cs = L->full ? m->cs_full + (size_t)r->pos * hd : m->cs_swa + (size_t)r->pos * hd;
        rmsnorm(r->h, r->x, L->attn_norm, D, m->eps);
        ref_mv_q40(L->wq, qd, D, r->h, r->qkv);
        for (uint32_t h = 0; h < m->n_head; h++) {
            rmsnorm(r->qkv + h * hd, r->qkv + h * hd, L->q_norm, hd, m->eps);
            rope_head(r->qkv + h * hd, cs, hd);
        }
        if (L->has_kv) {
            float *k = r->kc[l] + (size_t)r->pos * hd, *v = r->vc[l] + (size_t)r->pos * hd;
            ref_mv_q40(L->wk, hd, D, r->h, k);
            ref_mv_q40(L->wv, hd, D, r->h, v);
            rmsnorm(v, v, NULL, hd, m->eps);
            rmsnorm(k, k, L->k_norm, hd, m->eps);
            rope_head(k, cs, hd);
        }
        ref_attend(m, r, l, r->qkv, r->att);
        ref_mv_q40(L->wo, D, qd, r->att, r->h);
        add_normed(r->x, r->h, L->post_attn_norm, D, m->eps, r->nrm);
        rmsnorm(r->h, r->x, L->ffn_norm, D, m->eps);
        ref_mv_q40(L->wg, F, D, r->h, r->gu);
        ref_mv_q40(L->wu, F, D, r->h, r->gu + F);
        for (uint32_t i = 0; i < F; i++)
            r->act[i] = gelu_f(r->gu[i]) * r->gu[F + i];
        ref_mv_q40(L->wd, D, F, r->act, r->h);
        add_normed(r->x, r->h, L->post_ffw_norm, D, m->eps, r->nrm);
        ref_mv_q40(L->wpg, P, D, r->x, r->pg);
        for (uint32_t j = 0; j < P; j++)
            r->pg[j] = gelu_f(r->pg[j]) * r->ple[(size_t)l * P + j];
        ref_mv_q40(L->wpp, D, P, r->pg, r->h);
        add_normed(r->x, r->h, L->post_norm, D, m->eps, r->nrm);
        for (uint32_t i = 0; i < D; i++)
            r->x[i] *= L->out_scale;
    }
    rmsnorm(r->h, r->x, m->out_norm, D, m->eps);
#pragma omp parallel for schedule(static)
    for (uint32_t v = 0; v < m->vocab; v++) {
        float row[4096];
        deq_q6k(m->embd + (size_t)v * (D / 256) * Q6K_BYTES, D, row);
        float s = 0;
        for (uint32_t i = 0; i < D; i++)
            s += row[i] * r->h[i];
        r->logits[v] = softcap(m, s);
    }
    r->pos++;
    return r->logits;
}
