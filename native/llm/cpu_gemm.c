/* cpu_gemm.c - see cpu_gemm.h. */
#include "cpu_gemm.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void q8_quant_rows(const float *x, uint32_t T, uint32_t K, q8blk *out)
{
    const uint32_t nb = K / 32;
#pragma omp parallel for schedule(static) if (T * nb >= 1024) /* small inputs: a region costs more */
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t g = 0; g < nb; g++) {
            const float *v = x + (size_t)t * K + g * 32;
            float32x4_t m = vdupq_n_f32(0);
            for (int j = 0; j < 32; j += 4)
                m = vmaxq_f32(m, vabsq_f32(vld1q_f32(v + j)));
            float amax = vmaxvq_f32(m), d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
            q8blk *o = &out[(size_t)t * nb + g];
            o->d = d;
            for (int j = 0; j < 32; j += 8) {
                int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j), id));
                int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + j + 4), id));
                int16x8_t h = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
                vst1_s8(o->q + j, vqmovn_s16(h));
            }
        }
}

static inline const uint8_t *row_at(const q40_rows *W, uint32_t r, size_t rb)
{
    for (uint32_t i = 0; i < W->n; i++) {
        if (r < W->rows[i])
            return W->part[i] + (size_t)r * rb;
        r -= W->rows[i];
    }
    return 0;
}

/* dot of 4 weight rows (lo = elements 0..15, hi = 16..31) with one token's block: int32x4 [r0..r3] */
static inline int32x4_t dot4(const int8x16_t wl[4], const int8x16_t wh[4], int8x16_t xl, int8x16_t xh)
{
    int16x8_t p0 = vmull_s8(vget_low_s8(wl[0]), vget_low_s8(xl));
    int16x8_t p1 = vmull_s8(vget_low_s8(wl[1]), vget_low_s8(xl));
    int16x8_t p2 = vmull_s8(vget_low_s8(wl[2]), vget_low_s8(xl));
    int16x8_t p3 = vmull_s8(vget_low_s8(wl[3]), vget_low_s8(xl));
    p0 = vmlal_high_s8(p0, wl[0], xl);
    p1 = vmlal_high_s8(p1, wl[1], xl);
    p2 = vmlal_high_s8(p2, wl[2], xl);
    p3 = vmlal_high_s8(p3, wl[3], xl);
    p0 = vmlal_s8(p0, vget_low_s8(wh[0]), vget_low_s8(xh));
    p1 = vmlal_s8(p1, vget_low_s8(wh[1]), vget_low_s8(xh));
    p2 = vmlal_s8(p2, vget_low_s8(wh[2]), vget_low_s8(xh));
    p3 = vmlal_s8(p3, vget_low_s8(wh[3]), vget_low_s8(xh));
    p0 = vmlal_high_s8(p0, wh[0], xh); /* |lane| <= 4 * 8 * 127 */
    p1 = vmlal_high_s8(p1, wh[1], xh);
    p2 = vmlal_high_s8(p2, wh[2], xh);
    p3 = vmlal_high_s8(p3, wh[3], xh);
    return vpaddlq_s16(vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3)));
}

/* 4 rows x up to 8 tokens; acc[t] lanes = the 4 rows. Two tokens per step for overlap. */
/* X element (token t, block g) is X[g * gs + t * ts] */
static void tile_4x8(const uint8_t *const rows[4], uint32_t nb, const q8blk *X, size_t gs, size_t ts, uint32_t nt,
                     float *Y, uint32_t ldy, uint32_t r0)
{
    float32x4_t acc[8];
    for (int t = 0; t < 8; t++)
        acc[t] = vdupq_n_f32(0);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    for (uint32_t g = 0; g < nb; g++) {
        int8x16_t wl[4], wh[4];
        uint16_t dh[4];
        for (int i = 0; i < 4; i++) {
            const uint8_t *b = rows[i] + (size_t)g * 18;
            memcpy(&dh[i], b, 2);
            uint8x16_t q = vld1q_u8(b + 2);
            wl[i] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), s8); /* elements 0..15 */
            wh[i] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), s8); /* elements 16..31 */
        }
        const float32x4_t dwv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dh)));
        uint32_t t = 0;
        for (; t + 2 <= nt; t += 2) {
            const q8blk *xa = &X[g * gs + t * ts], *xb = xa + ts;
            int32x4_t sa = dot4(wl, wh, vld1q_s8(xa->q), vld1q_s8(xa->q + 16));
            int32x4_t sb = dot4(wl, wh, vld1q_s8(xb->q), vld1q_s8(xb->q + 16));
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sa), vmulq_n_f32(dwv, xa->d));
            acc[t + 1] = vfmaq_f32(acc[t + 1], vcvtq_f32_s32(sb), vmulq_n_f32(dwv, xb->d));
        }
        if (t < nt) {
            const q8blk *xa = &X[g * gs + t * ts];
            int32x4_t sa = dot4(wl, wh, vld1q_s8(xa->q), vld1q_s8(xa->q + 16));
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sa), vmulq_n_f32(dwv, xa->d));
        }
    }
    for (uint32_t t = 0; t < nt; t++)
        vst1q_f32(Y + (size_t)t * ldy + r0, acc[t]);
}

void gemm_q40_q8(const q40_rows *W, uint32_t R, uint32_t K, const q8blk *X, uint32_t T, float *Y, uint32_t ldy)
{
    const uint32_t nb = K / 32;
    const size_t rb = (size_t)nb * 18;
    const uint32_t ngroups = R / 4;
    /* Wide rows (down_proj: K = 4864): 8 tokens' activations (8 x 5 KB) do not fit L1 next to the
     * weights and a tile walked them as 8 strided streams (19 vs 25 GMAC/s at 13 tokens). Repack
     * each 8-token group block-major, [g][t], so a tile reads one sequential stream. */
    const int repack = T > 1 && (size_t)nb * 8 * sizeof(q8blk) > 16384;
    static q8blk *pk;
    static size_t pk_cap;
    const size_t need = (size_t)T * nb;
    if (repack && need > pk_cap) {
        free(pk);
        pk = malloc(need * sizeof *pk);
        pk_cap = pk ? need : 0;
    }
    const q8blk *Xs = X;
    if (repack && pk) {
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            const uint32_t nt = T - t0 < 8 ? T - t0 : 8;
            q8blk *dst = pk + (size_t)t0 * nb;
            for (uint32_t g = 0; g < nb; g++)
                for (uint32_t t = 0; t < nt; t++)
                    dst[(size_t)g * nt + t] = X[(size_t)(t0 + t) * nb + g];
        }
        Xs = pk;
    }
    const int packed = Xs != X;
    /* dynamic: a thread preempted by another process (TTS, ASR, asterisk) no longer holds up the
     * whole region - receptionist TTFT p50 242 -> 227 ms, max 324 -> 297 (two runs each) */
#pragma omp parallel for schedule(dynamic, 8)
    for (uint32_t gi = 0; gi < ngroups; gi++) {
        const uint32_t r0 = gi * 4;
        const uint8_t *rows[4];
        for (int i = 0; i < 4; i++)
            rows[i] = row_at(W, r0 + (uint32_t)i, rb);
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            uint32_t nt = T - t0 < 8 ? T - t0 : 8;
            tile_4x8(rows, nb, Xs + (size_t)t0 * nb, packed ? nt : 1, packed ? 1 : nb, nt, Y + (size_t)t0 * ldy, ldy,
                     r0);
        }
    }
}
