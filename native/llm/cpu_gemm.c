/* cpu_gemm.c - see cpu_gemm.h. */
#include "cpu_gemm.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

void q8_quant_rows(const float *x, uint32_t T, uint32_t K, q8blk *out)
{
    const uint32_t nb = K / 32;
#pragma omp parallel for schedule(static)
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

/* 4 rows x up to 8 tokens; acc[t] lanes = the 4 rows */
static void tile_4x8(const uint8_t *const rows[4], uint32_t nb, const q8blk *X, uint32_t ldx, uint32_t nt,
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
        for (uint32_t t = 0; t < nt; t++) {
            const q8blk *xb = &X[(size_t)t * ldx + g];
            const int8x16_t xl = vld1q_s8(xb->q), xh = vld1q_s8(xb->q + 16);
            int16x8_t p[4];
            for (int i = 0; i < 4; i++) {
                int16x8_t a = vmull_s8(vget_low_s8(wl[i]), vget_low_s8(xl));
                a = vmlal_s8(a, vget_high_s8(wl[i]), vget_high_s8(xl));
                a = vmlal_s8(a, vget_low_s8(wh[i]), vget_low_s8(xh));
                a = vmlal_s8(a, vget_high_s8(wh[i]), vget_high_s8(xh));
                p[i] = a; /* |lane| <= 4 * 8 * 127 */
            }
            int16x8_t p01 = vpaddq_s16(p[0], p[1]), p23 = vpaddq_s16(p[2], p[3]);
            int32x4_t s = vpaddlq_s16(vpaddq_s16(p01, p23)); /* [row0 row1 row2 row3] */
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(s), vmulq_n_f32(dwv, xb->d));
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
#pragma omp parallel for schedule(static)
    for (uint32_t gi = 0; gi < ngroups; gi++) {
        const uint32_t r0 = gi * 4;
        const uint8_t *rows[4];
        for (int i = 0; i < 4; i++)
            rows[i] = row_at(W, r0 + (uint32_t)i, rb);
        for (uint32_t t0 = 0; t0 < T; t0 += 8) {
            uint32_t nt = T - t0 < 8 ? T - t0 : 8;
            tile_4x8(rows, nb, X + (size_t)t0 * nb, nb, nt, Y + (size_t)t0 * ldy, ldy, r0);
        }
    }
}
