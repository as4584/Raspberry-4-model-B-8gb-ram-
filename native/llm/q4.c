/* q4.c - see q4.h. */
#include "q4.h"

#include "kernels/kernels_gen.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

int q4_shape_init(q4_shape *sh, uint32_t rows, uint32_t cols, uint32_t slices, uint32_t rpl)
{
    memset(sh, 0, sizeof *sh);
    const uint32_t group_rows = 16u * rpl;
    /* rpl 2 loops over 4-block groups; rpl 4 over single blocks */
    const uint32_t slice_quantum = rpl == 2 ? 128u : 32u;
    if ((rpl != 2 && rpl != 4 && rpl != 8) || !rows || rows % group_rows || !cols ||
        (slices != 1 && slices != 2 && slices != 4 && slices != 8) || cols % (slice_quantum * slices))
        return -1;
    sh->rows = rows;
    sh->cols = cols;
    sh->slices = slices;
    sh->rpl = rpl;
    sh->items = rows / group_rows * slices;
    sh->blocks_per_slice = cols / 32 / slices;
    sh->item_w_bytes = sh->blocks_per_slice * 256u * rpl;
    sh->item_s_bytes = sh->blocks_per_slice * 32u * rpl;
    /* both kernels read up to 1 KiB of weights past the last item (prefetch + fifo drain) */
    /* rpl 4 also prefetches GEMVX4_PF blocks ahead (lanes 64 B apart: up to 1 KiB per block) */
    sh->w_bytes = sh->items * sh->item_w_bytes + 1024u * (GEMVX4_PF + 2u);
    sh->s_bytes = sh->items * sh->item_s_bytes + 128u * (GEMVX4_PF + 2u);
    return 0;
}

uint16_t q4_f32_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff)
        return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0));
    if (e >= 31)
        return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10)
            return (uint16_t)sign;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1)))
            h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1)))
        h++; /* may carry into the exponent: still correct */
    return (uint16_t)(sign | h);
}

float q4_f16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023u, x;
    if (e == 0) {
        if (!m)
            x = sign;
        else { /* denormal */
            e = 1;
            while (!(m & 1024u)) {
                m <<= 1;
                e--;
            }
            m &= 1023u;
            x = sign | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31)
        x = sign | 0x7f800000u | (m << 13);
    else
        x = sign | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* one SWAR word: rows ra (low half) and rb (high half), inputs j0..j0+3 */
static uint32_t swar_word(const uint8_t *u, uint32_t K, uint32_t ra, uint32_t rb, uint32_t j0)
{
    uint32_t word = 0;
    for (uint32_t n = 0; n < 4; n++) {
        word |= (uint32_t)(u[(size_t)ra * K + j0 + n] & 15u) << (4 * n);
        word |= (uint32_t)(u[(size_t)rb * K + j0 + n] & 15u) << (16 + 4 * n);
    }
    return word;
}

static uint32_t scale_pair(const float *d, uint32_t kb, uint32_t ra, uint32_t rb, uint32_t g)
{
    return (uint32_t)q4_f32_to_f16(d[(size_t)ra * kb + g]) | ((uint32_t)q4_f32_to_f16(d[(size_t)rb * kb + g]) << 16);
}

void q4_pack(const q4_shape *sh, const uint8_t *u, const float *d, void *wv, void *sv)
{
    uint32_t *w = wv, *s = sv;
    const uint32_t K = sh->cols, kb = K / 32, nbs = sh->blocks_per_slice, gr = 16u * sh->rpl;
    memset(wv, 0, sh->w_bytes);
    memset(sv, 0, sh->s_bytes);
    for (uint32_t it = 0; it < sh->items; it++) {
        uint32_t rg = it / sh->slices, sl = it % sh->slices;
        uint32_t *wi = w + it * (sh->item_w_bytes / 4), *si = s + it * (sh->item_s_bytes / 4);
        for (uint32_t bb = 0; bb < nbs; bb++) {
            uint32_t g = sl * nbs + bb;
            for (uint32_t l = 0; l < 16; l++) {
                uint32_t ra = rg * gr + l, rb = ra + 16;
                if (sh->rpl == 2) {
                    /* block: two 256 B steps (lanes' words 0-3, then 4-7); scales 64 B */
                    for (uint32_t k = 0; k < 8; k++)
                        wi[bb * 128 + (k / 4) * 64 + l * 4 + (k % 4)] = swar_word(u, K, ra, rb, g * 32 + 4 * k);
                    si[bb * 16 + l] = scale_pair(d, kb, ra, rb, g);
                } else {
                    /* per 64-row group and block: four 256 B lookups L1..L4, lane's 16 B =
                     * P_2k Q_2k P_2k+1 Q_2k+1; scales 128 B, lane's 8 B = sP sQ. rpl 8: the two
                     * groups of an item alternate per block (b0g0 b0g1 b1g0 ...) */
                    const uint32_t ng = sh->rpl / 4;
                    for (uint32_t gg = 0; gg < ng; gg++) {
                        uint32_t a0 = rg * gr + gg * 64 + l, b0 = a0 + 16, c0 = a0 + 32, d0 = a0 + 48;
                        uint32_t blk = bb * ng + gg;
                        for (uint32_t m = 0; m < 8; m++) {
                            uint32_t base = blk * 256 + (m / 2) * 64 + l * 4 + (m % 2) * 2;
                            wi[base] = swar_word(u, K, a0, b0, g * 32 + 4 * m);
                            wi[base + 1] = swar_word(u, K, c0, d0, g * 32 + 4 * m);
                        }
                        si[blk * 32 + l * 2] = scale_pair(d, kb, a0, b0, g);
                        si[blk * 32 + l * 2 + 1] = scale_pair(d, kb, c0, d0, g);
                    }
                }
            }
        }
    }
}

/* words per K slice: rpl 2 = config P + one GEMV_PATTERN per 4-block group;
 * rpl 4 = two prologue configs + one GEMVX4_PATTERN per block */
static uint32_t slice_words(const q4_shape *sh)
{
    if (sh->rpl == 2)
        return 1u + sh->blocks_per_slice / 4u * GEMV_PATTERN_LEN;
    return 2u * GEMVX4_PF + 2u + sh->blocks_per_slice * GEMVX4_PATTERN_LEN;
}

uint32_t q4_stream_words(const q4_shape *sh) { return sh->slices * slice_words(sh); }

/* Fast path for the 4/8-rows-per-lane kernels (the engine's hot path, ~100 calls per token):
 * NEON quantization, one block assembled in cached memory, then one sequential copy into the
 * write-combined stream. Same rounding as the reference path (round half to even). */
/* The x4 stream block layout gen.py emits today: x0-3 V4 x4-11 V4 x12-19 V2 x20-23 V4 x24-31 V4 C' dx
 * (1000 = vec4 config, 1001 = vec2 config, 32 = dx, 33 = C'). quant_x_x4 writes this layout with
 * vector stores and falls back to the table walk if the generator ever changes it. */
static const uint16_t X4_LAYOUT[] = {0,  1,  2,  3,    1000, 4,  5,  6,  7,  8,  9,  10, 11, 1000,
                                     12, 13, 14, 15,   16,   17, 18, 19, 1001, 20, 21, 22, 23, 1000,
                                     24, 25, 26, 27,   28,   29, 30, 31, 1000, 33, 32};

static void quant_x_x4(const q4_shape *sh, const float *x, uint32_t *wc_stream)
{
    const uint32_t nbs = sh->blocks_per_slice, per_slice = slice_words(sh);
    /* Built in cached memory, then one sequential copy into the write-combined stream: scattered
     * 4- and 16-byte stores straight into the mapping ran ~25% slower than the whole x-quant. */
    static __thread uint32_t *buf;
    static __thread size_t cap;
    const size_t words = (size_t)sh->slices * per_slice;
    if (words > cap) {
        free(buf);
        cap = words + 1024;
        buf = malloc(cap * 4);
        if (!buf) {
            cap = 0;
            return;
        }
    }
    uint32_t *stream = buf;
    const int32x4_t lim = vdupq_n_s32(127), nlim = vdupq_n_s32(-127);
    uint32_t blk[34], out[GEMVX4_PATTERN_LEN + 4];
    const int fixed = sizeof X4_LAYOUT == sizeof GEMVX4_PATTERN && !memcmp(X4_LAYOUT, GEMVX4_PATTERN, sizeof X4_LAYOUT);
    for (uint32_t sl = 0; sl < sh->slices; sl++) {
        uint32_t *o = stream + sl * per_slice;
        uint32_t pro[2 * GEMVX4_PF + 2];
        for (uint32_t i = 0; i < 2u * GEMVX4_PF; i++)
            pro[i] = GEMVX4_CFG_PF;
        pro[2 * GEMVX4_PF] = pro[2 * GEMVX4_PF + 1] = GEMVX4_CFG_V4;
        memcpy(o, pro, sizeof pro);
        o += 2 * GEMVX4_PF + 2;
        for (uint32_t bb = 0; bb < nbs; bb++) {
            const float *v = x + (size_t)(sl * nbs + bb) * 32;
            float32x4_t a[8];
            float32x4_t m = vdupq_n_f32(0);
            for (int i = 0; i < 8; i++) {
                a[i] = vld1q_f32(v + 4 * i);
                m = vmaxq_f32(m, vabsq_f32(a[i]));
            }
            float amax = vmaxvq_f32(m), dx = amax / 127.0f, inv = dx > 0 ? 1.0f / dx : 0.0f;
            int32x4_t sum = vdupq_n_s32(0);
            uint32x4_t q[8];
            for (int i = 0; i < 8; i++) {
                int32x4_t qi = vcvtnq_s32_f32(vmulq_n_f32(a[i], inv));
                qi = vmaxq_s32(vminq_s32(qi, lim), nlim);
                sum = vaddq_s32(sum, qi);
                q[i] = vreinterpretq_u32_s32(qi);
            }
            uint32_t dxw;
            memcpy(&dxw, &dx, 4);
            const uint32_t cp = (uint32_t)(8 * vaddvq_s32(sum)) * 65537u - 32768u;
            if (fixed) {
                vst1q_u32(o, q[0]);
                o[4] = GEMVX4_CFG_V4;
                vst1q_u32(o + 5, q[1]);
                vst1q_u32(o + 9, q[2]);
                o[13] = GEMVX4_CFG_V4;
                vst1q_u32(o + 14, q[3]);
                vst1q_u32(o + 18, q[4]);
                o[22] = GEMVX4_CFG_V2;
                vst1q_u32(o + 23, q[5]);
                o[27] = GEMVX4_CFG_V4;
                vst1q_u32(o + 28, q[6]);
                vst1q_u32(o + 32, q[7]);
                o[36] = GEMVX4_CFG_V4;
                o[37] = cp;
                o[38] = dxw;
                o += GEMVX4_PATTERN_LEN;
                continue;
            }
            for (int i = 0; i < 8; i++)
                vst1q_u32(blk + 4 * i, q[i]);
            blk[32] = dxw;
            blk[33] = cp;
            for (uint32_t i = 0; i < GEMVX4_PATTERN_LEN; i++) {
                uint32_t e = GEMVX4_PATTERN[i];
                out[i] = e == 1000 ? GEMVX4_CFG_V4 : e == 1001 ? GEMVX4_CFG_V2 : e == 1002 ? GEMVX4_CFG_PF : blk[e];
            }
            memcpy(o, out, GEMVX4_PATTERN_LEN * 4u);
            o += GEMVX4_PATTERN_LEN;
        }
    }
    memcpy(wc_stream, buf, words * 4);
}

void q4_quant_x(const q4_shape *sh, const float *x, uint32_t *stream, int8_t *xq, float *dxo)
{
    if (sh->rpl != 2 && !xq && !dxo) {
        quant_x_x4(sh, x, stream);
        return;
    }
    const uint32_t nbs = sh->blocks_per_slice, per_slice = slice_words(sh);
    const uint32_t cfg2[3] = {GEMV_CFG_L0, GEMV_CFG_L1, GEMV_CFG_L2};
    uint32_t blk[34 * 4]; /* one 4-block group: x0..x31, dx, C' per block */
    for (uint32_t sl = 0; sl < sh->slices; sl++) {
        uint32_t *o = stream + sl * per_slice;
        if (sh->rpl == 2) {
            *o++ = GEMV_CFG_P;
        } else {
            for (uint32_t i = 0; i < 2u * GEMVX4_PF; i++)
                *o++ = GEMVX4_CFG_PF;
            *o++ = GEMVX4_CFG_V4;
            *o++ = GEMVX4_CFG_V4;
        }
        const uint32_t gsz = sh->rpl == 2 ? 4u : 1u; /* blocks per pattern repetition */
        for (uint32_t grp = 0; grp < nbs / gsz; grp++) {
            for (uint32_t k = 0; k < gsz; k++) {
                uint32_t g = sl * nbs + grp * gsz + k;
                float amax = 0;
                for (uint32_t j = 0; j < 32; j++)
                    amax = fmaxf(amax, fabsf(x[g * 32 + j]));
                float dx = amax / 127.0f, inv = dx > 0 ? 1.0f / dx : 0.0f;
                int32_t sum = 0;
                for (uint32_t j = 0; j < 32; j++) {
                    int32_t q = (int32_t)lrintf(x[g * 32 + j] * inv);
                    q = q > 127 ? 127 : q < -127 ? -127 : q;
                    sum += q;
                    blk[k * 34 + j] = (uint32_t)q;
                    if (xq)
                        xq[g * 32 + j] = (int8_t)q;
                }
                memcpy(&blk[k * 34 + 32], &dx, 4);
                blk[k * 34 + 33] = (uint32_t)(8 * sum) * 65537u - 32768u;
                if (dxo)
                    dxo[g] = dx;
            }
            if (sh->rpl == 2) {
                for (uint32_t i = 0; i < GEMV_PATTERN_LEN; i++) {
                    uint32_t e = GEMV_PATTERN[i];
                    *o++ = e >= 1000 ? cfg2[e - 1000] : blk[(e >> 6) * 34 + (e & 63)];
                }
            } else {
                for (uint32_t k = 0; k < 1; k++)
                    for (uint32_t i = 0; i < GEMVX4_PATTERN_LEN; i++) {
                        uint32_t e = GEMVX4_PATTERN[i];
                        *o++ = e == 1000   ? GEMVX4_CFG_V4
                               : e == 1001 ? GEMVX4_CFG_V2
                               : e == 1002 ? GEMVX4_CFG_PF
                                           : blk[k * 34 + e];
                    }
            }
        }
    }
}

void q4_ref(const q4_shape *sh, const uint8_t *u, const float *d, const int8_t *xq, const float *dx, float *out)
{
    const uint32_t K = sh->cols, kb = K / 32, nbs = sh->blocks_per_slice;
    for (uint32_t sl = 0; sl < sh->slices; sl++)
        for (uint32_t r = 0; r < sh->rows; r++) {
            float acc = 0;
            for (uint32_t bb = 0; bb < nbs; bb++) {
                uint32_t g = sl * nbs + bb;
                int32_t t = 0;
                for (uint32_t j = 0; j < 32; j++)
                    t += ((int32_t)u[(size_t)r * K + g * 32 + j] - 8) * xq[g * 32 + j];
                float dw = q4_f16_to_f32(q4_f32_to_f16(d[(size_t)r * kb + g]));
                float f = (float)t;
                f = f * dx[g];
                f = f * dw;
                acc = acc + f;
            }
            out[sl * sh->rows + r] = acc;
        }
}

void q4_uniforms(const q4_shape *sh, uint32_t *u, uint32_t w_gpu, uint32_t s_gpu, uint32_t xs_gpu, uint32_t out_gpu)
{
    uint32_t sshift = sh->slices == 1 ? 0 : sh->slices == 2 ? 1 : sh->slices == 4 ? 2 : 3;
    u[0] = sh->items;
    u[1] = w_gpu;
    u[2] = s_gpu;
    u[3] = xs_gpu;
    u[4] = out_gpu;
    u[5] = sh->item_w_bytes;
    u[6] = sh->item_s_bytes;
    u[7] = slice_words(sh) * 4u;
    u[8] = sh->rows * 4u;
    u[9] = sh->rpl == 2 ? sh->blocks_per_slice / 4u : sh->blocks_per_slice; /* groups / blocks */
    u[10] = sshift;
    u[11] = GEMVX4_PF * 1024u; /* rpl 4/8 only: prefetch distance in weight / scale bytes */
    u[12] = GEMVX4_PF * 128u;
    u[13] = GEMVX4_PATTERN_LEN * 4u;          /* bytes of one block's x pattern */
    u[14] = (2u * GEMVX4_PF + 2u) * 4u;       /* bytes before block 0's pattern in a slice */
}

const uint64_t *q4_kernel(const q4_shape *sh, uint32_t *bytes)
{
    if (sh->rpl == 2) {
        *bytes = sizeof K_GEMV_Q4;
        return K_GEMV_Q4;
    }
    if (sh->rpl == 8) {
        *bytes = sizeof K_GEMV_Q4X4G2;
        return K_GEMV_Q4X4G2;
    }
    *bytes = sizeof K_GEMV_Q4X4;
    return K_GEMV_Q4X4;
}
