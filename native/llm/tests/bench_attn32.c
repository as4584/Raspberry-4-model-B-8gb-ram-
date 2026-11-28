/* bench_attn32.c - same attention loops on an fp32 cache (no fp16->fp32 converts) */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void probs32(const float *q, const float *kb, uint32_t kvd, uint32_t n, float scale, float *pr)
{
    float32x4_t qv[16];
    for (int i = 0; i < 16; i++)
        qv[i] = vld1q_f32(q + 4 * i);
    float mx = -INFINITY;
    uint32_t t = 0;
    for (; t + 4 <= n; t += 4) {
        const float *k0 = kb + (size_t)t * kvd, *k1 = k0 + kvd, *k2 = k1 + kvd, *k3 = k2 + kvd;
        float32x4_t a0 = vdupq_n_f32(0), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
        for (int i = 0; i < 16; i += 2) {
            a0 = vfmaq_f32(a0, qv[i], vld1q_f32(k0 + 4 * i));
            b0 = vfmaq_f32(b0, qv[i + 1], vld1q_f32(k0 + 4 * i + 4));
            a1 = vfmaq_f32(a1, qv[i], vld1q_f32(k1 + 4 * i));
            b1 = vfmaq_f32(b1, qv[i + 1], vld1q_f32(k1 + 4 * i + 4));
            a2 = vfmaq_f32(a2, qv[i], vld1q_f32(k2 + 4 * i));
            b2 = vfmaq_f32(b2, qv[i + 1], vld1q_f32(k2 + 4 * i + 4));
            a3 = vfmaq_f32(a3, qv[i], vld1q_f32(k3 + 4 * i));
            b3 = vfmaq_f32(b3, qv[i + 1], vld1q_f32(k3 + 4 * i + 4));
        }
        pr[t] = vaddvq_f32(vaddq_f32(a0, b0)) * scale;
        pr[t + 1] = vaddvq_f32(vaddq_f32(a1, b1)) * scale;
        pr[t + 2] = vaddvq_f32(vaddq_f32(a2, b2)) * scale;
        pr[t + 3] = vaddvq_f32(vaddq_f32(a3, b3)) * scale;
        mx = fmaxf(mx, fmaxf(fmaxf(pr[t], pr[t + 1]), fmaxf(pr[t + 2], pr[t + 3])));
    }
    float sum = 0;
    for (t = 0; t < n; t++) {
        pr[t] = expf(pr[t] - mx);
        sum += pr[t];
    }
    for (t = 0; t < n; t++)
        pr[t] /= sum;
}

static void values32(const float *pr, const float *vb, uint32_t kvd, uint32_t n, float *out)
{
    float32x4_t o[16];
    for (int i = 0; i < 16; i++)
        o[i] = vdupq_n_f32(0);
    for (uint32_t t = 0; t + 2 <= n; t += 2) {
        const float *v0 = vb + (size_t)t * kvd, *v1 = v0 + kvd;
        const float32x4_t p0 = vdupq_n_f32(pr[t]), p1 = vdupq_n_f32(pr[t + 1]);
        for (int i = 0; i < 16; i++)
            o[i] = vfmaq_f32(vfmaq_f32(o[i], p0, vld1q_f32(v0 + 4 * i)), p1, vld1q_f32(v1 + 4 * i));
    }
    for (int i = 0; i < 16; i++)
        vst1q_f32(out + 4 * i, o[i]);
}

int main(int argc, char **argv)
{
    uint32_t n = argc > 1 ? (uint32_t)atoi(argv[1]) : 208, kvd = 128, layers = 24;
    float *kc = malloc((size_t)layers * 2048 * kvd * 4), *vc = malloc((size_t)layers * 2048 * kvd * 4);
    for (size_t i = 0; i < (size_t)layers * 2048 * kvd; i++)
        kc[i] = vc[i] = (float)(i % 97) / 97.0f - 0.5f;
    float q[896], out[896], pr[14][2048];
    for (int i = 0; i < 896; i++)
        q[i] = (float)(i % 13) / 13.0f - 0.5f;
    double best = 1e30;
    for (int rep = 0; rep < 20; rep++) {
        double t0 = now_ms();
        for (uint32_t l = 0; l < layers; l++) {
            const float *kb = kc + (size_t)l * 2048 * kvd, *vb = vc + (size_t)l * 2048 * kvd;
            for (uint32_t g = 0; g < 2; g++) {
                for (int i = 0; i < 7; i++)
                    probs32(q + (g * 7 + i) * 64, kb + g * 64, kvd, n, 0.125f, pr[g * 7 + i]);
                for (int i = 0; i < 7; i++)
                    values32(pr[g * 7 + i], vb + g * 64, kvd, n, out + (g * 7 + i) * 64);
            }
        }
        double ms = now_ms() - t0;
        if (ms < best)
            best = ms;
    }
    printf("fp32 cache n=%u: %.2f ms per token (24 layers), %.1f ns per head-position\n", n, best,
           best * 1e6 / (24.0 * 14 * n));
    return 0;
}
