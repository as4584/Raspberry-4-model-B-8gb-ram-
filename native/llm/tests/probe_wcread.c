/* probe_wcread.c - CPU read bandwidth from a write-combined V3D BO with different load patterns
 * (the per-token GEMV readback reads ~1.7 MB from such mappings). */
#include "../v3d.h"

#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rd_memcpy(float *dst, const float *src, size_t n) { memcpy(dst, src, n * 4); }

static void rd_q(float *dst, const float *src, size_t n) /* one 16-byte load at a time */
{
    for (size_t i = 0; i < n; i += 4)
        vst1q_f32(dst + i, vld1q_f32(src + i));
}

static void rd_x4(float *dst, const float *src, size_t n) /* 64-byte LD1 x4 */
{
    for (size_t i = 0; i < n; i += 16)
        vst1q_f32_x4(dst + i, vld1q_f32_x4(src + i));
}

static void rd_x4u4(float *dst, const float *src, size_t n) /* four 64-byte loads in flight */
{
    for (size_t i = 0; i < n; i += 64) {
        float32x4x4_t a = vld1q_f32_x4(src + i), b = vld1q_f32_x4(src + i + 16);
        float32x4x4_t c = vld1q_f32_x4(src + i + 32), d = vld1q_f32_x4(src + i + 48);
        vst1q_f32_x4(dst + i, a);
        vst1q_f32_x4(dst + i + 16, b);
        vst1q_f32_x4(dst + i + 32, c);
        vst1q_f32_x4(dst + i + 48, d);
    }
}

static void rd_x4u8(float *dst, const float *src, size_t n) /* eight 64-byte loads in flight */
{
    for (size_t i = 0; i < n; i += 128) {
        float32x4x4_t a = vld1q_f32_x4(src + i), b = vld1q_f32_x4(src + i + 16);
        float32x4x4_t c = vld1q_f32_x4(src + i + 32), d = vld1q_f32_x4(src + i + 48);
        float32x4x4_t e = vld1q_f32_x4(src + i + 64), f = vld1q_f32_x4(src + i + 80);
        float32x4x4_t g = vld1q_f32_x4(src + i + 96), h = vld1q_f32_x4(src + i + 112);
        vst1q_f32_x4(dst + i, a);
        vst1q_f32_x4(dst + i + 16, b);
        vst1q_f32_x4(dst + i + 32, c);
        vst1q_f32_x4(dst + i + 48, d);
        vst1q_f32_x4(dst + i + 64, e);
        vst1q_f32_x4(dst + i + 80, f);
        vst1q_f32_x4(dst + i + 96, g);
        vst1q_f32_x4(dst + i + 112, h);
    }
}

static void rd_x4u2(float *dst, const float *src, size_t n) /* two 64-byte loads in flight */
{
    for (size_t i = 0; i < n; i += 32) {
        float32x4x4_t a = vld1q_f32_x4(src + i), b = vld1q_f32_x4(src + i + 16);
        vst1q_f32_x4(dst + i, a);
        vst1q_f32_x4(dst + i + 16, b);
    }
}

static void rd_ldnp(float *dst, const float *src, size_t n) /* non-temporal pairs, 4 in flight */
{
    for (size_t i = 0; i < n; i += 32) {
        float32x4_t a, b, c, d, e, f, g, h;
        __asm__ volatile("ldnp %q0, %q1, [%8]\n\tldnp %q2, %q3, [%8, #32]\n\t"
                         "ldnp %q4, %q5, [%8, #64]\n\tldnp %q6, %q7, [%8, #96]"
                         : "=w"(a), "=w"(b), "=w"(c), "=w"(d), "=w"(e), "=w"(f), "=w"(g), "=w"(h)
                         : "r"(src + i)
                         : "memory");
        vst1q_f32(dst + i, a);
        vst1q_f32(dst + i + 4, b);
        vst1q_f32(dst + i + 8, c);
        vst1q_f32(dst + i + 12, d);
        vst1q_f32(dst + i + 16, e);
        vst1q_f32(dst + i + 20, f);
        vst1q_f32(dst + i + 24, g);
        vst1q_f32(dst + i + 28, h);
    }
}

static void wr_memcpy(float *dst, const float *src, size_t n) { memcpy(dst, src, n * 4); }

static void wr_q(float *dst, const float *src, size_t n) /* one 16-byte store at a time */
{
    for (size_t i = 0; i < n; i += 4)
        vst1q_f32(dst + i, vld1q_f32(src + i));
}

static void wr_x4(float *dst, const float *src, size_t n) /* 64-byte ST1 x4 (one write-combine line) */
{
    for (size_t i = 0; i < n; i += 16)
        vst1q_f32_x4(dst + i, vld1q_f32_x4(src + i));
}

static void wr_stnp(float *dst, const float *src, size_t n) /* non-temporal pairs */
{
    for (size_t i = 0; i < n; i += 16) {
        float32x4x4_t v = vld1q_f32_x4(src + i);
        __asm__ volatile("stnp %q0, %q1, [%4]\n\tstnp %q2, %q3, [%4, #32]" ::"w"(v.val[0]), "w"(v.val[1]),
                         "w"(v.val[2]), "w"(v.val[3]), "r"(dst + i)
                         : "memory");
    }
}

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo bo;
    const size_t bytes = 1u << 20, n = bytes / 4;
    if (v3d_bo_new(&d, &bo, bytes))
        return 1;
    float *src = bo.cpu, *dst = aligned_alloc(64, bytes), *ref = malloc(bytes);
    for (size_t i = 0; i < n; i++)
        src[i] = ref[i] = (float)i;
    struct { const char *name; void (*fn)(float *, const float *, size_t); } ks[] = {
        {"memcpy", rd_memcpy}, {"ld1 q", rd_q}, {"ld1 x4", rd_x4}, {"ld1 x4 x4-in-flight", rd_x4u4}, {"ldnp x4", rd_ldnp},
        {"ld1 x4 x2-in-flight", rd_x4u2}, {"ld1 x4 x8-in-flight", rd_x4u8}};
    for (size_t k = 0; k < sizeof ks / sizeof ks[0]; k++) {
        for (size_t sz = 4096; sz <= bytes; sz *= 16) {
            double best = 1e30;
            for (int rep = 0; rep < 20; rep++) {
                memset(dst, 0, sz);
                uint64_t t0 = v3d_now_ns();
                ks[k].fn(dst, src, sz / 4);
                double ns = (double)(v3d_now_ns() - t0);
                if (ns < best)
                    best = ns;
            }
            printf("%-22s %8zu B: %7.1f us  %6.0f MB/s  %s\n", ks[k].name, sz, best / 1e3, sz / best * 1e3,
                   memcmp(dst, ref, sz) ? "WRONG" : "ok");
        }
    }
    struct { const char *name; void (*fn)(float *, const float *, size_t); } ws[] = {
        {"write memcpy", wr_memcpy}, {"write st1 q", wr_q}, {"write st1 x4", wr_x4}, {"write stnp x4", wr_stnp}};
    for (size_t k = 0; k < sizeof ws / sizeof ws[0]; k++) {
        for (size_t sz = 4096; sz <= bytes; sz *= 16) {
            double best = 1e30;
            for (int rep = 0; rep < 20; rep++) {
                uint64_t t0 = v3d_now_ns();
                ws[k].fn(src, ref, sz / 4);
                __asm__ volatile("dsb sy" ::: "memory");
                double ns = (double)(v3d_now_ns() - t0);
                if (ns < best)
                    best = ns;
            }
            printf("%-22s %8zu B: %7.1f us  %6.0f MB/s  %s\n", ws[k].name, sz, best / 1e3, sz / best * 1e3,
                   memcmp(src, ref, sz) ? "WRONG" : "ok");
        }
    }
    v3d_bo_free(&d, &bo);
    v3d_close(&d);
    return 0;
}
