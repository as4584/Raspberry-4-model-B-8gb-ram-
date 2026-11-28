/* test_gemv.c - the Q4 GPU GEMV kernels match the CPU reference, and how fast they stream.
 *
 *   ./test_gemv          correctness (both kernels, several shapes), then Qwen2.5-0.5B timings
 *   ./test_gemv quick    correctness only
 */
#include "../q4.h"
#include "../v3d.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 12345u;
static uint32_t rnd(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
static float frnd(void) { return (float)(rnd() & 0xffffff) / 16777216.0f; }

typedef struct {
    v3d_dev *d;
    v3d_bo code, unif, w, s, x, out;
} rig;

static int rig_new(rig *g, v3d_dev *d, const q4_shape *sh)
{
    memset(g, 0, sizeof *g);
    g->d = d;
    if (v3d_bo_new(d, &g->code, 1u << 16) || v3d_bo_new(d, &g->unif, 4096) || v3d_bo_new(d, &g->w, sh->w_bytes) ||
        v3d_bo_new(d, &g->s, sh->s_bytes) || v3d_bo_new(d, &g->x, q4_stream_words(sh) * 4u + 4096u) ||
        v3d_bo_new(d, &g->out, sh->rows * sh->slices * 4u + 4096u))
        return -1;
    uint32_t kb;
    const uint64_t *k = q4_kernel(sh, &kb);
    memcpy(g->code.cpu, k, kb);
    q4_uniforms(sh, g->unif.cpu, g->w.gpu, g->s.gpu, g->x.gpu, g->out.gpu);
    return 0;
}

static void rig_free(rig *g)
{
    v3d_bo_free(g->d, &g->out);
    v3d_bo_free(g->d, &g->x);
    v3d_bo_free(g->d, &g->s);
    v3d_bo_free(g->d, &g->w);
    v3d_bo_free(g->d, &g->unif);
    v3d_bo_free(g->d, &g->code);
}

/* returns number of mismatching outputs; prints the worst */
static int check_shape(v3d_dev *d, uint32_t R, uint32_t K, uint32_t S, uint32_t rpl)
{
    q4_shape sh;
    if (q4_shape_init(&sh, R, K, S, rpl)) {
        printf("bad shape %u x %u / %u rpl %u\n", R, K, S, rpl);
        return 1;
    }
    uint8_t *u = malloc((size_t)R * K);
    float *dw = malloc((size_t)R * (K / 32) * 4), *x = malloc(K * 4u), *dx = malloc(K / 32 * 4u);
    int8_t *xq = malloc(K);
    float *ref = malloc((size_t)R * S * 4);
    for (size_t i = 0; i < (size_t)R * K; i++)
        u[i] = (uint8_t)(rnd() & 15);
    for (size_t i = 0; i < (size_t)R * (K / 32); i++)
        dw[i] = 0.002f + 0.05f * frnd();
    for (uint32_t i = 0; i < K; i++)
        x[i] = (frnd() - 0.5f) * ((i % 97) == 0 ? 40.0f : 2.0f); /* a few outlier channels */
    rig g;
    if (rig_new(&g, d, &sh)) {
        printf("alloc failed\n");
        return 1;
    }
    q4_pack(&sh, u, dw, g.w.cpu, g.s.cpu);
    q4_quant_x(&sh, x, g.x.cpu, xq, dx);
    int bad_stream = 0;
    if (rpl != 2) { /* the fast NEON stream writer (no xq/dx outputs) must match the scalar one bit for bit */
        const size_t sw = q4_stream_words(&sh);
        uint32_t *fast = malloc(sw * 4);
        q4_quant_x(&sh, x, fast, NULL, NULL);
        bad_stream = memcmp(fast, g.x.cpu, sw * 4) != 0;
        free(fast);
    }
    q4_ref(&sh, u, dw, xq, dx, ref);
    memset(g.out.cpu, 0xff, R * S * 4u);
    __sync_synchronize();
    v3d_dispatch(d, g.code.gpu, g.unif.gpu, 8);
    int r = v3d_wait_spin(d, 2000000000ll);
    const float *o = g.out.cpu;
    int bad = 0;
    double worst = 0;
    uint32_t wi = 0;
    for (uint32_t i = 0; i < R * S; i++) {
        /* not bit-exact: QPU float rounding differs from IEEE by ~1 ulp per block term */
        double e = fabs((double)o[i] - ref[i]) / (fabs(ref[i]) + 1.0);
        if (!(e <= 1e-5)) {
            bad++;
            if (!(e <= worst)) {
                worst = isnan(e) ? 1e30 : e;
                wi = i;
            }
        }
    }
    printf("gemv rpl=%u %6u x %4u / S=%u: wait=%d, %d/%u mismatches%s", rpl, R, K, S, r, bad, R * S,
           bad_stream ? ", FAST STREAM DIFFERS" : "");
    bad += bad_stream;
    if (bad)
        printf(" (worst out[%u] got %g want %g)", wi, o[wi], ref[wi]);
    printf("\n");
    rig_free(&g);
    free(u);
    free(dw);
    free(x);
    free(dx);
    free(xq);
    free(ref);
    return bad;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void bench_shape(v3d_dev *d, const char *name, uint32_t R, uint32_t K, uint32_t S, uint32_t rpl)
{
    q4_shape sh;
    if (q4_shape_init(&sh, R, K, S, rpl))
        return;
    rig g;
    if (rig_new(&g, d, &sh))
        return;
    memset(g.w.cpu, 0x5a, sh.w_bytes);
    memset(g.s.cpu, 0x11, sh.s_bytes);
    float *zx = calloc(K, 4);
    q4_quant_x(&sh, zx, g.x.cpu, NULL, NULL); /* the stream also carries TMU config words */
    free(zx);
    __sync_synchronize();
    enum { N = 30 };
    double t[N];
    for (int i = 0; i < 3; i++) { /* warm the GPU clocks */
        v3d_dispatch(d, g.code.gpu, g.unif.gpu, 8);
        v3d_wait_spin(d, 2000000000ll);
    }
    for (int i = 0; i < N; i++) {
        uint64_t t0 = v3d_now_ns();
        v3d_dispatch(d, g.code.gpu, g.unif.gpu, 8);
        v3d_wait_spin(d, 2000000000ll);
        t[i] = (v3d_now_ns() - t0) / 1e3;
    }
    qsort(t, N, sizeof *t, cmp_d);
    double bytes = (double)sh.items * (sh.item_w_bytes + sh.item_s_bytes);
    printf("%-9s rpl=%u %6u x %4u / S=%u: p50 %8.1f us  best %8.1f us  -> %5.2f GB/s (%.2f MB)\n", name, rpl, R, K,
           S, t[N / 2], t[0], bytes / (t[N / 2] * 1e3), bytes / 1e6);
    rig_free(&g);
}

int main(int argc, char **argv)
{
    v3d_dev d;
    if (v3d_open(&d)) {
        printf("FAIL open\n");
        return 1;
    }
    int bad = 0;
    for (uint32_t rpl = 2; rpl <= 8; rpl *= 2) {
        bad += check_shape(&d, 16 * rpl, 128, 1, rpl);
        bad += check_shape(&d, 32 * rpl, 256, 1, rpl);
        bad += check_shape(&d, 48 * rpl, 512, 2, rpl);
        bad += check_shape(&d, 256, 1024, 4, rpl);
        bad += check_shape(&d, 9728, 896, 1, rpl);
        bad += check_shape(&d, 1152, 896, 1, rpl);
        bad += check_shape(&d, 896, 4864, 2, rpl);
    }
    bad += check_shape(&d, 9728, 896, 4, 4);  /* 7 blocks per slice */
    bad += check_shape(&d, 896, 4864, 8, 4);  /* 19 blocks per slice */
    if (argc > 1 && argv[1][0] == 's') { /* K-slices keep each QPU's x stream cache-resident */
        for (uint32_t S = 1; S <= 4; S *= 2) {
            bench_shape(&d, "gate_up", 9728, 896, S, 4);
            bench_shape(&d, "lm_head", 151936, 896, S, 4);
            bench_shape(&d, "qkv", 1152, 896, S, 4);
        }
        for (uint32_t S = 1; S <= 8; S *= 2)
            bench_shape(&d, "down", 896, 4864, S, 4);
        v3d_close(&d);
        return bad != 0;
    }
    if (argc < 2) {
        for (uint32_t rpl = 4; rpl <= 8; rpl *= 2) {
            bench_shape(&d, "qkv", 1152, 896, 1, rpl);
            bench_shape(&d, "o", 896, 896, 1, rpl);
            bench_shape(&d, "gate_up", 9728, 896, 1, rpl);
            bench_shape(&d, "down", 896, 4864, 1, rpl);
            bench_shape(&d, "down", 896, 4864, 2, rpl);
            bench_shape(&d, "lm_head", 151936, 896, 1, rpl);
        }
    }
    v3d_close(&d);
    printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad != 0;
}
