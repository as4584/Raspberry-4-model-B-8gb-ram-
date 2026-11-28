/* test_v3d.c - bring-up checks and timings for the V3D compute driver.
 *
 *  1. ident: every batch runs, gets its own index and lane ids (and which QPU it landed on).
 *  2. latency: one tiny job, waited by syncobj vs. by polling a flag the job writes;
 *     and the cost per job when many are queued back to back.
 *  3. bandwidth: vec4 TMU streaming read of a 64 MiB buffer, checked against the CPU sum.
 *  4. CPU reads of a GPU buffer (write-combined mapping) vs. normal memory.
 */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            failures++;                                                                            \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                            \
            printf(__VA_ARGS__);                                                                   \
            printf("\n");                                                                          \
        }                                                                                          \
    } while (0)

static uint32_t code_off;
static uint32_t put_code(v3d_bo *code, const uint64_t *k, uint32_t n)
{
    uint32_t o = (code_off + 4095u) & ~4095u;
    memcpy((char *)code->cpu + o, k, n * 8u);
    code_off = o + n * 8u;
    return code->gpu + o;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static void report(const char *what, uint64_t *t, int n)
{
    qsort(t, (size_t)n, sizeof *t, cmp_u64);
    printf("%-44s p50 %7.1f us  p10 %7.1f  p90 %7.1f\n", what, t[n / 2] / 1e3, t[n / 10] / 1e3, t[n * 9 / 10] / 1e3);
}

int main(void)
{
    v3d_dev d;
    int r = v3d_open(&d);
    if (r) {
        printf("FAIL v3d_open: %d\n", r);
        return 1;
    }
    v3d_bo code, unif, out, big;
    CHECK(!v3d_bo_new(&d, &code, 1u << 16), "code bo");
    CHECK(!v3d_bo_new(&d, &unif, 1u << 16), "unif bo");
    CHECK(!v3d_bo_new(&d, &out, 1u << 16), "out bo");
    const uint32_t big_bytes = 64u << 20;
    CHECK(!v3d_bo_new(&d, &big, big_bytes), "big bo");
    if (failures)
        return 1;
    uint32_t k_ident = put_code(&code, K_IDENT, K_IDENT_LEN);
    uint32_t k_flag = put_code(&code, K_FLAG, K_FLAG_LEN);
    uint32_t k_sum = put_code(&code, K_SUM, K_SUM_LEN);
    uint32_t *u = unif.cpu;
    volatile uint32_t *o = out.cpu;

    /* 1. ident */
    memset(out.cpu, 0, out.size);
    u[0] = out.gpu;
    CHECK(!v3d_dispatch(&d, k_ident, unif.gpu, 8), "dispatch ident");
    CHECK(!v3d_wait(&d, 1000000000ll), "wait ident");
    unsigned qpu_seen = 0;
    for (int b = 0; b < 8; b++) {
        unsigned tid = o[(b * 16) * 4 + 1];
        qpu_seen |= 1u << ((tid >> 2) & 15);
        printf("batch %d: payload0=0x%08x tidx=0x%02x (qpu %u thr %u) payload1=0x%08x\n", b, o[(b * 16) * 4], tid,
               (tid >> 2) & 15, tid & 3, o[(b * 16) * 4 + 3]);
        for (int l = 0; l < 16; l++) {
            CHECK((o[(b * 16 + l) * 4] & 0xffff) == (unsigned)b, "batch %d lane %d id %u", b, l, o[(b * 16 + l) * 4] & 0xffff);
            CHECK(o[(b * 16 + l) * 4 + 2] == (unsigned)l, "batch %d lane %d eidx %u", b, l, o[(b * 16 + l) * 4 + 2]);
        }
    }
    printf("distinct QPUs used by 8 batches: %d\n", __builtin_popcount(qpu_seen));

    /* 2. latency */
    enum { N = 200 };
    static uint64_t t[N];
    u[0] = out.gpu;
    for (int i = 0; i < N; i++) {
        u[1] = (uint32_t)i + 1;
        uint64_t t0 = v3d_now_ns();
        v3d_dispatch(&d, k_flag, unif.gpu, 1);
        v3d_wait(&d, 1000000000ll);
        t[i] = v3d_now_ns() - t0;
    }
    report("1 job, submit + syncobj wait", t, N);
    for (int i = 0; i < N; i++) {
        uint32_t want = 1000u + (uint32_t)i;
        u[1] = want;
        uint64_t t0 = v3d_now_ns();
        v3d_dispatch(&d, k_flag, unif.gpu, 1);
        while (o[0] != want) {
        }
        t[i] = v3d_now_ns() - t0;
        v3d_wait(&d, 1000000000ll);
    }
    report("1 job, submit + poll flag", t, N);
    for (int rep = 0; rep < 5; rep++) {
        uint64_t t0 = v3d_now_ns();
        for (int i = 0; i < N; i++)
            v3d_dispatch(&d, k_flag, unif.gpu, 8);
        uint64_t t1 = v3d_now_ns();
        v3d_wait(&d, 5000000000ll);
        uint64_t t2 = v3d_now_ns();
        printf("%d queued 8-batch jobs: submit %.1f us/job, total %.1f us/job\n", N, (t1 - t0) / 1e3 / N, (t2 - t0) / 1e3 / N);
    }

    /* 3. bandwidth */
    uint32_t *g = big.cpu;
    const uint32_t words = big_bytes / 4u;
    for (uint32_t i = 0; i < words; i++)
        g[i] = i * 2654435761u;
    const uint32_t nb = 8, reqs = 4;
    const uint32_t n_iter = big_bytes / (nb * 256u * reqs);
    memset(out.cpu, 0, 4096);
    u[0] = n_iter;
    u[1] = big.gpu;
    u[2] = out.gpu;
    u[3] = nb * 256u;
    u[4] = 0xFCFCFCFCu;
    u[5] = (uint32_t)-8;
    double best = 0;
    for (int rep = 0; rep < 5; rep++) {
        uint64_t t0 = v3d_now_ns();
        v3d_dispatch(&d, k_sum, unif.gpu, nb);
        v3d_wait(&d, 5000000000ll);
        double gbs = big_bytes / ((v3d_now_ns() - t0) / 1e9) / 1e9;
        if (gbs > best)
            best = gbs;
    }
    printf("vec4 TMU stream read (%u batches): best %.2f GB/s\n", nb, best);
    int bad = 0;
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t l = 0; l < 16; l++) {
            uint32_t s = 0;
            for (uint32_t it = 0; it < n_iter * reqs; it++) {
                uint32_t base = ((it * nb + b) * 256u + l * 16u) / 4u;
                s += g[base] + g[base + 1] + g[base + 2] + g[base + 3];
            }
            if (o[b * 16 + l] != s) {
                if (bad < 8) {
                    /* which single word or vec4 would explain the difference? */
                    uint32_t diff = o[b * 16 + l] - s;
                    int hit = -1;
                    for (uint32_t w = 0; w < words && hit < 0; w++)
                        if (g[w] == diff || (uint32_t)-g[w] == diff)
                            hit = (int)w;
                    printf("  lane b%u l%u: got 0x%08x want 0x%08x diff 0x%08x (= +-word %d)\n", b, l, o[b * 16 + l], s,
                           diff, hit);
                }
                bad++;
            }
        }
    CHECK(bad == 0, "sum mismatch in %d of %u lanes", bad, nb * 16);

    /* 4. CPU reads of a GPU buffer */
    const size_t cb = 4u << 20;
    char *m1 = malloc(cb), *m2 = malloc(cb);
    memset(m1, 1, cb);
    uint64_t t0 = v3d_now_ns();
    memcpy(m2, big.cpu, cb);
    uint64_t t1 = v3d_now_ns();
    memcpy(m2, m1, cb);
    uint64_t t2 = v3d_now_ns();
    memcpy(big.cpu, m1, cb);
    uint64_t t3 = v3d_now_ns();
    printf("CPU memcpy 4 MiB: from GPU bo %.0f MB/s, malloc->malloc %.0f MB/s, to GPU bo %.0f MB/s\n",
           cb / ((t1 - t0) / 1e9) / 1e6, cb / ((t2 - t1) / 1e9) / 1e6, cb / ((t3 - t2) / 1e9) / 1e6);
    free(m1);
    free(m2);

    v3d_bo_free(&d, &big);
    v3d_bo_free(&d, &out);
    v3d_bo_free(&d, &unif);
    v3d_bo_free(&d, &code);
    v3d_close(&d);
    printf(failures ? "FAILED (%d)\n" : "ALL OK\n", failures);
    return failures != 0;
}
