/* probe_rtt.c - CPU->GPU->CPU round trip of a trivial 8-batch CSD job: submit cost, completion
 * latency, and how both depend on the number of BO handles listed in the submit. */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo code, unif, out, extra[6];
    if (v3d_bo_new(&d, &code, 1u << 16) || v3d_bo_new(&d, &unif, 1u << 16) || v3d_bo_new(&d, &out, 1u << 16))
        return 1;
    for (int i = 0; i < 6; i++) /* the engine lists 8 BOs, some of them large */
        if (v3d_bo_new(&d, &extra[i], i == 0 ? 64u << 20 : 1u << 20))
            return 1;
    memcpy(code.cpu, K_IDENT, K_IDENT_LEN * 8u);
    uint32_t *u = unif.cpu;
    for (int b = 0; b < 8; b++)
        u[b] = out.gpu; /* ident: every batch reads its uniforms; contents do not matter here */
    const uint32_t all = d.nhandles;
    const uint32_t counts[] = {all, 1};
    enum { N = 400 };
    static double sub[N], rtt[N];
    for (unsigned c = 0; c < 2; c++) {
        d.nhandles = counts[c];
        for (int i = 0; i < N; i++) {
            uint64_t t0 = v3d_now_ns();
            if (v3d_dispatch(&d, code.gpu, unif.gpu, 8))
                return 2;
            uint64_t t1 = v3d_now_ns();
            v3d_wait_spin(&d, 1000000000ll);
            uint64_t t2 = v3d_now_ns();
            sub[i] = (t1 - t0) / 1e3;
            rtt[i] = (t2 - t0) / 1e3;
        }
        qsort(sub, N, sizeof *sub, cmp);
        qsort(rtt, N, sizeof *rtt, cmp);
        printf("%u BO handles: submit p50 %.1f us (p90 %.1f), round trip p50 %.1f us (p10 %.1f, p90 %.1f)\n", counts[c],
               sub[N / 2], sub[N * 9 / 10], rtt[N / 2], rtt[N / 10], rtt[N * 9 / 10]);
    }
    d.nhandles = all;
    v3d_close(&d);
    return 0;
}
