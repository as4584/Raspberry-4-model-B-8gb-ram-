/* probe_sum.c - correctness + bandwidth of the vec4 streaming-read kernel vs. requests in flight. */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <string.h>

static uint32_t code_off;
static uint32_t put_code(v3d_bo *code, const uint64_t *k, uint32_t n)
{
    uint32_t o = (code_off + 4095u) & ~4095u;
    memcpy((char *)code->cpu + o, k, n * 8u);
    code_off = o + n * 8u;
    return code->gpu + o;
}

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo code, unif, out, big;
    const uint32_t big_bytes = 64u << 20;
    if (v3d_bo_new(&d, &code, 1u << 16) || v3d_bo_new(&d, &unif, 1u << 16) || v3d_bo_new(&d, &out, 1u << 16) ||
        v3d_bo_new(&d, &big, big_bytes))
        return 1;
    struct { const char *name; uint32_t addr, reqs; } ks[] = {
        {"sum2", put_code(&code, K_SUM2, K_SUM2_LEN), 2},
        {"sum3", put_code(&code, K_SUM3, K_SUM3_LEN), 3},
        {"sum4", put_code(&code, K_SUM, K_SUM_LEN), 4},
    };
    uint32_t *u = unif.cpu, *g = big.cpu;
    volatile uint32_t *o = out.cpu;
    const uint32_t words = big_bytes / 4u, nb = 8;
    for (int pat = 0; pat < 3; pat++) {
        for (uint32_t i = 0; i < words; i++)
            g[i] = pat == 2 ? i * 2654435761u : pat == 1 ? i : 1u;
        __sync_synchronize();
        for (unsigned k = 0; k < 3; k++) {
            uint32_t reqs = ks[k].reqs;
            uint32_t n_iter = big_bytes / (nb * 256u * reqs);
            u[0] = n_iter;
            u[1] = big.gpu;
            u[2] = out.gpu;
            u[3] = nb * 256u;
            /* one config byte per lookup; unused slots must be 0xFF or they leak into later TMU ops */
            u[4] = reqs >= 4 ? 0xFCFCFCFCu : (0xFFFFFFFFu << (8 * reqs)) | (0xFCFCFCFCu & ((1u << (8 * reqs)) - 1));
            u[5] = (uint32_t)-8;
            int bad_runs = 0;
            double best = 0;
            for (int rep = 0; rep < 6; rep++) {
                memset(out.cpu, 0, 4096);
                __sync_synchronize();
                uint64_t t0 = v3d_now_ns();
                v3d_dispatch(&d, ks[k].addr, unif.gpu, nb);
                v3d_wait(&d, 5000000000ll);
                double gbs = (double)(n_iter * reqs) * nb * 256u / ((v3d_now_ns() - t0) / 1e9) / 1e9;
                if (gbs > best)
                    best = gbs;
                int bad = 0;
                for (uint32_t b = 0; b < nb; b++)
                    for (uint32_t l = 0; l < 16; l++) {
                        uint32_t s = 0;
                        for (uint32_t it = 0; it < n_iter * reqs; it++) {
                            uint32_t base = ((it * nb + b) * 256u + l * 16u) / 4u;
                            s += g[base] + g[base + 1] + g[base + 2] + g[base + 3];
                        }
                        if (o[b * 16 + l] != s) {
                            if (bad < 4)
                                printf("    %s rep%d b%u l%u: got %u want %u (%+d words)\n", ks[k].name, rep, b, l,
                                       o[b * 16 + l], s, (int)(o[b * 16 + l] - s));
                            bad++;
                        }
                    }
                bad_runs += bad != 0;
            }
            printf("%s pattern=%s: best %.2f GB/s, runs with wrong lanes: %d/6\n", ks[k].name, pat == 2 ? "hash" : pat == 1 ? "index" : "ones",
                   best, bad_runs);
        }
    }
    v3d_close(&d);
    return 0;
}
