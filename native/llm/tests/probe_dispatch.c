/* probe_dispatch.c - which CSD workgroup/supergroup layouts spread 8 batches over 8 QPUs? */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <string.h>

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo code, unif, out;
    v3d_bo_new(&d, &code, 1u << 16);
    v3d_bo_new(&d, &unif, 1u << 16);
    v3d_bo_new(&d, &out, 1u << 16);
    memcpy(code.cpu, K_IDENT, sizeof K_IDENT);
    ((uint32_t *)unif.cpu)[0] = out.gpu;
    volatile uint32_t *o = out.cpu;
    struct { const char *name; uint32_t wg_x, wgs_per_sg, bps, nb; } cfgs[] = {
        {"X=8 wgs/sg=1  b/sg=1  ", 8, 1, 1, 8},
        {"X=8 wgs/sg=8  b/sg=8  ", 8, 8, 8, 8},
        {"X=8 wgs/sg=16 b/sg=16 ", 8, 16, 16, 8},
        {"X=1 wgs/sg=16 b/sg=16 nb=8 (py-vc6)", 1, 16, 16, 8},
        {"X=8 wgs/sg=2  b/sg=2  ", 8, 2, 2, 8},
        {"X=8 wgs/sg=4  b/sg=4  ", 8, 4, 4, 8},
    };
    for (unsigned c = 0; c < sizeof cfgs / sizeof *cfgs; c++) {
        for (int trial = 0; trial < 3; trial++) {
            memset(out.cpu, 0, 8192);
            int r = v3d_dispatch_cfg(&d, code.gpu, unif.gpu, cfgs[c].wg_x, 16, cfgs[c].wgs_per_sg, cfgs[c].bps, cfgs[c].nb);
            v3d_wait(&d, 1000000000ll);
            unsigned seen = 0, wrote = 0;
            char buf[200] = {0};
            size_t n = 0;
            for (int b = 0; b < 8; b++) {
                unsigned p0 = o[(b * 16) * 4], tid = o[(b * 16) * 4 + 1], e = o[(b * 16) * 4 + 2];
                (void)p0;
                (void)e;
                seen |= 1u << ((tid >> 2) & 15);
                wrote += (tid != 0 || b == 0);
                n += snprintf(buf + n, sizeof buf - n, " %u.%u", (tid >> 2) & 15, tid & 3);
            }
            printf("%-38s r=%d qpus=%d  [qpu.thr per batch:%s ]\n", cfgs[c].name, r, __builtin_popcount(seen), buf);
        }
    }
    v3d_close(&d);
    return 0;
}
