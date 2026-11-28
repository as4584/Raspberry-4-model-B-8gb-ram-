/* probe_fifo.c - how many words can sit in the TMU output fifo before results go wrong? */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <string.h>

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo code, unif, src, out;
    v3d_bo_new(&d, &code, 1u << 16);
    v3d_bo_new(&d, &unif, 4096);
    v3d_bo_new(&d, &src, 65536);
    v3d_bo_new(&d, &out, 65536);
    struct { const char *name; const uint64_t *k; size_t sz; int n, vec; } ks[] = {
        {"vec4 x2 (8 words)", K_FIFO_V4_2, sizeof K_FIFO_V4_2, 2, 4},
        {"vec4 x3 (12 words)", K_FIFO_V4_3, sizeof K_FIFO_V4_3, 3, 4},
        {"vec4 x4 (16 words)", K_FIFO_V4_4, sizeof K_FIFO_V4_4, 4, 4},
        {"u32 x8", K_FIFO_S_8, sizeof K_FIFO_S_8, 8, 1},
        {"u32 x10", K_FIFO_S_10, sizeof K_FIFO_S_10, 10, 1},
        {"u32 x12", K_FIFO_S_12, sizeof K_FIFO_S_12, 12, 1},
        {"u32 x16", K_FIFO_S_16, sizeof K_FIFO_S_16, 16, 1},
    };
    uint32_t *S = src.cpu, *u = unif.cpu;
    for (int i = 0; i < 16384; i++)
        S[i] = 0x100000u + (uint32_t)i;
    for (unsigned t = 0; t < sizeof ks / sizeof *ks; t++) {
        int bad_runs = 0;
        for (int run = 0; run < 20; run++) {
            memcpy(code.cpu, ks[t].k, ks[t].sz);
            u[0] = out.gpu;
            u[1] = src.gpu;
            /* one config byte per vec4 lookup; unused bytes must be 0xFF or they leak into the writes */
            int n = ks[t].n;
            u[2] = n >= 4 ? 0xFCFCFCFCu : (0xFFFFFFFFu << (8 * n)) | (0xFCFCFCFCu & ((1u << (8 * n)) - 1));
            memset(out.cpu, 0, 65536);
            __sync_synchronize();
            v3d_dispatch(&d, code.gpu, unif.gpu, 8);
            int r = v3d_wait(&d, 1000000000ll);
            const uint32_t *o = out.cpu;
            int bad = r != 0;
            for (int b = 0; b < 1; b++) /* every batch writes the same lane slots; check them */
                for (int l = 0; l < 16; l++)
                    for (int w = 0; w < ks[t].n * ks[t].vec; w++) {
                        uint32_t want;
                        if (ks[t].vec == 4)
                            want = 0x100000u + (uint32_t)((w / 4) * 64 + l * 4 + w % 4);
                        else
                            want = 0x100000u + (uint32_t)(w * 16 + l);
                        if (o[l * 64 + w] != want)
                            bad++;
                    }
            bad_runs += bad != 0;
        }
        printf("%-20s runs with wrong words: %2d/20\n", ks[t].name, bad_runs);
    }
    v3d_close(&d);
    return 0;
}
