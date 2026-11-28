/* probe_tmurepl.c - does tmuau replace pending TMU config bytes? (see k_tmurepl) */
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
    memcpy(code.cpu, K_TMUREPL, sizeof K_TMUREPL);
    uint32_t *S = src.cpu, *u = unif.cpu;
    for (int i = 0; i < 16384; i++)
        S[i] = 0x100000u + (uint32_t)i;
    u[0] = out.gpu;
    u[1] = src.gpu;
    u[2] = 0xFFFFFAFCu;
    u[3] = 0xFFFFFFFFu;
    memset(out.cpu, 0, 65536);
    __sync_synchronize();
    v3d_dispatch(&d, code.gpu, unif.gpu, 1);
    printf("wait=%d\n", v3d_wait(&d, 1000000000ll));
    const uint32_t *o = out.cpu;
    for (int l = 0; l < 16; l += 7) {
        printf("lane %2d:", l);
        for (int i = 0; i < 6; i++)
            printf(" %06x", o[l * 8 + i]);
        printf("\n");
    }
    printf("replace semantics => words: L1 vec4 (4), L2 u32 (1 word @+256), L3 u32 (@+512)\n");
    printf("queue semantics   => words: L1 vec4 (4), L2 vec2 (2 words @+256)\n");
    v3d_close(&d);
    return 0;
}
