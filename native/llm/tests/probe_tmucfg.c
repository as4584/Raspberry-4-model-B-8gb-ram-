/* probe_tmucfg.c - what does each ldtmu return for the GEMV's A/B/S lookup sequence,
 * and does setting/using unifa change where the TMU config words come from? */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <string.h>

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo code, unif, w, s, out;
    v3d_bo_new(&d, &code, 1u << 16);
    v3d_bo_new(&d, &unif, 4096);
    v3d_bo_new(&d, &w, 8192);
    v3d_bo_new(&d, &s, 4096);
    v3d_bo_new(&d, &out, 8192);
    const uint64_t *ks[3] = {K_TMUCFG, K_TMUCFG_UA1, K_TMUCFG_UA2};
    const size_t kn[3] = {sizeof K_TMUCFG, sizeof K_TMUCFG_UA1, sizeof K_TMUCFG_UA2};
    const char *names[3] = {"no unifa", "unifa set", "unifa set + ldunifa between lookups"};
    for (int variant = 0; variant < 3; variant++) {
        memcpy(code.cpu, ks[variant], kn[variant]);
        printf("variant %d (%s)\n", variant, names[variant]);
        uint32_t *W = w.cpu, *S = s.cpu, *u = unif.cpu;
        for (int i = 0; i < 2048; i++)
            W[i] = 0x10000u + (uint32_t)i; /* weight word index */
        for (int i = 0; i < 1024; i++)
            S[i] = 0x50000u + (uint32_t)i; /* scale word index */
        u[0] = out.gpu;
        u[1] = w.gpu;
        u[2] = s.gpu;
        u[3] = out.gpu + 4096; /* unifa stream: words of 0x7f7f7f7f */
        u[4] = GEMV_CFG_P;
        memset(out.cpu, 0, 4096);
        for (int i = 0; i < 64; i++)
            ((uint32_t *)out.cpu)[1024 + i] = 0x7f7f7f7fu;
        __sync_synchronize();
        v3d_dispatch(&d, code.gpu, unif.gpu, 1);
        printf("wait=%d\n", v3d_wait(&d, 1000000000ll));
        const uint32_t *o = out.cpu;
        int bad = 0;
        for (int l = 0; l < 16; l++) {
            uint32_t want[13];
            for (int i = 0; i < 4; i++)
                want[i] = 0x10000u + (uint32_t)(l * 4 + i);
            for (int i = 0; i < 4; i++)
                want[4 + i] = 0x10000u + 64u + (uint32_t)(l * 4 + i);
            want[8] = 0x50000u + (uint32_t)l;
            for (int i = 0; i < 4; i++)
                want[9 + i] = 0x10000u + 128u + (uint32_t)(l * 4 + i);
            int lane_bad = memcmp(&o[l * 16], want, sizeof want) != 0;
            bad += lane_bad;
            if (lane_bad || l == 0) {
                printf("lane %2d:", l);
                for (int i = 0; i < 13; i++)
                    printf(" %05x", o[l * 16 + i]);
                printf("%s\n", lane_bad ? "  <-- BAD" : "  ok");
            }
        }
        printf("  %d bad lanes\n", bad);
    }
    v3d_close(&d);
    return 0;
}
