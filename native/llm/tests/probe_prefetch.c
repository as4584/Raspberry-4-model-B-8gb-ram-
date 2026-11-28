/* probe_prefetch.c - are TMU prefetch lookups fifo-free? */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <string.h>

static void one(v3d_dev *d, v3d_bo *code, v3d_bo *unif, v3d_bo *src, v3d_bo *out, const uint64_t *k, size_t kb,
                int n_pf, uint32_t cfg_pf, const char *name)
{
    memcpy(code->cpu, k, kb);
    uint32_t *u = unif->cpu;
    u[0] = out->gpu;
    u[1] = src->gpu;
    for (int i = 0; i < n_pf; i++)
        u[2 + i] = cfg_pf;
    u[2 + n_pf] = 0xFFFFFFFCu;
    memset(out->cpu, 0, 4096);
    __sync_synchronize();
    v3d_dispatch(d, code->gpu, unif->gpu, 1);
    int r = v3d_wait(d, 1000000000ll);
    const uint32_t *o = out->cpu, *S = src->cpu;
    int bad = 0;
    for (int l = 0; l < 16; l++)
        for (int w = 0; w < 4; w++)
            bad += o[l * 4 + w] != S[l * 4 + w];
    printf("%-34s wait=%d  lane0: %06x %06x %06x %06x  -> %s\n", name, r, o[0], o[1], o[2], o[3],
           bad ? "WRONG (prefetch returned data?)" : "ok (fifo untouched)");
}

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
    uint32_t *S = src.cpu;
    for (int i = 0; i < 16384; i++)
        S[i] = 0x100000u + (uint32_t)i;
    __sync_synchronize();
    one(&d, &code, &unif, &src, &out, K_PREFETCH4, sizeof K_PREFETCH4, 4, 0xFFFFFF84u, "4 x vec4 prefetch (0x84)");
    one(&d, &code, &unif, &src, &out, K_PREFETCH12, sizeof K_PREFETCH12, 12, 0xFFFFFF84u, "12 x vec4 prefetch (0x84)");
    one(&d, &code, &unif, &src, &out, K_PREFETCH4, sizeof K_PREFETCH4, 4, 0xFFFFFF87u, "4 x u32 prefetch (0x87)");
    one(&d, &code, &unif, &src, &out, K_PREFETCH12, sizeof K_PREFETCH12, 12, 0xFFFFFF87u, "12 x u32 prefetch (0x87)");
    v3d_close(&d);
    return 0;
}
