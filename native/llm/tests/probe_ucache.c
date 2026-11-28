/* probe_ucache.c - how small must each QPU's x stream be to stay in the uniform cache?
 * Same 4-row kernel; K and S chosen so each QPU re-reads a stream of a given size per item. */
#include "../q4.h"
#include "../v3d.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void run(v3d_dev *d, uint32_t R, uint32_t K, uint32_t S)
{
    q4_shape sh;
    if (q4_shape_init(&sh, R, K, S, 4)) {
        printf("bad shape\n");
        return;
    }
    v3d_bo code, unif, w, s, x, out;
    v3d_bo_new(d, &code, 1u << 16);
    v3d_bo_new(d, &unif, 4096);
    v3d_bo_new(d, &w, sh.w_bytes);
    v3d_bo_new(d, &s, sh.s_bytes);
    v3d_bo_new(d, &x, q4_stream_words(&sh) * 4u + 4096u);
    v3d_bo_new(d, &out, R * S * 4u + 4096u);
    uint32_t kb;
    memcpy(code.cpu, q4_kernel(&sh, &kb), kb);
    q4_uniforms(&sh, unif.cpu, w.gpu, s.gpu, x.gpu, out.gpu);
    memset(w.cpu, 0x5a, sh.w_bytes);
    memset(s.cpu, 0x11, sh.s_bytes);
    float *zx = calloc(K, 4);
    q4_quant_x(&sh, zx, x.cpu, NULL, NULL);
    free(zx);
    __asm__ volatile("dsb sy" ::: "memory");
    double best = 1e30;
    for (int i = 0; i < 15; i++) {
        uint64_t t0 = v3d_now_ns();
        v3d_dispatch(d, code.gpu, unif.gpu, 8);
        v3d_wait_spin(d, 2000000000ll);
        double us = (v3d_now_ns() - t0) / 1e3;
        if (us < best)
            best = us;
    }
    printf("R=%5u K=%4u S=%u: per-QPU stream %5u B, items/QPU %3u -> %.2f GB/s\n", R, K, S,
           q4_stream_words(&sh) / S * 4u, sh.items / 8, sh.items * (double)(sh.item_w_bytes + sh.item_s_bytes) / (best * 1e3));
    v3d_bo_free(d, &out);
    v3d_bo_free(d, &x);
    v3d_bo_free(d, &s);
    v3d_bo_free(d, &w);
    v3d_bo_free(d, &unif);
    v3d_bo_free(d, &code);
}

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    for (uint32_t S = 1; S <= 8; S *= 2)
        run(&d, 8192, 1024, S);
    for (uint32_t S = 1; S <= 8; S *= 2)
        run(&d, 16384, 512, S);
    for (uint32_t S = 1; S <= 8; S *= 2)
        run(&d, 32768, 256, S);
    v3d_close(&d);
    return 0;
}
