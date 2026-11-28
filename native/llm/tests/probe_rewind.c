/* probe_rewind.c - timing only: 4-row GEMV vs. the variant whose x stream stays cache-resident. */
#include "../kernels/kernels_gen.h"
#include "../q4.h"
#include "../v3d.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double run(v3d_dev *d, const uint64_t *k, size_t kb, uint32_t R, uint32_t K)
{
    q4_shape sh;
    q4_shape_init(&sh, R, K, 1, 4);
    v3d_bo code, unif, w, s, x, out;
    v3d_bo_new(d, &code, 1u << 16);
    v3d_bo_new(d, &unif, 4096);
    v3d_bo_new(d, &w, sh.w_bytes);
    v3d_bo_new(d, &s, sh.s_bytes);
    v3d_bo_new(d, &x, q4_stream_words(&sh) * 4u + 4096u);
    v3d_bo_new(d, &out, R * 4u + 4096u);
    memcpy(code.cpu, k, kb);
    q4_uniforms(&sh, unif.cpu, w.gpu, s.gpu, x.gpu, out.gpu);
    memset(w.cpu, 0x5a, sh.w_bytes);
    memset(s.cpu, 0x11, sh.s_bytes);
    float *zx = calloc(K, 4);
    q4_quant_x(&sh, zx, x.cpu, NULL, NULL);
    free(zx);
    __sync_synchronize();
    double best = 1e30;
    for (int i = 0; i < 20; i++) {
        uint64_t t0 = v3d_now_ns();
        v3d_dispatch(d, code.gpu, unif.gpu, 8);
        v3d_wait_spin(d, 2000000000ll);
        double us = (v3d_now_ns() - t0) / 1e3;
        if (us < best)
            best = us;
    }
    v3d_bo_free(d, &out);
    v3d_bo_free(d, &x);
    v3d_bo_free(d, &s);
    v3d_bo_free(d, &w);
    v3d_bo_free(d, &unif);
    v3d_bo_free(d, &code);
    return sh.items * (double)(sh.item_w_bytes + sh.item_s_bytes) / (best * 1e3);
}

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    printf("gate_up 9728x896: normal %.2f GB/s, x stream cache-resident %.2f GB/s\n",
           run(&d, K_GEMV_Q4X4, sizeof K_GEMV_Q4X4, 9728, 896), run(&d, K_GEMV_Q4X4_RW, sizeof K_GEMV_Q4X4_RW, 9728, 896));
    printf("lm_head 151936x896: normal %.2f GB/s, x stream cache-resident %.2f GB/s\n",
           run(&d, K_GEMV_Q4X4, sizeof K_GEMV_Q4X4, 151936, 896),
           run(&d, K_GEMV_Q4X4_RW, sizeof K_GEMV_Q4X4_RW, 151936, 896));
    v3d_close(&d);
    return 0;
}
