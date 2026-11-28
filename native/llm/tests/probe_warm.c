/* probe_warm.c - does GPU read bandwidth depend on how recently the GPU was busy? */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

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
    memcpy(code.cpu, K_SUM2, sizeof K_SUM2);
    uint32_t *u = unif.cpu;
    const uint32_t nb = 8, reqs = 2;
    for (uint32_t i = 0; i < big_bytes / 4u; i++)
        ((uint32_t *)big.cpu)[i] = i;
    __sync_synchronize();
    for (int mb = 1; mb <= 64; mb *= 4) {
        uint32_t bytes = (uint32_t)mb << 20;
        u[0] = bytes / (nb * 256u * reqs);
        u[1] = big.gpu;
        u[2] = out.gpu;
        u[3] = nb * 256u;
        u[4] = 0xFFFFFCFCu;
        u[5] = (uint32_t)-8;
        for (int idle_ms = 0; idle_ms <= 1000; idle_ms = idle_ms ? idle_ms * 10 : 1) {
            printf("%2d MiB, after %4d ms idle:", mb, idle_ms);
            for (int rep = 0; rep < 6; rep++) {
                if (idle_ms)
                    usleep((useconds_t)idle_ms * 1000u);
                uint64_t t0 = v3d_now_ns();
                v3d_dispatch(&d, code.gpu, unif.gpu, nb);
                v3d_wait(&d, 5000000000ll);
                printf(" %5.2f", bytes / ((v3d_now_ns() - t0) / 1e9) / 1e9);
            }
            printf(" GB/s\n");
        }
    }
    v3d_close(&d);
    return 0;
}
