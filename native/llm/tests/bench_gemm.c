/* bench_gemm.c - CPU batched Q4_0 x Q8 GEMM: correctness vs scalar reference and GMAC/s. */
#include "../cpu_gemm.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint16_t f2h(float f)
{
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

int main(int argc, char **argv)
{
    const uint32_t shapes[][2] = {{1152, 896}, {9728, 896}, {896, 4864}};
    srand(1);
    for (unsigned s = 0; s < 3; s++) {
        uint32_t R = shapes[s][0], K = shapes[s][1], nb = K / 32;
        uint8_t *W = malloc((size_t)R * nb * 18);
        for (size_t i = 0; i < (size_t)R * nb; i++) {
            uint16_t h = f2h(0.01f + 0.02f * (rand() % 100) / 100.0f);
            memcpy(W + i * 18, &h, 2);
            for (int j = 0; j < 16; j++)
                W[i * 18 + 2 + j] = (uint8_t)rand();
        }
        static const uint32_t Ts_default[] = {8, 16, 32, 64}, Ts_sweep[] = {1, 2, 4, 6, 8, 10, 12, 13, 16, 19, 24, 64};
        const int sweep = argc > 1 && argv[1][0] == 's';
        const uint32_t *Ts = sweep ? Ts_sweep : Ts_default;
        const unsigned nT = sweep ? sizeof Ts_sweep / sizeof *Ts_sweep : sizeof Ts_default / sizeof *Ts_default;
        for (unsigned ti = 0; ti < nT; ti++) {
            const uint32_t T = Ts[ti];
            float *x = malloc((size_t)T * K * 4), *Y = malloc((size_t)T * R * 4);
            for (size_t i = 0; i < (size_t)T * K; i++)
                x[i] = (rand() % 2001 - 1000) / 1000.0f;
            q8blk *X = malloc((size_t)T * nb * sizeof(q8blk));
            q8_quant_rows(x, T, K, X);
            q40_rows w = {{W}, {R}, 1};
            gemm_q40_q8(&w, R, K, X, T, Y, R);
            /* spot-check a few outputs against a scalar reference */
            double maxe = 0;
            for (int k = 0; k < 20; k++) {
                uint32_t r = (uint32_t)rand() % R, t = (uint32_t)rand() % T;
                double ref = 0;
                for (uint32_t g = 0; g < nb; g++) {
                    const uint8_t *b = W + ((size_t)r * nb + g) * 18;
                    __fp16 hd;
                    memcpy(&hd, b, 2);
                    int dot = 0;
                    for (int j = 0; j < 32; j++) {
                        int u = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
                        dot += (u - 8) * X[(size_t)t * nb + g].q[j];
                    }
                    ref += (double)(float)hd * X[(size_t)t * nb + g].d * dot;
                }
                double e = fabs(ref - Y[(size_t)t * R + r]) / (fabs(ref) + 1e-3);
                if (e > maxe)
                    maxe = e;
            }
            double best = 1e9;
            for (int rep = 0; rep < 5; rep++) {
                double t0 = now();
                gemm_q40_q8(&w, R, K, X, T, Y, R);
                double dt = now() - t0;
                if (dt < best)
                    best = dt;
            }
            printf("R=%5u K=%4u T=%2u: %7.2f ms  %5.1f GMAC/s  (max rel err %.1e, %d threads)\n", R, K, T, best * 1e3,
                   (double)R * K * T / best / 1e9, maxe, omp_get_max_threads());
            free(x);
            free(Y);
            free(X);
        }
        free(W);
    }
    return 0;
}
