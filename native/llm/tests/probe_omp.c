/* probe_omp.c - cost of an OpenMP parallel region on the A72 for a prefill-sized elementwise step
 * (68 tokens x 896): parallel vs serial residual add, and an empty region. Source of the README's
 * "~50 us per region" finding.   gcc -O2 -fopenmp probe_omp.c -o probe_omp && OMP_WAIT_POLICY=passive ./probe_omp */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
int main(void)
{
    static float x[68 * 896], y[68 * 896];
    for (int i = 0; i < 68 * 896; i++) x[i] = y[i] = i;
    for (int mode = 0; mode < 3; mode++) {
        double best = 1e30, sum = 0;
        int reps = 200;
        for (int r = 0; r < reps; r++) {
            double t0 = now_us();
            if (mode == 0) {
#pragma omp parallel for schedule(static)
                for (int t = 0; t < 68; t++)
                    for (int i = 0; i < 896; i++) x[t * 896 + i] += y[t * 896 + i];
            } else if (mode == 1) {
                for (int t = 0; t < 68; t++)
                    for (int i = 0; i < 896; i++) x[t * 896 + i] += y[t * 896 + i];
            } else {
#pragma omp parallel
                { }
            }
            double dt = now_us() - t0;
            sum += dt;
            if (dt < best) best = dt;
            /* a little serial work between regions, like the prefill loop */
            volatile double z = 0; for (int k = 0; k < 2000; k++) z += k;
        }
        printf("%s: best %.1f us, mean %.1f us\n", mode == 0 ? "parallel resid" : mode == 1 ? "serial resid" : "empty region", best, sum / reps);
    }
    return 0;
}
