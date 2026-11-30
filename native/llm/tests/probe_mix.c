/* probe_mix.c - can the CPU and the GPU stream DRAM at the same time? The GPU runs the sum4 streaming-read
 * kernel (probe_sum's, same uniforms) over a 64 MB BO in a loop, spin-waiting like pigpt; CPU threads read
 * private 64 MB buffers with NEON. Prints GPU alone, CPU alone, and both together, in GB/s.
 *   gcc -O3 -mcpu=cortex-a72 -o probe_mix tests/probe_mix.c v3d.c -lpthread && ./probe_mix [cpu_threads] [seconds] */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <arm_neon.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t code_off;
static uint32_t put_code(v3d_bo *code, const uint64_t *k, uint32_t n)
{
    uint32_t o = (code_off + 4095u) & ~4095u;
    memcpy((char *)code->cpu + o, k, n * 8u);
    code_off = o + n * 8u;
    return code->gpu + o;
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static volatile int stop;
static double cpu_bytes[8];
static volatile uint32_t sink;

static void *cpu_reader(void *arg)
{
    int id = (int)(long)arg;
    size_t n = 64u << 20;
    uint8_t *buf = aligned_alloc(64, n);
    memset(buf, id + 1, n);
    uint32x4_t acc = vdupq_n_u32(0);
    double bytes = 0;
    while (!stop) {
        for (size_t i = 0; i < n; i += 64) {
            uint32x4x4_t v = vld1q_u32_x4((const uint32_t *)(buf + i));
            acc = vaddq_u32(acc, vaddq_u32(vaddq_u32(v.val[0], v.val[1]), vaddq_u32(v.val[2], v.val[3])));
        }
        bytes += n;
    }
    sink += vgetq_lane_u32(acc, 0);
    cpu_bytes[id] = bytes;
    free(buf);
    return NULL;
}

static v3d_dev d;
static uint32_t k_addr, unif_gpu, n_iter;
static const uint32_t nb = 8, reqs = 4, big_bytes = 64u << 20;

static double gpu_run(double secs)
{
    double t0 = now_s(), bytes = 0;
    while (now_s() - t0 < secs) {
        v3d_dispatch(&d, k_addr, unif_gpu, nb);
        v3d_wait_spin(&d, 5000000000ll);
        bytes += (double)n_iter * reqs * nb * 256u;
    }
    return bytes / (now_s() - t0) / 1e9;
}

static double cpu_start(int threads, pthread_t *th)
{
    stop = 0;
    for (int i = 0; i < threads; i++)
        pthread_create(&th[i], NULL, cpu_reader, (void *)(long)i);
    return now_s();
}

static double cpu_stop(int threads, pthread_t *th, double t0)
{
    stop = 1;
    double total = 0;
    for (int i = 0; i < threads; i++) {
        pthread_join(th[i], NULL);
        total += cpu_bytes[i];
    }
    return total / (now_s() - t0) / 1e9;
}

int main(int argc, char **argv)
{
    int threads = argc > 1 ? atoi(argv[1]) : 3;
    double secs = argc > 2 ? atof(argv[2]) : 4.0;
    if (threads < 1 || threads > 8 || v3d_open(&d))
        return 1;
    v3d_bo code, unif, out, big;
    if (v3d_bo_new(&d, &code, 1u << 16) || v3d_bo_new(&d, &unif, 1u << 16) || v3d_bo_new(&d, &out, 1u << 16) ||
        v3d_bo_new(&d, &big, big_bytes))
        return 1;
    k_addr = put_code(&code, K_SUM, K_SUM_LEN);
    uint32_t *g = big.cpu, *u = unif.cpu;
    for (uint32_t i = 0; i < big_bytes / 4u; i++)
        g[i] = 1u;
    __sync_synchronize();
    n_iter = big_bytes / (nb * 256u * reqs);
    u[0] = n_iter;
    u[1] = big.gpu;
    u[2] = out.gpu;
    u[3] = nb * 256u;
    u[4] = 0xFCFCFCFCu; /* sum4: four lookups, one config byte each */
    u[5] = (uint32_t)-8;
    unif_gpu = unif.gpu;
    pthread_t th[8];

    double g_alone = gpu_run(secs);
    double t0 = cpu_start(threads, th);
    struct timespec ts = {(time_t)secs, (long)((secs - (time_t)secs) * 1e9)};
    nanosleep(&ts, NULL);
    double c_alone = cpu_stop(threads, th, t0);
    t0 = cpu_start(threads, th);
    double g_mix = gpu_run(secs);
    double c_mix = cpu_stop(threads, th, t0);
    printf("cpu threads %d: GPU alone %.2f GB/s | CPU alone %.2f GB/s | together: GPU %.2f + CPU %.2f = %.2f GB/s\n",
           threads, g_alone, c_alone, g_mix, c_mix, g_mix + c_mix);
    return 0;
}
