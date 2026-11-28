/* probe_isa.c - verify the QPU instruction facts the GEMV kernel depends on (see k_probe). */
#include "../kernels/kernels_gen.h"
#include "../v3d.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static float h2f(uint16_t h)
{
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0)
        f = s; /* zero (denormals flushed) */
    else if (e == 31)
        f = s | 0x7f800000u | (m << 13);
    else
        f = s | ((e - 15 + 127) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}

int main(void)
{
    v3d_dev d;
    if (v3d_open(&d))
        return 1;
    v3d_bo code, unif, buf;
    if (v3d_bo_new(&d, &code, 1u << 16) || v3d_bo_new(&d, &unif, 1u << 16) || v3d_bo_new(&d, &buf, 1u << 16))
        return 1;
    memcpy(code.cpu, K_PROBE, sizeof K_PROBE);
    uint32_t *u = unif.cpu, *b = buf.cpu;
    uint32_t out = buf.gpu, a = buf.gpu + 4096, us = buf.gpu + 8192;
    uint32_t *A = b + 1024, *U = b + 2048;
    /* a: SWAR-packed (u0 + u1<<16) for lanes 0-7, fp16 pairs / signed values for 8-15 */
    const uint16_t h_lo[16] = {0x3c00, 0xc000, 0x3555, 0x0000, 0x7bff, 0x3800, 0xbc00, 0x4248,
                               0x3c00, 0xc000, 0x3555, 0x0000, 0x7bff, 0x3800, 0xbc00, 0x4248};
    for (int l = 0; l < 16; l++) {
        if (l < 8)
            A[l] = (uint32_t)(l * 2 + 1) | ((uint32_t)(15 - l) << 16);
        else
            A[l] = (uint32_t)h_lo[l] | ((uint32_t)h_lo[15 - l] << 16);
    }
    A[7] = 0xfff38000u; /* negative-looking value for asr / split */
    U[0] = (uint32_t)-97; /* s0: negative activation */
    U[1] = 0x12345678u;
    u[0] = out;
    u[1] = a;
    u[2] = us;
    u[3] = unif.gpu + 4 * 4; /* address of v0 in this stream */
    u[4] = 1000;             /* v0 */
    u[5] = 7;                /* v1 */
    memset(b, 0xee, 4096);
    __sync_synchronize();
    v3d_dispatch(&d, code.gpu, unif.gpu, 1);
    int r = v3d_wait(&d, 1000000000ll);
    int bad = 0;
    for (int l = 0; l < 16; l++) {
        const uint32_t *o = b + l * 8;
        int32_t s0 = -97;
        int32_t a24 = (int32_t)(A[l] << 8) >> 8; /* smul24 sign-extends bit 23 */
        int32_t want_mul = a24 * s0;
        float f_lo = h2f((uint16_t)A[l]), f_hi = h2f((uint16_t)(A[l] >> 16));
        float got_lo, got_hi, got_itof;
        memcpy(&got_lo, &o[3], 4);
        memcpy(&got_hi, &o[4], 4);
        memcpy(&got_itof, &o[5], 4);
        int ok_mul = (int32_t)o[0] == want_mul;
        int ok_s1 = o[1] == 0x12345678u;
        int ok_asr = (int32_t)o[2] == ((int32_t)A[l] >> 16);
        int ok_lo = got_lo == f_lo || (isnan(got_lo) && isnan(f_lo));
        int ok_hi = got_hi == f_hi || (isnan(got_hi) && isnan(f_hi));
        int ok_itof = got_itof == (float)(int32_t)A[l];
        int ok_split = (int32_t)o[6] == (((int32_t)A[l] + 0x8000) >> 16);
        int ok_loop = o[7] == 3 * (1000 + 7);
        int ok = ok_mul && ok_s1 && ok_asr && ok_lo && ok_hi && ok_itof && ok_split && ok_loop;
        if (!ok || l == 0 || l == 7) {
            printf("lane %2d a=%08x  smul24 %d/%d %s | s1 %s | asr %s | lo %g/%g %s | hi %g/%g %s | itof %s | split %s | loop %u %s\n", l,
                   A[l], (int32_t)o[0], want_mul, ok_mul ? "ok" : "BAD", ok_s1 ? "ok" : "BAD", ok_asr ? "ok" : "BAD", got_lo,
                   f_lo, ok_lo ? "ok" : "BAD", got_hi, f_hi, ok_hi ? "ok" : "BAD", ok_itof ? "ok" : "BAD",
                   ok_split ? "ok" : "BAD", o[7], ok_loop ? "ok" : "BAD");
        }
        bad += !ok;
    }
    printf("wait=%d  %s (%d bad lanes)\n", r, bad ? "FAILED" : "ALL OK", bad);
    v3d_close(&d);
    return bad != 0;
}
