/* bench_swiglu.c - SwiGLU cost per element (4864 = Qwen2.5-0.5B ffn, in cache): the engine's
 * swiglu() vs four independent vectors per step with an exact divide or a refined reciprocal.
 * (Measured before the engine adopted the last variant: 8.37 / 5.96 / 4.90 ns per element.) */
#define main pigpt_unused_main
#include "../qwen.c"
#undef main
#include <stdio.h>

static void swiglu_x4(float *act, const float *g, const float *u, uint32_t n, int nr)
{
    uint32_t i = 0;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 16 <= n; i += 16) {
        float32x4_t g0 = vld1q_f32(g + i), g1 = vld1q_f32(g + i + 4), g2 = vld1q_f32(g + i + 8), g3 = vld1q_f32(g + i + 12);
        float32x4_t d0 = vaddq_f32(one, exp_ps(vnegq_f32(g0))), d1 = vaddq_f32(one, exp_ps(vnegq_f32(g1)));
        float32x4_t d2 = vaddq_f32(one, exp_ps(vnegq_f32(g2))), d3 = vaddq_f32(one, exp_ps(vnegq_f32(g3)));
        float32x4_t s0, s1, s2, s3;
        if (nr) { /* reciprocal estimate + two Newton steps */
            s0 = vrecpeq_f32(d0), s1 = vrecpeq_f32(d1), s2 = vrecpeq_f32(d2), s3 = vrecpeq_f32(d3);
            s0 = vmulq_f32(s0, vrecpsq_f32(d0, s0)), s1 = vmulq_f32(s1, vrecpsq_f32(d1, s1));
            s2 = vmulq_f32(s2, vrecpsq_f32(d2, s2)), s3 = vmulq_f32(s3, vrecpsq_f32(d3, s3));
            s0 = vmulq_f32(s0, vrecpsq_f32(d0, s0)), s1 = vmulq_f32(s1, vrecpsq_f32(d1, s1));
            s2 = vmulq_f32(s2, vrecpsq_f32(d2, s2)), s3 = vmulq_f32(s3, vrecpsq_f32(d3, s3));
            s0 = vmulq_f32(g0, s0), s1 = vmulq_f32(g1, s1), s2 = vmulq_f32(g2, s2), s3 = vmulq_f32(g3, s3);
        } else {
            s0 = vdivq_f32(g0, d0), s1 = vdivq_f32(g1, d1), s2 = vdivq_f32(g2, d2), s3 = vdivq_f32(g3, d3);
        }
        vst1q_f32(act + i, vmulq_f32(s0, vld1q_f32(u + i)));
        vst1q_f32(act + i + 4, vmulq_f32(s1, vld1q_f32(u + i + 4)));
        vst1q_f32(act + i + 8, vmulq_f32(s2, vld1q_f32(u + i + 8)));
        vst1q_f32(act + i + 12, vmulq_f32(s3, vld1q_f32(u + i + 12)));
    }
    if (i < n)
        swiglu(act + i, g + i, u + i, n - i);
}

int main(void)
{
    enum { N = 4864, REPS = 2000 };
    static float g[N], u[N], a0[N], a1[N], a2[N];
    for (int i = 0; i < N; i++) {
        g[i] = ((i * 2654435761u) >> 8) / 16777216.0f * 16.0f - 8.0f;
        u[i] = ((i * 40503u) & 1023) / 512.0f - 1.0f;
    }
    for (int k = 0; k < 3; k++) {
        double best = 1e30;
        for (int r = 0; r < REPS; r++) {
            uint64_t t0 = v3d_now_ns();
            if (k == 0)
                swiglu(a0, g, u, N);
            else
                swiglu_x4(k == 1 ? a1 : a2, g, u, N, k == 2);
            double ns = (double)(v3d_now_ns() - t0);
            if (ns < best)
                best = ns;
        }
        double maxrel = 0;
        const float *a = k == 0 ? a0 : k == 1 ? a1 : a2;
        for (int i = 0; i < N; i++) {
            double ref = g[i] / (1.0 + exp(-(double)g[i])) * u[i];
            double e = fabs(a[i] - ref) / (fabs(ref) + 1e-6);
            if (e > maxrel)
                maxrel = e;
        }
        printf("%-28s %6.1f us per 4864 (%.2f ns/elem), max rel err %.1e\n",
               k == 0 ? "engine swiglu()" : k == 1 ? "4 vectors, divide" : "4 vectors, recpe+2 NR", best / 1e3,
               best / N, maxrel);
    }
    return 0;
}
