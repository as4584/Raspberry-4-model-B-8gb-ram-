/* bench_attn.c - decode attention cost: warm (one layer repeated) vs cold (24 layers in turn). */
#define main pigpt_unused_main
#include "../qwen.c"
#undef main
#include <stdio.h>

int main(int argc, char **argv)
{
    uint32_t n = argc > 1 ? (uint32_t)atoi(argv[1]) : 209, ctx = 2048, layers = 24;
    qwen m;
    memset(&m, 0, sizeof m);
    m.n_layer = layers;
    m.n_head = 14;
    m.n_kv = 2;
    m.hd = 64;
    m.ctx = ctx;
    m.attn_par_min = 100000;
    size_t kv = (size_t)layers * ctx * 128;
    m.kc = malloc(kv * 2);
    m.vc = malloc(kv * 2);
    m.att_sc_per = (size_t)ATT_MAXG * (ctx + 32);
    m.att_sc = malloc(m.att_sc_per * sizeof(float));
    for (size_t i = 0; i < kv; i++) {
        __fp16 a = (__fp16)((float)((i * 2654435761u) >> 24) / 256.0f - 0.5f);
        memcpy(&m.kc[i], &a, 2);
        memcpy(&m.vc[i], &a, 2);
    }
    float q[896], out[896];
    for (int i = 0; i < 896; i++)
        q[i] = (float)(i % 13) / 13.0f - 0.5f;
    m.pos = n - 1;
    for (int mode = 0; mode < 2; mode++) {
        double best = 1e30;
        for (int rep = 0; rep < 20; rep++) {
            uint64_t t0 = v3d_now_ns();
            for (uint32_t l = 0; l < layers; l++)
                attention(&m, mode ? l : 0, q, out);
            double ms = (v3d_now_ns() - t0) / 1e6;
            if (ms < best)
                best = ms;
        }
        printf("n=%u %s: %.2f ms per token (24 layers), %.1f ns per head-position\n", n,
               mode ? "cold (24 layers)" : "warm (layer 0 x24)", best, best * 1e6 / (24.0 * 14 * n));
    }
    return 0;
}
