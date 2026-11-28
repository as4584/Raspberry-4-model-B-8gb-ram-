/* probe_perf.c - V3D hardware counters for the GEMV kernels: where do the cycles go? */
#include "../q4.h"
#include "../v3d.h"

#include <drm/v3d_drm.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct { uint8_t id; const char *name; } C[] = {
    {V3D_PERFCNT_CYCLE_COUNT, "cycles"},
    {V3D_PERFCNT_COMPUTE_ACTIVE, "compute_active"},
    {V3D_PERFCNT_QPU_IDLE_CYCLES, "qpu_idle"},
    {V3D_PERFCNT_QPU_CYCLES_VALID_INSTR, "qpu_valid_instr"},
    {V3D_PERFCNT_QPU_CYCLES_TMU_STALL, "qpu_tmu_stall"},
    {V3D_PERFCNT_QPU_CYCLES_SCOREBOARD_STALL, "qpu_scoreboard_stall"},
    {V3D_PERFCNT_QPU_IC_HIT, "icache_hit"},
    {V3D_PERFCNT_QPU_IC_MISS, "icache_miss"},
    {V3D_PERFCNT_QPU_UC_HIT, "ucache_hit"},
    {V3D_PERFCNT_QPU_UC_MISS, "ucache_miss"},
    {V3D_PERFCNT_TMU_TCACHE_ACCESS, "tmu_cache_access"},
    {V3D_PERFCNT_TMU_TCACHE_MISS, "tmu_cache_miss"},
    {V3D_PERFCNT_TMU_ACTIVE_CYCLES, "tmu_active"},
    {V3D_PERFCNT_TMU_STALLED_CYCLES, "tmu_stalled"},
    {V3D_PERFCNT_TMU_CONFIG_ACCESSES, "tmu_config_access"},
    {V3D_PERFCNT_L2T_HITS, "l2t_hits"},
    {V3D_PERFCNT_L2T_MISSES, "l2t_misses"},
    {V3D_PERFCNT_L2T_TMU_READS, "l2t_tmu_reads"},
    {V3D_PERFCNT_L2T_TMU_R_MISSES, "l2t_tmu_r_misses"},
    {V3D_PERFCNT_L2T_TMUCFG_READS, "l2t_tmucfg_reads"},
    {V3D_PERFCNT_L2T_SLC0_READS, "l2t_slc0_reads"},
    {V3D_PERFCNT_L2T_SLC0_MISSES, "l2t_slc0_misses"},
    {V3D_PERFCNT_L2T_SLC1_READS, "l2t_slc1_reads"},
    {V3D_PERFCNT_L2T_SLC1_MISSES, "l2t_slc1_misses"},
    {V3D_PERFCNT_CORE_MEM_READS, "core_mem_reads"},
    {V3D_PERFCNT_L2T_NO_ID_STALL, "l2t_no_id_stall"},
    {V3D_PERFCNT_L2T_COM_QUE_STALL, "l2t_com_que_stall"},
};
#define NC (sizeof C / sizeof *C)

static void run(v3d_dev *d, uint32_t R, uint32_t K, uint32_t rpl)
{
    q4_shape sh;
    q4_shape_init(&sh, R, K, 1, rpl);
    v3d_bo code, unif, w, s, x, out;
    v3d_bo_new(d, &code, 1u << 16);
    v3d_bo_new(d, &unif, 4096);
    v3d_bo_new(d, &w, sh.w_bytes);
    v3d_bo_new(d, &s, sh.s_bytes);
    v3d_bo_new(d, &x, q4_stream_words(&sh) * 4u + 4096u);
    v3d_bo_new(d, &out, R * 4u + 4096u);
    uint32_t kb;
    memcpy(code.cpu, q4_kernel(&sh, &kb), kb);
    q4_uniforms(&sh, unif.cpu, w.gpu, s.gpu, x.gpu, out.gpu);
    memset(w.cpu, 0x5a, sh.w_bytes);
    memset(s.cpu, 0x11, sh.s_bytes);
    float *zx = calloc(K, 4);
    q4_quant_x(&sh, zx, x.cpu, NULL, NULL);
    free(zx);
    __sync_synchronize();
    for (int i = 0; i < 3; i++) {
        v3d_dispatch(d, code.gpu, unif.gpu, 8);
        v3d_wait_spin(d, 2000000000ll);
    }
    uint8_t ids[NC];
    for (unsigned i = 0; i < NC; i++)
        ids[i] = C[i].id;
    int pm = v3d_perfmon_new(d, ids, NC);
    if (pm <= 0) {
        printf("perfmon_new failed: %d\n", pm);
        return;
    }
    d->perfmon = (uint32_t)pm;
    uint64_t t0 = v3d_now_ns();
    v3d_dispatch(d, code.gpu, unif.gpu, 8);
    v3d_wait_spin(d, 2000000000ll);
    double us = (v3d_now_ns() - t0) / 1e3;
    d->perfmon = 0;
    uint64_t v[32] = {0};
    v3d_perfmon_read(d, (uint32_t)pm, v);
    v3d_perfmon_free(d, (uint32_t)pm);
    printf("== rpl=%u %u x %u: %.1f us, %.2f GB/s\n", rpl, R, K, us,
           sh.items * (double)(sh.item_w_bytes + sh.item_s_bytes) / (us * 1e3));
    for (unsigned i = 0; i < NC; i++)
        printf("  %-22s %12llu\n", C[i].name, (unsigned long long)v[i]);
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
    run(&d, 9728, 896, 2);
    run(&d, 9728, 896, 4);
    v3d_close(&d);
    return 0;
}
