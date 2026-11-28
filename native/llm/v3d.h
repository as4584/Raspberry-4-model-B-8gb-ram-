/* v3d.h - minimal compute-only driver for the Raspberry Pi 4 GPU (V3D 4.2 / VideoCore VI).
 *
 * Talks straight to the kernel's v3d DRM driver through /dev/dri/renderD128: buffer objects
 * (BOs) in the GPU's MMU space plus compute-shader dispatches (CSD). Written from the Linux
 * uapi header <drm/v3d_drm.h> and Mesa's v3d CSD setup, both MIT licensed.
 *
 * BO CPU mappings are write-combined: writing them is fast, reading them is uncached and slow,
 * so the engine only reads small results (token ids, short vectors) back from the GPU.
 */
#ifndef V3D_H
#define V3D_H

#include <stdint.h>

typedef struct {
    uint32_t handle; /* GEM handle */
    uint32_t gpu;    /* address in the V3D MMU space (never 0) */
    uint32_t size;
    void *cpu;       /* CPU mapping */
} v3d_bo;

#define V3D_MAX_BOS 64

typedef struct {
    int fd;
    uint32_t sync;                     /* syncobj signalled by the newest queued job */
    uint32_t handles[V3D_MAX_BOS];     /* every live BO; each job may touch any of them */
    uint32_t nhandles;
    uint64_t jobs;                     /* dispatches queued so far */
    uint32_t perfmon;                  /* attached to every dispatch when nonzero */
    uint32_t submit_handle;            /* when nonzero, the only BO listed per dispatch */
} v3d_dev;

int v3d_open(v3d_dev *d);
void v3d_close(v3d_dev *d);
int v3d_bo_new(v3d_dev *d, v3d_bo *bo, uint32_t size);
void v3d_bo_free(v3d_dev *d, v3d_bo *bo);

/* Queue one compute dispatch of `batches` workgroups of 16 lanes (one QPU thread each).
 * Each batch finds its index in rf0 & 0xffff at entry; up to 8 batches land on 8 distinct
 * QPUs. Jobs on one fd run in submission
 * order, so a chain of dispatches needs no extra synchronisation. Returns 0 or -errno. */
int v3d_dispatch(v3d_dev *d, uint32_t code, uint32_t unif, uint32_t batches);

/* List only `bo` in later dispatches. The kernel locks every listed BO per submit (9 BOs: 9.5 us
 * submit, 50 us round trip; 1 BO: 7.1 / 45 us, tests/probe_rtt.c). Safe when no BO is freed while
 * a job runs: v3d BOs stay pinned and GPU-mapped from creation to free, and jobs on the one CSD
 * queue run in submission order. */
void v3d_submit_list_only(v3d_dev *d, const v3d_bo *bo);

/* Raw dispatch with an explicit workgroup/supergroup layout (bring-up experiments). */
int v3d_dispatch_cfg(v3d_dev *d, uint32_t code, uint32_t unif, uint32_t wg_x, uint32_t wg_size, uint32_t wgs_per_sg,
                     uint32_t batches_per_sg, uint32_t num_batches);

/* Block until every queued job has finished (0, or -ETIME on timeout). */
int v3d_wait(v3d_dev *d, int64_t timeout_ns);

/* Same, but busy-polls instead of sleeping. Keeping a CPU core busy matters on the Pi 4: when
 * every core idles, the firmware's DVFS drops the SoC clocks and GPU memory bandwidth falls from
 * ~7.7 to 3-5 GB/s (measured), and polling also returns ~30 us sooner than a sleeping wait. */
int v3d_wait_spin(v3d_dev *d, int64_t timeout_ns);

uint64_t v3d_now_ns(void);

/* Hardware performance counters (ids from enum in <drm/v3d_drm.h>, at most 32). */
int v3d_perfmon_new(v3d_dev *d, const uint8_t *counters, uint32_t n); /* returns id > 0 or -errno */
int v3d_perfmon_read(v3d_dev *d, uint32_t id, uint64_t *values);
void v3d_perfmon_free(v3d_dev *d, uint32_t id);

#endif
