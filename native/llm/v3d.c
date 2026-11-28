/* v3d.c - see v3d.h. */
#include "v3d.h"

#include <drm/drm.h>
#include <drm/v3d_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

/* CSD config register fields (Mesa src/broadcom/common/v3d_csd.h, MIT). */
#define CSD_CFG012_WG_COUNT_SHIFT 16
#define CSD_CFG3_BATCHES_PER_SG_M1_SHIFT 12
#define CSD_CFG3_WGS_PER_SG_SHIFT 8
#define CSD_CFG3_WG_SIZE_SHIFT 0

static int xioctl(int fd, unsigned long req, void *arg)
{
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && (errno == EINTR || errno == EAGAIN));
    return r == -1 ? -errno : 0;
}

uint64_t v3d_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

int v3d_open(v3d_dev *d)
{
    memset(d, 0, sizeof *d);
    d->fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (d->fd < 0)
        return -errno;
    struct drm_syncobj_create sc = {.flags = DRM_SYNCOBJ_CREATE_SIGNALED};
    int r = xioctl(d->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc);
    if (r) {
        close(d->fd);
        d->fd = -1;
        return r;
    }
    d->sync = sc.handle;
    return 0;
}

void v3d_close(v3d_dev *d)
{
    if (d->fd < 0)
        return;
    v3d_wait(d, 5000000000ll);
    struct drm_syncobj_destroy sd = {.handle = d->sync};
    xioctl(d->fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
    close(d->fd);
    d->fd = -1;
}

int v3d_bo_new(v3d_dev *d, v3d_bo *bo, uint32_t size)
{
    memset(bo, 0, sizeof *bo);
    if (d->nhandles >= V3D_MAX_BOS)
        return -ENOSPC;
    size = (size + 4095u) & ~4095u;
    struct drm_v3d_create_bo c = {.size = size};
    int r = xioctl(d->fd, DRM_IOCTL_V3D_CREATE_BO, &c);
    if (r)
        return r;
    struct drm_v3d_mmap_bo m = {.handle = c.handle};
    r = xioctl(d->fd, DRM_IOCTL_V3D_MMAP_BO, &m);
    void *p = r ? MAP_FAILED : mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, d->fd, (off_t)m.offset);
    if (p == MAP_FAILED) {
        struct drm_gem_close gc = {.handle = c.handle};
        xioctl(d->fd, DRM_IOCTL_GEM_CLOSE, &gc);
        return r ? r : -ENOMEM;
    }
    bo->handle = c.handle;
    bo->gpu = c.offset;
    bo->size = size;
    bo->cpu = p;
    d->handles[d->nhandles++] = c.handle;
    return 0;
}

void v3d_bo_free(v3d_dev *d, v3d_bo *bo)
{
    if (!bo->handle)
        return;
    munmap(bo->cpu, bo->size);
    for (uint32_t i = 0; i < d->nhandles; i++)
        if (d->handles[i] == bo->handle) {
            d->handles[i] = d->handles[--d->nhandles];
            break;
        }
    struct drm_gem_close gc = {.handle = bo->handle};
    xioctl(d->fd, DRM_IOCTL_GEM_CLOSE, &gc);
    memset(bo, 0, sizeof *bo);
}

int v3d_dispatch_cfg(v3d_dev *d, uint32_t code, uint32_t unif, uint32_t wg_x, uint32_t wg_size, uint32_t wgs_per_sg,
                     uint32_t batches_per_sg, uint32_t num_batches)
{
    if (!wg_x || wg_x > 0xffff || !num_batches || !batches_per_sg || batches_per_sg > 16 || !wgs_per_sg ||
        wgs_per_sg > 16)
        return -EINVAL;
    struct drm_v3d_submit_csd s;
    memset(&s, 0, sizeof s);
    s.cfg[0] = wg_x << CSD_CFG012_WG_COUNT_SHIFT;
    s.cfg[1] = 1u << CSD_CFG012_WG_COUNT_SHIFT;
    s.cfg[2] = 1u << CSD_CFG012_WG_COUNT_SHIFT;
    s.cfg[3] = ((wgs_per_sg & 0xfu) << CSD_CFG3_WGS_PER_SG_SHIFT) |
               ((batches_per_sg - 1) << CSD_CFG3_BATCHES_PER_SG_M1_SHIFT) | ((wg_size & 0xffu) << CSD_CFG3_WG_SIZE_SHIFT);
    s.cfg[4] = num_batches - 1; /* V3D 4.2 takes the batch count minus one */
    s.cfg[5] = code;            /* single-threaded QPU programs, NaNs not propagated */
    s.cfg[6] = unif;
    s.bo_handles = (uint64_t)(uintptr_t)(d->submit_handle ? &d->submit_handle : d->handles);
    s.bo_handle_count = d->submit_handle ? 1 : d->nhandles;
    s.out_sync = d->sync;
    s.perfmon_id = d->perfmon;
    int r = xioctl(d->fd, DRM_IOCTL_V3D_SUBMIT_CSD, &s);
    if (!r)
        d->jobs++;
    return r;
}

void v3d_submit_list_only(v3d_dev *d, const v3d_bo *bo) { d->submit_handle = bo ? bo->handle : 0; }

int v3d_dispatch(v3d_dev *d, uint32_t code, uint32_t unif, uint32_t batches)
{
    /* One 16-lane workgroup per batch, all in one supergroup: measured on the Pi 4, this is the
     * layout that puts 8 batches on 8 different QPUs (one per supergroup piles them onto 3-7). */
    uint32_t sg = batches < 16 ? batches : 16;
    return v3d_dispatch_cfg(d, code, unif, batches, 16, sg, sg, batches);
}

int v3d_wait(v3d_dev *d, int64_t timeout_ns)
{
    struct drm_syncobj_wait w;
    memset(&w, 0, sizeof w);
    w.handles = (uint64_t)(uintptr_t)&d->sync;
    w.count_handles = 1;
    w.timeout_nsec = (int64_t)v3d_now_ns() + timeout_ns; /* absolute CLOCK_MONOTONIC */
    w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
    return xioctl(d->fd, DRM_IOCTL_SYNCOBJ_WAIT, &w);
}

int v3d_wait_spin(v3d_dev *d, int64_t timeout_ns)
{
    const uint64_t end = v3d_now_ns() + (uint64_t)timeout_ns;
    struct drm_syncobj_wait w;
    for (;;) {
        memset(&w, 0, sizeof w);
        w.handles = (uint64_t)(uintptr_t)&d->sync;
        w.count_handles = 1;
        w.timeout_nsec = 0; /* poll */
        w.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL;
        int r = xioctl(d->fd, DRM_IOCTL_SYNCOBJ_WAIT, &w);
        if (r != -ETIME)
            return r;
        if (v3d_now_ns() > end)
            return -ETIME;
    }
}

int v3d_perfmon_new(v3d_dev *d, const uint8_t *counters, uint32_t n)
{
    if (!n || n > DRM_V3D_MAX_PERF_COUNTERS)
        return -EINVAL;
    struct drm_v3d_perfmon_create c;
    memset(&c, 0, sizeof c);
    c.ncounters = n;
    memcpy(c.counters, counters, n);
    int r = xioctl(d->fd, DRM_IOCTL_V3D_PERFMON_CREATE, &c);
    return r ? r : (int)c.id;
}

int v3d_perfmon_read(v3d_dev *d, uint32_t id, uint64_t *values)
{
    struct drm_v3d_perfmon_get_values g = {.id = id, .values_ptr = (uint64_t)(uintptr_t)values};
    return xioctl(d->fd, DRM_IOCTL_V3D_PERFMON_GET_VALUES, &g);
}

void v3d_perfmon_free(v3d_dev *d, uint32_t id)
{
    struct drm_v3d_perfmon_destroy x = {.id = id};
    xioctl(d->fd, DRM_IOCTL_V3D_PERFMON_DESTROY, &x);
}
