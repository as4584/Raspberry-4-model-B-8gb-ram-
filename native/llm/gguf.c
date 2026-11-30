/* gguf.c - see gguf.h. Format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md */
#include "gguf.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64 };

typedef struct {
    const uint8_t *p, *end;
    int bad;
} rd;

static uint64_t take(rd *r, size_t n)
{
    if ((size_t)(r->end - r->p) < n) {
        r->bad = 1;
        r->p = r->end;
        return 0;
    }
    uint64_t v = 0;
    memcpy(&v, r->p, n);
    r->p += n;
    return v;
}

static size_t scalar_size(uint32_t t)
{
    switch (t) {
    case V_U8: case V_I8: case V_BOOL: return 1;
    case V_U16: case V_I16: return 2;
    case V_U32: case V_I32: case V_F32: return 4;
    case V_U64: case V_I64: case V_F64: return 8;
    default: return 0;
    }
}

static void skip_value(rd *r, uint32_t t)
{
    if (t == V_STR) {
        uint64_t n = take(r, 8);
        if ((uint64_t)(r->end - r->p) < n)
            r->bad = 1, r->p = r->end;
        else
            r->p += n;
    } else if (t == V_ARR) {
        uint32_t at = (uint32_t)take(r, 4);
        uint64_t n = take(r, 8);
        for (uint64_t i = 0; i < n && !r->bad; i++)
            skip_value(r, at);
    } else {
        size_t s = scalar_size(t);
        if (!s)
            r->bad = 1;
        else
            take(r, s);
    }
}

/* tensor data sizes for the types we use */
static uint64_t tensor_bytes(uint32_t type, uint64_t elems)
{
    switch (type) {
    case GGUF_T_F32: return elems * 4;
    case GGUF_T_F16: return elems * 2;
    case GGUF_T_Q4_0: return elems / 32 * 18;
    case GGUF_T_Q8_0: return elems / 32 * 34;
    case GGUF_T_Q6_K: return elems / 256 * 210;
    default: return 0;
    }
}

int gguf_open(gguf_file *g, const char *path)
{
    memset(g, 0, sizeof *g);
    g->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (g->fd < 0)
        return -1;
    struct stat st;
    if (fstat(g->fd, &st) || st.st_size < 32)
        goto fail;
    g->size = (size_t)st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_SHARED, g->fd, 0);
    if (g->map == MAP_FAILED) {
        g->map = NULL;
        goto fail;
    }
    rd r = {g->map, g->map + g->size, 0};
    if (take(&r, 4) != 0x46554747u /* "GGUF" */ || take(&r, 4) != 3)
        goto fail;
    uint64_t nt = take(&r, 8), nkv = take(&r, 8);
    if (nt > 100000 || nkv > 100000)
        goto fail;
    g->n_tensors = (uint32_t)nt;
    g->n_kv = (uint32_t)nkv;
    g->tensors = calloc(nt, sizeof *g->tensors);
    g->kv_key = calloc(nkv, sizeof *g->kv_key);
    g->kv_type = calloc(nkv, sizeof *g->kv_type);
    g->kv_val = calloc(nkv, sizeof *g->kv_val);
    g->strings = malloc(1u << 20);
    size_t sused = 0;
    if (!g->tensors || !g->kv_key || !g->kv_type || !g->kv_val || !g->strings)
        goto fail;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = take(&r, 8);
        if ((uint64_t)(r.end - r.p) < kl || sused + kl + 1 > (1u << 20))
            goto fail;
        memcpy(g->strings + sused, r.p, kl);
        g->strings[sused + kl] = 0;
        g->kv_key[i] = g->strings + sused;
        sused += kl + 1;
        r.p += kl;
        g->kv_type[i] = (uint32_t)take(&r, 4);
        g->kv_val[i] = r.p;
        skip_value(&r, g->kv_type[i]);
        if (r.bad)
            goto fail;
    }
    for (uint64_t i = 0; i < nt; i++) {
        gguf_tensor *t = &g->tensors[i];
        uint64_t nl = take(&r, 8);
        if ((uint64_t)(r.end - r.p) < nl || sused + nl + 1 > (1u << 20))
            goto fail;
        memcpy(g->strings + sused, r.p, nl);
        g->strings[sused + nl] = 0;
        t->name = g->strings + sused;
        sused += nl + 1;
        r.p += nl;
        t->ndim = (uint32_t)take(&r, 4);
        if (t->ndim < 1 || t->ndim > 4)
            goto fail;
        for (uint32_t d = 0; d < t->ndim; d++)
            t->dims[d] = take(&r, 8);
        for (uint32_t d = t->ndim; d < 4; d++)
            t->dims[d] = 1;
        t->type = (uint32_t)take(&r, 4);
        t->data = (const uint8_t *)(uintptr_t)take(&r, 8); /* offset for now */
        if (r.bad)
            goto fail;
    }
    uint32_t align = 32;
    gguf_get_u32(g, "general.alignment", &align);
    size_t data0 = (size_t)(r.p - g->map);
    data0 = (data0 + align - 1) / align * align;
    for (uint64_t i = 0; i < nt; i++) {
        gguf_tensor *t = &g->tensors[i];
        uint64_t elems = t->dims[0] * t->dims[1] * t->dims[2] * t->dims[3];
        uint64_t off = (uint64_t)(uintptr_t)t->data;
        t->bytes = tensor_bytes(t->type, elems);
        if (data0 + off + t->bytes > g->size)
            goto fail;
        t->data = g->map + data0 + off;
    }
    return 0;
fail:
    gguf_close(g);
    return -1;
}

void gguf_close(gguf_file *g)
{
    if (g->map)
        munmap((void *)g->map, g->size);
    if (g->fd > 0)
        close(g->fd);
    free(g->tensors);
    free(g->kv_key);
    free(g->kv_type);
    free(g->kv_val);
    free(g->strings);
    memset(g, 0, sizeof *g);
}

const gguf_tensor *gguf_find(const gguf_file *g, const char *name)
{
    for (uint32_t i = 0; i < g->n_tensors; i++)
        if (!strcmp(g->tensors[i].name, name))
            return &g->tensors[i];
    return NULL;
}

static int find_kv(const gguf_file *g, const char *key)
{
    for (uint32_t i = 0; i < g->n_kv; i++)
        if (!strcmp(g->kv_key[i], key))
            return (int)i;
    return -1;
}

int gguf_get_u32(const gguf_file *g, const char *key, uint32_t *out)
{
    int i = find_kv(g, key);
    if (i < 0)
        return -1;
    switch (g->kv_type[i]) {
    case V_U32: case V_I32: memcpy(out, g->kv_val[i], 4); return 0;
    case V_U64: case V_I64: { uint64_t v; memcpy(&v, g->kv_val[i], 8); *out = (uint32_t)v; return 0; }
    default: return -1;
    }
}

int gguf_get_f32(const gguf_file *g, const char *key, float *out)
{
    int i = find_kv(g, key);
    if (i < 0 || g->kv_type[i] != V_F32)
        return -1;
    memcpy(out, g->kv_val[i], 4);
    return 0;
}
