/* gguf.h - minimal read-only GGUF (v3) reader: metadata lookup and mmap'd tensor data. */
#ifndef GGUF_H
#define GGUF_H

#include <stddef.h>
#include <stdint.h>

enum { GGUF_T_F32 = 0, GGUF_T_F16 = 1, GGUF_T_Q4_0 = 2, GGUF_T_Q8_0 = 8, GGUF_T_Q6_K = 14 };

typedef struct {
    const char *name; /* points into the mapping, NUL-terminated copy owned by gguf_file */
    uint32_t type;
    uint32_t ndim;
    uint64_t dims[4]; /* dims[0] = row length (innermost), dims[1] = rows */
    const uint8_t *data;
    uint64_t bytes;
} gguf_tensor;

typedef struct {
    int fd;
    const uint8_t *map;
    size_t size;
    uint32_t n_tensors;
    gguf_tensor *tensors;
    /* metadata: kept as (key, type, pointer to value in the mapping) */
    uint32_t n_kv;
    const char **kv_key;
    uint32_t *kv_type;
    const uint8_t **kv_val;
    char *strings; /* NUL-terminated copies of keys and tensor names */
} gguf_file;

int gguf_open(gguf_file *g, const char *path);
void gguf_close(gguf_file *g);
const gguf_tensor *gguf_find(const gguf_file *g, const char *name);
/* typed metadata getters: return 0 on success */
int gguf_get_u32(const gguf_file *g, const char *key, uint32_t *out);
int gguf_get_f32(const gguf_file *g, const char *key, float *out);

#endif
