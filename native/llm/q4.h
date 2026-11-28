/* q4.h - host side of the Q4 GPU GEMV: weight packing, activation quantization, reference.
 *
 * Weights: int4 w = u - 8 (u in 0..15) with one scale per row per 32 inputs (same numbers as
 * llama.cpp Q4_0). Activations: int8 per 32-block with an f32 scale (same as llama.cpp Q8_0).
 * Two kernels: k_gemv_q4 (2 rows per lane, 32-row items) and k_gemv_q4x4 (4 rows per lane,
 * 64-row items, half the uniform reads per byte); see kernels/gen.py for the stream layouts.
 */
#ifndef Q4_H
#define Q4_H

#include <stdint.h>

typedef struct {
    uint32_t rows, cols, slices;  /* R, K, S */
    uint32_t rpl;                 /* rows per lane: 2, 4 or 8 (selects the kernel) */
    uint32_t items;               /* (R/(16*rpl)) * S */
    uint32_t blocks_per_slice;    /* K/32/S */
    uint32_t item_w_bytes, item_s_bytes;
    uint32_t w_bytes, s_bytes;    /* stream sizes incl. read-ahead padding */
} q4_shape;

/* Fills `sh`; returns 0, or -1 when R%(16*rpl), K%(128*S) or S (1,2,4,8) do not fit. */
int q4_shape_init(q4_shape *sh, uint32_t rows, uint32_t cols, uint32_t slices, uint32_t rpl);

uint16_t q4_f32_to_f16(float f);
float q4_f16_to_f32(uint16_t h);

/* u: rows*cols nibble values 0..15 (one per byte), d: rows*(cols/32) scales (rounded to f16).
 * Writes the weight stream to w (sh->w_bytes) and the scale stream to s (sh->s_bytes). */
void q4_pack(const q4_shape *sh, const uint8_t *u, const float *d, void *w, void *s);

/* Uniform stream for one input vector, one sub-stream per K slice: the first TMU config word,
 * then per 4-block group the x values (int32), dx (f32), C' (u32) and config words in exactly
 * the order the kernel consumes them. xq/dx (optional) get the quantized values. */
void q4_quant_x(const q4_shape *sh, const float *x, uint32_t *stream, int8_t *xq, float *dx);
uint32_t q4_stream_words(const q4_shape *sh);

/* Reference with the kernels' arithmetic order: out[sl*R + r] per slice. */
void q4_ref(const q4_shape *sh, const uint8_t *u, const float *d, const int8_t *xq, const float *dx, float *out);

/* Dispatch header (Q4_UNIF_WORDS words); the kernel then jumps to the x stream at xs_gpu. */
void q4_uniforms(const q4_shape *sh, uint32_t *u, uint32_t w_gpu, uint32_t s_gpu, uint32_t xs_gpu, uint32_t out_gpu);
#define Q4_UNIF_WORDS 15u

/* The QPU program for this shape's layout. */
const uint64_t *q4_kernel(const q4_shape *sh, uint32_t *bytes);

#endif
