/* cpu_gemm.h - batched Q4_0 x Q8 matrix multiply on the Cortex-A72 (NEON + OpenMP), for prefill.
 *
 * Y[t][r] = sum_g dW[r,g] * dX[t,g] * sum_j w[r,g,j] * x[t,g,j]   (w int4 -8..7, x int8)
 * Same block math as llama.cpp's Q4_0 x Q8_0 and as the GPU kernels. Each 4-row group of weights
 * is unpacked once per 8 tokens and reused (llama.cpp on ARMv8.0 unpacks per token).
 */
#ifndef CPU_GEMM_H
#define CPU_GEMM_H

#include <stdint.h>

typedef struct {
    float d;
    int8_t q[32];
} q8blk; /* 36 B */

/* Quantize T rows of K floats (K % 32 == 0) into out[t*(K/32) + g]. */
void q8_quant_rows(const float *x, uint32_t T, uint32_t K, q8blk *out);

/* Rows [0, R) of a row-major Q4_0 matrix (R % 4 == 0; rows given by up to 3 stacked parts,
 * each part's rows contiguous, 18-byte blocks). Writes Y[t*ldy + r] for t < T. Multithreaded. */
typedef struct {
    const uint8_t *part[3];
    uint32_t rows[3];
    uint32_t n;
} q40_rows;

void gemm_q40_q8(const q40_rows *W, uint32_t R, uint32_t K, const q8blk *X, uint32_t T, float *Y, uint32_t ldy);

#endif
