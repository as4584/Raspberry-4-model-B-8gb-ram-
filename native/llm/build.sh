#!/bin/sh
# Build pigpt and the GPU tests on the Pi (needs llama.cpp's build for the tokenizer only).
set -e
cd "$(dirname "$0")"
LLAMA=${LLAMA:-$HOME/opt/llama.cpp-v1.0.0}
CFLAGS="-O3 -mcpu=cortex-a72 -Wall -Wextra -Wno-unused-parameter"
python3 kernels/gen.py kernels/kernels_gen.h
gcc $CFLAGS -fopenmp -o pigpt main.c server.c qwen.c cpu_gemm.c q4.c gguf.c v3d.c -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    -L"$LLAMA/build/bin" -lllama -Wl,-rpath,"$LLAMA/build/bin" -lm
gcc $CFLAGS -fopenmp -o pigpt-gemma main_gemma.c server.c gemma.c cpu_gemm.c q4.c gguf.c v3d.c -I"$LLAMA/include" \
    -I"$LLAMA/ggml/include" -L"$LLAMA/build/bin" -lllama -Wl,-rpath,"$LLAMA/build/bin" -lm
gcc $CFLAGS -o test_gemv tests/test_gemv.c q4.c v3d.c -lm
echo built
