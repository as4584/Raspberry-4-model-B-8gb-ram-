# pigpt: Qwen2.5-0.5B on the Raspberry Pi 4 GPU

`pigpt` is an inference engine built for one model on one machine: the receptionist's Qwen2.5-0.5B fine-tune (`qwen25-05b-receptionist-diverse-s1-Q4_0.gguf`) on the Raspberry Pi 4 (8 GB). It follows the squid5090 approach of hard-coding the target instead of supporting everything, and it optimizes time to first token (TTFT) and per-token latency, not throughput. The matrix-vector products of decoding run on the VideoCore VI GPU (V3D 4.2, 8 QPUs) through hand-written QPU kernels and raw DRM `v3d` ioctls. Prompt processing, attention and the elementwise ops run on the four Cortex-A72 cores.

Status: lab only, on branch `feat/pi-gpu-llm`. It is **not deployed**, and the receptionist service does not use it. Production currently runs no LLM (`receptionist/brain.py`).

A second binary, **`pigpt-gemma`**, runs Gemma 4 E2B on the same GPU path. Gemma 4 E2B won the model bake-off (`docs/models/bakeoff_2026-11-29.md`, branch `feat/model-bakeoff`). See [Gemma 4 E2B](#gemma-4-e2b-pigpt-gemma) below.

## Gemma 4 E2B (pigpt-gemma)

`pigpt-gemma` (`main_gemma.c`, `gemma.c`) runs Google's quantization-aware Q4_0 GGUF of Gemma 4 E2B (`google/gemma-4-E2B-it-qat-q4_0-gguf`). It shares the GPU kernels, the packing, the CPU GEMM and the server with the Qwen engine. The forward pass follows llama.cpp's `src/models/gemma4.cpp`.

### Results

Measured on the Pi, 2026-11-30, with the same six receptionist turns as the bake-off. The system prompt is cached and each turn generates up to 48 tokens at about 780 tokens of context. Raw output is in `docs/evidence/s6-pigpt-gemma-pi4.txt`.

| | TTFT (median) | decode |
|---|---|---|
| llama.cpp (CPU, 4 threads) | 1.87 s | 2.12 tok/s |
| llama.cpp + Gemma's MTP draft head | 1.79 s | 2.50 tok/s |
| **pigpt-gemma** | **1.44 s** | **3.71 tok/s** |

That is 1.75× faster decode and a 23% shorter wait for the first token than plain llama.cpp.

The replies agree with llama.cpp's. The next-token distributions match within 0.006:
- "Paris" 0.856 vs 0.848;
- after the full 756-token receptionist prompt, past the 512-token sliding window, "A" 0.696 vs 0.690.

GPU decode steps match the float reference 6 out of 6 times.

A decode step at about 790 tokens of context takes 259 ms:

| Part | Time | Share of the GPU ceiling |
|---|---|---|
| GPU total | 221 ms | |
| — gate\|up | 102 ms | 76% of the 7.64 GB/s ceiling |
| — down | 52 ms | |
| — lm_head | 24 ms | 162k Latin-script rows |
| Attention on 4 cores | 16 ms | |
| PLE projection on the CPU | 7.5 ms | |
| Readback and x streams | ~8.5 ms | |

### What differs from the Qwen engine

- **Per-layer embeddings (PLE).**
  - Each token looks up a 35×256 Q6_K row.
  - An F16 1536→8960 projection runs on the CPU, batched over prompt tokens so the 27.5 MB matrix is read once per chunk.
  - Each layer gates with `inp_gate` (GPU), multiplies by its slice, projects back with `proj` (GPU), applies RMSNorm and adds the residual.
- **Attention.**
  - 8 query heads share 1 KV head.
  - Head dim is 256 on the 28 sliding-window layers (window 512) and 512 on the 7 full layers.
  - Q and K are RMS-normed and V is unit-normed. Scale is 1. RoPE is NEOX, with base 1e4 on sliding layers and 1e6 plus the stored `rope_freqs` factors on full layers.
  - Layers 15–34 reuse the KV cache of layer 13 (sliding) or 14 (full).
  - Decode splits the positions over 4 cores and merges the parts flash-style: 52 → 16.6 ms per token at about 790 positions.
- **FFN.** GELU(tanh) gating. Layers 15–34 are double width (12,288).
- **Head.** The tied Q6_K embedding with final soft-capping (30). A 162k-row Latin-script subset is requantized to Q4 for the GPU, and the top 16 are re-scored exactly.
- **OpenMP.** Workers spin 2,000 times before sleeping. An immediate sleep slowed the o_proj GEMV that follows the attention from 18 to 31 ms per token. libgomp reads its settings when it loads, before `main`, so `main_gemma` re-execs itself with them set. The Qwen binary's `setenv("OMP_WAIT_POLICY", …)` in `main` therefore has no effect; that is left as is, so its published numbers keep the conditions they were measured under.

### Run

```sh
./build.sh
G=~/models/llm/bakeoff/gemma-4-E2B_q4_0-it.gguf
./pigpt-gemma -m $G -p "The capital of France is" --top 5 [--ref]   # exact next-token distribution
./pigpt-gemma -m $G -p "Hi, thanks for calling." --check 6           # GPU decode vs float reference
./pigpt-gemma -m $G -p "$SYSTEM_PART" --turn "$TURN" -n 48           # turn TTFT and decode after a cached prompt
./pigpt-gemma -m $G --serve --port 8189 --ctx 4096                  # llama.cpp-compatible /completion
PG_DOWN=8,8 PG_GU=1,8 ./pigpt-gemma ...                             # GEMV split experiments ("slices,rpl")
```

### Next, by expected gain

1. **Early prefill while the caller talks.** Prefill runs at about 12 tok/s on the CPU, so a 15-token turn costs about 1.3 s once the caller stops. Prefilling during speech leaves only the template tail.
2. **MTP speculative decoding on the GPU.** It needs a GEMV kernel that applies one weight read to 2–4 token vectors.
3. **The PLE projection on the GPU** saves about 6 ms per token. Its fidelity is untested.

## Results

All numbers were measured on the Pi on 2026-11-28 with the same GGUF and greedy decoding, under the call guard (`nice 19`). `vcgencmd get_throttled` read `0x0` (no under-voltage since boot, ARM at 1.8 GHz). Raw output is in `docs/evidence/s6-pigpt-bench-pi4.txt`.

### Receptionist benchmark

Source: `lab/llm/engine_bench.py`. The FACTS system prompt is cached, followed by 8 off-script caller questions, with streaming. llama.cpp is `llama-server` b1b770d with 4 threads.

| | TTFT p50 (max) | decode p50 | total p50 (max) |
|---|---|---|---|
| llama.cpp (CPU) | 548 ms (742) | 8.9 tok/s | 1.84 s (3.95) |
| **pigpt (GPU + CPU)** | **242 ms (353)** | **15.7 tok/s** | **0.87 s (3.04)** |

TTFT here is the time from request to first token: prefill of the 12–19 new tokens on top of the cached system prompt, plus the first lm_head. The bench's decode figure is conservative, because it counts the end-of-sequence step's time but not that token. The engine's own steady-state decode rate is 18.3 tok/s (54.6 ms/token) at short context and ~17.5 tok/s at position ~200.

### Prompt processing (CLI)

Measured on a 68-token prompt:
- prefill: 1040–1065 ms (64–65 tok/s);
- prefill of a 14-token turn: 215 ms.

### Per decode token at position ~208 (server log)

- GPU: 50.6 ms;
- x-stream build: 0.85 ms;
- readback: 1.33 ms;
- attention: 2.9 ms;
- other: ~1.5 ms.

### How this session got here

| | before | after |
|---|---|---|
| TTFT p50 | 310 ms | 242 ms |
| CPU GEMM, 4 cores | 21 GMAC/s | 25–31 GMAC/s |
| decode attention | 90 ns per head-position | 38 ns per head-position |
| readback | 2.5 ms/token | 1.3 ms/token |
| x-stream build | 1.5 ms/token | 0.85 ms/token |

### Fidelity

pigpt computes the same model as llama.cpp at Q4_0. The test uses llama.cpp's greedy answers from the near-lossless **Q8_0** file of the same fine-tune and replays them teacher-forced through both Q4_0 engines (`engine_bench.py fidelity`). On every token it asks whether that is the engine's own top-1 pick:

| | top-1 agreement with Q8_0 greedy (197 tokens) |
|---|---|
| llama.cpp Q4_0 | 80.7 % |
| pigpt Q4_0 | 80.7 % |

The next-token distributions also match. After the receptionist prompt, llama.cpp gives "Yes" 0.893 and pigpt gives 0.890. After "Yes, we", llama.cpp gives " build" 0.467 and pigpt gives 0.441 (`pigpt --top`). The ~19 % disagreement with Q8_0 comes from Q4_0 itself: this 0.5B model is sensitive to 4-bit weights.

`llama-server` reads sampling defaults from the GGUF metadata. This file sets `general.sampling.penalty_repeat 1.1`, so llama-server's "temperature 0" is greedy *after* a repetition penalty. That penalty is why its answers differed from pigpt's plain greedy ones. The bench now turns penalties off for both engines (`PURE=1`, the default). pigpt itself implements greedy decoding only; see Limits.

## How it works

### Decode (one token)

**GPU GEMVs.** q|k|v, o, gate|up and down for each of the 24 layers, plus the lm_head, run as 97 GPU dispatches per token.

The weights are Q4_0, repacked losslessly at load into a per-lane layout. Activations are quantized to int8 per 32-element block, exactly as llama.cpp's Q8_0, so the integer dot products are bit-identical.

The kernels (`kernels/gen.py`, assembled by the vendored MIT `third_party/qpu_asm`) work like this:
- Each 32-bit word multiplies two rows' nibbles by one int8 with `smul24` (SWAR), using a per-block bias correction.
- The x vector arrives through the uniform stream in the exact consumption order, with the TMU config words interleaved.
- Each x block is rewound and reused for two 64-row groups, because uniform-cache misses were the main stall.
- One 16-lane thread runs per QPU, and each matrix can be K-sliced.

`tests/test_gemv` checks every shape against a CPU reference.

**CPU between dispatches.**
- **Bias and RoPE:** applied on the CPU (NEOX, base 1e6).
- **Attention:** a fp16 KV cache. K is stored per (layer, KV head) in 4-position blocks `[t/4][64][4]` and V as `[t][64]`. The 7 query heads that share a KV head are computed together from registers.
- **Elementwise:** residual adds, RMSNorm and SwiGLU, in NEON.

Decode attention stays on one core: waking a second core slowed the following GPU dispatches by more than it saved, even at ~1200 positions.

**lm_head.** A Q4 copy of the tied Q8_0 embedding runs on the GPU over the 99,310 Latin-script tokens (English and Spanish). The top 16 candidates are then rescored exactly against the Q8_0 rows from the float hidden state.

### Prefill (prompt tokens)

Prefill runs on the CPU as a batched NEON GEMM (`cpu_gemm.c`):
- Q4_0 × Q8_0 tiles of 4 rows × 8 tokens, two tokens per step (SMLAL/SMLAL2).
- OpenMP over row groups with dynamic chunks of 8, so a thread preempted by TTS or ASR doesn't stall the region.
- For wide matrices, activations are repacked block-major.

This runs at 25–31 GMAC/s on 4 cores, close to the A72's int8 limit. The GPU sits idle during prefill. A throwaway GPU job at the start of the last layer warms it, so the lm_head that ends the prompt doesn't pay the ~2 ms cold-start penalty.

### Server

`pigpt --serve` speaks a llama.cpp-compatible subset of the API:
- `POST /completion` with `prompt`, `n_predict`, `stop` and `stream` (SSE, one chunk per token), plus `GET /health`;
- a prompt cache that keeps the longest common token prefix, so earlier turns of a call cost nothing.

The server binds 127.0.0.1:8189 by default.

## Hardware findings

Each of these was measured on this Pi with the probes in `tests/`:

- **GPU memory reads:**
  - V3D streaming-read ceiling: **6.33 GB/s** with a sleeping wait (`probe_sum`), and **7.64 GB/s** when a CPU core spin-waits as pigpt does (`probe_mix`, 2026-11-30).
  - The DRAM limit is shared. The CPU alone streams 3.6–4.0 GB/s, and CPU and GPU together reach only 7.0–7.2 GB/s (GPU 5.3 + CPU 1.7), less than the GPU alone (`probe_mix`). Weight reads therefore belong on the GPU; running CPU reads alongside them takes bandwidth from it.
  - GEMV share of that ceiling: lm_head 95 %, gate_up 86 %, down 77 %, q|k|v and o ~45–50 %.
  - The small matrices are dominated by per-dispatch cost and by row groups that don't divide evenly over 8 QPUs.
- **Dispatch cost:**
  - A CSD job round trip is **45–50 µs**: submit 7–9.5 µs, then driver scheduling, IRQ and cache clean (`probe_rtt`).
  - Listing one BO instead of 9 saves ~5 µs.
  - At 97 dispatches per token this is the largest fixed cost left.
- **CPU access to GPU buffers:**
  - Reads from write-combined BO mappings are latency-bound: 0.68 GB/s with `memcpy`, **1.38 GB/s** with eight 64-byte loads in flight (`probe_wcread`).
  - Sequential writes reach ~3 GB/s with any store width, but scattered small stores are slower.
- **TMU and uniforms:**
  - The TMU output FIFO holds 8 words per thread; overflow corrupts silently.
  - A program needs one `thrsw` before its first TMU read.
  - A `tmuau` write replaces leftover config bytes.
  - A small immediate can't share an instruction with `ldunif`.
  - The instruction cache is ~4 KB.
- **GPU safety:** a job whose x stream holds zero config words hangs the GPU until the driver resets it (~1 s). Every x slot is therefore initialised to a valid stream at load.
- **CPU idle effects:**
  - GPU bandwidth needs a busy CPU core, so the engine busy-polls.
  - After ≥ 100 ms idle the first GPU job runs ~2 ms slow.
  - An OpenMP parallel region costs ~50 µs with passive waiting, so tiny per-token steps run serially below 32 tokens.

## Build, run, test

The build runs on the Pi. It needs gcc, Python ≥ 3.11 (no packages), and a llama.cpp build for the tokenizer only (`LLAMA=~/opt/llama.cpp-v1.0.0` by default).

```sh
./build.sh                                                  # pigpt + test_gemv
M=~/models/llm/ft/qwen25-05b-receptionist-diverse-s1-Q4_0.gguf
./pigpt -m $M --chat -p "Hi, how much does a website cost?" -n 48   # generate (greedy), timing to stderr
./pigpt -m $M -p "Hello, thanks for calling" --check 3      # GPU vs float reference, token by token
./pigpt -m $M -q -p "$PROMPT" --top 5 [--ref]               # exact next-token distribution
./pigpt -m $M -q -p "$PROMPT" --force "$ANSWER<|im_end|>"   # teacher-forced agreement
./pigpt -m $M --serve [--port 8189] [--ctx 2048]            # server
./test_gemv x                                               # GEMV correctness (ALL OK expected)
```

Benchmarks and probes are built ad hoc (see each file's header): `tests/bench_gemm.c` (`s` sweeps token counts), `bench_attn.c`, `bench_swiglu.c`, and the `probe_*.c` files.

On the live Pi, run lab jobs only through the call guard. `lab/llm/guard.sh` (installed as `/var/tmp/llm/guard.sh`) refuses to start during a call, kills the job if a call starts, and runs it niced:

```sh
/var/tmp/llm/guard.sh python3 lab/llm/engine_bench.py pigpt|llama $M      # speed
/var/tmp/llm/guard.sh python3 lab/llm/engine_bench.py fidelity $M $M8      # Q8_0 = $M8; saves its answers to $REFS
/var/tmp/llm/guard.sh python3 lab/llm/engine_bench.py forced docs/evidence/s6-pigpt-refs-q8-pure.json $M
                                                                           # pigpt on the committed Q8_0 answers
/var/tmp/llm/guard.sh python3 lab/llm/dist_llama.py $M                     # next-token distributions,
/var/tmp/llm/guard.sh python3 lab/llm/dist_pigpt.py $M ./pigpt             #   llama.cpp vs pigpt
```

Other tools:
- `lab/llm/bos_check.py` checks that both engines see the same tokens (BOS handling).
- `tools/make_corpus.py` collects the receptionist's own phrases for `pigpt --vocab-report`, which shows whether every token they use is inside the Latin-script lm_head.
- `tests/probe_omp.c` measures the cost of an OpenMP parallel region.

Watch `journalctl -k | grep "Resetting GPU"` around GPU experiments. Every engine and benchmark run after the fix in `1d204a5` logged 0 resets.

## Limits

- **Greedy only.** `temperature`, `top_k`, `top_p` and the penalties are accepted but ignored. llama-server applies this GGUF's defaults (repeat penalty 1.1, temperature 0.7, top-k 20, top-p 0.8) unless a request overrides them. If the receptionist's LLM fallback is ever tuned against llama-server with sampling, the sampler must be matched first.
- **This model only.** Every layer matrix must be Q4_0 with head dim 64 and at most 8 query heads per KV head. The embedding must be Q8_0 for the exact rescoring. Context is 16–8192 tokens (default 2048), and one request runs at a time.
- **Latin-script vocabulary.** The GPU lm_head scores Latin-script tokens only, which covers English and Spanish. `--full-vocab` scores all 151,936 tokens at ~4.3 ms/token extra (lm_head 12.6 ms vs 8.3 ms in `test_gemv`).
- **Exclusive GPU.** The engine assumes it owns the GPU (`/dev/dri/renderD128`); the Pi is headless.

## Next steps, by expected gain

1. **Prefill while the caller is still talking.** Send partial transcripts as `n_predict: 0` requests so the prompt cache already holds most of the turn. This is a receptionist-side change and would cut perceived TTFT to roughly the template tail plus the first token (~100–150 ms).
2. **Fuse GPU work across matrices.** Do the residual, norm, quantization and SwiGLU on the GPU and chain matrices within one job, so dispatches drop from 97 to ~25 per token. Expected gain is ~3–5 ms/token, but this is high-risk: it needs in-job cross-QPU barriers and TMU/uniform coherency.
3. **Small CPU-side wins**, about 1–2 ms/token together: top-k on the GPU for the lm_head, fp16 outputs, readback fused with SwiGLU, and a spinning attention helper for long calls.
4. **Sampler parity** (repeat penalty, temperature) if the integration needs it.

Integrating pigpt into the receptionist, enabling it, and any deploy each need the owner's explicit go-ahead.
