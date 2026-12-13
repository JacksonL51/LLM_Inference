# Roadmap: INT4 LLM Inference Kernels (Triton, NVIDIA + AMD)

A pip-installable library that runs small LLMs with 4-bit weights, built around a custom fused **W4A16** matrix-multiply kernel written in Triton (W4A16 = weights stored as 4-bit integers, activations kept in FP16). It is benchmarked honestly against PyTorch FP16, existing INT4 kernels, llama.cpp and vLLM, and runs on both NVIDIA (CUDA) and AMD (ROCm) GPUs.

An optional embedded track takes the same quantized-matmul idea down to an ESP32.

**Target roles:** AMD AI Systems Engineer (kernels, quantization, inference), Qualcomm inference efficiency roles, embedded or edge ML roles.

**Time estimate:** about 12 weeks part-time (8–10 h/week). Each phase ends with something you can show.

---

## 0. Hardware and setup

| Need | Option |
|---|---|
| NVIDIA GPU (main development) | Your own card, or a free Colab / Kaggle T4. Any GPU from the T4 generation onward runs Triton. |
| AMD GPU (Phase 6) | Cloud time on an AMD Instinct GPU (MI300-class), or a recent Radeon card that ROCm supports. You only need a few hours. |
| ESP32 (optional Track E) | ESP32-S3 is best because it has vector instructions that ESP-NN uses. A plain ESP32 still works for a C baseline. |

**Software:** Python 3.11+, PyTorch, Triton, Hugging Face `transformers`, `pytest`, `matplotlib`, Docker. ESP-IDF for the ESP32.

**Model:** `Qwen2.5-0.5B` or `Llama-3.2-1B` while developing, and a 1.5B–3B model for the final numbers.

---

## Repository layout

```
int4kit/
├── int4kit/
│   ├── quant/          # quantize, pack, unpack (reference implementations)
│   ├── kernels/        # Triton kernels + autotune configs
│   ├── nn/             # QuantLinear module, model patching
│   ├── runtime/        # generation loop, static KV cache
│   └── serve/          # FastAPI server that accepts OpenAI-style requests
├── bench/              # kernel benchmarks, end-to-end benchmarks, plots
├── tests/              # correctness tests (runnable on CPU)
├── esp32/              # optional embedded track (ESP-IDF project)
├── docs/               # write-up, roofline charts, results tables
├── Dockerfile
└── pyproject.toml
```

---

## Phase 1 — Baselines and test setup (week 1)

**Goal:** Be able to measure anything before you optimize anything.

- [ ] Pull the real Linear-layer shapes from the dev model (`q/k/v/o_proj`, `gate/up/down_proj`).
- [ ] Write a benchmark script: warm-up runs, CUDA events for timing, median of N runs, batch sizes `M ∈ {1, 2, 4, 8, 16, 64, 256}`.
- [ ] Baseline A: PyTorch FP16 `torch.matmul` (cuBLAS / hipBLAS).
- [ ] Baseline B: unpack the INT4 weights to FP16 first, then matmul.
- [ ] Write a script that saves results to CSV and turns them into charts.

**Done when:** One command produces a latency table and chart for both baselines.

---

## Phase 2 — Quantizer and packing format (week 2)

**Goal:** A correct, documented INT4 weight format.

- [ ] Group-wise asymmetric INT4 with group size 128: FP16 `scale` and `zero` per group.
- [ ] Pack 2 values per byte (or 8 per `int32`). Document the bit order.
- [ ] Reference `dequantize()` written in plain PyTorch. This is the "ground truth" for the kernel.
- [ ] Round-to-nearest quantization first. Optionally, add a loader for existing AWQ or GPTQ checkpoints rather than writing those methods yourself.
- [ ] Tests: pack/unpack round-trip, quantization error within expected bounds.

**Done when:** `quantize(model)` → save → load → `dequantize` reproduces the original weights within the expected INT4 error.

---

## Phase 3 — Triton kernel v1: fused dequant + GEMM (weeks 3–4)

**Goal:** A correct kernel that unpacks the weights inside the matrix multiply.

- [ ] Tiled GEMM in Triton: load packed INT4 tiles → unpack in registers → apply scale and zero → `tl.dot` with FP16 activations → FP32 accumulation.
- [ ] `@triton.autotune` over `BLOCK_M/N/K`, `num_warps` and `num_stages`.
- [ ] Correctness tests against the Phase 2 reference over many shapes, including odd sizes and K not divisible by the block size.
- [ ] CPU CI using `TRITON_INTERPRET=1`, so tests run without a GPU.

**Done when:** All tests pass and the kernel beats Baseline B at every batch size.

---

## Phase 4 — Kernel v2: speed up decode (weeks 5–6)

**Goal:** Win where INT4 should win, at batch sizes 1–16, when the model generates one token at a time.

- [ ] Split-K (or a dedicated matrix-vector path) so `M = 1` still uses the whole GPU.
- [ ] Vectorized, coalesced loads of the packed weights. Try a weight layout pre-arranged for the kernel.
- [ ] Load the scales and zeros once per group, not once per element.
- [ ] **Roofline analysis:** compute bytes moved, achieved bandwidth vs. the GPU's peak, and arithmetic intensity, and plot them.
- [ ] Compare against existing INT4 kernels (torchao and/or Marlin, bitsandbytes) as well as FP16.

**Done when:** At `M = 1`, the kernel is clearly faster than FP16 cuBLAS and reaches a stated share of peak memory bandwidth (aim for ≥ 60–70%).

---

## Phase 5 — Run a real model (weeks 7–8)

**Goal:** Kernel speedups turn into end-to-end tokens per second.

- [ ] A `QuantLinear` module, plus `patch_model(model)` to swap out every `nn.Linear`.
- [ ] A minimal generation loop: prefill + decode, static KV cache, `torch.compile`, greedy and top-p sampling.
- [ ] **Quality check:** WikiText-2 perplexity, FP16 vs. INT4. Check this before reporting any speedup.
- [ ] End-to-end metrics: time to first token, decode tokens/s, peak memory.
- [ ] Head-to-head against **llama.cpp** (Q4 GGUF) and **vLLM** (AWQ) on the same model and GPU.

**Done when:** A table shows tokens/s, memory and perplexity for FP16, your INT4, llama.cpp and vLLM.

---

## Phase 6 — AMD / ROCm port (week 9)

**Goal:** The same code runs on AMD, and you can explain the differences. This is the phase that matters most for AMD.

- [ ] Run the test suite and benchmarks on ROCm (Instinct GPU in the cloud, or a supported Radeon card).
- [ ] Adjust the autotune configs for AMD (wavefront size of 64, different shared-memory and register budgets).
- [ ] Compare against hipBLAS FP16 on the same hardware.
- [ ] Write up the NVIDIA vs. AMD results: what changed, why, and what you tuned.

**Done when:** Benchmark charts exist for both vendors, with a short explanation of the differences.

---

## Phase 7 — Make it a usable tool (weeks 10–11)

**Goal:** Someone else can install it and use it in five minutes.

- [ ] `pip install int4kit` (or install from git), with commands:
  - `int4kit quantize <hf-model> --out ./model-int4`
  - `int4kit bench ./model-int4`
  - `int4kit serve ./model-int4 --port 8000` (FastAPI, `/v1/chat/completions`, streaming)
- [ ] Dockerfiles for CUDA and ROCm.
- [ ] GitHub Actions: lint, CPU interpreter tests, packaging check.
- [ ] README with a quickstart, a results table, charts and known limits.

**Done when:** A fresh machine goes from `docker run` to a chat response with no manual steps.

---

## Phase 8 — Write-up (week 12)

- [ ] `docs/writeup.md` (and a blog post): the problem, the packing format, kernel design, roofline, results on both vendors, what didn't work.
- [ ] A short demo video or GIF of the server streaming tokens.
- [ ] Resume bullets with real numbers (template below).

---

## Track E (optional) — The same idea on an ESP32 (fits in weeks 6–10)

This doesn't run an LLM. It runs the *same quantized-matmul idea* on a microcontroller, which ties the project to embedded roles (Qualcomm, Senstar).

- [ ] ESP-IDF project: INT8 and INT4-packed matrix-vector multiply in C, with group-wise scales, using the same format as Phase 2.
- [ ] Benchmark: naive C vs. a version with an optimized inner loop vs. **ESP-NN / ESP-DSP** (vector instructions on the ESP32-S3).
- [ ] Measure cycles (`esp_cpu_get_cycle_count`), memory (SRAM vs. PSRAM) and, if you have a USB power meter, energy per operation.
- [ ] Stretch: a tiny model (keyword spotting or a small MLP on sensor data) running with your INT4 weights. Compare accuracy and latency against INT8 in TFLite Micro.
- [ ] A section in the write-up: "Same kernel idea, from MI300 to a $10 microcontroller."

**Done when:** The ESP32 benchmark table and a working on-device demo are in `esp32/README.md`.

---

## Stretch goals (choose any)

- FP8 (E4M3) weight and activation path.
- A fused attention kernel for decode (flash-decoding style) using the KV cache.
- INT4 KV cache.
- Write the kernel as a vLLM quantization plugin.
- A Hugging Face Space or a short Colab notebook demo.

---

## Metrics to report

| Level | Metric |
|---|---|
| Kernel | Latency vs. M, achieved GB/s, % of peak bandwidth, TFLOPS at large M |
| Model | Time to first token, decode tokens/s, peak VRAM, WikiText-2 perplexity |
| Comparison | vs. FP16 cuBLAS/hipBLAS, torchao/Marlin, llama.cpp Q4, vLLM AWQ |
| Embedded | Cycles per matrix-vector multiply, SRAM use, energy per inference |

---

## Resume bullet templates (fill in the real numbers)

- Built a fused INT4 dequant-GEMM kernel in Triton reaching **X% of peak memory bandwidth**, **Y× faster** than FP16 cuBLAS at batch 1 on [GPU].
- Ported and tuned the kernel for AMD ROCm on [MI300 / Radeon], reaching **Z tokens/s** on [model] vs. **W** with hipBLAS FP16.
- Shipped `int4kit`, a pip-installable quantize/benchmark/serve toolkit with an OpenAI-compatible API, Docker images and CI. Perplexity within **ΔP** of FP16.
- Took the same INT4 format to an ESP32-S3: **N×** speedup over naive C using vector instructions, running a [task] model in **K KB** of SRAM.

---

## Learning resources (search by name)

- Triton official tutorials: *Matrix Multiplication*, *Fused Attention*
- Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance* (the ideas carry over to Triton)
- *Marlin* (IST-DASLab) and *AWQ* / *GPTQ* papers, for INT4 kernel and quantization design
- PyTorch *gpt-fast* and *torchao*, for minimal fast LLM inference in PyTorch
- AMD ROCm docs: Triton kernel tuning guide for Instinct GPUs
- Espressif *ESP-NN* and *ESP-DSP*, for ESP32-S3 vector-instruction kernels
