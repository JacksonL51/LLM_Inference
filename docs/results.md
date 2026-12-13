# Results

## Summary

Kernel rows use the largest Qwen2.5-0.5B layer (`gate_proj`, N=4864, K=896) at M=1 on a Tesla T4.

| Level | Metric | FP16 | int4kit | torchao/Marlin | llama.cpp Q4 | vLLM AWQ |
|---|---|---|---|---|---|---|
| Kernel | Latency @ M=1 | 55.0 µs | | | | |
| Kernel | % peak bandwidth | 49.6% | | | | |
| Model | TTFT | | | | | |
| Model | Decode tok/s | | | | | |
| Model | Peak VRAM | | | | | |
| Model | WikiText-2 PPL | | | | | |

---

## Phase 1: baselines (Tesla T4, Qwen2.5-0.5B)

**Setup.** Kaggle, one Tesla T4 (peak 320 GB/s), FP16 activations, random weights at
the model's real Linear shapes, INT4 group size 128. 25 warm-up calls, then 100 timed
calls with CUDA events; L2 flushed before each call; median reported. Code at commit
`5baba2e`. Reproduce with `python -m bench.bench_kernels --model Qwen2.5-0.5B`.

**Methods**

- **A: FP16.** `F.linear` with FP16 weights (cuBLAS).
- **B: unpack, eager.** Unpack INT4 to FP16 with plain PyTorch on every call, then `F.linear`.
- **B': unpack, compiled.** The same unpack fused into one kernel by `torch.compile`, then
  `F.linear`. This is the "unpack first" baseline the fused kernel has to beat.

### Latency (median, µs)

| Layer | N | K | M | A: FP16 | B: unpack | B': compiled | B / A | B' / A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q_proj / o_proj | 896 | 896 | 1 | 20.8 | 127.2 | 25.4 | 6.13 | 1.22 |
| | | | 16 | 15.1 | 90.7 | 18.8 | 6.02 | 1.25 |
| | | | 256 | 26.6 | 102.9 | 30.8 | 3.86 | 1.16 |
| k_proj / v_proj | 128 | 896 | 1 | 8.2 | 29.0 | 12.3 | 3.54 | 1.50 |
| | | | 16 | 10.2 | 31.4 | 14.3 | 3.07 | 1.39 |
| | | | 256 | 12.5 | 34.4 | 16.9 | 2.75 | 1.35 |
| gate_proj / up_proj | 4864 | 896 | 1 | 55.0 | 641.6 | 106.9 | 11.66 | 1.94 |
| | | | 16 | 54.4 | 641.3 | 106.4 | 11.78 | 1.95 |
| | | | 256 | 73.7 | 659.8 | 126.1 | 8.95 | 1.71 |
| down_proj | 896 | 4864 | 1 | 45.0 | 630.1 | 88.1 | 14.01 | 1.96 |
| | | | 16 | 55.4 | 639.5 | 102.4 | 11.54 | 1.85 |
| | | | 256 | 92.5 | 679.9 | 142.0 | 7.35 | 1.54 |

All batch sizes (1, 2, 4, 8, 16, 64, 256) are in the CSV the benchmark writes.

### Achieved bandwidth at M=1

Bytes are the minimum each format must move: weights (INT4 + FP16 scale and zero per
group, or FP16), plus activations in and out.

| Layer | A: FP16 | B: unpack | B': compiled |
|---|---:|---:|---:|
| q_proj / o_proj | 77.5 GB/s (24.2%) | 3.4 GB/s (1.1%) | 16.9 GB/s (5.3%) |
| k_proj / v_proj | 28.2 GB/s (8.8%) | 2.2 GB/s (0.7%) | 5.1 GB/s (1.6%) |
| gate_proj / up_proj | 158.6 GB/s (49.6%) | 3.6 GB/s (1.1%) | 21.8 GB/s (6.8%) |
| down_proj | 194.0 GB/s (60.6%) | 3.7 GB/s (1.2%) | 26.4 GB/s (8.3%) |

### Findings

- **FP16 is memory-bound for decode.** Latency barely changes from M=1 to M=16
  (`gate_proj` 55.0 → 54.4 µs), because the time goes to reading the weights. That's
  the regime where INT4 should win: it reads about 3.75× fewer bytes.
- **FP16 reaches 50–61% of peak bandwidth** on the large layers at M=1. That's the bar
  for Phase 4.
- **Small layers are mostly fixed per-call overhead.** `k_proj` takes 8 µs to move
  0.2 MB, so INT4 can't gain much there.
- **cuBLAS M=1 is slower than M=2 on `q_proj`** (20.8 vs 14.9 µs), probably because it
  picks a different method for M=1.
- **B' is 1.2–2× slower than FP16.** It writes the full FP16 weights and reads them
  back before the matmul. The fused kernel avoids that round trip.
- **Eager B is not a meaningful target.** Each unpack step writes a full intermediate
  tensor (int32, uint8, then FP16), roughly 100 MB of traffic per call on the large layers (estimated, not measured).
- **Runs are repeatable.** Over two runs, FP16 medians differed by −1.9% to +1.6%.

### Measurement note

An earlier version of `unpack` copied an 8-element CPU tensor to the GPU on every
call. That copy waited for the L2 flush to finish, so CPU launch overhead landed inside
the timed window and added a fixed ~140 µs to B and B' (e.g. B' `k_proj` measured
150 µs instead of 12 µs). The numbers above are after the fix. The benchmark now
checks every method with CUDA sync debugging and warns if one blocks on the host.

### Targets for the next phases (T4, M=1)

| Layer | Beat B' (Phase 3) | Beat FP16 (Phase 4) | INT4 bandwidth floor |
|---|---:|---:|---:|
| gate_proj / up_proj | < 106.9 µs | < 55.0 µs | ≈ 7.3 µs |
| down_proj | < 88.1 µs | < 45.0 µs | ≈ 7.3 µs |

The floor is the minimum INT4 bytes (2.33 MB, vs 8.73 MB for FP16) divided by the
320 GB/s peak. Reaching 60–70% of peak would mean about 10–12 µs.
