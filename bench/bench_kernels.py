"""Kernel benchmark (Phase 1+).

Warm-up runs, CUDA-event timing, median of N runs, over bench.shapes.BATCH_SIZES.
Baseline A: torch.matmul FP16. Baseline B: unpack INT4 -> FP16, then matmul.
Writes CSV to bench/results/.
"""


def main() -> None:
    raise NotImplementedError("Phase 1")


if __name__ == "__main__":
    main()
