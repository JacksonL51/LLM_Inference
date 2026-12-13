"""Linear-layer shapes from the dev model (Phase 1).

Fill in by reading q/k/v/o_proj and gate/up/down_proj from the model config.
Each entry is (name, N, K) for y[M, N] = x[M, K] @ W[K, N].
"""

BATCH_SIZES = [1, 2, 4, 8, 16, 64, 256]

SHAPES: dict[str, list[tuple[str, int, int]]] = {
    "Qwen2.5-0.5B": [],
}
