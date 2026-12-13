"""Fused dequant + GEMM kernel (W4A16).

v1 (Phase 3): tiled GEMM, unpack in registers, FP32 accumulate, @triton.autotune.
v2 (Phase 4): split-K / GEMV path for decode, vectorized packed loads, per-group scale loads.
Run on CPU with TRITON_INTERPRET=1.
"""


def w4a16_matmul(x, qweight, scales, zeros, group_size: int = 128):
    raise NotImplementedError("Phase 3")
