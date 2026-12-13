"""INT4 weight format (Phase 2).

Group-wise asymmetric INT4, group size 128, FP16 `scale` and `zero` per group.
Document the bit order here once chosen (e.g. 8 nibbles per int32, low nibble first).
"""

GROUP_SIZE = 128
BITS = 4


def quantize(weight, group_size: int = GROUP_SIZE):
    """Round-to-nearest group-wise quantization -> (qweight, scales, zeros)."""
    raise NotImplementedError("Phase 2")


def pack(q):
    """Pack 4-bit values into int32 (8 per word)."""
    raise NotImplementedError("Phase 2")


def unpack(packed):
    """Inverse of `pack`."""
    raise NotImplementedError("Phase 2")


def dequantize(qweight, scales, zeros, group_size: int = GROUP_SIZE):
    """Plain-PyTorch reference dequant. Ground truth for the Triton kernels."""
    raise NotImplementedError("Phase 2")
