"""INT4 weight format: reference implementations (ground truth for the kernels).

Layout, for an nn.Linear weight W of shape [N, K] (out_features, in_features):

- Group-wise asymmetric INT4 along K, group size 128 by default.
- ``scales`` and ``zeros``: FP16, shape [N, K // group_size].
- Dequantization: ``w = (q - zero) * scale`` with ``q`` in [0, 15].
- ``qweight``: int32, shape [N, K // 8]. Eight 4-bit values per int32 along K,
  **low nibble first**: element ``k`` lives in word ``k // 8`` at bits
  ``4 * (k % 8)`` .. ``4 * (k % 8) + 3``.

Phase 1 only needs this for Baseline B. Phase 2 finalizes it (tests, save/load,
optional AWQ/GPTQ loading), and the bit order may be re-arranged for the kernel then.
"""

import torch

GROUP_SIZE = 128
BITS = 4
PACK = 32 // BITS  # values per int32


def _shifts(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """[0, 4, ..., 28], created on ``device``.

    Built in place rather than copied from a CPU constant: a host-to-device copy on
    every call would force a sync and put CPU overhead into the timings.
    """
    return torch.arange(0, 32, BITS, device=device, dtype=dtype)


def quantize(weight: torch.Tensor, group_size: int = GROUP_SIZE):
    """Round-to-nearest group-wise asymmetric INT4.

    Returns ``(q, scales, zeros)``: ``q`` is uint8 [N, K] with values 0..15,
    ``scales`` and ``zeros`` are FP16 [N, K // group_size].
    """
    n, k = weight.shape
    if k % group_size:
        raise ValueError(f"K={k} is not divisible by group_size={group_size}")
    w = weight.float().reshape(n, k // group_size, group_size)
    wmin = w.amin(dim=-1, keepdim=True)
    wmax = w.amax(dim=-1, keepdim=True)
    qmax = 2**BITS - 1
    scale = ((wmax - wmin) / qmax).clamp(min=1e-8)
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    q = torch.clamp(torch.round(w / scale) + zero, 0, qmax)
    return (
        q.reshape(n, k).to(torch.uint8),
        scale.squeeze(-1).to(torch.float16),
        zero.squeeze(-1).to(torch.float16),
    )


def pack(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values 0..15 of shape [N, K] into int32 [N, K // 8], low nibble first."""
    n, k = q.shape
    if k % PACK:
        raise ValueError(f"K={k} is not divisible by {PACK}")
    q = q.to(torch.int64).reshape(n, k // PACK, PACK)
    words = (q << _shifts(q.device, torch.int64)).sum(dim=-1)
    words = torch.where(words >= 2**31, words - 2**32, words)  # wrap to signed int32
    return words.to(torch.int32)


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack`: int32 [N, K // 8] -> uint8 [N, K]."""
    n, kw = packed.shape
    q = (packed.unsqueeze(-1) >> _shifts(packed.device, torch.int32)) & 0xF
    return q.reshape(n, kw * PACK).to(torch.uint8)


def dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> torch.Tensor:
    """Plain-PyTorch dequant of packed weights to FP16 [N, K]."""
    q = unpack(qweight)
    n, k = q.shape
    q = q.reshape(n, k // group_size, group_size).to(scales.dtype)
    w = (q - zeros.unsqueeze(-1)) * scales.unsqueeze(-1)
    return w.reshape(n, k)


def quantize_and_pack(weight: torch.Tensor, group_size: int = GROUP_SIZE):
    """Convenience: ``(qweight, scales, zeros)`` ready for :func:`dequantize`."""
    q, scales, zeros = quantize(weight, group_size)
    return pack(q), scales, zeros
