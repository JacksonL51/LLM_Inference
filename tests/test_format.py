import pytest
import torch

from int4kit.quant.format import dequantize, pack, quantize, quantize_and_pack, unpack


@pytest.mark.parametrize("n,k", [(1, 8), (3, 128), (64, 896), (17, 4864)])
def test_pack_unpack_roundtrip(n, k):
    q = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = pack(q)
    assert packed.dtype == torch.int32 and packed.shape == (n, k // 8)
    assert torch.equal(unpack(packed), q)


def test_bit_order_low_nibble_first():
    q = torch.arange(8, dtype=torch.uint8).reshape(1, 8)  # 0..7
    assert pack(q).item() == 0x76543210
    q = torch.full((1, 8), 15, dtype=torch.uint8)
    assert pack(q).item() == -1  # 0xFFFFFFFF as signed int32


def test_quantize_range_and_shapes():
    w = torch.randn(32, 256)
    q, s, z = quantize(w, group_size=128)
    assert q.shape == (32, 256) and int(q.max()) <= 15
    assert s.shape == z.shape == (32, 2)
    assert s.dtype == z.dtype == torch.float16


def test_dequant_error_within_half_step():
    torch.manual_seed(0)
    w = torch.randn(64, 512)
    qw, s, z = quantize_and_pack(w, group_size=128)
    w_hat = dequantize(qw, s, z, group_size=128).float()
    step = s.float().repeat_interleave(128, dim=1)
    # RTN error is at most half a quantization step (plus FP16 rounding slack)
    assert ((w - w_hat).abs() <= 0.5 * step + 1e-2).all()


def test_rejects_bad_k():
    with pytest.raises(ValueError):
        quantize(torch.randn(4, 100), group_size=128)
