import pytest

pytest.importorskip("pandas")
pytest.importorskip("matplotlib")


def test_bench_tiny_cpu(tmp_path):
    from bench import bench_kernels

    csv = bench_kernels.main(
        ["--tiny", "--device", "cpu", "--batch-sizes", "1", "4",
         "--warmup", "1", "--iters", "3", "--out", str(tmp_path)]
    )
    assert csv.exists()
    stem = csv.with_suffix("")
    for suffix in ["_latency.png", "_bandwidth.png", ".md"]:
        assert (stem.parent / (stem.name + suffix)).exists()


def test_shapes_tables():
    from bench.shapes import SHAPES, unique_shapes

    qwen = dict((name, (n, k)) for name, n, k in SHAPES["Qwen2.5-0.5B"])
    assert qwen["q_proj"] == (896, 896)
    assert qwen["down_proj"] == (896, 4864)
    assert len(unique_shapes("Qwen2.5-0.5B")) == 4  # q/o, k/v, gate/up, down


def test_bench_compiled_baseline_wiring(tmp_path, monkeypatch):
    """B' path end to end, using the 'eager' compile backend (no C++/Triton needed)."""
    import pandas as pd
    import torch

    from bench import bench_kernels
    from int4kit.quant.format import dequantize

    monkeypatch.setattr(
        bench_kernels, "_compiled_dequantize", torch.compile(dequantize, backend="eager")
    )
    csv = bench_kernels.main(
        ["--tiny", "--device", "cpu", "--compile", "--batch-sizes", "1",
         "--warmup", "1", "--iters", "2", "--out", str(tmp_path)]
    )
    assert "unpack_fp16_compiled" in set(pd.read_csv(csv)["method"])
    assert "B' / A" in csv.with_suffix(".md").read_text()
