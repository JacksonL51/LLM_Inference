"""Kernel benchmark: latency of y = x @ W.T for every Linear shape of a model.

Methods
  fp16        Baseline A: torch F.linear with FP16 weights (cuBLAS / hipBLAS).
  unpack_fp16 Baseline B: unpack INT4 -> FP16 weights on every call, then F.linear.
              Eager PyTorch: ~8 small kernels plus Python overhead per call.
  unpack_fp16_compiled
              Baseline B': the same dequant fused into one kernel by torch.compile,
              then F.linear. The fair "unpack first" baseline. GPU only by default
              (needs Triton); skip with --no-compile.

Timing: warm-up runs, then CUDA events around each call, L2 flushed between calls,
median of N runs. Bandwidth uses the *minimum* bytes each format must move
(weights + activations + output), which is the number the roofline cares about.

    python -m bench.bench_kernels --model Qwen2.5-0.5B
"""

import argparse
import csv
import platform
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.shapes import BATCH_SIZES, SHAPES, unique_shapes
from int4kit.quant.format import GROUP_SIZE, dequantize, quantize_and_pack

RESULTS_DIR = Path(__file__).parent / "results"

# Peak DRAM bandwidth in GB/s, for % of peak. Add your GPU if it is missing.
PEAK_GBPS = {
    "Tesla T4": 320,
    "Tesla P100-PCIE-16GB": 732,
    "NVIDIA L4": 300,
    "NVIDIA A10G": 600,
    "NVIDIA A100-SXM4-40GB": 1555,
    "NVIDIA A100-SXM4-80GB": 2039,
    "NVIDIA H100 80GB HBM3": 3350,
    "AMD Instinct MI300X": 5300,
}


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or "cpu"


def time_fn(fn, device, warmup: int, iters: int, flush: torch.Tensor | None) -> list[float]:
    """Return per-call latencies in milliseconds."""
    for _ in range(warmup):
        fn()
    times = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            if flush is not None:
                flush.zero_()  # evict weights from L2 so every call reads DRAM
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize(device)
        times = [s.elapsed_time(e) for s, e in zip(starts, ends, strict=True)]
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    return times


_compiled_dequantize = None


def compiled_dequantize():
    """torch.compile'd dequantize, created once. Recompiles per (N, K), not per M."""
    global _compiled_dequantize
    if _compiled_dequantize is None:
        import torch._dynamo

        # One compile per weight shape; raise the limit so none fall back to eager.
        for name in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 64)
        _compiled_dequantize = torch.compile(dequantize, dynamic=False)
    return _compiled_dequantize


def check_no_host_sync(fn, device: torch.device, label: str) -> bool:
    """Call ``fn`` once with CUDA sync debugging on; warn if it blocks on the GPU.

    A hidden sync (e.g. copying a CPU tensor to the GPU every call) makes the timed
    window include CPU overhead, so the number no longer measures the GPU work.
    """
    if device.type != "cuda":
        return True
    torch.cuda.synchronize(device)
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
        return True
    except RuntimeError as e:
        print(f"WARNING: {label} synchronizes with the host; its timings include CPU "
              f"overhead. ({str(e).splitlines()[0]})")
        return False
    finally:
        torch.cuda.set_sync_debug_mode("default")


def bytes_moved(method: str, m: int, n: int, k: int, group_size: int) -> int:
    act = 2 * (m * k + m * n)  # FP16 x in, y out
    if method == "fp16":
        return 2 * n * k + act
    # INT4 weights + FP16 scale and zero per group
    return n * k // 2 + 2 * 2 * n * (k // group_size) + act


def run(
    model: str,
    shapes: list[tuple[str, int, int]],
    batch_sizes: list[int],
    device: torch.device,
    warmup: int,
    iters: int,
    flush_l2: bool,
    group_size: int = GROUP_SIZE,
    use_compile: bool = False,
) -> list[dict]:
    dtype = torch.float16
    gpu = device_name(device)
    peak = PEAK_GBPS.get(gpu)
    flush = None
    if flush_l2 and device.type == "cuda":
        flush = torch.empty(256 * 1024**2, dtype=torch.int8, device=device)  # > any L2

    torch.manual_seed(0)
    rows = []
    for layer, n, k in shapes:
        w = torch.randn(n, k, device=device, dtype=dtype) * 0.02
        qw, scales, zeros = quantize_and_pack(w, group_size)
        w_deq = dequantize(qw, scales, zeros, group_size)

        methods = {
            "fp16": lambda x, w=w: F.linear(x, w),
            "unpack_fp16": lambda x, qw=qw, s=scales, z=zeros: F.linear(
                x, dequantize(qw, s, z, group_size)
            ),
        }
        if use_compile:
            deq_c = compiled_dequantize()
            try:
                # Compile now (outside timing) and check the fused kernel's weights.
                torch.testing.assert_close(
                    deq_c(qw, scales, zeros, group_size), w_deq, rtol=1e-3, atol=1e-3
                )
                methods["unpack_fp16_compiled"] = (
                    lambda x, qw=qw, s=scales, z=zeros, deq_c=deq_c: F.linear(
                        x, deq_c(qw, s, z, group_size)
                    )
                )
            except Exception as e:  # keep the run going without B'
                print(f"torch.compile failed for {layer}, skipping B': {e!r}")
        for m in batch_sizes:
            x = torch.randn(m, k, device=device, dtype=dtype)
            # Sanity: Baseline B must equal FP16 matmul with the dequantized weights.
            ref = F.linear(x, w_deq)
            torch.testing.assert_close(methods["unpack_fp16"](x), ref)
            if "unpack_fp16_compiled" in methods:
                torch.testing.assert_close(
                    methods["unpack_fp16_compiled"](x), ref, rtol=1e-2, atol=1e-2
                )

            for method, fn in methods.items():
                if m == batch_sizes[0]:
                    check_no_host_sync(lambda fn=fn, x=x: fn(x), device, f"{layer} {method}")
                ts = time_fn(lambda fn=fn, x=x: fn(x), device, warmup, iters, flush)
                med = statistics.median(ts)
                nbytes = bytes_moved(method, m, n, k, group_size)
                gbps = nbytes / (med * 1e-3) / 1e9
                rows.append(
                    {
                        "gpu": gpu,
                        "model": model,
                        "layer": layer,
                        "M": m,
                        "N": n,
                        "K": k,
                        "method": method,
                        "median_ms": round(med, 5),
                        "p10_ms": round(_pct(ts, 10), 5),
                        "p90_ms": round(_pct(ts, 90), 5),
                        "bytes": nbytes,
                        "gbps": round(gbps, 2),
                        "pct_peak_bw": round(100 * gbps / peak, 1) if peak else "",
                        "tflops": round(2 * m * n * k / (med * 1e-3) / 1e12, 3),
                    }
                )
                print(
                    f"{layer:20s} M={m:4d} N={n:5d} K={k:5d} {method:20s} "
                    f"{med * 1e3:9.1f} us {gbps:8.1f} GB/s"
                )
    return rows


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p / 100))]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", s).strip("-")


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="Phase 1 kernel baselines")
    p.add_argument("--model", default="Qwen2.5-0.5B", choices=sorted(SHAPES))
    p.add_argument("--batch-sizes", type=int, nargs="+", default=BATCH_SIZES)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also time Baseline B' (torch.compile'd dequant); default: on for GPU",
    )
    p.add_argument("--no-flush-l2", action="store_true", help="don't flush L2 between calls")
    p.add_argument("--all-layers", action="store_true", help="don't merge same-shape layers")
    p.add_argument("--tiny", action="store_true", help="tiny shapes, for a CPU smoke test")
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    if args.tiny:
        shapes = [("tiny", 256, 256)]
    elif args.all_layers:
        shapes = SHAPES[args.model]
    else:
        shapes = unique_shapes(args.model)

    gpu = device_name(device)
    print(f"device: {gpu} | torch {torch.__version__} | model {args.model}")
    rows = run(
        args.model,
        shapes,
        args.batch_sizes,
        device,
        args.warmup,
        args.iters,
        flush_l2=not args.no_flush_l2,
        use_compile=device.type == "cuda" if args.compile is None else args.compile,
    )
    csv_path = args.out / slug(gpu) / f"phase1_{args.model}{'_tiny' if args.tiny else ''}.csv"
    write_csv(rows, csv_path)
    print(f"\nwrote {csv_path}")

    if not args.no_plot:
        from bench import plot

        plot.main([str(csv_path)])
    return csv_path


if __name__ == "__main__":
    main()
