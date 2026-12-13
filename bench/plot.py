"""Turn a benchmark CSV into charts and a markdown latency table.

    python -m bench.plot bench/results/Tesla-T4/phase1_Qwen2.5-0.5B.csv

Writes, next to the CSV:
  <name>_latency.png    latency vs M, one panel per layer shape
  <name>_bandwidth.png  achieved GB/s vs M (dashed line: peak, if known)
  <name>.md             latency table in microseconds
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

LABELS = {
    "fp16": "A: FP16 matmul",
    "unpack_fp16": "B: unpack INT4 + FP16 matmul",
    "unpack_fp16_compiled": "B': compiled unpack + FP16 matmul",
}


def _panels(df: pd.DataFrame, value: str, ylabel: str, path: Path, peak: float | None = None):
    layers = list(dict.fromkeys(df["layer"]))
    cols = min(3, len(layers))
    rows = -(-len(layers) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), squeeze=False)
    for ax, layer in zip(axes.flat, layers, strict=False):
        d = df[df["layer"] == layer]
        n, k = d["N"].iloc[0], d["K"].iloc[0]
        for method, g in d.groupby("method", sort=False):
            g = g.sort_values("M")
            ax.plot(g["M"], g[value], marker="o", label=LABELS.get(method, method))
        if peak:
            ax.axhline(peak, ls="--", c="gray", lw=1, label=f"peak {peak:g} GB/s")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(d["M"].unique()))
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        if value != "gbps":
            ax.set_yscale("log")
        ax.set_title(f"{layer}  (N={n}, K={k})", fontsize=10)
        ax.set_xlabel("M (batch tokens)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)
    for ax in list(axes.flat)[len(layers):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    gpu, model = df["gpu"].iloc[0], df["model"].iloc[0]
    fig.suptitle(f"{model} Linear layers on {gpu}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


def table(df: pd.DataFrame) -> str:
    t = df.assign(us=df["median_ms"] * 1e3).pivot_table(
        index=["layer", "N", "K", "M"], columns="method", values="us", sort=False
    )
    if {"fp16", "unpack_fp16"} <= set(t.columns):
        t["B / A"] = t["unpack_fp16"] / t["fp16"]
    if {"fp16", "unpack_fp16_compiled"} <= set(t.columns):
        t["B' / A"] = t["unpack_fp16_compiled"] / t["fp16"]
    t = t.rename(columns={m: f"{LABELS.get(m, m)} (us)" for m in LABELS})
    return t.round(2).reset_index().to_markdown(index=False)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Plot benchmark CSVs")
    p.add_argument("csv", type=Path, nargs="+")
    args = p.parse_args(argv)

    from bench.bench_kernels import PEAK_GBPS

    for csv_path in args.csv:
        df = pd.read_csv(csv_path)
        stem = csv_path.with_suffix("")
        peak = PEAK_GBPS.get(df["gpu"].iloc[0])
        _panels(df, "median_ms", "median latency (ms)", Path(f"{stem}_latency.png"))
        _panels(df, "gbps", "achieved GB/s", Path(f"{stem}_bandwidth.png"), peak)
        md = table(df)
        md_path = Path(f"{stem}.md")
        md_path.write_text(
            f"# {df['model'].iloc[0]} on {df['gpu'].iloc[0]}\n\nMedian latency, microseconds.\n\n"
            + md
            + "\n"
        )
        print(f"wrote {md_path}\n")
        print(md)


if __name__ == "__main__":
    main()
