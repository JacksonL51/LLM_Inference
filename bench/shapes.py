"""Linear-layer shapes of the dev models.

Each entry is ``(layer, N, K)`` for ``y[M, N] = x[M, K] @ W[N, K].T`` (nn.Linear layout).

The tables below are derived from each model's Hugging Face config. To check them,
or to get shapes for another model, run:

    python -m bench.shapes --from-config Qwen/Qwen2.5-0.5B
"""

import argparse

BATCH_SIZES = [1, 2, 4, 8, 16, 64, 256]

# Short name -> Hugging Face repo id.
MODELS = {
    "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B",
    "Llama-3.2-1B": "meta-llama/Llama-3.2-1B",  # gated: needs an HF token
}


def shapes_from_dims(hidden, intermediate, n_heads, n_kv_heads, head_dim):
    q_out = n_heads * head_dim
    kv_out = n_kv_heads * head_dim
    return [
        ("q_proj", q_out, hidden),
        ("k_proj", kv_out, hidden),
        ("v_proj", kv_out, hidden),
        ("o_proj", hidden, q_out),
        ("gate_proj", intermediate, hidden),
        ("up_proj", intermediate, hidden),
        ("down_proj", hidden, intermediate),
    ]


SHAPES: dict[str, list[tuple[str, int, int]]] = {
    # hidden 896, intermediate 4864, 14 heads, 2 KV heads, head_dim 64
    "Qwen2.5-0.5B": shapes_from_dims(896, 4864, 14, 2, 64),
    # hidden 2048, intermediate 8192, 32 heads, 8 KV heads, head_dim 64
    "Llama-3.2-1B": shapes_from_dims(2048, 8192, 32, 8, 64),
}


def shapes_from_config(repo_id: str):
    """Read shapes from a model's config.json (needs `transformers` and internet)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(repo_id)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    return shapes_from_dims(
        cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, n_kv, head_dim
    )


def unique_shapes(model: str) -> list[tuple[str, int, int]]:
    """Merge layers that share (N, K), e.g. k_proj/v_proj and gate_proj/up_proj."""
    seen: dict[tuple[int, int], list[str]] = {}
    for name, n, k in SHAPES[model]:
        seen.setdefault((n, k), []).append(name)
    return [("/".join(names), n, k) for (n, k), names in seen.items()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--from-config", metavar="REPO_ID", help="derive shapes from an HF config")
    args = p.parse_args()

    if args.from_config:
        derived = shapes_from_config(args.from_config)
        for name, n, k in derived:
            print(f"{name:10s} N={n:6d} K={k:6d}")
        short = next((s for s, r in MODELS.items() if r == args.from_config), None)
        if short:
            ok = derived == SHAPES[short]
            print(f"\nMatches built-in table for {short}: {ok}")
    else:
        for model, rows in SHAPES.items():
            print(model)
            for name, n, k in rows:
                print(f"  {name:10s} N={n:6d} K={k:6d}")


if __name__ == "__main__":
    main()
