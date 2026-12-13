"""`int4kit` command line: quantize, bench, serve. Phase 7."""

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="int4kit")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("quantize", help="Quantize a Hugging Face model to INT4")
    q.add_argument("model")
    q.add_argument("--out", required=True)

    b = sub.add_parser("bench", help="Benchmark a quantized model")
    b.add_argument("model")

    s = sub.add_parser("serve", help="Serve an OpenAI-compatible API")
    s.add_argument("model")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    raise SystemExit(f"`int4kit {args.command}` is not implemented yet (Phase 7).")


if __name__ == "__main__":
    main()
