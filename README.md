# int4kit

INT4 (W4A16) LLM inference kernels in Triton, for NVIDIA (CUDA) and AMD (ROCm) GPUs.
See [ROADMAP.md](ROADMAP.md) for the plan.

## Layout

```
int4kit/quant/     quantize, pack, unpack (reference)
int4kit/kernels/   Triton kernels + autotune configs
int4kit/nn/        QuantLinear, patch_model
int4kit/runtime/   generation loop, static KV cache
int4kit/serve/     OpenAI-style FastAPI server
bench/             kernel + end-to-end benchmarks, plots
tests/             correctness tests (CPU-runnable)
esp32/             optional embedded track
docs/              write-up, results
```

## Dev setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev,bench,model]"
pytest
```

Triton has no official Windows wheels: develop kernels on Linux, WSL2, Colab or Kaggle.
On a machine without a GPU, set `TRITON_INTERPRET=1` to run kernel tests on CPU.

## Results

_TBD — see docs/results.md_
