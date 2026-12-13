import os

import pytest


def _has_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()  # True on both CUDA and ROCm builds
    except ImportError:
        return False


def pytest_collection_modifyitems(config, items):
    # Triton interpreter mode (TRITON_INTERPRET=1) lets kernel tests run on CPU.
    if _has_gpu() or os.environ.get("TRITON_INTERPRET") == "1":
        return
    skip = pytest.mark.skip(reason="needs a GPU or TRITON_INTERPRET=1")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
