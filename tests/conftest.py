from __future__ import annotations

import os

import pytest

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a cuda device and loads a model")


def pytest_collection_modifyitems(config, items):
    import torch

    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="no cuda device available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
