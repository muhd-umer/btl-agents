from __future__ import annotations

import pytest

MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="session")
def backend():
    from btl.lm.backend import VLLMBackend

    return VLLMBackend(model=MODEL, max_model_len=1024, gpu_memory_utilization=0.5)


@pytest.fixture(scope="session")
def task():
    import numpy as np

    from btl.env.tasks import generate_task

    return generate_task(np.random.default_rng(0))
