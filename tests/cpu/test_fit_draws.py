from __future__ import annotations

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.receivers.parse import Literal
from btl.receivers.pragmatic import PragmaticLiteral, fit_draws_path, validate_fit_draws
from btl.types import Generation


class CountingBackend:
    """Returns one deterministic generation per seed and counts what it was asked to make."""

    def __init__(self) -> None:
        self.generated = 0

    def tokenizer(self):
        return None

    def generate(self, prompts, max_tokens, seeds, temperature=1.0):
        self.generated += len(prompts)
        return [
            Generation(
                token_ids=(seed % 97,),
                text=f"draft-{seed}",
                finish_reason="stop",
                cumulative_logprob=-1.0,
            )
            for seed in seeds
        ]


class StubParser:
    name = "stub"

    def parse(self, task, messages):
        return [
            Literal(
                facts=tuple(False for _ in range(8)),
                recommendation=0,
                stances=tuple(0 for _ in range(task.num_options)),
            )
            for _ in messages
        ]


@pytest.fixture
def task():
    return generate_task(np.random.default_rng(0))


def test_the_first_n_of_a_larger_store_match_a_fresh_n_sample_run(
    task, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "btl.receivers.pragmatic.sender_prefix_ids",
        lambda tokenizer, task, text, transcript, budget=None: [0],
    )
    big_dir, small_dir = tmp_path / "big", tmp_path / "small"
    validate_fit_draws(big_dir, model="m", max_tokens=16, seed=0)
    validate_fit_draws(small_dir, model="m", max_tokens=16, seed=0)

    big = PragmaticLiteral(
        CountingBackend(), StubParser(), max_tokens=16, samples=8, fit_draws_dir=big_dir
    )
    small = PragmaticLiteral(
        CountingBackend(),
        StubParser(),
        max_tokens=16,
        samples=4,
        fit_draws_dir=small_dir,
    )
    big.fit_draws(task, ())
    fresh_four = small.fit_draws(task, ())

    reread = PragmaticLiteral(
        CountingBackend(), StubParser(), max_tokens=16, samples=4, fit_draws_dir=big_dir
    )
    prefix_four = reread.fit_draws(task, ())

    assert reread.backend.generated == 0
    assert [d.generation for d in prefix_four] == [d.generation for d in fresh_four]
    assert [(d.hypothesis, d.index) for d in prefix_four] == [
        (d.hypothesis, d.index) for d in fresh_four
    ]


def test_extending_a_store_regenerates_only_the_new_indices(
    task, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "btl.receivers.pragmatic.sender_prefix_ids",
        lambda tokenizer, task, text, transcript, budget=None: [0],
    )
    store = tmp_path / "store"
    validate_fit_draws(store, model="m", max_tokens=16, seed=0)
    hypotheses = len(task.hypotheses)

    first = PragmaticLiteral(
        CountingBackend(), StubParser(), max_tokens=16, samples=4, fit_draws_dir=store
    )
    first.fit_draws(task, ())
    assert first.backend.generated == hypotheses * 4

    grown = PragmaticLiteral(
        CountingBackend(), StubParser(), max_tokens=16, samples=6, fit_draws_dir=store
    )
    grown.fit_draws(task, ())
    assert grown.backend.generated == hypotheses * 2


def test_a_store_written_under_other_conditions_is_refused(tmp_path):
    validate_fit_draws(tmp_path / "s", model="qwen-a", max_tokens=16, seed=0)
    with pytest.raises(ValueError, match="rather than mixing draws"):
        validate_fit_draws(tmp_path / "s", model="qwen-b", max_tokens=16, seed=0)
    with pytest.raises(ValueError, match="rather than mixing draws"):
        validate_fit_draws(tmp_path / "s", model="qwen-a", max_tokens=32, seed=0)


def test_transcript_and_task_get_separate_stores(task, tmp_path):
    other = generate_task(np.random.default_rng(1))
    root = tmp_path / "s"
    assert fit_draws_path(root, task, ()) != fit_draws_path(root, other, ())
    assert fit_draws_path(root, task, ()) != fit_draws_path(root, task, ("hi",))
    assert fit_draws_path(root, task, ("hi",)) == fit_draws_path(root, task, ("hi",))
