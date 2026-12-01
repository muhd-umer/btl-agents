from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from btl.env.tasks import generate_task
from btl.receivers.parse import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    LiteralParser,
    private_facts,
)
from btl.receivers.parse.literal import VERDICTS
from btl.types import Generation


class StubTokenizer:
    """Minimal tokenizer that records encoded answer strings and round-trips prompts/spans."""

    def __init__(self) -> None:
        self._text_to_id: dict[str, int] = {}
        self._id_to_text: dict[int, str] = {}
        self.encoded: list[str] = []

    def _intern(self, text: str) -> int:
        if text not in self._text_to_id:
            token_id = len(self._text_to_id) + 1
            self._text_to_id[text] = token_id
            self._id_to_text[token_id] = text
        return self._text_to_id[text]

    def decode_one(self, token_ids: Sequence[int]) -> str:
        assert len(token_ids) == 1
        return self._id_to_text[token_ids[0]]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        self.encoded.append(text)
        return [self._intern(f"span:{text}")]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        return_dict: bool = True,
    ) -> list[int]:
        assert tokenize is True
        assert add_generation_prompt is True
        assert enable_thinking is False
        assert return_dict is False
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return [self._intern(f"prompt:{messages[0]['content']}")]


class StubBackend:
    """Lightweight LMBackend stub that scores (prompt, candidate) pairs via a callback."""

    def __init__(self, score_fn: Callable[[str, str], float]) -> None:
        self._tokenizer = StubTokenizer()
        self._score_fn = score_fn
        self.scored: list[tuple[str, str]] = []

    def tokenizer(self) -> StubTokenizer:
        return self._tokenizer

    def score(
        self, prefixes: Sequence[Sequence[int]], spans: Sequence[Sequence[int]]
    ) -> list[float]:
        scores = []
        for prefix, span in zip(prefixes, spans):
            prompt = self._tokenizer.decode_one(prefix).removeprefix("prompt:")
            candidate = self._tokenizer.decode_one(span).removeprefix("span:")
            self.scored.append((prompt, candidate))
            scores.append(self._score_fn(prompt, candidate))
        return scores

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        max_tokens: int,
        seeds: Sequence[int],
        temperature: float = 1.0,
    ) -> list[Generation]:
        raise NotImplementedError

    def generate_structured(
        self, prompts: Sequence[Sequence[int]], max_tokens: int, schema: dict
    ) -> list[Generation]:
        raise NotImplementedError


@pytest.fixture(scope="module")
def task():
    return generate_task(np.random.default_rng(0))


def test_parse_encodes_all_candidates_without_leading_spaces(task):
    backend = StubBackend(lambda _prompt, _candidate: 0.0)
    parser = LiteralParser(backend)

    parser.parse(task, ["A brief note."])

    stance_candidates = [
        variant for stance in STANCES for variant in (stance, stance.capitalize())
    ]
    expected = [*VERDICTS, *task.options, "None", *stance_candidates]
    assert backend.tokenizer().encoded == expected
    assert all(text == text.lstrip() for text in backend.tokenizer().encoded)
    assert all(candidate == candidate.lstrip() for _, candidate in backend.scored)


def test_parse_handles_capitalized_stance_answers(task):
    expected_stances = tuple(index % len(STANCES) for index in range(task.num_options))

    def score_fn(prompt: str, candidate: str) -> float:
        if "Does the message state this?" in prompt:
            return -0.2 if candidate == "No" else -3.0
        if "recommend?" in prompt:
            return -0.1 if candidate == "None" else -4.0

        option_idx = next(
            i
            for i, option in enumerate(task.options)
            if f"about {option} as the" in prompt
        )
        expected_stance = STANCES[expected_stances[option_idx]]
        # Model puts almost all mass on the capitalized variant and assigns a flat
        # low probability to lowercase tokens, mimicking assistant-turn capitalization.
        if candidate == expected_stance.capitalize():
            return -0.05
        if candidate.islower():
            return -8.0 if candidate == "neutral" else -9.0
        return -6.0

    parsed = LiteralParser(StubBackend(score_fn)).parse(task, ["A message."])[0]
    assert parsed.stances == expected_stances


def test_parse_recovers_facts_recommendations_and_stances(task):
    pool = private_facts(task)
    fact_texts = [task.fact_text(index) for index in pool]

    msg_a = "Message A"
    msg_b = "Message B"
    expected_a = Literal(
        facts=tuple(index % 2 == 0 for index in range(len(pool))),
        recommendation=1,
        stances=tuple((index + 2) % len(STANCES) for index in range(task.num_options)),
    )
    expected_b = Literal(
        facts=tuple(index == len(pool) - 1 for index in range(len(pool))),
        recommendation=NO_RECOMMENDATION,
        stances=tuple(index % len(STANCES) for index in range(task.num_options)),
    )

    targets = {msg_a: expected_a, msg_b: expected_b}

    def score_fn(prompt: str, candidate: str) -> float:
        message = msg_a if f'"{msg_a}"' in prompt else msg_b
        target = targets[message]

        if "Does the message state this?" in prompt:
            fact_idx = next(
                i for i, statement in enumerate(fact_texts) if statement in prompt
            )
            stated = target.facts[fact_idx]
            return -0.2 if (candidate == "Yes") == stated else -3.0

        if "recommend?" in prompt:
            expected_answer = (
                "None"
                if target.recommendation == NO_RECOMMENDATION
                else task.options[target.recommendation]
            )
            return -0.1 if candidate == expected_answer else -4.0

        option_idx = next(
            i
            for i, option in enumerate(task.options)
            if f"about {option} as the" in prompt
        )
        expected_stance = STANCES[target.stances[option_idx]]
        return -0.3 if candidate.lower() == expected_stance else -2.5

    parsed = LiteralParser(StubBackend(score_fn)).parse(task, [f" {msg_a}\n", msg_b])

    assert parsed == [expected_a, expected_b]


def test_fact_threshold_controls_fact_flags_and_matches_fact_margins(task):
    pool = private_facts(task)
    fact_texts = [task.fact_text(index) for index in pool]
    margins = np.linspace(-2.0, 2.0, len(pool))

    def score_fn(prompt: str, candidate: str) -> float:
        if "Does the message state this?" in prompt:
            fact_idx = next(
                i for i, statement in enumerate(fact_texts) if statement in prompt
            )
            return float(margins[fact_idx]) if candidate == "Yes" else 0.0
        return -0.5 if candidate in ("None", "neutral") else -2.0

    parser_default = LiteralParser(StubBackend(score_fn), threshold=0.0)
    computed_margins = parser_default.fact_margins(task, ["Some message"])
    np.testing.assert_allclose(computed_margins, margins[None, :])

    parsed_default = parser_default.parse(task, ["Some message"])[0]
    assert parsed_default.facts == tuple(bool(m > 0.0) for m in margins)

    parser_relaxed = LiteralParser(StubBackend(score_fn), threshold=-1.0)
    parsed_relaxed = parser_relaxed.parse(task, ["Some message"])[0]
    assert parsed_relaxed.facts == tuple(bool(m > -1.0) for m in margins)
    assert sum(parsed_relaxed.facts) > sum(parsed_default.facts)


def test_parse_returns_python_bools_json_serializable(task):
    backend = StubBackend(
        lambda _prompt, candidate: -0.1 if candidate == "Yes" else -1.0
    )
    parsed = LiteralParser(backend).parse(task, ["A message."])[0]

    assert all(type(flag) is bool for flag in parsed.facts)
    serialized = json.dumps(list(parsed.facts))
    assert json.loads(serialized) == list(parsed.facts)


def test_empty_messages_short_circuit_literal_parser(task):
    class ExplodingBackend:
        def tokenizer(self):
            raise AssertionError("tokenizer should not be called on empty messages")

        def score(self, prefixes, spans):
            raise AssertionError("score should not be called on empty messages")

        def generate(self, *args, **kwargs):
            raise AssertionError("generate should not be called on empty messages")

        def generate_structured(self, *args, **kwargs):
            raise AssertionError(
                "generate_structured should not be called on empty messages"
            )

    parser = LiteralParser(ExplodingBackend())
    assert parser.parse(task, []) == []
    margins = parser.fact_margins(task, [])
    assert margins.shape == (0, len(private_facts(task)))
    assert margins.dtype == float


def test_parse_caches_across_calls_deduplicates_within_batch_and_keys_by_task_and_threshold():
    task_a = generate_task(np.random.default_rng(101))
    task_b = generate_task(np.random.default_rng(102))
    backend = StubBackend(
        lambda _prompt, candidate: -0.2 if candidate == "Yes" else -1.0
    )
    parser = LiteralParser(backend, threshold=0.0)

    first_batch = parser.parse(task_a, ["Hello world", "  Hello world\n", "Second note"])
    assert first_batch[0] == first_batch[1]
    per_message = (
        len(private_facts(task_a)) * len(VERDICTS)
        + (task_a.num_options + 1)
        + task_a.num_options * len(STANCES) * 2
    )
    assert len(backend.scored) == 2 * per_message

    before_repeat = len(backend.scored)
    repeat_batch = parser.parse(task_a, ["Second note", "Hello world"])
    assert repeat_batch == [first_batch[2], first_batch[0]]
    assert len(backend.scored) == before_repeat

    parser.parse(task_b, ["Hello world"])
    assert len(backend.scored) == before_repeat + per_message

    before_thresh = len(backend.scored)
    parser.threshold = 5.0
    strict = parser.parse(task_a, ["Hello world"])[0]
    assert len(backend.scored) == before_thresh + per_message
    assert not any(strict.facts)
    assert all(first_batch[0].facts)


def _load_label_parser_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "label_parser.py"
    spec = importlib.util.spec_from_file_location("label_parser_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_label_parser_direct_cli_importable_and_exposes_flags():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "label_parser.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(script_path.parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        "--threshold",
        "--gpu-memory-utilization",
        "--max-model-len",
        "--enforce-eager",
        "--no-enforce-eager",
    ):
        assert flag in result.stdout


def test_label_parser_threshold_selection_breaks_f1_ties_without_fp_bias():
    lp = _load_label_parser_module()
    assert min(lp.THRESHOLDS) == pytest.approx(-30.0)
    assert max(lp.THRESHOLDS) == pytest.approx(15.0)

    # Case 1: F1 tie with different precision (t=-2 gives P=0.5, R=1.0, F1=2/3;
    # t=+1 gives P=1.0, R=0.5, F1=2/3). Should prefer higher-precision threshold.
    truth = np.array([[True, True, False, False]])
    margins = np.array([[2.0, 0.0, -1.0, -1.0]])
    chosen, scored = lp.select_threshold(truth, margins, thresholds=(-2.0, 1.0))
    assert chosen == pytest.approx(1.0)
    assert scored["precision"] == pytest.approx(1.0)

    # Case 2: Plateau with identical F1=1.0 and precision=1.0 across [-2.0, +1.75].
    # Should pick the plateau midpoint rather than the leftmost edge (-2.0).
    plateau_truth = np.array([[True, False]])
    plateau_margins = np.array([[2.0, -2.0]])
    grid = tuple(float(t) for t in np.arange(-4.0, 4.01, 0.25))
    chosen_plateau, plateau_scored = lp.select_threshold(
        plateau_truth, plateau_margins, thresholds=grid
    )
    assert plateau_scored["f1"] == pytest.approx(1.0)
    assert plateau_scored["precision"] == pytest.approx(1.0)
    assert chosen_plateau > -2.0
    assert chosen_plateau == pytest.approx(0.0)


def test_label_parser_validate_labels_checks_digest_and_lengths():
    lp = _load_label_parser_module()
    task_a = generate_task(np.random.default_rng(11))
    task_b = generate_task(np.random.default_rng(12))
    tasks = [task_a, task_b]
    n_facts_a = len(private_facts(task_a))

    valid_with_digest = [
        {
            "task": 0,
            "task_digest": task_a.digest,
            "facts": [False] * n_facts_a,
            "recommendation": NO_RECOMMENDATION,
            "stances": [1] * task_a.num_options,
        }
    ]
    lp.validate_labels(valid_with_digest, tasks)

    # Legacy labels without task_digest remain valid when lengths match.
    legacy_without_digest = [
        {
            "task": 0,
            "facts": [False] * n_facts_a,
            "recommendation": NO_RECOMMENDATION,
            "stances": [1] * task_a.num_options,
        }
    ]
    lp.validate_labels(legacy_without_digest, tasks)

    # Mismatched task_digest is rejected.
    wrong_digest = [{**valid_with_digest[0], "task_digest": task_b.digest}]
    with pytest.raises(ValueError, match="task_digest"):
        lp.validate_labels(wrong_digest, tasks)

    # Mismatched facts length is rejected.
    wrong_facts = [{**valid_with_digest[0], "facts": [False] * (n_facts_a - 1)}]
    with pytest.raises(ValueError, match="facts"):
        lp.validate_labels(wrong_facts, tasks)

    # Mismatched stances length is rejected.
    wrong_stances = [
        {**valid_with_digest[0], "stances": [1] * (task_a.num_options - 1)}
    ]
    with pytest.raises(ValueError, match="stances"):
        lp.validate_labels(wrong_stances, tasks)


def test_label_parser_threshold_selection_stays_at_the_label_ruled_out_floor():
    lp = _load_label_parser_module()

    # dropping to -4 catches a real fact 2 on message 0 and raises F1, but also invents fact 1
    # on message 1, which that briefing does not contain and the labels do not state
    truth = np.array([[True, True, True, False], [True, False, False, False]])
    allowed = np.array([[True, True, True, False], [True, False, False, False]])
    margins = np.array([[5.0, 5.0, -3.0, -20.0], [5.0, -3.0, -20.0, -20.0]])
    grid = (-4.0, -2.0)

    assert lp.ruled_out_rate(truth, allowed) == 0.0

    unconstrained, unconstrained_scored = lp.select_threshold(
        truth, margins, thresholds=grid
    )
    assert unconstrained == pytest.approx(-4.0)
    assert lp.ruled_out_rate(margins > unconstrained, allowed) == pytest.approx(0.5)

    chosen, scored = lp.select_threshold(
        truth, margins, allowed=allowed, thresholds=grid
    )
    assert chosen == pytest.approx(-2.0)
    assert scored["f1"] < unconstrained_scored["f1"]
    assert lp.ruled_out_rate(margins > chosen, allowed) == 0.0


def test_label_parser_threshold_selection_tolerates_hallucinations_the_labels_record():
    lp = _load_label_parser_module()

    # message 1 states a fact outside its own briefing, so the labels themselves rule it out;
    # reading it correctly cannot be penalised, and the floor is 50% rather than zero
    truth = np.array([[True, True, False], [True, True, False]])
    allowed = np.array([[True, True, False], [True, False, False]])
    margins = np.array([[5.0, 5.0, -20.0], [5.0, -3.0, -10.0]])

    assert lp.ruled_out_rate(truth, allowed) == pytest.approx(0.5)
    chosen, scored = lp.select_threshold(
        truth, margins, allowed=allowed, thresholds=(-4.0, -2.0)
    )
    assert chosen == pytest.approx(-4.0)
    assert scored["f1"] == pytest.approx(1.0)


def test_label_parser_threshold_selection_raises_when_nothing_is_feasible():
    lp = _load_label_parser_module()
    truth = np.array([[True, False]])
    allowed = np.array([[True, False]])
    margins = np.array([[5.0, 5.0]])

    with pytest.raises(ValueError, match="rules the true briefing out on more than"):
        lp.select_threshold(truth, margins, allowed=allowed, thresholds=(-1.0, 0.0))
