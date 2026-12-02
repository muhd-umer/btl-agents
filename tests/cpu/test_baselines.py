from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from btl.baselines import (
    DIRECT_TEAM,
    FULL_DISCLOSURE,
    choice_schema,
    direct_team_prompt_text,
    evaluate_baselines,
    evaluate_task_baselines,
    full_disclosure_prompt_text,
    majority_vote,
    parse_choice,
    parse_reasoning_choice,
    parse_structured_choice,
    pooled_private_fact_indices,
)
from btl.env.tasks import generate_task
from btl.records import save_draws, save_metadata, save_tasks
from btl.types import (
    Draw,
    Fact,
    Generation,
    Observation,
    Scene,
    Task,
    Utterance,
    Vocabulary,
)
import experiments.baselines as baselines_exp


class _CapturingTokenizer:
    def __init__(self) -> None:
        self.rendered: list[str] = []

    def apply_chat_template(self, messages, **_kwargs) -> list[int]:
        content = messages[0]["content"]
        self.rendered.append(content)
        return [ord(ch) for ch in content]


def _decode(ids: list[int]) -> str:
    return "".join(chr(c) for c in ids)


class _ScriptedBackend:
    def __init__(self, responses: list[str]) -> None:
        self._tok = _CapturingTokenizer()
        self._responses = list(responses)
        self.generate_calls: list[dict] = []
        self.structured_calls: list[dict] = []

    def tokenizer(self) -> _CapturingTokenizer:
        return self._tok

    def generate(
        self,
        prompts: list[list[int]],
        max_tokens: int,
        seeds: list[int],
        temperature: float = 1.0,
    ) -> list[Generation]:
        self.generate_calls.append(
            {
                "prompts": [list(p) for p in prompts],
                "max_tokens": max_tokens,
                "seeds": list(seeds),
                "temperature": temperature,
            }
        )
        out = []
        for _ in prompts:
            text = self._responses.pop(0)
            out.append(
                Generation(
                    token_ids=tuple(range(1, len(text.split()) + 2)),
                    text=text,
                    finish_reason="stop",
                    cumulative_logprob=-0.5,
                )
            )
        return out

    def generate_structured(
        self,
        prompts: list[list[int]],
        max_tokens: int,
        schema: dict,
    ) -> list[Generation]:
        self.structured_calls.append(
            {
                "prompts": [list(p) for p in prompts],
                "max_tokens": max_tokens,
                "schema": schema,
            }
        )
        out = []
        for _ in prompts:
            text = self._responses.pop(0)
            out.append(
                Generation(
                    token_ids=(10, 11, 12),
                    text=text,
                    finish_reason="stop",
                    cumulative_logprob=0.0,
                )
            )
        return out


# --- 1. Pooled facts & prompt construction ---


def test_pooled_private_facts_deduplicate_overlap_and_exclude_unheld():
    scene = Scene(
        name="custom_committee",
        preamble="Choose the grant proposal to fund.",
        option_names=("Alpha", "Beta", "Gamma"),
        observations=(Observation("{a} is promising.", 1.0),),
        options_heading="Proposals:",
        shared_heading="Public dossier:",
        briefing_heading="Reviewer notes:",
        sender_instruction="Send a note.",
        vocabulary=Vocabulary(
            speaker_noun="reviewer",
            group_noun="grant committee",
            option_noun="proposal",
            options_noun="proposals",
            choice_noun="award",
        ),
    )
    facts = (
        Fact("Shared fact 0", (2.0, 0.0, 0.0)),
        Fact("Private fact 1 (held by agent 0 & 1)", (0.0, 3.0, 0.0)),
        Fact("Private fact 2 (held by agent 1)", (0.0, 2.0, 0.0)),
        Fact("Private fact 3 (unheld!)", (-10.0, -10.0, 10.0)),
        Fact("Private fact 4 (held by agent 2)", (0.0, 1.0, 0.0)),
    )
    task = Task(
        scene=scene,
        options=("Alpha", "Beta", "Gamma"),
        facts=facts,
        shared=(0,),
        hypotheses=((1,), (1, 2), (4,), (3,)),
        briefings=(0, 1, 2),
        best_option=1,
    )

    assert pooled_private_fact_indices(task) == (1, 2, 4)

    full_prompt = full_disclosure_prompt_text(task, mode="reasoning")
    assert "grant committee" in full_prompt
    assert "proposal" in full_prompt
    assert "Shared fact 0" in full_prompt
    assert full_prompt.count("Private fact 1 (held by agent 0 & 1)") == 1
    assert "Private fact 2 (held by agent 1)" in full_prompt
    assert "Private fact 4 (held by agent 2)" in full_prompt
    assert "Private fact 3 (unheld!)" not in full_prompt
    assert "Final choice: <proposal name>" in full_prompt

    team_prompt = direct_team_prompt_text(
        task,
        listener=0,
        transcript=["Agent 1: Beta looks solid.", "Agent 2: Agree on Beta."],
        mode="reasoning",
    )
    assert "You are Agent 1." in team_prompt
    assert "Shared fact 0" in team_prompt
    assert "Private fact 1 (held by agent 0 & 1)" in team_prompt
    assert "Private fact 2 (held by agent 1)" not in team_prompt
    assert "Agent 2: Agree on Beta." in team_prompt
    assert "Discussion so far:" in team_prompt


def test_direct_team_prompt_rejects_out_of_range_listener_and_invalid_mode():
    task = generate_task(np.random.default_rng(0))
    with pytest.raises(IndexError):
        direct_team_prompt_text(task, listener=-1)
    with pytest.raises(IndexError):
        direct_team_prompt_text(task, listener=task.num_agents)
    with pytest.raises(ValueError, match="unknown baseline mode"):
        direct_team_prompt_text(task, listener=0, mode="invalid")
    with pytest.raises(ValueError, match="unknown baseline mode"):
        full_disclosure_prompt_text(task, mode="invalid")


# --- 2. Choice parsing & majority voting ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Priya has issues; Deniz is strongest.\nFinal choice: Deniz", 1),
        ("Weighing all facts.\nFinal choice: **Priya**.", 0),
        ("Considering Priya vs Marcus.\nRecommendation: Marcus", 2),
        ("Final choice: priya\nFinal choice: Nadia", 3),
        ("Deniz is clearly the strongest candidate.\nDeniz", 1),
        ("I pick Marcus.", 2),
        ("Both Priya and Deniz look great; impossible to tell.", None),
        ("", None),
        ("Final choice: UnknownPerson", None),
    ],
)
def test_parse_reasoning_choice(text: str, expected: int | None):
    options = ("Priya", "Deniz", "Marcus", "Nadia")
    assert parse_reasoning_choice(text, options) == expected
    assert parse_choice(text, options, mode="reasoning") == expected


def test_parse_reasoning_choice_respects_word_boundaries():
    options = ("Al", "Alex", "Max")
    assert parse_reasoning_choice("Final choice: Alex", options) == 1
    assert parse_reasoning_choice("Final choice: Al", options) == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"choice":"Priya"}', 0),
        ('{"choice": "nadia"}', 3),
        ('{"choice": "Unknown"}', None),
        ('{"wrong_key": "Priya"}', None),
        ('{"choice": "Priya"', None),
        ("Priya", None),
    ],
)
def test_parse_structured_choice(text: str, expected: int | None):
    options = ("Priya", "Deniz", "Marcus", "Nadia")
    assert parse_structured_choice(text, options) == expected
    assert parse_choice(text, options, mode="structured") == expected


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        ([1, 1, 0], 1),
        ([2, 2, 2], 2),
        ([0, 1, 2], None),
        ([0, 0, None], 0),
        ([0, None, None], None),
        ([None, None, None], None),
        ([3], 3),
        ([None], None),
        ([], None),
    ],
)
def test_majority_vote(votes: list[int | None], expected: int | None):
    assert majority_vote(votes) == expected


# --- 3. Evaluation modes (4 generations per task) ---


def test_evaluate_baselines_reasoning_mode_batches_four_generations_per_task():
    tasks = [generate_task(np.random.default_rng(s)) for s in (0, 1)]
    utterances = [
        [
            Utterance(
                speaker=i,
                generation=Generation(
                    token_ids=(1, 2),
                    text=f"Task {t_idx} agent {i + 1} update.",
                    finish_reason="stop",
                    cumulative_logprob=-1.0,
                ),
            )
            for i in range(task.num_agents)
        ]
        for t_idx, task in enumerate(tasks)
    ]

    responses = []
    for task in tasks:
        best = task.options[task.best_option]
        wrong = task.options[(task.best_option + 1) % task.num_options]
        # 3 direct team agents (2 correct, 1 wrong) + 1 full disclosure (correct)
        responses.extend(
            [
                f"Evidence favors {best}.\nFinal choice: {best}",
                f"Evidence favors {wrong}.\nFinal choice: {wrong}",
                f"Overall best is {best}.\nFinal choice: {best}",
                f"All pooled facts point to {best}.\nFinal choice: {best}",
            ]
        )

    backend = _ScriptedBackend(responses)
    results = evaluate_baselines(
        backend,
        tasks,
        utterances,
        mode="reasoning",
        max_tokens=128,
        temperature=0.0,
        seed=7,
    )

    assert len(results) == 8  # 4 per task * 2 tasks
    assert len(backend.generate_calls) == 1
    assert len(backend.generate_calls[0]["prompts"]) == 8
    assert backend.generate_calls[0]["max_tokens"] == 128
    assert backend.generate_calls[0]["temperature"] == 0.0
    assert len(set(backend.generate_calls[0]["seeds"])) == 8
    assert not backend.structured_calls

    # check prompts for task 0
    task0_prompts = [_decode(p) for p in backend.generate_calls[0]["prompts"][:4]]
    for agent_idx in range(3):
        assert f"You are Agent {agent_idx + 1}." in task0_prompts[agent_idx]
        assert "Task 0 agent 1 update." in task0_prompts[agent_idx]
    assert "All private notes collected from the hiring panel:" in task0_prompts[3]
    assert "Discussion so far:" not in task0_prompts[3]

    team_t0 = [r for r in results if r.task == 0 and r.baseline == DIRECT_TEAM]
    full_t0 = [r for r in results if r.task == 0 and r.baseline == FULL_DISCLOSURE]
    assert [r.listener for r in team_t0] == [0, 1, 2]
    assert [r.correct for r in team_t0] == [True, False, True]
    assert len(full_t0) == 1
    assert full_t0[0].listener == -1
    assert full_t0[0].correct is True


def test_evaluate_task_baselines_structured_mode_uses_option_schema():
    task = generate_task(np.random.default_rng(2))
    best = task.options[task.best_option]
    wrong = task.options[(task.best_option + 1) % task.num_options]
    utterances = [
        Utterance(
            speaker=0,
            generation=Generation(
                token_ids=(1,),
                text="Short note.",
                finish_reason="stop",
                cumulative_logprob=-0.5,
            ),
        )
    ]

    backend = _ScriptedBackend(
        [
            json.dumps({"choice": wrong}),
            json.dumps({"choice": best}),
            json.dumps({"choice": best}),
            json.dumps({"choice": best}),
        ]
    )
    results = evaluate_task_baselines(
        backend,
        task,
        utterances,
        task_index=3,
        mode="structured",
        max_tokens=32,
    )

    assert len(results) == 4
    assert not backend.generate_calls
    assert len(backend.structured_calls) == 1
    assert len(backend.structured_calls[0]["prompts"]) == 4
    assert backend.structured_calls[0]["schema"] == choice_schema(task.options)
    assert all(r.task == 3 for r in results)
    assert [r.correct for r in results] == [False, True, True, True]


# --- 4. End-to-end Hydra experiment + Modal + sweep summary integration ---


def test_baselines_experiment_end_to_end(tmp_path: Path, monkeypatch):
    source = tmp_path / "sample"
    output = tmp_path / "baselines"
    source.mkdir()
    output.mkdir()

    tasks = [generate_task(np.random.default_rng(s)) for s in (10, 11)]
    save_tasks(source / "tasks.json", tasks)
    save_metadata(
        source / "metadata.json",
        {
            "model": "sender-model-A",
            "config": {"dialogue": {"rounds": 1, "max_tokens": 160, "budget": 20}},
        },
    )

    draws: list[Draw] = []
    for t_idx, task in enumerate(tasks):
        for speaker in range(task.num_agents):
            draws.append(
                Draw(
                    task=t_idx,
                    kind="dialogue",
                    index=speaker,
                    speaker=speaker,
                    hypothesis=task.briefings[speaker],
                    seed=speaker,
                    prompt_hash="h",
                    generation=Generation(
                        token_ids=(1, 2, 3),
                        text=f"Agent {speaker + 1} dialogue on task {t_idx}.",
                        finish_reason="stop",
                        cumulative_logprob=-1.0,
                    ),
                )
            )
        # estimator draws should be ignored by baselines (only dialogue transcript is used).
        draws.append(
            Draw(
                task=t_idx,
                kind="estimator",
                index=0,
                speaker=-1,
                hypothesis=0,
                seed=99,
                prompt_hash="h",
                generation=Generation(
                    token_ids=(4, 5),
                    text="ESTIMATOR LEAK SHOULD NOT APPEAR",
                    finish_reason="stop",
                    cumulative_logprob=-1.0,
                ),
            )
        )
    save_draws(source / "draws.parquet", draws)

    t0_best = tasks[0].options[tasks[0].best_option]
    t0_wrong = tasks[0].options[(tasks[0].best_option + 1) % tasks[0].num_options]
    t1_best = tasks[1].options[tasks[1].best_option]
    t1_wrong = tasks[1].options[(tasks[1].best_option + 1) % tasks[1].num_options]

    scripted_responses = [
        # task 0: direct team 2/3 correct (majority correct), full disclosure correct
        f"Final choice: {t0_best}",
        f"Final choice: {t0_wrong}",
        f"Final choice: {t0_best}",
        f"Final choice: {t0_best}",
        # task 1: direct team 1/3 correct + 1 unparsed (majority wrong), full disclosure wrong
        f"Final choice: {t1_best}",
        f"Final choice: {t1_wrong}",
        "Unclear response naming nobody.",
        f"Final choice: {t1_wrong}",
    ]
    created_backends: list[_ScriptedBackend] = []

    class FakeVLLMBackend(_ScriptedBackend):
        def __init__(self, **_kwargs):
            super().__init__(scripted_responses)
            created_backends.append(self)

    monkeypatch.setattr(baselines_exp, "VLLMBackend", FakeVLLMBackend)
    monkeypatch.setattr(
        baselines_exp.HydraConfig,
        "get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(output))),
    )

    cfg = OmegaConf.create(
        {
            "draws_dir": str(source),
            "seed": 0,
            "dialogue": {"max_tokens": 160, "budget": None},
            "baselines": {"mode": "reasoning", "max_tokens": 128, "temperature": 0.0},
            "engine": {
                "model": "eval-model-B",
                "max_model_len": 2048,
                "gpu_memory_utilization": 0.6,
                "enforce_eager": True,
                "batch_invariant": False,
            },
        }
    )

    baselines_exp.main.__wrapped__(cfg)

    # confirm estimator draws never leaked into prompts.
    all_prompts = [_decode(p) for p in created_backends[0].generate_calls[0]["prompts"]]
    assert len(all_prompts) == 8
    assert all("ESTIMATOR LEAK" not in p for p in all_prompts)

    dec_df = pl.read_parquet(output / "decisions.parquet")
    sum_df = pl.read_parquet(output / "summary.parquet")
    meta = json.loads((output / "baselines.json").read_text())

    assert dec_df.height == 8
    assert sum_df.height == 4
    assert meta["sender_model"] == "sender-model-A"
    assert meta["model"] == "eval-model-B"
    assert meta["mismatched"] is True
    assert meta["budget"] == 20
    assert meta["mode"] == "reasoning"
    assert meta["num_tasks"] == 2

    team_pooled = meta["pooled"][DIRECT_TEAM]
    full_pooled = meta["pooled"][FULL_DISCLOSURE]
    # task 0 team acc = 2/3, task 1 team acc = 1/3 -> mean = 0.5
    assert team_pooled["accuracy"] == pytest.approx(0.5)
    # task 0 majority correct (True), task 1 majority wrong (False) -> 0.5
    assert team_pooled["majority_accuracy"] == pytest.approx(0.5)
    assert team_pooled["unanimous_accuracy"] == pytest.approx(0.0)
    assert team_pooled["parse_rate"] == pytest.approx(5.0 / 6.0)
    assert team_pooled["mean_regret"] > 0.0
    # full disclosure: task 0 correct (1.0), task 1 wrong (0.0) -> 0.5
    assert full_pooled["accuracy"] == pytest.approx(0.5)
    assert full_pooled["parse_rate"] == pytest.approx(1.0)
    assert full_pooled["mean_regret"] > 0.0


def test_modal_app_supports_baselines_command(monkeypatch):
    class _FakeImage:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: self

    class _FakeApp:
        def __init__(self, _name):
            pass

        def function(self, *args, **kwargs):
            return lambda fn: fn

        def local_entrypoint(self, *args, **kwargs):
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp
    fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **k: object())
    fake_modal.Image = SimpleNamespace(debian_slim=lambda *a, **k: _FakeImage())
    fake_modal.Secret = SimpleNamespace(from_name=lambda *a, **k: object())

    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    monkeypatch.delitem(sys.modules, "modal_app", raising=False)
    modal_app = importlib.import_module("modal_app")

    cmds, pipe_name = modal_app._build_commands(
        "baselines", ["engine.model=Qwen/Qwen3-4B"], run_name="qwen3-4b-main-v2"
    )
    assert pipe_name is None
    assert cmds == [
        [
            *modal_app.COMMANDS["baselines"],
            "draws_dir=outputs/qwen3-4b-main-v2/sample",
            "hydra.run.dir=outputs/qwen3-4b-main-v2/baselines",
            "engine.model=Qwen/Qwen3-4B",
        ]
    ]


def test_structured_mode_refuses_a_temperature_it_cannot_apply():
    """Structured responses decode greedily, so a configured temperature would be written
    into the run metadata without ever reaching the sampler."""
    task = generate_task(np.random.default_rng(0))
    with pytest.raises(ValueError, match="decodes greedily"):
        evaluate_baselines(
            _ExplodingBackend(), [task], [[]], mode="structured", temperature=0.7
        )
    with pytest.raises(ValueError, match="decodes greedily"):
        evaluate_task_baselines(
            _ExplodingBackend(), task, [], mode="structured", temperature=0.7
        )


class _ExplodingBackend:
    def tokenizer(self):
        raise AssertionError("validation must happen before any backend work")

    def generate(self, *args, **kwargs):
        raise AssertionError("validation must happen before any backend work")

    def generate_structured(self, *args, **kwargs):
        raise AssertionError("validation must happen before any backend work")
