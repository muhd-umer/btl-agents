from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from btl.controls import batch_invariance_err
from btl.lm.backend import VLLMBackend, enable_batch_invariance
from btl.records import load_frame, save_frame
from btl.types import Fact, Observation, Scene, Task, Vocabulary


# --- ENV-01 & ENV-05: btl.lm.backend ---


def test_enable_batch_invariance_raises_when_vllm_imported_without_env(monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setitem(sys.modules, "vllm", object())

    with pytest.raises(RuntimeError, match="already imported"):
        enable_batch_invariance()


def test_enable_batch_invariance_is_idempotent_once_set(monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.delitem(sys.modules, "vllm", raising=False)

    enable_batch_invariance()
    assert sys.modules.get("vllm") is None

    monkeypatch.setitem(sys.modules, "vllm", object())
    # Repeated calls succeed even after vllm is in sys.modules.
    enable_batch_invariance()


def _fake_vllm_backend(
    gen_config_eos=None,
    tokenizer_eos=None,
) -> VLLMBackend:
    backend = object.__new__(VLLMBackend)

    def _forbidden_generate(*args, **kwargs):
        raise AssertionError("_llm.generate should not be invoked on empty batches")

    backend._llm = SimpleNamespace(
        generate=_forbidden_generate,
        llm_engine=SimpleNamespace(
            model_config=SimpleNamespace(
                try_get_generation_config=lambda: (
                    {} if gen_config_eos is None else {"eos_token_id": gen_config_eos}
                )
            )
        ),
    )
    backend._tokenizer = SimpleNamespace(eos_token_id=tokenizer_eos)
    return backend


def test_vllm_backend_empty_batch_short_circuits_and_validates_lengths(monkeypatch):
    # Ensure vllm is not importable to confirm empty batches return before importing vllm.
    monkeypatch.setitem(sys.modules, "vllm", None)
    backend = _fake_vllm_backend()

    assert backend.generate([], max_tokens=16, seeds=[]) == []
    assert (
        backend.generate_structured([], max_tokens=16, schema={"type": "object"}) == []
    )
    assert backend.score([], []) == []

    with pytest.raises(ValueError, match="0 prompts but 1 seeds"):
        backend.generate([], max_tokens=16, seeds=[0])
    with pytest.raises(ValueError, match="1 prompts but 0 seeds"):
        backend.generate([[1, 2]], max_tokens=16, seeds=[])
    with pytest.raises(ValueError, match="0 prefixes but 1 spans"):
        backend.score([], [[1]])
    with pytest.raises(ValueError, match="1 prefixes but 0 spans"):
        backend.score([[1]], [])


@pytest.mark.parametrize(
    ("gen_config_eos", "tokenizer_eos", "expected"),
    [
        (10, 20, {10, 20}),
        ([10, 11], 20, {10, 11, 20}),
        ((10, 11), (20, 21), {10, 11, 20, 21}),
        (None, [30, 31], {30, 31}),
        ((40,), None, {40}),
    ],
)
def test_vllm_backend_stop_token_ids_normalizes_scalars_lists_and_tuples(
    gen_config_eos, tokenizer_eos, expected
):
    backend = _fake_vllm_backend(
        gen_config_eos=gen_config_eos,
        tokenizer_eos=tokenizer_eos,
    )
    ids = backend.stop_token_ids()
    assert ids == expected
    assert all(type(token_id) is int for token_id in ids)


def test_vllm_backend_stop_token_ids_raises_when_empty():
    backend = _fake_vllm_backend(gen_config_eos=(), tokenizer_eos=None)
    with pytest.raises(RuntimeError, match="no stop token ids"):
        backend.stop_token_ids()


# --- ENV-03: btl.controls.batch_invariance_err ---


class _DummyTokenizer:
    def apply_chat_template(self, messages, **_kwargs):
        text = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
        return [ord(ch) for ch in text]


def _make_task(num_hypotheses: int) -> Task:
    scene = Scene(
        name="mini",
        preamble="Pick one.",
        option_names=("A", "B"),
        observations=(Observation("{a} is good.", 1.0),),
        options_heading="Options:",
        shared_heading="Shared:",
        briefing_heading="Private:",
        sender_instruction="Speak.",
        vocabulary=Vocabulary(
            speaker_noun="speaker",
            group_noun="group",
            option_noun="option",
            options_noun="options",
            choice_noun="choice",
        ),
    )
    facts = tuple(Fact(f"Fact {i}", (1.0, 0.0)) for i in range(max(num_hypotheses, 1)))
    hypotheses = tuple((i,) for i in range(num_hypotheses))
    return Task(
        scene=scene,
        options=("A", "B"),
        facts=facts,
        shared=(),
        hypotheses=hypotheses,
        briefings=(0,),
        best_option=0,
    )


def test_batch_invariance_err_reports_exact_pairwise_relative_error():
    base = [-5.0, -6.0, -7.0]
    repeat_diffs = [0.0, +0.009, -0.009]
    single_diffs = [+0.004, -0.006, +0.002]
    calls = {"batch": 0, "single": 0}

    class _FakeBackend:
        def tokenizer(self):
            return _DummyTokenizer()

        def score(self, prefixes, spans):
            if len(prefixes) > 1:
                idx = calls["batch"]
                calls["batch"] += 1
                if idx == 0:
                    return list(base)
                return [b + d for b, d in zip(base, repeat_diffs)]
            idx = calls["single"]
            calls["single"] += 1
            return [base[idx] + single_diffs[idx]]

    task = _make_task(3)
    result = batch_invariance_err(_FakeBackend(), task, span_ids=[1, 2, 3])
    assert result["repeat_err"] == pytest.approx(0.009)
    assert result["repeat_rel_err"] == pytest.approx(0.018)
    assert result["single_err"] == pytest.approx(0.006)
    assert result["single_rel_err"] == pytest.approx(0.010)


def test_batch_invariance_err_handles_single_and_empty_hypotheses():
    class _SingleBackend:
        def __init__(self):
            self.n = 0

        def tokenizer(self):
            return _DummyTokenizer()

        def score(self, prefixes, spans):
            if not prefixes:
                return []
            self.n += 1
            return [-3.0 + 0.005 * self.n]

    one = batch_invariance_err(_SingleBackend(), _make_task(1), span_ids=[1, 2])
    assert one["repeat_err"] == pytest.approx(0.005)
    assert one["repeat_rel_err"] == pytest.approx(0.0)
    assert one["single_err"] == pytest.approx(0.010)
    assert one["single_rel_err"] == pytest.approx(0.0)

    zero = batch_invariance_err(_SingleBackend(), _make_task(0), span_ids=[1, 2])
    assert zero == {
        "repeat_err": 0.0,
        "repeat_rel_err": 0.0,
        "single_err": 0.0,
        "single_rel_err": 0.0,
    }


# --- ENV-04: btl.records.save_frame ---


def test_save_frame_infers_schema_across_all_rows(tmp_path: Path):
    rows = [{"idx": i, "late_float": None, "int_then_float": i} for i in range(105)]
    rows.extend(
        [
            {"idx": 105, "late_float": 1.25, "int_then_float": 105.5},
            {"idx": 106, "late_float": -3.75, "int_then_float": 106.25},
        ]
    )

    path = tmp_path / "metrics.parquet"
    save_frame(path, rows)
    loaded = load_frame(path)

    assert loaded.height == 107
    assert loaded["late_float"].to_list()[:105] == [None] * 105
    assert loaded["late_float"].to_list()[105:] == pytest.approx([1.25, -3.75])
    assert loaded["int_then_float"].to_list()[105:] == pytest.approx([105.5, 106.25])


# --- ENV-06: modal_app._build_commands ---


def _import_modal_app(monkeypatch):
    """Import modal_app with a lightweight stub for the modal SDK (no remote calls)."""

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
    return importlib.import_module("modal_app")


@pytest.mark.parametrize("cmd", ["pipeline", "resume"])
@pytest.mark.parametrize(
    "bad_arg",
    [
        "hydra.run.dir=outputs/other",
        "+hydra.run.dir=outputs/other",
        "++hydra.run.dir=outputs/other",
        "draws_dir=outputs/other/sample",
        "+draws_dir=outputs/other/sample",
        "++draws_dir=outputs/other/sample",
    ],
)
def test_modal_app_pipeline_and_resume_reject_managed_overrides(
    monkeypatch, cmd, bad_arg
):
    modal_app = _import_modal_app(monkeypatch)
    with pytest.raises(SystemExit, match="hydra.run.dir or draws_dir"):
        modal_app._build_commands(cmd, [bad_arg], run_name="run1")


def test_modal_app_standalone_experiment_commands_apply_run_name_defaults(monkeypatch):
    modal_app = _import_modal_app(monkeypatch)

    sample_cmds, pipe_name = modal_app._build_commands(
        "sample", ["num_tasks=4"], run_name="exp1"
    )
    assert pipe_name is None
    assert sample_cmds == [
        [
            *modal_app.COMMANDS["sample"],
            "hydra.run.dir=outputs/exp1/sample",
            "num_tasks=4",
        ]
    ]

    for cmd in ("controls", "measure", "paraphrase"):
        cmds, pipe_name = modal_app._build_commands(
            cmd, ["engine.model=foo"], run_name="exp1"
        )
        assert pipe_name is None
        assert cmds == [
            [
                *modal_app.COMMANDS[cmd],
                "draws_dir=outputs/exp1/sample",
                f"hydra.run.dir=outputs/exp1/{cmd}",
                "engine.model=foo",
            ]
        ]

    # Explicit overrides (including +/++ prefixes) are respected instead of duplicated.
    cmds, _ = modal_app._build_commands(
        "measure",
        ["+draws_dir=outputs/custom/sample", "++hydra.run.dir=outputs/custom/measure"],
        run_name="exp1",
    )
    assert cmds == [
        [
            *modal_app.COMMANDS["measure"],
            "+draws_dir=outputs/custom/sample",
            "++hydra.run.dir=outputs/custom/measure",
        ]
    ]


@pytest.mark.parametrize("cmd", ["check-deps", "test-cpu", "test-gpu", "test"])
def test_modal_app_non_experiment_commands_reject_run_name(monkeypatch, cmd):
    modal_app = _import_modal_app(monkeypatch)
    with pytest.raises(SystemExit, match="--run-name"):
        modal_app._build_commands(cmd, [], run_name="exp1")

    cmds, pipe_name = modal_app._build_commands(cmd, [], run_name="")
    assert pipe_name is None
    assert cmds == [modal_app.COMMANDS[cmd]]


def test_modal_app_pipeline_and_resume_build_stage_commands(monkeypatch):
    modal_app = _import_modal_app(monkeypatch)

    pipeline_cmds, pipe_name = modal_app._build_commands(
        "pipeline", ["engine.model=foo"], run_name="exp2"
    )
    assert pipe_name == "exp2"
    assert len(pipeline_cmds) == 4
    assert pipeline_cmds[0][-2:] == [
        "hydra.run.dir=outputs/exp2/sample",
        "engine.model=foo",
    ]
    assert pipeline_cmds[1][-3:] == [
        "draws_dir=outputs/exp2/sample",
        "hydra.run.dir=outputs/exp2/controls",
        "engine.model=foo",
    ]

    resume_cmds, resume_name = modal_app._build_commands(
        "resume", ["engine.model=foo"], run_name="exp2"
    )
    assert resume_name == "exp2"
    assert resume_cmds == pipeline_cmds[1:]

    with pytest.raises(SystemExit, match="--run-name is required"):
        modal_app._build_commands("resume", [], run_name="")
