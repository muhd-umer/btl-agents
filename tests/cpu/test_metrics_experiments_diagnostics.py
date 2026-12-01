from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf
from rich.console import Console

from btl.env.tasks import generate_task
from btl.metrics.cost import bits_per_token
from btl.metrics.information import (
    entropy_vs_log_loss,
    fit_inverse_temperature,
    is_temperature_scalable,
    loto_temperature_scale,
    null_information,
    posterior_entropy,
    posterior_probabilities,
    priors_match,
    ranking_metrics,
    recovered_information,
    reliability_diagram,
)
from btl.receivers.parse import Literal
from btl.records import save_draws, save_frame, save_metadata, save_tasks
from btl.types import Draw, Generation
import experiments.controls as controls_exp
import experiments.measure as measure_exp
import experiments.paraphrase as paraphrase_exp
import scripts.diagnose_calibration as diag


def _uniform_prior(size: int) -> np.ndarray:
    return np.full(size, -np.log(size), dtype=float)


# --- M1: Additive decomposition when naive_literal rules out samples ---


def test_compute_task_gains_exact_additive_decomposition_on_alive_subset():
    prior = _uniform_prior(4)
    truth = np.array([0, 1, 2, 3])

    # Samples 0, 1 survive naive_literal; samples 2, 3 are ruled out.
    # Make exact & pragmatic behave differently on alive vs ruled-out samples
    # so unmatched form_gain != matched_form_gain.
    naive_scores = np.array(
        [
            [0.0, 0.0, -np.inf, -np.inf],
            [-np.inf, 0.0, 0.0, -np.inf],
            [0.0, 0.0, -np.inf, 0.0],  # rules out truth=2
            [0.0, 0.0, 0.0, -np.inf],  # rules out truth=3
        ]
    )
    pragmatic_scores = np.array(
        [
            [0.0, -1.0, -3.0, -3.0],
            [-3.0, 0.0, -1.0, -3.0],
            [0.0, 0.0, 0.0, 0.0],  # flat on ruled-out samples
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    exact_scores = np.array(
        [
            [0.0, -4.0, -4.0, -4.0],
            [-4.0, 0.0, -4.0, -4.0],
            [-5.0, -5.0, 0.0, -5.0],  # very sharp on ruled-out samples
            [-5.0, -5.0, -5.0, 0.0],
        ]
    )

    scores_by_receiver = {
        "naive_literal": naive_scores,
        "pragmatic_literal": pragmatic_scores,
        "exact_decoder": exact_scores,
    }
    measured = {
        name: recovered_information(sc, truth, prior).bits
        for name, sc in scores_by_receiver.items()
    }

    split = measure_exp.compute_task_gains(scores_by_receiver, measured, truth, prior)

    assert split["alive_samples"] == 2
    assert split["form_gain"] == pytest.approx(
        measured["exact_decoder"] - measured["pragmatic_literal"]
    )
    assert split["matched_form_gain"] != pytest.approx(split["form_gain"])
    assert (
        measured["naive_literal"] + split["pragmatic_gain"] + split["matched_form_gain"]
    ) == pytest.approx(split["matched_exact_bits"])


def test_compute_task_gains_when_all_alive_or_none_alive():
    prior = _uniform_prior(3)
    truth = np.array([0, 1])

    all_alive_scores = {
        "naive_literal": np.array([[0.0, -1.0, -1.0], [-1.0, 0.0, -1.0]]),
        "pragmatic_literal": np.array([[0.0, -2.0, -2.0], [-2.0, 0.0, -2.0]]),
        "exact_decoder": np.array([[0.0, -4.0, -4.0], [-4.0, 0.0, -4.0]]),
    }
    measured = {
        name: recovered_information(sc, truth, prior).bits
        for name, sc in all_alive_scores.items()
    }
    split_all = measure_exp.compute_task_gains(all_alive_scores, measured, truth, prior)
    assert split_all["alive_samples"] == 2
    assert split_all["matched_form_gain"] == pytest.approx(split_all["form_gain"])
    assert split_all["matched_exact_bits"] == pytest.approx(measured["exact_decoder"])

    none_alive_scores = {
        **all_alive_scores,
        "naive_literal": np.full((2, 3), -np.inf),
    }
    measured_none = {**measured, "naive_literal": None}
    split_none = measure_exp.compute_task_gains(
        none_alive_scores, measured_none, truth, prior
    )
    assert split_none["alive_samples"] == 0
    assert split_none["pragmatic_gain"] is None
    assert split_none["matched_form_gain"] is None
    assert split_none["matched_exact_bits"] is None
    assert split_none["form_gain"] == pytest.approx(
        measured["exact_decoder"] - measured["pragmatic_literal"]
    )


# --- M2: Calibrated pooled gains in measure.py and diagnose_calibration.py ---


def test_compute_pooled_gains_records_both_raw_and_calibrated_comparisons():
    pooled = {
        "exact_decoder": {"raw_bits": 2.5, "calibrated_bits": 2.2},
        "pragmatic_literal": {"raw_bits": 1.0, "calibrated_bits": 1.5},
        "naive_literal": {"raw_bits": 0.4, "calibrated_bits": None},
    }
    res = measure_exp.compute_pooled_gains(pooled)
    assert res["raw_form_gain"] == pytest.approx(1.5)
    assert res["exact_raw_minus_pragmatic_cal"] == pytest.approx(1.0)
    assert res["calibrated_form_gain"] == pytest.approx(0.7)

    # Handles None calibrated_bits safely and missing receivers cleanly.
    pooled_uncal = {
        "exact_decoder": {"raw_bits": 2.5, "calibrated_bits": None},
        "pragmatic_literal": {"raw_bits": 1.0, "calibrated_bits": 1.5},
    }
    res_uncal = measure_exp.compute_pooled_gains(pooled_uncal)
    assert res_uncal["raw_form_gain"] == pytest.approx(1.5)
    assert res_uncal["exact_raw_minus_pragmatic_cal"] == pytest.approx(1.0)
    assert res_uncal["calibrated_form_gain"] is None
    assert (
        measure_exp.compute_pooled_gains({"exact_decoder": pooled["exact_decoder"]})
        == {}
    )


def test_diagnose_calibration_audit_measure_reports_both_calibrated_form_gains(
    tmp_path: Path, monkeypatch
):
    rng = np.random.default_rng(1)
    rows = []
    for receiver, scale in (
        ("exact_decoder", 1.5),
        ("pragmatic_literal", 4.0),
        ("naive_literal", 0.0),
    ):
        for task in (0, 1):
            for sample in range(6):
                h = sample % 4
                if receiver == "naive_literal":
                    ll = [0.0, 0.0, -np.inf, -np.inf]
                    if h >= 2:
                        ll = [-np.inf, -np.inf, 0.0, 0.0]
                else:
                    vec = rng.normal(-2.0, 0.3, size=4)
                    vec[h] = 0.0
                    ll = (scale * vec).tolist()
                rows.append(
                    {
                        "task": task,
                        "sample": sample,
                        "receiver": receiver,
                        "hypothesis": h,
                        "tokens": 10,
                        "log_likelihoods": ll,
                    }
                )
    parquet_path = tmp_path / "likelihoods.parquet"
    save_frame(parquet_path, rows)

    buf = Console(record=True, width=200)
    monkeypatch.setattr(diag, "console", buf)
    priors = {0: _uniform_prior(4), 1: _uniform_prior(4)}
    by_name = diag.audit_measure(parquet_path, priors)

    output = buf.export_text()
    assert "exact_raw - prag_cal" in output
    assert "exact_cal - prag_cal" in output
    assert by_name["exact_decoder"]["cal_bits"] is not None
    assert by_name["pragmatic_literal"]["cal_bits"] is not None


# --- M3: controls.py single_rel_err gate and NaN/Inf rejection ---


def test_evaluate_control_gates_enforces_single_rel_err_and_rejects_non_finite():
    good_inv = {
        "repeat_err": 1e-5,
        "repeat_rel_err": 1e-5,
        "single_err": 1e-5,
        "single_rel_err": 1e-5,
    }
    good_replay = np.array([1e-5, -1e-5])
    assert (
        controls_exp.evaluate_control_gates(
            good_replay, good_inv, -0.5, replay_tolerance=1e-2, rel_err_tolerance=1e-2
        )
        == []
    )

    # single_rel_err exceeds tolerance while repeat_rel_err is zero -> must fail.
    bad_single = {**good_inv, "repeat_rel_err": 0.0, "single_rel_err": 5e-2}
    failures = controls_exp.evaluate_control_gates(
        good_replay, bad_single, -0.5, replay_tolerance=1e-2, rel_err_tolerance=1e-2
    )
    assert any("single-call relative error" in f for f in failures)

    # NaN / Inf cannot silently bypass any gate.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        f_replay = controls_exp.evaluate_control_gates(
            np.array([0.0, bad_val]), good_inv, -0.5, 1e-2, 1e-2
        )
        assert f_replay, f"expected replay failure for {bad_val}"

        f_rep = controls_exp.evaluate_control_gates(
            good_replay, {**good_inv, "repeat_rel_err": bad_val}, -0.5, 1e-2, 1e-2
        )
        assert f_rep, f"expected repeat_rel_err failure for {bad_val}"

        f_sgl = controls_exp.evaluate_control_gates(
            good_replay, {**good_inv, "single_rel_err": bad_val}, -0.5, 1e-2, 1e-2
        )
        assert f_sgl, f"expected single_rel_err failure for {bad_val}"

        f_null = controls_exp.evaluate_control_gates(
            good_replay, good_inv, bad_val, 1e-2, 1e-2
        )
        assert f_null, f"expected exact_null failure for {bad_val}"

    # Empty replay fails cleanly.
    assert controls_exp.evaluate_control_gates(np.array([]), good_inv, -0.5, 1e-2, 1e-2)


# --- M4: paraphrase.py mismatched-model check & truncated original exclusion ---


def test_paraphrase_mismatched_model_retokenizes_and_excludes_truncated_originals(
    tmp_path: Path, monkeypatch
):
    source = tmp_path / "sample"
    output = tmp_path / "paraphrase"
    source.mkdir()
    output.mkdir()

    task = generate_task(np.random.default_rng(3))
    save_tasks(source / "tasks.json", [task])
    save_metadata(source / "metadata.json", {"model": "sender-model-A"})

    draws = [
        Draw(
            task=0,
            kind="estimator",
            index=0,
            speaker=0,
            hypothesis=0,
            seed=0,
            prompt_hash="stale-sender-hash",
            generation=Generation(
                token_ids=(901, 902),
                text="ok",
                finish_reason="stop",
                cumulative_logprob=-1.0,
            ),
        ),
        Draw(
            task=0,
            kind="estimator",
            index=1,
            speaker=0,
            hypothesis=1,
            seed=1,
            prompt_hash="stale-sender-hash",
            generation=Generation(
                token_ids=(903, 904),
                text="cut",
                finish_reason="length",
                cumulative_logprob=-1.0,
            ),
        ),
    ]
    save_draws(source / "draws.parquet", draws)

    seen_spans: list[list[int]] = []
    validate_called = False

    class FakeTokenizer:
        eos_token_id = 777

        def apply_chat_template(self, messages, **_kwargs):
            return [1, 2, len(messages[0]["content"])]

        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(ch) for ch in text]

    class FakeBackend:
        def __init__(self, **_kwargs):
            self._tok = FakeTokenizer()

        def tokenizer(self):
            return self._tok

        def score(self, prefixes, spans):
            seen_spans.extend(spans)
            return [-float(len(s) + (i % 5)) for i, s in enumerate(spans)]

    class FakeParser:
        name = "fake_parser"

        def __init__(self, _backend, threshold: float = 0.5):
            pass

        def parse(self, _task, texts):
            return [
                Literal(facts=(True,), recommendation=0, stances=(1,)) for _ in texts
            ]

    def fake_validate(*_args, **_kwargs):
        nonlocal validate_called
        validate_called = True

    def fake_paraphrase(
        _backend, _task, originals, *_args, condition="fluent", **_kwargs
    ):
        # Return identical text for fluent (despite disjoint raw token_ids) and different
        # text for flat so mismatched-mode Jaccard divergence is verified in decoder space.
        return [
            Generation(
                token_ids=(11, 12),
                text=o.text if condition == "fluent" else "rewritten",
                finish_reason="stop",
                cumulative_logprob=-1.0,
            )
            for o in originals
        ]

    monkeypatch.setattr(paraphrase_exp, "VLLMBackend", FakeBackend)
    monkeypatch.setattr(paraphrase_exp, "LiteralParser", FakeParser)
    monkeypatch.setattr(paraphrase_exp, "validate_prompts", fake_validate)
    monkeypatch.setattr(paraphrase_exp, "paraphrase", fake_paraphrase)
    monkeypatch.setattr(
        paraphrase_exp.HydraConfig,
        "get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(output))),
    )

    cfg = OmegaConf.create(
        {
            "draws_dir": str(source),
            "seed": 0,
            "engine": {
                "model": "decoder-model-B",
                "max_model_len": 1024,
                "gpu_memory_utilization": 0.9,
                "enforce_eager": True,
                "batch_invariant": False,
            },
            "parser": {"threshold": 0.5},
            "dialogue": {"max_tokens": 64, "budget": None},
            "paraphrase": {"temperature": 0.0},
        }
    )

    paraphrase_exp.main.__wrapped__(cfg)

    assert not validate_called
    # Original message 0 ("ok", stop) was retokenized with EOS=777, not raw (901, 902).
    assert [ord("o"), ord("k"), 777] in seen_spans
    assert [901, 902] not in seen_spans
    # Original message 1 ("cut", length) was retokenized without EOS.
    assert [ord("c"), ord("u"), ord("t")] in seen_spans

    frame = pl.read_parquet(output / "paraphrase.parquet")
    assert frame["kept"].to_list() == [True, False]
    # Identical text under mismatched tokenizers must have 0.0 divergence after retokenization.
    assert frame["fluent_divergence"][0] == pytest.approx(0.0)
    assert frame["flat_divergence"][0] > 0.0

    meta = json.loads((output / "paraphrase.json").read_text())
    assert meta["sender_model"] == "sender-model-A"
    assert meta["model"] == "decoder-model-B"
    assert meta["mismatched"] is True
    assert meta["pooled"]["kept"] == 1


# --- M5: LOTO temperature scaling edge cases ---


def test_temperature_scaling_guards_empty_and_single_sample_inputs():
    prior = _uniform_prior(4)

    assert not is_temperature_scalable(np.empty((0, 4)))
    assert not is_temperature_scalable(np.empty((0, 0)))
    assert not is_temperature_scalable(np.array([0.0, -1.0]))
    assert not is_temperature_scalable(
        np.array([[0.0, -1.0, -2.0, -3.0]])
    )  # < 2 samples
    assert not is_temperature_scalable(np.array([[0.0], [-1.0]]))  # < 2 hypotheses
    assert not is_temperature_scalable(np.zeros((4, 4)))
    assert not is_temperature_scalable(np.array([[0.0, np.nan], [0.0, -1.0]]))
    assert is_temperature_scalable(np.array([[0.0, -1.0], [-1.0, 0.0]]))

    empty_scores = np.empty((0, 4))
    empty_truth = np.empty((0,), dtype=int)
    empty_groups = np.empty((0,), dtype=int)
    with pytest.raises(ValueError, match="at least one sample"):
        fit_inverse_temperature(empty_scores, empty_truth, prior)
    with pytest.raises(ValueError, match="at least one sample"):
        loto_temperature_scale(empty_scores, empty_truth, prior, empty_groups)

    # Single-sample block in diagnose_calibration skips LOTO calibration cleanly.
    rec = diag.summarize_block(
        "exact_decoder",
        np.array([0]),
        np.array([[0.0, -1.0, -2.0, -3.0]]),
        np.array([0]),
        prior,
    )
    assert rec["cal_bits"] is None
    assert rec["beta_mean"] is None


# --- M6: Empty kept == True subset in diagnose_calibration.audit_paraphrase ---


def test_audit_paraphrase_warns_and_skips_when_zero_kept(tmp_path: Path, monkeypatch):
    rows = [
        {
            "task": 0,
            "sample": i,
            "hypothesis": i % 3,
            "kept": False,
            "original_text": "orig",
            "original_log_likelihoods": [0.0, -1.0, -2.0],
            "fluent_text": "flu",
            "fluent_log_likelihoods": [0.0, -0.5, -1.5],
            "flat_text": "flat",
            "flat_log_likelihoods": [-0.2, -0.2, -0.3],
        }
        for i in range(4)
    ]
    path = tmp_path / "paraphrase.parquet"
    save_frame(path, rows)

    buf = Console(record=True, width=200)
    monkeypatch.setattr(diag, "console", buf)
    diag.audit_paraphrase(path, {0: _uniform_prior(3)})

    output = buf.export_text()
    assert (
        "skipping Paraphrase (kept == True (literal-preserving)): 0 messages" in output
    )
    assert "Paraphrase (all messages (unfiltered))" in output


# --- M7: Empty inputs, degenerate all--inf rows, and strict JSON sanitization ---


def test_metrics_reject_empty_inputs_without_nan():
    prior = _uniform_prior(3)
    empty_2d = np.empty((0, 3))
    empty_idx = np.empty((0,), dtype=int)

    with pytest.raises(ValueError):
        recovered_information(empty_2d, empty_idx, prior)
    with pytest.raises(ValueError):
        posterior_probabilities(empty_2d, prior)
    with pytest.raises(ValueError):
        posterior_entropy(empty_2d, prior)
    with pytest.raises(ValueError):
        entropy_vs_log_loss(empty_2d, empty_idx, prior)
    with pytest.raises(ValueError):
        null_information(empty_2d, prior)
    with pytest.raises(ValueError):
        ranking_metrics(empty_2d, empty_idx)
    with pytest.raises(ValueError):
        reliability_diagram(np.array([]), np.array([], dtype=bool))
    with pytest.raises(ValueError):
        bits_per_token(1.0, np.array([]))


def test_degenerate_all_neg_inf_rows_avoid_nan_and_warnings():
    prior = _uniform_prior(3)
    scores = np.array(
        [
            [0.0, -1.0, -2.0],
            [-np.inf, -np.inf, -np.inf],
        ]
    )
    truth = np.array([0, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        probs = posterior_probabilities(scores, prior)
        ent = posterior_entropy(scores, prior)
        mean_ent, log_loss = entropy_vs_log_loss(scores, truth, prior)
        null_bits = null_information(scores, prior)

    assert not np.any(np.isnan(probs))
    np.testing.assert_allclose(probs[1], [0.0, 0.0, 0.0])
    assert np.isclose(probs[0].sum(), 1.0)
    assert np.all(np.isfinite(ent))
    assert ent[1] == 0.0
    assert np.isfinite(mean_ent)
    assert log_loss == float("inf")
    assert null_bits == float("-inf")


def test_controls_sanitize_for_json_converts_empty_reliability_bins_to_null():
    curve = reliability_diagram(
        np.array([0.05, 0.95]), np.array([False, True]), bins=10
    )
    # reliability_diagram itself stays backwards-compatible with NaN for empty bins.
    assert any(math.isnan(v) for v in curve["predicted"])
    assert any(math.isnan(v) for v in curve["observed"])

    sanitized = controls_exp.sanitize_for_json(
        {"reliability": curve, "bad": float("-inf")}
    )
    encoded = json.dumps(sanitized, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["bad"] is None
    assert decoded["reliability"]["predicted"][1] is None
    assert decoded["reliability"]["observed"][1] is None
    assert decoded["reliability"]["ece"] == pytest.approx(curve["ece"])


# --- M8: priors_match shape check before np.allclose ---


def test_priors_match_handles_different_hypothesis_counts_without_broadcast_error():
    p4 = _uniform_prior(4)
    p6 = _uniform_prior(6)

    assert not priors_match([])
    assert priors_match([p4])
    assert priors_match([p4, p4.copy()])
    assert not priors_match([p4, p6])
    assert not priors_match(
        [p4, np.array([np.log(0.7), np.log(0.1), np.log(0.1), np.log(0.1)])]
    )


def test_diagnose_calibration_rejects_mismatched_prior_shapes_cleanly(tmp_path: Path):
    rows = [
        {
            "task": 0,
            "sample": 0,
            "receiver": "exact_decoder",
            "hypothesis": 0,
            "tokens": 5,
            "log_likelihoods": [0.0, -1.0, -2.0],
        }
    ]
    path = tmp_path / "likelihoods.parquet"
    save_frame(path, rows)

    with pytest.raises(ValueError, match="tasks disagree on \\|H\\|"):
        diag.audit_measure(path, {0: _uniform_prior(3), 1: _uniform_prior(5)})

    para_rows = [
        {
            "task": 0,
            "sample": 0,
            "hypothesis": 0,
            "kept": True,
            "original_log_likelihoods": [0.0, -1.0, -2.0],
            "fluent_log_likelihoods": [0.0, -1.0, -2.0],
            "flat_log_likelihoods": [0.0, -1.0, -2.0],
        }
    ]
    para_path = tmp_path / "paraphrase.parquet"
    save_frame(para_path, para_rows)

    with pytest.raises(ValueError, match="tasks disagree on \\|H\\|"):
        diag.audit_paraphrase(para_path, {0: _uniform_prior(3), 1: _uniform_prior(5)})


# --- M9: bits_per_token denominator uses surviving (alive) sample lengths ---


def test_score_receiver_bits_uses_alive_lengths_for_bits_per_token():
    prior = _uniform_prior(4)
    truth = np.array([0, 1, 2])
    # Samples 0 and 1 survive (length 10 each -> mean 10); sample 2 is ruled out (length 100).
    scores = np.array(
        [
            [0.0, -60.0, -60.0, -60.0],
            [-60.0, 0.0, -60.0, -60.0],
            [0.0, 0.0, -np.inf, 0.0],
        ]
    )
    lengths = np.array([10, 10, 100])

    bits, ruled_out, bpt = measure_exp.score_receiver_bits(
        scores, truth, prior, lengths
    )
    assert bits == pytest.approx(2.0, abs=1e-6)
    assert ruled_out == pytest.approx(1.0 / 3.0)
    # Must divide by mean(lengths[alive]) = 10.0, NOT mean(lengths) = 40.0.
    assert bpt == pytest.approx(2.0 / 10.0, abs=1e-6)

    # All ruled out returns (None, 1.0, None) without raising.
    all_dead = np.full((3, 4), -np.inf)
    assert measure_exp.score_receiver_bits(all_dead, truth, prior, lengths) == (
        None,
        1.0,
        None,
    )
