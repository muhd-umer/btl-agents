from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from rich.console import Console

from btl.env.tasks import generate_task
from btl.receivers.base import fact_matrix
from btl.records import save_frame, save_metadata, save_tasks
import scripts.analyze_unmentioned_facts as uf


def test_reconstruct_stated_facts_recovers_exact_bitmask_and_flags_degenerate_rows():
    task = generate_task(np.random.default_rng(0))
    inc = fact_matrix(task)  # (84, 8)
    n_priv = inc.shape[1]

    expected_sets = [
        set(),
        {2},
        {0, 5},
        {1, 4, 7},
    ]
    naive_rows = []
    for stated_set in expected_sets:
        stated_mask = np.array([f in stated_set for f in range(n_priv)], dtype=bool)
        consistent = ~np.any(stated_mask[None, :] & ~inc, axis=1)
        naive_rows.append(np.where(consistent, 0.0, -np.inf))
    # degenerate all--inf row (e.g. parser hallucinated 4+ facts).
    naive_rows.append(np.full(len(task.hypotheses), -np.inf))

    stated, valid = uf.reconstruct_stated_facts(np.stack(naive_rows), inc)
    assert valid.tolist() == [True, True, True, True, False]
    for row_idx, expected in enumerate(expected_sets):
        got = {f for f in range(n_priv) if stated[row_idx, f]}
        assert got == expected
    assert not stated[4].any()


def test_compute_auroc_handles_perfect_random_ties_and_single_class():
    assert uf.compute_auroc(
        np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1])
    ) == pytest.approx(1.0)
    assert uf.compute_auroc(
        np.array([1, 1, 0, 0]), np.array([0.5, 0.5, 0.5, 0.5])
    ) == pytest.approx(0.5)
    assert uf.compute_auroc(
        np.array([1, 1, 0, 0]), np.array([0.1, 0.2, 0.8, 0.9])
    ) == pytest.approx(0.0)
    assert uf.compute_auroc(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7])) is None
    assert uf.compute_auroc(np.array([0, 0]), np.array([0.1, 0.2])) is None


def test_analyze_run_recovers_unmentioned_facts_and_supports_mismatch_sibling(
    tmp_path: Path, monkeypatch
):
    rng = np.random.default_rng(7)
    tasks = [generate_task(rng), generate_task(rng)]

    main_run = tmp_path / "main-run"
    (main_run / "sample").mkdir(parents=True)
    (main_run / "measure").mkdir(parents=True)
    save_tasks(main_run / "sample" / "tasks.json", tasks)

    rows = []
    mismatch_rows = []
    for t_idx, task in enumerate(tasks):
        inc = fact_matrix(task)
        n_priv = inc.shape[1]
        for s_idx in range(6):
            true_h = (t_idx * 7 + s_idx * 5) % len(task.hypotheses)
            true_priv_indices = np.flatnonzero(inc[true_h])
            # sender explicitly states only the first private fact; the remaining 1-2 are omitted.
            stated_mask = np.zeros(n_priv, dtype=bool)
            stated_mask[true_priv_indices[0]] = True
            consistent = ~np.any(stated_mask[None, :] & ~inc, axis=1)
            naive_ll = np.where(consistent, 0.0, -np.inf).tolist()

            # oracle-sharp exact_decoder identifies the exact true hypothesis -> recovers omitted facts.
            exact_ll = np.full(len(task.hypotheses), -20.0, dtype=float)
            exact_ll[true_h] = 0.0

            # noisy mismatch decoder puts moderate mass on true_h.
            mis_ll = np.full(len(task.hypotheses), -2.0, dtype=float)
            mis_ll[true_h] = 0.0

            for rec, ll in (
                ("naive_literal", naive_ll),
                ("exact_decoder", exact_ll.tolist()),
            ):
                rows.append(
                    {
                        "task": t_idx,
                        "sample": s_idx,
                        "receiver": rec,
                        "hypothesis": true_h,
                        "tokens": 20,
                        "log_likelihoods": ll,
                    }
                )
            mismatch_rows.append(
                {
                    "task": t_idx,
                    "sample": s_idx,
                    "receiver": "exact_decoder",
                    "hypothesis": true_h,
                    "tokens": 20,
                    "log_likelihoods": mis_ll.tolist(),
                }
            )

    save_frame(main_run / "measure" / "likelihoods.parquet", rows)
    save_metadata(
        main_run / "measure" / "metadata.json",
        {"draws_dir": str(main_run / "sample")},
    )

    csv_out = tmp_path / "out" / "unmentioned.csv"
    json_out = tmp_path / "out" / "unmentioned.json"
    buf = Console(record=True, width=200)
    monkeypatch.setattr(uf, "console", buf)

    rc = uf.main(
        [
            "--run-dir",
            str(main_run),
            "--csv",
            str(csv_out),
            "--json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert "Unmentioned Private Fact Recovery" in buf.export_text()

    data = json.loads(json_out.read_text())
    overall = {(r["receiver"], r["calibrated"]): r for r in data["overall"]}

    naive_raw = overall[("naive_literal", False)]
    exact_raw = overall[("exact_decoder", False)]
    assert naive_raw["valid_samples"] == 12
    assert exact_raw["valid_samples"] == 12
    # naive cannot distinguish among unmentioned facts (equal posterior on every unmentioned fact).
    assert naive_raw["auroc"] == pytest.approx(0.5, abs=1e-6)
    assert naive_raw["separation"] == pytest.approx(0.0, abs=1e-6)
    # exact decoder puts ~1.0 on omitted true facts and ~0.0 on absent facts.
    assert exact_raw["mean_p_true"] == pytest.approx(1.0, abs=1e-4)
    assert exact_raw["mean_p_false"] == pytest.approx(0.0, abs=1e-4)
    assert exact_raw["auroc"] == pytest.approx(1.0)
    assert exact_raw["brier_skill"] > 0.99
    assert exact_raw["binary_bits"] > 0.5
    assert ("exact_decoder", True) in overall

    with csv_out.open() as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(data["overall"]) + len(data["by_impact"])
    assert "auroc" in csv_rows[0]
    assert "brier_skill" in csv_rows[0]

    # mismatch run without naive_literal rows auto-discovers sibling naive_literal via draws_dir.
    mismatch_run = tmp_path / "mismatch-run"
    (mismatch_run / "measure").mkdir(parents=True)
    save_frame(mismatch_run / "measure" / "likelihoods.parquet", mismatch_rows)
    save_metadata(
        mismatch_run / "measure" / "metadata.json",
        {"draws_dir": str(main_run / "sample")},
    )
    mis_res = uf.analyze_run(mismatch_run, include_calibrated=False)
    assert len(mis_res["overall"]) == 1
    assert mis_res["overall"][0]["receiver"] == "exact_decoder"
    assert mis_res["overall"][0]["auroc"] == pytest.approx(1.0)
    assert mis_res["overall"][0]["separation"] > 0.0


def test_reconstruction_refuses_scores_that_are_not_a_hard_support():
    """The reconstruction reads naive_literal's 0/-inf support. Handed graded scores it would
    find every hypothesis consistent and silently report that nothing was stated."""
    fact_inc = np.array([[True, False], [False, True], [True, True]])
    graded = np.array([[0.0, -0.5, -2.0]])

    with pytest.raises(ValueError, match="not the 0/-inf support"):
        uf.reconstruct_stated_facts(graded, fact_inc)

    hard = np.array([[0.0, -np.inf, 0.0]])
    stated, valid = uf.reconstruct_stated_facts(hard, fact_inc)
    assert valid[0]
    np.testing.assert_array_equal(stated[0], [True, False])


def test_recovery_is_scored_against_the_non_mention_baseline():
    """Silence about a fact is already evidence against holding it. Scoring recovery against
    the unconditional prior would credit a receiver for that selection effect rather than for
    anything it read off the message."""
    rng = np.random.default_rng(0)
    facts = np.repeat(np.arange(8), 40)
    labels = rng.random(facts.size) < 0.17
    prior = np.full(facts.size, 1.0 / 3.0)

    baseline = uf.conditional_fact_baseline(labels, facts, prior)

    assert baseline.mean() == pytest.approx(0.17, abs=0.05)
    assert baseline.mean() < prior.mean() / 1.5

    # a fact with too few pairs to estimate from keeps the prior rather than a noisy rate
    sparse_facts = np.zeros(uf.MIN_BASELINE_PAIRS - 1, dtype=int)
    sparse_labels = np.ones(sparse_facts.size, dtype=bool)
    kept = uf.conditional_fact_baseline(
        sparse_labels, sparse_facts, np.full(sparse_facts.size, 1.0 / 3.0)
    )
    np.testing.assert_allclose(kept, 1.0 / 3.0)
