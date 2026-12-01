from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.controls import batch_invariance_err, replay_err
from btl.env.dialogue import validate_prompts
from btl.lm.backend import VLLMBackend
from btl.metrics.information import (
    reliability_diagram,
    entropy_vs_log_loss,
    null_information,
    posterior_probabilities,
    priors_match,
    recovered_information,
    permutation_information,
)
from btl.receivers.exact import ExactDecoder
from btl.records import load_draws, load_tasks, save_metadata

log = logging.getLogger("btl.controls")


def evaluate_control_gates(
    replay: np.ndarray,
    invariance: dict[str, float],
    exact_null: float,
    replay_tolerance: float,
    rel_err_tolerance: float,
) -> list[str]:
    """Validate control metrics against tolerances, rejecting NaN/Inf values."""
    failures: list[str] = []
    if replay.size == 0 or not np.all(np.isfinite(replay)):
        failures.append("replay errors are empty or contain non-finite values")
    else:
        max_replay = float(np.abs(replay).max())
        if max_replay > replay_tolerance:
            failures.append(f"replay error {max_replay:.3e} exceeds {replay_tolerance}")

    repeat_rel_err = invariance["repeat_rel_err"]
    if not np.isfinite(repeat_rel_err):
        failures.append(f"repeat relative error is non-finite ({repeat_rel_err})")
    elif repeat_rel_err > rel_err_tolerance:
        failures.append(
            f"repeat relative error {repeat_rel_err:.3e} exceeds {rel_err_tolerance}"
        )

    single_rel_err = invariance["single_rel_err"]
    if not np.isfinite(single_rel_err):
        failures.append(f"single-call relative error is non-finite ({single_rel_err})")
    elif single_rel_err > rel_err_tolerance:
        failures.append(
            f"single-call relative error {single_rel_err:.3e} exceeds {rel_err_tolerance}"
        )

    if not np.isfinite(exact_null):
        failures.append(f"null information is non-finite ({exact_null})")
    elif exact_null >= 0.0:
        failures.append(
            f"null information {exact_null:.3f} is not negative; the decoder is not conditioning"
        )
    return failures


def sanitize_for_json(value):
    """Replace non-finite floats (NaN/Inf) with None so output is valid RFC 8259 JSON."""
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, dict):
        return {k: sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_for_json(v) for v in value]
    if isinstance(value, tuple):
        return [sanitize_for_json(v) for v in value]
    return value


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.draws_dir is None:
        raise ValueError(
            "draws_dir is required; point it at an output directory written by experiments/sample.py"
        )
    source = Path(cfg.draws_dir)
    output = Path(HydraConfig.get().runtime.output_dir)

    tasks = load_tasks(source / "tasks.json")
    draws = load_draws(source / "draws.parquet")
    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )
    decoder = ExactDecoder(backend, budget=cfg.dialogue.budget)

    errors, scores, truths, priors = [], [], [], []
    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        validate_prompts(backend.tokenizer(), task, mine, budget=cfg.dialogue.budget)
        errors.append(replay_err(backend, task, mine, budget=cfg.dialogue.budget))

        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        scores.append(
            decoder.log_likelihoods(task, [d.generation for d in samples], ())
        )
        truths.append(np.array([d.hypothesis for d in samples]))
        priors.append(task.log_prior)

    if not priors_match(priors):
        raise ValueError(
            "tasks disagree on the hypothesis prior; the controls pool across tasks"
        )
    log_prior = priors[0]
    log_scores = np.concatenate(scores)
    truth = np.concatenate(truths)

    replay = np.concatenate(errors)
    log.info(
        "replay: %d messages, mean %+.3e nats, max |error| %.3e, worst %+.3e",
        replay.size,
        replay.mean() if replay.size else float("nan"),
        np.abs(replay).max() if replay.size else float("nan"),
        replay[np.argmax(np.abs(replay))] if replay.size else float("nan"),
    )

    first = [d for d in draws if d.task == 0 and d.kind == "estimator"][0]
    invariance = batch_invariance_err(
        backend, tasks[0], first.generation.token_ids, budget=cfg.dialogue.budget
    )
    log.info(
        "noise floor: repeat err %.3e rel %.3e | one call per hypothesis err %.3e rel %.3e",
        invariance["repeat_err"],
        invariance["repeat_rel_err"],
        invariance["single_err"],
        invariance["single_rel_err"],
    )

    recovered = recovered_information(log_scores, truth, log_prior)
    mean_entropy, log_loss = entropy_vs_log_loss(log_scores, truth, log_prior)
    log.info(
        "entropy vs log loss: entropy %.3f bits, log loss %.3f bits (gap %+.3f)",
        mean_entropy,
        log_loss,
        log_loss - mean_entropy,
    )

    posterior = posterior_probabilities(log_scores, log_prior)
    outcomes = np.zeros_like(posterior, dtype=bool)
    outcomes[np.arange(len(truth)), truth] = True
    curve = reliability_diagram(
        posterior.ravel(), outcomes.ravel(), bins=cfg.controls.calibration_bins
    )
    log.info(
        "reliability: expected calibration error %.4f over %d pairs",
        curve["ece"],
        posterior.size,
    )
    for predicted, observed, count in zip(
        curve["predicted"], curve["observed"], curve["counts"]
    ):
        if count:
            log.info(
                "  predicted %.3f  observed %.3f  n=%d", predicted, observed, count
            )

    exact_null = null_information(log_scores, log_prior)
    permuted = permutation_information(
        log_scores, truth, log_prior, np.random.default_rng(cfg.seed)
    )
    log.info(
        "permutation null: %.3f bits sampled, %.3f bits exact (-E[KL(prior||posterior)]), against %.3f bits paired",
        permuted.bits,
        exact_null,
        recovered.bits,
    )
    failures = evaluate_control_gates(
        replay=replay,
        invariance=invariance,
        exact_null=exact_null,
        replay_tolerance=cfg.controls.replay_tolerance,
        rel_err_tolerance=cfg.controls.rel_err_tolerance,
    )

    report = {
        "draws_dir": str(source),
        "model": cfg.engine.model,
        "enforce_eager": cfg.engine.enforce_eager,
        "batch_invariant": cfg.engine.batch_invariant,
        "replay": {
            "messages": int(replay.size),
            "mean_nats": float(replay.mean()) if replay.size else None,
            "max_abs_nats": float(np.abs(replay).max()) if replay.size else None,
        },
        "noise_floor_nats": invariance,
        "information_bits": recovered.bits,
        "entropy_vs_log_loss_bits": {
            "posterior_entropy": mean_entropy,
            "log_loss": log_loss,
        },
        "reliability": curve,
        "null_bits": {
            "exact": exact_null,
            "permutation": permuted.bits,
        },
        "failures": failures,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    save_metadata(output / "controls.json", sanitize_for_json(report))
    log.info("wrote %s", output / "controls.json")

    if failures:
        raise RuntimeError("controls failed: " + "; ".join(failures))
    log.info("all controls passed")


if __name__ == "__main__":
    main()
