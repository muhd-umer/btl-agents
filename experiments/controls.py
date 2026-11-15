from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.controls import batch_invariance_err, replay_err
from btl.env.dialogue import verify_prompts
from btl.lm.backend import VLLMBackend
from btl.metrics.information import (
    reliability_diagram,
    entropy_vs_log_loss,
    null_information,
    posterior_probabilities,
    recovered_information,
    permutation_information,
)
from btl.receivers.exact import ExactDecoder
from btl.records import load_draws, load_tasks, save_metadata

log = logging.getLogger("btl.controls")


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
    decoder = ExactDecoder(backend)
    failures = []

    errors, scores, truths, priors = [], [], [], []
    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        verify_prompts(backend.tokenizer(), task, mine)
        errors.append(replay_err(backend, task, mine))

        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        scores.append(
            decoder.log_likelihoods(task, [d.generation for d in samples], ())
        )
        truths.append(np.array([d.hypothesis for d in samples]))
        priors.append(task.log_prior)

    log_prior = priors[0]
    if not all(np.allclose(p, log_prior) for p in priors):
        raise ValueError(
            "tasks disagree on the hypothesis prior; the controls pool across tasks"
        )
    log_scores = np.concatenate(scores)
    truth = np.concatenate(truths)

    replay = np.concatenate(errors)
    log.info(
        "replay: %d messages, mean %+.3e nats, max |error| %.3e, worst %+.3e",
        replay.size,
        replay.mean(),
        np.abs(replay).max(),
        replay[np.argmax(np.abs(replay))],
    )
    if np.abs(replay).max() > cfg.controls.replay_tolerance:
        failures.append(
            f"replay error {np.abs(replay).max():.3e} exceeds {cfg.controls.replay_tolerance}"
        )

    first = [d for d in draws if d.task == 0 and d.kind == "estimator"][0]
    invariance = batch_invariance_err(backend, tasks[0], first.generation.token_ids)
    log.info(
        "noise floor: repeat err %.3e rel %.3e | one call per hypothesis err %.3e rel %.3e",
        invariance["repeat_err"],
        invariance["repeat_rel_err"],
        invariance["single_err"],
        invariance["single_rel_err"],
    )
    if invariance["repeat_rel_err"] > cfg.controls.rel_err_tolerance:
        failures.append(
            f"repeat relative error {invariance['repeat_rel_err']:.3e} "
            f"exceeds {cfg.controls.rel_err_tolerance}"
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
    if exact_null >= 0.0:
        failures.append(
            f"null information {exact_null:.3f} is not negative; the decoder is not conditioning"
        )

    report = {
        "draws_dir": str(source),
        "model": cfg.engine.model,
        "enforce_eager": cfg.engine.enforce_eager,
        "batch_invariant": cfg.engine.batch_invariant,
        "replay": {
            "messages": int(replay.size),
            "mean_nats": float(replay.mean()),
            "max_abs_nats": float(np.abs(replay).max()),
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
    save_metadata(output / "controls.json", report)
    log.info("wrote %s", output / "controls.json")

    if failures:
        raise RuntimeError("controls failed: " + "; ".join(failures))
    log.info("all controls passed")


if __name__ == "__main__":
    main()
