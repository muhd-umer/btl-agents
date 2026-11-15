from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.controls import batch_invariance_err
from btl.env.dialogue import draws_to_utterances, verify_prompts
from btl.inference.beliefs import speaker_posteriors
from btl.inference.posterior import DegeneratePosterior, decisions
from btl.lm.backend import VLLMBackend
from btl.metrics.cost import bits_per_token
from btl.metrics.information import gains, recovered_information
from btl.receivers.exact import ExactDecoder
from btl.receivers.parse import build_parser
from btl.receivers.naive import NaiveLiteral
from btl.receivers.pragmatic import PragmaticLiteral
from btl.records import load_draws, load_tasks, save_frame, save_metadata

log = logging.getLogger("btl.measure")


def build_receivers(cfg: DictConfig, backend: VLLMBackend) -> dict:
    options = cfg.get(cfg.parser)
    parser = build_parser(
        cfg.parser,
        backend,
        **(OmegaConf.to_container(options, resolve=True) if options else {}),
    )
    available = {
        "naive_literal": lambda: NaiveLiteral(parser),
        "exact_decoder": lambda: ExactDecoder(backend),
        "pragmatic_literal": lambda: PragmaticLiteral(
            backend,
            parser,
            max_tokens=cfg.dialogue.max_tokens,
            samples=cfg.pragmatic.samples,
            smoothing=cfg.pragmatic.smoothing,
            seed=cfg.seed,
        ),
    }
    unknown = set(cfg.receivers) - set(available)
    if unknown:
        raise ValueError(
            f"unknown receivers {sorted(unknown)}; choose from {sorted(available)}"
        )
    return {name: available[name]() for name in cfg.receivers}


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
    log.info("scoring %d draws over %d tasks from %s", len(draws), len(tasks), source)

    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )
    receivers = build_receivers(cfg, backend)

    probe = next(d for d in draws if d.kind == "estimator")
    noise_floor = batch_invariance_err(
        backend, tasks[probe.task], probe.generation.token_ids
    )
    log.info(
        "noise floor: repeat rel err %.3e nats, one call per hypothesis %.3e nats",
        noise_floor["repeat_rel_err"],
        noise_floor["single_rel_err"],
    )

    likelihood_rows, decision_rows, summary_rows = [], [], []
    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        verify_prompts(backend.tokenizer(), task, mine)
        utterances = draws_to_utterances(mine)
        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        truth = np.array([d.hypothesis for d in samples])
        lengths = np.array([d.generation.tokens for d in samples])

        uninformed = decisions(
            task, {i: np.exp(task.log_prior) for i in range(task.num_agents)}
        )
        prior_accuracy = float(
            np.mean([option == task.best_option for option in uninformed])
        )
        summary_rows.append(
            {
                "task": index,
                "receiver": "prior_only",
                "bits": 0.0,
                "ruled_out": 0.0,
                "bits_per_token": 0.0,
                "mean_message_tokens": float(np.mean(lengths)),
                "accuracy": prior_accuracy,
                "posterior_collapsed": False,
            }
        )
        log.info(
            "task %d  %-18s accuracy %.2f  (uninformed floor)",
            index,
            "prior_only",
            prior_accuracy,
        )

        measured = {}
        for name, receiver in receivers.items():
            log_scores = receiver.log_likelihoods(
                task, [d.generation for d in samples], ()
            )
            for row, draw in enumerate(samples):
                likelihood_rows.append(
                    {
                        "task": index,
                        "sample": draw.index,
                        "receiver": name,
                        "hypothesis": draw.hypothesis,
                        "tokens": draw.generation.tokens,
                        "log_likelihoods": log_scores[row].tolist(),
                    }
                )

            information = recovered_information(log_scores, truth, task.log_prior)
            measured[name] = information.bits

            try:
                posteriors = speaker_posteriors(task, receiver, utterances)
                chosen = decisions(task, posteriors)
                accuracy = float(
                    np.mean([option == task.best_option for option in chosen])
                )
                collapsed = False
            except DegeneratePosterior:
                chosen, accuracy, collapsed = [], None, True

            for listener, option in enumerate(chosen):
                decision_rows.append(
                    {
                        "task": index,
                        "receiver": name,
                        "listener": listener,
                        "decision": option,
                        "best_option": task.best_option,
                        "correct": option == task.best_option,
                    }
                )
            summary_rows.append(
                {
                    "task": index,
                    "receiver": name,
                    "bits": information.bits,
                    "ruled_out": information.ruled_out,
                    "bits_per_token": bits_per_token(information.bits, lengths),
                    "mean_message_tokens": float(np.mean(lengths)),
                    "accuracy": accuracy,
                    "posterior_collapsed": collapsed,
                }
            )
            log.info(
                "task %d  %-18s accuracy %s  I=%.3f bits  %.4f bits/token%s",
                index,
                name,
                "collapsed" if collapsed else f"{accuracy:.2f}",
                information.bits,
                bits_per_token(information.bits, lengths),
                (
                    f"  (truth ruled out in {information.ruled_out:.0%} of samples)"
                    if information.ruled_out
                    else ""
                ),
            )

        if {"exact_decoder", "pragmatic_literal", "naive_literal"} <= measured.keys():
            split = gains(
                measured["exact_decoder"],
                measured["pragmatic_literal"],
                measured["naive_literal"],
            )
            for row in summary_rows:
                if row["task"] == index:
                    row.update(split)
            log.info(
                "task %d  pragmatic gain %.3f bits, form gain %.3f bits",
                index,
                *split.values(),
            )

    save_frame(output / "likelihoods.parquet", likelihood_rows)
    save_frame(output / "decisions.parquet", decision_rows)
    save_frame(output / "summary.parquet", summary_rows)
    save_metadata(
        output / "metadata.json",
        {
            "draws_dir": str(source),
            "model": cfg.engine.model,
            "parser": cfg.parser,
            "enforce_eager": cfg.engine.enforce_eager,
            "batch_invariant": cfg.engine.batch_invariant,
            "noise_floor_nats": noise_floor,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output)


if __name__ == "__main__":
    main()
