from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.backend import VLLMBackend
from btl.metrics import bits_per_token, gains
from btl.posterior import DegeneratePosterior
from btl.receivers import ExactDecoder, NaiveLiteral, PragmaticLiteral
from btl.rollout import decisions, draw_samples, measure_information, run_dialogue, speaker_posteriors, transcript_lines
from btl.tasks import generate_task

log = logging.getLogger("btl")


def build_receivers(cfg: DictConfig, backend: VLLMBackend) -> dict:
    available = {
        "naive_literal": lambda: NaiveLiteral(backend),
        "exact_decoder": lambda: ExactDecoder(backend),
        "pragmatic_literal": lambda: PragmaticLiteral(
            backend,
            max_tokens=cfg.dialogue.max_tokens,
            samples=cfg.pragmatic.samples,
            smoothing=cfg.pragmatic.smoothing,
            seed=cfg.seed,
        ),
    }
    unknown = set(cfg.receivers) - set(available)
    if unknown:
        raise ValueError(f"unknown receivers {sorted(unknown)}; choose from {sorted(available)}")
    return {name: available[name]() for name in cfg.receivers}


def evaluate_task(cfg: DictConfig, backend: VLLMBackend, rng: np.random.Generator, index: int) -> dict:
    task = generate_task(
        rng,
        num_options=cfg.task.num_options,
        num_facts=cfg.task.num_facts,
        num_shared=cfg.task.num_shared,
        num_agents=cfg.task.num_agents,
        briefing_sizes=tuple(cfg.task.briefing_sizes),
        margin=cfg.task.margin,
    )
    log.info(
        "task %d: %d options, |H|=%d, correct option %s",
        index,
        task.num_options,
        len(task.hypotheses),
        task.options[task.best_option],
    )

    utterances = run_dialogue(
        backend,
        task,
        rounds=cfg.dialogue.rounds,
        max_tokens=cfg.dialogue.max_tokens,
        seed=cfg.seed + 1000 * index,
    )
    for line in transcript_lines(utterances):
        log.info("  %s", line)

    record = {
        "task": index,
        "options": list(task.options),
        "shared_facts": [task.fact_text(f) for f in task.shared],
        "briefings": [task.hypothesis_text(h) for h in task.briefings],
        "num_hypotheses": len(task.hypotheses),
        "best_option": task.best_option,
        "tokens": int(sum(len(u.generation.token_ids) for u in utterances)),
        "transcript": transcript_lines(utterances),
        "receivers": {},
    }

    draws = draw_samples(
        backend,
        task,
        np.random.default_rng(cfg.seed + index),
        samples=cfg.estimator.samples,
        max_tokens=cfg.dialogue.max_tokens,
        seed=cfg.seed + 10_000 * (index + 1),
    )
    record["mean_message_tokens"] = float(np.mean(draws.lengths))

    receivers = build_receivers(cfg, backend)
    for name, receiver in receivers.items():
        try:
            posteriors = speaker_posteriors(task, receiver, utterances)
            chosen = decisions(task, posteriors)
            accuracy = float(np.mean([option == task.best_option for option in chosen]))
            collapsed = False
        except DegeneratePosterior:
            chosen, accuracy, collapsed = [], None, True

        information = measure_information(receiver, task, draws)
        record["receivers"][name] = {
            "accuracy": accuracy,
            "decisions": chosen,
            "posterior_collapsed": collapsed,
            "bits": information.bits,
            "ruled_out": information.ruled_out,
            "bits_per_token": bits_per_token(information.bits, draws.lengths),
        }
        log.info(
            "  %-18s accuracy %s  I=%.3f bits  %.4f bits/token%s",
            name,
            "collapsed" if collapsed else f"{accuracy:.2f}",
            information.bits,
            record["receivers"][name]["bits_per_token"],
            f"  (truth ruled out in {information.ruled_out:.0%} of samples)" if information.ruled_out else "",
        )

    exact = record["receivers"].get("exact_decoder")
    literal = record["receivers"].get("pragmatic_literal")
    if exact and literal:
        record["gains"] = gains(exact["bits"], literal["bits"])
        log.info("  pragmatic gain %.3f bits, form gain %.3f bits", *record["gains"].values())
    return record


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output = Path(HydraConfig.get().runtime.output_dir) / "records.jsonl"
    log.info("config\n%s", OmegaConf.to_yaml(cfg))

    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )
    rng = np.random.default_rng(cfg.seed)

    with output.open("w") as handle:
        for index in range(cfg.num_tasks):
            record = evaluate_task(cfg, backend, rng, index)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
    log.info("wrote %s", output)


if __name__ == "__main__":
    main()
