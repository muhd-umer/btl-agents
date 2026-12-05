from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.inference.posterior import decisions_with_probs, team_decision_metrics
from btl.inference.stopping import RolloutCache, run_stopping_dialogue
from btl.lm.backend import VLLMBackend
from btl.receivers.exact import ExactDecoder
from btl.receivers.naive import NaiveLiteral
from btl.receivers.parse import LiteralParser
from btl.records import load_tasks, save_frame, save_metadata
from btl.reporting import VERDICT_LABEL, fmt, verdict

log = logging.getLogger("btl.stopping")


def build_receivers(cfg: DictConfig, backend: VLLMBackend) -> dict:
    """Only the receivers whose observation model is cheap to apply to a fresh history.

    The pragmatic receiver refits q(l | h, w) per (task, transcript), so a sweep that
    visits a new history at every turn would pay a full fit each time

    Args:
        cfg: the resolved config
        backend: the generation backend

    Returns:
        One receiver per name in cfg.stopping.receivers

    Raises:
        ValueError: on an unknown or unsupported receiver name
    """
    parser = LiteralParser(backend)
    available = {
        "naive_literal": lambda: NaiveLiteral(parser),
        "exact_decoder": lambda: ExactDecoder(backend, budget=cfg.dialogue.budget),
    }
    unknown = set(cfg.stopping.receivers) - set(available)
    if unknown:
        raise ValueError(
            f"{sorted(unknown)} cannot run the stopping sweep; choose from "
            f"{sorted(available)}. The pragmatic receiver refits per history"
        )
    return {name: available[name]() for name in cfg.stopping.receivers}


def outcome(task, run) -> dict:
    """Score a finished dialogue against the truth it never saw.

    A speaker whose messages were incoherent is muted, not fatal, so every run has a
    decision to score. Crediting such a team with a uniform guess instead would pay it
    above the no-communication decision, which on a hidden profile is reliably wrong, and
    would flatter exactly the receiver whose observation model caused the collapse

    Args:
        task: the instance
        run: the StoppingRun to score

    Returns:
        Accuracy, regret, confidence the team finished on, and how many speakers were
        discarded
    """
    chosen, masses = decisions_with_probs(task, run.posteriors)
    metrics = team_decision_metrics(task, chosen, masses)
    return {
        **metrics,
        "confidence": run.confidence,
        "muted": run.muted,
        "collapsed": run.muted > 0,
    }


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    if cfg.draws_dir is None:
        raise ValueError(
            "draws_dir is required; it supplies tasks.json, though the dialogue here is "
            "generated under the stopping rule rather than read from the saved draws"
        )
    source = Path(cfg.draws_dir)
    output = Path(HydraConfig.get().runtime.output_dir)

    tasks = load_tasks(source / "tasks.json")
    limit = cfg.stopping.tasks
    if limit is not None:
        tasks = tasks[:limit]
    lambdas = list(cfg.stopping.lambdas)
    log.info(
        "stopping sweep over %d tasks, %d lambda values, T=%d, %d rollouts, lookahead %d",
        len(tasks),
        len(lambdas),
        cfg.stopping.rounds,
        cfg.stopping.rollouts,
        cfg.stopping.lookahead,
    )

    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )
    receivers = build_receivers(cfg, backend)

    rows, decision_rows = [], []
    for index, task in enumerate(tasks):
        # one cache per task: every lambda and receiver shares the draws beneath a prefix
        cache = RolloutCache()
        for name, receiver in receivers.items():
            for lam in lambdas:
                run = run_stopping_dialogue(
                    backend,
                    receiver,
                    task,
                    task_index=index,
                    lam=float(lam),
                    rounds=cfg.stopping.rounds,
                    max_tokens=cfg.dialogue.max_tokens,
                    rollouts=cfg.stopping.rollouts,
                    cache=cache,
                    run_seed=cfg.seed,
                    budget=cfg.dialogue.budget,
                    lookahead=cfg.stopping.lookahead,
                )
                scored = outcome(task, run)
                # a subsidised arm has no meaningful reward: it exists to recover
                # always-speak, not to optimise R
                reward = (
                    None
                    if float(lam) < 0.0
                    else scored["accuracy"] - float(lam) * run.tokens
                )
                rows.append(
                    {
                        "task": index,
                        "receiver": name,
                        "lam": float(lam),
                        "messages": len(run.utterances),
                        "tokens": run.tokens,
                        "rounds_used": run.rounds_used,
                        "reward": reward,
                        **scored,
                    }
                )
                for decision in run.decisions:
                    decision_rows.append(
                        {
                            "task": index,
                            "receiver": name,
                            "lam": float(lam),
                            "round": decision.round_index,
                            "speaker": decision.speaker,
                            "speak": decision.speak,
                            "voi": decision.voi,
                            "expected_tokens": decision.expected_tokens,
                            "price": decision.price,
                            "collapsed_rollouts": decision.collapsed_rollouts,
                            "confidence": decision.confidence,
                            "myopic_voi": decision.myopic_voi,
                        }
                    )
                log.info(
                    "task %d  %-14s lam %-7s %d msgs  %4d tok  acc %s  reward %s",
                    index,
                    name,
                    f"{float(lam):g}",
                    len(run.utterances),
                    run.tokens,
                    f"{scored['accuracy']:.2f}",
                    fmt(reward, "+.3f", "n/a"),
                )
        log.info("task %d  cache holds %d turns, %d scored", index, *cache.size())

    def mean_of(subset, key):
        values = [row[key] for row in subset if row[key] is not None]
        return float(np.mean(values)) if values else None

    # the subsidised arm is always-speak; priced against the same lam it is the policy
    # the rule has to beat, since saying everything is the trivial alternative
    reference = {}
    for name in receivers:
        arm = [r for r in rows if r["receiver"] == name and r["lam"] < 0.0]
        if arm:
            reference[name] = (mean_of(arm, "accuracy"), mean_of(arm, "tokens"))

    curve = []
    log.info("accuracy against tokens, pooled over %d tasks", len(tasks))
    for name in receivers:
        for lam in lambdas:
            subset = [
                row
                for row in rows
                if row["receiver"] == name and row["lam"] == float(lam)
            ]
            entry = {
                "receiver": name,
                "lam": float(lam),
                "tasks": len(subset),
                "mean_tokens": mean_of(subset, "tokens"),
                "mean_messages": mean_of(subset, "messages"),
                "mean_rounds": mean_of(subset, "rounds_used"),
                "accuracy": mean_of(subset, "accuracy"),
                "mean_regret": mean_of(subset, "mean_regret"),
                "final_confidence": mean_of(subset, "confidence"),
                "reward": mean_of(subset, "reward"),
                "collapsed_tasks": sum(bool(row["collapsed"]) for row in subset),
                "silent_tasks": sum(row["messages"] == 0 for row in subset),
                "negative_voi_turns": sum(
                    d["voi"] <= 0.0
                    for d in decision_rows
                    if d["receiver"] == name and d["lam"] == float(lam)
                ),
            }
            if name in reference and float(lam) >= 0.0:
                accuracy_ref, tokens_ref = reference[name]
                entry["reference_reward"] = accuracy_ref - float(lam) * tokens_ref
                entry["verdict"] = verdict(entry["reward"], entry["reference_reward"])
            if float(lam) < 0.0 and entry["silent_tasks"]:
                log.warning(
                    "%s: %d task(s) stayed silent on the subsidised arm, which should "
                    "recover always-speak; lower lam below -1",
                    name,
                    entry["silent_tasks"],
                )
            curve.append(entry)
            log.info(
                "  %-14s lam %-7s %6.1f tok  %.2f msgs  acc %s  regret %s  reward %s  "
                "%d/%d silent  %d collapsed",
                name,
                f"{float(lam):g}",
                entry["mean_tokens"],
                entry["mean_messages"],
                fmt(entry["accuracy"], ".3f", "n/a"),
                fmt(entry["mean_regret"], ".3f", "n/a"),
                fmt(entry["reward"], "+.3f", "n/a"),
                entry["silent_tasks"],
                entry["tasks"],
                entry["collapsed_tasks"],
            )

    priced = [e for e in curve if e.get("reference_reward") is not None]
    lost = [e for e in priced if e["verdict"] == "always"]
    tied = [e for e in priced if e["verdict"] == "tie"]
    if lost:
        log.warning(
            "always-speak scores higher than the rule on %d of %d priced arms, up to "
            "lam %g; a rule that cannot price a message against the rest of the round "
            "buys nothing until silence itself is the right answer",
            len(lost),
            len(priced),
            max(e["lam"] for e in lost),
        )
    if tied:
        log.info(
            "the rule matches always-speak exactly on %d of %d priced arms",
            len(tied),
            len(priced),
        )
    for entry in priced:
        log.info(
            "  %-14s lam %-7s rule R %s  always-speak R %s  %s",
            entry["receiver"],
            f"{entry['lam']:g}",
            fmt(entry["reward"], "+.3f", "n/a"),
            fmt(entry["reference_reward"], "+.3f", "n/a"),
            VERDICT_LABEL[entry["verdict"]],
        )

    save_frame(output / "stopping.parquet", rows)
    save_frame(output / "decisions.parquet", decision_rows)
    save_metadata(
        output / "stopping.json",
        {
            "draws_dir": str(source),
            "model": cfg.engine.model,
            "tasks": len(tasks),
            "lambdas": [float(lam) for lam in lambdas],
            "curve": curve,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output)


if __name__ == "__main__":
    main()
