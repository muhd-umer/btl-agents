from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.baselines import (
    BASELINE_NAMES,
    DIRECT_TEAM,
    FULL_DISCLOSURE,
    BaselineDecision,
    decision_regret,
    evaluate_baselines,
    majority_vote,
)
from btl.env.dialogue import draws_to_utterances
from btl.lm.backend import VLLMBackend
from btl.records import (
    load_draws,
    load_tasks,
    read_sender_model,
    save_frame,
    save_metadata,
)
from btl.types import Task

log = logging.getLogger("btl.baselines")


def _read_sample_budget(source: Path) -> int | None:
    meta_path = source / "metadata.json"
    if not meta_path.exists():
        return None
    data = json.loads(meta_path.read_text())
    if not isinstance(data, dict):
        return None
    dialogue = (data.get("config") or {}).get("dialogue") or {}
    return dialogue.get("budget", dialogue.get("word_budget"))


def summarize_baseline_decisions(
    tasks: Sequence[Task],
    baseline_decisions: Sequence[BaselineDecision],
    dialogue_turns_per_task: Sequence[int],
) -> tuple[list[dict], list[dict], dict[str, dict]]:
    """Build decision rows, per-task summary rows, and pooled baseline aggregates."""
    decision_rows: list[dict] = []
    by_task_and_baseline: dict[tuple[int, str], list[BaselineDecision]] = {
        (task_idx, name): []
        for task_idx in range(len(tasks))
        for name in BASELINE_NAMES
    }

    for item in baseline_decisions:
        task = tasks[item.task]
        by_task_and_baseline[(item.task, item.baseline)].append(item)
        decision_rows.append(
            {
                "task": item.task,
                "baseline": item.baseline,
                "listener": item.listener,
                "decision": item.decision,
                "decision_name": (
                    task.options[item.decision] if item.decision is not None else None
                ),
                "best_option": item.best_option,
                "best_option_name": task.options[item.best_option],
                "correct": item.correct,
                "regret": (
                    decision_regret(task, item.decision)
                    if item.decision is not None
                    else None
                ),
                "parsed": item.parsed,
                "tokens": item.generation.tokens,
                "finish_reason": item.generation.finish_reason,
                "response": item.generation.text,
            }
        )

    summary_rows: list[dict] = []
    for task_idx, task in enumerate(tasks):
        turns = int(dialogue_turns_per_task[task_idx])
        for name in BASELINE_NAMES:
            items = by_task_and_baseline[(task_idx, name)]
            choices = [item.decision for item in items]
            maj = majority_vote(choices)
            parsed_flags = [item.parsed for item in items]
            correct_flags = [item.correct for item in items]
            regrets = [
                decision_regret(task, item.decision)
                for item in items
                if item.decision is not None
            ]
            token_counts = [item.generation.tokens for item in items]
            unanimous = bool(
                items and all(parsed_flags) and len(set(choices)) == 1
            )
            unanimous_correct = bool(items and all(correct_flags))
            summary_rows.append(
                {
                    "task": task_idx,
                    "baseline": name,
                    "accuracy": float(np.mean(correct_flags)) if items else None,
                    "majority_decision": maj,
                    "majority_decision_name": (
                        task.options[maj] if maj is not None else None
                    ),
                    "majority_correct": bool(maj == task.best_option),
                    "unanimous": unanimous,
                    "unanimous_correct": unanimous_correct,
                    "mean_regret": float(np.mean(regrets)) if regrets else None,
                    "parse_rate": float(np.mean(parsed_flags)) if items else None,
                    "mean_response_tokens": (
                        float(np.mean(token_counts)) if items else None
                    ),
                    "dialogue_turns": turns,
                }
            )

    pooled: dict[str, dict] = {}
    for name in BASELINE_NAMES:
        task_rows = [r for r in summary_rows if r["baseline"] == name]
        dec_rows = [r for r in decision_rows if r["baseline"] == name]
        accs = [r["accuracy"] for r in task_rows if r["accuracy"] is not None]
        regs = [r["mean_regret"] for r in task_rows if r["mean_regret"] is not None]
        entry: dict = {
            "tasks": len(task_rows),
            "decisions": len(dec_rows),
            "accuracy": float(np.mean(accs)) if accs else None,
            "mean_regret": float(np.mean(regs)) if regs else None,
            "parse_rate": (
                float(np.mean([r["parsed"] for r in dec_rows])) if dec_rows else None
            ),
            "mean_response_tokens": (
                float(np.mean([r["tokens"] for r in dec_rows])) if dec_rows else None
            ),
        }
        if name == DIRECT_TEAM:
            entry["unanimous_accuracy"] = (
                float(np.mean([r["unanimous_correct"] for r in task_rows]))
                if task_rows
                else None
            )
            entry["majority_accuracy"] = (
                float(np.mean([r["majority_correct"] for r in task_rows]))
                if task_rows
                else None
            )
            entry["unanimous_rate"] = (
                float(np.mean([r["unanimous"] for r in task_rows]))
                if task_rows
                else None
            )
        pooled[name] = entry

    return decision_rows, summary_rows, pooled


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
    cfg_budget = cfg.dialogue.get("budget", None)
    effective_budget = (
        _read_sample_budget(source) if cfg_budget is None else cfg_budget
    )
    if cfg_budget is None and effective_budget is not None:
        log.info(
            "inherited dialogue.budget=%s from %s/metadata.json",
            effective_budget,
            source,
        )
    sender_model = read_sender_model(source)
    mismatched = sender_model is not None and sender_model != cfg.engine.model

    utterances_per_task = []
    dialogue_turns_per_task = []
    for index in range(len(tasks)):
        mine = [d for d in draws if d.task == index]
        utterances = draws_to_utterances(mine)
        if not utterances:
            log.warning("task %d has no saved dialogue utterances in %s", index, source)
        utterances_per_task.append(utterances)
        dialogue_turns_per_task.append(len(utterances))

    total_gens = sum(task.num_agents + 1 for task in tasks)
    log.info(
        "running end-to-end LLM decision baselines (%s mode, %d generations over %d tasks) from %s",
        cfg.baselines.mode,
        total_gens,
        len(tasks),
        source,
    )
    if mismatched:
        log.info(
            "model mismatch: sender=%s, evaluator=%s",
            sender_model,
            cfg.engine.model,
        )

    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )

    baseline_decisions = evaluate_baselines(
        backend,
        tasks,
        utterances_per_task,
        mode=cfg.baselines.mode,
        max_tokens=cfg.baselines.max_tokens,
        temperature=cfg.baselines.temperature,
        seed=cfg.seed,
    )
    decision_rows, summary_rows, pooled = summarize_baseline_decisions(
        tasks, baseline_decisions, dialogue_turns_per_task
    )

    by_task = {(r["task"], r["baseline"]): r for r in summary_rows}
    for index in range(len(tasks)):
        team = by_task[(index, DIRECT_TEAM)]
        full = by_task[(index, FULL_DISCLOSURE)]
        log.info(
            "task %d  direct_llm_team acc %.2f (maj %d, parse %.0f%%)  "
            "single_agent_full_disclosure acc %.2f (parse %.0f%%)",
            index,
            team["accuracy"] if team["accuracy"] is not None else float("nan"),
            int(team["majority_correct"]),
            100.0 * (team["parse_rate"] or 0.0),
            full["accuracy"] if full["accuracy"] is not None else float("nan"),
            100.0 * (full["parse_rate"] or 0.0),
        )

    team_pooled = pooled[DIRECT_TEAM]
    full_pooled = pooled[FULL_DISCLOSURE]
    log.info(
        "pooled  direct_llm_team acc %.1f%% (maj %.1f%%, unan %.1f%%, parse %.1f%%, %.1f tok) | "
        "single_agent_full_disclosure acc %.1f%% (parse %.1f%%, %.1f tok)",
        100.0 * (team_pooled["accuracy"] or 0.0),
        100.0 * (team_pooled["majority_accuracy"] or 0.0),
        100.0 * (team_pooled["unanimous_rate"] or 0.0),
        100.0 * (team_pooled["parse_rate"] or 0.0),
        team_pooled["mean_response_tokens"] or 0.0,
        100.0 * (full_pooled["accuracy"] or 0.0),
        100.0 * (full_pooled["parse_rate"] or 0.0),
        full_pooled["mean_response_tokens"] or 0.0,
    )

    save_frame(output / "decisions.parquet", decision_rows)
    save_frame(output / "summary.parquet", summary_rows)
    save_metadata(
        output / "baselines.json",
        {
            "draws_dir": str(source),
            "sender_model": sender_model,
            "model": cfg.engine.model,
            "mismatched": mismatched,
            "budget": effective_budget,
            "mode": cfg.baselines.mode,
            "max_tokens": cfg.baselines.max_tokens,
            "temperature": cfg.baselines.temperature,
            "num_tasks": len(tasks),
            "pooled": pooled,
            "per_task": summary_rows,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output)


if __name__ == "__main__":
    main()
