from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.env.dialogue import validate_prompts
from btl.lm.backend import VLLMBackend
from btl.metrics.information import (
    beta_unidentified,
    entropy_vs_log_loss,
    is_temperature_scalable,
    loto_temperature_scale,
    priors_match,
    ranking_metrics,
    recovered_information,
)
from btl.paraphrase import (
    FLAT_PROMPT,
    FLUENT_PROMPT,
    paraphrase,
    literal_agreement,
    regression_to_mean,
    token_jaccard_distance,
)
from btl.receivers.exact import ExactDecoder, retokenize_span
from btl.receivers.parse import LiteralParser
from btl.records import (
    load_draws,
    load_tasks,
    read_sender_model,
    save_frame,
    save_metadata,
)

log = logging.getLogger("btl.paraphrase")

CONDITIONS = (("fluent", FLUENT_PROMPT), ("flat", FLAT_PROMPT))


def identified_gains(
    scaled: dict[str, np.ndarray],
    true_index: np.ndarray,
    task_ids: np.ndarray,
    log_prior: np.ndarray,
    unidentified: set[int],
) -> dict:
    """Recompute the gains over the tasks whose tilt is identified in every condition.

    A gain is a difference between two conditions, so a task dropped from one has to be
    dropped from all of them; leaving it on one side compares two different message sets

    Args:
        scaled: tilted log likelihoods per condition, in nats
        true_index: (S,) index of the hypothesis each message was drawn from
        task_ids: (S,) task each message belongs to
        log_prior: (|H|,) log p(h)
        unidentified: tasks whose held-out tilt sat on the search bound in any condition

    Returns:
        The matched gains and the message count behind them
    """
    keep = ~np.isin(task_ids, sorted(unidentified))
    if not keep.any():
        return {
            "identified_messages": 0,
            "calibrated_form_bits_identified": None,
            "calibrated_wording_bits_identified": None,
        }
    bits = {
        name: recovered_information(values[keep], true_index[keep], log_prior).bits
        for name, values in scaled.items()
    }
    return {
        "identified_messages": int(keep.sum()),
        "calibrated_form_bits_identified": bits["fluent"] - bits["flat"],
        "calibrated_wording_bits_identified": bits["original"] - bits["fluent"],
    }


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
    sender_model = read_sender_model(source)
    mismatched = sender_model is not None and sender_model != cfg.engine.model
    log.info(
        "paraphrasing %d draws over %d tasks from %s, conditions %s",
        len(draws),
        len(tasks),
        source,
        [name for name, _ in CONDITIONS],
    )
    if mismatched:
        log.info(
            "model mismatch: sender=%s, decoder=%s; skipping prompt-hash check and retokenizing message text",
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
    decoder = ExactDecoder(backend, retokenize=mismatched, budget=cfg.dialogue.budget)
    parser = LiteralParser(backend)

    rows, summary = [], []
    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        if not mismatched:
            validate_prompts(
                backend.tokenizer(), task, mine, budget=cfg.dialogue.budget
            )
        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        originals = [d.generation for d in samples]
        tokenizer = backend.tokenizer()
        originals_for_jaccard = (
            [
                replace(o, token_ids=tuple(retokenize_span(tokenizer, o)))
                for o in originals
            ]
            if mismatched
            else originals
        )
        truth = np.array([d.hypothesis for d in samples])
        before = parser.parse(task, [m.text for m in originals])
        original_scores = decoder.log_likelihoods(task, originals, ())
        original_complete = np.array(
            [o.finish_reason != "length" for o in originals], dtype=bool
        )

        conditions = {}
        for name, prompt in CONDITIONS:
            rewrites = paraphrase(
                backend,
                task,
                originals,
                cfg.dialogue.max_tokens,
                cfg.seed,
                prompt=prompt,
                condition=name,
                temperature=cfg.paraphrase.temperature,
            )
            after = parser.parse(task, [m.text for m in rewrites])
            rewrites_for_jaccard = (
                [
                    replace(r, token_ids=tuple(retokenize_span(tokenizer, r)))
                    for r in rewrites
                ]
                if mismatched
                else rewrites
            )
            conditions[name] = {
                "rewrites": rewrites,
                "kept": literal_agreement(before, after)["all"]
                & np.array([r.finish_reason != "length" for r in rewrites], dtype=bool),
                "scores": decoder.log_likelihoods(task, rewrites, ()),
                "divergence": np.array(
                    [
                        token_jaccard_distance(o, r)
                        for o, r in zip(originals_for_jaccard, rewrites_for_jaccard)
                    ]
                ),
            }

        keep = (
            original_complete
            & conditions["fluent"]["kept"]
            & conditions["flat"]["kept"]
        )
        kept_count = int(keep.sum())
        if not keep.any():
            log.warning(
                "task %d: no message survived both paraphrase conditions (0/%d kept)",
                index,
                len(originals),
            )
            record = {
                "task": index,
                "messages": len(originals),
                "kept": 0,
                "original": None,
                "form_bits": None,
            }
            for name in conditions:
                record[f"{name}_bits"] = None
                record[f"{name}_divergence"] = None
                record[f"{name}_trend"] = None
        else:
            record = {
                "task": index,
                "messages": len(originals),
                "kept": kept_count,
                "original": recovered_information(
                    original_scores[keep], truth[keep], task.log_prior
                ).bits,
            }
            for name in conditions:
                record[f"{name}_bits"] = recovered_information(
                    conditions[name]["scores"][keep], truth[keep], task.log_prior
                ).bits
                record[f"{name}_divergence"] = float(
                    conditions[name]["divergence"][keep].mean()
                )
                record[f"{name}_trend"] = regression_to_mean(
                    original_scores[keep], conditions[name]["scores"][keep]
                )
            record["form_bits"] = record["fluent_bits"] - record["flat_bits"]
        summary.append(record)

        for row, draw in enumerate(samples):
            rows.append(
                {
                    "task": index,
                    "sample": draw.index,
                    "hypothesis": draw.hypothesis,
                    "kept": bool(keep[row]),
                    "original_text": originals[row].text,
                    "original_log_likelihoods": original_scores[row].tolist(),
                    **{
                        f"{name}_text": conditions[name]["rewrites"][row].text
                        for name in conditions
                    },
                    **{
                        f"{name}_log_likelihoods": conditions[name]["scores"][
                            row
                        ].tolist()
                        for name in conditions
                    },
                    **{
                        f"{name}_divergence": float(conditions[name]["divergence"][row])
                        for name in conditions
                    },
                }
            )

        if record["kept"] > 0:
            log.info(
                "task %d  kept %d/%d  I=%.3f -> fluent %.3f / flat %.3f  form %+.3f bits",
                index,
                record["kept"],
                record["messages"],
                record["original"],
                record["fluent_bits"],
                record["flat_bits"],
                record["form_bits"],
            )
            for name in conditions:
                trend = record[f"{name}_trend"]
                log.info(
                    "    %-6s divergence %.2f  uniform shift %+8.1f nats  selection slope %+.3f (r %+.3f)",
                    name,
                    record[f"{name}_divergence"],
                    trend["mean_shift"],
                    trend["slope"],
                    trend["correlation"],
                )

    save_frame(output / "paraphrase.parquet", rows)
    total = sum(row["kept"] for row in summary)

    def pooled(key: str) -> float | None:
        if total == 0:
            return None
        return sum(row[key] * row["kept"] for row in summary if row["kept"] > 0) / total

    def summarize_subset(subset_rows: list[dict], log_prior: np.ndarray) -> dict:
        task_ids = np.array([r["task"] for r in subset_rows], dtype=int)
        truth_arr = np.array([r["hypothesis"] for r in subset_rows], dtype=int)
        result: dict = {"messages": len(subset_rows)}
        scaled_by_label: dict[str, np.ndarray] = {}
        unidentified: set[int] = set()
        for label, col in (
            ("original", "original_log_likelihoods"),
            ("fluent", "fluent_log_likelihoods"),
            ("flat", "flat_log_likelihoods"),
        ):
            ll = np.array([r[col] for r in subset_rows], dtype=float)
            raw_bits = recovered_information(ll, truth_arr, log_prior).bits
            raw_entropy, raw_log_loss = entropy_vs_log_loss(ll, truth_arr, log_prior)
            ranks = ranking_metrics(ll, truth_arr)
            block = {
                "raw_bits": raw_bits,
                "raw_entropy": raw_entropy,
                "raw_log_loss": raw_log_loss,
                **ranks,
            }
            if is_temperature_scalable(ll):
                scaled, per_task_beta = loto_temperature_scale(
                    ll, truth_arr, log_prior, task_ids
                )
                cal_bits = recovered_information(scaled, truth_arr, log_prior).bits
                cal_entropy, cal_log_loss = entropy_vs_log_loss(
                    scaled, truth_arr, log_prior
                )
                betas = list(per_task_beta.values())
                pinned = [
                    task for task, b in per_task_beta.items() if beta_unidentified(b)
                ]
                scaled_by_label[label] = scaled
                unidentified.update(pinned)
                block.update(
                    {
                        "beta_mean": float(np.mean(betas)),
                        "beta_min": float(np.min(betas)),
                        "beta_max": float(np.max(betas)),
                        "beta_unidentified": len(pinned),
                        "calibrated_bits": cal_bits,
                        "calibrated_entropy": cal_entropy,
                        "calibrated_log_loss": cal_log_loss,
                    }
                )
                if pinned:
                    log.warning(
                        "%s: the held-out tilt sat at an end of the search range for "
                        "task(s) %s, so the calibrated %.3f bits rest on that bound rather "
                        "than on the evidence",
                        label,
                        ", ".join(str(task) for task in sorted(pinned)),
                        cal_bits,
                    )
            result[label] = block
        result["raw_form_bits"] = (
            result["fluent"]["raw_bits"] - result["flat"]["raw_bits"]
        )
        if (
            "calibrated_bits" in result["fluent"]
            and "calibrated_bits" in result["flat"]
            and "calibrated_bits" in result["original"]
        ):
            result["calibrated_form_bits"] = (
                result["fluent"]["calibrated_bits"] - result["flat"]["calibrated_bits"]
            )
            result["calibrated_wording_bits"] = (
                result["original"]["calibrated_bits"]
                - result["fluent"]["calibrated_bits"]
            )
            result.update(
                identified_gains(
                    scaled_by_label, truth_arr, task_ids, log_prior, unidentified
                )
            )
        return result

    same_prior = priors_match([t.log_prior for t in tasks])
    shared_prior = tasks[0].log_prior if same_prior else None
    kept_rows = [r for r in rows if r["kept"]]
    calibrated_kept = (
        summarize_subset(kept_rows, shared_prior)
        if (same_prior and shared_prior is not None and kept_rows)
        else None
    )
    calibrated_all = (
        summarize_subset(rows, shared_prior)
        if (same_prior and shared_prior is not None and rows)
        else None
    )

    if total > 0:
        log.info(
            "pooled raw over %d kept messages: I=%.3f -> fluent %.3f / flat %.3f, form %+.3f bits",
            total,
            pooled("original"),
            pooled("fluent_bits"),
            pooled("flat_bits"),
            pooled("form_bits"),
        )
    else:
        log.warning("pooled raw: 0 messages survived both paraphrase conditions")
    if calibrated_kept is not None and "calibrated_form_bits" in calibrated_kept:
        log.info(
            "pooled calibrated (kept %d): orig %.3f (top1 %.1f%%) -> fluent %.3f (top1 %.1f%%, beta %.3f) "
            "/ flat %.3f (top1 %.1f%%, beta %.3f) | form %+.3f bits, wording %+.3f bits",
            calibrated_kept["messages"],
            calibrated_kept["original"]["calibrated_bits"],
            100.0 * calibrated_kept["original"]["top1"],
            calibrated_kept["fluent"]["calibrated_bits"],
            100.0 * calibrated_kept["fluent"]["top1"],
            calibrated_kept["fluent"]["beta_mean"],
            calibrated_kept["flat"]["calibrated_bits"],
            100.0 * calibrated_kept["flat"]["top1"],
            calibrated_kept["flat"]["beta_mean"],
            calibrated_kept["calibrated_form_bits"],
            calibrated_kept["calibrated_wording_bits"],
        )
    if calibrated_all is not None and "calibrated_form_bits" in calibrated_all:
        log.info(
            "pooled calibrated (all  %d): orig %.3f (top1 %.1f%%) -> fluent %.3f (top1 %.1f%%, beta %.3f) "
            "/ flat %.3f (top1 %.1f%%, beta %.3f) | form %+.3f bits, wording %+.3f bits",
            calibrated_all["messages"],
            calibrated_all["original"]["calibrated_bits"],
            100.0 * calibrated_all["original"]["top1"],
            calibrated_all["fluent"]["calibrated_bits"],
            100.0 * calibrated_all["fluent"]["top1"],
            calibrated_all["fluent"]["beta_mean"],
            calibrated_all["flat"]["calibrated_bits"],
            100.0 * calibrated_all["flat"]["top1"],
            calibrated_all["flat"]["beta_mean"],
            calibrated_all["calibrated_form_bits"],
            calibrated_all["calibrated_wording_bits"],
        )
    for label, block in (("kept", calibrated_kept), ("all ", calibrated_all)):
        if block is None or block.get("calibrated_form_bits_identified") is None:
            continue
        if block["identified_messages"] == block["messages"]:
            continue
        log.warning(
            "pooled calibrated (%s): over the %d of %d messages whose tilt is identified in "
            "every condition the gains are form %+.3f bits, wording %+.3f bits, against "
            "form %+.3f and wording %+.3f over all of them",
            label.strip(),
            block["identified_messages"],
            block["messages"],
            block["calibrated_form_bits_identified"],
            block["calibrated_wording_bits_identified"],
            block["calibrated_form_bits"],
            block["calibrated_wording_bits"],
        )

    save_metadata(
        output / "paraphrase.json",
        {
            "draws_dir": str(source),
            "sender_model": sender_model,
            "model": cfg.engine.model,
            "mismatched": mismatched,
            "parser": LiteralParser.name,
            "per_task": summary,
            "pooled": {
                "kept": total,
                "original_bits": pooled("original"),
                "fluent_bits": pooled("fluent_bits"),
                "flat_bits": pooled("flat_bits"),
                "form_bits": pooled("form_bits"),
                "calibrated_kept": calibrated_kept,
                "calibrated_all": calibrated_all,
            },
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output / "paraphrase.json")


if __name__ == "__main__":
    main()
