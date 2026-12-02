from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.controls import batch_invariance_err
from btl.env.dialogue import draws_to_utterances, validate_prompts
from btl.inference.beliefs import dialogue_log_likelihoods, posteriors_from_likelihoods
from btl.inference.posterior import DegeneratePosterior, decisions
from btl.lm.backend import VLLMBackend
from btl.metrics.cost import bits_per_token
from btl.metrics.information import (
    beta_unidentified,
    entropy_vs_log_loss,
    gains,
    is_temperature_scalable,
    loto_temperature_scale,
    priors_match,
    ranking_metrics,
    recovered_information,
)
from btl.receivers.exact import ExactDecoder, retokenize_span
from btl.receivers.parse import LiteralParser
from btl.receivers.naive import NaiveLiteral
from btl.receivers.pragmatic import PragmaticLiteral, validate_fit_draws
from btl.records import (
    load_draws,
    load_tasks,
    read_sender_model,
    save_frame,
    save_metadata,
)

log = logging.getLogger("btl.measure")


def score_receiver_bits(
    log_scores: np.ndarray,
    truth: np.ndarray,
    log_prior: np.ndarray,
    lengths: np.ndarray,
) -> tuple[float | None, float, float | None]:
    """Compute recovered bits, ruled-out rate, and bits/token over surviving samples."""
    alive = np.isfinite(log_scores[np.arange(len(truth)), truth])
    try:
        information = recovered_information(log_scores, truth, log_prior)
        bits = information.bits
        ruled_out = information.ruled_out
        bpt = bits_per_token(bits, lengths[alive])
    except ZeroDivisionError:
        bits, ruled_out, bpt = None, 1.0, None
    return bits, ruled_out, bpt


def compute_task_gains(
    scores_by_receiver: dict[str, np.ndarray],
    measured: dict[str, float | None],
    truth: np.ndarray,
    log_prior: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute full-sample form gain plus exact additive decomposition on alive samples."""
    exact_bits = measured["exact_decoder"]
    literal_bits = measured["pragmatic_literal"]
    naive_bits = measured["naive_literal"]
    form_gain = (
        None
        if exact_bits is None or literal_bits is None
        else exact_bits - literal_bits
    )
    naive_scores = scores_by_receiver["naive_literal"]
    alive = np.isfinite(naive_scores[np.arange(len(truth)), truth])
    alive_samples = int(alive.sum())

    if naive_bits is None or not alive.any():
        return {
            "pragmatic_gain": None,
            "form_gain": form_gain,
            "matched_form_gain": None,
            "matched_exact_bits": None,
            "alive_samples": alive_samples,
        }
    if alive.all():
        if literal_bits is None:
            return {
                "pragmatic_gain": None,
                "form_gain": None,
                "matched_form_gain": None,
                "matched_exact_bits": exact_bits,
                "alive_samples": alive_samples,
            }
        if exact_bits is not None:
            split = gains(exact_bits, literal_bits, naive_bits)
            return {
                **split,
                "matched_form_gain": split["form_gain"],
                "matched_exact_bits": exact_bits,
                "alive_samples": alive_samples,
            }
        return {
            "pragmatic_gain": literal_bits - naive_bits,
            "form_gain": None,
            "matched_form_gain": None,
            "matched_exact_bits": None,
            "alive_samples": alive_samples,
        }

    try:
        matched_literal = recovered_information(
            scores_by_receiver["pragmatic_literal"][alive],
            truth[alive],
            log_prior,
        ).bits
    except ZeroDivisionError:
        matched_literal = None
    try:
        matched_exact_bits = recovered_information(
            scores_by_receiver["exact_decoder"][alive],
            truth[alive],
            log_prior,
        ).bits
    except ZeroDivisionError:
        matched_exact_bits = None

    pragmatic_gain = None if matched_literal is None else matched_literal - naive_bits
    matched_form_gain = (
        None
        if matched_exact_bits is None or matched_literal is None
        else matched_exact_bits - matched_literal
    )
    return {
        "pragmatic_gain": pragmatic_gain,
        "form_gain": form_gain,
        "matched_form_gain": matched_form_gain,
        "matched_exact_bits": matched_exact_bits,
        "alive_samples": alive_samples,
    }


def compute_pooled_gains(
    pooled_calibration: dict[str, dict],
) -> dict[str, float | None]:
    """Compute raw and calibrated pooled form gains from per-receiver calibration entries."""
    if not ({"exact_decoder", "pragmatic_literal"} <= pooled_calibration.keys()):
        return {}
    exact_raw = pooled_calibration["exact_decoder"]["raw_bits"]
    exact_cal = pooled_calibration["exact_decoder"]["calibrated_bits"]
    prag_raw = pooled_calibration["pragmatic_literal"]["raw_bits"]
    prag_cal = pooled_calibration["pragmatic_literal"]["calibrated_bits"]
    return {
        "raw_form_gain": (
            None if exact_raw is None or prag_raw is None else exact_raw - prag_raw
        ),
        "exact_raw_minus_pragmatic_cal": (
            None if exact_raw is None or prag_cal is None else exact_raw - prag_cal
        ),
        "calibrated_form_gain": (
            None if exact_cal is None or prag_cal is None else exact_cal - prag_cal
        ),
    }


def build_receivers(
    cfg: DictConfig, backend: VLLMBackend, retokenize_exact: bool = False
) -> dict:
    parser = LiteralParser(backend)
    fit_draws_dir = (
        None
        if cfg.pragmatic.fit_draws_dir is None
        else Path(cfg.pragmatic.fit_draws_dir)
    )
    if fit_draws_dir is not None:
        validate_fit_draws(
            fit_draws_dir,
            model=cfg.engine.model,
            max_tokens=cfg.dialogue.max_tokens,
            seed=cfg.seed,
            budget=cfg.dialogue.budget,
        )
    available = {
        "naive_literal": lambda: NaiveLiteral(parser),
        "exact_decoder": lambda: ExactDecoder(
            backend, retokenize=retokenize_exact, budget=cfg.dialogue.budget
        ),
        "pragmatic_literal": lambda: PragmaticLiteral(
            backend,
            parser,
            max_tokens=cfg.dialogue.max_tokens,
            samples=cfg.pragmatic.samples,
            smoothing=cfg.pragmatic.smoothing,
            seed=cfg.seed,
            calibrate=cfg.pragmatic.calibrate,
            fit_draws_dir=fit_draws_dir,
            budget=cfg.dialogue.budget,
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
    sender_model = read_sender_model(source)
    mismatched = sender_model is not None and sender_model != cfg.engine.model
    log.info("scoring %d draws over %d tasks from %s", len(draws), len(tasks), source)
    if mismatched:
        log.info(
            "model mismatch: sender=%s, decoder=%s; skipping prompt-hash check and retokenizing message text",
            sender_model,
            cfg.engine.model,
        )
        if {"naive_literal", "pragmatic_literal"} & set(cfg.receivers):
            log.warning(
                "running literal receivers under mismatched model %s; the margin map is "
                "refitted per task so no parser constant carries over, but the parse itself "
                "is this model's",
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
    receivers = build_receivers(cfg, backend, retokenize_exact=mismatched)

    probe = next(d for d in draws if d.kind == "estimator")
    probe_span = (
        retokenize_span(backend.tokenizer(), probe.generation)
        if mismatched
        else probe.generation.token_ids
    )
    noise_floor = batch_invariance_err(
        backend, tasks[probe.task], probe_span, budget=cfg.dialogue.budget
    )
    log.info(
        "noise floor: repeat rel err %.3e nats, one call per hypothesis %.3e nats",
        noise_floor["repeat_rel_err"],
        noise_floor["single_rel_err"],
    )

    likelihood_rows, decision_rows, summary_rows = [], [], []
    pooled_scores: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    pooled_truth: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    pooled_groups: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    pooled_lengths: dict[str, list[np.ndarray]] = {name: [] for name in receivers}
    dialogue_cache: dict[str, dict[int, dict[int, np.ndarray]]] = {
        name: {} for name in receivers
    }

    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        if not mismatched:
            validate_prompts(
                backend.tokenizer(), task, mine, budget=cfg.dialogue.budget
            )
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
                "calibrated_bits": 0.0,
                "calibrated_bits_per_token": 0.0,
                "beta": None,
                "beta_unidentified": None,
                "calibrated_accuracy": prior_accuracy,
                "top1": None,
                "top5": None,
                "mean_rank": None,
            }
        )
        log.info(
            "task %d  %-18s accuracy %.2f  (uninformed floor)",
            index,
            "prior_only",
            prior_accuracy,
        )

        measured = {}
        scores_by_receiver = {}
        for name, receiver in receivers.items():
            log_scores = receiver.log_likelihoods(
                task, [d.generation for d in samples], ()
            )
            scores_by_receiver[name] = log_scores
            pooled_scores[name].append(log_scores)
            pooled_truth[name].append(truth)
            pooled_groups[name].append(np.full(len(truth), index, dtype=int))
            pooled_lengths[name].append(lengths)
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

            bits, ruled_out, bpt = score_receiver_bits(
                log_scores, truth, task.log_prior, lengths
            )
            measured[name] = bits
            ranks = ranking_metrics(log_scores, truth)

            collected = dialogue_log_likelihoods(task, receiver, utterances)
            dialogue_cache[name][index] = collected
            try:
                posteriors = posteriors_from_likelihoods(task, collected)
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
                        "calibrated_decision": option,
                        "calibrated_correct": option == task.best_option,
                    }
                )
            summary_rows.append(
                {
                    "task": index,
                    "receiver": name,
                    "bits": bits,
                    "ruled_out": ruled_out,
                    "bits_per_token": bpt,
                    "mean_message_tokens": float(np.mean(lengths)),
                    "accuracy": accuracy,
                    "posterior_collapsed": collapsed,
                    "calibrated_bits": None,
                    "calibrated_bits_per_token": None,
                    "beta": None,
                    "beta_unidentified": None,
                    "calibrated_accuracy": accuracy,
                    "top1": ranks["top1"],
                    "top5": ranks["top5"],
                    "mean_rank": ranks["mean_rank"],
                }
            )
            log.info(
                "task %d  %-18s accuracy %s  I=%s  %s  top1=%.1f%%  rank=%.2f%s",
                index,
                name,
                "collapsed" if collapsed else f"{accuracy:.2f}",
                "n/a" if bits is None else f"{bits:.3f} bits",
                "n/a bits/token" if bpt is None else f"{bpt:.4f} bits/token",
                100.0 * ranks["top1"],
                ranks["mean_rank"],
                (
                    f"  (truth ruled out in {ruled_out:.0%} of samples)"
                    if ruled_out
                    else ""
                ),
            )

        if {"exact_decoder", "pragmatic_literal", "naive_literal"} <= measured.keys():
            split = compute_task_gains(
                scores_by_receiver, measured, truth, task.log_prior
            )
            for row in summary_rows:
                if row["task"] == index:
                    row.update(split)
            matched_suffix = ""
            if split["alive_samples"] < len(truth):
                matched_fg = (
                    "n/a"
                    if split["matched_form_gain"] is None
                    else f"{split['matched_form_gain']:.3f} bits"
                )
                matched_exact = (
                    "n/a"
                    if split["matched_exact_bits"] is None
                    else f"{split['matched_exact_bits']:.3f} bits"
                )
                matched_suffix = (
                    f"  (matched on {split['alive_samples']}/{len(truth)} alive samples: "
                    f"matched form gain {matched_fg}, matched exact {matched_exact})"
                )
            log.info(
                "task %d  pragmatic gain %s, form gain %s%s",
                index,
                (
                    "n/a"
                    if split["pragmatic_gain"] is None
                    else f"{split['pragmatic_gain']:.3f} bits"
                ),
                (
                    "n/a"
                    if split["form_gain"] is None
                    else f"{split['form_gain']:.3f} bits"
                ),
                matched_suffix,
            )

    pooled_calibration: dict[str, dict] = {}
    pooled_gains: dict[str, float | None] = {}
    same_prior = priors_match([t.log_prior for t in tasks])
    if same_prior:
        shared_prior = tasks[0].log_prior
        row_lookup = {(row["task"], row["receiver"]): row for row in summary_rows}
        decision_lookup = {
            (row["task"], row["receiver"], row["listener"]): row
            for row in decision_rows
        }
        for name in receivers:
            all_scores = np.concatenate(pooled_scores[name])
            all_truth = np.concatenate(pooled_truth[name])
            all_groups = np.concatenate(pooled_groups[name])
            all_lengths = np.concatenate(pooled_lengths[name])

            try:
                raw_info = recovered_information(all_scores, all_truth, shared_prior)
                raw_bits, ruled_out = raw_info.bits, raw_info.ruled_out
            except ZeroDivisionError:
                raw_bits, ruled_out = None, 1.0
            ranks = ranking_metrics(all_scores, all_truth)
            raw_accs = [
                row_lookup[(index, name)]["accuracy"]
                for index in range(len(tasks))
                if row_lookup[(index, name)]["accuracy"] is not None
            ]
            raw_accuracy = float(np.mean(raw_accs)) if raw_accs else None

            entry: dict = {
                "samples": int(len(all_truth)),
                "raw_bits": raw_bits,
                "ruled_out": ruled_out,
                "raw_accuracy": raw_accuracy,
                **ranks,
                "beta_mean": None,
                "beta_min": None,
                "beta_max": None,
                "calibrated_bits": None,
                "calibrated_bits_per_token": None,
                "calibrated_accuracy": raw_accuracy,
            }

            if is_temperature_scalable(all_scores):
                raw_entropy, raw_log_loss = entropy_vs_log_loss(
                    all_scores, all_truth, shared_prior
                )
                scaled, per_task_beta = loto_temperature_scale(
                    all_scores, all_truth, shared_prior, all_groups
                )
                cal_info = recovered_information(scaled, all_truth, shared_prior)
                cal_entropy, cal_log_loss = entropy_vs_log_loss(
                    scaled, all_truth, shared_prior
                )

                cal_accs = []
                for index, task in enumerate(tasks):
                    beta = per_task_beta[index]
                    mask = all_groups == index
                    task_cal_bits = recovered_information(
                        scaled[mask], all_truth[mask], task.log_prior
                    ).bits
                    row = row_lookup[(index, name)]
                    row["beta"] = beta
                    row["beta_unidentified"] = beta_unidentified(beta)
                    row["calibrated_bits"] = task_cal_bits
                    row["calibrated_bits_per_token"] = bits_per_token(
                        task_cal_bits, all_lengths[mask]
                    )
                    try:
                        cal_posteriors = posteriors_from_likelihoods(
                            task, dialogue_cache[name][index], inverse_temperature=beta
                        )
                        cal_chosen = decisions(task, cal_posteriors)
                        cal_acc = float(
                            np.mean(
                                [option == task.best_option for option in cal_chosen]
                            )
                        )
                    except DegeneratePosterior:
                        cal_chosen, cal_acc = [], None
                    for listener in range(task.num_agents):
                        dec_row = decision_lookup.get((index, name, listener))
                        if dec_row is not None:
                            if cal_chosen:
                                dec_row["calibrated_decision"] = cal_chosen[listener]
                                dec_row["calibrated_correct"] = (
                                    cal_chosen[listener] == task.best_option
                                )
                            else:
                                dec_row["calibrated_decision"] = None
                                dec_row["calibrated_correct"] = None
                    row["calibrated_accuracy"] = cal_acc
                    if cal_acc is not None:
                        cal_accs.append(cal_acc)

                betas = list(per_task_beta.values())
                entry.update(
                    {
                        "raw_entropy": raw_entropy,
                        "raw_log_loss": raw_log_loss,
                        "beta_mean": float(np.mean(betas)),
                        "beta_min": float(np.min(betas)),
                        "beta_max": float(np.max(betas)),
                        "beta_unidentified": int(
                            sum(beta_unidentified(b) for b in betas)
                        ),
                        "per_task_beta": {str(k): v for k, v in per_task_beta.items()},
                        "calibrated_bits": cal_info.bits,
                        "calibrated_bits_per_token": bits_per_token(
                            cal_info.bits, all_lengths
                        ),
                        "calibrated_entropy": cal_entropy,
                        "calibrated_log_loss": cal_log_loss,
                        "calibrated_accuracy": (
                            float(np.mean(cal_accs)) if cal_accs else None
                        ),
                    }
                )
                log.info(
                    "pooled  %-18s raw %+.3f -> cal %+.3f bits (LOTO beta %.3f)  "
                    "acc %.2f -> cal %.2f  top1 %.1f%%  rank %.2f",
                    name,
                    raw_bits,
                    cal_info.bits,
                    entry["beta_mean"],
                    raw_accuracy if raw_accuracy is not None else float("nan"),
                    (
                        entry["calibrated_accuracy"]
                        if entry["calibrated_accuracy"] is not None
                        else float("nan")
                    ),
                    100.0 * ranks["top1"],
                    ranks["mean_rank"],
                )
            else:
                log.info(
                    "pooled  %-18s raw %s bits  acc %s  top1 %.1f%%  rank %.2f",
                    name,
                    "n/a" if raw_bits is None else f"{raw_bits:+.3f}",
                    "n/a" if raw_accuracy is None else f"{raw_accuracy:.2f}",
                    100.0 * ranks["top1"],
                    ranks["mean_rank"],
                )
            pooled_calibration[name] = entry

        pooled_gains = compute_pooled_gains(pooled_calibration)
        if pooled_gains:
            log.info(
                "pooled  form_gain raw=%s  exact_raw-prag_cal=%s  exact_cal-prag_cal=%s",
                (
                    "n/a"
                    if pooled_gains["raw_form_gain"] is None
                    else f"{pooled_gains['raw_form_gain']:+.3f} bits"
                ),
                (
                    "n/a"
                    if pooled_gains["exact_raw_minus_pragmatic_cal"] is None
                    else f"{pooled_gains['exact_raw_minus_pragmatic_cal']:+.3f} bits"
                ),
                (
                    "n/a"
                    if pooled_gains["calibrated_form_gain"] is None
                    else f"{pooled_gains['calibrated_form_gain']:+.3f} bits"
                ),
            )

    save_frame(output / "likelihoods.parquet", likelihood_rows)
    save_frame(output / "decisions.parquet", decision_rows)
    save_frame(output / "summary.parquet", summary_rows)
    save_metadata(
        output / "metadata.json",
        {
            "draws_dir": str(source),
            "sender_model": sender_model,
            "model": cfg.engine.model,
            "mismatched": mismatched,
            "parser": LiteralParser.name,
            "enforce_eager": cfg.engine.enforce_eager,
            "batch_invariant": cfg.engine.batch_invariant,
            "noise_floor_nats": noise_floor,
            "pooled_calibration": pooled_calibration,
            "pooled_gains": pooled_gains,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output)


if __name__ == "__main__":
    main()
