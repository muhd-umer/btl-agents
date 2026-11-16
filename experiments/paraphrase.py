from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.env.dialogue import verify_prompts
from btl.lm.backend import VLLMBackend
from btl.metrics.information import recovered_information
from btl.paraphrase import (
    FLAT_PROMPT,
    FLUENT_PROMPT,
    paraphrase,
    literal_agreement,
    regression_to_mean,
    token_jaccard_distance,
)
from btl.receivers.exact import ExactDecoder
from btl.receivers.parse import LiteralParser
from btl.records import load_draws, load_tasks, save_frame, save_metadata

log = logging.getLogger("btl.paraphrase")

CONDITIONS = (("fluent", FLUENT_PROMPT), ("flat", FLAT_PROMPT))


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
    log.info(
        "paraphrasing %d draws over %d tasks from %s, conditions %s",
        len(draws),
        len(tasks),
        source,
        [name for name, _ in CONDITIONS],
    )

    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )
    decoder = ExactDecoder(backend)
    parser = LiteralParser(backend, threshold=cfg.parser.threshold)

    rows, summary = [], []
    for index, task in enumerate(tasks):
        mine = [d for d in draws if d.task == index]
        verify_prompts(backend.tokenizer(), task, mine)
        samples = sorted(
            (d for d in mine if d.kind == "estimator"), key=lambda d: d.index
        )
        originals = [d.generation for d in samples]
        truth = np.array([d.hypothesis for d in samples])
        before = parser.parse(task, [m.text for m in originals])
        original_scores = decoder.log_likelihoods(task, originals, ())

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
            )
            after = parser.parse(task, [m.text for m in rewrites])
            conditions[name] = {
                "rewrites": rewrites,
                "kept": literal_agreement(before, after)["all"]
                & np.array([r.finish_reason != "length" for r in rewrites]),
                "scores": decoder.log_likelihoods(task, rewrites, ()),
                "divergence": np.array(
                    [token_jaccard_distance(o, r) for o, r in zip(originals, rewrites)]
                ),
            }

        keep = conditions["fluent"]["kept"] & conditions["flat"]["kept"]
        if not keep.any():
            raise RuntimeError(f"task {index}: no message survived both conditions")

        record = {
            "task": index,
            "messages": len(originals),
            "kept": int(keep.sum()),
            "original": recovered_information(
                original_scores[keep], truth[keep], task.log_prior
            ).bits,
        }
        for name in conditions:
            record[f"{name}_bits"] = recovered_information(
                conditions[name]["scores"][keep], truth[keep], task.log_prior
            ).bits
            record[f"{name}_divergence"] = float(conditions[name]["divergence"][keep].mean())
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
                        f"{name}_log_likelihoods": conditions[name]["scores"][row].tolist()
                        for name in conditions
                    },
                    **{
                        f"{name}_divergence": float(conditions[name]["divergence"][row])
                        for name in conditions
                    },
                }
            )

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
    pooled = lambda key: sum(row[key] * row["kept"] for row in summary) / max(total, 1)  # noqa: E731
    log.info(
        "pooled over %d messages: I=%.3f -> fluent %.3f / flat %.3f, form %+.3f bits",
        total,
        pooled("original"),
        pooled("fluent_bits"),
        pooled("flat_bits"),
        pooled("form_bits"),
    )
    save_metadata(
        output / "paraphrase.json",
        {
            "draws_dir": str(source),
            "model": cfg.engine.model,
            "parser": LiteralParser.name,
            "per_task": summary,
            "pooled": {
                "kept": total,
                "original_bits": pooled("original"),
                "fluent_bits": pooled("fluent_bits"),
                "flat_bits": pooled("flat_bits"),
                "form_bits": pooled("form_bits"),
            },
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %s", output / "paraphrase.json")


if __name__ == "__main__":
    main()
