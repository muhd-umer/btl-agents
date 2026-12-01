from __future__ import annotations

import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from btl.env.dialogue import (
    draw_estimator_samples,
    draws_to_utterances,
    run_dialogue,
    transcript_lines,
)
from btl.env.tasks import generate_task
from btl.lm.backend import VLLMBackend
from btl.records import save_draws, save_metadata, save_tasks
from btl.seeding import derive_seed

log = logging.getLogger("btl.sample")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output = Path(HydraConfig.get().runtime.output_dir)
    backend = VLLMBackend(
        model=cfg.engine.model,
        max_model_len=cfg.engine.max_model_len,
        gpu_memory_utilization=cfg.engine.gpu_memory_utilization,
        enforce_eager=cfg.engine.enforce_eager,
        batch_invariant=cfg.engine.batch_invariant,
        seed=cfg.seed,
    )

    rng = np.random.default_rng(cfg.seed)
    tasks, draws = [], []
    for index in range(cfg.num_tasks):
        task = generate_task(rng, **OmegaConf.to_container(cfg.task, resolve=True))
        tasks.append(task)
        log.info(
            "task %d: %d options, |H|=%d, correct option %s",
            index,
            task.num_options,
            len(task.hypotheses),
            task.options[task.best_option],
        )

        dialogue = run_dialogue(
            backend,
            task,
            task_index=index,
            rounds=cfg.dialogue.rounds,
            max_tokens=cfg.dialogue.max_tokens,
            run_seed=cfg.seed,
            budget=cfg.dialogue.budget,
        )
        draws += dialogue
        for line in transcript_lines(draws_to_utterances(dialogue)):
            log.info("  %s", line)

        draws += draw_estimator_samples(
            backend,
            task,
            task_index=index,
            rng=np.random.default_rng(derive_seed(cfg.seed, "hypotheses", index)),
            samples=cfg.estimator.samples,
            max_tokens=cfg.dialogue.max_tokens,
            run_seed=cfg.seed,
            budget=cfg.dialogue.budget,
        )

    save_tasks(output / "tasks.json", tasks)
    save_draws(output / "draws.parquet", draws)
    save_metadata(
        output / "metadata.json",
        {
            "model": cfg.engine.model,
            "enforce_eager": cfg.engine.enforce_eager,
            "batch_invariant": cfg.engine.batch_invariant,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
    )
    log.info("wrote %d draws over %d tasks to %s", len(draws), len(tasks), output)


if __name__ == "__main__":
    main()
