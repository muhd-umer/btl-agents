from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.env.prompts import sender_prefix_ids
from btl.lm.backend import LMBackend
from btl.seeding import derive_seed, prompt_hash
from btl.types import Draw, Task, Utterance


def transcript_lines(utterances: Sequence[Utterance]) -> list[str]:
    return [f"Agent {u.speaker + 1}: {u.generation.text.strip()}" for u in utterances]


def draws_to_utterances(draws: Sequence[Draw]) -> list[Utterance]:
    """Rebuild a dialogue from saved draws so scoring never has to regenerate it.

    Args:
        draws: the dialogue draws of one task, in any order

    Returns:
        Utterances in turn order
    """
    ordered = sorted((d for d in draws if d.kind == "dialogue"), key=lambda d: d.index)
    return [Utterance(speaker=d.speaker, generation=d.generation) for d in ordered]


def run_dialogue(
    backend: LMBackend,
    task: Task,
    task_index: int,
    rounds: int,
    max_tokens: int,
    run_seed: int = 0,
    budget: int | None = None,
) -> list[Draw]:
    """Agents broadcast in a fixed order, each conditioning on everything said before it.

    Args:
        backend: the generation backend
        task: the instance
        task_index: identifies the task in the saved records
        rounds: number of rounds T
        max_tokens: per-message cap, the lever the token cost acts on
        run_seed: run-level seed mixed into every per-turn seed
        budget: word cap instructed in the prompt, or None for the uncapped arm

    Returns:
        One draw per turn, in turn order
    """
    tokenizer = backend.tokenizer()
    draws: list[Draw] = []
    utterances: list[Utterance] = []

    for _ in range(rounds):
        for speaker in range(task.num_agents):
            briefing = task.briefings[speaker]
            prefix = sender_prefix_ids(
                tokenizer,
                task,
                task.hypothesis_text(briefing),
                transcript_lines(utterances),
                budget=budget,
            )
            turn = len(utterances)
            seed = derive_seed(run_seed, "dialogue", task_index, turn)
            generation = backend.generate(
                [prefix], max_tokens=max_tokens, seeds=[seed]
            )[0]
            draws.append(
                Draw(
                    task=task_index,
                    kind="dialogue",
                    index=turn,
                    speaker=speaker,
                    hypothesis=briefing,
                    seed=seed,
                    prompt_hash=prompt_hash(prefix),
                    generation=generation,
                )
            )
            utterances.append(Utterance(speaker=speaker, generation=generation))
    return draws


def draw_estimator_samples(
    backend: LMBackend,
    task: Task,
    task_index: int,
    rng,
    samples: int,
    max_tokens: int,
    transcript: Sequence[str] = (),
    run_seed: int = 0,
    budget: int | None = None,
) -> list[Draw]:
    """Draw h ~ p and m ~ pi_theta(. | h), the sample set the information estimates average over.

    These draws are independent of any dialogue the agents actually held. The estimate is an
    expectation over the generator prior, not over one realised conversation. Every receiver
    later scores this same saved set, so the gains between them are paired differences

    Args:
        backend: the generation backend
        task: the instance
        task_index: identifies the task in the saved records
        rng: source of the hypothesis draws
        samples: number of independent draws to take
        max_tokens: per-message cap
        transcript: the history to condition the senders on
        run_seed: run-level seed mixed into every per-sample seed
        budget: word cap instructed in the prompt, or None for the uncapped arm

    Returns:
        One draw per sample
    """
    tokenizer = backend.tokenizer()
    drawn = rng.choice(
        len(task.hypotheses), size=samples, replace=True, p=np.exp(task.log_prior)
    )
    prefixes = [
        sender_prefix_ids(
            tokenizer, task, task.hypothesis_text(int(h)), transcript, budget=budget
        )
        for h in drawn
    ]
    seeds = [derive_seed(run_seed, "estimator", task_index, i) for i in range(samples)]
    generations = backend.generate(prefixes, max_tokens=max_tokens, seeds=seeds)

    return [
        Draw(
            task=task_index,
            kind="estimator",
            index=i,
            speaker=-1,
            hypothesis=int(drawn[i]),
            seed=seeds[i],
            prompt_hash=prompt_hash(prefixes[i]),
            generation=generations[i],
        )
        for i in range(samples)
    ]


def draw_contexts(
    task: Task,
    draws: Sequence[Draw],
    estimator_transcript: Sequence[str] = (),
) -> list[tuple[Draw, list[str]]]:
    """Pair every saved draw with the transcript its sender was conditioned on.

    Args:
        task: the instance the draws belong to
        draws: every draw of that task
        estimator_transcript: transcript that estimator draws were conditioned on

    Returns:
        One (draw, transcript) pair per draw, dialogue turns first and in order
    """
    ordered = [d for d in sorted(draws, key=lambda d: d.index) if d.kind == "dialogue"]
    utterances = [
        Utterance(speaker=d.speaker, generation=d.generation) for d in ordered
    ]

    pairs = [(d, transcript_lines(utterances[:turn])) for turn, d in enumerate(ordered)]
    return pairs + [
        (d, list(estimator_transcript)) for d in draws if d.kind == "estimator"
    ]


def validate_prompts(
    tokenizer,
    task: Task,
    draws: Sequence[Draw],
    estimator_transcript: Sequence[str] = (),
    budget: int | None = None,
) -> None:
    """Confirm every saved message is about to be scored under the prompt it came from.

    Args:
        tokenizer: the model tokenizer
        task: the instance the draws belong to
        draws: every draw of that task, dialogue and estimator alike
        estimator_transcript: transcript that estimator draws were conditioned on
        budget: word cap the draws were generated under

    Raises:
        RuntimeError: if any draw's prompt no longer renders to the hash it was saved with
    """
    for draw, transcript in draw_contexts(
        task, draws, estimator_transcript=estimator_transcript
    ):
        prefix = sender_prefix_ids(
            tokenizer,
            task,
            task.hypothesis_text(draw.hypothesis),
            transcript,
            budget=budget,
        )
        if prompt_hash(prefix) != draw.prompt_hash:
            raise RuntimeError(
                f"task {draw.task} {draw.kind} draw {draw.index} was generated under prompt "
                f"{draw.prompt_hash} but now renders to {prompt_hash(prefix)}; the prompt or the "
                "chat template changed between sampling and scoring"
            )
