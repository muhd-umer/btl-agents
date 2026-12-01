from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.lm.backend import LMBackend
from btl.receivers.parse import Literal
from btl.seeding import derive_seed
from btl.types import Generation, Task

FLUENT_PROMPT = """A {speaker_noun} sent this message to their {group_noun}:

"{message}"

Rewrite the message as a single paragraph in different words. Keep every claim it makes, keep
which {option_noun} it recommends, and keep how positive or negative it is about each
{option_noun}. Change the wording, the sentence structure and the order things are said in. Do not
add a claim it does not make and do not leave out a claim it does make. Keep it to about the same
length as the original, neither longer nor shorter. Do not use bullet points, numbering, quotation
marks, or line breaks. Reply with the rewritten message and nothing else."""

FLAT_PROMPT = """A {speaker_noun} sent this message to their {group_noun}:

"{message}"

Rewrite it as a single paragraph of plain statements. Use short declarative sentences, one claim
each, with the recommendation last. Keep every claim it makes (including any factual comparisons
between {options_noun}) and keep how positive or negative it is about each {option_noun}, but strip
out the hedging, the emphasis, the reasoning, and every connecting phrase. Do not add a claim it
does not make and do not leave out a claim it does make. Keep it to about the same length as the
original, neither longer nor shorter. Do not use bullet points, numbering, quotation marks, or line
breaks. Reply with the rewritten message and nothing else."""


def paraphrase(
    backend: LMBackend,
    task: Task,
    messages: Sequence[Generation],
    max_tokens: int,
    seed: int = 0,
    prompt: str = FLUENT_PROMPT,
    condition: str = "fluent",
    temperature: float = 0.0,
) -> list[Generation]:
    """Rewrite each message, holding its literal content fixed and changing its surface form.

    A rewrite is off policy for the sender, and a message is on policy for the hypothesis it was
    drawn from, so any single rewrite penalises the true hypothesis hardest whether or not form
    carries anything. Comparing two conditions that are off policy to the same degree cancels that

    Args:
        backend: the generation backend
        task: the instance the messages belong to
        messages: the messages to rewrite
        max_tokens: cap on the rewrite length
        seed: run seed the per-message seeds are derived from
        prompt: which rewrite to ask for, FLUENT_PROMPT or FLAT_PROMPT
        condition: name of the rewrite condition, which keeps the conditions' seeds apart
        temperature: decoding temperature for the rewriter (default 0.0 for greedy fidelity)

    Returns:
        One rewrite per message, in order
    """
    tokenizer = backend.tokenizer()
    prompts, seeds = [], []
    for index, message in enumerate(messages):
        prompts.append(
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": prompt.format(
                            message=message.text.strip(),
                            **vars(task.scene.vocabulary),
                        ),
                    }
                ],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
        )
        seeds.append(derive_seed(seed, "paraphrase", condition, task.digest, index))
    return backend.generate(
        prompts, max_tokens=max_tokens, seeds=seeds, temperature=temperature
    )


def token_jaccard_distance(original: Generation, rewritten: Generation) -> float:
    """How far the wording moved, as the Jaccard distance between the two token id sets.

    Order and repeats are ignored, so this measures which tokens were used rather than how.

    A rewrite that left the wording alone scores near zero, which would make the control
    vacuous, so this is reported alongside the information it costs

    Args:
        original: the sampled message
        rewritten: its rewrite

    Returns:
        A value in [0, 1]
    """
    before, after = set(original.token_ids), set(rewritten.token_ids)
    return 1.0 - len(before & after) / max(len(before | after), 1)


def literal_agreement(
    before: Sequence[Literal], after: Sequence[Literal]
) -> dict[str, np.ndarray]:
    """Whether each rewrite's parsed literal content matches its original's, field by field.

    Args:
        before: parses of the original messages
        after: parses of the rewrites

    Returns:
        A boolean mask per field and an `all` mask that is their conjunction
    """
    facts = np.array([a.facts == b.facts for a, b in zip(before, after)])
    recommendation = np.array(
        [a.recommendation == b.recommendation for a, b in zip(before, after)]
    )
    stances = np.array([a.stances == b.stances for a, b in zip(before, after)])
    return {
        "facts": facts,
        "recommendation": recommendation,
        "stances": stances,
        "all": facts & recommendation & stances,
    }


def regression_to_mean(original: np.ndarray, rewritten: np.ndarray) -> dict[str, float]:
    """How much of a rewrite's penalty is regression to the mean rather than lost information.

    A message is a sample from its own hypothesis' policy, so rewriting it moves it away from
    that policy's mode hardest. The penalty therefore tracks the original log likelihood whether
    or not form carries information, and two conditions are only comparable when it matches

    Rows with no variation in either axis admit no fit and are dropped from both averages, so
    the slope and the correlation are always taken over the same rows

    Args:
        original: (S, |H|) log likelihoods of the sampled messages
        rewritten: (S, |H|) log likelihoods of their rewrites

    Returns:
        The mean shift in nats, and the mean slope and correlation of the penalty
        against the original log likelihood, both zero when no row admits a fit
    """
    original = np.asarray(original, dtype=float)
    delta = np.asarray(rewritten, dtype=float) - original
    slopes, correlations = [], []
    for row in range(len(delta)):
        x, y = original[row], delta[row]
        if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        design = np.vstack([x, np.ones_like(x)]).T
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        slopes.append(float(coefficients[0]))
        correlations.append(float(np.corrcoef(x, y)[0, 1]))
    return {
        "mean_shift": float(delta.mean(axis=1).mean()),
        "slope": float(np.mean(slopes)) if slopes else 0.0,
        "correlation": float(np.mean(correlations)) if correlations else 0.0,
    }
