from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.lm.backend import LMBackend
from btl.types import Task

JUDGE_TEMPLATE = (
    'A teammate sent this message:\n\n"{message}"\n\n'
    'Statement: "{statement}"\n\n'
    "Does the message state or clearly imply the statement? Answer Yes or No."
)
VERDICTS = ("Yes", "No")


def private_facts(task: Task) -> tuple[int, ...]:
    """Fact indices a briefing can contain, which is what the literal content has to resolve.

    Restating a public fact says nothing about h, so F_0 is excluded from the literal space

    Args:
        task: the instance

    Returns:
        Fact indices outside F_0, in pool order
    """
    shared = set(task.shared)
    return tuple(index for index in range(len(task.facts)) if index not in shared)


def literal_content(
    backend: LMBackend, task: Task, messages: Sequence[str]
) -> np.ndarray:
    """The parser L: which private facts each message states.

    Each (message, fact) pair is decided by comparing the teacher-forced likelihood of "Yes"
    against "No" as the judge's reply, so the parse needs no constrained decoding and no
    sampling. Because l records unmentioned facts too, a literal receiver can learn from an
    omission as well as from an assertion

    Args:
        backend: the scoring backend
        task: the instance
        messages: message texts to parse

    Returns:
        A boolean (len(messages), |P|) array over the private fact pool
    """
    tokenizer = backend.tokenizer()
    pool = private_facts(task)
    verdict_ids = [
        tokenizer.encode(verdict, add_special_tokens=False) for verdict in VERDICTS
    ]

    prefixes, spans = [], []
    for message in messages:
        for fact in pool:
            prompt = JUDGE_TEMPLATE.format(
                message=message.strip(), statement=task.fact_text(fact)
            )
            prefix = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            for ids in verdict_ids:
                prefixes.append(prefix)
                spans.append(ids)

    scores = np.asarray(backend.score(prefixes, spans)).reshape(
        len(messages), len(pool), len(VERDICTS)
    )
    return scores[:, :, 0] > scores[:, :, 1]
