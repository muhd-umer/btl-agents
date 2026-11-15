from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from btl.lm.backend import LMBackend
from btl.receivers.parse.base import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    private_facts,
    validate,
)
from btl.types import Task

PREFACE = 'A {speaker_noun} sent this message:\n\n"{message}"\n\n'
FACT_QUESTION = (
    PREFACE
    + 'Statement: "{statement}"\n\nDoes the message state this? Answer Yes or No.'
)
RECOMMENDATION_QUESTION = (
    PREFACE
    + 'Which {option_noun} does the message recommend? Answer with the name, or "None".'
)
STANCE_QUESTION = (
    PREFACE
    + "Is the message for, against, or neutral about {option} as the {choice_noun}? "
    "Answer with one word."
)

VERDICTS = ("Yes", "No")


class JudgeParser:
    """L(m) by scoring each candidate answer to a question about the message.

    Nothing is generated, so the parse is a deterministic function of the message and needs no
    constrained decoding. The question asks whether the message *states* a fact, not whether it
    implies one: an implication is the pragmatic channel, and crediting it to the literal one
    would erase the distinction being measured
    """

    name = "judge"

    def __init__(self, backend: LMBackend) -> None:
        self.backend = backend

    def _prefix(self, prompt: str) -> list[int]:
        return self.backend.tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )

    def parse_facts(
        self, task: Task, messages: Sequence[str]
    ) -> list[tuple[bool, ...]]:
        """Just the fact-mention field, for callers that take the other fields elsewhere.

        Args:
            task: the instance
            messages: message texts to parse

        Returns:
            One tuple of flags per message, over the private fact pool
        """
        tokenizer = self.backend.tokenizer()
        pool = private_facts(task)
        verdicts = [tokenizer.encode(v, add_special_tokens=False) for v in VERDICTS]

        prefixes, spans = [], []
        for message in messages:
            for fact in pool:
                prefix = self._prefix(
                    FACT_QUESTION.format(
                        message=message.strip(),
                        statement=task.fact_text(fact),
                        **vars(task.scene.vocabulary),
                    )
                )
                for ids in verdicts:
                    prefixes.append(prefix)
                    spans.append(ids)

        scores = np.asarray(self.backend.score(prefixes, spans)).reshape(
            len(messages), len(pool), len(VERDICTS)
        )
        return [tuple(row[:, 0] > row[:, 1]) for row in scores]

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]:
        tokenizer = self.backend.tokenizer()
        pool = private_facts(task)
        encode = lambda text: tokenizer.encode(
            text, add_special_tokens=False
        )  # noqa: E731

        verdicts = [encode(v) for v in VERDICTS]
        answers = [encode(f" {option}") for option in task.options] + [encode(" None")]
        stances = [encode(f" {stance}") for stance in STANCES]

        prefixes, spans = [], []
        for message in messages:
            body = message.strip()
            for fact in pool:
                prefix = self._prefix(
                    FACT_QUESTION.format(
                        message=body,
                        statement=task.fact_text(fact),
                        **vars(task.scene.vocabulary),
                    )
                )
                for ids in verdicts:
                    prefixes.append(prefix)
                    spans.append(ids)

            prefix = self._prefix(
                RECOMMENDATION_QUESTION.format(
                    message=body, **vars(task.scene.vocabulary)
                )
            )
            for ids in answers:
                prefixes.append(prefix)
                spans.append(ids)

            for option in task.options:
                prefix = self._prefix(
                    STANCE_QUESTION.format(
                        message=body, option=option, **vars(task.scene.vocabulary)
                    )
                )
                for ids in stances:
                    prefixes.append(prefix)
                    spans.append(ids)

        scores = self.backend.score(prefixes, spans)

        per_message = (
            len(pool) * len(VERDICTS) + len(answers) + task.num_options * len(STANCES)
        )
        parsed = []
        for index in range(len(messages)):
            block = scores[index * per_message : (index + 1) * per_message]
            cut = len(pool) * len(VERDICTS)
            facts = np.asarray(block[:cut]).reshape(len(pool), len(VERDICTS))
            choice = int(np.argmax(block[cut : cut + len(answers)]))
            stance_scores = np.asarray(block[cut + len(answers) :]).reshape(
                task.num_options, len(STANCES)
            )
            parsed.append(
                validate(
                    Literal(
                        facts=tuple(facts[:, 0] > facts[:, 1]),
                        recommendation=(
                            NO_RECOMMENDATION if choice == task.num_options else choice
                        ),
                        stances=tuple(int(s) for s in stance_scores.argmax(axis=1)),
                    ),
                    task,
                )
            )
        return parsed
