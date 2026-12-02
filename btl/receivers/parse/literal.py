from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True)
class FieldScores:
    """What the parser reads off a batch of messages, before any decision rule is applied.

    Scoring is the expensive part and every decision rule over it is pure numpy, so one pass
    serves the parse, the calibrated read and any sweep over either

    Attributes:
        margins: (M, |P|) log p(Yes) - log p(No) per private fact, in nats
        recommendation: (M, K + 1) score per option, last entry none
        stance: (M, K, |STANCES|) score per stance on each option
    """

    margins: np.ndarray
    recommendation: np.ndarray
    stance: np.ndarray


class LiteralParser:
    """L(m) by scoring each candidate answer to a question about the message."""

    name = "literal"

    def __init__(self, backend: LMBackend) -> None:
        self.backend = backend
        self._cache: dict[
            tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}

    def _prefix(self, prompt: str) -> list[int]:
        return self.backend.tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )

    def _fact_questions(
        self, task: Task, messages: Sequence[str]
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Prefixes and candidate answer spans for the one question asked per fact.

        Args:
            task: the instance
            messages: message texts to parse

        Returns:
            Prefixes and spans, message-major then fact-major then VERDICTS order
        """
        tokenizer = self.backend.tokenizer()
        verdicts = [tokenizer.encode(v, add_special_tokens=False) for v in VERDICTS]
        prefixes, spans = [], []
        for message in messages:
            for fact in private_facts(task):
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
        return prefixes, spans

    def fact_margins(self, task: Task, messages: Sequence[str]) -> np.ndarray:
        """Evidence that each private fact was stated, as log p(Yes) - log p(No).

        Its sign is the answer the model would give; its size is how sure it is

        Args:
            task: the instance
            messages: message texts to parse

        Returns:
            A (len(messages), |P|) array of log odds in nats
        """
        if not messages:
            return np.empty((0, len(private_facts(task))), dtype=float)
        prefixes, spans = self._fact_questions(task, messages)
        scores = np.asarray(self.backend.score(prefixes, spans)).reshape(
            len(messages), len(private_facts(task)), len(VERDICTS)
        )
        return scores[:, :, 0] - scores[:, :, 1]

    def score(self, task: Task, messages: Sequence[str]) -> FieldScores:
        """Read every field off each message, with no decision rule applied.

        Args:
            task: the instance
            messages: message texts to parse

        Returns:
            Per-field scores, one row per message
        """
        pool = private_facts(task)
        if not messages:
            return FieldScores(
                margins=np.empty((0, len(pool)), dtype=float),
                recommendation=np.empty((0, task.num_options + 1), dtype=float),
                stance=np.empty((0, task.num_options, len(STANCES)), dtype=float),
            )
        keys = [(task.digest, message.strip()) for message in messages]
        missing = list(dict.fromkeys(key for key in keys if key not in self._cache))
        if missing:
            self._score_missing(task, missing)
        rows = [self._cache[key] for key in keys]
        return FieldScores(
            margins=np.stack([row[0] for row in rows]),
            recommendation=np.stack([row[1] for row in rows]),
            stance=np.stack([row[2] for row in rows]),
        )

    def _score_missing(self, task: Task, keys: Sequence[tuple[str, str]]) -> None:
        """Score the messages absent from the cache and store one row each.

        Args:
            task: the instance
            keys: cache keys, each carrying the stripped message body
        """
        pool = private_facts(task)
        tokenizer = self.backend.tokenizer()
        encode = lambda text: tokenizer.encode(
            text, add_special_tokens=False
        )  # noqa: E731

        verdicts = [encode(v) for v in VERDICTS]
        answers = [encode(option) for option in task.options] + [encode("None")]
        # a span starts a fresh assistant turn, where the model prefers the capitalized form,
        # so both are scored and their probabilities summed
        stance_variants = [
            (encode(stance), encode(stance.capitalize())) for stance in STANCES
        ]

        prefixes, spans = [], []
        for _, body in keys:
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
                for lower_ids, title_ids in stance_variants:
                    prefixes.append(prefix)
                    spans.append(lower_ids)
                    prefixes.append(prefix)
                    spans.append(title_ids)

        scores = self.backend.score(prefixes, spans)

        per_message = (
            len(pool) * len(VERDICTS)
            + len(answers)
            + task.num_options * len(STANCES) * 2
        )
        for index, key in enumerate(keys):
            block = scores[index * per_message : (index + 1) * per_message]
            cut = len(pool) * len(VERDICTS)
            facts = np.asarray(block[:cut]).reshape(len(pool), len(VERDICTS))
            raw = np.asarray(block[cut + len(answers) :]).reshape(
                task.num_options, len(STANCES), 2
            )
            self._cache[key] = (
                facts[:, 0] - facts[:, 1],
                np.asarray(block[cut : cut + len(answers)]),
                np.logaddexp(raw[:, :, 0], raw[:, :, 1]),
            )

    def to_literals(self, task: Task, scores: FieldScores) -> list[Literal]:
        """Read every field at the parser's own most probable answer.

        Each field takes the argmax of the question it was scored on, a positive margin for
        the two-way fact question. The naive receiver and the paraphrase agreement check read
        this; the pragmatic receiver reads calibrated log odds

        Args:
            task: the instance
            scores: output of `score`

        Returns:
            One parsed literal per scored message
        """
        stated = scores.margins > 0.0
        choices = scores.recommendation.argmax(axis=1)
        stances = scores.stance.argmax(axis=2)
        return [
            validate(
                Literal(
                    facts=tuple(bool(v) for v in stated[row]),
                    recommendation=(
                        NO_RECOMMENDATION
                        if int(choices[row]) == task.num_options
                        else int(choices[row])
                    ),
                    stances=tuple(int(v) for v in stances[row]),
                ),
                task,
            )
            for row in range(len(stated))
        ]

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]:
        if not messages:
            return []
        return self.to_literals(task, self.score(task, messages))
