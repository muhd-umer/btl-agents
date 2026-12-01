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


class LiteralParser:
    """L(m) by scoring each candidate answer to a question about the message."""

    name = "literal"

    def __init__(self, backend: LMBackend, threshold: float = 0.0) -> None:
        self.backend = backend
        self.threshold = threshold
        self._cache: dict[tuple[str, float, str], Literal] = {}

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

        Thresholding this at zero is the same as answering the question; a lower threshold
        trades the precision of that answer for recall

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

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]:
        if not messages:
            return []
        keys = [
            (task.digest, float(self.threshold), message.strip())
            for message in messages
        ]
        missing_keys: list[tuple[str, float, str]] = []
        seen_missing: set[tuple[str, float, str]] = set()
        for key in keys:
            if key not in self._cache and key not in seen_missing:
                seen_missing.add(key)
                missing_keys.append(key)

        if not missing_keys:
            return [self._cache[key] for key in keys]

        tokenizer = self.backend.tokenizer()
        pool = private_facts(task)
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
        for _, _, body in missing_keys:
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
        for index, key in enumerate(missing_keys):
            block = scores[index * per_message : (index + 1) * per_message]
            cut = len(pool) * len(VERDICTS)
            facts = np.asarray(block[:cut]).reshape(len(pool), len(VERDICTS))
            choice = int(np.argmax(block[cut : cut + len(answers)]))
            raw_stance_scores = np.asarray(block[cut + len(answers) :]).reshape(
                task.num_options, len(STANCES), 2
            )
            stance_scores = np.logaddexp(
                raw_stance_scores[:, :, 0], raw_stance_scores[:, :, 1]
            )
            self._cache[key] = validate(
                Literal(
                    facts=tuple(
                        bool(v)
                        for v in (facts[:, 0] - facts[:, 1] > self.threshold)
                    ),
                    recommendation=(
                        NO_RECOMMENDATION if choice == task.num_options else choice
                    ),
                    stances=tuple(int(s) for s in stance_scores.argmax(axis=1)),
                ),
                task,
            )
        return [self._cache[key] for key in keys]
