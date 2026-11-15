from __future__ import annotations

from collections.abc import Sequence

from btl.lm.backend import LMBackend
from btl.receivers.parse.base import Literal, Parser, validate
from btl.receivers.parse.guided import GuidedParser
from btl.receivers.parse.judge import JudgeParser
from btl.types import Task

FIELDS = ("facts", "recommendation", "stance")


class HybridParser:
    """Each literal field taken from whichever parser measured better on held-out labels.

    The per-field winners are not stable across scenes: the judge is consistently the more
    precise reader of which observations a message states, but which parser reads the
    recommendation and the stance better has flipped once already. The assignment therefore
    belongs in config, chosen on a selection split and reported on a disjoint one
    """

    name = "hybrid"

    def __init__(
        self,
        backend: LMBackend,
        facts: str = "judge",
        recommendation: str = "guided",
        stance: str = "judge",
    ) -> None:
        self.judge = JudgeParser(backend)
        self.guided = GuidedParser(backend)
        self.sources = {
            "facts": facts,
            "recommendation": recommendation,
            "stance": stance,
        }
        unknown = {v for v in self.sources.values()} - {"judge", "guided"}
        if unknown:
            raise ValueError(f"unknown parser {sorted(unknown)} for a hybrid field")

    def _parser(self, field: str) -> Parser:
        return self.judge if self.sources[field] == "judge" else self.guided

    def parse(self, task: Task, messages: Sequence[str]) -> list[Literal]:
        needed = set(self.sources.values())
        if self.sources["facts"] == "judge" and needed == {"judge"}:
            return self.judge.parse(task, messages)

        parsed = {}
        if "guided" in needed:
            parsed["guided"] = self.guided.parse(task, messages)
        if self.sources["facts"] == "judge" and "judge" not in {
            self.sources["recommendation"],
            self.sources["stance"],
        }:
            facts = self.judge.parse_facts(task, messages)
            parsed["judge"] = [
                Literal(facts=f, recommendation=0, stances=()) for f in facts
            ]
        elif "judge" in needed:
            parsed["judge"] = self.judge.parse(task, messages)

        return [
            validate(
                Literal(
                    facts=parsed[self.sources["facts"]][i].facts,
                    recommendation=parsed[self.sources["recommendation"]][
                        i
                    ].recommendation,
                    stances=parsed[self.sources["stance"]][i].stances,
                ),
                task,
            )
            for i in range(len(messages))
        ]
