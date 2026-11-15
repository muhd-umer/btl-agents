from __future__ import annotations

from btl.lm.backend import LMBackend
from btl.receivers.parse.base import (
    NO_RECOMMENDATION,
    STANCES,
    Literal,
    Parser,
    literal_codes,
    private_facts,
    stated_facts,
    validate,
)
from btl.receivers.parse.guided import GuidedParser
from btl.receivers.parse.hybrid import HybridParser
from btl.receivers.parse.judge import JudgeParser

PARSERS = {
    JudgeParser.name: JudgeParser,
    GuidedParser.name: GuidedParser,
    HybridParser.name: HybridParser,
}

__all__ = [
    "NO_RECOMMENDATION",
    "PARSERS",
    "STANCES",
    "GuidedParser",
    "HybridParser",
    "JudgeParser",
    "Literal",
    "Parser",
    "build_parser",
    "literal_codes",
    "private_facts",
    "stated_facts",
    "validate",
]


def build_parser(name: str, backend: LMBackend, **options) -> Parser:
    """Construct the parser named in config.

    Args:
        name: a key of PARSERS
        backend: the backend it scores or generates with
        **options: parser-specific settings, such as the hybrid's per-field sources

    Returns:
        The parser

    Raises:
        ValueError: if the name is unknown
    """
    if name not in PARSERS:
        raise ValueError(f"unknown parser {name!r}; choose from {sorted(PARSERS)}")
    return PARSERS[name](backend, **options)
