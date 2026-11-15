from __future__ import annotations

import pytest

pytestmark = pytest.mark.gpu


def chat_ids(tokenizer, text: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def test_score_obeys_the_chain_rule_over_the_span(backend):
    """Splitting a span must not change its total, which pins the prefix/span boundary."""
    tokenizer = backend.tokenizer()
    prefix = chat_ids(tokenizer, "Name one European capital.")
    span = tokenizer.encode(
        " Paris is the capital of France.", add_special_tokens=False
    )

    whole = backend.score([prefix], [span])[0]
    head = backend.score([prefix], [span[:3]])[0]
    tail = backend.score([prefix + span[:3]], [span[3:]])[0]
    assert whole == pytest.approx(head + tail, abs=1e-4)


def test_score_conditions_on_the_prefix(backend):
    tokenizer = backend.tokenizer()
    span = tokenizer.encode(" Paris.", add_special_tokens=False)
    a = backend.score([chat_ids(tokenizer, "Name one European capital.")], [span])[0]
    b = backend.score([chat_ids(tokenizer, "Name one chemical element.")], [span])[0]
    assert a > b


def test_score_is_reproducible(backend):
    tokenizer = backend.tokenizer()
    prefix, span = chat_ids(tokenizer, "Name one city."), tokenizer.encode(
        " Oslo.", add_special_tokens=False
    )
    assert backend.score([prefix], [span]) == backend.score([prefix], [span])


def test_score_rejects_misaligned_arguments(backend):
    tokenizer = backend.tokenizer()
    prefix = chat_ids(tokenizer, "Name one city.")
    with pytest.raises(ValueError, match="prefixes but"):
        backend.score([prefix, prefix], [[1]])


def test_generation_stops_on_a_declared_stop_token(backend):
    tokenizer = backend.tokenizer()
    stops = backend.stop_token_ids()
    assert stops

    prompt = chat_ids(tokenizer, "Reply with the single word: yes")
    generated = backend.generate([prompt], max_tokens=64, seeds=[0])[0]
    if generated.finish_reason == "stop":
        assert generated.token_ids[-1] in stops
    else:
        assert generated.token_ids[-1] not in stops


def test_generate_rejects_a_seed_count_mismatch(backend):
    tokenizer = backend.tokenizer()
    with pytest.raises(ValueError, match="prompts but"):
        backend.generate([chat_ids(tokenizer, "hi")], max_tokens=4, seeds=[0, 1])


def test_distinct_seeds_give_distinct_messages(backend):
    tokenizer = backend.tokenizer()
    prompt = chat_ids(tokenizer, "Invent a short sentence about the sea.")
    draws = backend.generate([prompt] * 8, max_tokens=24, seeds=list(range(8)))
    assert len({d.token_ids for d in draws}) > 1
