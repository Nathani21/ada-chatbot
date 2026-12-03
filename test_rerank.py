import json

import pytest

from quotes_core import Card
from rerank import (
    MAX_REASON_CHARS,
    RESPONSE_SCHEMA,
    Pick,
    build_messages,
    parse_picks,
    rerank,
)

CARDS = [
    Card("a.docx", "Doc A", 1, "Argue against yourself", "Find three reasons you might be wrong."),
    Card("a.docx", "Doc A", 2, "The Pause", "Wait before you reply."),
    Card("b.docx", "Doc B", 1, "Repair first", "Being right matters less than the relationship."),
]


def reply(*picks):
    return json.dumps({"picks": [{"id": n, "reason": r} for n, r in picks]})


class FakeChat:
    """Stands in for the chat model; records what it was sent."""

    def __init__(self, answer="", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def __call__(self, messages, schema):
        self.calls.append((messages, schema))
        if self.error:
            raise self.error
        return self.answer


# --- build_messages ---------------------------------------------------------

def test_messages_number_the_candidates_from_one():
    messages = build_messages("  I argued with my brother ", CARDS, limit=2)

    assert [m["role"] for m in messages] == ["system", "user"]
    assert "up to 2 quotes" in messages[0]["content"]
    user = messages[1]["content"]
    assert user.startswith("What they wrote: I argued with my brother\n")
    assert "[1] Argue against yourself: Find three reasons you might be wrong." in user
    assert "[3] Repair first: Being right matters less than the relationship." in user


# --- parse_picks ------------------------------------------------------------

def test_picks_keep_the_model_order():
    picks = parse_picks(reply((3, "Your brother matters."), (1, "Test your certainty.")), CARDS, 5)
    assert picks == [Pick(CARDS[2], "Your brother matters."), Pick(CARDS[0], "Test your certainty.")]


def test_unknown_repeated_and_malformed_entries_are_skipped():
    answer = json.dumps({"picks": [
        {"id": 0, "reason": "too low"},
        {"id": 4, "reason": "too high"},
        {"id": True, "reason": "bool"},
        {"id": "2", "reason": "text"},
        "not an object",
        {"id": 2, "reason": "kept"},
        {"id": 2, "reason": "repeat"},
    ]})
    assert parse_picks(answer, CARDS, 5) == [Pick(CARDS[1], "kept")]


def test_picks_stop_at_the_limit():
    assert len(parse_picks(reply((1, "a"), (2, "b"), (3, "c")), CARDS, 2)) == 2


def test_reasons_are_tidied_and_capped():
    picks = parse_picks(json.dumps({"picks": [
        {"id": 1, "reason": "  two\n lines  "},
        {"id": 2},
        {"id": 3, "reason": "x" * 1000},
    ]}), CARDS, 5)
    assert [p.reason for p in picks] == ["two lines", "", "x" * MAX_REASON_CHARS]


@pytest.mark.parametrize("answer", ["not json", "[]", '{"picks": "no"}', "{}"])
def test_unusable_replies_raise(answer):
    with pytest.raises(ValueError):
        parse_picks(answer, CARDS, 5)


# --- rerank -----------------------------------------------------------------

def test_rerank_returns_the_models_picks():
    chat = FakeChat(reply((3, "Fix things with him.")))

    picks, note = rerank("I argued with my brother", CARDS, chat, limit=2)

    assert picks == [Pick(CARDS[2], "Fix things with him.")]
    assert note is None
    assert chat.calls[0][1] == RESPONSE_SCHEMA


def test_rerank_falls_back_when_the_model_fails():
    picks, note = rerank("q", CARDS, FakeChat(error=ConnectionError("refused")), limit=2)

    assert picks == [Pick(CARDS[0], ""), Pick(CARDS[1], "")]
    assert "refused" in note


def test_rerank_falls_back_on_bad_json():
    picks, note = rerank("q", CARDS, FakeChat("oops"), limit=1)
    assert picks == [Pick(CARDS[0], "")]
    assert note.startswith("Reranking unavailable")


def test_rerank_falls_back_when_nothing_is_picked():
    picks, note = rerank("q", CARDS, FakeChat(reply()), limit=2)
    assert [p.card for p in picks] == CARDS[:2]
    assert note == "The model picked nothing; showing closest matches."


def test_rerank_with_no_candidates_skips_the_model():
    chat = FakeChat(reply((1, "x")))
    assert rerank("q", [], chat) == ([], None)
    assert chat.calls == []


def test_zero_limit_skips_the_model():
    chat = FakeChat(reply((1, "x")))
    assert rerank("q", CARDS, chat, limit=0) == ([], None)
    assert chat.calls == []


def test_negative_limit_is_rejected():
    with pytest.raises(ValueError, match="negative"):
        rerank("q", CARDS, FakeChat(reply((1, "x"))), limit=-1)


def test_parse_picks_with_zero_limit_returns_nothing():
    assert parse_picks(reply((1, "a"), (2, "b")), CARDS, 0) == []