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
    """A model reply; each pick is (id, reason) or (id, reason, fit)."""
    items = []
    for pick in picks:
        item = {"id": pick[0], "reason": pick[1]}
        if len(pick) > 2:
            item["fit"] = pick[2]
        items.append(item)
    return json.dumps({"picks": items})


def cards_and_reasons(picks):
    return [(p.card, p.reason) for p in picks]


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

def test_without_fit_scores_the_model_order_decides():
    picks = parse_picks(reply((3, "Your brother matters."), (1, "Test your certainty.")), CARDS, 5)
    assert cards_and_reasons(picks) == [
        (CARDS[2], "Your brother matters."),
        (CARDS[0], "Test your certainty."),
    ]
    assert picks[0].share > picks[1].share
    assert sum(p.share for p in picks) == pytest.approx(100.0)


def test_fit_scores_set_the_percentages_and_the_order():
    picks = parse_picks(reply((1, "a", 60), (2, "b", 95), (3, "c", 80)), CARDS, 5)
    assert [p.card for p in picks] == [CARDS[1], CARDS[2], CARDS[0]]
    assert [p.share for p in picks] == sorted((p.share for p in picks), reverse=True)
    assert sum(p.share for p in picks) == pytest.approx(100.0)


def test_equal_fits_keep_the_model_order_and_split_evenly():
    picks = parse_picks(reply((2, "b", 80), (1, "a", 80)), CARDS, 5)
    assert [p.card for p in picks] == [CARDS[1], CARDS[0]]
    assert [p.share for p in picks] == [50.0, 50.0]


@pytest.mark.parametrize("bad_fit", ["90", True, None, [90]])
def test_any_unusable_fit_falls_back_to_model_order(bad_fit):
    answer = json.dumps({"picks": [{"id": 1, "reason": "a", "fit": 10},
                                   {"id": 2, "reason": "b", "fit": bad_fit}]})
    picks = parse_picks(answer, CARDS, 5)
    assert [p.card for p in picks] == [CARDS[0], CARDS[1]]
    assert picks[0].share > picks[1].share


def test_fit_scores_are_clamped():
    picks = parse_picks(reply((1, "a", 250), (2, "b", -40)), CARDS, 5)
    assert [p.card for p in picks] == [CARDS[0], CARDS[1]]
    assert picks[0].share == 100.0  # 100 vs 0 after clamping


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
    assert cards_and_reasons(parse_picks(answer, CARDS, 5)) == [(CARDS[1], "kept")]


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

    assert picks == [Pick(CARDS[2], "Fix things with him.", 100.0)]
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