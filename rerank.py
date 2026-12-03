"""Second search stage: a chat model picks the quotes that fit the moment.

Embedding search finds cards on the same *topic*. This step reads what the
person wrote and the candidates, works out what they need right now, and
picks the best few with a one-line reason each.

The chat model is passed in as a function, so this module never talks to
Ollama itself and can be tested with a fake.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from quotes_core import Card

# (messages, JSON schema) -> the model's reply text
ChatFunction = Callable[[list[dict], dict], str]

MAX_REASON_CHARS = 300

SYSTEM_PROMPT = """\
You help someone find quotes from their personal collection that fit their moment.

Read what they wrote. Work out what happened and what would genuinely help them \
right now: a challenge to their thinking, calm, perspective, encouragement, or a \
practical next step. Then choose, from the numbered candidates, up to {limit} quotes \
that best meet that need, best first.

Rules:
- Prefer quotes that speak to their situation over quotes that only share words with it.
- Skip candidates that don't fit. Fewer good picks beat padding.
- For each pick, write one short sentence (under 25 words) to them ("you") saying why it fits now.
- Use only candidate numbers from the list."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "reason"],
            },
        }
    },
    "required": ["picks"],
}


@dataclass(frozen=True)
class Pick:
    """A chosen card and why it fits (empty reason when reranking was skipped)."""

    card: Card
    reason: str


def build_messages(query: str, candidates: list[Card], limit: int) -> list[dict]:
    """The chat messages: instructions, then the person's words and numbered candidates."""
    lines = [f"What they wrote: {query.strip()}", "", "Candidates:"]
    for number, card in enumerate(candidates, start=1):
        lines.append(f"[{number}] {card.title}: {card.body}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(limit=limit)},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_picks(reply: str, candidates: list[Card], limit: int) -> list[Pick]:
    """Turn the model's JSON reply into picks.

    Numbers outside the candidate list, repeats and malformed entries are
    skipped rather than trusted. Raises ValueError if the reply isn't the
    expected JSON at all.
    """
    data = json.loads(reply)
    if not isinstance(data, dict) or not isinstance(data.get("picks"), list):
        raise ValueError("reply has no picks list")

    picks: list[Pick] = []
    seen: set[int] = set()
    for item in data["picks"]:
        if len(picks) >= limit:
            break
        if not isinstance(item, dict):
            continue
        number = item.get("id")
        reason = item.get("reason")
        if isinstance(number, bool) or not isinstance(number, int):
            continue
        if not 1 <= number <= len(candidates) or number in seen:
            continue
        seen.add(number)
        text = " ".join(reason.split()) if isinstance(reason, str) else ""
        picks.append(Pick(candidates[number - 1], text[:MAX_REASON_CHARS]))
    return picks


def rerank(
    query: str, candidates: list[Card], chat: ChatFunction, limit: int = 5
) -> tuple[list[Pick], str | None]:
    """Ask the chat model to choose the best candidates for this moment.

    Returns the picks and None, or, if the model can't be reached or gives
    an unusable answer, the top candidates in similarity order (no reasons)
    and a short message saying why. Search always returns something.
    A limit of 0 returns nothing without calling the model; a negative
    limit raises ValueError.
    """
    if limit < 0:
        raise ValueError("limit can't be negative")
    if not candidates or limit == 0:
        return [], None
    fallback = [Pick(card, "") for card in candidates[:limit]]
    try:
        reply = chat(build_messages(query, candidates, limit), RESPONSE_SCHEMA)
        picks = parse_picks(reply, candidates, limit)
    except Exception as error:  # network, model missing, bad JSON, ...
        return fallback, f"Reranking unavailable ({error}); showing closest matches."
    if not picks:
        return fallback, "The model picked nothing; showing closest matches."
    return picks, None