"""Try the quote search from a terminal before the app has a window.

    python ada_cli.py "C:\\Users\\You\\Documents\\Quotes" "I feel stuck after an argument"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ollama_backend import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, OllamaChat, OllamaEmbedder
from quote_index import build_index, cache_path_for, load_index, save_index, search
from rerank import Pick, rerank

CACHE_DIR = Path.home() / ".ada_cache"
CANDIDATES = 15  # how many similar cards the chat model chooses from


def positive_int(text: str) -> int:
    """argparse type for --top: a whole number of at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def candidate_count(top: int, use_rerank: bool) -> int:
    """How many similar cards to fetch: the model's pool when reranking,
    otherwise exactly what the user asked to see."""
    return CANDIDATES if use_rerank else top


def main() -> int:
    parser = argparse.ArgumentParser(description="Find quotes that fit how you feel.")
    parser.add_argument("folder", type=Path, help="folder with your .docx quote files")
    parser.add_argument("query", help="how you feel, in your own words")
    parser.add_argument("--top", type=positive_int, default=5, help="how many quotes to show")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    parser.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL, help="Ollama model that picks quotes")
    parser.add_argument("--no-rerank", action="store_true", help="show plain similarity results")
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"Folder not found: {args.folder}")
        return 1

    embedder = OllamaEmbedder(args.model)
    cache_path = cache_path_for(args.folder, CACHE_DIR)
    started = time.perf_counter()
    try:
        index, report = build_index(args.folder, embedder, load_index(cache_path))
        save_index(index, cache_path)
        query_vector = embedder.embed_query(args.query)
    except Exception as error:  # Ollama not running, model not pulled, ...
        print(f"Couldn't reach Ollama: {error}")
        print(f"Is Ollama running, and have you run: ollama pull {args.model}?")
        return 1

    print(
        f"Indexed {len(index.entries())} cards in {time.perf_counter() - started:.1f}s "
        f"({report.embedded} files embedded, {report.reused} reused, "
        f"{report.removed} removed)"
    )
    for message in report.errors:
        print(f"  skipped: {message}")

    top_k = candidate_count(args.top, use_rerank=not args.no_rerank)
    candidates = [card for _, card in search(index, query_vector, top_k=top_k)]
    if args.no_rerank:
        picks, note = [Pick(card, "") for card in candidates[: args.top]], None
    else:
        started = time.perf_counter()
        picks, note = rerank(args.query, candidates, OllamaChat(args.chat_model), args.top)
        print(f"Picked by {args.chat_model} in {time.perf_counter() - started:.1f}s")
    if note:
        print(note)
    print()

    if any(pick.share is not None for pick in picks):
        print("Percentages compare these quotes with each other and add up to 100%;")
        print("they are not absolute scores (a single quote always shows 100%).")
        print()
    for pick in picks:
        share = f"[{pick.share:5.1f}%] " if pick.share is not None else ""
        print(f"{share}{pick.card.title}  ({pick.card.doc_title})")
        print(f"   {pick.card.body}")
        if pick.reason:
            print(f"   -> {pick.reason}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())