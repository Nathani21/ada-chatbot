"""Try the quote search from a terminal before the app has a window.

    python ada_cli.py "C:\\Users\\You\\Documents\\Quotes" "I feel stuck after an argument"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ollama_backend import DEFAULT_EMBED_MODEL, OllamaEmbedder
from quote_index import build_index, load_index, save_index, search

CACHE_PATH = Path.home() / ".ada_cache" / "index.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Find quotes that fit how you feel.")
    parser.add_argument("folder", type=Path, help="folder with your .docx quote files")
    parser.add_argument("query", help="how you feel, in your own words")
    parser.add_argument("--top", type=int, default=5, help="how many quotes to show")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    args = parser.parse_args()

    if not args.folder.is_dir():
        print(f"Folder not found: {args.folder}")
        return 1

    embedder = OllamaEmbedder(args.model)
    started = time.perf_counter()
    try:
        index, report = build_index(args.folder, embedder, load_index(CACHE_PATH))
        save_index(index, CACHE_PATH)
        query_vector = embedder.embed_query(args.query)
    except Exception as error:  # Ollama not running, model not pulled, ...
        print(f"Couldn't reach Ollama: {error}")
        print(f"Is Ollama running, and have you run: ollama pull {args.model}?")
        return 1

    seconds = time.perf_counter() - started
    print(
        f"Indexed {len(index.entries())} cards in {seconds:.1f}s "
        f"({report.embedded} files embedded, {report.reused} reused, "
        f"{report.removed} removed)"
    )
    for message in report.errors:
        print(f"  skipped: {message}")
    print()

    for score, card in search(index, query_vector, top_k=args.top):
        print(f"[{score:.2f}] {card.title}  ({card.doc_title})")
        print(f"       {card.body}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
