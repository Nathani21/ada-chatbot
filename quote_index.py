"""The search index: quote cards plus their embedding vectors, cached on disk.

Embedding is passed in as an object with `name`, `embed_documents` and
`embed_query`, so this module never talks to Ollama itself and can be
tested with a fake embedder.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from quotes_core import Card, load_cards

CACHE_VERSION = 1
BATCH_SIZE = 32


class Embedder(Protocol):
    """Anything that turns text into vectors.

    `name` identifies the model and prompt format; changing it makes the
    whole cache rebuild, because vectors from different models don't mix.
    """

    name: str

    def embed_documents(self, cards: list[Card]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class IndexedFile:
    """One document's fingerprint and the cards (with vectors) it produced."""

    sha256: str
    cards: list[Card]
    vectors: list[list[float]]


@dataclass
class Index:
    """Every indexed card, grouped by file name."""

    embedder_name: str
    files: dict[str, IndexedFile] = field(default_factory=dict)

    def entries(self) -> list[tuple[Card, list[float]]]:
        """All (card, vector) pairs, in file-name order."""
        pairs = []
        for name in sorted(self.files, key=str.lower):
            indexed = self.files[name]
            pairs.extend(zip(indexed.cards, indexed.vectors))
        return pairs


@dataclass
class BuildReport:
    """What a build did, for showing to the user."""

    reused: int = 0      # files whose cached vectors were kept
    embedded: int = 0    # files that were (re-)embedded
    removed: int = 0     # cached files no longer in the folder
    errors: list[str] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    """Fingerprint of a file's bytes; any edit changes it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def docx_files(folder: Path) -> list[Path]:
    """The .docx files directly in a folder (any case), without Word lock files."""
    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".docx"
            and not path.name.startswith("~$")
        ),
        key=lambda p: p.name.lower(),
    )


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity: 1 means same direction, 0 unrelated.

    Returns 0.0 for a zero vector or vectors of different lengths instead
    of raising, so one bad vector can't break a search.
    """
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def search(
    index: Index, query_vector: list[float], top_k: int = 20
) -> list[tuple[float, Card]]:
    """The top_k cards closest in meaning to the query, best first."""
    scored = [(cosine(query_vector, vector), card) for card, vector in index.entries()]
    scored.sort(key=lambda pair: (-pair[0], pair[1].id))
    return scored[:top_k]


def build_index(
    folder: Path, embedder: Embedder, previous: Index | None = None
) -> tuple[Index, BuildReport]:
    """Bring the index up to date with the folder.

    Files whose fingerprint matches the previous index keep their vectors;
    only new or changed files are embedded. Unreadable files are reported
    in the BuildReport and left out. A previous index from a different
    embedder is ignored.
    """
    if previous is not None and previous.embedder_name != embedder.name:
        previous = None
    old_files = previous.files if previous else {}

    index = Index(embedder_name=embedder.name)
    report = BuildReport()
    to_embed: list[tuple[str, str, list[Card]]] = []

    for path in docx_files(folder):
        try:
            sha = file_sha256(path)
        except OSError as error:
            report.errors.append(f"{path.name} could not be opened ({error.strerror})")
            continue
        cached = old_files.get(path.name)
        if cached is not None and cached.sha256 == sha:
            index.files[path.name] = cached
            report.reused += 1
            continue
        try:
            cards = load_cards(path)
        except ValueError as error:
            report.errors.append(str(error))
            continue
        to_embed.append((path.name, sha, cards))

    all_cards = [card for _, _, cards in to_embed for card in cards]
    vectors: list[list[float]] = []
    for start in range(0, len(all_cards), BATCH_SIZE):
        batch = all_cards[start : start + BATCH_SIZE]
        batch_vectors = embedder.embed_documents(batch)
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                f"Embedder returned {len(batch_vectors)} vectors for {len(batch)} cards"
            )
        vectors.extend(batch_vectors)

    position = 0
    for name, sha, cards in to_embed:
        count = len(cards)
        index.files[name] = IndexedFile(sha, cards, vectors[position : position + count])
        position += count
        report.embedded += 1

    report.removed = len(set(old_files) - set(index.files))
    return index, report


def save_index(index: Index, path: Path) -> None:
    """Write the index as JSON, atomically (a crash never leaves half a file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": CACHE_VERSION,
        "embedder": index.embedder_name,
        "files": {
            name: {
                "sha256": indexed.sha256,
                "cards": [asdict(card) for card in indexed.cards],
                "vectors": indexed.vectors,
            }
            for name, indexed in index.files.items()
        },
    }
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temp, path)


def load_index(path: Path) -> Index | None:
    """Read a saved index, or None if it's missing, from an older version,
    or damaged (the caller then rebuilds from scratch)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION:
            return None
        index = Index(embedder_name=str(data["embedder"]))
        for name, entry in data["files"].items():
            cards = [Card(**card) for card in entry["cards"]]
            vectors = [[float(x) for x in vector] for vector in entry["vectors"]]
            if len(cards) != len(vectors):
                return None
            index.files[name] = IndexedFile(str(entry["sha256"]), cards, vectors)
        return index
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
