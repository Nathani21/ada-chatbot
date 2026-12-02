import json
import zlib
from pathlib import Path

import pytest
from docx import Document

from quote_index import (
    CACHE_VERSION,
    Index,
    build_index,
    cache_path_for,
    cosine,
    docx_files,
    load_index,
    save_index,
    search,
)
from quotes_core import Card

DIMENSIONS = 64


def word_vector(text: str) -> list[float]:
    """A deterministic bag-of-words vector: shared words mean similar vectors."""
    vector = [0.0] * DIMENSIONS
    for word in text.lower().replace(".", " ").split():
        vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
    return vector


class FakeEmbedder:
    """Stands in for Ollama and records what it was asked to embed."""

    def __init__(self, name: str = "fake-v1"):
        self.name = name
        self.document_calls: list[list[str]] = []

    def embed_documents(self, cards):
        self.document_calls.append([card.id for card in cards])
        return [word_vector(card.text) for card in cards]

    def embed_query(self, text):
        return word_vector(text)

    @property
    def embedded_ids(self):
        return [card_id for call in self.document_calls for card_id in call]


def make_docx(path: Path, lines: list[str]) -> Path:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    document.save(str(path))
    return path


@pytest.fixture
def folder(tmp_path):
    quotes = tmp_path / "quotes"
    quotes.mkdir()
    make_docx(quotes / "anger.docx", ["Anger", "1. Pause", "Breathe before you reply to an argument."])
    make_docx(quotes / "money.docx", ["Money", "1. Budget", "Track every expense and save money monthly."])
    return quotes


# --- building ---------------------------------------------------------------

def test_first_build_embeds_every_card(folder):
    embedder = FakeEmbedder()
    index, report = build_index(folder, embedder)

    assert sorted(embedder.embedded_ids) == ["anger.docx#1", "money.docx#1"]
    assert (report.embedded, report.reused, report.removed, report.errors) == (2, 0, 0, [])
    assert len(index.entries()) == 2
    assert index.embedder_name == "fake-v1"


def test_unchanged_files_are_not_embedded_again(folder):
    first, _ = build_index(folder, FakeEmbedder())
    embedder = FakeEmbedder()

    index, report = build_index(folder, embedder, previous=first)

    assert embedder.document_calls == []
    assert (report.embedded, report.reused) == (0, 2)
    assert index.entries() == first.entries()


def test_only_new_and_changed_files_are_embedded(folder):
    first, _ = build_index(folder, FakeEmbedder())
    make_docx(folder / "money.docx", ["Money", "1. Invest", "Spend less than you earn."])
    make_docx(folder / "sleep.docx", ["Sleep", "1. Rest", "Sleep eight hours."])
    embedder = FakeEmbedder()

    index, report = build_index(folder, embedder, previous=first)

    assert sorted(embedder.embedded_ids) == ["money.docx#1", "sleep.docx#1"]
    assert (report.embedded, report.reused) == (2, 1)
    assert index.files["money.docx"].cards[0].title == "Invest"


def test_deleted_files_leave_the_index(folder):
    first, _ = build_index(folder, FakeEmbedder())
    (folder / "money.docx").unlink()

    index, report = build_index(folder, FakeEmbedder(), previous=first)

    assert list(index.files) == ["anger.docx"]
    assert report.removed == 1


def test_a_different_embedder_rebuilds_everything(folder):
    first, _ = build_index(folder, FakeEmbedder("fake-v1"))
    embedder = FakeEmbedder("fake-v2")

    index, report = build_index(folder, embedder, previous=first)

    assert report.embedded == 2 and report.reused == 0
    assert index.embedder_name == "fake-v2"


def test_unreadable_files_are_reported_and_skipped(folder):
    (folder / "broken.docx").write_text("not a word file")
    (folder / "~$anger.docx").write_bytes(b"lock")

    index, report = build_index(folder, FakeEmbedder())

    assert report.errors == ["broken.docx is not a readable Word document"]
    assert sorted(index.files) == ["anger.docx", "money.docx"]


def test_cards_are_embedded_in_batches_in_order(tmp_path):
    lines = ["Many"] + [f"{n}. Item {n}" for n in range(1, 71)]
    make_docx(tmp_path / "many.docx", lines)
    embedder = FakeEmbedder()

    index, _ = build_index(tmp_path, embedder)

    assert [len(call) for call in embedder.document_calls] == [32, 32, 6]
    cards = index.files["many.docx"].cards
    assert [vector for _, vector in index.entries()] == [word_vector(c.text) for c in cards]


def test_wrong_number_of_vectors_raises(folder):
    class ShortEmbedder(FakeEmbedder):
        def embed_documents(self, cards):
            return super().embed_documents(cards)[:-1]

    with pytest.raises(RuntimeError, match="returned 1 vectors for 2 cards"):
        build_index(folder, ShortEmbedder())


def test_docx_files_ignores_other_files(tmp_path):
    make_docx(tmp_path / "b.DOCX", ["B"])
    make_docx(tmp_path / "a.docx", ["A"])
    (tmp_path / "~$a.docx").write_bytes(b"lock")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "sub.docx").mkdir()

    assert [p.name for p in docx_files(tmp_path)] == ["a.docx", "b.DOCX"]


# --- searching --------------------------------------------------------------

def test_search_puts_the_closest_meaning_first(folder):
    index, _ = build_index(folder, FakeEmbedder())

    results = search(index, word_vector("argument reply anger"), top_k=2)

    assert [card.id for _, card in results] == ["anger.docx#1", "money.docx#1"]
    assert results[0][0] > results[1][0]


def test_search_respects_top_k(folder):
    index, _ = build_index(folder, FakeEmbedder())
    assert len(search(index, word_vector("anything"), top_k=1)) == 1


def test_search_on_an_empty_index():
    assert search(Index("fake-v1"), [1.0, 0.0]) == []


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1.0, 0.0], [2.0, 0.0], 1.0),
        ([1.0, 0.0], [0.0, 3.0], 0.0),
        ([1.0, 0.0], [-1.0, 0.0], -1.0),
        ([0.0, 0.0], [1.0, 0.0], 0.0),   # zero vector
        ([1.0], [1.0, 0.0], 0.0),        # different lengths
    ],
)
def test_cosine(a, b, expected):
    assert cosine(a, b) == pytest.approx(expected)


# --- saving and loading -----------------------------------------------------

def test_save_and_load_round_trip(folder, tmp_path):
    index, _ = build_index(folder, FakeEmbedder())
    path = tmp_path / "cache" / "index.json"

    save_index(index, path)

    assert load_index(path) == index
    assert [p.name for p in path.parent.iterdir()] == ["index.json"]  # no temp files left


def test_failed_save_removes_only_its_own_temp_file(folder, tmp_path, monkeypatch):
    index, _ = build_index(folder, FakeEmbedder())
    path = tmp_path / "index.json"
    other_writer = tmp_path / "index.json.other.tmp"
    other_writer.write_text("someone else's write in progress")

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("quote_index.os.replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        save_index(index, path)

    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["index.json.other.tmp"]


def test_each_folder_gets_its_own_cache_file(tmp_path):
    cache_dir = tmp_path / "cache"
    first = cache_path_for(tmp_path / "a", cache_dir)
    second = cache_path_for(tmp_path / "b", cache_dir)

    assert first != second
    assert first.parent == cache_dir and first.suffix == ".json"
    assert cache_path_for(tmp_path / "a" / ".." / "a", cache_dir) == first  # same folder


def test_switching_folders_keeps_both_caches(folder, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    make_docx(other / "sleep.docx", ["Sleep", "1. Rest", "Sleep eight hours."])
    cache_dir = tmp_path / "cache"
    for quotes in (folder, other):
        index, _ = build_index(quotes, FakeEmbedder())
        save_index(index, cache_path_for(quotes, cache_dir))

    embedder = FakeEmbedder()
    previous = load_index(cache_path_for(folder, cache_dir))
    _, report = build_index(folder, embedder, previous)

    assert embedder.document_calls == []
    assert report.reused == 2


def test_cards_survive_the_round_trip(folder, tmp_path):
    index, _ = build_index(folder, FakeEmbedder())
    save_index(index, tmp_path / "index.json")
    card = load_index(tmp_path / "index.json").files["anger.docx"].cards[0]
    assert card == Card("anger.docx", "Anger", 1, "Pause", "Breathe before you reply to an argument.")


def test_deeply_nested_cache_loads_as_none(tmp_path):
    path = tmp_path / "index.json"
    path.write_text("[" * 100_000 + "]" * 100_000)
    assert load_index(path) is None

def test_load_missing_file(tmp_path):
    assert load_index(tmp_path / "nope.json") is None


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        json.dumps({"version": CACHE_VERSION + 1, "embedder": "x", "files": {}}),
        json.dumps({"version": CACHE_VERSION, "files": {}}),
        json.dumps({
            "version": CACHE_VERSION,
            "embedder": "x",
            "files": {"a.docx": {"sha256": "1", "cards": [], "vectors": [[1.0]]}},
        }),
    ],
    ids=["not-json", "wrong-shape", "newer-version", "no-embedder", "count-mismatch"],
)
def test_damaged_cache_loads_as_none(tmp_path, content):
    path = tmp_path / "index.json"
    path.write_text(content)
    assert load_index(path) is None


GOOD_CARD = {"source": "a.docx", "doc_title": "Doc", "number": 1, "title": "T", "body": "B"}


def cache_with(cards, vectors, sha="abc"):
    return json.dumps({
        "version": CACHE_VERSION,
        "embedder": "fake-v1",
        "files": {"a.docx": {"sha256": sha, "cards": cards, "vectors": vectors}},
    })


@pytest.mark.parametrize(
    "content",
    [
        cache_with([GOOD_CARD], ["12"]),                                  # string, not a list
        cache_with([GOOD_CARD], [[]]),                                    # empty vector
        cache_with([GOOD_CARD], [[1.0, "2"]]),                            # text in a vector
        cache_with([GOOD_CARD], [[1.0, True]]),                           # bool in a vector
        cache_with([GOOD_CARD], [[1.0, 10 ** 400]]),                      # overflows float
        '{"version": 1, "embedder": "fake-v1", "files": {"a.docx": {"sha256": "abc", '
        '"cards": [' + json.dumps(GOOD_CARD) + '], "vectors": [[1.0, NaN]]}}}',  # not finite
        cache_with([{**GOOD_CARD, "number": "1"}], [[1.0]]),              # number as text
        cache_with([{**GOOD_CARD, "number": True}], [[1.0]]),             # number as bool
        cache_with([{**GOOD_CARD, "title": None}], [[1.0]]),              # missing value
        cache_with([{**GOOD_CARD, "extra": 1}], [[1.0]]),                 # unknown field
        cache_with(["not a card"], [[1.0]]),
        cache_with([GOOD_CARD], [[1.0]], sha=123),                        # sha not text
        json.dumps({"version": CACHE_VERSION, "embedder": "x", "files": []}),
        json.dumps({"version": CACHE_VERSION, "embedder": "x", "files": {"a.docx": "x"}}),
    ],
)
def test_wrongly_typed_cache_loads_as_none(tmp_path, content):
    path = tmp_path / "index.json"
    path.write_text(content)
    assert load_index(path) is None