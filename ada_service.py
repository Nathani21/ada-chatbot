"""What the window needs, without any window code: settings, the quote
finder, and a guard against out-of-date search results.

Kept free of UI imports so it can be tested; the window (ada_app.py) only
calls these and draws the results.
"""

from __future__ import annotations

import json
import os
import queue
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from quote_index import (
    BuildReport,
    Embedder,
    Index,
    build_index,
    cache_path_for,
    load_index,
    save_index,
    search,
)
from quotes_core import Card
from rerank import ChatFunction, Pick, rerank
from shares import SIMILARITY_TEMPERATURE, softmax_shares

CANDIDATES = 15  # how many similar cards the chat model chooses from
SHOWN = 5        # how many quotes the window shows
MIN_QUERY_CHARS = 3  # don't search on one or two letters


def normalize_query(text: str) -> str:
    """What the user typed, with runs of spaces collapsed."""
    return " ".join(text.split())


def query_action(text: str, last_searched: str | None) -> str:
    """What typing should do now.

    "clear": the box is empty. "skip": only spacing or letter case changed
    since the last search (e.g. an arrow key or Shift). "too_short": fewer
    than MIN_QUERY_CHARS characters, so wait for more. "search": new text.
    """
    query = normalize_query(text)
    if not query:
        return "clear"
    if query.lower() == (last_searched or "").lower():
        return "skip"
    if len(query) < MIN_QUERY_CHARS:
        return "too_short"
    return "search"


def should_search(text: str, last_searched: str | None) -> bool:
    """True when typing has produced a new query worth searching."""
    return query_action(text, last_searched) == "search"


# --- settings ---------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    """What the app remembers between runs."""

    folder: str | None = None


def load_settings(path: Path) -> Settings:
    """Read settings, falling back to defaults if missing or damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return Settings()
    folder = data.get("folder") if isinstance(data, dict) else None
    return Settings(folder=folder if isinstance(folder, str) and folder else None)


def save_settings(settings: Settings, path: Path) -> None:
    """Write settings atomically, through a temporary file of our own."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as temp:
            json.dump({"folder": settings.folder}, temp)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


# --- stale results ----------------------------------------------------------

class RequestTracker:
    """Numbers each request so slow, out-of-date answers can be ignored.

    If you search, then search again before the first reranking finishes,
    the first answer arrives late and must not replace the second.
    Safe to call from several threads.
    """

    def __init__(self) -> None:
        self._latest = 0
        self._lock = threading.Lock()

    def start(self) -> int:
        """Begin a new request and return its number."""
        with self._lock:
            self._latest += 1
            return self._latest

    def is_current(self, request: int) -> bool:
        """True only for the most recent request."""
        with self._lock:
            return request == self._latest


# --- background work --------------------------------------------------------

@dataclass(frozen=True)
class Finished:
    """A finished job, waiting in the outbox for the window to handle it."""

    on_done: Callable[[Any, BaseException | None], None]
    result: Any
    error: BaseException | None


class SerialWorker:
    """Runs jobs one at a time, in order, on a background thread.

    Results are never handed to the window directly (Tk widgets must only
    be touched from the main thread). They go into a shared outbox queue,
    which the window empties on a timer and calls each job's on_done.
    The thread is a daemon, so closing the app never waits for a slow
    model call to finish.
    """

    def __init__(self, outbox: "queue.Queue[Finished]", name: str):
        self.outbox = outbox
        self.jobs: "queue.Queue[tuple[Callable[[], Any], Callable] | None]" = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self.thread.start()

    def submit(self, job: Callable[[], Any], on_done: Callable[[Any, BaseException | None], None]) -> None:
        """Queue job(); its result or exception goes to on_done via the outbox."""
        self.jobs.put((job, on_done))

    def stop(self) -> None:
        """Finish the current job, then stop (queued jobs are dropped)."""
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
        self.jobs.put(None)

    def _loop(self) -> None:
        while True:
            item = self.jobs.get()
            if item is None:
                return
            job, on_done = item
            try:
                self.outbox.put(Finished(on_done, job(), None))
            except Exception as error:  # handed to the window, never lost
                self.outbox.put(Finished(on_done, None, error))


def drain(outbox: "queue.Queue[Finished]") -> int:
    """Call on_done for every finished job in the outbox. Main thread only.

    Returns how many were handled.
    """
    handled = 0
    while True:
        try:
            finished = outbox.get_nowait()
        except queue.Empty:
            return handled
        finished.on_done(finished.result, finished.error)
        handled += 1


# --- finding quotes ---------------------------------------------------------

class QuoteFinder:
    """Indexes one quote folder and answers searches against it.

    The embedder and chat model are passed in, so tests use fakes. Methods
    are meant to run on a background thread; open_folder and the search
    methods must not run at the same time (the window prevents that).
    """

    def __init__(self, embedder: Embedder, chat: ChatFunction, cache_dir: Path):
        self.embedder = embedder
        self.chat = chat
        self.cache_dir = cache_dir
        self.folder: Path | None = None
        self.index: Index | None = None

    @property
    def card_count(self) -> int:
        """How many cards are searchable right now."""
        return len(self.index.entries()) if self.index else 0

    def open_folder(self, folder: Path) -> BuildReport:
        """Index a folder (re-embedding only new or changed files) and save the cache.

        Raises FileNotFoundError if the folder is gone; errors from the
        embedder (for example Ollama not running) pass through.
        """
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
        cache_path = cache_path_for(folder, self.cache_dir)
        index, report = build_index(folder, self.embedder, load_index(cache_path))
        save_index(index, cache_path)
        self.folder, self.index = folder, index
        return report

    def closest(self, query: str, count: int = CANDIDATES) -> list[Card]:
        """The cards most similar in meaning to the query, best first."""
        if self.index is None or not query.strip():
            return []
        vector = self.embedder.embed_query(query)
        return [card for _, card in search(self.index, vector, top_k=count)]

    def matches(
        self, query: str, count: int = CANDIDATES, shown: int = SHOWN
    ) -> tuple[list[Card], list[Pick]]:
        """The model's pool of similar cards, plus the top few to show now.

        The shown cards carry percentages from their similarity scores, so
        the closest match gets the biggest share.
        """
        if self.index is None or not query.strip():
            return [], []
        vector = self.embedder.embed_query(query)
        scored = search(self.index, vector, top_k=max(count, shown))
        top = scored[:shown]
        shares = softmax_shares([score for score, _ in top], SIMILARITY_TEMPERATURE)
        preview = [Pick(card, "", share) for (_, card), share in zip(top, shares)]
        return [card for _, card in scored[:count]], preview

    def choose(
        self, query: str, candidates: list[Card], limit: int = SHOWN
    ) -> tuple[list[Pick], str | None]:
        """Let the chat model pick what fits; falls back to similarity order."""
        return rerank(query, candidates, self.chat, limit)


OLLAMA_DOWN = "Ollama isn't running. Open Ollama from the Start menu, then keep typing."


def friendly_error(error: BaseException) -> str:
    """A short message for the status line instead of a raw exception."""
    text = str(error)
    if isinstance(error, ConnectionError) or "connect" in text.lower():
        return OLLAMA_DOWN
    if "not found" in text.lower() and "model" in text.lower():
        return f"A model is missing ({text}). Run the ollama pull commands from the README."
    return f"Something went wrong: {text}"


def format_for_clipboard(pick: Pick) -> str:
    """The text copied when you press Copy on a quote."""
    return f"{pick.card.title}\n{pick.card.body}"