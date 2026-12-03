import queue
import threading

import pytest

from ada_service import (
    QuoteFinder,
    RequestTracker,
    SerialWorker,
    Settings,
    drain,
    format_for_clipboard,
    load_settings,
    save_settings,
)
from quotes_core import Card
from rerank import Pick
from test_quote_index import FakeEmbedder, make_docx


class FakeChat:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def __call__(self, messages, schema):
        self.calls += 1
        return self.answer


@pytest.fixture
def folder(tmp_path):
    quotes = tmp_path / "quotes"
    quotes.mkdir()
    make_docx(quotes / "anger.docx", ["Anger", "1. Pause", "Breathe before you reply to an argument."])
    make_docx(quotes / "money.docx", ["Money", "1. Budget", "Track every expense and save money monthly."])
    return quotes


def make_finder(tmp_path, answer='{"picks": [{"id": 1, "reason": "Fits now."}]}'):
    return QuoteFinder(FakeEmbedder(), FakeChat(answer), tmp_path / "cache")


# --- settings ---------------------------------------------------------------

def test_settings_round_trip(tmp_path):
    path = tmp_path / "app" / "settings.json"
    save_settings(Settings(folder="C:/Quotes"), path)
    assert load_settings(path) == Settings(folder="C:/Quotes")
    assert [p.name for p in path.parent.iterdir()] == ["settings.json"]


@pytest.mark.parametrize(
    "content",
    ["", "not json", "[]", '{"folder": 3}', '{"folder": ""}', "[" * 100_000],
)
def test_damaged_settings_fall_back_to_defaults(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content)
    assert load_settings(path) == Settings()


def test_missing_settings_are_defaults(tmp_path):
    assert load_settings(tmp_path / "nope.json") == Settings()


# --- RequestTracker ---------------------------------------------------------

def test_only_the_latest_request_is_current():
    tracker = RequestTracker()
    first = tracker.start()
    second = tracker.start()
    assert not tracker.is_current(first)
    assert tracker.is_current(second)


def test_tracker_numbers_are_unique_across_threads():
    tracker = RequestTracker()
    numbers = []
    lock = threading.Lock()

    def worker():
        for _ in range(200):
            number = tracker.start()
            with lock:
                numbers.append(number)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(numbers) == list(range(1, 1001))


# --- SerialWorker -----------------------------------------------------------

def wait_for(outbox, count):
    """Collect `count` finished jobs (with a timeout so a bug can't hang CI)."""
    return [outbox.get(timeout=5) for _ in range(count)]


def test_worker_runs_jobs_in_order_and_reports_results():
    outbox = queue.Queue()
    worker = SerialWorker(outbox, "test")
    order = []
    for n in range(3):
        worker.submit(lambda n=n: order.append(n) or n * 10, lambda result, error: None)

    finished = wait_for(outbox, 3)

    assert order == [0, 1, 2]
    assert [f.result for f in finished] == [0, 10, 20]
    assert all(f.error is None for f in finished)
    worker.stop()


def test_worker_hands_errors_to_on_done():
    outbox = queue.Queue()
    worker = SerialWorker(outbox, "test")

    def boom():
        raise ConnectionError("Ollama not running")

    worker.submit(boom, lambda result, error: None)
    worker.submit(lambda: "still alive", lambda result, error: None)
    first, second = wait_for(outbox, 2)

    assert isinstance(first.error, ConnectionError)
    assert second.result == "still alive"  # one failure doesn't kill the worker
    worker.stop()


def test_worker_thread_never_blocks_closing():
    worker = SerialWorker(queue.Queue(), "test")
    assert worker.thread.daemon
    worker.stop()
    worker.thread.join(timeout=5)
    assert not worker.thread.is_alive()


def test_drain_calls_on_done_on_the_calling_thread():
    outbox = queue.Queue()
    worker = SerialWorker(outbox, "test")
    seen = []
    worker.submit(lambda: 42, lambda result, error: seen.append((result, error, threading.current_thread().name)))
    outbox_item = outbox.get(timeout=5)
    outbox.put(outbox_item)

    assert drain(outbox) == 1
    assert seen == [(42, None, threading.current_thread().name)]
    assert drain(outbox) == 0
    worker.stop()


# --- QuoteFinder ------------------------------------------------------------

def test_open_folder_indexes_and_caches(folder, tmp_path):
    finder = make_finder(tmp_path)

    report = finder.open_folder(folder)

    assert finder.card_count == 2
    assert report.embedded == 2
    assert len(list((tmp_path / "cache").glob("index-*.json"))) == 1


def test_reopening_reuses_the_cache(folder, tmp_path):
    make_finder(tmp_path).open_folder(folder)
    finder = make_finder(tmp_path)

    report = finder.open_folder(folder)

    assert (report.embedded, report.reused) == (0, 2)
    assert finder.embedder.document_calls == []


def test_open_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_finder(tmp_path).open_folder(tmp_path / "gone")


def test_closest_before_opening_or_with_blank_query(folder, tmp_path):
    finder = make_finder(tmp_path)
    assert finder.closest("anything") == []
    finder.open_folder(folder)
    assert finder.closest("   ") == []


def test_closest_ranks_by_meaning(folder, tmp_path):
    finder = make_finder(tmp_path)
    finder.open_folder(folder)
    cards = finder.closest("argument reply anger", count=1)
    assert [c.id for c in cards] == ["anger.docx#1"]


def test_choose_uses_the_chat_model(folder, tmp_path):
    finder = make_finder(tmp_path)
    finder.open_folder(folder)
    candidates = finder.closest("argument reply anger")

    picks, note = finder.choose("argument", candidates)

    assert picks == [Pick(candidates[0], "Fits now.")]
    assert note is None
    assert finder.chat.calls == 1


def test_choose_falls_back_on_a_bad_reply(folder, tmp_path):
    finder = make_finder(tmp_path, answer="nonsense")
    finder.open_folder(folder)
    candidates = finder.closest("argument")

    picks, note = finder.choose("argument", candidates, limit=1)

    assert picks == [Pick(candidates[0], "")]
    assert note is not None


def test_clipboard_text():
    pick = Pick(Card("a.docx", "Doc", 1, "Pause", "Breathe first."), "Fits.")
    assert format_for_clipboard(pick) == "Pause\nBreathe first."