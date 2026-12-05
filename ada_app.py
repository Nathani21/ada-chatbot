"""Ada: type how you feel, get quotes from your own collection that fit.

The window only draws things and reacts to clicks. All the work happens in
ada_service.QuoteFinder on background threads, so the window never freezes
while Ollama thinks. Run with:

    python ada_app.py
"""

from __future__ import annotations

import queue
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk

from ada_service import (
    CANDIDATES,
    SHOWN,
    normalize_query,
    query_action,
    QuoteFinder,
    RequestTracker,
    SerialWorker,
    Settings,
    drain,
    format_for_clipboard,
    friendly_error,
    load_settings,
    save_settings,
)
from ollama_backend import OllamaChat, OllamaEmbedder
from quotes_core import Card
from rerank import Pick

APP_DIR = Path.home() / ".ada_cache"
SETTINGS_PATH = APP_DIR / "settings.json"
POLL_MS = 100          # how often the window collects finished background jobs
TYPE_PAUSE_MS = 400    # search this long after the last keystroke
CHOOSE_PAUSE_MS = 1500 # then let the model choose if typing stays paused
ACCENT = ("#1f6aa5", "#1f6aa5")
REASON_COLOR = ("#1f6aa5", "#5fb3f0")   # (light mode, dark mode)
MUTED_COLOR = ("gray35", "gray65")
BADGE_COLOR = ("gray82", "gray25")

TITLE_ROOM = 180  # the title shares its row with the percentage and Copy button


class QuoteCard(ctk.CTkFrame):
    """One quote: its percentage, title, source, text, and why it fits.

    The best match (top=True) gets a highlighted badge and border.
    """

    def __init__(self, master, pick: Pick, on_copy, wrap: int, top: bool):
        super().__init__(
            master, corner_radius=10,
            border_width=2 if top else 0, border_color=ACCENT,
        )
        self.grid_columnconfigure(1, weight=1)
        card = pick.card
        self.labels = []

        if pick.share is not None:
            badge = ctk.CTkLabel(
                self, text=f"{pick.share:.1f}%", width=64, height=28, corner_radius=6,
                fg_color=ACCENT if top else BADGE_COLOR,
                text_color="white" if top else MUTED_COLOR,
                font=ctk.CTkFont(size=13, weight="bold"),
            )
            badge.grid(row=0, column=0, sticky="nw", padx=(14, 0), pady=(12, 0))

        title = ctk.CTkLabel(
            self, text=card.title, font=ctk.CTkFont(size=16, weight="bold"),
            anchor="w", justify="left", wraplength=wrap - TITLE_ROOM,
        )
        title.grid(row=0, column=1, sticky="ew", padx=12, pady=(12, 0))
        copy = ctk.CTkButton(self, text="Copy", width=64, command=lambda: on_copy(pick))
        copy.grid(row=0, column=2, sticky="ne", padx=(0, 12), pady=(12, 0))

        source = ctk.CTkLabel(
            self, text=card.doc_title, text_color=MUTED_COLOR, font=ctk.CTkFont(size=12),
            anchor="w", justify="left", wraplength=wrap,
        )
        source.grid(row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(4, 0))

        body = ctk.CTkLabel(self, text=card.body, anchor="w", justify="left", wraplength=wrap)
        body.grid(row=2, column=0, columnspan=3, sticky="ew", padx=14, pady=(6, 12))
        self.title_label = title
        self.labels += [source, body]

        if pick.reason:
            reason = ctk.CTkLabel(
                self, text=f"Why now: {pick.reason}", text_color=REASON_COLOR,
                font=ctk.CTkFont(slant="italic"), anchor="w", justify="left", wraplength=wrap,
            )
            reason.grid(row=3, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 12))
            self.labels.append(reason)

    def set_wrap(self, wrap: int) -> None:
        self.title_label.configure(wraplength=wrap - TITLE_ROOM)
        for label in self.labels:
            label.configure(wraplength=wrap)


class AdaApp(ctk.CTk):
    def __init__(self, finder: QuoteFinder, chat: OllamaChat):
        super().__init__()
        self.finder = finder
        self.chat = chat
        self.settings = load_settings(SETTINGS_PATH)
        self.outbox: queue.Queue = queue.Queue()
        # Indexing and similarity search share the index, so they run in order
        # on one worker; the slow reranking gets its own so typing a new
        # search never waits behind it.
        self.index_worker = SerialWorker(self.outbox, "index")
        self.model_worker = SerialWorker(self.outbox, "model")
        self.requests = RequestTracker()   # searches
        self.loads = RequestTracker()      # folder loads
        self.cards: list[QuoteCard] = []
        self.ready = False
        self.is_busy = False
        self.last_wrap = 0
        self.last_query: str | None = None   # the last text actually searched
        self.type_timer: str | None = None   # pending search after typing
        self.choose_timer: str | None = None # pending model choice after a pause

        self.title("Ada · quotes for the moment")
        self.geometry("820x720")
        self.minsize(560, 480)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(4, weight=1)
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)

        self.after(POLL_MS, self._poll)
        self.model_worker.submit(self.chat.warm_up, lambda result, error: None)
        if self.settings.folder and Path(self.settings.folder).is_dir():
            self.open_folder(Path(self.settings.folder))
        else:
            self.set_status("Choose your quotes folder to begin.")

    # --- layout -------------------------------------------------------------

    def _build(self) -> None:
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 4))
        top.grid_columnconfigure(0, weight=1)
        self.folder_label = ctk.CTkLabel(top, text="No folder chosen", anchor="w", text_color=MUTED_COLOR)
        self.folder_label.grid(row=0, column=0, sticky="ew")
        self.folder_button = ctk.CTkButton(top, text="Choose folder", width=120, command=self.choose_folder)
        self.folder_button.grid(row=0, column=1, padx=(8, 0))

        ask = ctk.CTkFrame(self, fg_color="transparent")
        ask.grid(row=1, column=0, sticky="ew", padx=16, pady=8)
        ask.grid_columnconfigure(0, weight=1)
        self.entry = ctk.CTkEntry(
            ask, placeholder_text="How are you feeling right now? Just start typing…", height=40
        )
        self.entry.grid(row=0, column=0, sticky="ew")
        # Search as you type; Enter skips the pause and lets Ada choose now
        self.entry.bind("<KeyRelease>", self._typed)
        self.entry.bind("<Return>", lambda event: self._search(choose_after_ms=0, force=True))

        self.status_label = ctk.CTkLabel(self, text="", anchor="w", text_color=MUTED_COLOR)
        self.status_label.grid(row=2, column=0, sticky="ew", padx=16)

        self.progress = ctk.CTkProgressBar(self, mode="indeterminate", height=4)
        self.progress.grid(row=3, column=0, sticky="ew", padx=16, pady=(2, 6))
        self.progress.grid_remove()

        self.results = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.results.grid(row=4, column=0, sticky="nsew", padx=8, pady=(0, 12))
        self.results.grid_columnconfigure(0, weight=1)
        self.results.bind("<Configure>", lambda event: self._rewrap())

    def set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    def _busy(self, on: bool) -> None:
        """Show or hide the moving progress bar (safe to call repeatedly)."""
        if on == self.is_busy:
            return
        self.is_busy = on
        if on:
            self.progress.grid()
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def _scaling(self) -> float:
        """The display scaling CustomTkinter applies (1.25 at 125%, ...)."""
        try:
            return float(ctk.ScalingTracker.get_widget_scaling(self))
        except Exception:  # fall back to asking Tk for the screen's DPI
            return max(self.winfo_fpixels("1i") / 96, 1.0)

    def _wrap_width(self) -> int:
        """Text width for quote cards, in CustomTkinter's unscaled units.

        winfo_width is in real pixels, but CustomTkinter multiplies
        wraplength by the display scaling, so divide first. The margin
        leaves room for the card's padding and the scrollbar.
        """
        width = self.results.winfo_width() / self._scaling()
        return max(int(width) - 80, 300)

    def _rewrap(self) -> None:
        wrap = self._wrap_width()
        if wrap == self.last_wrap:  # height changes also fire <Configure>
            return
        self.last_wrap = wrap
        for card in self.cards:
            card.set_wrap(wrap)

    def _show(self, picks: list[Pick]) -> None:
        for card in self.cards:
            card.destroy()
        self.cards = []
        wrap = self._wrap_width()
        for row, pick in enumerate(picks):
            card = QuoteCard(self.results, pick, self.copy, wrap, top=row == 0)
            card.grid(row=row, column=0, sticky="ew", padx=8, pady=6)
            self.cards.append(card)

    # --- folder -------------------------------------------------------------

    def choose_folder(self) -> None:
        start = self.settings.folder or str(Path.home() / "Documents")
        chosen = filedialog.askdirectory(parent=self, initialdir=start, mustexist=True,
                                         title="Choose your quotes folder")
        if not chosen:  # cancelled
            return
        self.settings = Settings(folder=chosen)
        try:
            save_settings(self.settings, SETTINGS_PATH)
        except OSError:
            pass  # remembering the folder is a convenience; searching still works
        self.open_folder(Path(chosen))

    def open_folder(self, folder: Path) -> None:
        load = self.loads.start()
        self._cancel_search()  # any search still running belongs to the old folder
        self.ready = False
        self._show([])
        self.folder_label.configure(text=str(folder))
        self.set_status("Reading your quotes… the first time can take a minute or two.")
        self._busy(True)
        self.index_worker.submit(
            lambda: self.finder.open_folder(folder),
            lambda report, error: self._folder_opened(load, report, error),
        )

    def _folder_opened(self, load: int, report, error) -> None:
        if not self.loads.is_current(load):
            return  # the user picked another folder while this one loaded
        self._busy(False)
        if error is not None:
            self.set_status(f"Couldn't read the folder. {friendly_error(error)}")
            return  # searching stays off until a folder loads
        self.ready = True
        text = f"{self.finder.card_count} quotes ready. Start typing how you feel."
        if report.errors:
            text += f" {len(report.errors)} file(s) skipped: " + "; ".join(report.errors[:3])
        self.set_status(text)
        self.entry.focus_set()
        self._search()  # anything typed while the folder loaded

    # --- searching -----------------------------------------------------------

    def _cancel_timer(self, timer: str | None) -> None:
        if timer is not None:
            self.after_cancel(timer)

    def _cancel_search(self) -> None:
        """Stop waiting on anything from the previous search."""
        self._cancel_timer(self.type_timer)
        self._cancel_timer(self.choose_timer)
        self.type_timer = self.choose_timer = None
        self.requests.start()
        self.last_query = None

    def _typed(self, event=None) -> None:
        """Restart the short pause after every keystroke."""
        self._cancel_timer(self.type_timer)
        self.type_timer = self.after(TYPE_PAUSE_MS, self._search)

    def _search(self, choose_after_ms: int = CHOOSE_PAUSE_MS, force: bool = False) -> None:
        """Show the closest matches for what's typed, then let Ada choose."""
        self._cancel_timer(self.type_timer)
        self.type_timer = None
        if not self.ready:
            return
        text = self.entry.get()
        action = query_action(text, self.last_query)
        if action == "clear":
            self._cancel_search()
            self._busy(False)
            self._show([])
            self.set_status(f"{self.finder.card_count} quotes ready. Start typing how you feel.")
            return
        if action == "too_short" and not force:
            # The text changed, so anything pending for the old text is stale
            self._cancel_search()
            self._busy(False)
            self._show([])
            self.set_status("Keep typing…")
            return
        if action == "skip" and not force:
            return
        query = normalize_query(text)
        self._cancel_timer(self.choose_timer)
        self.choose_timer = None
        self.last_query = query
        request = self.requests.start()
        self._busy(True)
        self.index_worker.submit(
            lambda: self.finder.matches(query, CANDIDATES, SHOWN),
            lambda result, error: self._found(request, query, result, error, choose_after_ms),
        )

    def _found(self, request: int, query: str, result, error, choose_after_ms: int) -> None:
        if not self.requests.is_current(request):
            return
        if error is not None:
            self._busy(False)
            self.last_query = None  # so the same text is searched again once fixed
            self.set_status(friendly_error(error))
            return
        pool, preview = result
        if not pool:
            self._busy(False)
            self._show([])
            self.set_status("No quotes found.")
            return
        self._show(preview)
        self._busy(False)
        self.set_status("Closest matches. Pause for a moment and Ada will choose the best fit…")
        self.choose_timer = self.after(
            choose_after_ms, lambda: self._choose(request, query, pool)
        )

    def _choose(self, request: int, query: str, pool: list[Card]) -> None:
        self.choose_timer = None
        if not self.requests.is_current(request):
            return

        def choose():
            if not self.requests.is_current(request):
                return None  # a newer search started while this one waited
            return self.finder.choose(query, pool, SHOWN)

        self._busy(True)
        self.set_status("Ada is choosing the ones that fit you best…")
        self.model_worker.submit(choose, lambda result, error: self._chosen(request, result, error))

    def _chosen(self, request: int, result, error) -> None:
        if not self.requests.is_current(request) or (result is None and error is None):
            return
        self._busy(False)
        if error is not None:
            self.set_status(f"{friendly_error(error)} Showing closest matches.")
            return
        picks, note = result
        if note:  # the model failed; keep the closest matches on screen
            self.set_status(note)
            return
        self._show(picks)
        self.set_status("Picked for you. Percentages show how well each fits compared with the others.")

    def copy(self, pick: Pick) -> None:
        self.clipboard_clear()
        self.clipboard_append(format_for_clipboard(pick))
        self.set_status(f"Copied “{pick.card.title}”.")

    # --- plumbing -----------------------------------------------------------

    def _poll(self) -> None:
        drain(self.outbox)
        self.after(POLL_MS, self._poll)

    def close(self) -> None:
        self.index_worker.stop()
        self.model_worker.stop()
        self.destroy()


def main() -> None:
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    chat = OllamaChat()
    finder = QuoteFinder(OllamaEmbedder(), chat, APP_DIR)
    AdaApp(finder, chat).mainloop()


if __name__ == "__main__":
    main()