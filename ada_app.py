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
    QuoteFinder,
    RequestTracker,
    SerialWorker,
    Settings,
    drain,
    format_for_clipboard,
    load_settings,
    save_settings,
)
from ollama_backend import OllamaChat, OllamaEmbedder
from quotes_core import Card
from rerank import Pick

APP_DIR = Path.home() / ".ada_cache"
SETTINGS_PATH = APP_DIR / "settings.json"
POLL_MS = 100          # how often the window collects finished background jobs
REASON_COLOR = ("#1f6aa5", "#5fb3f0")   # (light mode, dark mode)
MUTED_COLOR = ("gray35", "gray65")


TITLE_ROOM = 100  # the title shares its row with the Copy button


class QuoteCard(ctk.CTkFrame):
    """One quote: title, where it's from, the text, and why it fits."""

    def __init__(self, master, pick: Pick, on_copy, wrap: int):
        super().__init__(master, corner_radius=10)
        self.grid_columnconfigure(0, weight=1)
        card = pick.card
        self.labels = []

        title = ctk.CTkLabel(
            self, text=card.title, font=ctk.CTkFont(size=16, weight="bold"),
            anchor="w", justify="left", wraplength=wrap - TITLE_ROOM,
        )
        title.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 0))
        copy = ctk.CTkButton(self, text="Copy", width=64, command=lambda: on_copy(pick))
        copy.grid(row=0, column=1, sticky="ne", padx=(0, 12), pady=(12, 0))

        source = ctk.CTkLabel(
            self, text=card.doc_title, text_color=MUTED_COLOR, font=ctk.CTkFont(size=12),
            anchor="w", justify="left", wraplength=wrap,
        )
        source.grid(row=1, column=0, columnspan=2, sticky="ew", padx=14)

        body = ctk.CTkLabel(self, text=card.body, anchor="w", justify="left", wraplength=wrap)
        body.grid(row=2, column=0, columnspan=2, sticky="ew", padx=14, pady=(6, 12))
        self.title_label = title
        self.labels += [source, body]

        if pick.reason:
            reason = ctk.CTkLabel(
                self, text=f"Why now: {pick.reason}", text_color=REASON_COLOR,
                font=ctk.CTkFont(slant="italic"), anchor="w", justify="left", wraplength=wrap,
            )
            reason.grid(row=3, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 12))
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
        self.last_wrap = 0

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
        self.entry = ctk.CTkEntry(ask, placeholder_text="How are you feeling right now?", height=40)
        self.entry.grid(row=0, column=0, sticky="ew")
        self.entry.bind("<Return>", lambda event: self.find())
        self.find_button = ctk.CTkButton(ask, text="Find quotes", width=120, height=40, command=self.find)
        self.find_button.grid(row=0, column=1, padx=(8, 0))

        self.status_label = ctk.CTkLabel(self, text="", anchor="w", text_color=MUTED_COLOR)
        self.status_label.grid(row=2, column=0, sticky="ew", padx=16)

        self.progress = ctk.CTkProgressBar(self, mode="indeterminate", height=4)
        self.progress.grid(row=3, column=0, sticky="ew", padx=16, pady=(2, 6))
        self.progress.grid_remove()

        self.results = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.results.grid(row=4, column=0, sticky="nsew", padx=8, pady=(0, 12))
        self.results.grid_columnconfigure(0, weight=1)
        self.results.bind("<Configure>", lambda event: self._rewrap())
        self._set_searchable(False)

    def set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    def _busy(self, on: bool) -> None:
        if on:
            self.progress.grid()
            self.progress.start()
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def _set_searchable(self, on: bool) -> None:
        self.find_button.configure(state="normal" if on else "disabled")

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
            card = QuoteCard(self.results, pick, self.copy, wrap)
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
        self.requests.start()  # any search still running belongs to the old folder
        self.ready = False
        self._set_searchable(False)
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
            self.set_status(f"Couldn't read the folder: {error}. Is Ollama running?")
            return  # searching stays off until a folder loads
        self.ready = True
        self._set_searchable(True)
        text = f"{self.finder.card_count} quotes ready."
        if report.errors:
            text += f" {len(report.errors)} file(s) skipped: " + "; ".join(report.errors[:3])
        self.set_status(text)
        self.entry.focus_set()

    # --- searching ----------------------------------------------------------

    def find(self) -> None:
        query = self.entry.get().strip()
        if not query or not self.ready:
            return
        request = self.requests.start()
        self.set_status("Finding quotes…")
        self._busy(True)
        self.index_worker.submit(
            lambda: self.finder.closest(query, CANDIDATES),
            lambda candidates, error: self._found(request, query, candidates, error),
        )

    def _found(self, request: int, query: str, candidates: list[Card] | None, error) -> None:
        if not self.requests.is_current(request):
            return
        if error is not None:
            self._busy(False)
            self.set_status(f"Search failed: {error}. Is Ollama running?")
            return
        if not candidates:
            self._busy(False)
            self._show([])
            self.set_status("No quotes found.")
            return
        # Show the closest matches straight away; the model's picks replace them
        self._show([Pick(card, "") for card in candidates[:SHOWN]])
        self.set_status("Closest matches shown. Ada is choosing the ones that fit you best…")

        def choose():
            if not self.requests.is_current(request):
                return None  # a newer search started while this one waited
            return self.finder.choose(query, candidates, SHOWN)

        self.model_worker.submit(choose, lambda result, error: self._chosen(request, result, error))

    def _chosen(self, request: int, result, error) -> None:
        if not self.requests.is_current(request) or (result is None and error is None):
            return
        self._busy(False)
        if error is not None:
            self.set_status(f"Couldn't choose ({error}); showing closest matches.")
            return
        picks, note = result
        self._show(picks)
        self.set_status(note or "Picked for you.")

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