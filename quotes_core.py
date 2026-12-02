"""Pure logic for Ada's quote finder: turn Word documents into quote cards.

This module must not import any UI code, so it can be tested on its own.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError

# "1. The Labeling Trap (The Box)" or "2) The Memory Filter"
NUMBERED_HEADING = re.compile(r"^\s*(\d{1,3})\s*[.)]\s+(.+)$")
# A numbered line longer than this is treated as body text, not a heading
MAX_HEADING_WORDS = 15


@dataclass(frozen=True)
class Card:
    """One quote card: a numbered item from a document, or a whole paragraph."""

    source: str      # file name, e.g. "5 Mental Habits.docx"
    doc_title: str   # the document's first line
    number: int      # position in the document, starting at 1
    title: str       # the item's heading (the doc title when there is none)
    body: str        # the explanation under the heading

    @property
    def id(self) -> str:
        """A stable identifier, unique within a folder."""
        return f"{self.source}#{self.number}"

    @property
    def text(self) -> str:
        """The text used for search: heading plus body."""
        return f"{self.title}\n{self.body}".strip()


def clean(text: str) -> str:
    """Collapse runs of whitespace (including line breaks) into single spaces."""
    return " ".join(text.split())


def _heading_title(text: str, is_list_item: bool) -> str | None:
    """Return the heading text if this paragraph starts a new item, else None.

    A heading is short and either typed with a number ("1. Title") or
    formatted as a Word numbered list item (the number isn't in the text).
    """
    if len(text.split()) > MAX_HEADING_WORDS:
        return None
    match = NUMBERED_HEADING.match(text)
    if match:
        return match.group(2).strip()
    if is_list_item:
        return text
    return None


def parse_paragraphs(
    paragraphs: list[tuple[str, bool]], source: str
) -> list[Card]:
    """Turn (text, is_list_item) pairs from one document into cards.

    The first non-empty paragraph is the document title. Each numbered
    heading starts a card and the paragraphs after it form its body.
    A document with no numbered headings gives one card per paragraph.
    """
    lines = [(clean(text), is_list) for text, is_list in paragraphs]
    lines = [(text, is_list) for text, is_list in lines if text]
    if not lines:
        return []

    doc_title = lines[0][0]
    rest = lines[1:]

    sections: list[tuple[str, list[str]]] = []
    for text, is_list in rest:
        heading = _heading_title(text, is_list)
        if heading is not None:
            sections.append((heading, []))
        elif sections:
            sections[-1][1].append(text)
        else:
            # Text before the first heading: an intro, kept as its own card
            sections.append(("", [text]))

    has_headings = any(title for title, _ in sections)
    if not has_headings:
        sections = [(doc_title, [text]) for text, _ in rest]
        if not sections:  # a document that is only a title
            sections = [(doc_title, [])]

    cards = []
    for title, body in sections:
        cards.append(
            Card(
                source=source,
                doc_title=doc_title,
                number=len(cards) + 1,
                title=title or doc_title,
                body=" ".join(body),
            )
        )
    return cards


def _numbering_flag(element) -> bool | None:
    """Read numbering from one pPr owner (a paragraph or a style).

    True: numbered. False: numbering explicitly switched off (numId 0).
    None: this level says nothing, so look further up the style chain.
    """
    ppr = element.pPr
    if ppr is None or ppr.numPr is None or ppr.numPr.numId is None:
        return None
    return ppr.numPr.numId.val != 0


def _is_list_item(paragraph) -> bool:
    """True when Word numbers the paragraph, directly or through its style.

    Styles can carry numbering and inherit it from their base style, and
    their names don't have to start with "List Number", so the whole style
    chain is checked. Direct formatting on the paragraph wins.
    """
    flag = _numbering_flag(paragraph._p)
    if flag is not None:
        return flag
    style = paragraph.style
    seen = set()
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)  # guards against a looping style chain
        flag = _numbering_flag(style.element)
        if flag is not None:
            return flag
        style = style.base_style
    return False


def load_cards(path: Path) -> list[Card]:
    """Read one .docx file into cards. Raises ValueError for unreadable files."""
    try:
        document = Document(str(path))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, XMLSyntaxError) as error:
        raise ValueError(f"{path.name} is not a readable Word document") from error
    paragraphs = [(p.text, _is_list_item(p)) for p in document.paragraphs]
    return parse_paragraphs(paragraphs, source=path.name)


def load_folder(folder: Path) -> tuple[list[Card], list[str]]:
    """Read every .docx in a folder (not subfolders).

    Returns the cards and a list of error messages for files that could not
    be read, so one bad file never stops the rest. The extension is matched
    case-insensitively (".DOCX" too) on every platform. Word's temporary
    lock files ("~$name.docx") are skipped.
    """
    cards: list[Card] = []
    errors: list[str] = []
    paths = [
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".docx"
    ]
    for path in sorted(paths, key=lambda p: p.name.lower()):
        if path.name.startswith("~$"):
            continue
        try:
            cards.extend(load_cards(path))
        except ValueError as error:
            errors.append(str(error))
    return cards, errors
