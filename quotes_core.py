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
from docx.oxml.exceptions import InvalidXmlError
from lxml import etree
from lxml.etree import XMLSyntaxError

# "1. The Labeling Trap (The Box)" or "2) The Memory Filter"
NUMBERED_HEADING = re.compile(r"^\s*(\d{1,3})\s*[.)]\s+(.+)$")
# A numbered line longer than this is treated as body text, not a heading
MAX_HEADING_WORDS = 15
# WordprocessingML namespace for XPath queries
W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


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


def _heading_title(text: str, is_numbered: bool) -> str | None:
    """Return the heading text if this paragraph starts a new item, else None.

    A heading is short and either typed with a number ("1. Title") or
    formatted as a Word numbered list item (the number isn't in the text).
    """
    if len(text.split()) > MAX_HEADING_WORDS:
        return None
    match = NUMBERED_HEADING.match(text)
    if match:
        return match.group(2).strip()
    if is_numbered:
        return text
    return None


def parse_paragraphs(
    paragraphs: list[tuple[str, bool]], source: str
) -> list[Card]:
    """Turn (text, is_numbered) pairs from one document into cards.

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


def _xpath(element, path: str) -> list:
    """Run an XPath with the "w:" prefix on any element.

    python-docx only knows "w:" on elements it has a class for; others
    (such as a lvl inside a lvlOverride) are plain lxml elements.
    """
    return etree.XPath(path, namespaces=W_NS)(element)


def _first_int(element, xpath: str) -> int | None:
    """The first value matched by an XPath, as an int (None if missing or bad).

    Reading raw attributes instead of python-docx's typed properties means a
    malformed value (for example a numId with no val) can't raise.
    """
    values = _xpath(element, xpath)
    try:
        return int(values[0]) if values else None
    except ValueError:
        return None


def _numbering_ref(paragraph) -> tuple[int | None, int]:
    """Find the list (numId) and level (ilvl) Word applies to a paragraph.

    Numbering can be set directly on the paragraph or come from its style,
    which can inherit from a base style, so the whole chain is checked.
    The closest setting wins; numId 0 means numbering is switched off.
    """
    num_id = None
    ilvl = None
    owners = [paragraph._p]
    style = paragraph.style
    seen = set()
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)  # guards against a looping style chain
        owners.append(style.element)
        style = style.base_style
    for owner in owners:
        if num_id is None:
            num_id = _first_int(owner, "./w:pPr/w:numPr/w:numId/@w:val")
        if ilvl is None:
            ilvl = _first_int(owner, "./w:pPr/w:numPr/w:ilvl/@w:val")
    return num_id, ilvl or 0


def _number_format(numbering, num_id: int, ilvl: int) -> str | None:
    """Word's number format for a list level ("decimal", "bullet", ...).

    Returns None when the list doesn't exist (Word then shows no number).
    A replacement level in a lvlOverride wins over the abstract definition,
    and a level without a numFmt is decimal, Word's default.
    """
    nums = _xpath(numbering, f'./w:num[@w:numId="{num_id}"]')
    if not nums:
        return None
    # A replacement level replaces the abstract one completely, so its
    # missing numFmt means decimal. An override holding only a
    # startOverride keeps the abstract level.
    replacement = _xpath(nums[0], f'./w:lvlOverride[@w:ilvl="{ilvl}"]/w:lvl')
    if replacement:
        formats = _xpath(replacement[0], "./w:numFmt/@w:val")
        return formats[0] if formats else "decimal"
    abstract_id = _first_int(nums[0], "./w:abstractNumId/@w:val")
    formats = _xpath(
        numbering,
        f'./w:abstractNum[@w:abstractNumId="{abstract_id}"]'
        f'/w:lvl[@w:ilvl="{ilvl}"]/w:numFmt/@w:val'
    )
    return formats[0] if formats else "decimal"


def _is_numbered(paragraph, numbering) -> bool:
    """True when Word shows a number (not a bullet) before the paragraph."""
    num_id, ilvl = _numbering_ref(paragraph)
    if not num_id or numbering is None:
        return False
    number_format = _number_format(numbering, num_id, ilvl)
    return number_format not in (None, "bullet", "none")


def _numbering_root(document):
    """The document's numbering definitions, or None if it has none."""
    try:
        return document.part.numbering_part.element
    except (NotImplementedError, KeyError):
        return None


def load_cards(path: Path) -> list[Card]:
    """Read one .docx file into cards. Raises ValueError for unreadable files."""
    try:
        document = Document(str(path))
        numbering = _numbering_root(document)
        paragraphs = [(p.text, _is_numbered(p, numbering)) for p in document.paragraphs]
    except (
        PackageNotFoundError,
        zipfile.BadZipFile,
        KeyError,
        XMLSyntaxError,
        InvalidXmlError,
    ) as error:
        raise ValueError(f"{path.name} is not a readable Word document") from error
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