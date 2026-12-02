import copy
import zipfile
from pathlib import Path

import pytest
from docx import Document
from docx.enum.style import WD_STYLE_TYPE

from quotes_core import Card, clean, load_cards, load_folder, parse_paragraphs

SAMPLE = [
    ("5 Habits That Cloud Your Thinking", False),
    ("", False),
    ("1. The Rush (Fast Answers)", False),
    ("Deciding before you understand feels efficient. Slow down.", False),
    ("2. The Echo (Same Voices)", False),
    ("Hearing only people who agree with you shrinks your view.", False),
    ("Seek one person who disagrees.", False),
]


def make_docx(path: Path, lines: list[str]) -> Path:
    """Write a .docx. Lines starting with '#' use Word's automatic numbering."""
    document = Document()
    for line in lines:
        if line.startswith("#"):
            document.add_paragraph(line[1:], style="List Number")
        else:
            document.add_paragraph(line)
    document.save(str(path))
    return path


# --- parse_paragraphs -------------------------------------------------------

def test_typed_numbers_make_one_card_per_item():
    cards = parse_paragraphs(SAMPLE, source="a.docx")
    assert [c.title for c in cards] == ["The Rush (Fast Answers)", "The Echo (Same Voices)"]
    assert [c.number for c in cards] == [1, 2]
    assert cards[1].body == (
        "Hearing only people who agree with you shrinks your view. "
        "Seek one person who disagrees."
    )
    assert all(c.doc_title == "5 Habits That Cloud Your Thinking" for c in cards)


def test_word_list_items_are_headings_without_typed_numbers():
    paragraphs = [
        ("Title", False),
        ("The Rush", True),
        ("Slow down.", False),
        ("The Echo", True),
        ("Find a dissenter.", False),
    ]
    cards = parse_paragraphs(paragraphs, source="a.docx")
    assert [(c.title, c.body) for c in cards] == [
        ("The Rush", "Slow down."),
        ("The Echo", "Find a dissenter."),
    ]


@pytest.mark.parametrize("heading", ["1. Title", "1) Title", "12.  Title", "  3 . Title"])
def test_number_formats(heading):
    cards = parse_paragraphs([("Doc", False), (heading, False), ("Body.", False)], "a.docx")
    assert cards[0].title == "Title"


def test_long_numbered_line_is_body_not_heading():
    long_line = "1. " + " ".join(["word"] * 20)
    cards = parse_paragraphs([("Doc", False), ("1. Short", False), (long_line, False)], "a.docx")
    assert len(cards) == 1
    assert cards[0].body.startswith("1. word")


def test_intro_before_first_heading_becomes_its_own_card():
    paragraphs = [("Doc", False), ("A short intro.", False), ("1. First", False), ("Body.", False)]
    cards = parse_paragraphs(paragraphs, "a.docx")
    assert [(c.title, c.body) for c in cards] == [("Doc", "A short intro."), ("First", "Body.")]


def test_no_headings_gives_one_card_per_paragraph():
    paragraphs = [("Doc", False), ("First thought.", False), ("Second thought.", False)]
    cards = parse_paragraphs(paragraphs, "a.docx")
    assert [(c.title, c.body) for c in cards] == [
        ("Doc", "First thought."),
        ("Doc", "Second thought."),
    ]


def test_title_only_document_gives_one_card():
    cards = parse_paragraphs([("Just a title", False)], "a.docx")
    assert [(c.title, c.body) for c in cards] == [("Just a title", "")]


@pytest.mark.parametrize("paragraphs", [[], [("", False), ("   ", False)]])
def test_empty_document_gives_no_cards(paragraphs):
    assert parse_paragraphs(paragraphs, "a.docx") == []


def test_card_id_and_text():
    card = Card("a.docx", "Doc", 2, "The Echo", "Find a dissenter.")
    assert card.id == "a.docx#3"
    assert card.text == "The Echo\nFind a dissenter."


def test_clean_collapses_whitespace():
    assert clean("  two\n lines\t here ") == "two lines here"


# --- reading real .docx files ----------------------------------------------

def test_load_cards_reads_typed_numbers(tmp_path):
    path = make_docx(tmp_path / "habits.docx", [text for text, _ in SAMPLE])
    cards = load_cards(path)
    assert [c.title for c in cards] == ["The Rush (Fast Answers)", "The Echo (Same Voices)"]
    assert cards[0].source == "habits.docx"


def test_load_cards_reads_word_numbering(tmp_path):
    path = make_docx(tmp_path / "auto.docx", ["Doc", "#The Rush", "Slow down.", "#The Echo", "Listen."])
    cards = load_cards(path)
    assert [(c.title, c.body) for c in cards] == [("The Rush", "Slow down."), ("The Echo", "Listen.")]


def test_load_cards_reads_numbering_from_a_custom_style(tmp_path):
    # A style named "Quote Item" that inherits numbering from its base style
    document = Document()
    numbered_base = document.styles.add_style("Numbered Base", WD_STYLE_TYPE.PARAGRAPH)
    numbered_base.element.get_or_add_pPr().append(
        copy.deepcopy(document.styles["List Number"].element.pPr.numPr)
    )
    quote_item = document.styles.add_style("Quote Item", WD_STYLE_TYPE.PARAGRAPH)
    quote_item.base_style = numbered_base
    document.add_paragraph("Doc")
    document.add_paragraph("The Rush", style="Quote Item")
    document.add_paragraph("Slow down.")
    document.add_paragraph("The Echo", style="Quote Item")
    document.add_paragraph("Listen.")
    path = tmp_path / "custom.docx"
    document.save(str(path))

    cards = load_cards(path)

    assert [(c.title, c.body) for c in cards] == [("The Rush", "Slow down."), ("The Echo", "Listen.")]


def test_numbering_switched_off_on_the_paragraph_is_respected(tmp_path):
    document = Document()
    document.add_paragraph("Doc")
    document.add_paragraph("The Rush", style="List Number")
    off = document.add_paragraph("Not a heading", style="List Number")
    num_pr = off._p.get_or_add_pPr().get_or_add_numPr()
    num_pr.get_or_add_numId().val = 0
    path = tmp_path / "off.docx"
    document.save(str(path))

    cards = load_cards(path)

    assert [(c.title, c.body) for c in cards] == [("The Rush", "Not a heading")]


def test_bullets_stay_in_the_body(tmp_path):
    document = Document()
    document.add_paragraph("Doc")
    document.add_paragraph("1. Rush")
    document.add_paragraph("Slow down", style="List Bullet")
    document.add_paragraph("Take a breath", style="List Bullet")
    path = tmp_path / "bullets.docx"
    document.save(str(path))

    cards = load_cards(path)

    assert [(c.title, c.body) for c in cards] == [("Rush", "Slow down Take a breath")]


def _bullet_list_with_override(level_xml: str):
    """A document whose "Rush" heading uses a bullet list plus a level override."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    document = Document()
    numbering = document.part.numbering_part.element
    bullet_num_id = document.styles["List Bullet"].element.pPr.numPr.numId.val
    abstract_id = numbering.xpath(
        f'./w:num[@w:numId="{bullet_num_id}"]/w:abstractNumId/@w:val'
    )[0]
    numbering.append(parse_xml(
        f'<w:num {nsdecls("w")} w:numId="99"><w:abstractNumId w:val="{abstract_id}"/>'
        f'<w:lvlOverride w:ilvl="0">{level_xml}</w:lvlOverride></w:num>'
    ))
    document.add_paragraph("Doc")
    heading = document.add_paragraph("Rush")
    num_pr = heading._p.get_or_add_pPr().get_or_add_numPr()
    num_pr.get_or_add_ilvl().val = 0
    num_pr.get_or_add_numId().val = 99
    document.add_paragraph("Slow down.")
    return document


def test_replacement_level_without_numfmt_is_decimal(tmp_path):
    from docx.oxml.ns import nsdecls

    document = _bullet_list_with_override(f'<w:lvl {nsdecls("w")} w:ilvl="0"/>')
    path = tmp_path / "override.docx"
    document.save(str(path))

    assert [(c.title, c.body) for c in load_cards(path)] == [("Rush", "Slow down.")]


def test_start_override_only_keeps_the_bullet(tmp_path):
    from docx.oxml.ns import nsdecls

    document = _bullet_list_with_override(f'<w:startOverride {nsdecls("w")} w:val="1"/>')
    path = tmp_path / "start-only.docx"
    document.save(str(path))

    cards = load_cards(path)

    assert [(c.title, c.body) for c in cards] == [("Doc", "Rush"), ("Doc", "Slow down.")]


def test_numbering_without_a_value_does_not_crash(tmp_path):
    # <w:numPr><w:numId/></w:numPr> is well-formed XML but has no val
    document = Document()
    broken = document.styles.add_style("Broken", WD_STYLE_TYPE.PARAGRAPH)
    broken.element.get_or_add_pPr().get_or_add_numPr()._add_numId()
    document.add_paragraph("Doc")
    document.add_paragraph("1. Rush")
    document.add_paragraph("Slow down.", style="Broken")
    path = tmp_path / "empty-numid.docx"
    document.save(str(path))

    cards = load_cards(path)

    assert [(c.title, c.body) for c in cards] == [("Rush", "Slow down.")]


def test_load_cards_rejects_malformed_xml(tmp_path):
    good = make_docx(tmp_path / "good.docx", ["Doc", "1. One", "Body."])
    bad = tmp_path / "bad.docx"
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = b"<Types><broken"
            dst.writestr(item, data)
    with pytest.raises(ValueError, match="bad.docx is not a readable Word document"):
        load_cards(bad)


def test_load_cards_rejects_non_docx(tmp_path):
    bad = tmp_path / "fake.docx"
    bad.write_text("not a word file")
    with pytest.raises(ValueError, match="not a readable Word document"):
        load_cards(bad)


def test_load_folder_skips_lock_files_and_reports_bad_files(tmp_path):
    make_docx(tmp_path / "b.docx", ["Doc B", "1. Two", "Body."])
    make_docx(tmp_path / "A.docx", ["Doc A", "1. One", "Body."])
    (tmp_path / "~$b.docx").write_bytes(b"lock")
    (tmp_path / "broken.docx").write_text("nope")
    (tmp_path / "notes.txt").write_text("ignored")

    cards, errors = load_folder(tmp_path)

    assert [c.source for c in cards] == ["A.docx", "b.docx"]  # case-insensitive order
    assert errors == ["broken.docx is not a readable Word document"]


def test_load_folder_matches_extension_in_any_case(tmp_path):
    make_docx(tmp_path / "shout.DOCX", ["Doc", "1. Loud", "Body."])
    (tmp_path / "folder.docx").mkdir()  # a folder with a .docx name is skipped

    cards, errors = load_folder(tmp_path)

    assert [c.source for c in cards] == ["shout.DOCX"]
    assert errors == []


def test_load_folder_empty(tmp_path):
    assert load_folder(tmp_path) == ([], [])