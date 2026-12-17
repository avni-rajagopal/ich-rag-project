"""Ingestion tests, grounded in the real ICH corpus (see conftest.py).

Layout:
    1. normalize_block      - pure string cases (always run), inputs taken from ICH text; also
                              Symbol-font decoding and footnote-marker detection
    2. manifest             - corpus.toml loading and rejection of bad entries
    3. page extraction      - known facts about the ICH PDFs (blank pages, image-only pages,
                              running headers)
    4. chunking             - offset invariant, size, overlap, coverage over every real page
    5. SQLite index         - schema, FTS5, embeddings and index_meta, idempotent rebuild,
                              failed run keeps the old index
"""

import hashlib
import logging
import re
import shutil
import sqlite3
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from pydantic import ValidationError

from groundwork.config import Settings
from groundwork.embed import Embedder
from groundwork.ingest import (
    PARAGRAPH_SEP,
    chunk_page,
    extract_page_paragraphs,
    extract_pages,
    find_repeated_paragraphs,
    find_toc_paragraphs,
    ingest,
    is_footnote_marker,
    is_toc_entry,
    load_manifest,
    normalize_block,
)
from groundwork.ingest import Paragraph
from groundwork.models import ManifestEntry, Page, make_chunk_id
from groundwork.symbol_font import decode_symbol_font, is_symbol_font

from .conftest import CORPUS_DIR, MANIFEST, TEST_EMBEDDING_DIM

EXPECTED_DOC_IDS = ["ich-q1a-r2", "ich-q6a", "ich-q8-r2", "ich-q9-r1", "ich-q10"]

# the running header printed at the top of each document's pages (from the sanity check)
RUNNING_HEADERS = {
    "ich-q1a-r2": "Stability Testing of New Drug Substances and Products",
    "ich-q6a": "Specifications: New Chemical Drug Substances and Products",
    "ich-q8-r2": "Pharmaceutical Development",
    "ich-q9-r1": "ICH Q9(R1) Guideline",
    "ich-q10": "Pharmaceutical Quality System",
}
HEADER = RUNNING_HEADERS["ich-q1a-r2"]


def _entry(doc_id: str) -> ManifestEntry:
    return next(e for e in load_manifest(MANIFEST) if e.doc_id == doc_id)


def _write_manifest(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


# ---------------------------------------------------------------------------
# 1. normalize_block
# ---------------------------------------------------------------------------


# each raw PDF snippet normalizes to the expected clean text
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # line-end hyphens are kept: every one in the ICH corpus is a real compound
        ("long-\nterm storage condition", "long-term storage condition"),
        ("proposed re-\ntest period", "proposed re-test period"),
        ("a 12-\nmonth study", "a 12-month study"),
        ("Quality risk-\nbased decision-\nmaking", "Quality risk-based decision-making"),
        # soft hyphen (U+00AD) is invisible in the PDF and must not split a word
        ("accel­erated testing", "accelerated testing"),
        # NFKC: ligature, non-breaking space, degree-Celsius sign
        ("drug product speciﬁcation", "drug product specification"),
        ("25°C ± 2°C", "25°C ± 2°C"),
        ("40℃", "40°C"),
        # whitespace collapses to single spaces; control characters are dropped
        ("  STABILITY TESTING\nOF NEW\tDRUG  SUBSTANCES \n", "STABILITY TESTING OF NEW DRUG SUBSTANCES"),
        ("Q1A(R2)\x00\x07", "Q1A(R2)"),
        ("   \n\t ", ""),
    ],
)
def test_normalize_block(raw: str, expected: str) -> None:
    assert normalize_block(raw) == expected


# a real Q1A table row (°, ±, /, %) passes through normalization unchanged
def test_normalize_block_leaves_table_notation_intact() -> None:
    row = "Accelerated 40°C ± 2°C/75% RH ± 5% RH 6 months"
    assert normalize_block(row) == row


# Symbol-font private-use codepoints decode to Unicode (Q1A p9 writes ± as U+F0B1)
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("25  2°C/60% RH  5% RH", "25 ± 2°C/60% RH ± 5% RH"),
        (" Pharmaceutical Development", "• Pharmaceutical Development"),
        ("    ", "≤ ≥ × μ Δ"),
        # ordinary text, and a Symbol byte with no Unicode equivalent, are left alone
        ("25°C ± 2°C", "25°C ± 2°C"),
        ("", ""),
    ],
)
def test_decode_symbol_font(raw: str, expected: str) -> None:
    assert decode_symbol_font(raw) == expected


@pytest.mark.parametrize(
    ("font", "expected"),
    [("SymbolMT", True), ("ABCDEF+Symbol", True), ("Wingdings", False), ("ArialMT", False)],
)
def test_is_symbol_font(font: str, expected: bool) -> None:
    assert is_symbol_font(font) is expected


# superscript digits/symbols glued to a word are markers; exponents and ordinals are not
@pytest.mark.parametrize(
    ("text", "superscript", "preceding", "expected"),
    [
        # markers from Q8(R2): "design space¹", "quality*", "(PAT)*"
        ("1", True, "shows how concepts and tools (e.g., design space", True),
        ("*", True, "It is important to recognize that quality", True),
        ("*", True, "process analytical technology (PAT)", True),
        ("1", True, "release testing", True),
        # exponents: after a digit or a unit
        ("6", True, "a count of 10", False),
        ("2", True, "surface area in m", False),
        ("3", True, "volume in cm", False),
        # ordinal suffix (Q9 "2nd Edition"), a non-superscript digit, an empty span
        ("nd", True, ", 2", False),
        ("1", False, "design space", False),
        (" ", True, "Pharmaceutical Quality System). ", False),
        # a digit with nothing before it on the line is kept
        ("1", True, "", False),
    ],
)
def test_is_footnote_marker(text: str, superscript: bool, preceding: str, expected: bool) -> None:
    assert is_footnote_marker(text, superscript, preceding) is expected


# TOC entries (dot leaders, with or without a page number) and the TOC heading are dropped;
# ellipses, decimals and body text that merely names a section are not
@pytest.mark.parametrize(
    ("paragraph", "expected"),
    [
        # entries from the ICH TOC pages
        ("2.4 Design Space ..............................................", True),
        ("2.1.4. Container Closure System ............................ 2", True),
        ("Appendix 1. Differing Approaches to Pharmaceutical Development ........ 18", True),
        ("2.2.8. Stability Commitment .......................... ", True),
        ("3.1 Overview . . . . . . . . . . 4", True),
        ("TABLE OF CONTENTS", True),
        ("Contents", True),
        # body text
        ("4.1 Management Review of the Pharmaceutical Quality System Management should", False),
        ("e.g., heat, humidity, light... and so on", False),
        ("Tests include assay, impurities, etc....", False),
        ("See section 2.1.4.1.", False),
        ("The contents of the container should be described.", False),
    ],
)
def test_is_toc_entry(paragraph: str, expected: bool) -> None:
    assert is_toc_entry(paragraph) is expected


# ---------------------------------------------------------------------------
# 2. Manifest
# ---------------------------------------------------------------------------


# the real corpus.toml loads all five ICH entries, each with title, file and URL
def test_real_manifest_loads() -> None:
    entries = load_manifest(MANIFEST)
    assert [e.doc_id for e in entries] == EXPECTED_DOC_IDS
    assert all(e.title and e.file.endswith(".pdf") and e.source_url for e in entries)


# a misspelled field ("titel") is rejected, not silently ignored
def test_manifest_rejects_field_typo(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path / "c.toml", '[ich-q10]\nfile = "Q10.pdf"\ntitel = "Q10"\n')
    with pytest.raises(ValidationError, match="titel"):
        load_manifest(path)


# an entry without the required title is rejected
def test_manifest_rejects_missing_title(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path / "c.toml", '[ich-q10]\nfile = "Q10.pdf"\n')
    with pytest.raises(ValidationError, match="title"):
        load_manifest(path)


# doc_ids that aren't lowercase slugs (uppercase, underscore, leading dash, space) are rejected
@pytest.mark.parametrize("bad_id", ["ICH-Q10", "ich_q10", "-ich-q10", '"ich q10"'])
def test_manifest_rejects_bad_doc_id(tmp_path: Path, bad_id: str) -> None:
    path = _write_manifest(tmp_path / "c.toml", f'[{bad_id}]\nfile = "Q10.pdf"\ntitle = "Q10"\n')
    with pytest.raises(ValidationError):
        load_manifest(path)


# the same doc_id listed twice fails at TOML parse time
def test_manifest_rejects_duplicate_doc_id(tmp_path: Path) -> None:
    body = '[ich-q10]\nfile = "Q10.pdf"\ntitle = "a"\n\n[ich-q10]\nfile = "Q10.pdf"\ntitle = "b"\n'
    path = _write_manifest(tmp_path / "c.toml", body)
    with pytest.raises(tomllib.TOMLDecodeError):
        load_manifest(path)


# a manifest with no documents stops ingest instead of building an empty index
def test_ingest_rejects_empty_manifest(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path / "c.toml", "# nothing yet\n")
    settings = Settings(corpus_dir=CORPUS_DIR, db_path=tmp_path / "i.db", manifest_path=path)
    with pytest.raises(ValueError, match="lists no documents"):
        ingest(settings)


# ---------------------------------------------------------------------------
# 3. Page extraction (real PDFs)
# ---------------------------------------------------------------------------


# Q1A's Document record: page count, title, sha256, 1-based pages, title text on page 1
def test_document_metadata(ich_settings: Settings) -> None:
    entry = _entry("ich-q1a-r2")
    document, pages = extract_pages(entry, ich_settings)
    assert document.num_pages == 24
    assert document.title == entry.title
    assert document.sha256 == hashlib.sha256((CORPUS_DIR / entry.file).read_bytes()).hexdigest()
    assert pages[0].page == 1  # 1-based, as a human sees it in a PDF viewer
    assert "STABILITY TESTING OF NEW DRUG SUBSTANCES AND PRODUCTS" in pages[0].text


# Q1A's blank page 4 is skipped and logged; so is page 6, left empty once its TOC entries are
# removed; every other page is kept
def test_blank_page_is_skipped(ich_settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    # Q1A(R2) page 4 is an intentionally blank page in the original PDF
    _, pages = extract_pages(_entry("ich-q1a-r2"), ich_settings)
    numbers = [p.page for p in pages]
    assert 4 not in numbers
    assert numbers == [n for n in range(1, 25) if n not in (4, 6)]
    assert "ich-q1a-r2 p4: skipped" in caplog.text
    assert "ich-q1a-r2 p6: skipped" in caplog.text


# Q6A's image-only decision-tree pages (26-35) are skipped, and so is page 25: once its running
# header is removed, only the 44-char heading "6. ATTACHMENTS Decision Trees #1 through #8" and
# the page number are left, under the 80-char minimum
def test_image_only_pages_are_skipped(ich_settings: Settings) -> None:
    # Q6A pages 26-35 are decision-tree images; only the running header + page number extract
    _, pages = extract_pages(_entry("ich-q6a"), ich_settings)
    numbers = {p.page for p in pages}
    assert 24 in numbers
    assert numbers.isdisjoint(range(25, 36))


# a row of Q1A's storage-conditions table comes out as one intact paragraph
def test_table_row_extracts_as_one_paragraph(ich_settings: Settings) -> None:
    # Q1A(R2) section 2.1.7.1, general case storage conditions table (page 9)
    _, pages = extract_pages(_entry("ich-q1a-r2"), ich_settings)
    page9 = next(p for p in pages if p.page == 9)
    assert "Accelerated 40°C ± 2°C/75% RH ± 5% RH 6 months" in page9.text.split(PARAGRAPH_SEP)


# Q1A p9 sets some ± in the Symbol font; they come out as real ± like the rest of the table
def test_symbol_font_plus_minus_is_decoded(ich_settings: Settings) -> None:
    _, pages = extract_pages(_entry("ich-q1a-r2"), ich_settings)
    page9 = next(p for p in pages if p.page == 9)
    assert "performed at 25 ± 2°C/60% RH ± 5% RH or 30°C ± 2°C/65% RH ± 5% RH." in page9.text


# no private-use characters (undecoded symbol-font glyphs) reach any stored page
@pytest.mark.parametrize("doc_id", EXPECTED_DOC_IDS)
def test_no_private_use_characters(ich_settings: Settings, doc_id: str) -> None:
    _, pages = extract_pages(_entry(doc_id), ich_settings)
    leftovers = {c for p in pages for c in p.text if 0xE000 <= ord(c) <= 0xF8FF}
    assert leftovers == set()


# Q8(R2)'s footnote markers are dropped instead of gluing onto the word ("space1", "quality*")
def test_footnote_markers_are_dropped(ich_settings: Settings) -> None:
    _, pages = extract_pages(_entry("ich-q8-r2"), ich_settings)
    by_number = {p.page: p.text for p in pages}
    assert "principles of quality by design (QbD)" in by_number[13]
    assert "tools (e.g., design space) outlined" in by_number[13]
    assert "recognize that quality cannot be tested" in by_number[5]
    text = "\n".join(by_number.values())
    assert not re.search(r"\b(space|quality|lifecycle|design|testing)[1*]", text)


# each document's table of contents (pages 3-4, or 5-6 in Q1A(R2)) is removed and logged; TOC
# pages left with only a roman-numeral page number are skipped, the title page part is kept
@pytest.mark.parametrize("doc_id", EXPECTED_DOC_IDS)
def test_table_of_contents_is_removed(
    ich_settings: Settings, doc_id: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="groundwork.ingest")
    _, pages = extract_pages(_entry(doc_id), ich_settings)
    paragraphs = [para for page in pages for para in page.text.split(PARAGRAPH_SEP)]
    assert not [para for para in paragraphs if is_toc_entry(para)]
    assert re.search(rf"{doc_id} p\d+: removed \d+ table-of-contents paragraphs", caplog.text)


# Q10's "Annex 1" TOC entry wraps onto two blocks and only the second has a dot leader; the
# link over both removes the first too, so page 4 (all TOC) is skipped
def test_wrapped_toc_entry_is_removed(ich_settings: Settings) -> None:
    _, pages = extract_pages(_entry("ich-q10"), ich_settings)
    assert 4 not in [p.page for p in pages]


# linked paragraphs are TOC only on a page with 3+ of them; dot leaders count on any page
def test_find_toc_paragraphs() -> None:
    toc_page = [
        Paragraph("Contents"),
        Paragraph("1 Introduction 2", linked=True),
        Paragraph("2 Scope 3", linked=True),
        Paragraph("3 A title that wraps onto", linked=True),
        Paragraph("a second line ........ 4", linked=True),
        Paragraph("Guideline adopted on 6 February 2003"),
    ]
    assert find_toc_paragraphs(toc_page) == {p.text for p in toc_page[:5]}
    body_page = [
        Paragraph("See Annex 1", linked=True),
        Paragraph("2 Scope", linked=True),
        Paragraph("Body text that is not a table of contents."),
        Paragraph("A stray dot leader ........ 7"),
    ]
    assert find_toc_paragraphs(body_page) == {"A stray dot leader ........ 7"}


def _write_pdf_with_linked_toc(path: Path) -> None:
    """A 4-page PDF in a non-ICH layout: page 1 is a TOC with no dot leaders whose entries link
    to pages 2-4 (the last entry wraps onto two blocks, both under its link); page 2 has a
    cross-reference link over a few words, page 3 a short fully linked line."""
    pdf = pymupdf.open()
    for _ in range(4):
        pdf.new_page()

    def paragraph(index: int, y: float, text: str, link_to: int | None = None, height: float = 60) -> None:
        rect = pymupdf.Rect(72, y, 520, y + height)
        assert pdf[index].insert_textbox(rect, text, fontsize=11) >= 0  # < 0: text didn't fit
        if link_to is not None:
            pdf[index].insert_link({"kind": pymupdf.LINK_GOTO, "from": rect, "page": link_to})

    paragraph(0, 72, "Contents", height=20)
    paragraph(0, 120, "1   Introduction   2", link_to=1, height=20)
    paragraph(0, 160, "2   Scope of This Guidance   3", link_to=2, height=20)
    paragraph(0, 200, "3   Methods for Evaluating Stability Data Across", link_to=3, height=20)
    paragraph(0, 220, "      Several Batches   4", link_to=3, height=20)
    paragraph(1, 72, "1 Introduction. This guidance describes how stability data should be "
              "generated and evaluated for new drug substances and products.")
    paragraph(1, 160, "Cross-references: see Section 2 for the scope of this guidance and the "
              "products it covers.")
    pdf[1].insert_link(
        {"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, 160, 140, 174), "page": 2}
    )
    paragraph(2, 72, "See Annex 1", link_to=3, height=20)
    paragraph(2, 120, "2 Scope of This Guidance. It applies to new drug substances and to the "
              "drug products made from them.")
    paragraph(3, 72, "3 Methods for Evaluating Stability Data Across Several Batches. Data from "
              "at least three batches should be evaluated together.")
    pdf.save(path)
    pdf.close()


# outside ICH's layout: a linked TOC with no dot leaders is removed (wrapped entry included)
# and page 1 skipped; body text under a cross-reference or a lone linked line is kept
def test_linked_toc_without_dot_leaders_is_removed(tmp_path: Path) -> None:
    _write_pdf_with_linked_toc(tmp_path / "linked_toc.pdf")
    entry = ManifestEntry(doc_id="linked-toc", file="linked_toc.pdf", title="Linked TOC")
    _, pages = extract_pages(entry, Settings(corpus_dir=tmp_path))
    by_number = {p.page: p.text for p in pages}
    assert sorted(by_number) == [2, 3, 4]
    assert "Cross-references: see Section 2" in by_number[2]
    assert "See Annex 1" in by_number[3]


# a paragraph on every page is found; page numbers differ on each page, so they are not
def test_repeated_paragraph_found_but_not_page_numbers() -> None:
    pages = [[HEADER, str(n), f"body text {n}"] for n in range(1, 5)]
    assert find_repeated_paragraphs(pages, min_fraction=0.5, min_pages=3) == {HEADER: 4}


# a paragraph on exactly half the pages counts as repeated; one page fewer does not
def test_repeated_paragraph_threshold_is_inclusive() -> None:
    on_three = [[HEADER, "a"], [HEADER, "b"], [HEADER, "c"], ["d"], ["e"], ["f"]]
    assert find_repeated_paragraphs(on_three, min_fraction=0.5, min_pages=3) == {HEADER: 3}
    on_two = [[HEADER, "a"], [HEADER, "b"], ["c"], ["d"], ["e"], ["f"]]
    assert find_repeated_paragraphs(on_two, min_fraction=0.5, min_pages=2) == {}


# in a 2-page document a paragraph on both pages (100%) is kept: below the 3-page minimum
def test_short_document_keeps_its_paragraphs() -> None:
    pages = [[HEADER, "a"], [HEADER, "b"]]
    assert find_repeated_paragraphs(pages, min_fraction=0.5, min_pages=3) == {}


# blank pages don't count toward the total, and a paragraph twice on one page counts once
def test_blank_pages_and_same_page_repeats_dont_skew_counts() -> None:
    pages = [[HEADER, HEADER, "a"], [HEADER, "b"], [HEADER, "c"], [], [], [], [], []]
    assert find_repeated_paragraphs(pages, min_fraction=0.5, min_pages=3) == {HEADER: 3}


# on the real PDFs, each document's running header is the only paragraph found as repeated
@pytest.mark.parametrize("doc_id", EXPECTED_DOC_IDS)
def test_only_the_running_header_is_repeated(ich_settings: Settings, doc_id: str) -> None:
    with pymupdf.open(CORPUS_DIR / _entry(doc_id).file) as pdf:
        pages = [extract_page_paragraphs(page) for page in pdf]
    found = find_repeated_paragraphs(
        pages,
        ich_settings.repeated_paragraph_min_fraction,
        ich_settings.repeated_paragraph_min_pages,
    )
    assert set(found) == {RUNNING_HEADERS[doc_id]}


# Q10's header is removed from every page and logged, but longer paragraphs quoting it survive
# (here, section 4.1's heading on page 15 with the body text that follows it)
def test_running_header_removed_but_mentions_survive(
    ich_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="groundwork.ingest")
    _, pages = extract_pages(_entry("ich-q10"), ich_settings)
    paragraphs = [para for page in pages for para in page.text.split(PARAGRAPH_SEP)]
    assert "Pharmaceutical Quality System" not in paragraphs
    heading = "4.1 Management Review of the Pharmaceutical Quality System"
    assert any(para.startswith(heading) for para in paragraphs)
    assert "ich-q10: removed paragraph repeated on 18/" in caplog.text


# every "word-\nword" in the raw PDF is stored as "word-word"; normalization never glues it
@pytest.mark.parametrize("doc_id", EXPECTED_DOC_IDS)
def test_line_end_compounds_survive(ich_settings: Settings, doc_id: str) -> None:
    entry = _entry(doc_id)
    with pymupdf.open(CORPUS_DIR / entry.file) as pdf:
        raw = "\n".join(page.get_text("text") for page in pdf)
    split_pairs = re.findall(r"([A-Za-z0-9]+)-\n([A-Za-z0-9]+)", raw)
    _, pages = extract_pages(entry, ich_settings)
    text = "\n".join(p.text for p in pages)
    for left, right in split_pairs:
        assert f"{left}-{right}" in text
        # normalization must never glue a compound ("longterm"); the glued spelling may only
        # appear as often as the PDF itself uses it (Q1A writes "retest date" once on p12)
        glued = re.compile(rf"\b{left}{right}\b")
        assert len(glued.findall(text)) == len(glued.findall(raw))


# a manifest entry whose PDF doesn't exist raises FileNotFoundError
def test_missing_pdf_raises(tmp_path: Path) -> None:
    entry = ManifestEntry(doc_id="ich-q99", file="Q99.pdf", title="Does not exist")
    with pytest.raises(FileNotFoundError):
        extract_pages(entry, Settings(corpus_dir=CORPUS_DIR))


# a password-protected copy of Q10 raises a clear "encrypted" error
def test_encrypted_pdf_raises(ich_settings: Settings, tmp_path: Path) -> None:
    with pymupdf.open(CORPUS_DIR / "Q10.pdf") as pdf:
        pdf.save(
            tmp_path / "Q10_locked.pdf",
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="user",
        )
    entry = ManifestEntry(doc_id="ich-q10", file="Q10_locked.pdf", title="Q10")
    with pytest.raises(ValueError, match="encrypted"):
        extract_pages(entry, ich_settings.model_copy(update={"corpus_dir": tmp_path}))


# ---------------------------------------------------------------------------
# 4. Chunking (every chunk of the real index)
# ---------------------------------------------------------------------------


def _pages_and_chunks(db: sqlite3.Connection) -> tuple[dict, dict]:
    pages = {(d, p): t for d, p, t in db.execute("SELECT doc_id, page, text FROM pages")}
    chunks: dict[tuple[str, int], list[tuple]] = defaultdict(list)
    rows = db.execute(
        "SELECT chunk_id, doc_id, page, chunk_index, char_start, char_end, text FROM chunks "
        "ORDER BY doc_id, page, chunk_index"
    )
    for row in rows:
        chunks[(row[1], row[2])].append(row)
    return pages, chunks


# core contract, read back from SQLite: page_text[char_start:char_end] == chunk text
def test_offset_invariant_holds_for_every_chunk(db: sqlite3.Connection) -> None:
    pages, chunks = _pages_and_chunks(db)
    checked = 0
    for key, rows in chunks.items():
        for _, _, _, _, start, end, text in rows:
            assert pages[key][start:end] == text
            checked += 1
    assert checked > 100


# no chunk is empty, longer than chunk_size, or padded with whitespace
def test_chunks_respect_size_and_trim(db: sqlite3.Connection, ich_settings: Settings) -> None:
    for (text,) in db.execute("SELECT text FROM chunks"):
        assert 0 < len(text) <= ich_settings.chunk_size
        assert text == text.strip()


# chunk indexes run 0..n-1 on each page, and chunk_ids match make_chunk_id
def test_chunk_ids_and_indexes(db: sqlite3.Connection) -> None:
    _, chunks = _pages_and_chunks(db)
    for (doc_id, page), rows in chunks.items():
        assert [r[3] for r in rows] == list(range(len(rows)))  # 0..n-1 on every page
        for chunk_id, _, _, index, *_ in rows:
            assert chunk_id == make_chunk_id(doc_id, page, index)


# each chunk starts after the previous one starts (progress) and before it ends (overlap)
def test_consecutive_chunks_overlap_and_advance(db: sqlite3.Connection) -> None:
    _, chunks = _pages_and_chunks(db)
    pairs = 0
    for rows in chunks.values():
        for prev, nxt in zip(rows, rows[1:]):
            prev_start, prev_end = prev[4], prev[5]
            next_start = nxt[4]
            assert prev_start < next_start < prev_end  # moves forward, but shares some text
            pairs += 1
    assert pairs > 50


# every non-space character on every page lands in at least one chunk (no text lost)
def test_chunks_cover_every_character(db: sqlite3.Connection) -> None:
    pages, chunks = _pages_and_chunks(db)
    for key, text in pages.items():
        covered = bytearray(len(text))
        for row in chunks[key]:
            covered[row[4] : row[5]] = b"\x01" * (row[5] - row[4])
        lost = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
        assert not lost, f"{key}: characters {lost[:5]} are not in any chunk"


# every chunk starts at the page start or right after whitespace, never mid-word
def test_chunks_start_on_word_boundary(db: sqlite3.Connection) -> None:
    pages, chunks = _pages_and_chunks(db)
    for key, rows in chunks.items():
        for row in rows:
            start = row[4]
            assert start == 0 or pages[key][start - 1].isspace(), f"{row[0]} starts mid-word"


# a chunk whose overlap lands mid-sentence starts at that sentence instead (Q1A p9, "criteria, ...")
def test_chunk_starts_at_sentence_not_mid_sentence(db: sqlite3.Connection) -> None:
    (text,) = db.execute("SELECT text FROM chunks WHERE chunk_id = 'ich-q1a-r2:p9:c1'").fetchone()
    assert text.startswith("Where an expectation (based on development experience)")


# chunk_page refuses overlap >= chunk_size, which would loop forever
def test_chunk_page_rejects_overlap_not_smaller_than_size() -> None:
    page = Page(doc_id="ich-q10", page=1, text="PHARMACEUTICAL QUALITY SYSTEM")
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_page(page, chunk_size=100, chunk_overlap=100)


# ---------------------------------------------------------------------------
# 5. SQLite index
# ---------------------------------------------------------------------------


# this Python's SQLite was built with FTS5
def test_fts5_is_available() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    conn.close()


# ingest()'s returned (docs, pages, chunks) matches the row counts in every table
def test_index_counts_match_return_value(db: sqlite3.Connection, ich_index) -> None:
    _, (n_docs, n_pages, n_chunks) = ich_index
    assert n_docs == 5
    assert db.execute("SELECT count(*) FROM documents").fetchone()[0] == n_docs
    assert db.execute("SELECT count(*) FROM pages").fetchone()[0] == n_pages
    assert db.execute("SELECT count(*) FROM chunks").fetchone()[0] == n_chunks
    assert db.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == n_chunks
    assert db.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] == n_chunks


# every document is stored with its ICH source URL and a valid sha256
def test_documents_table_has_provenance(db: sqlite3.Connection) -> None:
    rows = db.execute("SELECT doc_id, source_url, sha256 FROM documents ORDER BY doc_id").fetchall()
    assert sorted(EXPECTED_DOC_IDS) == [r[0] for r in rows]
    for _, source_url, sha256 in rows:
        assert source_url.startswith("https://database.ich.org/")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)


# no chunk points to a missing page, and no page to a missing document
def test_foreign_keys_hold(db: sqlite3.Connection) -> None:
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def _fts(db: sqlite3.Connection, query: str) -> list[str]:
    sql = "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank"
    return [r[0] for r in db.execute(sql, (query,))]


# a BM25 search finds the real Q1A page-8 sentence about photostability and Q1B
def test_fts_finds_known_passage(db: sqlite3.Connection) -> None:
    # Q1A(R2) 2.1.2: "The standard conditions for photostability testing are described in ICH Q1B."
    hits = _fts(db, "photostability AND Q1B")
    assert any(h.startswith("ich-q1a-r2:p8:") for h in hits)


# "long term" phrase search finds hyphenated compounds; the glued "longterm" appears nowhere
def test_fts_matches_hyphenated_compounds_as_phrase(db: sqlite3.Connection) -> None:
    # the tokenizer splits "long-term" into "long" "term", so the phrase query finds it;
    # the glued form "longterm" must not exist anywhere (that was the old hyphen bug)
    assert _fts(db, '"long term"')
    assert _fts(db, "longterm") == []


# every FTS row's chunk_id exists in the chunks table, so search hits can become citations
def test_fts_chunk_ids_resolve_to_chunks(db: sqlite3.Connection) -> None:
    orphans = db.execute(
        "SELECT count(*) FROM chunks_fts f LEFT JOIN chunks c USING (chunk_id) "
        "WHERE c.chunk_id IS NULL"
    ).fetchone()[0]
    assert orphans == 0


# every chunk has a vector (orphan vectors without a chunk are covered by the foreign key check)
def test_every_chunk_has_an_embedding(db: sqlite3.Connection) -> None:
    missing = db.execute(
        "SELECT count(*) FROM chunks c LEFT JOIN chunk_embeddings e USING (chunk_id) "
        "WHERE e.chunk_id IS NULL"
    ).fetchone()[0]
    assert missing == 0


# index_meta records the real model, its vector size and the chunking settings of this build
def test_index_meta_records_build_settings(db: sqlite3.Connection, ich_settings: Settings) -> None:
    meta = dict(db.execute("SELECT key, value FROM index_meta"))
    assert meta == {
        "embedding_model": ich_settings.embedding_model,
        "dim": str(TEST_EMBEDDING_DIM),
        "chunk_size": str(ich_settings.chunk_size),
        "chunk_overlap": str(ich_settings.chunk_overlap),
    }


# every stored vector is dim float32s long and decodes to a finite, unit-length vector
def test_stored_embeddings_decode_to_unit_vectors(db: sqlite3.Connection) -> None:
    dim = int(db.execute("SELECT value FROM index_meta WHERE key = 'dim'").fetchone()[0])
    blobs = [blob for (blob,) in db.execute("SELECT vector FROM chunk_embeddings")]
    assert all(len(blob) == dim * 4 for blob in blobs)
    vectors = np.stack([np.frombuffer(blob, dtype="<f4") for blob in blobs])
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


def _dump(db_path: Path) -> list[list[tuple]]:
    """Chunk rows, embedding rows and index metadata, each in a stable order."""
    with sqlite3.connect(db_path) as conn:
        return [
            conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall(),
            conn.execute("SELECT * FROM chunk_embeddings ORDER BY chunk_id").fetchall(),
            conn.execute("SELECT * FROM index_meta ORDER BY key").fetchall(),
        ]


# the tests below build their own index, so they use the fake embedder: they test the
# rebuild, not vector quality, and the real model would add ~1 min per ingest


# ingesting twice gives the same counts and identical chunk, embedding and metadata rows
def test_reingest_is_idempotent(
    ich_settings: Settings, tmp_path: Path, fake_embedder: Embedder
) -> None:
    settings = ich_settings.model_copy(update={"db_path": tmp_path / "index.db"})
    first = ingest(settings, fake_embedder)
    before = _dump(settings.db_path)
    second = ingest(settings, fake_embedder)
    assert first == second
    assert _dump(settings.db_path) == before


# each stored vector belongs to its own chunk (the vectors are not shifted or shuffled
# between chunks), checked by re-embedding every chunk's text with the deterministic fake
def test_embeddings_line_up_with_their_chunks(
    ich_settings: Settings, tmp_path: Path, fake_embedder: Embedder
) -> None:
    settings = ich_settings.model_copy(update={"db_path": tmp_path / "index.db"})
    ingest(settings, fake_embedder)
    with sqlite3.connect(settings.db_path) as conn:
        rows = conn.execute(
            "SELECT c.text, e.vector FROM chunks c JOIN chunk_embeddings e USING (chunk_id)"
        ).fetchall()
    stored = np.stack([np.frombuffer(blob, dtype="<f4") for _, blob in rows])
    expected = fake_embedder.embed_documents([text for text, _ in rows])
    np.testing.assert_array_equal(stored, expected)


# a run that fails partway (missing PDF) leaves the old index untouched and no .tmp file behind
def test_failed_ingest_keeps_previous_index(
    ich_settings: Settings, tmp_path: Path, fake_embedder: Embedder
) -> None:
    db_path = tmp_path / "index.db"
    good = ich_settings.model_copy(update={"db_path": db_path})
    ingest(good, fake_embedder)
    before = _dump(db_path)

    # second run: Q10 is listed but its PDF is gone -> the run must abort cleanly
    corpus = tmp_path / "raw"
    corpus.mkdir()
    shutil.copy(CORPUS_DIR / "Q1A_R2.pdf", corpus)
    manifest = _write_manifest(
        tmp_path / "c.toml",
        '[ich-q1a-r2]\nfile = "Q1A_R2.pdf"\ntitle = "Q1A"\n\n'
        '[ich-q10]\nfile = "Q10.pdf"\ntitle = "Q10"\n',
    )
    broken = good.model_copy(update={"corpus_dir": corpus, "manifest_path": manifest})
    with pytest.raises(FileNotFoundError):
        ingest(broken, fake_embedder)

    assert _dump(db_path) == before  # old index untouched
    assert not db_path.with_name("index.db.tmp").exists()  # no half-built file left behind
