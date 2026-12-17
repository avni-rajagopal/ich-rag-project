"""PDF ingestion: PDF -> normalized pages -> chunks -> SQLite.

Part 1: extract each page's paragraphs and normalize them, then drop running headers/footers
(paragraphs repeated on most pages of a document) and table-of-contents entries. The resulting page text is the coordinate
space for every chunk and citation offset, so it is computed exactly once here and never
modified afterwards.
Part 2: split each page into overlapping chunks by choosing offsets into that text; chunk text
is always a slice of the page text, so the offset invariant holds by construction.
Part 3: write the result to SQLite (documents / pages / chunks + FTS5, plus one embedding per
chunk and the index metadata) and expose ``python -m groundwork.ingest``. Every run is a full
rebuild.
"""

import hashlib
import logging
import math
import re
import sqlite3
import time
import tomllib
import unicodedata
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pymupdf

from groundwork.config import Settings
from groundwork.embed import Embedder, FastEmbedder
from groundwork.models import Chunk, Document, ManifestEntry, Page
from groundwork.symbol_font import decode_symbol_font, is_symbol_font

log = logging.getLogger(__name__)

# clearing PRESERVE_LIGATURES expands ligatures
_TEXT_FLAGS = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_LIGATURES

# keeps pdf order in order written - if paragraphs scrambled in sanity output, may need to revisit
_SORT_BLOCKS = False

PARAGRAPH_SEP = "\n\n"

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")

# footnote markers (see is_footnote_marker): symbols that are always markers when superscript,
# punctuation a marker can follow, and the shortest word a numeric marker can follow - shorter
# words are units ("m", "cm", "mm"), so a superscript digit after them is an exponent
_FOOTNOTE_SYMBOLS = frozenset("*†‡§¶")
_CLOSING_PUNCTUATION = frozenset(")]}.,;:\"'’”")
_MIN_FOOTNOTED_WORD = 3
_TRAILING_LETTERS = re.compile(r"[^\W\d_]+$")
_WHITESPACE = re.compile(r"\s+")

# table of contents (see find_toc_paragraphs). A dot leader is 5+ dots, optionally single-spaced
# (". . . . ."), so an ellipsis ("...") or "etc...." in body text never matches
_DOT_LEADER = re.compile(r"\.(?: ?\.){4,}")
_TOC_HEADINGS = frozenset({"table of contents", "contents"})
# links that jump within the PDF: Word, Google Docs and LaTeX (hyperref) link every TOC entry to
# its section, as GOTO or, for named destinations, NAMED
_INTERNAL_LINKS = frozenset({pymupdf.LINK_GOTO, pymupdf.LINK_NAMED})
# a paragraph is "linked" if internal links cover at least this share of its area: a TOC entry is
# covered whole (ICH: 162 of 168), a cross-reference ("see Section 2") only a few words of it
_TOC_LINK_COVERAGE = 0.5
# ...and linked paragraphs count as TOC only on a page with at least this many of them, so a
# body page with a stray fully-linked line ("See Annex 1") keeps it. ICH TOC pages have 9-27
_TOC_MIN_LINKED_PARAGRAPHS = 3

# "sentence end" = . ! or ? followed by whitespace - matches abbreviations like e.g., may need to revisit
_SENTENCE_END = re.compile(r"[.!?](?=\s)")
# where a new sentence or paragraph begins (match end = its first character); same abbreviation caveat
_SENTENCE_START = re.compile(r"(?:[.!?]\s+|\n\n)(?=\S)")


def load_manifest(path: Path) -> list[ManifestEntry]:
    """Load ``corpus.toml``: one table per document, keyed by doc_id.

    The manifest is the single source of truth for what gets ingested. TOML itself rejects a
    repeated table name, so doc_ids are guaranteed unique.
    """
    # every pdf must be listed in corpus.toml - unlisted pdfs are not ingested
    # thus no fallback doc_id/title
    with path.open("rb") as f:
        return [ManifestEntry(doc_id=doc_id, **fields) for doc_id, fields in tomllib.load(f).items()]


def normalize_block(raw: str) -> str:
    """Normalize one text block (roughly a paragraph) into a single clean line.

    NFKC folds compatibility characters (non-breaking spaces, full-width forms); all internal
    whitespace, including the PDF's hard line breaks, collapses to single spaces.
    """
    # nfkc - concerns: folds "²" -> "2", "½" -> "1⁄2" - may need to revisit after sanity outputs
    text = unicodedata.normalize("NFKC", raw)
    text = text.replace("\u00ad", "")  # soft hyphens are invisible in the PDF but break words
    # a hyphen at a line end is kept and the line break dropped ("long-\nterm" -> "long-term").
    # in the ICH corpus every line-end hyphen is a real compound (long-term, re-test, risk-based);
    # a rare true word split ("accel-\nerated") keeps a stray hyphen - accepted tradeoff
    text = text.replace("-\n", "-")
    text = _CONTROL_CHARS.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def is_footnote_marker(text: str, superscript: bool, preceding: str) -> bool:
    """True if a span is a footnote marker to drop rather than text that belongs to the word.

    Markers ("design space¹", "quality*") lose their raised position in extracted text, so they
    glue onto the word ("space1") and BM25 can no longer match it. A marker is a superscript
    span of only digits or footnote symbols (* † ‡ § ¶). ``preceding`` is the text before it on
    the same line. Symbols are always markers. Digits are markers only after a word of 3+
    letters or after closing punctuation; after a digit ("10⁶") or a short word, i.e. a unit
    ("m²", "cm³"), they are exponents and kept. Superscript letters ("2nd") are always kept.
    """
    marker = text.strip()
    if not superscript or not marker:
        return False
    if all(c in _FOOTNOTE_SYMBOLS for c in marker):
        return True
    if not marker.isdigit():
        return False
    last_char = preceding[-1:]
    if last_char and last_char in _CLOSING_PUNCTUATION:
        return True
    word = _TRAILING_LETTERS.search(preceding)
    return word is not None and len(word.group()) >= _MIN_FOOTNOTED_WORD


class Paragraph(NamedTuple):
    """One normalized text block of a page, and whether internal links cover most of it."""

    text: str
    linked: bool = False


def is_toc_entry(paragraph: str) -> bool:
    """True if a paragraph's text alone marks it as table of contents: a dot leader or the heading.

    The text-only signal, for PDFs without links: "2.4 Design Space ........ 12", or a
    paragraph that is exactly "Table of Contents" / "Contents". See ``find_toc_paragraphs``.
    """
    return bool(_DOT_LEADER.search(paragraph)) or paragraph.lower() in _TOC_HEADINGS


def find_toc_paragraphs(paragraphs: list[Paragraph]) -> set[str]:
    """Return the texts of one page's paragraphs that belong to a table of contents.

    TOC entries repeat section titles word-for-word, so they rank high for any query that
    names a section, but they hold nothing worth citing. Two signals, either is enough:

    - links: the paragraph is ``linked`` (an entry that jumps to its section), on a page with
      at least ``_TOC_MIN_LINKED_PARAGRAPHS`` linked paragraphs. Catches TOCs without dot
      leaders, and the first line of an entry that wraps onto two blocks.
    - text: ``is_toc_entry``, for PDFs saved without links.
    """
    use_links = sum(p.linked for p in paragraphs) >= _TOC_MIN_LINKED_PARAGRAPHS
    return {p.text for p in paragraphs if (use_links and p.linked) or is_toc_entry(p.text)}


def _block_text(block: dict) -> str:
    """Rebuild one text block's raw text from its spans, decoding fonts and dropping markers.

    Produces the same text as PyMuPDF's "blocks" output (spans concatenated, lines joined by
    newlines), except that Symbol-font characters are decoded (see ``symbol_font``) and
    footnote markers (see ``is_footnote_marker``) are left out.
    """
    lines = []
    for line in block["lines"]:
        text = ""
        for span in line["spans"]:
            span_text = span["text"]
            if is_symbol_font(span["font"]):
                span_text = decode_symbol_font(span_text)
            superscript = bool(span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT)
            if is_footnote_marker(span_text, superscript, text):
                continue
            text += span_text
        lines.append(text)
    return "\n".join(lines)


def _link_coverage(bbox: pymupdf.Rect, links: list[pymupdf.Rect]) -> float:
    """Share of ``bbox``'s area covered by ``links`` (capped at 1: link areas can overlap)."""
    area = bbox.get_area()
    if area <= 0:
        return 0.0
    covered = sum((bbox & link).get_area() for link in links if link.intersects(bbox))
    return min(covered / area, 1.0)


def extract_page_blocks(page: pymupdf.Page) -> list[Paragraph]:
    """Return the normalized, non-empty text blocks of one page, in PDF order, with link coverage.

    Works span by span ("dict" output) rather than on plain block text, because decoding the
    Symbol font and spotting footnote markers both need each span's font and flags.
    """
    links = [link["from"] for link in page.get_links() if link["kind"] in _INTERNAL_LINKS]
    blocks = page.get_text("dict", flags=_TEXT_FLAGS, sort=_SORT_BLOCKS)["blocks"]
    paragraphs = []
    for block in blocks:
        if block["type"] != 0:  # type 1 is an image
            continue
        text = normalize_block(_block_text(block))
        if text:
            coverage = _link_coverage(pymupdf.Rect(block["bbox"]), links)
            paragraphs.append(Paragraph(text, coverage >= _TOC_LINK_COVERAGE))
    return paragraphs


def extract_page_paragraphs(page: pymupdf.Page) -> list[str]:
    """Return the normalized, non-empty text blocks of one page, in PDF order."""
    return [p.text for p in extract_page_blocks(page)]


def find_repeated_paragraphs(
    pages: list[list[str]], min_fraction: float, min_pages: int
) -> dict[str, int]:
    """Find running headers/footers: paragraphs repeated word-for-word on many pages of one document.

    ``pages`` holds each page's paragraphs. A paragraph counts at most once per page, and only
    pages with some text count toward the total, so blank pages don't dilute the share. Returns
    each repeated paragraph with the number of pages it appears on.

    Matching is exact, so page numbers ("13", "14", ...) are never caught: treating digits as
    wildcards would also catch real bare numbers (years in document histories, axis labels).
    """
    with_text = [paragraphs for paragraphs in pages if paragraphs]
    counts = Counter(p for paragraphs in with_text for p in set(paragraphs))
    threshold = max(min_pages, math.ceil(min_fraction * len(with_text)))
    return {p: n for p, n in counts.items() if n >= threshold}


def extract_pages(entry: ManifestEntry, settings: Settings) -> tuple[Document, list[Page]]:
    """Parse one manifest entry's PDF into its ``Document`` record and the pages worth indexing.

    Running headers/footers (see ``find_repeated_paragraphs``) and table-of-contents paragraphs
    (see ``find_toc_paragraphs``) are removed from every page and logged. Pages left with fewer
    than ``settings.min_page_chars`` characters (blank pages, scanned images without OCR, a page
    that was only a header or a TOC) are then skipped and logged.
    Raises ``FileNotFoundError`` if the PDF is missing, ``ValueError`` if it is encrypted;
    PyMuPDF raises on corrupt files.
    """
    doc_id = entry.doc_id
    pdf_path = settings.corpus_dir / entry.file
    sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    with pymupdf.open(pdf_path) as pdf:
        if pdf.needs_pass:
            raise ValueError(f"{pdf_path.name} is encrypted; cannot extract text")
        # all pages first: a paragraph can only be judged "repeated" against the whole document
        page_blocks = [extract_page_blocks(pdf_page) for pdf_page in pdf]
        document = Document(
            doc_id=doc_id,
            title=entry.title,
            source_path=pdf_path,
            source_url=entry.source_url,
            num_pages=pdf.page_count,
            sha256=sha256,
        )

    page_paragraphs = [[p.text for p in blocks] for blocks in page_blocks]
    repeated = find_repeated_paragraphs(
        page_paragraphs,
        settings.repeated_paragraph_min_fraction,
        settings.repeated_paragraph_min_pages,
    )
    pages_with_text = sum(1 for paragraphs in page_paragraphs if paragraphs)
    for paragraph, n in repeated.items():
        log.info(
            "%s: removed paragraph repeated on %d/%d pages: %r",
            doc_id, n, pages_with_text, paragraph[:70],
        )

    pages: list[Page] = []
    for index, blocks in enumerate(page_blocks):
        page_number = index + 1  # PyMuPDF is 0-based; our contract is 1-based
        kept = [p for p in blocks if p.text not in repeated]
        toc = find_toc_paragraphs(kept)
        if toc:
            n_toc = sum(1 for p in kept if p.text in toc)
            log.info("%s p%d: removed %d table-of-contents paragraphs", doc_id, page_number, n_toc)
        text = PARAGRAPH_SEP.join(p.text for p in kept if p.text not in toc)
        if len(text) < settings.min_page_chars:
            log.warning(
                "%s p%d: skipped, only %d chars extracted (scanned or blank?)",
                doc_id, page_number, len(text),
            )
            continue
        pages.append(Page(doc_id=doc_id, page=page_number, text=text))

    if not pages:
        log.warning("%s: no pages had extractable text; nothing will be indexed", doc_id)
    log.info("%s: kept %d/%d pages", doc_id, len(pages), document.num_pages)
    return document, pages


def _find_cut(text: str, start: int, chunk_size: int) -> int:
    """Pick where the chunk starting at ``start`` should end (exclusive offset).

    Preference: paragraph break > sentence end > word boundary > hard cut at ``chunk_size``.
    """
    hard_end = min(start + chunk_size, len(text))
    if hard_end == len(text):
        return hard_end
    # only accept breaks in later half, so no tiny chunks
    # may revisit - lower for tighter bounds, increase for longer chunks
    earliest = start + chunk_size // 2

    paragraph = text.rfind(PARAGRAPH_SEP, earliest, hard_end)
    if paragraph != -1:
        return paragraph
    sentence_ends = [m.end() for m in _SENTENCE_END.finditer(text, earliest, hard_end)]
    if sentence_ends:
        return sentence_ends[-1]
    space = text.rfind(" ", earliest, hard_end)
    if space != -1:
        return space
    return hard_end  # one unbroken run of characters (e.g. a long URL or table row)


def _word_start(text: str, pos: int, left: int, right: int) -> int:
    """Move ``pos`` to a word boundary in ``[left, right)``, preferring the start of this word."""
    if pos <= left or pos >= right or text[pos].isspace() or text[pos - 1].isspace():
        return pos
    prev_space = text.rfind(" ", left, pos)
    if prev_space != -1 and prev_space + 1 > left:
        return prev_space + 1
    next_space = text.find(" ", pos, right)
    if next_space != -1:
        return next_space + 1
    return pos


def _overlap_start(text: str, pos: int, left: int, right: int, max_back: int) -> int:
    """Where the next chunk starts, given the overlap point ``pos`` in ``[left, right)``.

    So chunks don't open mid-sentence, prefers in order:
      1. the start of the sentence containing ``pos``, if it is at most ``max_back`` chars
         earlier (grows the overlap; long ICH sentences often span the whole overlap window);
      2. the first sentence start after ``pos`` (shrinks the overlap);
      3. a word boundary near ``pos``.
    """
    back = None
    for m in _SENTENCE_START.finditer(text, max(left, pos - max_back), pos + 1):
        back = m.end()  # keep the last (closest) sentence start at or before pos
    if back is not None:
        return back
    match = _SENTENCE_START.search(text, pos, right)
    if match:
        return match.end()
    return _word_start(text, pos, left, right)


def chunk_page(page: Page, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split one page into overlapping chunks of at most ``chunk_size`` characters.

    Each chunk is ``page.text[char_start:char_end]`` with surrounding whitespace excluded from
    the span, so the offset invariant holds by construction. Consecutive chunks overlap by
    about ``chunk_overlap`` characters (at most twice that), moved to a sentence start where
    one is near, else to a word boundary, so no chunk starts mid-word.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})"
        )

    text = page.text
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            break

        cut = _find_cut(text, start, chunk_size)
        end = cut
        while end > start and text[end - 1].isspace():
            end -= 1
        chunks.append(
            Chunk(
                doc_id=page.doc_id,
                page=page.page,
                chunk_index=len(chunks),
                char_start=start,
                char_end=end,
                text=text[start:end],
            )
        )
        if cut >= len(text):
            break

        # overlap at every cut, including clean breaks -> some dupe text, may need to revisit
        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = cut  # overlap would not move forward: continue without overlap
        else:
            next_start = _overlap_start(text, next_start, start + 1, end, max_back=chunk_overlap)
        start = next_start
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk every page. Chunk indexes restart at 0 on each page (see ``Chunk.chunk_id``)."""
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(chunk_page(page, chunk_size, chunk_overlap))
    return chunks


# ---------------------------------------------------------------------------
# Part 3: SQLite + CLI
# ---------------------------------------------------------------------------

# FTS5 is standalone, we fill it (chunk_id UNINDEXED + text) - does not refer back to chunks table.
# Retrieval is ``SELECT chunk_id FROM chunks_fts MATCH ?``, then a lookup in ``chunks`` (duplicates text).
# Note: FTS5 MATCH is AND for multiple terms - will only retrieve chunks with all words
# in the phrase, but retrieve.py should OR terms or query terms separately to avoid this.
#
# May need to change tokenizer from SQLite default, which does not stem
#
# chunk_embeddings: one vector per chunk, stored as little-endian float32 bytes (dim * 4 bytes);
# decode with np.frombuffer(blob, dtype="<f4"). Vectors are L2-normalized, so cosine = dot product.
# index_meta: what the index was built with (embedding_model, dim, chunk_size, chunk_overlap),
# all stored as text. Search checks embedding_model/dim against the settings before running.

_SCHEMA = """
CREATE TABLE documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_url  TEXT,
    num_pages   INTEGER NOT NULL,
    sha256      TEXT NOT NULL
);

CREATE TABLE pages (
    doc_id TEXT NOT NULL,
    page   INTEGER NOT NULL,
    text   TEXT NOT NULL,
    PRIMARY KEY (doc_id, page),
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
);

CREATE TABLE chunks (
    chunk_id    TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL,
    page        INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    char_start  INTEGER NOT NULL,
    char_end    INTEGER NOT NULL,
    text        TEXT NOT NULL,
    FOREIGN KEY (doc_id, page) REFERENCES pages(doc_id, page)
);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
    chunk_id UNINDEXED,
    text
);

CREATE TABLE chunk_embeddings (
    chunk_id TEXT PRIMARY KEY,
    vector   BLOB NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
);

CREATE TABLE index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open ``db_path``, creating parent directories. Enables foreign keys for this connection."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the schema in a fresh, empty database. Fails clearly if FTS5 is missing.

    Not safe to call on an existing index (CREATE TABLE will fail); ``ingest`` always builds
    into a new temp file instead, so there is never an old index to clear here.
    """
    try:
        conn.executescript(_SCHEMA)
    except sqlite3.OperationalError as exc:
        if "fts5" in str(exc).lower():
            raise RuntimeError(
                "this Python's sqlite3 was built without FTS5; groundwork needs it for BM25 search"
            ) from exc
        raise


def write_document(
    conn: sqlite3.Connection,
    document: Document,
    pages: list[Page],
    chunks: list[Chunk],
) -> None:
    """Insert one document and its pages/chunks into an already-initialized database."""
    conn.execute(
        """
        INSERT INTO documents (doc_id, title, source_path, source_url, num_pages, sha256)
        VALUES (:doc_id, :title, :source_path, :source_url, :num_pages, :sha256)
        """,
        {**document.model_dump(), "source_path": str(document.source_path)},
    )
    conn.executemany(
        "INSERT INTO pages (doc_id, page, text) VALUES (:doc_id, :page, :text)",
        [p.model_dump() for p in pages],
    )
    conn.executemany(
        """
        INSERT INTO chunks
            (chunk_id, doc_id, page, chunk_index, char_start, char_end, text)
        VALUES
            (:chunk_id, :doc_id, :page, :chunk_index, :char_start, :char_end, :text)
        """,
        [c.model_dump() for c in chunks],
    )
    conn.executemany(
        "INSERT INTO chunks_fts (chunk_id, text) VALUES (:chunk_id, :text)",
        [{"chunk_id": c.chunk_id, "text": c.text} for c in chunks],
    )


def write_embeddings(
    conn: sqlite3.Connection,
    chunks: list[Chunk],
    vectors: np.ndarray,
    dim: int,
) -> None:
    """Insert one vector per chunk. Call after ``write_document``: each row's chunk must exist."""
    if vectors.shape != (len(chunks), dim):
        raise ValueError(
            f"expected embeddings of shape {(len(chunks), dim)}, got {vectors.shape}"
        )
    # pin dtype and byte order so the BLOB decodes the same on any machine
    blobs = vectors.astype("<f4", copy=False)
    conn.executemany(
        "INSERT INTO chunk_embeddings (chunk_id, vector) VALUES (?, ?)",
        [(c.chunk_id, blob.tobytes()) for c, blob in zip(chunks, blobs, strict=True)],
    )


def write_index_meta(conn: sqlite3.Connection, settings: Settings, embedder: Embedder) -> None:
    """Record what the index was built with, so search can refuse a mismatched model."""
    meta = {
        "embedding_model": embedder.model_name,
        "dim": embedder.dim,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    conn.executemany(
        "INSERT INTO index_meta (key, value) VALUES (?, ?)",
        [(key, str(value)) for key, value in meta.items()],
    )


def ingest(settings: Settings, embedder: Embedder | None = None) -> tuple[int, int, int]:
    """Rebuild the SQLite index from the manifest. Returns (documents, pages, chunks) written.

    Writes to a sibling ``*.tmp`` file and replaces ``db_path`` only on success, so a failed
    run leaves any previous index untouched. ``sqlite3.executescript`` commits as it goes,
    which is why we cannot rebuild in place safely.

    ``embedder`` defaults to the configured ``FastEmbedder``; tests can pass a fake one.
    """
    # no manifest throws error; all docs must be in manifest
    entries = load_manifest(settings.manifest_path)
    if not entries:
        raise ValueError(f"{settings.manifest_path} lists no documents")

    # load the model before touching the DB, so a failed download fails fast with nothing to clean up
    if embedder is None:
        embedder = FastEmbedder.from_settings(settings)

    # builds in db.tmp file, then os.replace with .db if everything works
    # this is to avoid destroying a working index w corrupted data
    tmp_path = settings.db_path.with_name(settings.db_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    conn = connect(tmp_path)
    try:
        init_schema(conn)
        write_index_meta(conn, settings, embedder)
        n_pages = 0
        n_chunks = 0
        for entry in entries:
            # bad PDF aborts run, so no partial index
            # can wrap with try/except if dumps get bigger
            document, pages = extract_pages(entry, settings)
            chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
            write_document(conn, document, pages, chunks)
            # one document at a time keeps memory bounded; embed_documents batches internally
            started = time.perf_counter()
            vectors = embedder.embed_documents([c.text for c in chunks])
            write_embeddings(conn, chunks, vectors, embedder.dim)
            n_pages += len(pages)
            n_chunks += len(chunks)
            log.info(
                "%s: wrote %d chunks (embedded in %.1fs)",
                document.doc_id, len(chunks), time.perf_counter() - started,
            )
        conn.commit()
    except Exception:
        conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    conn.close()
    tmp_path.replace(settings.db_path)

    log.info(
        "ingest complete: %d documents, %d pages, %d chunks -> %s",
        len(entries), n_pages, n_chunks, settings.db_path,
    )
    return len(entries), n_pages, n_chunks


def main() -> None:
    """CLI entry: ``python -m groundwork.ingest``. All settings come from ``Settings`` / env."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ingest(Settings())


if __name__ == "__main__":
    main()
