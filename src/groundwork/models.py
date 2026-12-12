"""Typed data contracts shared across ingestion, retrieval, the agent, and verification.

Coordinate system (used by every span-like model):
    - ``page`` is 1-based, matching what a human sees in a PDF viewer.
    - ``char_start``/``char_end`` are a half-open range ``[start, end)`` into the *normalized*
      text of that page, as stored in the ``pages`` table by ``ingest.py``.
    - Invariant: ``page_text[char_start:char_end] == text`` (or ``== quote`` for citations).
      Models cannot check this themselves (they never see page_text); ingestion tests and
      ``verify.py`` enforce it.
"""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# lowercase slug id format ("ich-q1a-r2") written by corpus.toml
DOC_ID_PATTERN = r"^[a-z0-9][a-z0-9-]*$"


def make_chunk_id(doc_id: str, page: int, chunk_index: int) -> str:
    """Deterministic, human-readable chunk ID, e.g. ``ich-q1a-r2:p5:c2``."""
    return f"{doc_id}:p{page}:c{chunk_index}"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ManifestEntry(_Frozen):
    """One hand-curated document entry from the corpus manifest (``corpus.toml``)."""

    doc_id: str = Field(pattern=DOC_ID_PATTERN)  # the TOML table name
    file: str = Field(min_length=1)  # filename inside corpus_dir, e.g. "Q1A_R2_Guideline.pdf"
    title: str = Field(min_length=1)
    source_url: str | None = None


class Document(_Frozen):
    """One source PDF in the corpus."""

    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    title: str
    source_path: Path
    source_url: str | None = None  # optional in manifest
    num_pages: int = Field(ge=1)
    # content hash of exact PDF bytes, used to identify which file version a citation came from.
    # ingest always rebuilds - hashes are not used to skip files
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Page(_Frozen):
    """The normalized text of one page; the coordinate space all span offsets index into."""

    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    page: int = Field(ge=1)
    text: str = Field(min_length=1)


class SourceSpan(_Frozen):
    """A half-open character range on one page of one document."""

    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    page: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        """Reject empty or inverted ranges."""
        if self.char_end <= self.char_start:
            raise ValueError(f"char_end ({self.char_end}) must be > char_start ({self.char_start})")
        return self


class Chunk(SourceSpan):
    """A retrievable unit of text. Never crosses a page boundary."""

    # chunks don't span pages - may need to revisit
    # index chunks per page; chunking a previous page differently won't change later chunks
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)

    # includes doc_id, page, chunk_index - declared after those fields, stored and dumped
    chunk_id: str = Field(
        default_factory=lambda data: make_chunk_id(data["doc_id"], data["page"], data["chunk_index"])
    )

    @model_validator(mode="after")
    def _check_text_length(self) -> Self:
        """Text length must match the span; catches offset bugs before they hit the DB."""
        if len(self.text) != self.char_end - self.char_start:
            raise ValueError(
                f"len(text)={len(self.text)} but span is {self.char_end - self.char_start} chars"
            )
        return self

    @model_validator(mode="after")
    def _check_chunk_id(self) -> Self:
        """An explicitly supplied chunk_id (e.g. loaded from the DB) must match its components."""
        expected = make_chunk_id(self.doc_id, self.page, self.chunk_index)
        if self.chunk_id != expected:
            raise ValueError(f"chunk_id {self.chunk_id!r} does not match expected {expected!r}")
        return self


class SearchHit(_Frozen):
    """One retrieval result, recording which retriever(s) found it and at what rank."""

    chunk: Chunk
    # higher = better - for hybrid this is RRF , else the retriever's own
    score: float
    # 1-based rank in each retriever's list; None if retriever did not return this chunk
    bm25_rank: int | None = Field(default=None, ge=1)
    dense_rank: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_found_by_something(self) -> Self:
        """A hit must come from at least one retriever."""
        if self.bm25_rank is None and self.dense_rank is None:
            raise ValueError("SearchHit needs a bm25_rank or a dense_rank")
        return self


class Citation(SourceSpan):
    """An exact, verifiable pointer to the source text supporting a claim."""

    # verify.py forces quotes to be literal source text, not a paraphrase
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_quote_length(self) -> Self:
        """Quote length must match the span; a mismatch means the quote was altered."""
        if len(self.quote) != self.char_end - self.char_start:
            raise ValueError(
                f"len(quote)={len(self.quote)} but span is {self.char_end - self.char_start} chars"
            )
        return self
