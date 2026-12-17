"""Retrieval tests.

Layout:
    1. contracts            - SearchHit and retrieval settings validation
    2. build_fts_query      - query sanitization (pure; FTS5 checked on an in-memory table)
    3. bm25_search          - keyword search on the real ICH index (see conftest.py), plus a
                              tiny hand-built index for exact tie-breaking
    4. dense_search         - a tiny hand-built index with the fake embedder (exact scores,
                              ties, filters, model-mismatch refusal), then the real ICH index
                              with the real model (paraphrased queries find the right document)
    5. rrf_fuse             - fusion on hand-made rankings (pure, no database)
    6. hybrid_search        - the tiny hand-built index with the fake embedder (ranks come from
                              each retriever, filters, validation), then the real ICH index
    7. get_page / get_span  - a tiny hand-built index with a skipped page (exact lookups and
                              every error case), then the real ICH index (every stored chunk
                              round-trips; a quote located on a page becomes a valid citation)
"""

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from groundwork.config import Settings
from groundwork.embed import Embedder, FastEmbedder
from groundwork.ingest import (
    connect,
    init_schema,
    write_document,
    write_embeddings,
    write_index_meta,
)
from groundwork.models import Chunk, Citation, Document, Page, SearchHit, SourceSpan
from groundwork.retrieve import (
    IndexMismatchError,
    PassageNotFoundError,
    bm25_search,
    build_fts_query,
    dense_search,
    get_page,
    get_span,
    hybrid_search,
    rrf_fuse,
)

CHUNK = Chunk(doc_id="ich-q10", page=1, chunk_index=0, char_start=0, char_end=4, text="ICH ")


# ---------------------------------------------------------------------------
# 1. contracts
# ---------------------------------------------------------------------------


# a hit found by only one retriever is valid, with the other retriever's rank left as None
def test_search_hit_found_by_one_retriever() -> None:
    hit = SearchHit(chunk=CHUNK, score=0.5, dense_rank=3)
    assert hit.bm25_rank is None


# a hit with no bm25_rank and no dense_rank is rejected (it must come from some retriever)
def test_search_hit_needs_a_rank() -> None:
    with pytest.raises(ValidationError, match="bm25_rank or a dense_rank"):
        SearchHit(chunk=CHUNK, score=0.5)


# ranks start at 1, so a rank of 0 is rejected
def test_search_hit_ranks_are_one_based() -> None:
    with pytest.raises(ValidationError):
        SearchHit(chunk=CHUNK, score=0.5, bm25_rank=0)


# settings reject asking for more final hits (top_k) than each retriever supplies (candidate_k)
def test_settings_reject_top_k_above_candidate_k() -> None:
    with pytest.raises(ValidationError, match="candidate_k"):
        Settings(top_k=30, candidate_k=20)


# ---------------------------------------------------------------------------
# 2. build_fts_query
# ---------------------------------------------------------------------------

# FTS5 operators and syntax characters become plain quoted terms, joined with OR
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Q1A(R2)", '"q1a" OR "r2"'),
        ('say "hi', '"say" OR "hi"'),
        ("stability AND NOT storage", '"stability" OR "storage"'),
        ("photostability*", '"photostability"'),
        ("-impurities", '"impurities"'),
        ("NEAR(degradation products)", '"near" OR "degradation" OR "products"'),
        ("text:impurities", '"text" OR "impurities"'),
        ("^stability + storage", '"stability" OR "storage"'),
        ("40°C ± 2°C / 75% RH", '"40" OR "c" OR "2" OR "75" OR "rh"'),
    ],
)
def test_build_fts_query_quotes_terms(query: str, expected: str) -> None:
    assert build_fts_query(query) == expected


# queries with nothing searchable left return None (MATCH '' is an FTS5 syntax error)
@pytest.mark.parametrize("query", ["", "   ", "\n\t", "the of and", "What is it?", '""', "((()))", "± / %"])
def test_build_fts_query_returns_none_when_nothing_left(query: str) -> None:
    assert build_fts_query(query) is None


# case and repeats collapse to one term, in first-seen order
def test_build_fts_query_lowercases_and_dedupes() -> None:
    assert build_fts_query("Stability STABILITY storage stability") == '"stability" OR "storage"'


# the query gets the same NFKC normalization as page text, so full-width and compatibility
# characters match what was indexed (micro sign U+00B5 folds to Greek mu U+03BC)
def test_build_fts_query_normalizes_like_ingest() -> None:
    assert build_fts_query("\uff31\uff11\uff21") == '"q1a"'
    assert build_fts_query("10 \u00b5g") == build_fts_query("10 \u03bcg")


# every built query is valid FTS5 syntax, even for hostile input
@pytest.mark.parametrize(
    "query",
    [
        "Q1A(R2)",
        'unbalanced "quote',
        "a AND OR NOT b",
        "NEAR(x y, 2)",
        "col:term",
        "foo*",
        "-x +y ^z",
        "40°C ± 2°C / 75% RH",
        "ich-q1a-r2:p16:c0",
        "drug substance; DROP TABLE chunks; --",
    ],
)
def test_build_fts_query_is_valid_fts5(query: str) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE t USING fts5(text)")
    conn.execute("INSERT INTO t (text) VALUES ('drug substance stability')")
    fts_query = build_fts_query(query)
    assert fts_query is not None
    conn.execute("SELECT * FROM t WHERE t MATCH ?", (fts_query,)).fetchall()


# ---------------------------------------------------------------------------
# 3. bm25_search
# ---------------------------------------------------------------------------

# a query names the right document in the top hit (phrases taken from each guideline)
@pytest.mark.parametrize(
    ("query", "doc_id"),
    [
        ("accelerated storage 40°C ± 2°C / 75% RH ± 5% RH", "ich-q1a-r2"),
        ("Q1A(R2)", "ich-q1a-r2"),
        ("skip lot testing", "ich-q6a"),
        ("design space proposed by the applicant", "ich-q8-r2"),
        ("risk acceptance risk communication", "ich-q9-r1"),
        ("pharmaceutical quality system management review", "ich-q10"),
    ],
)
def test_bm25_top_hit_is_from_expected_document(
    db: sqlite3.Connection, query: str, doc_id: str
) -> None:
    hits = bm25_search(db, query, k=5)
    assert hits
    assert hits[0].chunk.doc_id == doc_id


# hits come back best first: ranks 1..n, scores never increase, at most k, BM25 rank only
def test_bm25_hits_are_ranked(db: sqlite3.Connection) -> None:
    hits = bm25_search(db, "stability testing of new drug substances", k=10)
    assert len(hits) == 10
    assert [h.bm25_rank for h in hits] == list(range(1, 11))
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(h.score > 0 for h in hits)
    assert all(h.dense_rank is None for h in hits)


# hostile queries run against the real index without raising
@pytest.mark.parametrize(
    "query", ["Q1A(R2)", 'unbalanced "quote', "a AND OR NOT b", "NEAR(x y, 2)", "col:term"]
)
def test_bm25_hostile_queries_do_not_raise(db: sqlite3.Connection, query: str) -> None:
    bm25_search(db, query, k=5)


# empty and all-stopword queries return no hits instead of raising
@pytest.mark.parametrize("query", ["", "   ", "the of and"])
def test_bm25_empty_query_returns_nothing(db: sqlite3.Connection, query: str) -> None:
    assert bm25_search(db, query, k=5) == []


# a query whose terms appear nowhere returns no hits without error
def test_bm25_unknown_terms_return_nothing(db: sqlite3.Connection) -> None:
    assert bm25_search(db, "xyzzyqwerty plughfrobnicate", k=5) == []


# the doc_ids filter keeps only those documents and still fills k (it runs before LIMIT):
# "quality" ranks Q9/Q10 chunks first, so a post-LIMIT filter to Q1A would return nothing
def test_bm25_doc_ids_filter(db: sqlite3.Connection) -> None:
    unfiltered = bm25_search(db, "quality", k=5)
    assert all(h.chunk.doc_id != "ich-q1a-r2" for h in unfiltered)
    hits = bm25_search(db, "quality", k=5, doc_ids=["ich-q1a-r2"])
    assert len(hits) == 5
    assert {h.chunk.doc_id for h in hits} == {"ich-q1a-r2"}


# several doc_ids are allowed; results come only from those documents
def test_bm25_doc_ids_filter_several(db: sqlite3.Connection) -> None:
    hits = bm25_search(db, "quality risk", k=10, doc_ids=["ich-q9-r1", "ich-q10"])
    assert hits
    assert {h.chunk.doc_id for h in hits} <= {"ich-q9-r1", "ich-q10"}


# an empty doc_ids list means no documents, not all documents
def test_bm25_empty_doc_ids_returns_nothing(db: sqlite3.Connection) -> None:
    assert bm25_search(db, "design space", k=5, doc_ids=[]) == []


# k must be at least 1 (SQLite would treat a negative LIMIT as no limit)
@pytest.mark.parametrize("k", [0, -1])
def test_bm25_rejects_bad_k(db: sqlite3.Connection, k: int) -> None:
    with pytest.raises(ValueError, match="k must be"):
        bm25_search(db, "stability", k=k)


# every hit satisfies the offset invariant against the stored page text
def test_bm25_hits_satisfy_offset_invariant(db: sqlite3.Connection) -> None:
    hits = bm25_search(db, "specification acceptance criteria impurities", k=20)
    assert hits
    for hit in hits:
        c = hit.chunk
        (page_text,) = db.execute(
            "SELECT text FROM pages WHERE doc_id = ? AND page = ?", (c.doc_id, c.page)
        ).fetchone()
        assert page_text[c.char_start : c.char_end] == c.text


# the same query twice returns the same hits in the same order
def test_bm25_is_deterministic(db: sqlite3.Connection) -> None:
    first = bm25_search(db, "stability testing", k=20)
    assert first == bm25_search(db, "stability testing", k=20)


# chunks with identical text get equal BM25 scores; ties go to the lower chunk_id, whatever
# the insertion order (a tiny hand-built index, so the tie is exact)
def test_bm25_ties_broken_by_chunk_id(tmp_path: Path) -> None:
    text = "drug substance stability"
    conn = connect(tmp_path / "tie.db")
    init_schema(conn)
    document = Document(
        doc_id="doc-a", title="A", source_path=tmp_path / "a.pdf", num_pages=3, sha256="0" * 64
    )
    pages = [Page(doc_id="doc-a", page=n, text=text) for n in (1, 2, 3)]
    chunks = [
        Chunk(doc_id="doc-a", page=n, chunk_index=0, char_start=0, char_end=len(text), text=text)
        for n in (3, 1, 2)
    ]
    write_document(conn, document, pages, chunks)
    hits = bm25_search(conn, "stability", k=3)
    assert len({h.score for h in hits}) == 1
    assert [h.chunk.chunk_id for h in hits] == ["doc-a:p1:c0", "doc-a:p2:c0", "doc-a:p3:c0"]
    conn.close()


# ---------------------------------------------------------------------------
# 4. dense_search
# ---------------------------------------------------------------------------

# one chunk per page; the fake embedder gives each distinct text an unrelated vector
DENSE_PAGES = {
    "doc-a": [
        "Stability testing of new drug substances.",
        "Accelerated storage at 40 C and 75% RH.",
        "Photostability testing of new products.",
    ],
    "doc-b": [
        "Principles of quality risk management.",
        "Senior management is responsible for the quality system.",
    ],
}
N_DENSE_CHUNKS = sum(len(texts) for texts in DENSE_PAGES.values())


def _build_index(
    path: Path, pages_by_doc: dict[str, list[str]], embedder: Embedder
) -> sqlite3.Connection:
    """A tiny hand-built index: each page is one whole-page chunk, embedded with ``embedder``.

    Documents are written in ``pages_by_doc``'s order, so insertion order can differ from
    chunk_id order.
    """
    conn = connect(path)
    init_schema(conn)
    write_index_meta(conn, Settings(), embedder)
    for doc_id, texts in pages_by_doc.items():
        document = Document(
            doc_id=doc_id,
            title=doc_id,
            source_path=path.parent / f"{doc_id}.pdf",
            num_pages=len(texts),
            sha256="0" * 64,
        )
        pages = [Page(doc_id=doc_id, page=n, text=t) for n, t in enumerate(texts, start=1)]
        chunks = [
            Chunk(doc_id=doc_id, page=n, chunk_index=0, char_start=0, char_end=len(t), text=t)
            for n, t in enumerate(texts, start=1)
        ]
        write_document(conn, document, pages, chunks)
        write_embeddings(conn, chunks, embedder.embed_documents(texts), embedder.dim)
    return conn


@pytest.fixture
def fake_index(tmp_path: Path, fake_embedder: Embedder) -> sqlite3.Connection:
    """``DENSE_PAGES`` indexed with the fake embedder."""
    conn = _build_index(tmp_path / "dense.db", DENSE_PAGES, fake_embedder)
    yield conn
    conn.close()


# querying with a chunk's exact text finds that chunk first, with cosine ~1 (the fake
# embedder embeds queries and passages the same way, so the vectors are identical)
def test_dense_exact_text_is_top_hit(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    text = DENSE_PAGES["doc-b"][1]
    hits = dense_search(fake_index, text, k=3, embedder=fake_embedder)
    assert hits[0].chunk.text == text
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


# each score is the cosine of the query and chunk vectors, so the stored BLOBs decode back to
# the vectors ingest wrote (byte order, dtype, row-to-chunk alignment)
def test_dense_scores_are_cosine_similarity(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    query = "any query at all"
    hits = dense_search(fake_index, query, k=N_DENSE_CHUNKS, embedder=fake_embedder)
    q = fake_embedder.embed_query(query)
    for hit in hits:
        expected = float(fake_embedder.embed_documents([hit.chunk.text])[0] @ q)
        assert hit.score == pytest.approx(expected, abs=1e-6)


# hits come back best first: ranks 1..n, scores never increase, dense rank only
def test_dense_hits_are_ranked(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    hits = dense_search(fake_index, "stability", k=4, embedder=fake_embedder)
    assert len(hits) == 4
    assert [h.dense_rank for h in hits] == [1, 2, 3, 4]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(h.bm25_rank is None for h in hits)


# k larger than the corpus returns every chunk once
def test_dense_k_above_corpus_returns_everything(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    hits = dense_search(fake_index, "stability", k=50, embedder=fake_embedder)
    assert len(hits) == N_DENSE_CHUNKS
    assert len({h.chunk.chunk_id for h in hits}) == N_DENSE_CHUNKS


# unlike BM25, stopwords are not stripped: an all-stopword query still returns hits
def test_dense_stopword_query_returns_hits(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    assert len(dense_search(fake_index, "what is it", k=3, embedder=fake_embedder)) == 3


# empty and whitespace-only queries return no hits instead of embedding nothing
@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_dense_empty_query_returns_nothing(
    fake_index: sqlite3.Connection, fake_embedder: Embedder, query: str
) -> None:
    assert dense_search(fake_index, query, k=3, embedder=fake_embedder) == []


# the doc_ids filter runs before ranking: the query matches a doc-a chunk exactly, yet
# filtering to doc-b still returns k doc-b hits
def test_dense_doc_ids_filter(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    query = DENSE_PAGES["doc-a"][0]
    hits = dense_search(fake_index, query, k=2, embedder=fake_embedder, doc_ids=["doc-b"])
    assert len(hits) == 2
    assert {h.chunk.doc_id for h in hits} == {"doc-b"}


# an empty doc_ids list means no documents, not all documents
def test_dense_empty_doc_ids_returns_nothing(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    assert dense_search(fake_index, "stability", k=3, embedder=fake_embedder, doc_ids=[]) == []


# k must be at least 1
@pytest.mark.parametrize("k", [0, -1])
def test_dense_rejects_bad_k(
    fake_index: sqlite3.Connection, fake_embedder: Embedder, k: int
) -> None:
    with pytest.raises(ValueError, match="k must be"):
        dense_search(fake_index, "stability", k=k, embedder=fake_embedder)


# chunks with identical text get identical vectors and scores; ties go to the lower chunk_id,
# whatever the insertion order (documents written c, a, b)
def test_dense_ties_broken_by_chunk_id(tmp_path: Path, fake_embedder: Embedder) -> None:
    text = "drug substance stability"
    pages = {"doc-c": [text], "doc-a": [text], "doc-b": [text]}
    conn = _build_index(tmp_path / "tie.db", pages, fake_embedder)
    hits = dense_search(conn, "stability", k=3, embedder=fake_embedder)
    assert len({h.score for h in hits}) == 1
    assert [h.chunk.chunk_id for h in hits] == ["doc-a:p1:c0", "doc-b:p1:c0", "doc-c:p1:c0"]
    conn.close()


# a different model with the same dim is refused: its vectors would compare without error but
# the scores would be meaningless
def test_dense_refuses_other_model_with_same_dim(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    fake_embedder.model_name = "other-model"
    with pytest.raises(IndexMismatchError, match="make ingest"):
        dense_search(fake_index, "stability", k=3, embedder=fake_embedder)


# a different dim is refused
def test_dense_refuses_other_dim(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    fake_embedder.dim = 16
    with pytest.raises(IndexMismatchError, match="make ingest"):
        dense_search(fake_index, "stability", k=3, embedder=fake_embedder)


# a mismatch is reported even for queries that would otherwise return [] early
@pytest.mark.parametrize(("query", "doc_ids"), [("", None), ("stability", [])])
def test_dense_refuses_mismatch_before_early_returns(
    fake_index: sqlite3.Connection,
    fake_embedder: Embedder,
    query: str,
    doc_ids: list[str] | None,
) -> None:
    fake_embedder.model_name = "other-model"
    with pytest.raises(IndexMismatchError):
        dense_search(fake_index, query, k=3, embedder=fake_embedder, doc_ids=doc_ids)


# an index without embedding metadata (no table, or a key missing) is refused, not searched
@pytest.mark.parametrize(
    "damage",
    [
        "DROP TABLE index_meta",
        "DELETE FROM index_meta WHERE key = 'embedding_model'",
        "DELETE FROM index_meta WHERE key = 'dim'",
    ],
)
def test_dense_refuses_index_without_metadata(
    fake_index: sqlite3.Connection, fake_embedder: Embedder, damage: str
) -> None:
    fake_index.execute(damage)
    with pytest.raises(IndexMismatchError, match="make ingest"):
        dense_search(fake_index, "stability", k=3, embedder=fake_embedder)


# a stored vector of the wrong length is reported by chunk_id, not as a numpy shape error
def test_dense_refuses_corrupt_vector(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    fake_index.execute(
        "UPDATE chunk_embeddings SET vector = ? WHERE chunk_id = ?", (b"\x00" * 8, "doc-a:p2:c0")
    )
    with pytest.raises(IndexMismatchError, match="doc-a:p2:c0"):
        dense_search(fake_index, "stability", k=3, embedder=fake_embedder)


# on the real index with the real model, reworded questions that share few words with the
# guideline text still find the right document in the top 3
@pytest.mark.parametrize(
    ("query", "doc_id"),
    [
        ("how long should accelerated stability testing last?", "ich-q1a-r2"),
        ("how hot and humid should accelerated stability testing be", "ich-q1a-r2"),
        ("which tests and limits must a new drug product meet before release", "ich-q6a"),
        ("how much effort and documentation should go into managing a risk", "ich-q9-r1"),
        ("who in the company is accountable for the quality system", "ich-q10"),
    ],
)
def test_dense_paraphrase_finds_expected_document(
    db: sqlite3.Connection, fast_embedder: FastEmbedder, query: str, doc_id: str
) -> None:
    hits = dense_search(db, query, k=3, embedder=fast_embedder)
    assert doc_id in {h.chunk.doc_id for h in hits}


# real-index hits are ranked, cosine scores stay within [-1, 1], dense rank only
def test_dense_real_hits_are_ranked(db: sqlite3.Connection, fast_embedder: FastEmbedder) -> None:
    hits = dense_search(db, "stability testing of new drug substances", k=10, embedder=fast_embedder)
    assert len(hits) == 10
    assert [h.dense_rank for h in hits] == list(range(1, 11))
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 - 1e-5 <= s <= 1.0 + 1e-5 for s in scores)
    assert all(h.bm25_rank is None for h in hits)


# the doc_ids filter keeps only those documents and still fills k on the real index
def test_dense_real_doc_ids_filter(db: sqlite3.Connection, fast_embedder: FastEmbedder) -> None:
    hits = dense_search(db, "quality", k=5, embedder=fast_embedder, doc_ids=["ich-q1a-r2"])
    assert len(hits) == 5
    assert {h.chunk.doc_id for h in hits} == {"ich-q1a-r2"}


# every hit satisfies the offset invariant against the stored page text
def test_dense_hits_satisfy_offset_invariant(
    db: sqlite3.Connection, fast_embedder: FastEmbedder
) -> None:
    hits = dense_search(db, "specification acceptance criteria impurities", k=20, embedder=fast_embedder)
    assert hits
    for hit in hits:
        c = hit.chunk
        (page_text,) = db.execute(
            "SELECT text FROM pages WHERE doc_id = ? AND page = ?", (c.doc_id, c.page)
        ).fetchone()
        assert page_text[c.char_start : c.char_end] == c.text


# the same query twice returns the same hits in the same order
def test_dense_is_deterministic(db: sqlite3.Connection, fast_embedder: FastEmbedder) -> None:
    first = dense_search(db, "stability testing", k=20, embedder=fast_embedder)
    assert first == dense_search(db, "stability testing", k=20, embedder=fast_embedder)


# ---------------------------------------------------------------------------
# 5. rrf_fuse
# ---------------------------------------------------------------------------

RRF_K = 60


def _chunk(page: int) -> Chunk:
    """A one-chunk page of ``doc-a``; chunk_id ``doc-a:p{page}:c0`` (keep page < 10 so string
    order matches numeric order)."""
    return Chunk(doc_id="doc-a", page=page, chunk_index=0, char_start=0, char_end=4, text="text")


def _bm25(*pages: int) -> list[SearchHit]:
    """A BM25 list with these pages at ranks 1, 2, ... (scores are ignored by fusion)."""
    return [SearchHit(chunk=_chunk(p), score=0.0, bm25_rank=r) for r, p in enumerate(pages, 1)]


def _dense(*pages: int) -> list[SearchHit]:
    """A dense list with these pages at ranks 1, 2, ... (scores are ignored by fusion)."""
    return [SearchHit(chunk=_chunk(p), score=0.0, dense_rank=r) for r, p in enumerate(pages, 1)]


def _ids(hits: list[SearchHit]) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


# a chunk found by both retrievers (rank 2 in each) beats one ranked first by only one:
# 1/62 + 1/62 > 1/61
def test_rrf_chunk_in_both_lists_beats_top_of_one() -> None:
    hits = rrf_fuse(_bm25(1, 2), _dense(3, 2), k=3, rrf_k=RRF_K)
    assert _ids(hits)[0] == "doc-a:p2:c0"


# the fused score is sum(1 / (rrf_k + rank)) over the lists a chunk is in
def test_rrf_scores_follow_formula() -> None:
    hits = {h.chunk.chunk_id: h for h in rrf_fuse(_bm25(1, 2), _dense(3, 2), k=3, rrf_k=RRF_K)}
    assert hits["doc-a:p2:c0"].score == pytest.approx(2 / (RRF_K + 2))
    assert hits["doc-a:p1:c0"].score == pytest.approx(1 / (RRF_K + 1))
    assert hits["doc-a:p3:c0"].score == pytest.approx(1 / (RRF_K + 1))


# each fused hit keeps the rank from every list it was in, and None for a list it wasn't in
def test_rrf_keeps_both_ranks() -> None:
    hits = {h.chunk.chunk_id: h for h in rrf_fuse(_bm25(1, 2), _dense(3, 2), k=3, rrf_k=RRF_K)}
    assert (hits["doc-a:p2:c0"].bm25_rank, hits["doc-a:p2:c0"].dense_rank) == (2, 2)
    assert (hits["doc-a:p1:c0"].bm25_rank, hits["doc-a:p1:c0"].dense_rank) == (1, None)
    assert (hits["doc-a:p3:c0"].bm25_rank, hits["doc-a:p3:c0"].dense_rank) == (None, 1)


# equal fused scores (rank 1 in BM25 only vs rank 1 in dense only) go to the lower chunk_id,
# whichever list the lower chunk_id came from
@pytest.mark.parametrize(("bm25_page", "dense_page"), [(3, 1), (1, 3)])
def test_rrf_ties_broken_by_chunk_id(bm25_page: int, dense_page: int) -> None:
    hits = rrf_fuse(_bm25(bm25_page), _dense(dense_page), k=2, rrf_k=RRF_K)
    assert hits[0].score == hits[1].score
    assert _ids(hits) == ["doc-a:p1:c0", "doc-a:p3:c0"]


# hits come back best first, at most k of them
def test_rrf_sorted_and_cut_to_k() -> None:
    hits = rrf_fuse(_bm25(1, 2, 3, 4), _dense(4, 5, 6, 1), k=3, rrf_k=RRF_K)
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


# k above the number of distinct chunks returns each chunk once
def test_rrf_k_above_union_returns_everything_once() -> None:
    hits = rrf_fuse(_bm25(1, 2), _dense(2, 3), k=10, rrf_k=RRF_K)
    assert sorted(_ids(hits)) == ["doc-a:p1:c0", "doc-a:p2:c0", "doc-a:p3:c0"]


# with one list empty (e.g. an all-stopword query gets no BM25 hits) the other list's order
# comes through unchanged
def test_rrf_one_list_empty() -> None:
    hits = rrf_fuse([], _dense(5, 2, 7), k=3, rrf_k=RRF_K)
    assert _ids(hits) == ["doc-a:p5:c0", "doc-a:p2:c0", "doc-a:p7:c0"]
    assert [h.dense_rank for h in hits] == [1, 2, 3]
    assert all(h.bm25_rank is None for h in hits)


# both lists empty fuse to nothing
def test_rrf_both_lists_empty() -> None:
    assert rrf_fuse([], [], k=5, rrf_k=RRF_K) == []


# rrf_k sets how much a top rank outweighs agreement: chunk 1 is BM25 rank 1 only, chunk 2 is
# rank 5 in both. Chunk 2 wins iff 2 / (rrf_k + 5) > 1 / (rrf_k + 1), i.e. iff rrf_k > 3
@pytest.mark.parametrize(("rrf_k", "winner"), [(1, "doc-a:p1:c0"), (60, "doc-a:p2:c0")])
def test_rrf_k_controls_top_rank_weight(rrf_k: int, winner: str) -> None:
    bm25 = [
        SearchHit(chunk=_chunk(1), score=0.0, bm25_rank=1),
        SearchHit(chunk=_chunk(2), score=0.0, bm25_rank=5),
    ]
    dense = [SearchHit(chunk=_chunk(2), score=0.0, dense_rank=5)]
    assert _ids(rrf_fuse(bm25, dense, k=2, rrf_k=rrf_k))[0] == winner


# k and rrf_k must be at least 1
@pytest.mark.parametrize(("k", "rrf_k", "match"), [(0, 60, "k must be"), (5, 0, "rrf_k must be")])
def test_rrf_rejects_bad_k(k: int, rrf_k: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        rrf_fuse(_bm25(1), _dense(1), k=k, rrf_k=rrf_k)


# a hit without the rank for the list it was passed in (lists swapped by mistake) is rejected
def test_rrf_rejects_hit_without_its_rank() -> None:
    with pytest.raises(ValueError, match="no bm25_rank"):
        rrf_fuse(_dense(1), [], k=1, rrf_k=RRF_K)


# the same chunk twice in one list is rejected rather than counted twice
def test_rrf_rejects_duplicate_chunk_in_one_list() -> None:
    bm25 = [
        SearchHit(chunk=_chunk(1), score=0.0, bm25_rank=1),
        SearchHit(chunk=_chunk(1), score=0.0, bm25_rank=2),
    ]
    with pytest.raises(ValueError, match="twice"):
        rrf_fuse(bm25, [], k=2, rrf_k=RRF_K)


# ---------------------------------------------------------------------------
# 6. hybrid_search
# ---------------------------------------------------------------------------

# explicit rather than Settings(), so a GROUNDWORK_* env var can't change what the tests check
CANDIDATE_K = 20


def _hybrid(
    conn: sqlite3.Connection, query: str, k: int, embedder: Embedder, **kwargs
) -> list[SearchHit]:
    """``hybrid_search`` with the test candidate depth and rrf_k."""
    return hybrid_search(
        conn, query, k, embedder, candidate_k=CANDIDATE_K, rrf_k=RRF_K, **kwargs
    )


# querying with a chunk's exact text puts it first in both lists, so it is the top fused hit
# with the maximum score 2 / (rrf_k + 1)
def test_hybrid_exact_text_is_top_hit(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    text = DENSE_PAGES["doc-a"][2]
    hits = _hybrid(fake_index, text, 3, fake_embedder)
    assert hits[0].chunk.text == text
    assert (hits[0].bm25_rank, hits[0].dense_rank) == (1, 1)
    assert hits[0].score == pytest.approx(2 / (RRF_K + 1))


# each hit's ranks are the ones the individual retrievers give it at candidate_k depth
def test_hybrid_ranks_come_from_each_retriever(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    query = "stability testing"
    bm25 = {h.chunk.chunk_id: h.bm25_rank for h in bm25_search(fake_index, query, CANDIDATE_K)}
    dense = {
        h.chunk.chunk_id: h.dense_rank
        for h in dense_search(fake_index, query, CANDIDATE_K, fake_embedder)
    }
    hits = _hybrid(fake_index, query, N_DENSE_CHUNKS, fake_embedder)
    assert len(hits) == N_DENSE_CHUNKS
    for hit in hits:
        assert hit.bm25_rank == bm25.get(hit.chunk.chunk_id)
        assert hit.dense_rank == dense.get(hit.chunk.chunk_id)


# hits come back best first, ties by chunk_id, each chunk once
def test_hybrid_hits_are_sorted(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    hits = _hybrid(fake_index, "quality stability testing", N_DENSE_CHUNKS, fake_embedder)
    assert hits == sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))
    assert len(set(_ids(hits))) == len(hits)


# an all-stopword query gets no BM25 hits but still returns k dense-only hits
def test_hybrid_stopword_query_returns_dense_hits(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    hits = _hybrid(fake_index, "what is it", 3, fake_embedder)
    assert len(hits) == 3
    assert all(h.bm25_rank is None and h.dense_rank is not None for h in hits)


# empty and whitespace-only queries return no hits
@pytest.mark.parametrize("query", ["", "   "])
def test_hybrid_empty_query_returns_nothing(
    fake_index: sqlite3.Connection, fake_embedder: Embedder, query: str
) -> None:
    assert _hybrid(fake_index, query, 3, fake_embedder) == []


# doc_ids is passed to both retrievers: the query matches a doc-a chunk exactly, yet filtering
# to doc-b still returns k doc-b hits
def test_hybrid_doc_ids_filter(fake_index: sqlite3.Connection, fake_embedder: Embedder) -> None:
    query = DENSE_PAGES["doc-a"][0]
    hits = _hybrid(fake_index, query, 2, fake_embedder, doc_ids=["doc-b"])
    assert len(hits) == 2
    assert {h.chunk.doc_id for h in hits} == {"doc-b"}


# an empty doc_ids list means no documents, not all documents
def test_hybrid_empty_doc_ids_returns_nothing(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    assert _hybrid(fake_index, "stability", 3, fake_embedder, doc_ids=[]) == []


# k must be at least 1
@pytest.mark.parametrize("k", [0, -1])
def test_hybrid_rejects_bad_k(
    fake_index: sqlite3.Connection, fake_embedder: Embedder, k: int
) -> None:
    with pytest.raises(ValueError, match="k must be"):
        _hybrid(fake_index, "stability", k, fake_embedder)


# k above candidate_k is rejected rather than silently returning fewer hits
def test_hybrid_rejects_k_above_candidate_k(
    fake_index: sqlite3.Connection, fake_embedder: Embedder
) -> None:
    with pytest.raises(ValueError, match="candidate_k"):
        hybrid_search(fake_index, "stability", 6, fake_embedder, candidate_k=5, rrf_k=RRF_K)


# a model mismatch is refused, even for queries that would otherwise return nothing or only
# BM25 could answer
@pytest.mark.parametrize(
    ("query", "doc_ids"), [("stability", None), ("", None), ("stability", []), ("the of and", None)]
)
def test_hybrid_refuses_model_mismatch(
    fake_index: sqlite3.Connection,
    fake_embedder: Embedder,
    query: str,
    doc_ids: list[str] | None,
) -> None:
    fake_embedder.model_name = "other-model"
    with pytest.raises(IndexMismatchError, match="make ingest"):
        _hybrid(fake_index, query, 3, fake_embedder, doc_ids=doc_ids)


# on the real index, keyword-heavy and paraphrased queries both find the right document in the
# top 5
@pytest.mark.parametrize(
    ("query", "doc_id"),
    [
        ("accelerated stability 40°C ± 2°C / 75% RH", "ich-q1a-r2"),
        ("how should a company manage quality risk", "ich-q9-r1"),
        ("how hot and humid should accelerated stability testing be", "ich-q1a-r2"),
        ("who in the company is accountable for the quality system", "ich-q10"),
    ],
)
def test_hybrid_finds_expected_document(
    db: sqlite3.Connection, fast_embedder: FastEmbedder, query: str, doc_id: str
) -> None:
    hits = _hybrid(db, query, 5, fast_embedder)
    assert doc_id in {h.chunk.doc_id for h in hits}


# on the real index, a question about one known passage finds the page it is on in the top 5,
# not just the right document. The gold is a literal quote, so the test first checks that the
# quote is on the expected page (a stale page number fails there, not as a retrieval miss)
@pytest.mark.parametrize(
    ("query", "doc_id", "page", "quote"),
    [
        (
            (
                "testing frequency at the long term storage condition for a drug substance "
                "with a 12 month re-test period"
            ),
            "ich-q1a-r2",
            9,
            "For drug substances with a proposed re-test period of at least 12 months",
        ),
        (
            "osmolarity when tonicity is declared on the label",
            "ich-q6a",
            21,
            "When the tonicity of a product is declared in its labeling",
        ),
        (
            "what is the purpose of risk control",
            "ich-q9-r1",
            9,
            "The purpose of risk control is to reduce the risk to an acceptable level",
        ),
        (
            "what should the management review system include",
            "ich-q10",
            15,
            "The management review system should include",
        ),
        (
            "what goes in a quality manual",
            "ich-q10",
            8,
            "A Quality Manual or equivalent documentation approach should be established",
        ),
    ],
)
def test_hybrid_finds_expected_page(
    db: sqlite3.Connection,
    fast_embedder: FastEmbedder,
    query: str,
    doc_id: str,
    page: int,
    quote: str,
) -> None:
    assert quote in get_page(db, doc_id, page).text, f"gold quote not on {doc_id} p.{page}"
    hits = _hybrid(db, query, 5, fast_embedder)
    found = [(h.chunk.doc_id, h.chunk.page) for h in hits]
    assert (doc_id, page) in found, f"{doc_id} p.{page} not in top 5: {found}"


# for an ordinary query the retrievers agree on something: some top hit was found by both
def test_hybrid_real_hits_include_agreement(
    db: sqlite3.Connection, fast_embedder: FastEmbedder
) -> None:
    hits = _hybrid(db, "stability testing of new drug substances", 5, fast_embedder)
    assert len(hits) == 5
    assert any(h.bm25_rank is not None and h.dense_rank is not None for h in hits)


# the doc_ids filter keeps only those documents and still fills k on the real index
def test_hybrid_real_doc_ids_filter(db: sqlite3.Connection, fast_embedder: FastEmbedder) -> None:
    hits = _hybrid(db, "quality", 5, fast_embedder, doc_ids=["ich-q1a-r2"])
    assert len(hits) == 5
    assert {h.chunk.doc_id for h in hits} == {"ich-q1a-r2"}


# every hit satisfies the offset invariant against the stored page text
def test_hybrid_hits_satisfy_offset_invariant(
    db: sqlite3.Connection, fast_embedder: FastEmbedder
) -> None:
    hits = _hybrid(db, "specification acceptance criteria impurities", 20, fast_embedder)
    assert hits
    for hit in hits:
        c = hit.chunk
        (page_text,) = db.execute(
            "SELECT text FROM pages WHERE doc_id = ? AND page = ?", (c.doc_id, c.page)
        ).fetchone()
        assert page_text[c.char_start : c.char_end] == c.text


# the same query twice returns the same hits in the same order
def test_hybrid_is_deterministic(db: sqlite3.Connection, fast_embedder: FastEmbedder) -> None:
    first = _hybrid(db, "stability testing", 20, fast_embedder)
    assert first == _hybrid(db, "stability testing", 20, fast_embedder)


# ---------------------------------------------------------------------------
# 7. get_page / get_span
# ---------------------------------------------------------------------------

# doc-a has 3 pages in the PDF but page 2 was "skipped at ingest" (not in the pages table);
# doc-b has a page 2, so a lookup that ignored doc_id would wrongly find it
PASSAGE_PAGES = {
    ("doc-a", 1): "Stability testing of new drug substances.",
    ("doc-a", 3): "Accelerated storage at 40°C ± 2°C / 75% RH.",
    ("doc-b", 1): "Principles of quality risk management.",
    ("doc-b", 2): "Senior management is responsible for the quality system.",
}
PASSAGE_NUM_PAGES = {"doc-a": 3, "doc-b": 2}


@pytest.fixture
def passage_index(tmp_path: Path) -> sqlite3.Connection:
    """``PASSAGE_PAGES`` written as-is: one whole-page chunk per stored page, no embeddings."""
    conn = connect(tmp_path / "passage.db")
    init_schema(conn)
    for doc_id, num_pages in PASSAGE_NUM_PAGES.items():
        document = Document(
            doc_id=doc_id,
            title=doc_id,
            source_path=tmp_path / f"{doc_id}.pdf",
            num_pages=num_pages,
            sha256="0" * 64,
        )
        stored = {page: text for (d, page), text in PASSAGE_PAGES.items() if d == doc_id}
        pages = [Page(doc_id=doc_id, page=n, text=t) for n, t in stored.items()]
        chunks = [
            Chunk(doc_id=doc_id, page=n, chunk_index=0, char_start=0, char_end=len(t), text=t)
            for n, t in stored.items()
        ]
        write_document(conn, document, pages, chunks)
    yield conn
    conn.close()


# a stored page comes back as a Page with exactly the stored text
def test_get_page_returns_stored_text(passage_index: sqlite3.Connection) -> None:
    page = get_page(passage_index, "doc-a", 3)
    assert page == Page(doc_id="doc-a", page=3, text=PASSAGE_PAGES[("doc-a", 3)])


# both keys are used: doc-b has a page 2, but doc-a's page 2 is still not found
def test_get_page_matches_doc_and_page(passage_index: sqlite3.Connection) -> None:
    assert get_page(passage_index, "doc-b", 2).text == PASSAGE_PAGES[("doc-b", 2)]
    with pytest.raises(PassageNotFoundError):
        get_page(passage_index, "doc-a", 2)


# a doc_id that was never ingested says so
def test_get_page_unknown_doc_raises(passage_index: sqlite3.Connection) -> None:
    with pytest.raises(PassageNotFoundError, match="unknown doc_id 'doc-z'"):
        get_page(passage_index, "doc-z", 1)


# a page number outside the PDF (0, negative, past the last page) names the valid range
@pytest.mark.parametrize("page", [0, -1, 4])
def test_get_page_out_of_range_raises(passage_index: sqlite3.Connection, page: int) -> None:
    with pytest.raises(PassageNotFoundError, match=r"doc-a has pages 1-3"):
        get_page(passage_index, "doc-a", page)


# a real page that ingest skipped gets its own message, so the agent stops retrying it
def test_get_page_skipped_page_raises(passage_index: sqlite3.Connection) -> None:
    with pytest.raises(PassageNotFoundError, match="skipped at ingest"):
        get_page(passage_index, "doc-a", 2)


# a span returns exactly the stored characters in [char_start, char_end)
def test_get_span_returns_slice(passage_index: sqlite3.Connection) -> None:
    span = SourceSpan(doc_id="doc-a", page=1, char_start=10, char_end=17)
    assert get_span(passage_index, span) == "testing"


# char_end == len(page) is the last valid end (half-open range), so a whole-page span works
def test_get_span_whole_page(passage_index: sqlite3.Connection) -> None:
    text = PASSAGE_PAGES[("doc-b", 1)]
    span = SourceSpan(doc_id="doc-b", page=1, char_start=0, char_end=len(text))
    assert get_span(passage_index, span) == text


# offsets count characters, not bytes: "°" and "±" are 2 bytes in UTF-8 but 1 char here
def test_get_span_counts_characters_not_bytes(passage_index: sqlite3.Connection) -> None:
    text = PASSAGE_PAGES[("doc-a", 3)]
    start = text.index("40°C")
    span = SourceSpan(doc_id="doc-a", page=3, char_start=start, char_end=start + len("40°C ± 2°C"))
    assert get_span(passage_index, span) == "40°C ± 2°C"


# a Chunk and a Citation can be passed directly (both are SourceSpans); a correct one
# round-trips to its own text / quote
def test_get_span_accepts_chunk_and_citation(passage_index: sqlite3.Connection) -> None:
    text = PASSAGE_PAGES[("doc-b", 2)]
    chunk = Chunk(doc_id="doc-b", page=2, chunk_index=0, char_start=0, char_end=len(text), text=text)
    assert get_span(passage_index, chunk) == chunk.text
    start = text.index("responsible")
    citation = Citation(
        doc_id="doc-b", page=2, char_start=start, char_end=start + 11, quote="responsible"
    )
    assert get_span(passage_index, citation) == citation.quote


# a citation with the right quote but shifted offsets does not round-trip: get_span reads
# the database, never the citation's own quote (what verify.py relies on to catch bad offsets)
def test_get_span_exposes_wrong_offsets(passage_index: sqlite3.Connection) -> None:
    text = PASSAGE_PAGES[("doc-b", 2)]
    start = text.index("responsible") + 1
    citation = Citation(
        doc_id="doc-b", page=2, char_start=start, char_end=start + 11, quote="responsible"
    )
    assert get_span(passage_index, citation) != citation.quote


# a span running past the end of the page raises instead of returning a shorter string
# (partly past: slicing would truncate; wholly past: slicing would return "")
@pytest.mark.parametrize(("start_back", "end_past"), [(5, 1), (-5, 10)])
def test_get_span_past_end_raises(
    passage_index: sqlite3.Connection, start_back: int, end_past: int
) -> None:
    length = len(PASSAGE_PAGES[("doc-a", 1)])
    span = SourceSpan(
        doc_id="doc-a", page=1, char_start=length - start_back, char_end=length + end_past
    )
    with pytest.raises(ValueError, match="runs past the end"):
        get_span(passage_index, span)


# a span on a page with no stored text raises the same error as get_page
def test_get_span_missing_page_raises(passage_index: sqlite3.Connection) -> None:
    span = SourceSpan(doc_id="doc-a", page=2, char_start=0, char_end=5)
    with pytest.raises(PassageNotFoundError, match="skipped at ingest"):
        get_span(passage_index, span)


# real index: every stored chunk round-trips through get_span, so the chunks and pages tables
# share one coordinate space across the whole corpus
def test_get_span_matches_every_stored_chunk(db: sqlite3.Connection) -> None:
    columns = ("chunk_id", "doc_id", "page", "chunk_index", "char_start", "char_end", "text")
    rows = db.execute(f"SELECT {', '.join(columns)} FROM chunks").fetchall()
    assert rows
    for row in rows:
        chunk = Chunk(**dict(zip(columns, row)))
        assert get_span(db, chunk) == chunk.text, chunk.chunk_id


# real index: the eval / verify.py flow. A quote found with get_page(...).text.find() gives
# offsets that make a valid Citation, and get_span on that citation returns the quote
def test_quote_located_on_page_round_trips(db: sqlite3.Connection) -> None:
    quote = "40°C ± 2°C"
    hits = bm25_search(db, "accelerated storage 40°C ± 2°C / 75% RH ± 5% RH", k=1)
    assert hits
    chunk = hits[0].chunk
    page = get_page(db, chunk.doc_id, chunk.page)
    start = page.text.find(quote)
    assert start >= 0, f"{quote!r} not on {chunk.doc_id} p.{chunk.page}"
    citation = Citation(
        doc_id=chunk.doc_id, page=chunk.page, char_start=start, char_end=start + len(quote),
        quote=quote,
    )
    assert get_span(db, citation) == quote
