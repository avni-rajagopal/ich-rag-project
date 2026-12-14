"""Retrieval tests.

Layout:
    1. contracts            - SearchHit and retrieval settings validation
    2. build_fts_query      - query sanitization (pure; FTS5 checked on an in-memory table)
    3. bm25_search          - keyword search on the real ICH index (see conftest.py), plus a
                              tiny hand-built index for exact tie-breaking
    4. dense_search         - a tiny hand-built index with the fake embedder (exact scores,
                              ties, filters, model-mismatch refusal), then the real ICH index
                              with the real model (paraphrased queries find the right document)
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
from groundwork.models import Chunk, Document, Page, SearchHit
from groundwork.retrieve import IndexMismatchError, bm25_search, build_fts_query, dense_search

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
