"""Retrieval over the SQLite index built by ``ingest.py``.

BM25 keyword search runs on the ``chunks_fts`` FTS5 table. User text is never passed to
``MATCH`` as-is: FTS5 parses it as a query language (``(``, ``"``, ``*``, ``-``, ``:``,
``AND``/``OR``/``NOT``/``NEAR``), so a query like "Q1A(R2)" would crash or change meaning.
Queries are reduced to plain terms, each quoted as a literal, and joined with ``OR``.

Dense search is brute force: every stored vector is loaded and scored against the query with
one matrix-vector product. A few hundred chunks x 384 floats is ~0.5 MB and well under a
millisecond, and it is exact with no second index to keep in sync with SQLite. Caching the
matrix between calls is the first fix if loading it shows up in latency; an approximate
nearest-neighbour index (HNSW via pgvector or sqlite-vec) is worth it at roughly 10^5-10^6
chunks, where a full scan per query gets too slow or the matrix no longer fits in memory.
"""

import re
import sqlite3
from collections.abc import Sequence

import numpy as np

from groundwork.embed import Embedder
from groundwork.ingest import normalize_block
from groundwork.models import Chunk, SearchHit

# roughly what FTS5's default unicode61 tokenizer treats as one token: runs of letters/digits.
# "Q1A(R2)" -> "q1a", "r2"; "40°C ± 2°C" -> "40", "c", "2", "c"
_TERM = re.compile(r"\w+")

# FTS5 has no stopword list. Under OR, these words match nearly every chunk, adding noise to
# the ranking without helping it, so they are dropped from the query
_STOPWORDS = frozenset(
    """
    a an the and or but if of in on at to for from by with as into about than then
    is are was were be been being am do does did done have has had
    it its this that these those there here
    i you he she we they me him her us them my your our their
    what which who whom whose when where why how
    can could would will shall may might
    not no nor so such too very just also only
    """.split()
)

# columns of the ``chunks`` table in the order ``_row_to_chunk`` expects
_CHUNK_COLUMNS = ("chunk_id", "doc_id", "page", "chunk_index", "char_start", "char_end", "text")


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedding model or dim than the one searching it.

    Vectors from two models live in unrelated spaces: comparing them gives scores that look
    normal but mean nothing, even when the dims happen to match. So search refuses instead.
    """


def build_fts_query(query: str) -> str | None:
    """Turn free text into a safe FTS5 ``MATCH`` expression, or ``None`` if nothing is left.

    The query is normalized the same way as page text at ingest (NFKC etc.), lowercased, and
    split into terms. Stopwords and repeated terms are dropped. Each remaining term is quoted
    so FTS5 reads it as a literal, then terms are joined with ``OR`` (FTS5's default is AND,
    which would require every word to appear in one chunk). ``None`` means the caller should
    return no hits: ``MATCH ''`` is a syntax error in FTS5.
    """
    text = normalize_block(query).lower()
    terms: list[str] = []
    for term in _TERM.findall(text):
        if term not in _STOPWORDS and term not in terms:
            terms.append(term)
    if not terms:
        return None
    # \w+ can't contain a quote, but double any anyway so the quoting stays safe if _TERM changes
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _row_to_chunk(row: Sequence) -> Chunk:
    """Build a ``Chunk`` from a row whose first columns are ``_CHUNK_COLUMNS``, in that order."""
    return Chunk(**dict(zip(_CHUNK_COLUMNS, row)))


def _check_k(k: int) -> None:
    """Reject ``k < 1``: SQLite treats a negative LIMIT as "no limit", so it'd return everything."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _doc_filter_sql(doc_ids: Sequence[str] | None) -> tuple[str, list[str]]:
    """SQL ``AND`` clause (on alias ``c``) and params restricting to ``doc_ids``; empty if None."""
    if doc_ids is None:
        return "", []
    return f" AND c.doc_id IN ({', '.join('?' * len(doc_ids))})", list(doc_ids)


def _check_index_matches(conn: sqlite3.Connection, embedder: Embedder) -> None:
    """Raise ``IndexMismatchError`` unless the index was built with ``embedder``'s model and dim."""
    try:
        meta = dict(conn.execute("SELECT key, value FROM index_meta").fetchall())
    except sqlite3.OperationalError:
        # no index_meta table: built before embeddings existed, or not built at all
        meta = {}
    built_model = meta.get("embedding_model")
    built_dim = meta.get("dim")
    if built_model is None or built_dim is None:
        raise IndexMismatchError(
            "index has no embedding metadata (built before embeddings were added?); "
            "re-run `make ingest`"
        )
    if built_model != embedder.model_name or int(built_dim) != embedder.dim:
        raise IndexMismatchError(
            f"index was built with {built_model!r} (dim {built_dim}) but search is configured "
            f"with {embedder.model_name!r} (dim {embedder.dim}); re-run `make ingest`"
        )


def bm25_search(
    conn: sqlite3.Connection,
    query: str,
    k: int,
    doc_ids: Sequence[str] | None = None,
) -> list[SearchHit]:
    """Keyword search: the top ``k`` chunks for ``query`` ranked by FTS5's BM25.

    Returns ``[]`` for an empty or all-stopword query. ``doc_ids`` restricts results to those
    documents; the filter runs in SQL, before ``LIMIT``, so it never reduces the hit count.
    ``doc_ids=[]`` means no documents and returns ``[]``. Raises ``ValueError`` if ``k < 1``.
    Each hit has ``bm25_rank`` set (1-based) and ``score = -bm25()``, so higher is better.
    Ties are broken by ``chunk_id`` so results are deterministic.
    """
    _check_k(k)
    fts_query = build_fts_query(query)
    if fts_query is None:
        return []
    # an explicit empty filter means "no documents", not "all documents"
    if doc_ids is not None and not doc_ids:
        return []

    columns = ", ".join(f"c.{name}" for name in _CHUNK_COLUMNS)
    sql = f"""
        SELECT {columns}, bm25(chunks_fts) AS bm25_score
        FROM chunks_fts
        JOIN chunks AS c ON c.chunk_id = chunks_fts.chunk_id
        WHERE chunks_fts MATCH ?
    """
    params: list[str | int] = [fts_query]
    doc_sql, doc_params = _doc_filter_sql(doc_ids)
    sql += doc_sql
    params.extend(doc_params)
    # bm25() is lower-is-better (more negative = stronger match)
    sql += " ORDER BY bm25_score, c.chunk_id LIMIT ?"
    params.append(k)

    rows = conn.execute(sql, params).fetchall()
    return [
        SearchHit(chunk=_row_to_chunk(row), score=-row[-1], bm25_rank=rank)
        for rank, row in enumerate(rows, start=1)
    ]


def dense_search(
    conn: sqlite3.Connection,
    query: str,
    k: int,
    embedder: Embedder,
    doc_ids: Sequence[str] | None = None,
) -> list[SearchHit]:
    """Semantic search: the top ``k`` chunks by cosine similarity to ``query``'s embedding.

    Raises ``IndexMismatchError`` (telling you to re-run ``make ingest``) if the index was built
    with a different model or dim than ``embedder``; this is checked before anything else, so a
    stale index fails loudly even for an empty query. Raises ``ValueError`` if ``k < 1``.
    Returns ``[]`` for an empty/whitespace query or ``doc_ids=[]``; ``doc_ids`` filters in SQL,
    before ranking. Each hit has ``dense_rank`` set (1-based) and ``score`` = cosine similarity
    in [-1, 1], higher is better. Ties are broken by ``chunk_id`` so results are deterministic.
    """
    _check_index_matches(conn, embedder)
    _check_k(k)
    # unlike BM25, stopwords are kept: the model reads them as context
    if not query.strip():
        return []
    if doc_ids is not None and not doc_ids:
        return []

    columns = ", ".join(f"c.{name}" for name in _CHUNK_COLUMNS)
    doc_sql, params = _doc_filter_sql(doc_ids)
    # ORDER BY chunk_id here + a stable sort below = ties broken by chunk_id
    sql = f"""
        SELECT {columns}, e.vector
        FROM chunk_embeddings AS e
        JOIN chunks AS c ON c.chunk_id = e.chunk_id
        WHERE 1 = 1{doc_sql}
        ORDER BY c.chunk_id
    """
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return []

    # checked per row: one bad BLOB would otherwise surface as an opaque np.stack shape error
    expected_bytes = 4 * embedder.dim  # float32
    for row in rows:
        if len(row[-1]) != expected_bytes:
            raise IndexMismatchError(
                f"stored vector for {row[0]} is {len(row[-1])} bytes, expected {expected_bytes} "
                f"(dim {embedder.dim} float32); the index is corrupt, re-run `make ingest`"
            )
    # same dtype/byte order as ingest.write_embeddings
    matrix = np.stack([np.frombuffer(row[-1], dtype="<f4") for row in rows])

    # both sides are L2-normalized, so the dot product is the cosine similarity
    scores = matrix @ embedder.embed_query(query)
    top = np.argsort(-scores, kind="stable")[:k]
    return [
        SearchHit(chunk=_row_to_chunk(rows[i]), score=float(scores[i]), dense_rank=rank)
        for rank, i in enumerate(top, start=1)
    ]
