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

Hybrid search runs both and merges their lists with Reciprocal Rank Fusion (RRF). RRF uses
only each chunk's rank in each list, never the raw scores, so BM25 scores (unbounded) and
cosine similarities (-1 to 1) never have to be calibrated onto a common scale.
"""

import argparse
import re
import sqlite3
import sys
from collections.abc import Sequence

import numpy as np

from groundwork.config import Settings
from groundwork.embed import Embedder, FastEmbedder
from groundwork.ingest import normalize_block
from groundwork.models import Chunk, Page, SearchHit, SourceSpan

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


class PassageNotFoundError(LookupError):
    """No stored text for a requested document page.

    Raised for an unknown ``doc_id``, a page number outside the document, or a real page that
    ingest skipped for having too little text. The message says which, so an agent tool can
    pass it back to the model as a readable error instead of crashing the run.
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


def rrf_fuse(
    bm25_hits: Sequence[SearchHit],
    dense_hits: Sequence[SearchHit],
    k: int,
    rrf_k: int,
) -> list[SearchHit]:
    """Merge a BM25 list and a dense list with Reciprocal Rank Fusion; return the top ``k``.

    Each chunk's fused score is ``sum(1 / (rrf_k + rank))`` over the lists it appears in, using
    the 1-based ``bm25_rank`` / ``dense_rank`` already on the hits. A chunk in both lists beats
    one ranked first in a single list: with ``rrf_k=60``, ``1/61 + 1/62 > 1/61``. ``rrf_k`` damps
    the gap between top ranks; larger values make the head of each list count for less.

    The fused score is only meaningful for ordering. Its maximum is ``2 / (rrf_k + 1)`` (rank 1
    in both lists), and it says nothing about absolute relevance, so it is a poor input for an
    abstention threshold; use the dense top-1 cosine for that.

    Returned hits keep both ranks (``None`` = not in that retriever's candidate list, which is
    not the same as "did not match at all") and carry the RRF score in ``score``. Equal scores
    are common (e.g. rank 3 in BM25 only vs rank 3 in dense only give exactly the same float),
    so ties are broken by ``chunk_id`` for deterministic output.

    Raises ``ValueError`` if ``k < 1`` or ``rrf_k < 1``, if a hit lacks the rank for the list it
    is in, or if a list contains the same chunk twice.
    """
    _check_k(k)
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")

    chunks: dict[str, Chunk] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, hits in (("bm25_rank", bm25_hits), ("dense_rank", dense_hits)):
        for hit in hits:
            rank = getattr(hit, name)
            if rank is None:
                raise ValueError(f"hit {hit.chunk.chunk_id} in the {name[:-5]} list has no {name}")
            chunk_id = hit.chunk.chunk_id
            if name in ranks.get(chunk_id, {}):
                raise ValueError(f"chunk {chunk_id} appears twice in the {name[:-5]} list")
            chunks.setdefault(chunk_id, hit.chunk)
            ranks.setdefault(chunk_id, {})[name] = rank

    fused = [
        SearchHit(
            chunk=chunks[chunk_id],
            score=sum(1.0 / (rrf_k + rank) for rank in chunk_ranks.values()),
            **chunk_ranks,
        )
        for chunk_id, chunk_ranks in ranks.items()
    ]
    fused.sort(key=lambda hit: (-hit.score, hit.chunk.chunk_id))
    return fused[:k]


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    k: int,
    embedder: Embedder,
    doc_ids: Sequence[str] | None = None,
    *,
    candidate_k: int,
    rrf_k: int,
) -> list[SearchHit]:
    """Hybrid search: BM25 and dense candidates merged with RRF; the top ``k`` chunks.

    Each retriever returns its top ``candidate_k`` chunks, then ``rrf_fuse`` merges them.
    ``candidate_k`` sets how deep each list goes: a chunk ranked below it in one retriever counts
    as absent from that list. Pass ``candidate_k`` and ``rrf_k`` from ``Settings``.

    ``doc_ids`` is passed down to both retrievers, which filter in SQL before their limit, so
    the filter never starves fusion of candidates; ``doc_ids=[]`` returns ``[]``. Either list may
    be empty: an all-stopword query gets no BM25 hits but still gets dense ones.

    Raises ``ValueError`` if ``k < 1`` or ``k > candidate_k`` (fusion can't return more chunks
    than the deepest list it was given, so this is rejected rather than silently capped), and
    ``IndexMismatchError`` if the index was built with a different embedding model or dim.
    """
    _check_k(k)
    if k > candidate_k:
        raise ValueError(f"k ({k}) must not exceed candidate_k ({candidate_k})")

    # dense first: an index built with another model fails loudly whatever the query
    dense_hits = dense_search(conn, query, candidate_k, embedder, doc_ids)
    bm25_hits = bm25_search(conn, query, candidate_k, doc_ids)
    return rrf_fuse(bm25_hits, dense_hits, k, rrf_k)


# ---------------------------------------------------------------------------
# Passage lookup: stored page text by (doc_id, page) and by span
# ---------------------------------------------------------------------------


def get_page(conn: sqlite3.Connection, doc_id: str, page: int) -> Page:
    """The stored, normalized text of one page: the coordinate space every span indexes into.

    Used to widen a chunk for ``read_passage``, to locate a quote on a page (the retrieval eval's
    gold labels, and ``verify.py`` repairing a citation with wrong offsets), and by ``get_span``.

    Raises ``PassageNotFoundError`` if ``doc_id`` is unknown, ``page`` is outside
    ``1..num_pages``, or the page exists in the PDF but was skipped at ingest (too little text).
    """
    row = conn.execute(
        "SELECT text FROM pages WHERE doc_id = ? AND page = ?", (doc_id, page)
    ).fetchone()
    if row is not None:
        return Page(doc_id=doc_id, page=page, text=row[0])

    # no stored text: look at the document to say why
    doc = conn.execute("SELECT num_pages FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    if doc is None:
        raise PassageNotFoundError(f"unknown doc_id {doc_id!r}")
    num_pages = doc[0]
    if not 1 <= page <= num_pages:
        raise PassageNotFoundError(f"{doc_id} has pages 1-{num_pages}, got page {page}")
    raise PassageNotFoundError(
        f"{doc_id} p.{page} has no indexed text (skipped at ingest: blank, scanned, "
        "or only a header/table of contents)"
    )


def get_span(conn: sqlite3.Connection, span: SourceSpan) -> str:
    """The stored text at ``span``: ``page_text[span.char_start:span.char_end]``.

    Takes any ``SourceSpan``, so a ``Chunk`` or a ``Citation`` can be passed as-is. For those,
    ``get_span(conn, x) == x.text`` / ``x.quote`` is the offset invariant from ``models.py``.

    Raises ``PassageNotFoundError`` as ``get_page`` does, and ``ValueError`` if the span runs
    past the end of the page. That is checked rather than left to slicing, because a Python slice
    silently stops at the end of the string: a citation with bad offsets would come back as a
    shorter string instead of failing.
    """
    page = get_page(conn, span.doc_id, span.page)
    if span.char_end > len(page.text):
        raise ValueError(
            f"span [{span.char_start}, {span.char_end}) runs past the end of "
            f"{span.doc_id} p.{span.page} ({len(page.text)} chars)"
        )
    return page.text[span.char_start : span.char_end]


# ---------------------------------------------------------------------------
# CLI: python -m groundwork.retrieve "query" [--mode bm25|dense|hybrid] [-k 5]
# ---------------------------------------------------------------------------

MODES = ("bm25", "dense", "hybrid")


def _snippet(text: str, width: int) -> str:
    """``text`` on one line, cut to ``width`` characters with an ellipsis if longer."""
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _score_legend(mode: str, settings: Settings) -> str:
    """One line saying what the score column means in ``mode``."""
    if mode == "bm25":
        return "score = -bm25() (higher is better, unbounded)"
    if mode == "dense":
        return "score = cosine similarity (-1 to 1)"
    return (
        f"score = RRF over each retriever's top {settings.candidate_k} "
        f"(rrf_k {settings.rrf_k}, max {2 / (settings.rrf_k + 1):.4f}); "
        "bm25/dense = rank in that list, - = not in it"
    )


def format_hits(hits: Sequence[SearchHit], mode: str, width: int = 160) -> str:
    """Render hits as text: a header line per hit (rank, score, doc/page/chunk), then a snippet.

    In hybrid mode each hit also shows its BM25 and dense ranks, so you can see which
    retriever(s) found it. In single-retriever modes that rank is the hit's own rank, so it's
    not repeated.
    """
    if not hits:
        return "(no hits)"
    lines = []
    for rank, hit in enumerate(hits, start=1):
        c = hit.chunk
        score = f"{hit.score:.4f}" if mode == "hybrid" else f"{hit.score:7.3f}"
        ranks = ""
        if mode == "hybrid":
            b = hit.bm25_rank if hit.bm25_rank is not None else "-"
            d = hit.dense_rank if hit.dense_rank is not None else "-"
            ranks = f"  bm25 {b!s:>2}  dense {d!s:>2}"
        lines.append(f"{rank:>2}. {score}{ranks}  {c.doc_id}  p.{c.page}  c{c.chunk_index}")
        lines.append(f"    {_snippet(c.text, width)}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None, settings: Settings) -> argparse.Namespace:
    def positive_int(value: str) -> int:
        n = int(value)
        if n < 1:
            raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
        return n

    parser = argparse.ArgumentParser(
        prog="python -m groundwork.retrieve",
        description="Search the index built by `python -m groundwork.ingest`.",
    )
    parser.add_argument("query", help="free-text query")
    parser.add_argument(
        "--mode", choices=MODES, default=settings.search_mode,
        help=f"default: search_mode = {settings.search_mode}",
    )
    parser.add_argument(
        "-k", type=positive_int, default=settings.top_k,
        help=f"number of hits (default: top_k = {settings.top_k})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: run one search and print the hits. Returns the process exit code.

    Settings (db path, model, candidate_k, rrf_k) come from ``Settings`` / env, as in ingest.
    Errors the user can fix (no index, stale index, k above candidate_k) print one line to
    stderr and return 1 instead of a traceback.
    """
    settings = Settings()
    args = _parse_args(argv, settings)

    # checked here too (hybrid_search raises it) so it fails before the model loads, with a fix
    if args.mode == "hybrid" and args.k > settings.candidate_k:
        print(
            f"error: -k {args.k} exceeds candidate_k ({settings.candidate_k}); lower -k or set "
            f"GROUNDWORK_CANDIDATE_K={args.k} or more",
            file=sys.stderr,
        )
        return 1
    if not settings.db_path.exists():
        print(f"error: no index at {settings.db_path}; run `make ingest` first", file=sys.stderr)
        return 1
    # read-only: a search must never modify the index
    conn = sqlite3.connect(f"{settings.db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        # bm25 needs no model, so skip the model load (~1 s) for it
        embedder = FastEmbedder.from_settings(settings) if args.mode != "bm25" else None
        if args.mode == "bm25":
            hits = bm25_search(conn, args.query, args.k)
        elif args.mode == "dense":
            hits = dense_search(conn, args.query, args.k, embedder)
        else:
            hits = hybrid_search(
                conn, args.query, args.k, embedder,
                candidate_k=settings.candidate_k, rrf_k=settings.rrf_k,
            )
    except (ValueError, IndexMismatchError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    print(f"{args.mode} search, top {args.k} for {args.query!r}")
    print(_score_legend(args.mode, settings))
    if args.mode == "bm25" and build_fts_query(args.query) is None:
        print("(no search terms left after removing stopwords and punctuation)")
    print()
    print(format_hits(hits, args.mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
