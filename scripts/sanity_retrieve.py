"""Print what ``bm25_search``, ``dense_search`` and ``hybrid_search`` return, to eyeball retrieval.

Not a test: nothing here passes or fails. Run after ``python -m groundwork.ingest``:

    uv run python scripts/sanity_retrieve.py

Unlike sanity_embeddings.py, which scores the raw vectors itself, this calls the real search
functions, so it shows exactly what the agent will get back.
"""

import sqlite3
import sys
import time
from types import SimpleNamespace

from groundwork.config import Settings
from groundwork.embed import FastEmbedder
from groundwork.models import SearchHit
from groundwork.retrieve import (
    IndexMismatchError,
    bm25_search,
    build_fts_query,
    dense_search,
    hybrid_search,
)

# exact terminology (BM25 should do well), symbol-heavy text, and paraphrases (dense should)
QUERIES = [
    "accelerated storage condition",
    "photostability",
    "design space",
    "risk assessment",
    "40°C ± 2°C / 75% RH",
    "Q1A(R2)",
    "how hot and humid should accelerated stability testing be",
    "who in the company is accountable for the quality system",
    "what to do when a product fails its shelf life specification",
]
# nothing in the corpus answers these: their top scores show what "no real match" looks like,
# the baseline for an abstention threshold later
NO_ANSWER = [
    "what is the capital of France",
    "how do I bake sourdough bread",
    "xyzzy plugh frobnicate",
]
# FTS5 syntax and empty/stopword input: neither search should raise
EDGE = ['unbalanced "quote', "a AND OR NOT b", "NEAR(x y, 2)", "col:term*", "the of and", "   ", ""]
TOP = 5


def snippet(text: str, width: int = 60) -> str:
    """First ``width`` characters of ``text`` on one line."""
    flat = " ".join(text.split())
    return flat[:width] + ("…" if len(flat) > width else "")


def timed(search, *args, **kwargs) -> tuple[list[SearchHit], float]:
    """Run ``search`` and return its hits and the time it took in milliseconds."""
    started = time.perf_counter()
    hits = search(*args, **kwargs)
    return hits, (time.perf_counter() - started) * 1000


def print_hits(hits: list[SearchHit], rank_attr: str, other_ids: set[str]) -> None:
    """One line per hit: rank, score, chunk_id (``*`` if the other retriever also found it)."""
    if not hits:
        print("    (no hits)")
    for hit in hits:
        mark = "*" if hit.chunk.chunk_id in other_ids else " "
        print(
            f"    {getattr(hit, rank_attr)}. {hit.score:7.3f}  {hit.chunk.chunk_id:22}{mark} "
            f"{snippet(hit.chunk.text)!r}"
        )


def print_fused(hits: list[SearchHit], seen_ids: set[str]) -> None:
    """One line per hybrid hit: rank, RRF score, each retriever's rank (``-`` = not in its
    candidates), chunk_id (``+`` if in neither top-``TOP`` list, i.e. lifted by agreement)."""
    if not hits:
        print("    (no hits)")
    for rank, hit in enumerate(hits, start=1):
        b = hit.bm25_rank if hit.bm25_rank is not None else "-"
        d = hit.dense_rank if hit.dense_rank is not None else "-"
        mark = " " if hit.chunk.chunk_id in seen_ids else "+"
        print(
            f"    {rank}. {hit.score:.4f}  b{b!s:>2} d{d!s:>2}  {hit.chunk.chunk_id:22}{mark} "
            f"{snippet(hit.chunk.text)!r}"
        )


def hybrid(query: str, k: int = TOP, **kwargs) -> list[SearchHit]:
    """``hybrid_search`` with the configured candidate depth and rrf_k."""
    return hybrid_search(
        conn, query, k, embedder,
        candidate_k=settings.candidate_k, rrf_k=settings.rrf_k, **kwargs,
    )


settings = Settings()
if not settings.db_path.exists():
    sys.exit(f"no index at {settings.db_path}: run `make ingest` first")
conn = sqlite3.connect(f"file:{settings.db_path}?mode=ro", uri=True)

# 1. index and model: dense_search refuses to run if they don't match, so stop here if so
print("== 1. Index and model")
started = time.perf_counter()
embedder = FastEmbedder.from_settings(settings)
print(f"configured model {embedder.model_name}  dim {embedder.dim}  "
      f"(loaded in {time.perf_counter() - started:.1f}s)")
n_chunks, n_vectors = conn.execute(
    "SELECT (SELECT count(*) FROM chunks), (SELECT count(*) FROM chunk_embeddings)"
).fetchone()
print(f"chunks {n_chunks}  vectors {n_vectors}  (expect equal: dense search skips chunks with no vector)")
try:
    dense_search(conn, "warm-up", 1, embedder)  # also loads the ONNX session before timing below
except IndexMismatchError as e:
    sys.exit(f"dense search refused: {e}")
print("index matches the configured model")

# 2. side by side: does each find sensible chunks, where do they agree, and what does fusion pick?
print(f"\n== 2. BM25 vs dense vs hybrid (top {TOP}); * = also in the other list")
print("   BM25 score = -bm25() (higher is better, unbounded); dense score = cosine")
print(f"   hybrid score = RRF over each retriever's top {settings.candidate_k} "
      f"(rrf_k {settings.rrf_k}, max {2 / (settings.rrf_k + 1):.4f}); "
      f"b/d = BM25/dense rank, - = not in candidates, + = in neither top-{TOP} list above")
dense_top1: list[float] = []
hybrid_top1: list[float] = []
for q in QUERIES:
    bm25, bm25_ms = timed(bm25_search, conn, q, TOP)
    dense, dense_ms = timed(dense_search, conn, q, TOP, embedder)
    bm25_ids = {h.chunk.chunk_id for h in bm25}
    dense_ids = {h.chunk.chunk_id for h in dense}
    if dense:
        dense_top1.append(dense[0].score)
    print(f"\n{q!r}  overlap {len(bm25_ids & dense_ids)}/{TOP}")
    print(f"  FTS5 query: {build_fts_query(q)}")
    print(f"  bm25 ({bm25_ms:.1f} ms)")
    print_hits(bm25, "bm25_rank", dense_ids)
    print(f"  dense ({dense_ms:.1f} ms, includes embedding the query)")
    print_hits(dense, "dense_rank", bm25_ids)
    fused, hybrid_ms = timed(hybrid, q)
    print(f"  hybrid ({hybrid_ms:.1f} ms, runs both at depth {settings.candidate_k})")
    print_fused(fused, bm25_ids | dense_ids)
    if fused:
        hybrid_top1.append(fused[0].score)

# 3. no-answer queries: dense always returns k hits, so its scores are what tell real from not.
# hybrid #1 is printed to show RRF can't: a junk query fused from both lists still scores high
print("\n== 3. Queries with no answer in the corpus")
if dense_top1:
    print(f"   for comparison, dense #1 score on the section 2 queries: "
          f"min {min(dense_top1):.3f}  max {max(dense_top1):.3f}")
    print(f"   and hybrid #1 RRF score on the section 2 queries: "
          f"min {min(hybrid_top1):.4f}  max {max(hybrid_top1):.4f}")
for q in NO_ANSWER:
    bm25 = bm25_search(conn, q, TOP)
    dense = dense_search(conn, q, TOP, embedder)
    bm25_top = f"{bm25[0].score:.3f} {bm25[0].chunk.chunk_id}" if bm25 else "no hits"
    print(f"\n{q!r}")
    print(f"  bm25  #1 {bm25_top}")
    print(f"  dense #1 {dense[0].score:.3f} {dense[0].chunk.chunk_id}  "
          f"#{TOP} {dense[-1].score:.3f}  {snippet(dense[0].chunk.text)!r}")
    fused = hybrid(q)
    print(f"  hybrid #1 {fused[0].score:.4f} {fused[0].chunk.chunk_id}  "
          f"(b {fused[0].bm25_rank} d {fused[0].dense_rank})")

# 4. doc_ids filter: hits only from the chosen document, and still k of them
print("\n== 4. doc_ids filter")
(doc_id,) = conn.execute("SELECT doc_id FROM documents ORDER BY doc_id LIMIT 1").fetchone()
for name, hits in (
    ("bm25 ", bm25_search(conn, "quality", TOP, doc_ids=[doc_id])),
    ("dense", dense_search(conn, "quality", TOP, embedder, doc_ids=[doc_id])),
    ("hybrid", hybrid("quality", doc_ids=[doc_id])),
):
    docs = sorted({h.chunk.doc_id for h in hits})
    print(f"  {name:6} 'quality' in [{doc_id}]: {len(hits)} hits from {docs}")

# 5. edge cases: no search should raise; BM25 returns [] when no terms survive, and hybrid
# then falls back to the dense hits alone
print("\n== 5. Edge-case queries (hit counts)")
for q in EDGE:
    counts = []
    for name, search in (
        ("bm25", lambda q: bm25_search(conn, q, TOP)),
        ("dense", lambda q: dense_search(conn, q, TOP, embedder)),
        ("hybrid", hybrid),
    ):
        try:
            counts.append(f"{name} {len(search(q))}")
        except Exception as e:  # report and keep going: this script only looks
            counts.append(f"{name} RAISED {type(e).__name__}: {e}")
    print(f"  {q!r:22} FTS5 {build_fts_query(q)!s:32} " + "  ".join(counts))

# 6. model mismatch: a same-dim model with a different name must be refused, not searched,
# by dense search and by hybrid search (which would otherwise fuse meaningless dense ranks)
print("\n== 6. Model-mismatch refusal")
impostor = SimpleNamespace(
    model_name=embedder.model_name + "-other", dim=embedder.dim, embed_query=embedder.embed_query
)
for name, search in (
    ("dense ", lambda: dense_search(conn, "stability", TOP, impostor)),
    ("hybrid", lambda: hybrid_search(
        conn, "stability", TOP, impostor,
        candidate_k=settings.candidate_k, rrf_k=settings.rrf_k,
    )),
):
    try:
        search()
        print(f"  {name} NOT refused: a mismatched model was searched (bug)")
    except IndexMismatchError as e:
        print(f"  {name} refused as expected: {e}")
