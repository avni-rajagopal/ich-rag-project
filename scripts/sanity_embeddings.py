"""Print a human-readable summary of the chunk embeddings, to eyeball dense-retrieval quality.

Not a test: nothing here passes or fails. Run after ``python -m groundwork.ingest``:

    uv run python scripts/sanity_embeddings.py        # random chunks with seed 0
    uv run python scripts/sanity_embeddings.py 7      # a different random sample

Ingest does not store vectors yet, so every chunk is embedded here with the configured model
(a few seconds on CPU). Once vectors live in the index, read them from there instead and also
check the stored model name and dim against the settings.
"""

import random
import sqlite3
import sys
import time

import numpy as np

from groundwork.config import Settings
from groundwork.embed import FastEmbedder

# a mix of exact terminology (where BM25 should win) and paraphrases (where dense should win)
QUERIES = [
    "accelerated storage condition",
    "photostability",
    "design space",
    "risk assessment",
    "40°C ± 2°C / 75% RH",
    "how hot and humid should accelerated stability testing be",
    "who in the company is accountable for the quality system",
    "what to do when a product fails its shelf life specification",
]
PREFIX_QUERIES = QUERIES[5:7]  # paraphrases are where the query instruction should matter most
NEAR_DUP = 0.98  # cosine above which two chunks are near-identical text
TOP = 5


def snippet(text: str, width: int = 70) -> str:
    """First ``width`` characters of ``text`` on one line."""
    flat = " ".join(text.split())
    return flat[:width] + ("…" if len(flat) > width else "")


def bm25_top(conn: sqlite3.Connection, query: str, k: int) -> list[str]:
    """Top-k chunk_ids from FTS5, with each term quoted so symbols like ± or ( can't break MATCH.

    A stand-in until retrieve.py owns query sanitization.
    """
    terms = ['"' + t.replace('"', '""') + '"' for t in query.split()]
    if not terms:
        return []
    rows = conn.execute(
        "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
        (" OR ".join(terms), k),
    )
    return [chunk_id for (chunk_id,) in rows]


settings = Settings()
conn = sqlite3.connect(settings.db_path)
rows = conn.execute("SELECT chunk_id, doc_id, text FROM chunks ORDER BY chunk_id").fetchall()
ids = [r[0] for r in rows]
docs = np.array([r[1] for r in rows])
texts = {r[0]: r[2] for r in rows}

# 1. model and embedding run: is it the configured model, and did every chunk get a vector?
print("== 1. Model")
started = time.perf_counter()
embedder = FastEmbedder(
    settings.embedding_model,
    query_prefix=settings.embedding_query_prefix,
    batch_size=settings.embed_batch_size,
    cache_dir=settings.embedding_cache_dir,
)
vectors = embedder.embed_documents([texts[i] for i in ids])
elapsed = time.perf_counter() - started
print(f"model {embedder.model_name}  dim {embedder.dim}")
print(f"embedded {len(vectors)}/{len(ids)} chunks in {elapsed:.1f}s (includes model load)")

# 2. vector health: every vector should be unit length, none empty or NaN
print("\n== 2. Vector health")
norms = np.linalg.norm(vectors, axis=1)
print(f"norm min/max {norms.min():.4f}/{norms.max():.4f}  (expect 1.0000)")
print(f"zero vectors {int((norms == 0).sum())}  NaN vectors {int(np.isnan(vectors).any(axis=1).sum())}")

# 3. similarity baseline: raw cosine scores are not absolute, so know what "unrelated" looks like
print("\n== 3. Chunk-to-chunk cosine similarity (all pairs)")
sims = vectors @ vectors.T
upper = np.triu_indices(len(ids), k=1)
pair_sims = sims[upper]
same_doc = docs[upper[0]] == docs[upper[1]]
pcts = np.percentile(pair_sims, [0, 5, 50, 95, 100])
print("all pairs        min {:.3f}  p5 {:.3f}  median {:.3f}  p95 {:.3f}  max {:.3f}".format(*pcts))
print(f"same document    median {np.median(pair_sims[same_doc]):.3f}")
print(f"different docs   median {np.median(pair_sims[~same_doc]):.3f}")

# 4. near-duplicates: repeated headers/footers, tables of contents, overlapping chunks
print(f"\n== 4. Near-duplicate chunk pairs (cosine >= {NEAR_DUP})")
dup = np.flatnonzero(pair_sims >= NEAR_DUP)
print(f"{len(dup)} pairs")
for p in dup[np.argsort(-pair_sims[dup])][:10]:
    a, b = ids[upper[0][p]], ids[upper[1][p]]
    print(f"  {pair_sims[p]:.3f}  {a:20} {b:20} {snippet(texts[a], 40)!r}")

# 5. nearest neighbours of random chunks: should share a document or at least a topic
print("\n== 5. Nearest neighbours of random chunks (pass a seed to see different ones)")
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
for i in random.sample(range(len(ids)), 3):
    print(f"\n--- {ids[i]}: {snippet(texts[ids[i]])!r}")
    for j in np.argsort(-sims[i])[1:4]:
        print(f"  {sims[i, j]:.3f}  {ids[j]:20} {snippet(texts[ids[j]], 50)!r}")

# 6. dense vs BM25 side by side: where do they agree, and what does each find alone?
print(f"\n== 6. Dense vs BM25 (top {TOP}); * = also in the other list")
for q in QUERIES:
    scores = vectors @ embedder.embed_query(q)
    dense = [ids[j] for j in np.argsort(-scores)[:TOP]]
    bm25 = bm25_top(conn, q, TOP)
    print(f"\n{q!r}  overlap {len(set(dense) & set(bm25))}/{TOP}")
    for rank in range(TOP):
        d = dense[rank]
        left = f"{scores[ids.index(d)]:.3f} {d}{'*' if d in bm25 else ' '}"
        right = bm25[rank] + ("*" if bm25[rank] in dense else "") if rank < len(bm25) else "-"
        print(f"  {rank + 1}. dense {left:28} bm25 {right}")
    print(f"     dense #1: {snippet(texts[dense[0]])!r}")

# 7. query instruction prefix: does adding BGE's search instruction change or improve the ranking?
print(f"\n== 7. Query prefix on vs off (top {TOP})")
no_prefix = FastEmbedder(settings.embedding_model, cache_dir=settings.embedding_cache_dir)
for q in PREFIX_QUERIES:
    print(f"\n{q!r}")
    for label, emb in (("prefix   ", embedder), ("no prefix", no_prefix)):
        scores = vectors @ emb.embed_query(q)
        top = np.argsort(-scores)[:TOP]
        print(f"  {label} " + "  ".join(f"{ids[j]} ({scores[j]:.3f})" for j in top))
