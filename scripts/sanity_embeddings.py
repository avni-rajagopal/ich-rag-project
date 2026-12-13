"""Print a human-readable summary of the chunk embeddings, to eyeball dense-retrieval quality.

Not a test: nothing here passes or fails. Run after ``python -m groundwork.ingest``:

    uv run python scripts/sanity_embeddings.py             # stored vectors, random chunks with seed 0
    uv run python scripts/sanity_embeddings.py 7           # a different random sample
    uv run python scripts/sanity_embeddings.py --reembed   # re-embed every chunk instead

By default this checks the vectors stored in the index (the ones search will use), and stops if
they were built with a different model than the one configured, since queries embedded by one
model can't be compared with passages embedded by another. ``--reembed`` ignores the stored
vectors and embeds every chunk again with the configured model (~1 min), so a different model
(e.g. ``GROUNDWORK_EMBEDDING_MODEL=...``) can be tried without re-ingesting.
"""

import argparse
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


def load_meta(conn: sqlite3.Connection) -> dict[str, str]:
    """The index's build settings; empty for an index built before ingest stored embeddings."""
    try:
        return dict(conn.execute("SELECT key, value FROM index_meta"))
    except sqlite3.OperationalError:
        return {}


parser = argparse.ArgumentParser(description="Eyeball the chunk embeddings.")
parser.add_argument("seed", nargs="?", type=int, default=0, help="random seed for section 5")
parser.add_argument(
    "--reembed",
    action="store_true",
    help="ignore the stored vectors and embed every chunk with the configured model (~1 min)",
)
args = parser.parse_args()

settings = Settings()
conn = sqlite3.connect(settings.db_path)
rows = conn.execute("SELECT chunk_id, doc_id, text FROM chunks ORDER BY chunk_id").fetchall()
ids = [r[0] for r in rows]
docs = np.array([r[1] for r in rows])
texts = {r[0]: r[2] for r in rows}
meta = load_meta(conn)

# 1. model and index: does the index match the configured model, and does every chunk have a vector?
print("== 1. Model and index")
started = time.perf_counter()
embedder = FastEmbedder.from_settings(settings)  # embeds the queries in sections 6-7 either way
print(
    f"configured  model {embedder.model_name}  dim {embedder.dim}  "
    f"(loaded in {time.perf_counter() - started:.1f}s)"
)
if meta:
    print(
        f"index built model {meta.get('embedding_model')}  dim {meta.get('dim')}  "
        f"chunk_size {meta.get('chunk_size')}  chunk_overlap {meta.get('chunk_overlap')}"
    )
else:
    print("index built (no index_meta: built before ingest stored embeddings)")
for key in ("chunk_size", "chunk_overlap"):
    if key in meta and meta[key] != str(getattr(settings, key)):
        print(f"note: settings say {key}={getattr(settings, key)}; the chunks below are the index's")

if args.reembed:
    started = time.perf_counter()
    vectors = embedder.embed_documents([texts[i] for i in ids])
    print(
        f"re-embedded {len(vectors)}/{len(ids)} chunks in {time.perf_counter() - started:.1f}s "
        "(stored vectors ignored)"
    )
else:
    if meta.get("embedding_model") != embedder.model_name or meta.get("dim") != str(embedder.dim):
        sys.exit(
            "stored vectors were not built with the configured model: "
            "re-run `make ingest`, or pass --reembed to embed with the configured model"
        )
    stored = dict(conn.execute("SELECT chunk_id, vector FROM chunk_embeddings"))
    print(f"stored vectors for {sum(i in stored for i in ids)}/{len(ids)} chunks")
    missing = [i for i in ids if i not in stored]
    if missing:
        sys.exit(f"{len(missing)} chunks have no stored vector (e.g. {missing[0]}): re-run `make ingest`")
    vectors = np.stack([np.frombuffer(stored[i], dtype="<f4") for i in ids])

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
random.seed(args.seed)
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
