"""Print a human-readable summary of the built index, to eyeball extraction quality.

Not a test: nothing here passes or fails. Run after ``python -m groundwork.ingest``:

    uv run python scripts/sanity_check.py        # random chunks with seed 0
    uv run python scripts/sanity_check.py 7      # a different random sample
"""

import random
import re
import sqlite3
import sys
from collections import Counter

from groundwork.config import Settings

ODD_CHARS = re.compile(r"[-�]")  # private-use glyphs (symbol-font bullets), U+FFFD
QUERIES = ["accelerated storage condition", "photostability", "design space", "risk assessment"]

conn = sqlite3.connect(Settings().db_path)

# 1. per-document page/chunk counts and chunk lengths: empty docs, many skipped pages, tiny chunks
print("== 1. Counts per document")
rows = conn.execute("""
    SELECT d.doc_id, d.num_pages,
           (SELECT count(*) FROM pages p WHERE p.doc_id = d.doc_id),
           count(c.chunk_id), min(length(c.text)), avg(length(c.text)), max(length(c.text))
    FROM documents d LEFT JOIN chunks c ON c.doc_id = d.doc_id
    GROUP BY d.doc_id
""")
for doc_id, total, kept, n, lo, avg, hi in rows:
    print(f"{doc_id:12} pages kept {kept}/{total}  chunks {n:4}  chars min/avg/max {lo}/{avg:.0f}/{hi}")

# 2. paragraphs repeated across many pages: running headers/footers polluting chunks
print("\n== 2. Paragraphs repeated on 3+ pages (likely headers/footers)")
for (doc_id,) in conn.execute("SELECT doc_id FROM documents"):
    texts = [t for (t,) in conn.execute("SELECT text FROM pages WHERE doc_id = ?", (doc_id,))]
    counts = Counter(para for t in texts for para in set(t.split("\n\n")))
    for para, n in counts.most_common(3):
        if n >= 3:
            print(f"{doc_id:12} on {n:2} pages: {para[:70]!r}")

# 3. stray glyphs (symbol-font bullets, failed decodes) that would leak into citation quotes
print("\n== 3. Odd characters")
odd = Counter()
for chunk_id, text in conn.execute("SELECT chunk_id, text FROM chunks"):
    for ch in ODD_CHARS.findall(text):
        odd[(f"U+{ord(ch):04X}", chunk_id.split(":")[0])] += 1
for (code, doc_id), n in odd.most_common():
    print(f"{code} x{n:3} in {doc_id}")

# 4. full text of random chunks: read for broken sentences, mangled tables, mid-text headers
print("\n== 4. Random chunks (pass a seed to see different ones)")
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
chunks = conn.execute("SELECT chunk_id, text FROM chunks").fetchall()
for chunk_id, text in random.sample(chunks, 5):
    print(f"\n--- {chunk_id} ({len(text)} chars)\n{text}")

# 5. BM25 search for known topics: is the top hit the page you'd expect?
print("\n== 5. Raw FTS5 queries (top 3)")
for q in QUERIES:
    print(f"\n{q!r}")
    hits = conn.execute(
        "SELECT chunk_id, snippet(chunks_fts, 1, '[', ']', '…', 12) FROM chunks_fts "
        "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 3",
        (q,),
    )
    for chunk_id, snip in hits:
        print(f"  {chunk_id:22} {snip}")
