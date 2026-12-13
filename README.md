# ICH Agentic flow and RAG pipeline project

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv with all dependencies (uv sync)
make corpus    # download the PDFs listed in corpus.toml into data/raw/
make ingest    # build the search index at data/index.db
make test      # run the tests
make sanity    # run sanity check
```

### Corpus

`corpus.toml` is the source of truth to index from. One entry per PDF with its `doc_id` (used in every citation), filename, title, and source URL. 

PDFs are not committed (`data/` is gitignored); `make corpus` downloads each PDF from `source_url` in `corpus.toml` and saves it under its `file` name. PDFs in `data/raw/` that are not listed in `corpus.toml` are ignored.

The demo corpus is five public ICH quality guidelines: Q1A(R2), Q6A, Q8(R2), Q9(R1), Q10.

### Ingest

`make ingest` extracts and normalizes each page's text, splits pages into overlapping chunks, and writes documents, pages, chunks, an FTS5 (BM25) index, and embeddings using `embed.py` to `data/index.db`. Every run rebuilds into a temp file and replaces only if successful. The model, dimension, chunk size, and chunk overlap are saved as metadata. Ingestion uses the real model to create embeddings, so it downloads on first run (needs a network connection). Runs take ~1 minute on CPU for the demo corpus.

Any paragraph repeated word-for-word on at least half of a document's pages, and on at least 3, is removed before paragraphs are chunked; this targets headers. Some repeated passages still make it through to avoid cutting actually relevant text that happens to be repeated (ex ich-q6a:p17 and p20 is the only case in the demo).

Pages with almost no text left (blank or image-only) are then skipped and logged.

Symbol font gets decoded to Unicode in `symbol_font.py` using a table. Footnote markers are removed, and exponents are flattened (10^6 --> 106).

### Tests

`make test` to run. Most use the demo corpus (real ICH PDFs). Tests skip if missing PDFs and name the missing files.

Some ingest tests, specifically those that build an index, use a fake embedder defined in `conftest.py` for speed.  Other tests use the real embeddings but use them across tests rather than re-embedding for each test. Tests specifically for embedding use the real model, downloaded on first use (thus, the first run needs a network connection).

### Sanity Check

`make sanity` prints a readable sanity check on the index and the embeddings:

**Index (`scripts/sanity_check.py`)**
1. For each doc, pages kept vs total pages, num chunks, shortest/average/longest chunk
2. For each document, up to 3 paragraphs that appear on 3 or more pages.
3. Count of unreadable characters (undecoded symbol-font glyphs, U+FFFD) per doc.
4. 5 random chunks the full text; changes with `seed`
5. 4 fixed queries' BM25 top 3 hits, with highlighted snippets.

**Embeddings (`scripts/sanity_embeddings.py`)**
1. Configured model vs the model, vector size, and chunk settings the index was built with (from `index_meta`); number of chunks with a stored vector. Stops if the index was built with a different model.
2. Shortest / longest vector length (1.0 expected), # of zero vectors / vectors containing NaN.
3. Cosine similarity across all chunk pairs: min, 5th percentile, median, 95th percentile, max, AND median for pairs from the same document vs different documents.
4. Number of chunk pairs with cosine ≥ 0.98, 10 most similar pairs with snippets.
5. 3 random chunks and their 3 most similar chunks / scores; changes with `seed`
6. 8 fixed queries with Dense vs BM25 top 5 side by side, indicating overlap, including snippets of top dense hit.
7. Top 5 dense hits for 2 paraphrased queries, with and without BGE's search instruction.

Checks the vectors stored in the index (the ones search uses), so run `make ingest` first after any change to extraction, chunking, or the model. Use `seed=N` to see different random chunks. Use `reembed=1` to ignore  stored vectors and re-embed every chunk (this takes ~1 min) so one can try a different model without rebuilding the index: `GROUNDWORK_EMBEDDING_MODEL=... make sanity reembed=1`.

## Decisions

### Embedding model: local `fastembed`

Chunk embeddings for dense retrieval come from [fastembed](https://github.com/qdrant/fastembed), which runs Qdrant's quantized version of `BAAI/bge-small-en-v1.5` locally. `Embedder` interface allows swapping easily.

This is because:

- **Local and offline.** No API key, no network calls, no per-request cost. Docs stay local.
- **Reproducible.** Same vectors on every run --> comparable eval numbers.
- **Light.** No PyTorch dependency, unlike `sentence-transformers`; ~1 min to embed on a CPU for demo corpus.

Drawbacks:

- **Lower quality ceiling**: best hosted models (e.g. Voyage, OpenAI) perform better. BM25 in the hybrid search covers exact terminology.
- **Limited model list.** Only models fastembed has packaged for ONNX are available.
- **One-time download.** First run is slow; fetches the model (~64 MB) and needs a network connection. Runs from local cache after first run.
- **Fewer reranker choices.** fastembed packages only a few cross-encoder rerankers; a different one may need `sentence-transformers` after all.

To swap in a hosted model, one must write a new `Embedder` and re-run `make ingest`. The index records the model used, planning for it to fail if asked to search with a different model. BGE's search instruction is added to queries but not to passages (not automatically done by fastembed, deliberate.)