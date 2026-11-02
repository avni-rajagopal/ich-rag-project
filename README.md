## Agentic flow and RAG pipeline project

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv with all dependencies (uv sync)
make corpus    # download the PDFs listed in corpus.toml into data/raw/
make ingest    # build the search index at data/index.db
make test      # run the tests
```

### Corpus

`corpus.toml` is the single source of truth for what gets indexed: one entry per PDF with its
`doc_id` (used in every citation), filename, title, and source URL. PDFs are not committed
(`data/` is gitignored); `make corpus` downloads each `source_url` and saves it under its
`file` name. PDFs in `data/raw/` that are not listed in `corpus.toml` are ignored.

The demo corpus is five public ICH quality guidelines: Q1A(R2), Q6A, Q8(R2), Q9(R1), Q10.

### Ingest

`make ingest` extracts and normalizes each page's text, splits pages into overlapping chunks,
and writes documents, pages, chunks, and an FTS5 (BM25) index to `data/index.db`. Every run is
a full rebuild into a temporary file that replaces the old index only on success, so a failed
run leaves the previous index intact. Pages with almost no text (blank or image-only) are
skipped and logged.

### Tests

`make test` runs the suite. Most tests run against the real ICH PDFs; if they have not been
downloaded, those tests are skipped with a message naming the missing files.
