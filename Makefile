.PHONY: install corpus ingest test sanity

# create .venv with every dependency pinned in uv.lock
install:
	uv sync

# download each PDF listed in corpus.toml into data/raw/ (skips files already there)
corpus:
	uv run python scripts/download_corpus.py

# rebuild data/index.db from the PDFs (full rebuild every run)
ingest:
	uv run python -m groundwork.ingest

# run the test suite (tests that need the PDFs are skipped if they are missing)
test:
	uv run pytest

# eyeball the built index: extraction quality, the stored embeddings, then BM25 and dense search
# pass seed=N to sample different random chunks, e.g. make sanity seed=7
# pass reembed=1 to re-embed every chunk with the configured model instead (~1 min)
sanity:
	uv run python scripts/sanity_check.py $(seed)
	uv run python scripts/sanity_embeddings.py $(seed) $(if $(reembed),--reembed)
	uv run python scripts/sanity_retrieve.py
