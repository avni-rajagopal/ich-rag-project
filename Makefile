.PHONY: install corpus ingest test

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
