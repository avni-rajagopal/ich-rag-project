.PHONY: install corpus ingest test sanity sanity-ingest sanity-embed sanity-retrieve search eval-retrieval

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
# run one part alone with make sanity-ingest, make sanity-embed or make sanity-retrieve
# pass seed=N to sample different random chunks, e.g. make sanity seed=7
# pass reembed=1 to re-embed every chunk with the configured model instead (~1 min)
sanity: sanity-ingest sanity-embed sanity-retrieve

sanity-ingest:
	uv run python scripts/sanity_check.py $(seed)

sanity-embed:
	uv run python scripts/sanity_embeddings.py $(seed) $(if $(reembed),--reembed)

sanity-retrieve:
	uv run python scripts/sanity_retrieve.py

# search the index from the command line, e.g. make search q="accelerated storage condition"
# optional: mode=bm25|dense|hybrid, k=N (defaults: search_mode and top_k from config.py)
search:
	@test -n "$(q)" || { echo 'usage: make search q="query" [mode=bm25|dense|hybrid] [k=N]'; exit 1; }
	uv run python -m groundwork.retrieve "$(q)" $(if $(mode),--mode $(mode)) $(if $(k),-k $(k))

# retrieval eval: recall@1/5/10 and MRR per retriever over evals/retrieval.jsonl
eval-retrieval:
	uv run python evals/run_retrieval.py
