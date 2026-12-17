# ICH Agentic flow and RAG pipeline project

## Introduction

This project is an agent loop designed to answer queries about a corpus of ICH guidelines, the international standards for drug quality and stability testing, citing its sources for responses by pointing directly back to the corpus.


## Current progress

Currently, the project has been built up to the retrieval layer. This retrieval capability will be used by the agent eventually to answer questions using citations.

To try the current pipeline, run a search from the command line: see [Retrieval](#retrieval).

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv with all dependencies (uv sync)
make corpus    # download the PDFs listed in corpus.toml into data/raw/
make ingest    # build the search index at data/index.db
make test      # run the tests
make sanity    # sanity-check the index, embeddings and retrieval
make search q="query" [mode=bm25|dense|hybrid] [k=N]   # search the index from the command line
make eval-retrieval   # recall@k and MRR for bm25 / dense / hybrid over evals/retrieval.jsonl
```

### Corpus

`corpus.toml` is the source of truth to index from. One entry per PDF with its `doc_id` (used in every citation), filename, title, and source URL. 

PDFs are not committed (`data/` is gitignored); `make corpus` downloads each PDF from `source_url` in `corpus.toml` and saves it under its `file` name. PDFs in `data/raw/` that are not listed in `corpus.toml` are ignored.

The demo corpus is five public ICH quality guidelines: Q1A(R2), Q6A, Q8(R2), Q9(R1), Q10.

### Ingest

`make ingest` extracts and normalizes each page's text, splits pages into overlapping chunks, and writes documents, pages, chunks, an FTS5 (BM25) index, and embeddings using `embed.py` to `data/index.db`. Ingestion uses the real embedding model (~220 MB), which is downloaded on first run, so the first run needs a network connection. Runs take ~2 minutes on CPU for the demo corpus.

Before chunking, ingest cleans the text: it removes running headers, table of contents entries and near-empty pages, decodes Symbol-font characters to Unicode, and drops footnote markers. Details: [ENGINEERING.md](ENGINEERING.md#ingest).

### Retrieval

`retrieve.py` searches the index built by `make ingest`, with three retrievers. All return `SearchHit`s, which record the chunk, a score (higher = better), and the rank each retriever gave it.

- **Dense (`dense_search`), the default:** embeds the query with the configured `Embedder` and scores every stored chunk vector by cosine similarity. Stopwords are kept, since the model reads them as context. Any non-empty query returns `k` hits, even nonsense, because every chunk has *some* cosine similarity. [Why it's the default](#dense-retrieval-over-hybrid-retrieval).
- **BM25 (`bm25_search`):** keyword search over the FTS5 table; `build_fts_query` first turns user text into a safe FTS5 query.
- **Hybrid (`hybrid_search`, `rrf_fuse`):** runs both retrievers and merges their rankings with Reciprocal Rank Fusion (RRF).

Step-by-step internals of each retriever, the CLI output format, and the passage lookup API: [ENGINEERING.md](ENGINEERING.md#retrieval-methods).

**Search from the command line**

```bash
uv run python -m groundwork.retrieve "query" --mode mode -k k
```

Examples:
```bash
uv run python -m groundwork.retrieve "accelerated storage condition" # dense, top_k hits
uv run python -m groundwork.retrieve "accelerated storage condition" --mode hybrid -k 3   # bm25 | dense | hybrid
```

Example output:
```
hybrid search, top 3 for 'accelerated storage condition'
score = RRF over each retriever's top 20 (rrf_k 60, max 0.0328); bm25/dense = rank in that list, - = not in it

 1. 0.0323  bm25  2  dense  2  ich-q1a-r2  p.10  c1
    Study Storage condition Minimum time period covered by data at submission Long term 5°C ± 3°C 12 months ...
```

### Retrieval eval

The retrieval eval measures how high each retriever (bm25, dense, hybrid) ranks the passage that answers a question. The eval set, `evals/retrieval.jsonl`, stays fixed between runs, so scores are comparable. Each case is a question plus where its answer is; the harness runs the question through each retriever and scores where the answer's chunk lands.

**Eval cases.** One JSON object per line (blank lines are skipped; anything else that isn't a valid case stops the run). Example:

```json
{"id": "kw-01", "kind": "keyword",
 "query": "What is the storage condition in accelerated drug studies in the general case?",
 "gold": [{"doc_id": "ich-q1a-r2", "page": 9,  "quote": "40°C ± 2°C/75% RH ± 5% RH"},
          {"doc_id": "ich-q1a-r2", "page": 14, "quote": "40°C ± 2°C/75% RH ± 5% RH"}],
 "notes": "Same table on p. 9 and p.14; see which gets picked."}
```

**Query kinds.** The 10 cases are 4 *keyword* questions (worded the way the guideline words it), 4 *paraphrase* questions (asked in plain language, as someone who hasn't read the guideline would), and 2 *no-answer* questions (plausible for this corpus, but not answered by it).

**How a case is scored.** A chunk is a *hit* for a gold label if it is on the same doc/page and its span overlaps the quote's span by at least one character.

Eval-case field reference, a worked example of reading the output, reproduction commands, and the bge-small results: [ENGINEERING.md](ENGINEERING.md#retrieval-eval).

**RESULTS (bge-base-en-v1.5)**

```
rank of the first chunk that overlaps a gold quote (1 = the #1 chunk; - = none in the top 10)
  id         kind              bm25      dense     hybrid
  kw-01      keyword        1 (p.9)    1 (p.9)    1 (p.9)
  kw-02      keyword              1          1          1
  kw-03      keyword              1          1          1
  kw-04      keyword              2          1          1
  para-01    paraphrase           -    5 (p.7)   10 (p.7)
  para-02    paraphrase           -   1 (p.23)   4 (p.23)
  para-03    paraphrase           -          -          -
  para-04    paraphrase           -          6          -
  (p.N) = which gold page that chunk is on, for queries with several gold quotes

summary over 8 answerable queries
  mode       R@1    R@5   R@10    MRR
  bm25      0.38   0.50   0.50  0.438
  dense     0.62   0.75   0.88  0.671
  hybrid    0.50   0.62   0.75  0.544
  R@k = share of queries with a chunk in the top k that overlaps any one of its gold quotes
  MRR = average of 1/rank from the table above (- counts as 0)
```

**RESULTING DECISIONS**
- **bge-small → bge-base.** Dense R@10 0.62 → 0.88 and MRR 0.48 → 0.67. Gain is on paraphrase queries. Cost of 768-dim vectors rather than initial 384.
- **top_k = 10 instead of 5.** para-04 saw a hit ranked 6th, which k=5 would lose. Cost: ~2.5k tokens of context per search.
- **Using dense over hybrid.** See [Decisions](#dense-retrieval-over-hybrid-retrieval).
- **Relying on LLM for abstention**. Dense cosine is not clearly lower on no-answer queries: none-01's #1 chunk scores 0.718 ([top-1 score table](ENGINEERING.md#top-1-scores)), above every paraphrase query (0.670–0.690), so no cosine threshold separates answerable from unanswerable. Abstention will rely on the LLM instead.

### Tests

`make test` to run. Most use the demo corpus (real ICH PDFs). Tests skip if missing PDFs and name the missing files.

**Some tests are written for the demo corpus.** Some tests check facts about the five demo PDFs, so they will fail if `corpus.toml` changes; for a new corpus, rewrite them with values found through `make sanity`.

Full list of corpus-specific tests: [ENGINEERING.md](ENGINEERING.md#tests).

### Sanity Check

`make sanity` prints a readable sanity check on the index, the embeddings and retrieval. To run just one part, use `make sanity-ingest` (index), `make sanity-embed` (embeddings) or `make sanity-retrieve` (retrieval); `seed=N` and `reembed=1` work with these too where they apply.

What each sanity script prints: [ENGINEERING.md](ENGINEERING.md#sanity-check).

## Decisions

### Table of contents removal: links first, dot leaders as fallback

Table of contents entries repeat section titles word-for-word, so they ranked at the top of BM25 for any query naming a section while never being citable evidence. `find_toc_paragraphs` in `ingest.py` drops a paragraph if it is mostly covered by internal PDF links (on a page with at least 3 such paragraphs) or contains a dot leader. Each signal alone misses cases the other catches, so both are used.

Full reasoning: [ENGINEERING.md](ENGINEERING.md#table-of-contents-removal-links-first-dot-leaders-as-fallback).

### Embedding model: local `fastembed`

Embeddings come from `BAAI/bge-base-en-v1.5`, run locally through fastembed: no API key or per-request cost, the same vectors on every run (so eval numbers are comparable), and no PyTorch dependency. The cost is a lower quality ceiling than the best hosted models, plus the first-run download (see [Ingest](#ingest)). Models can be swapped behind the `Embedder` interface, and the index records which model built it, so searching with a different one fails loudly.

Full reasoning: [ENGINEERING.md](ENGINEERING.md#embedding-model-local-fastembed).

### BM25 queries: quoted terms, joining with `OR`, other decisions on cleaning

User text is never passed to FTS5 directly; each step of `build_fts_query` fixes one way raw text breaks. Characters common in ICH queries (`Q1A(R2)`, `40°C ± 2°C`, `re-test`) are FTS5 operators that cause syntax errors or silently change the query, so each term is quoted to be read literally. FTS5's default `AND` would usually return nothing for a full question, so terms are joined with `OR`. Stopwords would match every chunk, so they are dropped.

Full reasoning: [ENGINEERING.md](ENGINEERING.md#bm25-queries-quoted-terms-joining-with-or-other-decisions-on-cleaning).

### Dense retrieval over hybrid retrieval

Hybrid search (BM25 + dense, merged with RRF) was the original plan, but dense beat it on the retrieval evals. BM25 missed every paraphrase query, and RRF still gave its ranking equal weight, so hybrid ranked the answer lower than dense alone (para-01: 10th vs 5th; para-02: 4th vs 1st). Dense is the default, to be re-checked after the agent-loop evals; the alternatives considered (weighted RRF, a reranker) are under [Future Steps](#future-steps--to-dos).

Full reasoning: [ENGINEERING.md](ENGINEERING.md#dense-retrieval-over-hybrid-retrieval).

### Passage lookup: page offsets as the coordinate system

Citations and eval labels point to a position on a page (`doc_id`, `page`, `char_start`, `char_end`) rather than a chunk_id, so they stay valid when chunk size or overlap changes. 

Full reasoning: [ENGINEERING.md](ENGINEERING.md#passage-lookup-page-offsets-as-the-coordinate-system).

### Retrieval eval: quote labels, overlap hits, no answers in queries

Gold labels are short quotes located on their page, not chunk_ids, so one label set scores every chunking configuration. Queries never contain the answer itself, so a retriever can't score a hit just by matching the answer's wording. The scoring rules are under [Retrieval eval](#retrieval-eval).

Full reasoning: [ENGINEERING.md](ENGINEERING.md#retrieval-eval-quote-labels-overlap-hits-no-answers-in-queries).

### Other Tradeoffs / Limitations:

- **Overlapping hits.** Chunks with overlap can take up multiple top-k spots even if they contain overlapping content (neighbors), for the sake of simplicity and fair eval comparison (merged, larger chunks would be more likely to overlap quotes and thus have higher recall).
- **Spans stay on one page.** if a quote crosses a page break, that quote can't be cited or verified because get_span can only read one page
- **Small eval set**. Retrieval evals were only 8 answerable and 2 unanswerable queries, so one case is 12.5 points of recall; only large differences between retrievers were used to make decisions.

## Future Steps / To-Dos

### Retrieval

These were left untried in favor of building the agent loop first. Each one can be judged with `make eval-retrieval`.

- **Query rewriting.** Keyword queries were easy for every retriever (rank 1–2), paraphrase queries were not: para-03 ("fast-paced testing" for the guideline's "accelerated") is found by no retriever, and the other paraphrase misses share the cause: plain-language questions, documents in regulatory terms. The agent will reword its own searches; an eval mode that rewrites each query once before searching would show how much of the gap rewriting alone closes.
- **A reranker.** Score the top 20-30 dense candidates with a cross-encoder (ex `bge-reranker-base`), which reads query and passage together instead of comparing two separate vectors. Aimed at para-01 and para-04, which dense finds but ranks low. Cost: a second model and slower searches.
- **Weighted RRF.** Weighting dense above BM25 in the fusion could keep BM25's exact-term matching without the cost that made hybrid lose ([why it lost](#dense-retrieval-over-hybrid-retrieval)). Worth re-testing on the agent's rewritten queries, where BM25 should do better.
- **Chunk size and overlap sweep.** The eval already supports this, but only the defaults (1000 / 150) have been run.
- **A bigger eval set.** More paraphrase and no-answer cases, ideally some written by someone other than me.
