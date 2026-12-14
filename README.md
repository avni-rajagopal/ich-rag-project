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

### Retrieval

`retrieve.py` searches the index built by `make ingest`. There are two retrievers: BM25 keyword search over the FTS5 table, and dense (embedding) search. Both return `SearchHit`s, which record the chunk, a score (higher = better), and the rank each retriever gave it.

**BM25 (`bm25_search`)**

`build_fts_query` turns user text into a safe query rather than directly passing user text.

1. Normalizes to match normalization of page text (`normalize_block`: NFKC, soft hyphens, whitespace), lowercases.
2. Splits into letter/digit terms, the same way the way FTS5's default `unicode61` tokenizer splits text (ex `Q1A(R2)` --> `q1a`, `r2`, `40°C ± 2°C / 75% RH` --> `40`, `c`, `2`, `75`, `rh`).
3. Repeated terms/stopwords listed in `retrieve.py` are dropped.
4. Quote and join terms with `OR` (ex `"q1a" OR "r2"`).

After this, if there are no terms, it returns no hits automatically. Hits are ordered by FTS5's `bm25()`, with ties broken by `chunk_id`, so results are deterministic. `bm25()` is lower-is-better, so `SearchHit.score` is its negation. An optional `doc_ids` filter runs in the SQL query, before the result limit, so filtering never returns fewer hits than requested when more matches exist. An empty `doc_ids` list returns no hits (rather than all documents).

### Tests

`make test` to run. Most use the demo corpus (real ICH PDFs). Tests skip if missing PDFs and name the missing files.

Some ingest tests, specifically those that build an index, use a fake embedder defined in `conftest.py` for speed.  Other tests use the real embeddings but use them across tests rather than re-embedding for each test. Tests specifically for embedding use the real model, downloaded on first use (thus, the first run needs a network connection).

**Some tests are written for the demo corpus.** The tests below in `tests/test_ingest.py` and `tests/test_retrieve.py` check facts about the five demo PDFs and are expected to fail if `corpus.toml` changes (documents added, removed, renamed, or reordered). With a new corpus, rewrite these tests with checks against the new documents by inspecting with `make sanity` and filling in new values based on the new corpus.

*Hard-coded document list:* to check that the corpus is as expected; doc_ids, headers, counts are the demo's.
- `test_real_manifest_loads`: doc_ids must equal `EXPECTED_DOC_IDS`, in order.
- `test_index_counts_match_return_value`: expects exactly 5 documents.
- `test_documents_table_has_provenance`: doc_ids must equal `EXPECTED_DOC_IDS`; every `source_url` must be on `database.ich.org`.
- `test_no_private_use_characters`: runs once per doc in `EXPECTED_DOC_IDS`.
- `test_line_end_compounds_survive`: runs once per doc in `EXPECTED_DOC_IDS`.
- `test_only_the_running_header_is_repeated`: runs once per doc in `EXPECTED_DOC_IDS`; expects that doc's header from `RUNNING_HEADERS`.

*Specific pages and passages:*
- `test_document_metadata`: Q1A(R2) has 24 pages and its title on page 1.
- `test_blank_page_is_skipped`: Q1A(R2) page 4 is blank.
- `test_image_only_pages_are_skipped`: Q6A pages 25-35 are image-only or near-empty.
- `test_table_row_extracts_as_one_paragraph`: a storage-conditions table row on Q1A(R2) page 9.
- `test_symbol_font_plus_minus_is_decoded`: Symbol-font ± on Q1A(R2) page 9.
- `test_footnote_markers_are_dropped`: footnoted sentences on Q8(R2) pages 5 and 13.
- `test_running_header_removed_but_mentions_survive`: Q10's header, its count (18 pages), and a table-of-contents line quoting it.
- `test_chunk_starts_at_sentence_not_mid_sentence`: the text of chunk `ich-q1a-r2:p9:c1`.
- `test_fts_finds_known_passage`: a photostability/Q1B sentence on Q1A(R2) page 8.
- `test_fts_matches_hyphenated_compounds_as_phrase`: needs "long-term" to appear somewhere in the corpus.

*Demo PDFs used as test input:*
- `test_encrypted_pdf_raises`: makes a locked copy of `Q10.pdf`.
- `test_failed_ingest_keeps_previous_index`: copies `Q1A_R2.pdf` into a broken corpus.

*Minimum corpus size* (only fail on a much smaller corpus):
- `test_offset_invariant_holds_for_every_chunk`: expects over 100 chunks.
- `test_consecutive_chunks_overlap_and_advance`: expects over 50 overlapping chunk pairs.

*Retrieval (`tests/test_retrieve.py`):*
- `test_bm25_top_hit_is_from_expected_document`: one phrase per demo guideline (plus `Q1A(R2)`), each expected to rank its own doc_id first.
- `test_bm25_doc_ids_filter`: "quality" must rank no Q1A(R2) chunks in its unfiltered top 5, and Q1A(R2) must have at least 5 chunks containing it.
- `test_bm25_doc_ids_filter_several`: filters to `ich-q9-r1` and `ich-q10`, and expects "quality risk" to match in them.
- `test_bm25_hits_are_ranked`: expects at least 10 chunks matching "stability testing of new drug substances".
- `test_bm25_hits_satisfy_offset_invariant`: expects at least one chunk matching "specification acceptance criteria impurities".

All other tests (including all in `test_embed.py`) use fake inputs or check properties that hold for any corpus.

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

### BM25 queries: quoted terms, joining with `OR`, other decisions on cleaning

FTS5 reads `MATCH` input as a query language, not plain text. `(`, `)`, `"`, `*`, `^`, `:`, `+`, `-` and the bare words `AND`, `OR`, `NOT`, `NEAR` are all operators. Passing ICH queries with these characters (which are common ex `Q1A(R2)`, `40°C ± 2°C`, `re-test`) either raises `fts5: syntax error` or changes the meaning silently (e.g. `text:foo` becomes a column filter). Quoting every term makes FTS5 read it as a literal.

FTS5 defaults to joining terms with `AND`, so a chunk would need to contain every word in a query, which is extremely unlikely and would usually result in returning nothing. Joining with `OR` searches for any one term, but chunks with multiple terms or rarer terms will still rank higher.

 `MATCH ''` is a syntax error, so empty queries are caught before being sent. 
 
 Further, stopwords (via a manually created list) are used to drop common words, since FTS5 has no stopword list. This way, queries with common words (ex "the") will not return every chunk.

### Other Tradeoffs / Limitations:

- **Word order is lost.** `Q1A(R2)` becomes two independent terms, so any chunk mentioning `R2` also matches. Searching the terms as one phrase would be more precise but would miss more. The retrieval eval decides whether this matters.
- **Can't exclude or explicitly include words**: `stability NOT storage` and `stability NOT storage` would get treated the same; to avoid syntax errors on FTS5 syntax, AND or NOT in queries are dropped. so one cannot exclude a term with "not" or include a term with "and"; chunks will stil be returned that include the term after not or don't include the term after and.
- **Short terms add noise.** One- and two-character terms (`c`, `2`, `re`) match many chunks. BM25 gives common terms little weight, so ranking mostly copes; a minimum term length is an easy fix if the eval shows noise.
- **No stemming.** The default tokenizer doesn't stem, so `tests` doesn't match `test`. Switching to `tokenize='porter unicode61'` is a one-line schema change plus a re-ingest.
- **English-only stopword list.** Fine for this corpus; a non-English corpus would need its own list.
