# Engineering details

Implementation details and full reasoning behind the summaries in the [README](README.md).

## Ingest

`make ingest` extracts and normalizes each page's text, splits pages into overlapping chunks, and writes documents, pages, chunks, an FTS5 (BM25) index, and embeddings using `embed.py` to `data/index.db`. Every run rebuilds into a temp file and replaces only if successful. The model, dimension, chunk size, and chunk overlap are saved as metadata. Ingestion uses the real model to create embeddings, so it downloads on first run (needs a network connection). Runs take ~2 minutes on CPU for the demo corpus, almost all of it embedding.

Any paragraph repeated word-for-word on at least half of a document's pages, and on at least 3, is removed before paragraphs are chunked; this targets headers. Some repeated passages still make it through to avoid cutting actually relevant text that happens to be repeated (ex ich-q6a:p17 and p20 is the only case in the demo).

Table of contents entries are removed next. A paragraph counts as a TOC entry if it's mostly internal PDF links (the clickable entries that jump to a section), on a page with at least 3 such paragraphs (the whole page is TOC), or if it contains a dot leader (`2.4 Design Space ........ 12`). A paragraph that is exactly "Table of Contents" or "Contents" is dropped too. Removing them took the demo index from 465 to 438 chunks. Removals are logged with the page and the number of paragraphs removed. See [Table of contents removal](#table-of-contents-removal-links-first-dot-leaders-as-fallback) for why.

Pages with almost no text left (blank, image-only, or a TOC continuation page with only its page number left) are then skipped and logged.

Symbol font gets decoded to Unicode in `symbol_font.py` using a table. Footnote markers are removed, and exponents are flattened (10^6 --> 106).

## Retrieval Methods

**Dense (`dense_search`) Details**

1. Checks the index first: if `index_meta` records a different `embedding_model` or `dim` than the configured embedder, or has no record at all, it raises `IndexMismatchError` telling you to re-run `make ingest`. This happens before anything else, so a stale index always fails loudly.
2. Loads the chunk vectors (filtered by `doc_ids` in SQL, as in BM25), checks each one is `dim` float32 values (a wrong-length vector means a corrupt index), and stacks them into a matrix.
3. Both sides are L2-normalized at embed time, so one matrix-vector product gives the cosine similarities. The query gets BGE's search instruction; passages don't (see [Embedding model](#embedding-model-local-fastembed)).
4. Sorts best first, ties broken by `chunk_id`. `SearchHit.score` is the cosine similarity (-1 to 1).

The search is brute force: every vector is scored on every query. 438 chunks × 768 dims means under a millisecond of numpy in addition to reading the SQLite vectors. At ~100k+ chunks, an approximate nearest-neighbor index (e.g. `sqlite-vec`, FAISS, pgvector's HNSW) could become worth the extra dependency and recall loss for the sake of latency.

**BM25 (`bm25_search`) Details**

`build_fts_query` turns user text into a safe FTS5 query (why each step is needed: [Decisions](#bm25-queries-quoted-terms-joining-with-or-other-decisions-on-cleaning)):

1. Normalizes to match normalization of page text (`normalize_block`: NFKC, soft hyphens, whitespace), lowercases.
2. Splits into letter/digit terms, the same way FTS5's default `unicode61` tokenizer splits text (ex `Q1A(R2)` --> `q1a`, `r2`, `40°C ± 2°C / 75% RH` --> `40`, `c`, `2`, `75`, `rh`).
3. Repeated terms/stopwords listed in `retrieve.py` are dropped.
4. Quote and join terms with `OR` (ex `"q1a" OR "r2"`).

After this, if there are no terms, it returns no hits automatically. Hits are ordered by FTS5's `bm25()`, with ties broken by `chunk_id`, so results are deterministic. `bm25()` is lower-is-better, so `SearchHit.score` is its negation. An optional `doc_ids` filter runs in the SQL query, before the result limit, so filtering never returns fewer hits than requested when more matches exist. An empty `doc_ids` list returns no hits (rather than all documents).

BM25 limitations:

- **Word order is lost.** Terms are matched independently, so a search for `Q1A(R2)` also matches any chunk that mentions `R2` alone. Searching the terms as one phrase would be more precise but would miss more. The retrieval evals did not seem to show this as an issue, given that keyword queries were consistently handled well.
- **Can't exclude or explicitly include words**: `stability NOT storage` and `stability AND storage` would get treated the same; to avoid syntax errors on FTS5 syntax, AND or NOT in queries are dropped. So one cannot exclude a term with "not" or include a term with "and"; chunks will still be returned that include the term after not or don't include the term after and.
- **Short terms add noise.** One- and two-character terms (`c`, `2`, `re`) match many chunks. BM25 gives common terms little weight, so ranking mostly copes; a minimum term length is an easy fix if the eval shows noise.
- **No stemming.** The default tokenizer doesn't stem, so `tests` doesn't match `test`. Switching to `tokenize='porter unicode61'` is a one-line schema change plus a re-ingest.
- **English-only stopword list.** Fine for this corpus; a non-English corpus would need its own list.

**Hybrid (`hybrid_search`, `rrf_fuse`) Details**

The fused score is only for ordering and not meaningful otherwise. Its maximum is `2 / (rrf_k + 1)` ≈ 0.0328. The fused score only depends on rank, so off-topic queries would score as high as perfectly matched queries. Thus, it is not used for abstention. 

1. BM25 and dense return their top `candidate_k` (20) chunks, with the same `doc_ids` filter passed to both (each filters in SQL before its limit, so filtering doesn't starve fusion of candidates).
2. `rrf_fuse` gives each chunk `score = Σ 1 / (rrf_k + rank)` over the lists it appears in, with `rrf_k` = 60 (based on the original RRF paper). A chunk in both lists beats a chunk ranked first in only one: `1/61 + 1/62 > 1/61`.
3. Sorts by fused score, ties broken by `chunk_id`, and returns the top `k`. Ties are common, since rank 3 in BM25 alone and rank 3 in dense alone give exactly the same score.

Each hit keeps both `bm25_rank` and `dense_rank`, so you can see which retriever found it. `None` means "not in that retriever's top `candidate_k`". `k` can't exceed `candidate_k` (fusion can't make new candidates). If one list is empty (ex an all-stopword query gives no BM25 hits), the result is just the other list in its own order.

**Passage lookup (`get_page`, `get_span`)**

- `get_page(conn, doc_id, page)`: returns a `Page` containing the stored and normalized text of the page.
- `get_span(conn, span)`: takes in either a `Chunk` or a `Citation` (any `SourceSpan`) and returns `page_text[char_start:char_end]` for that `SourceSpan`

Used by:
- Retrieval eval (`evals/run_retrieval.py`): locating each gold quote on its page
- In the future, `read_passage` agent tool to read around a chunk
- In the future, `verify.py` to check a citation's quote against the stored text

Errors:
- An unknown doc_id or a page not in the document (either outside the page range, or skipped at ingest) will show a `PassageNotFoundError` with a message indicating the problem. 
- A span that runs past the end of the page's text will show a `ValueError`.

## Retrieval eval

**Eval case fields.**

- `id`: unique, stable label, named by kind (`kw-01`, `para-01`, `none-01`). Never renamed or reused, so results from different runs refer to the same case.
- `kind`: `keyword`, `paraphrase` or `no_answer`. Only used to group the output; not checked against that list, so a typo becomes its own group.
- `query`: the question, worded as a user would ask it. Must not contain the answer (see [Decisions](#retrieval-eval-quote-labels-overlap-hits-no-answers-in-queries)).
- `gold`: where the answer is. `[]` means no answer exists in the corpus. More than one entry means the answer appears in more than one place (ex kw-01: the same storage-conditions table is on the drug substance page and the drug product page).
  - `doc_id`: a key in `corpus.toml` where the gold quote is.
  - `page`: 1-based PDF page as a PDF viewer numbers it (not the printed PDF page) where the gold quote is.
  - `quote`: a short, exact piece of the stored page text that contains the answer itself, not just its section heading. Should be included as it would be normalized. Note: the harness runs `normalize_block` on the quote too, but matching is case-sensitive.
- `notes`: any specifics about the eval ex why the label is right, other pages with the answer.

**Query kinds.** The set is 10 cases: 4 keyword, 4 paraphrase, 2 no-answer, spread across the five guidelines and across kinds of facts (numbers, definitions, process).

- *Keyword*: asks the question in the document's own vocabulary (section headings, table row labels), ex kw-01 above shares "storage condition", "accelerated" and "General case" with both gold pages. BM25 should do well.
- *Paraphrase*: asks the question as someone who hasn't read the page, describing what the thing does instead of using its name, ex "How hot and humid should the test chamber be for a short, sped-up shelf-life study of a raw active ingredient?" Dense should do well. Watch for words that look like synonyms but are separate terms in the domain (in Q1A(R2), "stress testing" is a different section than "accelerated testing").
- *No answer*: plausible for this corpus but not answered by it, rather than fully off-topic queries that are easy to reject ("pizza recipe"); meant to test whether a score threshold could drive abstention (it couldn't; see [Top-1 scores](#top-1-scores)).

**Reading the output.** Example: the first three keyword cases alone, run on the bge-small index (too few to compare retrievers):

```
rank of the first chunk that overlaps a gold quote (1 = the #1 chunk; - = none in the top 10)
  id         kind              bm25      dense     hybrid
  kw-01      keyword        1 (p.9)    2 (p.9)    1 (p.9)
  kw-02      keyword              1          1          1
  kw-03      keyword              1          1          1
  (p.N) = which gold page that chunk is on, for queries with several gold quotes

summary over 3 answerable queries
  mode       R@1    R@5   R@10    MRR
  bm25      1.00   1.00   1.00  1.000
  dense     0.67   1.00   1.00  0.833
  hybrid    1.00   1.00   1.00  1.000

score of each retriever's #1 chunk, relevant or not (abstention threshold input; dense cosine is the one to threshold)
  id         kind            bm25    dense   hybrid
  kw-01      keyword      18.758    0.845x   0.033
  kw-02      keyword      10.269    0.789    0.033
  kw-03      keyword      20.256    0.767    0.033
  x = that #1 chunk does not overlap any gold quote
```

(The script also prints a one-line definition of R@k and MRR under the summary.)

- **kw-01, bm25 `1 (p.9)`:** BM25's #1 chunk overlaps the page 9 quote. Dense found page 9 too, but only at #2. Its #1 chunk overlaps no gold quote, which is why its top-1 score has an `x`.
- **Dense R@1 is 0.67:** its first hit for kw-01 is at #2, so kw-01 counts as a miss at k=1 and a hit at k=5: (0 + 1 + 1) / 3 = 0.67. BM25 finds page 9 at #1, and that one page is enough, so its R@1 is 1.00.
- **Dense MRR** is (1/2 + 1 + 1) / 3 = 0.833.

**Reproducing the results below.** Both tables use `evals/retrieval.jsonl` and `config.py` settings (chunk_size 1000, chunk_overlap 150, candidate_k 20, rrf_k 60). Only the embedding model differs.

```bash
# bge-base (the current default)
make ingest && make eval-retrieval

# bge-small, kept in a separate index file so the default index isn't overwritten
# (the parentheses keep the two settings from leaking into the rest of your shell session)
( export GROUNDWORK_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 GROUNDWORK_DB_PATH=data/index-bge-small.db
  make ingest && make eval-retrieval )
```

Results are deterministic: the same index and eval file give the same numbers on every run.

**RESULTS (bge-small-en-v1.5)**

```
rank of the first chunk that overlaps a gold quote (1 = the #1 chunk; - = none in the top 10)
  id         kind              bm25      dense     hybrid
  kw-01      keyword        1 (p.9)    2 (p.9)    1 (p.9)
  kw-02      keyword              1          1          1
  kw-03      keyword              1          1          1
  kw-04      keyword              2          1          1
  para-01    paraphrase           -          -          -
  para-02    paraphrase           -   3 (p.23)   6 (p.23)
  para-03    paraphrase           -          -          -
  para-04    paraphrase           -          -          -
  (p.N) = which gold page that chunk is on, for queries with several gold quotes

summary over 8 answerable queries
  mode       R@1    R@5   R@10    MRR
  bm25      0.38   0.50   0.50  0.438
  dense     0.38   0.62   0.62  0.479
  hybrid    0.50   0.50   0.62  0.521
  R@k = share of queries with a chunk in the top k that overlaps any one of its gold quotes
  MRR = average of 1/rank from the table above (- counts as 0)

score of each retriever's #1 chunk, relevant or not (abstention threshold input; dense cosine is the one to threshold)
  id         kind            bm25    dense   hybrid
  kw-01      keyword      18.758    0.845x   0.033 
  kw-02      keyword      10.269    0.789    0.033 
  kw-03      keyword      20.256    0.767    0.033 
  kw-04      keyword      10.554x   0.776    0.033 
  para-01    paraphrase   11.683x   0.723x   0.031x
  para-02    paraphrase    8.466x   0.734x   0.031x
  para-03    paraphrase    9.471x   0.744x   0.030x
  para-04    paraphrase    7.234x   0.702x   0.016x
  none-01    no_answer*   11.143    0.751    0.032 
  none-02    no_answer*    6.390    0.631    0.029 
  x = that #1 chunk does not overlap any gold quote
  * no answer in the corpus
```

### Top-1 scores

The score of each retriever's #1 chunk for every query on the bge-base index (the current default), whether or not that chunk is relevant. `x` marks a #1 chunk that overlaps no gold quote, and no-answer queries are marked `*`. This table is the evidence for the abstention decision under [Resulting decisions](README.md#retrieval-eval) in the README.

```
score of each retriever's #1 chunk, relevant or not (abstention threshold input; dense cosine is the one to threshold)
  id         kind            bm25    dense   hybrid
  kw-01      keyword      18.758    0.790    0.033 
  kw-02      keyword      10.269    0.749    0.033 
  kw-03      keyword      20.256    0.751    0.033 
  kw-04      keyword      10.554x   0.747    0.033 
  para-01    paraphrase   11.683x   0.670x   0.032x
  para-02    paraphrase    8.466x   0.690    0.027x
  para-03    paraphrase    9.471x   0.671x   0.029x
  para-04    paraphrase    7.234x   0.675x   0.028x
  none-01    no_answer*   11.143    0.718    0.032 
  none-02    no_answer*    6.390    0.590    0.030 
  x = that #1 chunk does not overlap any gold quote
  * no answer in the corpus
```

## Tests

Some ingest tests, specifically those that build an index, use a fake embedder defined in `conftest.py` for speed.  Other tests use the real embeddings but share them across tests rather than re-embedding for each test. Tests specifically for embedding use the real model (the same first-run download as [Ingest](#ingest)).

*Hard-coded document list:* to check that the corpus is as expected; doc_ids, headers, counts are the demo's.
- `test_real_manifest_loads`: doc_ids must equal `EXPECTED_DOC_IDS`, in order.
- `test_index_counts_match_return_value`: expects exactly 5 documents.
- `test_documents_table_has_provenance`: doc_ids must equal `EXPECTED_DOC_IDS`; every `source_url` must be on `database.ich.org`.
- `test_no_private_use_characters`: runs once per doc in `EXPECTED_DOC_IDS`.
- `test_line_end_compounds_survive`: runs once per doc in `EXPECTED_DOC_IDS`.
- `test_only_the_running_header_is_repeated`: runs once per doc in `EXPECTED_DOC_IDS`; expects that doc's header from `RUNNING_HEADERS`.
- `test_table_of_contents_is_removed`: runs once per doc in `EXPECTED_DOC_IDS`; expects every doc to have a dot-leader TOC that gets removed.

*Specific pages and passages:*
- `test_document_metadata`: Q1A(R2) has 24 pages and its title on page 1.
- `test_blank_page_is_skipped`: Q1A(R2) page 4 is blank and page 6 is all TOC entries.
- `test_wrapped_toc_entry_is_removed`: Q10 page 4 is all TOC, including the wrapped "Annex 1" entry.
- `test_image_only_pages_are_skipped`: Q6A pages 25-35 are image-only or near-empty.
- `test_table_row_extracts_as_one_paragraph`: a storage-conditions table row on Q1A(R2) page 9.
- `test_symbol_font_plus_minus_is_decoded`: Symbol-font ± on Q1A(R2) page 9.
- `test_footnote_markers_are_dropped`: footnoted sentences on Q8(R2) pages 5 and 13.
- `test_running_header_removed_but_mentions_survive`: Q10's header, its count (18 pages), and the section 4.1 heading on page 15 quoting it.
- `test_chunk_starts_at_sentence_not_mid_sentence`: the text of chunk `ich-q1a-r2:p9:c1`.
- `test_fts_finds_known_passage`: a photostability/Q1B sentence on Q1A(R2) page 8.
- `test_fts_matches_hyphenated_compounds_as_phrase`: needs "long-term" to appear somewhere in the corpus.

*Demo PDFs used as test input:*
- `test_encrypted_pdf_raises`: makes a locked copy of `Q10.pdf`.
- `test_failed_ingest_keeps_previous_index`: copies `Q1A_R2.pdf` into a broken corpus.

*Minimum corpus size* (only fail on a much smaller corpus):
- `test_offset_invariant_holds_for_every_chunk`: expects over 100 chunks.
- `test_consecutive_chunks_overlap_and_advance`: expects over 50 overlapping chunk pairs.

*Retrieval (`tests/test_retrieve.py`):* expected results for real queries on the demo index. A new corpus needs new queries and expected doc_ids/pages.

BM25:
- `test_bm25_top_hit_is_from_expected_document`: one phrase per demo guideline (plus `Q1A(R2)`), each expected to rank its own doc_id first.
- `test_bm25_doc_ids_filter`: "quality" must rank no Q1A(R2) chunks in its unfiltered top 5, and Q1A(R2) must have at least 5 chunks containing it.
- `test_bm25_doc_ids_filter_several`: filters to `ich-q9-r1` and `ich-q10`, and expects "quality risk" to match in them.
- `test_bm25_hits_are_ranked`: expects at least 10 chunks matching "stability testing of new drug substances".
- `test_bm25_hits_satisfy_offset_invariant`: expects at least one chunk matching "specification acceptance criteria impurities".

Dense:
- `test_dense_paraphrase_finds_expected_document`: five reworded questions (two for Q1A(R2), one each for Q6A, Q9(R1), Q10), each expected to have its doc_id in the dense top 3.
- `test_dense_real_doc_ids_filter`: filters "quality" to `ich-q1a-r2`; expects 5 hits, so Q1A(R2) needs at least 5 chunks.
- `test_dense_real_hits_are_ranked`: expects 10 hits, so the index needs at least 10 chunks.

Hybrid:
- `test_hybrid_finds_expected_document`: two keyword and two reworded questions (Q1A(R2), Q9(R1), Q10), each expected to have its doc_id in the hybrid top 5.
- `test_hybrid_finds_expected_page`: five questions about known passages (Q1A(R2) p.9, Q6A p.21, Q9(R1) p.9, Q10 p.8 and p.15), each expected to have that exact page in the hybrid top 5. Each case first checks its quote is on that page, so a stale page number fails as a label error, not a retrieval miss.
- `test_hybrid_real_hits_include_agreement`: for "stability testing of new drug substances", at least one top-5 hit must be found by both BM25 and dense.
- `test_hybrid_real_doc_ids_filter`: filters "quality" to `ich-q1a-r2`; expects 5 hits, so Q1A(R2) needs at least 5 chunks.

Passage lookup:
- `test_quote_located_on_page_round_trips`: expects "40°C ± 2°C" on the page of the top BM25 hit for the Q1A(R2) storage-conditions query.

All other tests (including all in `test_embed.py`) use fake inputs or check properties that hold for any corpus.

## Sanity Check

**Index (`scripts/sanity_check.py`)**
1. For each doc, pages kept vs total pages, num chunks, shortest/average/longest chunk
2. For each document, up to 3 paragraphs that appear on 3 or more pages.
3. Count of unreadable characters (undecoded symbol-font glyphs, U+FFFD) per doc.
4. 5 random chunks in full; changes with `seed`
5. 4 fixed queries' BM25 top 3 hits, with highlighted snippets.

**Embeddings (`scripts/sanity_embeddings.py`)**
1. Configured model vs the model, vector size, and chunk settings the index was built with (from `index_meta`); number of chunks with a stored vector. Stops if the index was built with a different model.
2. Shortest / longest vector length (1.0 expected), # of zero vectors / vectors containing NaN.
3. Cosine similarity across all chunk pairs: min, 5th percentile, median, 95th percentile, max, AND median for pairs from the same document vs different documents.
4. Number of chunk pairs with cosine ≥ 0.98, 10 most similar pairs with snippets.
5. 3 random chunks and their 3 most similar chunks / scores; changes with `seed`
6. 8 fixed queries with Dense vs BM25 top 5 side by side, indicating overlap, including snippets of top dense hit.
7. Top 5 dense hits for 2 paraphrased queries, with and without BGE's search instruction.

Checks the vectors stored in the index (the ones search uses), so run `make ingest` first after any change to extraction, chunking, or the model. Use `seed=N` to see different random chunks. Use `reembed=1` to ignore  stored vectors and re-embed every chunk (this takes ~2 min) so one can try a different model without rebuilding the index: `GROUNDWORK_EMBEDDING_MODEL=... make sanity reembed=1`.

**Retrieval (`scripts/sanity_retrieve.py`)**
1. Configured model and dim, number of chunks vs stored vectors (should be equal; dense search skips a chunk with no vector). Stops if dense search refuses the index (nonexistent or built with a different model)
2. 9 fixed queries (exact terms, symbol-heavy text like `40°C ± 2°C / 75% RH`, and reworded questions): BM25, dense and hybrid top 5 side by side. For each: the FTS5 query BM25 actually ran, the time each search took, and how many of the top 5 BM25 and dense share. `*` marks a chunk the other retriever also found; hybrid hits show their BM25 and dense rank, and `+` marks a hybrid hit in neither top-5 list (pulled up by appearing in both candidate lists).
3. 3 queries with no answer in the corpus: BM25 #1 (always empty / no hits), dense #1 and #5, and hybrid #1 scores, next to the range of #1 scores from step 2, to see whether no-answer scores look any different from real ones.
4. `doc_ids` filter: "quality" restricted to one document (the first doc_id in sorted order) should give 5 hits, all from that document, for each retriever.
5. Edge-case queries (FTS5 syntax, stopwords only, empty): hit count per retriever. An exception is printed instead of stopping the script.
6. Model mismatch: an embedder with the right dim but a different model name must be refused by both dense and hybrid search.

Calls the real search functions and returns the actual search results. Nothing passes or fails; it is for reading. Needs an index from `make ingest`; `seed` and `reembed` don't apply.

## Decisions

### Table of contents removal: links first, dot leaders as fallback

**Why:** TOC entries repeat section titles word-for-word, so in sanity checks they ranked at or near the top for any query naming a section (`ich-q8-r2:p4:c0` was BM25 #1 for "design space"), taking top-k slots from passages that can be cited. A TOC entry is never evidence for anything.

**Detection:** `find_toc_paragraphs` in `ingest.py` drops a paragraph if either signal fires:

1. **Internal links.** Word, Google Docs and LaTeX (hyperref) all make each TOC entry a link to its section by default. A paragraph is "linked" if internal links (PyMuPDF's `LINK_GOTO` / `LINK_NAMED`, not web URLs) cover at least half its area. Linked paragraphs count as TOC only on a page with at least 3 of them, so a body page with one stray fully linked line ("See Annex 1") keeps it. A cross-reference ("see Section 2") links only a few words, so it never reaches half of its paragraph.
2. **Dot leaders**, for PDFs saved without links: 5 or more dots in a row, optionally single-spaced (`. . . . .`). An ellipsis (`...`) or `etc....` doesn't match.

Either alone was not enough. Dot leaders miss TOCs laid out without them, and miss the first line of an entry that wraps onto two text blocks (in the demo, Q10's "Annex 1: Potential Opportunities…" survived as its own chunk). Links catch both, but not every PDF keeps its links.

**Evidence, on the 5 demo PDFs.** Every TOC page has internal links and no other page does. Links cover 162 of the 168 dot-leader paragraphs; 5 of the other 6 are the "TABLE OF CONTENTS" heading, which is caught by name. The only paragraph links cover that dot leaders missed is the wrapped Q10 entry. Signals that were considered and rejected:

- **PDF bookmarks (the outline):** none of the 5 PDFs has one, and many PDFs don't.
- **A title that reappears later as a section heading:** 18 false positives (running headers, short titles like "Pharmaceutical") and 5 misses.

**Generality:** `test_linked_toc_without_dot_leaders_is_removed` builds a PDF in code for additional testing not covered by the demo corpus: a linked TOC with no dot leaders and a wrapped entry, plus body pages with a cross-reference and a lone linked line. The TOC must be removed and the body text kept. With the link signal disabled the test fails.

**Limitation:** A TOC with neither (scanned or flattened PDFs, or ones printed to PDF) is not caught. Page-level checks (ex "most lines end in a page number") could work, but create false positives. Further, a body paragraph with 5+ dots in a row (ex blanks) or page with 3 fully linked paragraphs would be wrongly dropped. The title-page text printed above each TOC (guideline title, adoption dates) is kept, since it is real metadata.


### Embedding model: local `fastembed`

Chunk embeddings for dense retrieval come from [fastembed](https://github.com/qdrant/fastembed), which runs Qdrant's quantized version of `BAAI/bge-base-en-v1.5` locally. `Embedder` interface allows swapping easily.

This is because:

- **Local and offline.** No API key, no network calls, no per-request cost. Docs stay local.
- **Reproducible.** Same vectors on every run --> comparable eval numbers.
- **Light.** No PyTorch dependency, unlike `sentence-transformers`; ~2 min to embed the demo corpus on a CPU.

Drawbacks:

- **Lower quality ceiling**: best hosted models (e.g. Voyage, OpenAI) perform better. 
- **Limited model list.** Only models fastembed has packaged for ONNX are available.
- **One-time download.** First run is slow; fetches the model (~220 MB) and needs a network connection. Runs from local cache after first run.
- **Fewer reranker choices.** fastembed packages only a few cross-encoder rerankers; a different one may need `sentence-transformers` after all.

To swap in a hosted model, one must write a new `Embedder` and re-run `make ingest`. The index records the model used, planning for it to fail if asked to search with a different model. BGE's search instruction is added to queries but not to passages (not automatically done by fastembed, deliberate.)

### BM25 queries: quoted terms, joining with `OR`, other decisions on cleaning

FTS5 reads `MATCH` input as a query language, not plain text. `(`, `)`, `"`, `*`, `^`, `:`, `+`, `-` and the bare words `AND`, `OR`, `NOT`, `NEAR` are all operators. Passing ICH queries with these characters (which are common ex `Q1A(R2)`, `40°C ± 2°C`, `re-test`) either raises `fts5: syntax error` or changes the meaning silently (e.g. `text:foo` becomes a column filter). Quoting every term makes FTS5 read it as a literal.

FTS5 defaults to joining terms with `AND`, so a chunk would need to contain every word in a query, which is extremely unlikely and would usually result in returning nothing. Joining with `OR` searches for any one term, but chunks with multiple terms or rarer terms will still rank higher.

 `MATCH ''` is a syntax error, so empty queries are caught before being sent. 
 
 Further, stopwords (via a manually created list) are used to drop common words, since FTS5 has no stopword list. This way, queries with common words (ex "the") will not return every chunk.

### Dense retrieval over hybrid retrieval

The bm25 / dense / hybrid comparison over the full eval set is in the [retrieval results tables](README.md#retrieval-eval). Dense can be seen outperforming both other methods of retrieval.

Alternatives considered:

- **Hybrid with RRF**. The initial belief was that BM25 would handle exact terms, dense would handle paraphrasing, and hybrid would allow the benefits of both. However, because dense  outperformed hybrid on the initial retrieval evals, dense was chosen over hybrid with RRF.
- **Hybrid with normalized weighted score sum:** keeps score magnitudes (a runaway BM25 #1 counts for more than a narrow one), but needs per-query normalization and a tuned weight, and with 10 eval questions that weight would overfit.
- **Cross-encoder reranker over the merged candidates:** usually the biggest quality gain, but adds a model and latency per query. May implement later.

### Passage lookup: page offsets as the coordinate system

Citations and eval labels point at (doc_id, page, char_start, char_end), rather than chunk_ids directly, so that they can't be affected by changes in chunking config (ex different chunk size or overlap); pages are more stable.

**Errors that say why:** Missing pages provide a message explaining why: either the doc_id was unknown, the page was out of range, or the page was specifically skipped when ingesting.

**Bounds check instead of slicing:** Spans that go past the end of a page raise an error to avoid silent bad matching to truncated quotes. 

### Retrieval eval: quote labels, overlap hits, no answers in queries

**Gold labels are quotes, not chunk_ids.** Rather than relying on chunk boundaries and ids, which could change after future features like a chunking sweep are implemented, a quote can be found on its page again after any rebuild, so one set of labels scores every configuration. This uses the same page-offset coordinates as citations (see [Passage lookup](#passage-lookup-page-offsets-as-the-coordinate-system)).

**Queries don't contain the answer.** A query that includes the answer text (ex "Is the accelerated condition 40°C ± 2°C/75% RH?") would let BM25 and dense match the gold quote's own wording, inflating recall without testing retrieval. Queries ask for the fact ("What is the storage condition...") instead.

**A hit is any span overlap.** Simple, exact, and needs no model to judge relevance. Drawbacks:

- A long quote spans more text, so more chunks overlap it and hits get easier. Quotes are kept to the answer itself (one clause or table cell, or a short list when the answer is a list).
- Larger chunks overlap more quotes, so recall partly rises with chunk size on its own.
- Overlap doesn't check that the chunk contains the *whole* answer, only part of it.

**Several gold labels are alternatives: finding any one counts.** In kw-01, p.9 and p.14 give the same condition, and the agent needs only one passage to answer. So R@k, rank, and MRR all count a query as found once any one of its gold labels has a hit (R@k is then often called hit@k). Requiring every label would score kw-01 at 0.5 for R@1 even when BM25 ranks a correct page first.

Tradeoff: this can't score an answer split across pages (ex "compare the drug substance and drug product conditions"), where missing one page means missing half the answer. No current case is like that. If one is written, it would get a per-query flag requiring all of its labels.

**Small set.** With 8 answerable queries, one case moving in or out of the top k changes recall by 12.5 points. The numbers can show large differences between retrievers or chunk sizes, not small ones, and only large differences were used for tuning.
