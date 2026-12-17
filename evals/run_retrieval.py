"""Retrieval eval: recall@k and MRR for bm25 / dense / hybrid over ``evals/retrieval.jsonl``.

Each query's gold labels are ``{doc_id, page, quote}``: a literal quote, not a chunk_id, so the
labels survive re-chunking. At run time each quote is located on its stored page, which turns it
into a ``[char_start, char_end)`` span. A retrieved chunk is a hit for a gold label if it is on
the same doc/page and its span overlaps the quote's span.

Metrics, over answerable queries only (``gold`` non-empty):
    recall@k  share of queries where some chunk in the top k covers any one of its gold labels
              (a query's gold labels are alternatives: finding one is enough)
    MRR       1 / rank of the first chunk that covers any gold label (0 if none in the top k)

Queries with ``gold: []`` have no answer in the corpus. They are left out of the metrics, and
their top-1 score per mode is printed next to the answerable queries' top-1 scores: the gap
between the two is what an abstention threshold has to sit in.

    uv run python evals/run_retrieval.py [path/to/retrieval.jsonl]
"""

import sqlite3
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from groundwork.config import Settings
from groundwork.embed import FastEmbedder
from groundwork.ingest import normalize_block
from groundwork.models import DOC_ID_PATTERN, SearchHit, SourceSpan
from groundwork.retrieve import (
    MODES,
    IndexMismatchError,
    PassageNotFoundError,
    bm25_search,
    dense_search,
    get_page,
    hybrid_search,
)

KS = (1, 5, 10)
DEFAULT_PATH = Path(__file__).parent / "retrieval.jsonl"


class GoldLabel(BaseModel):
    """Where the answer is: a literal quote on one page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    page: int = Field(ge=1)
    quote: str = Field(min_length=1)


class EvalQuery(BaseModel):
    """One line of the eval file. ``gold=[]`` means the corpus has no answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: str  # keyword | paraphrase | no_answer; only used to group the output
    query: str = Field(min_length=1)
    gold: list[GoldLabel]
    notes: str = ""


def load_queries(path: Path) -> list[EvalQuery]:
    """Parse the JSONL file; blank lines are skipped, anything else invalid is an error."""
    queries = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            queries.append(EvalQuery.model_validate_json(line))
        except ValidationError as e:
            raise ValueError(f"{path}:{lineno}: not a valid eval query:\n{e}") from None
    ids = [q.id for q in queries]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate query ids")
    return queries


def locate_gold(conn: sqlite3.Connection, label: GoldLabel) -> list[SourceSpan]:
    """Every span on the label's page where its quote occurs (normalized like page text).

    Raises ``ValueError`` if the quote is not on that page: a broken label must fail loudly,
    or it would silently count as a retrieval miss.
    """
    quote = normalize_block(label.quote)
    text = get_page(conn, label.doc_id, label.page).text
    spans = []
    start = text.find(quote)
    while start != -1:
        spans.append(
            SourceSpan(
                doc_id=label.doc_id, page=label.page,
                char_start=start, char_end=start + len(quote),
            )
        )
        start = text.find(quote, start + 1)
    if not spans:
        raise ValueError(f"quote {label.quote!r} not found on {label.doc_id} p.{label.page}")
    return spans


def overlaps(a: SourceSpan, b: SourceSpan) -> bool:
    """True if two half-open spans on the same doc/page share at least one character."""
    return (
        a.doc_id == b.doc_id
        and a.page == b.page
        and a.char_start < b.char_end
        and b.char_start < a.char_end
    )


class QueryScore(NamedTuple):
    """One query's result for one retriever."""

    first: int | None  # 1-based rank of the first hit on any gold label; None if none in top k
    first_page: int | None  # page of the gold label that first hit covers
    recall: dict[int, float]  # k -> 1.0 if any gold label is covered in the top k, else 0.0


def score_query(hits: list[SearchHit], gold: list[list[SourceSpan]]) -> QueryScore:
    """Rank of the first relevant hit, the gold page it covers, and recall@k for each k in ``KS``.

    ``gold`` has one entry per gold label: the spans where that label's quote occurs. The labels
    are alternatives (any one answers the query), so recall@k is 1 if the first hit on any label
    is in the top k and 0 otherwise.
    """
    for rank, hit in enumerate(hits, start=1):
        for spans in gold:
            if any(overlaps(hit.chunk, s) for s in spans):
                return QueryScore(rank, spans[0].page, {k: float(rank <= k) for k in KS})
    return QueryScore(None, None, {k: 0.0 for k in KS})


def run_mode(
    mode: str, conn: sqlite3.Connection, query: str, embedder: FastEmbedder, settings: Settings
) -> list[SearchHit]:
    """Top ``max(KS)`` hits for ``query`` from one retriever."""
    k = max(KS)
    if mode == "bm25":
        return bm25_search(conn, query, k)
    if mode == "dense":
        return dense_search(conn, query, k, embedder)
    return hybrid_search(
        conn, query, k, embedder, candidate_k=settings.candidate_k, rrf_k=settings.rrf_k
    )


def main(argv: list[str]) -> int:
    """Run every query through every mode and print per-query ranks and the summary tables."""
    path = Path(argv[0]) if argv else DEFAULT_PATH
    settings = Settings()
    if max(KS) > settings.candidate_k:
        print(f"error: max k {max(KS)} exceeds candidate_k ({settings.candidate_k})", file=sys.stderr)
        return 1
    if not settings.db_path.exists():
        print(f"error: no index at {settings.db_path}; run `make ingest` first", file=sys.stderr)
        return 1

    conn = sqlite3.connect(f"{settings.db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        queries = load_queries(path)
        gold = {q.id: [locate_gold(conn, g) for g in q.gold] for q in queries}
        embedder = FastEmbedder.from_settings(settings)
        # results[mode][query_id] = hits
        results = {
            mode: {q.id: run_mode(mode, conn, q.query, embedder, settings) for q in queries}
            for mode in MODES
        }
    except (ValueError, IndexMismatchError, PassageNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    answerable = [q for q in queries if q.gold]
    no_answer = [q for q in queries if not q.gold]
    print(f"{len(queries)} queries from {path} ({len(answerable)} answerable, "
          f"{len(no_answer)} no-answer); hit = chunk span overlaps the gold quote\n")

    # per query: rank of the first relevant hit in each mode ("-" = not in the top max(KS));
    # for queries with several gold labels, also which gold page that hit is on
    print(f"rank of the first chunk that overlaps a gold quote (1 = the #1 chunk; "
          f"- = none in the top {max(KS)})")
    print(f"  {'id':<10} {'kind':<11} " + " ".join(f"{m:>10}" for m in MODES))
    per_query: dict[str, list[QueryScore]] = {m: [] for m in MODES}
    multi_gold = False
    for q in answerable:
        cells = []
        for mode in MODES:
            score = score_query(results[mode][q.id], gold[q.id])
            per_query[mode].append(score)
            cell = "-" if score.first is None else str(score.first)
            if score.first is not None and len(q.gold) > 1:
                cell += f" (p.{score.first_page})"
                multi_gold = True
            cells.append(f"{cell:>10}")
        print(f"  {q.id:<10} {q.kind:<11} " + " ".join(cells))
    if multi_gold:
        print("  (p.N) = which gold page that chunk is on, for queries with several gold quotes")

    if answerable:
        print(f"\nsummary over {len(answerable)} answerable queries")
        print(f"  {'mode':<7} " + " ".join(f"{'R@' + str(k):>6}" for k in KS) + f" {'MRR':>6}")
        for mode in MODES:
            rows = per_query[mode]
            recalls = [statistics.mean(s.recall[k] for s in rows) for k in KS]
            mrr = statistics.mean(1 / s.first if s.first else 0.0 for s in rows)
            print(f"  {mode:<7} " + " ".join(f"{r:>6.2f}" for r in recalls) + f" {mrr:>6.3f}")
        print("  R@k = share of queries with a chunk in the top k that overlaps any one of "
              "its gold quotes")
        print("  MRR = average of 1/rank from the table above (- counts as 0)")

    # top-1 score per mode: answerable vs no-answer. Only dense cosine is on a fixed scale;
    # bm25 is unbounded and hybrid RRF is rank-only, so those are shown for comparison only
    print("\nscore of each retriever's #1 chunk, relevant or not "
          "(abstention threshold input; dense cosine is the one to threshold)")
    print(f"  {'id':<10} {'kind':<11} " + " ".join(f"{m:>8}" for m in MODES))
    any_miss = False
    for q in answerable + no_answer:
        cells = []
        for mode in MODES:
            hits = results[mode][q.id]
            if not hits:
                cells.append(f"{'-':>8}")
                continue
            # x = the #1 chunk overlaps no gold quote (only marked for answerable queries)
            miss = bool(q.gold) and not any(
                overlaps(hits[0].chunk, s) for spans in gold[q.id] for s in spans
            )
            any_miss = any_miss or miss
            cells.append(f"{hits[0].score:>7.3f}{'x' if miss else ' '}")
        label = q.kind if q.gold else f"{q.kind}*"
        print(f"  {q.id:<10} {label:<11} " + " ".join(cells))
    if any_miss:
        print("  x = that #1 chunk does not overlap any gold quote")
    if no_answer:
        print("  * no answer in the corpus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
