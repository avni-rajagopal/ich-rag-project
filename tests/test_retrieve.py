"""Retrieval tests.

Layout:
    1. contracts            - SearchHit and retrieval settings validation
"""

import pytest
from pydantic import ValidationError

from groundwork.config import Settings
from groundwork.models import Chunk, SearchHit

CHUNK = Chunk(doc_id="ich-q10", page=1, chunk_index=0, char_start=0, char_end=4, text="ICH ")


# ---------------------------------------------------------------------------
# 1. contracts
# ---------------------------------------------------------------------------


# a hit found by only one retriever is valid, with the other retriever's rank left as None
def test_search_hit_found_by_one_retriever() -> None:
    hit = SearchHit(chunk=CHUNK, score=0.5, dense_rank=3)
    assert hit.bm25_rank is None


# a hit with no bm25_rank and no dense_rank is rejected (it must come from some retriever)
def test_search_hit_needs_a_rank() -> None:
    with pytest.raises(ValidationError, match="bm25_rank or a dense_rank"):
        SearchHit(chunk=CHUNK, score=0.5)


# ranks start at 1, so a rank of 0 is rejected
def test_search_hit_ranks_are_one_based() -> None:
    with pytest.raises(ValidationError):
        SearchHit(chunk=CHUNK, score=0.5, bm25_rank=0)


# settings reject asking for more final hits (top_k) than each retriever supplies (candidate_k)
def test_settings_reject_top_k_above_candidate_k() -> None:
    with pytest.raises(ValidationError, match="candidate_k"):
        Settings(top_k=30, candidate_k=20)
