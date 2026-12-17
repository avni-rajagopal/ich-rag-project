"""Embedder tests against the real model: shape, dtype, unit length, and that similarity means something.

The model (``TEST_EMBEDDING_MODEL`` in conftest.py, pinned so a config change can't break these
tests) is loaded once per session by the ``fast_embedder`` fixture, and downloaded on first use.
"""

import numpy as np
import pytest

from groundwork.embed import FastEmbedder, normalize_rows

from .conftest import TEST_EMBEDDING_DIM, TEST_EMBEDDING_MODEL

TEXTS = [
    "Stability studies should include testing of those attributes susceptible to change.",
    "Accelerated testing at 40°C ± 2°C / 75% RH ± 5% RH for 6 months.",
]


# normalize_rows scales each row to length 1 as float32, and leaves an all-zero row as zeros instead of dividing by 0
def test_normalize_rows_gives_unit_float32_and_keeps_zero_rows() -> None:
    out = normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])


# embed_documents returns one float32 unit-length vector per text, shape (n, dim)
def test_documents_shape_dtype_and_unit_length(fast_embedder: FastEmbedder) -> None:
    vectors = fast_embedder.embed_documents(TEXTS)
    assert vectors.shape == (len(TEXTS), fast_embedder.dim)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


# embed_query returns a single float32 unit-length vector, shape (dim,)
def test_query_shape_dtype_and_unit_length(fast_embedder: FastEmbedder) -> None:
    vector = fast_embedder.embed_query("accelerated storage condition")
    assert vector.shape == (fast_embedder.dim,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1.0, rel=1e-5)


# embedding no texts returns an empty (0, dim) array instead of crashing
def test_empty_document_list(fast_embedder: FastEmbedder) -> None:
    assert fast_embedder.embed_documents([]).shape == (0, fast_embedder.dim)


# embedding the same texts twice gives identical vectors (needed for reproducible evals)
def test_documents_are_deterministic(fast_embedder: FastEmbedder) -> None:
    first = fast_embedder.embed_documents(TEXTS)
    np.testing.assert_array_equal(first, fast_embedder.embed_documents(TEXTS))


# the real embedder reports the model it was built with and that model's true vector size
def test_fastembedder_reports_model_and_dim(fast_embedder: FastEmbedder) -> None:
    assert fast_embedder.model_name == TEST_EMBEDDING_MODEL
    assert fast_embedder.dim == TEST_EMBEDDING_DIM


# the same text embeds differently as a query vs a passage, because queries get the BGE instruction prefix
def test_fastembedder_query_and_passage_differ(fast_embedder: FastEmbedder) -> None:
    text = TEXTS[1]
    passage = fast_embedder.embed_documents([text])[0]
    query = fast_embedder.embed_query(text) # with BGE instruction prefix
    assert not np.allclose(passage, query)


# similarity means something: a paraphrased query scores its matching passage highest
def test_fastembedder_ranks_relevant_passage_first(fast_embedder: FastEmbedder) -> None:
    passages = fast_embedder.embed_documents(TEXTS)
    query = fast_embedder.embed_query("what temperature and humidity for accelerated studies")
    assert int(np.argmax(passages @ query)) == 1


# harder version: the query shares no content words with its target, the target sits among
# unrelated ICH passages, and it must win by a clear margin rather than a near-tie
def test_fastembedder_ranks_reworded_query_above_distractors(fast_embedder: FastEmbedder) -> None:
    passages = [
        *TEXTS,
        "Photostability testing should be conducted on at least one primary batch of the drug product.",
        "Impurities present above the identification threshold should be structurally characterised.",
        "The analytical procedure should be validated for specificity, linearity, accuracy and precision.",
        "A retest period may be proposed for the drug substance based on long-term data.",
    ]
    scores = fast_embedder.embed_documents(passages) @ fast_embedder.embed_query(
        "which heat and moisture levels apply when stressing samples"
    )
    runner_up, best = np.sort(scores)[-2:]
    assert int(np.argmax(scores)) == 1
    # must differ by at least 0.05 score (observed gap is ~0.09 with 0.67 vs 0.58)
    assert best - runner_up > 0.05
