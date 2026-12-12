"""Embedder tests against the real model: shape, dtype, unit length, and that similarity means something.

The model (``BAAI/bge-small-en-v1.5``) is loaded once per session and downloaded on first use.
"""

import numpy as np
import pytest

from groundwork.config import Settings
from groundwork.embed import FastEmbedder, normalize_rows

TEXTS = [
    "Stability studies should include testing of those attributes susceptible to change.",
    "Accelerated testing at 40°C ± 2°C / 75% RH ± 5% RH for 6 months.",
]


@pytest.fixture(scope="session")
def fast_embedder() -> FastEmbedder:
    settings = Settings()
    return FastEmbedder(
        settings.embedding_model,
        query_prefix=settings.embedding_query_prefix,
        batch_size=settings.embed_batch_size,
        cache_dir=settings.embedding_cache_dir,
    )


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


# the real embedder reports the configured model name and its true vector size (384 for bge-small)
def test_fastembedder_reports_model_and_dim(fast_embedder: FastEmbedder) -> None:
    assert fast_embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert fast_embedder.dim == 384


# the same text embeds differently as a query vs a passage, because queries get the BGE instruction prefix
def test_fastembedder_query_and_passage_differ(fast_embedder: FastEmbedder) -> None:
    text = TEXTS[1]
    passage = fast_embedder.embed_documents([text])[0]
    query = fast_embedder.embed_query(text)
    assert not np.allclose(passage, query)


# similarity means something: a paraphrased query scores its matching passage highest
def test_fastembedder_ranks_relevant_passage_first(fast_embedder: FastEmbedder) -> None:
    passages = fast_embedder.embed_documents(TEXTS)
    query = fast_embedder.embed_query("what temperature and humidity for accelerated studies")
    assert int(np.argmax(passages @ query)) == 1
