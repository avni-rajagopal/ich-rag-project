"""Shared fixtures: the real ICH corpus, ingested once per test session.

The PDFs live in ``data/raw/`` (gitignored), so tests that need them are skipped with a clear
message on a fresh clone; see the README for the download step. Pure-function tests still run.

The session index uses the real embedding model (~1 min to embed the corpus). Tests that build
their own index pass ``fake_embedder`` instead, since they test the rebuild, not the vectors.
"""

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from groundwork.config import Settings
from groundwork.embed import FastEmbedder, normalize_rows
from groundwork.ingest import ingest, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "corpus.toml"
CORPUS_DIR = REPO_ROOT / "data" / "raw"

# the tests pin their own embedding model instead of using the project default, so switching
# models in config.py (or via GROUNDWORK_EMBEDDING_MODEL) doesn't break them. bge-small is the
# fastest BGE model to load and embed with, which keeps the session index build short
TEST_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
TEST_EMBEDDING_DIM = 768


class FakeEmbedder:
    """Deterministic stand-in for the real model, for tests that rebuild the index.

    Each text's vector is seeded from its sha256, so the same text always gets the same vector
    and different texts get unrelated ones. Instant, but the similarities mean nothing.
    """

    model_name = "fake-hash"
    dim = 8

    def _vector(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(self.dim)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return normalize_rows(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return normalize_rows(self._vector(text))


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(scope="session")
def fast_embedder() -> FastEmbedder:
    """The real test model (``TEST_EMBEDDING_MODEL``), loaded once per session (downloaded on first use).

    Shared by the session index and the tests that embed queries against it, so both use the
    same model and it loads only once. Don't mutate it: every later test would see the change.
    """
    return FastEmbedder.from_settings(Settings(embedding_model=TEST_EMBEDDING_MODEL))


def _corpus_missing() -> list[str]:
    """Files listed in corpus.toml that are not present in data/raw/."""
    return [e.file for e in load_manifest(MANIFEST) if not (CORPUS_DIR / e.file).exists()]


@pytest.fixture(scope="session")
def ich_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Settings pointing at the real corpus, with the index in a throwaway directory."""
    missing = _corpus_missing()
    if missing:
        pytest.skip(f"ICH PDFs not downloaded into data/raw/: {missing}")
    db_path = tmp_path_factory.mktemp("index") / "index.db"
    return Settings(
        corpus_dir=CORPUS_DIR, db_path=db_path, manifest_path=MANIFEST,
        embedding_model=TEST_EMBEDDING_MODEL,
    )


@pytest.fixture(scope="session")
def ich_index(
    ich_settings: Settings, fast_embedder: FastEmbedder
) -> tuple[Settings, tuple[int, int, int]]:
    """Ingest the real corpus once; returns the settings and ingest()'s (docs, pages, chunks)."""
    return ich_settings, ingest(ich_settings, fast_embedder)


@pytest.fixture
def db(ich_index: tuple[Settings, tuple[int, int, int]]) -> sqlite3.Connection:
    """Read-only connection to the session index."""
    settings, _ = ich_index
    conn = sqlite3.connect(f"file:{settings.db_path}?mode=ro", uri=True)
    yield conn
    conn.close()
