"""Shared fixtures: the real ICH corpus, ingested once per test session.

The PDFs live in ``data/raw/`` (gitignored), so tests that need them are skipped with a clear
message on a fresh clone; see the README for the download step. Pure-function tests still run.
"""

import sqlite3
from pathlib import Path

import pytest

from groundwork.config import Settings
from groundwork.ingest import ingest, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "corpus.toml"
CORPUS_DIR = REPO_ROOT / "data" / "raw"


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
    return Settings(corpus_dir=CORPUS_DIR, db_path=db_path, manifest_path=MANIFEST)


@pytest.fixture(scope="session")
def ich_index(ich_settings: Settings) -> tuple[Settings, tuple[int, int, int]]:
    """Ingest the real corpus once; returns the settings and ingest()'s (docs, pages, chunks)."""
    return ich_settings, ingest(ich_settings)


@pytest.fixture
def db(ich_index: tuple[Settings, tuple[int, int, int]]) -> sqlite3.Connection:
    """Read-only connection to the session index."""
    settings, _ = ich_index
    conn = sqlite3.connect(f"file:{settings.db_path}?mode=ro", uri=True)
    yield conn
    conn.close()
