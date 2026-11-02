"""Runtime configuration for groundwork.

All corpus- and domain-specific settings live here so the core code stays domain-agnostic.
Any field can be overridden with an environment variable, e.g. ``GROUNDWORK_CHUNK_SIZE=800``.
"""

from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated settings, built once at an entry point and passed down explicitly."""

    model_config = SettingsConfigDict(
        env_prefix="GROUNDWORK_",
        env_file=".env",
        extra="forbid",
    )

    # --- Paths ---
    corpus_dir: Path = Path("data/raw")
    db_path: Path = Path("data/index.db")
    # catalogue of the corpus: doc_id, title, source URL per PDF - gets committed to git
    manifest_path: Path = Path("corpus.toml")

    # --- Chunking ---
    chunk_size: int = Field(default=1000, gt=0) #in characters
    # target overlap but not exact - next chunk's start moves to sentence start, so can be from 0 to 2x the value
    chunk_overlap: int = Field(default=150, ge=0)
    # pages below this number of characters are skipped
    min_page_chars: int = Field(default=80, ge=1)

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        """Reject chunking settings that would make the chunker stall or loop forever."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        return self
