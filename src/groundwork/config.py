"""Runtime configuration for groundwork.

All corpus- and domain-specific settings live here so the core code stays domain-agnostic.
Any field can be overridden with an environment variable, e.g. ``GROUNDWORK_CHUNK_SIZE=800``.
"""

from pathlib import Path
from typing import Literal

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
    # pages below this number of characters are skipped (checked after headers are removed)
    min_page_chars: int = Field(default=80, ge=1)
    # a paragraph repeated word-for-word on at least this share of a document's pages is a
    # running header/footer and is removed before chunking. ICH headers sit on 78-90% of pages;
    # the most repeated real content (a table header) on 22%, so 0.5 is mid-gap
    repeated_paragraph_min_fraction: float = Field(default=0.5, gt=0, le=1)
    # ...and on at least this many pages, so a short document can't lose real content
    # (in a 1-page document every paragraph is on 100% of pages)
    repeated_paragraph_min_pages: int = Field(default=3, ge=2)

    # --- Retrieval ---
    # fastembed model, stored in the index at ingest - if it changes, search won't run
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    # prepended to queries (not passages); fastembed doesn't add it for BGE models, so we do.
    # model-specific: set to "" for models that embed queries and passages the same way
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embed_batch_size: int = Field(default=64, gt=0) #not really necessary for this corpus, but if big in future, useful
    # num hits returned to caller
    top_k: int = Field(default=10, gt=0)
    # retriever used when none is named (CLI --mode, later the agent's search tool);
    # dense won the bge-base retrieval eval. Switch with GROUNDWORK_SEARCH_MODE=hybrid
    search_mode: Literal["bm25", "dense", "hybrid"] = "dense"
    # depth of each retriever's list (BM25, dense) before fusion
    candidate_k: int = Field(default=20, gt=0)
    # RRF constant: fused score = sum of 1 / (rrf_k + rank); 60 is the value from the RRF paper
    rrf_k: int = Field(default=60, gt=0)
    # where fastembed stores downloaded models; fastembed defaults to OS temp dir, which macOS clears
    embedding_cache_dir: Path = Path("data/models")


    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        """Reject chunking settings that would make the chunker stall or loop forever."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        return self

    @model_validator(mode="after")
    def _check_retrieval(self) -> "Settings":
        """Fusion can't return more hits than each retriever contributes."""
        if self.top_k > self.candidate_k:
            raise ValueError(
                f"top_k ({self.top_k}) must not exceed candidate_k ({self.candidate_k})"
            )
        return self
