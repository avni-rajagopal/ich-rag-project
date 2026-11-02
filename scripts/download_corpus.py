"""Download every PDF listed in corpus.toml into corpus_dir, saved under its manifest ``file`` name.

    uv run python scripts/download_corpus.py     # or: make corpus

corpus.toml stays the single source of truth for what the corpus contains and where each PDF
came from. Files already present are skipped (delete one to re-download it).
"""

import sys
import urllib.request

from groundwork.config import Settings
from groundwork.ingest import load_manifest

USER_AGENT = "groundwork-corpus-downloader"


def main() -> int:
    """Download missing PDFs; return a non-zero exit code if any could not be fetched."""
    settings = Settings()
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []

    for entry in load_manifest(settings.manifest_path):
        dest = settings.corpus_dir / entry.file
        if dest.exists():
            print(f"skip  {entry.doc_id}: {dest} already exists")
            continue
        if not entry.source_url:
            print(f"FAIL  {entry.doc_id}: no source_url in corpus.toml; add {dest} by hand")
            failed.append(entry.doc_id)
            continue

        request = urllib.request.Request(entry.source_url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
        except OSError as exc:  # covers HTTPError (e.g. 404), URLError, and timeouts
            print(f"FAIL  {entry.doc_id}: {exc}")
            failed.append(entry.doc_id)
            continue
        # some sites answer a moved file with an HTML page instead of an error
        if not data.startswith(b"%PDF"):
            print(f"FAIL  {entry.doc_id}: {entry.source_url} did not return a PDF (moved?)")
            failed.append(entry.doc_id)
            continue

        # write to a temp name first so an interrupted download never looks like a real PDF
        partial = dest.with_name(dest.name + ".part")
        partial.write_bytes(data)
        partial.replace(dest)
        print(f"ok    {entry.doc_id}: {len(data) // 1024} KB -> {dest}")

    if failed:
        print(f"\n{len(failed)} download(s) failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
