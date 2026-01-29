from __future__ import annotations

from pathlib import Path

from .config import Settings
from .text_utils import Chunk, chunk_text, normalize_whitespace


def _is_allowed_file(p: Path) -> bool:
    if not p.is_file():
        return False
    if p.name.startswith("."):
        return False
    return p.suffix.lower() in {".txt", ".md"}


def load_chunks_from_path(*, settings: Settings, path: str, glob: str = "**/*") -> list[Chunk]:
    root = Path(path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Path does not exist or is not a directory: {root}")

    chunks: list[Chunk] = []
    for f in sorted(root.glob(glob)):
        if not _is_allowed_file(f):
            continue
        # Portfolio-friendly: avoid accidentally ingesting huge files.
        if f.stat().st_size > 2_000_000:
            continue

        raw = f.read_text(encoding="utf-8", errors="ignore")
        text = normalize_whitespace(raw)
        source = f.name
        chunks.extend(
            chunk_text(
                source=source,
                text=text,
                max_chunk_chars=settings.max_chunk_chars,
                overlap_chars=settings.chunk_overlap_chars,
            )
        )

    return chunks

