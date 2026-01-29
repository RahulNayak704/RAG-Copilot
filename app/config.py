from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    index_path: Path
    default_k: int = 4
    max_chunk_chars: int = 900
    chunk_overlap_chars: int = 150


def get_settings() -> Settings:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    return Settings(
        project_root=project_root,
        data_dir=data_dir,
        index_path=data_dir / "index.json",
    )

