from __future__ import annotations

from dataclasses import dataclass

from .bm25_index import BM25Index
from .config import Settings, get_settings


@dataclass
class AppState:
    settings: Settings
    index: BM25Index


def load_state() -> AppState:
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    index = BM25Index.load(settings.index_path)
    return AppState(settings=settings, index=index)


STATE = load_state()

