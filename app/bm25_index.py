from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .text_utils import Chunk, tokenize


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class BM25Index:
    """
    Minimal BM25 index over text chunks.

    - Designed for small/medium local corpora (portfolio project).
    - Persisted as JSON to keep setup friction close to zero.
    """

    def __init__(self, *, k1: float = 1.2, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.chunks: list[Chunk] = []
        self._tfs: list[dict[str, int]] = []
        self._doc_len: list[int] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._tfs = []
        self._doc_len = []
        self._df = {}

        for ch in chunks:
            tf: dict[str, int] = {}
            for tok in tokenize(ch.text):
                tf[tok] = tf.get(tok, 0) + 1
            self._tfs.append(tf)
            dl = sum(tf.values())
            self._doc_len.append(dl)
            for term in tf.keys():
                self._df[term] = self._df.get(term, 0) + 1

        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._df.get(term, 0)
        # Standard BM25 idf with +1 to avoid negative values for very frequent terms.
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, *, k: int = 4) -> list[SearchResult]:
        if not self.chunks:
            return []

        q_terms = tokenize(query)
        if not q_terms:
            return []

        scores: list[float] = [0.0] * len(self.chunks)
        avgdl = self._avgdl or 1.0

        for term in q_terms:
            idf = self._idf(term)
            for i, tf in enumerate(self._tfs):
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                dl = self._doc_len[i] or 1
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[i] += idf * (f * (self.k1 + 1.0)) / denom

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[SearchResult] = []
        for i in ranked[: max(1, k)]:
            if scores[i] <= 0:
                continue
            results.append(SearchResult(chunk=self.chunks[i], score=float(scores[i])))
        return results

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "avgdl": self._avgdl,
            "chunks": [{"chunk_id": c.chunk_id, "source": c.source, "text": c.text} for c in self.chunks],
            "tfs": self._tfs,
            "doc_len": self._doc_len,
            "df": self._df,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BM25Index":
        idx = cls(k1=float(d.get("k1", 1.2)), b=float(d.get("b", 0.75)))
        idx.chunks = [Chunk(**c) for c in d.get("chunks", [])]
        idx._tfs = [{str(k): int(v) for k, v in tf.items()} for tf in d.get("tfs", [])]
        idx._doc_len = [int(x) for x in d.get("doc_len", [])]
        idx._df = {str(k): int(v) for k, v in d.get("df", {}).items()}
        idx._avgdl = float(d.get("avgdl", 0.0))
        return idx

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

