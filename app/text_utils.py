from __future__ import annotations

import re
from dataclasses import dataclass


_WORD_RE = re.compile(r"[a-z0-9]+")

# Tiny stopword list (kept small on purpose; you can expand later).
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "the",
    "their",
    "they",
    "this",
    "to",
    "was",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "you",
    "your",
}


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    tokens = _WORD_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    text: str


def chunk_text(
    *,
    source: str,
    text: str,
    max_chunk_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    text = normalize_whitespace(text)
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    i = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chunk_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(Chunk(chunk_id=f"{source}::chunk{i}", source=source, text=chunk))
            i += 1
        if end >= n:
            break
        start = max(0, end - overlap_chars)

    return chunks

