from __future__ import annotations

import re

from .text_utils import tokenize


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _best_sentence(text: str, query: str) -> str:
    q = set(tokenize(query))
    if not q:
        return text.strip()

    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    if not sentences:
        return text.strip()

    best = sentences[0]
    best_score = -1
    for s in sentences:
        toks = set(tokenize(s))
        score = len(q.intersection(toks))
        if score > best_score:
            best = s
            best_score = score
    return best


def draft_answer(*, question: str, contexts: list[str]) -> str:
    """
    Deterministic "answer" generator (no external LLM).

    We extract the most relevant sentence from each retrieved chunk and present it
    as a compact response with citations handled by the API layer.
    """
    if not contexts:
        return (
            "I couldn't find anything in the ingested documents that answers your question. "
            "Try ingesting more docs or rephrasing the question."
        )

    lines: list[str] = []
    lines.append("Answer (from the documents):")
    for ctx in contexts[:4]:
        sent = _best_sentence(ctx, question)
        lines.append(f"- {sent}")
    return "\n".join(lines)

