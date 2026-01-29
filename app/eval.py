from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .answerer import draft_answer
from .bm25_index import BM25Index
from .config import get_settings
from .guardrails import apply_guardrails


@dataclass(frozen=True)
class EvalExample:
    question: str
    must_include: list[str]
    must_cite_sources: list[str]


def load_eval_dataset(path: Path) -> list[EvalExample]:
    examples: list[EvalExample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        examples.append(
            EvalExample(
                question=str(obj["question"]),
                must_include=[str(x).lower() for x in obj.get("must_include", [])],
                must_cite_sources=[str(x) for x in obj.get("must_cite_sources", [])],
            )
        )
    return examples


def main() -> None:
    ap = argparse.ArgumentParser(description="Lightweight RAG evaluation harness (no external deps).")
    ap.add_argument("--dataset", required=True, help="Path to a .jsonl dataset")
    ap.add_argument("--k", type=int, default=4, help="Top-k retrieval")
    args = ap.parse_args()

    settings = get_settings()
    idx = BM25Index.load(settings.index_path)
    if idx.size == 0:
        raise SystemExit(f"Index is empty. Run ingestion first. Expected index at: {settings.index_path}")

    dataset_path = Path(args.dataset).expanduser().resolve()
    examples = load_eval_dataset(dataset_path)
    if not examples:
        raise SystemExit("Dataset is empty.")

    n = len(examples)
    include_ok = 0
    cite_ok = 0
    any_hit = 0

    for ex in examples:
        results = idx.search(ex.question, k=args.k)
        contexts = [r.chunk.text for r in results]
        raw_answer = draft_answer(question=ex.question, contexts=contexts)
        snippets = [c[:240].replace("\n", " ").strip() for c in contexts]
        answer, _, _ = apply_guardrails(question=ex.question, answer=raw_answer, snippets=snippets)

        a_lower = answer.lower()
        if ex.must_include:
            if all(s in a_lower for s in ex.must_include):
                include_ok += 1
        else:
            include_ok += 1

        sources = [r.chunk.source for r in results]
        if ex.must_cite_sources:
            if any(s in sources for s in ex.must_cite_sources):
                cite_ok += 1
        else:
            cite_ok += 1

        if results:
            any_hit += 1

    def pct(x: int) -> float:
        return (100.0 * x / n) if n else 0.0

    print("Eval summary")
    print(f"- examples: {n}")
    print(f"- retrieval_any_hit@{args.k}: {any_hit}/{n} ({pct(any_hit):.1f}%)")
    print(f"- must_include_pass: {include_ok}/{n} ({pct(include_ok):.1f}%)")
    print(f"- must_cite_sources_pass: {cite_ok}/{n} ({pct(cite_ok):.1f}%)")


if __name__ == "__main__":
    main()

