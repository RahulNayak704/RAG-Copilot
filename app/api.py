from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from .answerer import draft_answer
from .guardrails import apply_guardrails
from .ingest import load_chunks_from_path
from .schemas import HealthResponse, IngestRequest, QueryRequest, QueryResponse
from .store import STATE

app = FastAPI(
    title="RAG Support Copilot",
    version="0.1.0",
    description="Local RAG copilot with citations, guardrails, and a lightweight eval harness.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/stats")
def stats() -> dict:
    return {
        "chunks": STATE.index.size,
        "index_path": str(STATE.settings.index_path),
        "data_dir": str(STATE.settings.data_dir),
    }


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    try:
        chunks = load_chunks_from_path(settings=STATE.settings, path=req.path, glob=req.glob)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if not chunks:
        raise HTTPException(status_code=400, detail="No .txt/.md files found to ingest (or they were empty).")

    STATE.index.build(chunks)
    STATE.index.save(STATE.settings.index_path)

    sources = sorted({c.source for c in chunks})
    return {"ingested_files": len(sources), "chunks": len(chunks), "sources": sources}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if STATE.index.size == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Call /ingest first.")

    results = STATE.index.search(req.question, k=req.k)
    contexts = [r.chunk.text for r in results]

    raw_answer = draft_answer(question=req.question, contexts=contexts)
    snippets = [c[:240].replace("\n", " ").strip() for c in contexts]
    masked_answer, masked_snippets, guards = apply_guardrails(
        question=req.question, answer=raw_answer, snippets=snippets
    )

    citations = []
    for i, r in enumerate(results):
        citations.append(
            {
                "id": i + 1,
                "source": r.chunk.source,
                "chunk_id": r.chunk.chunk_id,
                "snippet": masked_snippets[i] if i < len(masked_snippets) else snippets[i],
                "score": r.score,
            }
        )

    return QueryResponse(answer=masked_answer, citations=citations, guardrails=guards.__dict__)


@app.post("/reset")
def reset() -> dict:
    # Clear in-memory
    STATE.index.build([])
    # Clear on disk
    p: Path = STATE.settings.index_path
    if p.exists():
        p.unlink()
    return {"ok": True}


def main() -> None:
    import uvicorn

    uvicorn.run("app.api:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()

