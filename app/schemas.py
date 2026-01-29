from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    path: str = Field(..., description="Folder path containing .txt/.md documents to ingest")
    glob: str = Field("**/*", description="Glob pattern under path")


class Citation(BaseModel):
    id: int
    source: str
    chunk_id: str
    snippet: str
    score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    k: int = Field(4, ge=1, le=10)


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    guardrails: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok"]

