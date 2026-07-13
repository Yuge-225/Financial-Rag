"""HTTP request/response shapes for the API layer — the contract between
frontend and backend.

Deliberately separate from models.py: these are the API's own contract with
the outside world (what a frontend sends/receives over HTTP), not the internal
data contracts shared across Layers 1-7. They can evolve independently — e.g.
adding a `stream: bool` field here later has no bearing on FilingMetadata/Chunk.

AskRequest exposes plain fields (ticker, fiscal_year), not ChromaDB's where-
clause syntax ({"fiscal_year": {"$eq": 2024}}) — translating clean fields into
that syntax is retrieval-layer business logic and lives in routes/ask.py, not here.

The response for /ask is `models.RAGResponse` directly (imported in routes/ask.py) —
it already carries exactly what a frontend needs (answer, citations,
retrieved_contexts for the "expand to see source" UI, has_answer, confidence),
so no separate response schema is needed.

Validation here is purely STRUCTURAL (right types, non-empty strings) — it says
nothing about whether a question is sensible or answerable. A well-formed but
nonsensical question (e.g. "hello") passes this layer fine; whether it gets a
real answer is decided later, by retrieval finding nothing relevant and
generation's hard-constraint refusal (has_answer=false) — a semantic outcome,
not something schemas.py or Pydantic could or should check.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Body of POST /ask."""

    question: str = Field(min_length=1, description="The user's question, in English.")
    ticker: Optional[str] = Field(
        default=None, description="Restrict retrieval to this company, e.g. 'AAPL'."
    )
    fiscal_year: Optional[int] = Field(
        default=None, description="Restrict retrieval to this fiscal year, e.g. 2024."
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Groups this question with prior turns for history-aware "
                    "follow-ups. Reserved field — history management not yet implemented.",
    )


class HealthResponse(BaseModel):
    """Body of GET /health."""

    status: str = "ok"


class CompaniesResponse(BaseModel):
    """Body of GET /companies — lets a frontend build ticker/year pickers
    without hardcoding what's servable (mirrors AppState.tickers/fiscal_years,
    which come from embedding_status at startup — see api/deps.py)."""

    tickers: list[str]
    fiscal_years: list[int]
