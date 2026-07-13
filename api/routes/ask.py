"""The /ask endpoint: orchestrates a single question through retrieve() + generate().

Everything here is thin glue — pull already-loaded resources from AppState,
translate clean request fields (ticker, fiscal_year) into ChromaDB's where-
clause syntax, call retrieve() then generate(), return the result. All actual
retrieval/generation logic lives in retrieval/ and generation/; this file does
not reimplement any of it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from api.deps import AppState, get_app_state
from api.schemas import AskRequest
from config import settings as default_settings
from generation.chain import generate
from models import RAGResponse
from observability.logger import get_layer_logger
from retrieval.retriever import retrieve

logger = get_layer_logger("api_routes_ask")

router = APIRouter()


def build_filters(ticker: Optional[str], fiscal_year: Optional[int]) -> Optional[dict[str, Any]]:
    """Translate clean API fields into ChromaDB's where-clause syntax.

    The frontend / AskRequest never see ChromaDB's {"$eq": ...} syntax — that's
    an internal storage detail. Translating it here (not in schemas.py) means
    swapping vector stores later would not change the API contract.
    """
    conditions: list[dict[str, Any]] = []
    if ticker:
        conditions.append({"ticker": {"$eq": ticker}})
    if fiscal_year:
        conditions.append({"fiscal_year": {"$eq": fiscal_year}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _safe_refusal() -> RAGResponse:
    """Fallback for unexpected pipeline failures (e.g. ChromaDB unreachable).

    generate() already returns a safe refusal for its own internal failures
    (malformed LLM output, empty context) — this is a second, outer layer for
    failures in retrieve() itself, so a broken dependency never surfaces as a
    raw 500 to the user.
    """
    return RAGResponse(
        answer="Something went wrong answering this question. Please try again.",
        citations=[],
        retrieved_contexts=[],
        has_answer=False,
        confidence="low",
    )


@router.post("/ask", response_model=RAGResponse)
def ask(req: AskRequest, state: AppState = Depends(get_app_state)) -> RAGResponse:
    filters = build_filters(req.ticker, req.fiscal_year)

    try:
        contexts = retrieve(
            req.question,
            state.collection,
            state.embed_model,
            state.bm25_index,
            state.rerank_model,
            state.chunk_store,
            filters=filters,
            top_k_stage1=default_settings.retrieval_top_k_first,
            top_k_final=default_settings.retrieval_top_k_final,
        )
        return generate(req.question, contexts, llm_client=state.llm_client, settings=default_settings)
    except Exception:
        logger.error("Unhandled error in /ask for question=%.60s", req.question, exc_info=True)
        return _safe_refusal()