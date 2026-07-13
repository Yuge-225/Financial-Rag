"""Layer 6 — RAG generation chain (main entry point).

`generate()` turns Layer 5's `list[RetrievedContext]` into a structured
`RAGResponse`:

    1. Guard: empty context → refuse without calling the LLM
    2. Build the constrained prompt (prompt.py)
    3. Call the LLM, parse JSON, retry on malformed output (llm.py)
    4. Enrich the LLM's {chunk_id, quote} citations into full Citation objects
       (drop any chunk_id the LLM invented that isn't in the context)
    5. Compute confidence objectively from rerank scores
    6. Run hallucination detection → downgrade confidence if figures don't trace
    7. Assemble RAGResponse, keeping retrieved_contexts for Layer 7

Confidence thresholds (top-1 rerank_score): >0.9 high, 0.7-0.9 medium, else low.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings, settings as default_settings
from generation.llm import LLMClient, get_llm_client
from generation.prompt import build_messages
from generation.validator import detect_hallucination
from models import Citation, RAGResponse, RetrievedContext
from observability.logger import get_layer_logger

logger = get_layer_logger("layer6_chain")

_REFUSAL_TEXT = "I cannot answer this question based on the available documents."

_CONFIDENCE_ORDER = ["low", "medium", "high"]


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers some models add around JSON."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1] if "\n" in t else t
        t = t.rsplit("```", 1)[0] if "```" in t else t
    return t.strip()


def _call_with_retry(
    llm_client: LLMClient,
    messages: list[dict],
    max_retries: int,
) -> Optional[dict]:
    """Call the LLM and parse JSON, retrying on malformed output.

    Returns the parsed dict, or None if every attempt failed.
    """
    for attempt in range(max_retries + 1):
        try:
            raw = llm_client.complete(messages)
            return json.loads(_strip_code_fences(raw))
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("LLM JSON parse failed (attempt %d): %s", attempt + 1, exc)
        except Exception as exc:  # network / API error
            logger.error("LLM call failed (attempt %d): %s", attempt + 1, exc)
    return None


def _confidence_from_scores(contexts: list[RetrievedContext]) -> str:
    """Map the top-1 rerank score to a confidence label."""
    if not contexts or contexts[0].rerank_score is None:
        return "low"
    top = contexts[0].rerank_score
    if top > 0.9:
        return "high"
    if top >= 0.7:
        return "medium"
    return "low"


def _downgrade(confidence: str) -> str:
    """Drop confidence by one level (high→medium→low; low stays low)."""
    idx = _CONFIDENCE_ORDER.index(confidence)
    return _CONFIDENCE_ORDER[max(0, idx - 1)]


def _build_citations(
    raw_citations: list,
    contexts: list[RetrievedContext],
) -> list[Citation]:
    """Enrich LLM {chunk_id, quote} into full Citation objects.

    Citations referencing a chunk_id not present in the context are dropped —
    the LLM cannot cite a source it was not given (a hallucination guard).
    """
    by_id = {ctx.chunk.chunk_id: ctx.chunk for ctx in contexts}
    citations: list[Citation] = []
    for rc in raw_citations:
        if not isinstance(rc, dict):
            continue
        chunk_id = rc.get("chunk_id")
        chunk = by_id.get(chunk_id)
        if chunk is None:
            logger.warning("Dropping citation for unknown chunk_id: %r", chunk_id)
            continue
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                ticker=chunk.filing.ticker,
                fiscal_year=chunk.filing.fiscal_year,
                item_section=chunk.item_section,
                page=chunk.page_start,
                quote=(rc.get("quote") or "")[:100],
            )
        )
    return citations


def _refusal(contexts: list[RetrievedContext], text: str = _REFUSAL_TEXT) -> RAGResponse:
    """Build a safe refusal response (has_answer=False, no citations)."""
    return RAGResponse(
        answer=text,
        citations=[],
        retrieved_contexts=contexts,
        has_answer=False,
        confidence="low",
    )


def generate(
    query: str,
    contexts: list[RetrievedContext],
    llm_client: Optional[LLMClient] = None,
    settings: Settings = default_settings,
) -> RAGResponse:
    """Generate a structured answer from retrieved contexts.

    Args:
        query:      The user question.
        contexts:   Layer 5 output (reranked, top-k). Empty → immediate refusal.
        llm_client: Injected client; if None, one is built from `settings`.
        settings:   Config (provider, model, retries).

    Returns:
        RAGResponse with answer, citations, retrieved_contexts, has_answer, confidence.
    """
    # Step 1: no context → refuse without spending an LLM call
    if not contexts:
        logger.info("No contexts provided — returning refusal")
        return _refusal(contexts)

    if llm_client is None:
        llm_client = get_llm_client(settings)

    # Steps 2-3: prompt → LLM → parsed JSON (with retry)
    messages = build_messages(query, contexts)
    parsed = _call_with_retry(llm_client, messages, settings.llm_max_retries)
    if parsed is None:
        logger.error("LLM produced no valid response — returning refusal")
        return _refusal(contexts)

    answer_text = str(parsed.get("answer", "")).strip()
    has_answer = bool(parsed.get("has_answer", False))

    # LLM declared it cannot answer → honor the refusal, force empty citations
    if not has_answer:
        return RAGResponse(
            answer=answer_text or _REFUSAL_TEXT,
            citations=[],
            retrieved_contexts=contexts,
            has_answer=False,
            confidence=_confidence_from_scores(contexts),
        )

    # Steps 4-6: citations + confidence + hallucination downgrade
    citations = _build_citations(parsed.get("citations", []), contexts)
    confidence = _confidence_from_scores(contexts)

    validation = detect_hallucination(answer_text, contexts)
    if not validation.is_grounded:
        downgraded = _downgrade(confidence)
        logger.warning(
            "Ungrounded figures %s — confidence %s → %s",
            validation.unverified_figures, confidence, downgraded,
        )
        confidence = downgraded

    return RAGResponse(
        answer=answer_text,
        citations=citations,
        retrieved_contexts=contexts,
        has_answer=True,
        confidence=confidence,
    )