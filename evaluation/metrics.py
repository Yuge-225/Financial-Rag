"""Layer 7 — Evaluation metrics.

Two families:
  1. Retrieval metrics (pure calculation, no LLM): Hit Rate@k, MRR.
     They ask "did retrieval surface the ground-truth chunk, and how high?"
  2. Generation metrics (LLM-as-judge): Faithfulness, Answer Relevancy.
     They ask "is the answer grounded in context, and does it address the question?"

Critical rule (dev manual = Fatal): metrics are computed from the
`RAGResponse.retrieved_contexts` the system ACTUALLY used — never re-retrieve.

The ground-truth chunk_id in the test set must be a PARENT chunk_id, because
Layer 5's retrieve() returns parent chunks (not the child chunks it matched on).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import RAGResponse, RetrievedContext


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def retrieved_ids(contexts: list[RetrievedContext]) -> list[str]:
    """Extract the ranked chunk_ids from a list of RetrievedContext.

    Order is preserved — contexts are already sorted best-first by Layer 5,
    so index 0 is rank 1.
    """
    return [ctx.chunk.chunk_id for ctx in contexts]


# ---------------------------------------------------------------------------
# 1. Retrieval metrics — per question
# ---------------------------------------------------------------------------

def hit_at_k(ground_truth_id: str, ranked_ids: list[str], k: int = 5) -> float:
    """1.0 if the ground-truth chunk is within the top-k, else 0.0.

    Binary and position-agnostic: rank 1 and rank k score the same.
    """
    return 1.0 if ground_truth_id in ranked_ids[:k] else 0.0


def reciprocal_rank(ground_truth_id: str, ranked_ids: list[str]) -> float:
    """1 / rank of the ground-truth chunk (rank is 1-based); 0.0 if absent.

    rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.333, not found -> 0.0.
    Rewards ranking the correct chunk near the top.
    """
    for index, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id == ground_truth_id:
            return 1.0 / index
    return 0.0


# ---------------------------------------------------------------------------
# 2. Retrieval metrics — aggregate over a test set
# ---------------------------------------------------------------------------

def hit_rate_at_k(
    ground_truths: list[str],
    ranked_lists: list[list[str]],
    k: int = 5,
) -> float:
    """Mean Hit Rate@k over all questions (fraction with a top-k hit).

    Args:
        ground_truths: ground-truth chunk_id per question.
        ranked_lists:  the retrieved chunk_ids per question (same order/length).
    """
    if not ground_truths:
        return 0.0
    hits = [
        hit_at_k(gt, ranked, k)
        for gt, ranked in zip(ground_truths, ranked_lists)
    ]
    return sum(hits) / len(hits)


def mrr(
    ground_truths: list[str],
    ranked_lists: list[list[str]],
) -> float:
    """Mean Reciprocal Rank over all questions."""
    if not ground_truths:
        return 0.0
    rrs = [
        reciprocal_rank(gt, ranked)
        for gt, ranked in zip(ground_truths, ranked_lists)
    ]
    return sum(rrs) / len(rrs)


# ---------------------------------------------------------------------------
# Answer correctness (numeric) — the hard metric for financial figures
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\$?\d[\d,]*\.?\d*")


def _digit_cores(text: str) -> list[str]:
    """Digit-only cores of the numeric tokens in `text` (>= 2 digits)."""
    cores = []
    for tok in _NUM_RE.findall(text):
        d = re.sub(r"[^0-9]", "", tok)
        if len(d) >= 2:
            cores.append(d)
    return cores


def numeric_answer_correct(generated: str, reference: str) -> Optional[float]:
    """1.0 if every numeric figure in `reference` appears in `generated`, else 0.0.

    Returns None when the reference has no numeric figure (a narrative answer) —
    numeric exact-match doesn't apply; use Faithfulness/Relevancy for those.
    Conservative like the hallucination validator: a reformatted unit
    ("$45.68 billion" vs "$45,680 million") counts as a miss.
    """
    ref_nums = _digit_cores(reference)
    if not ref_nums:
        return None
    gen_digits = re.sub(r"[^0-9]", "", generated)
    return 1.0 if all(n in gen_digits for n in ref_nums) else 0.0


# ---------------------------------------------------------------------------
# Convenience: compute retrieval metrics straight from RAGResponses
# ---------------------------------------------------------------------------

def retrieval_metrics_from_responses(
    ground_truths: list[str],
    responses: list[RAGResponse],
    k: int = 5,
) -> dict[str, float]:
    """Compute Hit Rate@k and MRR from the responses' retrieved_contexts.

    Uses the context each response ACTUALLY retrieved (never re-retrieves).
    """
    ranked_lists = [retrieved_ids(r.retrieved_contexts) for r in responses]
    return {
        f"hit_rate@{k}": hit_rate_at_k(ground_truths, ranked_lists, k),
        "mrr": mrr(ground_truths, ranked_lists),
    }