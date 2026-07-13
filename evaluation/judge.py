"""Layer 7 — LLM-as-judge generation metrics: Faithfulness + Answer Relevancy.

These reuse Layer 6's pluggable LLM client (get_llm_client) — for real
evaluation that means DeepSeek. Both build a judging prompt, get a JSON verdict,
and reduce it to a 0-1 score.

  Faithfulness    — is every claim in the answer supported by the context?
                    score = supported_claims / total_claims
  Answer Relevancy — does the answer actually address the question?
                    score = LLM's 0-1 relevance judgment

Kept separate from metrics.py (pure Hit Rate/MRR calculations) so the
LLM-dependent code stays isolated and unit tests can mock the client.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.chain import _strip_code_fences
from generation.llm import LLMClient
from models import RetrievedContext
from observability.logger import get_layer_logger

logger = get_layer_logger("layer7_judge")


_FAITHFULNESS_SYSTEM = """You are a strict evaluator checking whether an answer is faithful to its source context.

Break the ANSWER into individual factual claims. For each claim, decide whether it is
directly supported by the CONTEXT (not by outside knowledge).

Return ONLY a JSON object (no markdown, no code fences):
{
  "total_claims": <integer, number of factual claims in the answer>,
  "supported_claims": <integer, how many are supported by the context>
}
A claim about a financial figure is "supported" only if that figure appears in the context."""


_RELEVANCY_SYSTEM = """You are a strict evaluator judging whether an answer addresses the question asked.

Ignore whether the answer is factually correct — judge ONLY relevance: does it directly
respond to what was asked, or is it off-topic, vague, or answering a different question?

Return ONLY a JSON object (no markdown, no code fences):
{
  "score": <float between 0.0 and 1.0, where 1.0 = perfectly on-topic, 0.0 = irrelevant>
}"""


def _judge_json(llm_client: LLMClient, messages: list[dict]) -> dict | None:
    """Call the judge LLM and parse its JSON verdict; None on failure."""
    try:
        raw = llm_client.complete(messages)
        return json.loads(_strip_code_fences(raw))
    except Exception as exc:  # parse or API error
        logger.error("Judge call/parse failed: %s", exc)
        return None


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def judge_faithfulness(
    answer: str,
    contexts: list[RetrievedContext],
    llm_client: LLMClient,
) -> float:
    """Fraction of the answer's claims that are supported by the context (0-1).

    A refusal / claim-free answer (total_claims == 0) scores 1.0 — it makes no
    unsupported assertion, so there is nothing unfaithful.
    """
    if not answer.strip():
        return 0.0

    context_text = "\n\n".join(ctx.chunk.content for ctx in contexts)
    messages = [
        {"role": "system", "content": _FAITHFULNESS_SYSTEM},
        {"role": "user", "content": f"CONTEXT:\n{context_text}\n\nANSWER:\n{answer}\n\nReturn the JSON now."},
    ]

    parsed = _judge_json(llm_client, messages)
    if parsed is None:
        return 0.0

    total = int(parsed.get("total_claims", 0) or 0)
    supported = int(parsed.get("supported_claims", 0) or 0)
    if total <= 0:
        return 1.0  # no factual claims → vacuously faithful
    return _clamp01(supported / total)


def judge_answer_relevancy(
    question: str,
    answer: str,
    llm_client: LLMClient,
) -> float:
    """How well the answer addresses the question (0-1), ignoring correctness."""
    if not answer.strip():
        return 0.0

    messages = [
        {"role": "system", "content": _RELEVANCY_SYSTEM},
        {"role": "user", "content": f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nReturn the JSON now."},
    ]

    parsed = _judge_json(llm_client, messages)
    if parsed is None:
        return 0.0
    return _clamp01(parsed.get("score", 0.0))