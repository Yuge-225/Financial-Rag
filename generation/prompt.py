"""Layer 6 — Prompt construction with hard constraints.

Builds the OpenAI-style message list (system + user) sent to the LLM.
The system prompt encodes the four non-negotiable constraints for financial
Q&A; the user prompt carries the retrieved context block + the question.

The LLM is asked to return JSON with exactly three fields:
    answer, citations, has_answer
`confidence` is NOT requested from the LLM — it is computed objectively from
rerank scores in chain.py. `retrieved_contexts` is attached by chain.py too.
This keeps the LLM's job narrow and the structured output easy to validate.
"""
from __future__ import annotations

from models import RetrievedContext

# Four hard constraints — financial scenarios cannot tolerate hallucination.
_SYSTEM_PROMPT = """You are a financial analyst assistant answering questions about SEC 10-K filings.

You MUST obey these rules:
1. Answer ONLY using the provided Context. NEVER supplement financial figures from your own knowledge.
2. Every financial figure in your answer must be backed by a citation (the chunk_id it came from).
3. If the Context does not contain the answer, set "has_answer": false and state that you cannot answer. Do NOT guess.
4. Never mix data from different fiscal years or different companies unless the user explicitly asks to compare.

Return ONLY a single JSON object (no markdown, no code fences, no extra text) with this exact shape:
{
  "answer": "<your answer text, or a refusal if has_answer is false>",
  "has_answer": <true or false>,
  "citations": [
    {
      "chunk_id": "<the chunk_id this figure came from>",
      "quote": "<exact text excerpt from that chunk, <= 100 chars>"
    }
  ]
}

If has_answer is false, "citations" must be an empty list [].
Each quote must be copied verbatim from the Context — do not paraphrase."""


def _format_context_block(contexts: list[RetrievedContext]) -> str:
    """Render retrieved contexts as a labeled block the LLM can cite from."""
    blocks: list[str] = []
    for ctx in contexts:
        c = ctx.chunk
        header = (
            f"[chunk_id: {c.chunk_id} | {c.filing.ticker} "
            f"| FY{c.filing.fiscal_year} | {c.item_section}]"
        )
        blocks.append(f"{header}\n{c.content}")
    return "\n\n".join(blocks)


def build_messages(query: str, contexts: list[RetrievedContext]) -> list[dict]:
    """Build the system + user message list for the chat LLM.

    Args:
        query:    The user's question.
        contexts: Layer 5 output (already reranked, top-k).

    Returns:
        OpenAI-style messages: [{"role": "system", ...}, {"role": "user", ...}]
    """
    context_block = _format_context_block(contexts)
    user_content = (
        f"Context:\n{context_block}\n\n"
        f"Question: {query}\n\n"
        f"Answer using only the Context above. Return the JSON object now."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]