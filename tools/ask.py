"""Interactive end-to-end Q&A — run one question through the full pipeline.

Usage (from project root, in .venv):
    .venv/bin/python -m tools.ask "What was Apple's net income in fiscal 2024?"

Runs Layer 5 (retrieve) → Layer 6 (generate) and pretty-prints the RAGResponse.
No ground truth needed — this is for SEEing the system answer, not scoring it.

First run downloads BGE-Reranker-Large (~1.3 GB) into models/ — subsequent runs
are fast. Requires DEEPSEEK_API_KEY in .env.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.dataset import EvalCase
from evaluation.runner import build_live_pipeline


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m tools.ask "your question here"')
        sys.exit(1)

    question = sys.argv[1]
    filters = None  # pass None; add {"fiscal_year": {"$eq": 2024}} to scope if desired

    print(f"\nQuestion: {question}\n")
    print("Loading models + stores (first run downloads the reranker)...\n")

    pipeline_fn = build_live_pipeline(
        tickers=["AAPL"],
        fiscal_years=[2020, 2021, 2022, 2023, 2024],
    )

    response = pipeline_fn(EvalCase(question=question, filters=filters))

    print("=" * 70)
    print(f"has_answer : {response.has_answer}")
    print(f"confidence : {response.confidence}")
    print("-" * 70)
    print(f"ANSWER:\n{response.answer}")
    print("-" * 70)
    if response.citations:
        print("CITATIONS:")
        for i, c in enumerate(response.citations, start=1):
            print(f"  [{i}] {c.chunk_id} | {c.ticker} FY{c.fiscal_year} {c.item_section}")
            print(f"      \"{c.quote}\"")
    else:
        print("CITATIONS: (none)")
    print("-" * 70)
    print("RETRIEVED (top-k, what the answer was based on):")
    for i, ctx in enumerate(response.retrieved_contexts, start=1):
        preview = ctx.chunk.content[:80].replace("\n", " ")
        print(f"  {i}. {ctx.chunk.chunk_id} (rerank={ctx.rerank_score:.3f}) {preview}...")
    print("=" * 70)


if __name__ == "__main__":
    main()
