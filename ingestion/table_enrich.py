"""Layer 3.5: Table enrichment (Contextual Retrieval for tables).

Raw markdown tables are grids of pipes and numbers with no prose, so both the
embedder and the reranker score them far below narrative text — financial
figures become unfindable (see BUG-006 remaining issue). Fix: prepend a short
LLM-generated natural-language description (statement type, company, fiscal
year, key line items + values) to each table chunk's content.

This is Anthropic's "Contextual Retrieval" applied to tables. Because we modify
the chunk CONTENT in place, Layer 4 (embed), BM25, and the retriever need NO
changes — they all read `content`, which now leads with the description:

    content = "<description>\n\n<original table markdown>"

Both stages benefit (description embeds/reranks well) and the LLM still receives
the full-precision table. Idempotent: a chunk with `table_description` set is
skipped, so re-runs are safe.

Run: .venv/bin/python -m ingestion.table_enrich
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.chain import _strip_code_fences
from generation.llm import LLMClient
from observability.logger import get_layer_logger

logger = get_layer_logger("layer3_5_table_enrich")

CHUNKS_DIR = Path("data/chunks")

_ENRICH_SYSTEM = """You describe a financial 10-K table in natural language so a search engine can find it.

Write 1-3 concise, factual sentences stating:
- what the table is (e.g. consolidated statement of operations, balance sheet, cash flow statement, segment information, share repurchases, debt maturities)
- the company and the fiscal year
- the most important line items and their values

Return ONLY a JSON object: {"description": "..."}"""


def _build_messages(chunk: dict) -> list[dict]:
    f = chunk["filing"]
    user = (
        f"Company: {f['ticker']}   Fiscal year: {f['fiscal_year']}   Section: {chunk['item_section']}\n\n"
        f"TABLE:\n{chunk['content']}\n\nReturn the JSON description now."
    )
    return [
        {"role": "system", "content": _ENRICH_SYSTEM},
        {"role": "user", "content": user},
    ]


def describe_table(chunk: dict, llm_client: LLMClient) -> Optional[str]:
    """Generate a natural-language description of a table chunk; None on failure."""
    try:
        raw = llm_client.complete(_build_messages(chunk))
        parsed = json.loads(_strip_code_fences(raw))
        desc = str(parsed.get("description", "")).strip()
        return desc or None
    except Exception as exc:
        logger.warning("describe_table failed for %s: %s", chunk.get("chunk_id"), exc)
        return None


def enrich_chunk(chunk: dict, llm_client: LLMClient) -> bool:
    """Enrich one table chunk in place. Returns True if it was modified.

    Skips non-tables and already-enriched tables (idempotent).
    """
    if chunk.get("chunk_type") != "table":
        return False
    if chunk.get("table_description"):
        return False  # already enriched

    desc = describe_table(chunk, llm_client)
    if not desc:
        return False

    chunk["table_description"] = desc
    chunk["content"] = f"{desc}\n\n{chunk['content']}"
    return True


def enrich_filing(chunks_path: Path, llm_client: LLMClient) -> int:
    """Enrich all table chunks in one chunks.json; save if changed. Returns count."""
    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    enriched = 0
    for chunk in data.get("chunks", []):
        if enrich_chunk(chunk, llm_client):
            enriched += 1
    if enriched:
        chunks_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return enriched


def enrich_all(
    llm_client: LLMClient,
    chunks_dir: Path = CHUNKS_DIR,
    tickers: Optional[list[str]] = None,
    fiscal_years: Optional[list[int]] = None,
) -> int:
    """Enrich every filing's tables. Returns total tables enriched."""
    total = 0
    for path in sorted(chunks_dir.glob("*/*/chunks.json")):
        ticker = path.parent.parent.name
        try:
            year = int(path.parent.name)
        except ValueError:
            continue
        if tickers and ticker not in tickers:
            continue
        if fiscal_years and year not in fiscal_years:
            continue
        n = enrich_filing(path, llm_client)
        logger.info("%s %s: enriched %d tables", ticker, year, n)
        total += n
    logger.info("Table enrichment done: %d tables total", total)
    return total


def main() -> None:
    from config import settings
    from generation.llm import get_llm_client

    client = get_llm_client(settings)
    total = enrich_all(
        client,
        tickers=["AAPL"],
        fiscal_years=[2020, 2021, 2022, 2023, 2024],
    )
    print(f"Enriched {total} tables. Next: re-embed (reset embedding_status + wipe chroma + embed_all).")


if __name__ == "__main__":
    main()
