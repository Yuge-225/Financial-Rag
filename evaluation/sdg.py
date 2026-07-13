"""Layer 7 — Synthetic Data Generation (SDG) for the evaluation test set.

Instead of hand-writing questions and manually hunting for the gold chunk, we
invert the process: sample a chunk we already know, then ask the LLM to write a
question answerable ONLY from it. The source chunk auto-becomes the
ground-truth — no manual labeling.

Sampling targets the units the retriever RETURNS (so gold matches what Hit
Rate/MRR score), which are:
  - table chunks          → numeric questions,  answer_location = "table"
  - text PARENT chunks     → narrative questions, answer_location = "narrative"

Negatives are built by mutating positives (year → out-of-range, company →
one absent from the corpus) so the system must refuse.

The gold chunk_id is STABLE across the table-enrichment A/B (a table's own id
before enrichment == its parent id after), so before/after reports compare fairly.

Run: .venv/bin/python -m evaluation.sdg   (writes evaluation/eval_dataset.json)
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.dataset import EvalCase
from generation.chain import _strip_code_fences
from generation.llm import LLMClient
from observability.logger import get_layer_logger

logger = get_layer_logger("layer7_sdg")

CHUNKS_DIR = Path("data/chunks")

_TABLE_SYSTEM = """You write ONE evaluation question about a financial 10-K TABLE.

Rules:
- The question must be answerable using ONLY this table, and must ask for a specific numeric figure (e.g. net income, total net sales, R&D expense) for a specific fiscal year.
- The reference answer must state that figure exactly as it appears in the table, with its unit.
- Name the company and the fiscal year explicitly in the question.

Return ONLY a JSON object: {"question": "...", "reference_answer": "..."}"""

_NARRATIVE_SYSTEM = """You write ONE evaluation question about a passage from a financial 10-K.

Rules:
- The question must be answerable using ONLY this passage.
- Prefer a concrete, factual question over a vague one.
- Name the company and (if present) the fiscal year in the question.

Return ONLY a JSON object: {"question": "...", "reference_answer": "..."}"""


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def load_candidate_chunks(
    chunks_dir: Path = CHUNKS_DIR,
    tickers: Optional[list[str]] = None,
    fiscal_years: Optional[list[int]] = None,
) -> tuple[list[dict], list[dict]]:
    """Return (table_chunks, narrative_parent_chunks) eligible as gold units.

    Both are what retrieve() returns: tables (standalone) and text parents.
    """
    tables: list[dict] = []
    narratives: list[dict] = []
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

        data = json.loads(path.read_text(encoding="utf-8"))
        for c in data.get("chunks", []):
            if c["chunk_type"] == "table":
                tables.append(c)
            elif c["chunk_type"] == "text" and c["parent_chunk_id"] is None:
                narratives.append(c)
    return tables, narratives


def sample(chunks: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic sample of up to n chunks."""
    rng = random.Random(seed)
    if n >= len(chunks):
        return list(chunks)
    return rng.sample(chunks, n)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _build_messages(chunk: dict) -> list[dict]:
    is_table = chunk["chunk_type"] == "table"
    system = _TABLE_SYSTEM if is_table else _NARRATIVE_SYSTEM
    label = "TABLE" if is_table else "PASSAGE"
    user = f"{label} (company {chunk['filing']['ticker']}, fiscal year {chunk['filing']['fiscal_year']}):\n\n{chunk['content']}\n\nReturn the JSON now."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def generate_case(chunk: dict, llm_client: LLMClient) -> Optional[EvalCase]:
    """Ask the LLM to write a (question, reference_answer) grounded in `chunk`.

    Returns an EvalCase with ground_truth = chunk's own id, or None on failure.
    """
    try:
        raw = llm_client.complete(_build_messages(chunk))
        parsed = json.loads(_strip_code_fences(raw))
        question = str(parsed["question"]).strip()
        reference = str(parsed.get("reference_answer", "")).strip()
    except Exception as exc:
        logger.warning("SDG generation failed for %s: %s", chunk.get("chunk_id"), exc)
        return None

    if not question:
        return None

    return EvalCase(
        question=question,
        reference_answer=reference,
        ground_truth_chunk_id=chunk["chunk_id"],
        case_type="positive",
        answer_location="table" if chunk["chunk_type"] == "table" else "narrative",
        expected_has_answer=True,
        filters={"fiscal_year": {"$eq": chunk["filing"]["fiscal_year"]}},
    )


# ---------------------------------------------------------------------------
# Verification — filter semantic errors SDG produces (dev manual: spot-check)
#
# A cheap number-in-chunk check catches fabricated figures, but NOT the errors
# SDG actually makes: wrong cell (right number, wrong meaning), non-answers
# ("the table does not contain..."), and metadata questions (page numbers).
# Those are semantic, so we verify with an LLM: is the case answerable from the
# chunk AND is the reference answer correct + supported?
# ---------------------------------------------------------------------------

_VERIFY_SYSTEM = """You verify one financial-QA test case for quality.

Given a SOURCE chunk, a QUESTION, and a REFERENCE ANSWER, decide if the case is high quality.

Set "valid": false if ANY of these is true:
- The question cannot be answered using ONLY the source chunk.
- The reference answer is not clearly and correctly supported by the source (e.g. the figure is wrong, or is actually a different line item than the question asks for).
- The reference answer is a non-answer (e.g. "the table does not contain ...").
- The question asks about document structure/metadata (page numbers, section titles) instead of financial content.
- The question or the reference answer is vague or ambiguous.

Otherwise set "valid": true.
Return ONLY a JSON object: {"valid": true or false, "reason": "short explanation"}"""


def verify_case(
    chunk_content: str,
    question: str,
    reference_answer: str,
    llm_client: LLMClient,
) -> tuple[bool, str]:
    """LLM judgement of whether a generated case is valid. (ok, reason)."""
    messages = [
        {"role": "system", "content": _VERIFY_SYSTEM},
        {"role": "user", "content": (
            f"SOURCE:\n{chunk_content}\n\nQUESTION: {question}\n\n"
            f"REFERENCE ANSWER: {reference_answer}\n\nReturn the JSON verdict now."
        )},
    ]
    try:
        raw = llm_client.complete(messages)
        parsed = json.loads(_strip_code_fences(raw))
        return bool(parsed.get("valid", False)), str(parsed.get("reason", ""))
    except Exception as exc:
        logger.warning("verify_case failed: %s", exc)
        return False, f"verify error: {exc}"


def clean_dataset(
    cases: list[EvalCase],
    llm_client: LLMClient,
    chunks_dir: Path = CHUNKS_DIR,
) -> tuple[list[EvalCase], list[dict]]:
    """Verify every positive case against its gold chunk; drop invalid ones.

    Negatives (rule-based mutations) are kept as-is. Returns (kept, dropped),
    where dropped items carry the question + rejection reason for review.
    """
    by_id: dict[str, str] = {}
    for path in sorted(chunks_dir.glob("*/*/chunks.json")):
        for c in json.loads(path.read_text(encoding="utf-8")).get("chunks", []):
            by_id[c["chunk_id"]] = c["content"]

    kept: list[EvalCase] = []
    dropped: list[dict] = []
    for case in cases:
        if case.case_type != "positive":
            kept.append(case)
            continue
        content = by_id.get(case.ground_truth_chunk_id, "")
        ok, reason = verify_case(content, case.question, case.reference_answer, llm_client)
        if ok:
            kept.append(case)
        else:
            dropped.append({"question": case.question, "answer_location": case.answer_location, "reason": reason})
    return kept, dropped


# ---------------------------------------------------------------------------
# Negatives (rule-based mutation of positives)
# ---------------------------------------------------------------------------

_ABSENT_YEAR = "2027"          # outside the 2020–2024 corpus
_ABSENT_COMPANY = "Microsoft"  # not embedded (only AAPL is)


def make_negative(positive: EvalCase) -> Optional[EvalCase]:
    """Mutate a positive question into an unanswerable one; None if not mutable."""
    q = positive.question
    mutated: Optional[str] = None
    reason = ""

    year_match = re.search(r"\b20(2[0-4])\b", q)
    if year_match:
        mutated = q[: year_match.start()] + _ABSENT_YEAR + q[year_match.end():]
        reason = f"fiscal {_ABSENT_YEAR} is outside the 2020–2024 corpus"
    elif re.search(r"\bApple('s)?\b", q):
        mutated = re.sub(r"\bApple('s)?\b", lambda m: _ABSENT_COMPANY + ("'s" if m.group(1) else ""), q, count=1)
        reason = f"{_ABSENT_COMPANY} is not in the corpus (only Apple is)"

    if mutated is None or mutated == q:
        return None

    return EvalCase(
        question=mutated,
        reference_answer=f"Cannot be answered — {reason}.",
        ground_truth_chunk_id="",
        case_type="negative",
        answer_location="none",
        expected_has_answer=False,
        filters=None,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_testset(
    llm_client: LLMClient,
    n_table: int = 12,
    n_narrative: int = 12,
    n_negative: int = 6,
    seed: int = 42,
    chunks_dir: Path = CHUNKS_DIR,
    tickers: Optional[list[str]] = None,
    fiscal_years: Optional[list[int]] = None,
) -> list[EvalCase]:
    """Build a labeled test set: table + narrative positives, plus negatives."""
    tables, narratives = load_candidate_chunks(chunks_dir, tickers, fiscal_years)
    logger.info("Candidates: %d tables, %d narrative parents", len(tables), len(narratives))

    positives: list[EvalCase] = []
    for chunk in sample(tables, n_table, seed):
        case = generate_case(chunk, llm_client)
        if case:
            positives.append(case)
    for chunk in sample(narratives, n_narrative, seed + 1):
        case = generate_case(chunk, llm_client)
        if case:
            positives.append(case)

    # Negatives: mutate a deterministic subset of positives
    rng = random.Random(seed + 2)
    negatives: list[EvalCase] = []
    for pos in rng.sample(positives, min(len(positives), n_negative * 2)):
        neg = make_negative(pos)
        if neg:
            negatives.append(neg)
        if len(negatives) >= n_negative:
            break

    cases = positives + negatives
    logger.info(
        "Generated %d cases: %d table, %d narrative, %d negative",
        len(cases),
        sum(c.answer_location == "table" for c in cases),
        sum(c.answer_location == "narrative" for c in cases),
        len(negatives),
    )
    return cases


def generate_main() -> None:
    from config import settings
    from evaluation.dataset import save_dataset
    from generation.llm import get_llm_client

    client = get_llm_client(settings)
    cases = generate_testset(
        client,
        tickers=["AAPL"],
        fiscal_years=[2020, 2021, 2022, 2023, 2024],
    )
    out = Path(__file__).parent / "eval_dataset.json"
    save_dataset(cases, out)
    print(f"Wrote {len(cases)} cases to {out}")


def clean_main() -> None:
    """Verify the existing eval_dataset.json and drop invalid positives."""
    from config import settings
    from evaluation.dataset import load_dataset, save_dataset
    from generation.llm import get_llm_client

    path = Path(__file__).parent / "eval_dataset.json"
    cases = load_dataset(path)
    client = get_llm_client(settings)

    kept, dropped = clean_dataset(cases, client)
    print(f"Kept {len(kept)}/{len(cases)} cases; dropped {len(dropped)} positives:")
    for d in dropped:
        print(f"  - [{d['answer_location']}] {d['reason']}")
        print(f"      Q: {d['question'][:80]}")
    save_dataset(kept, path)
    print(f"Wrote cleaned dataset to {path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "generate"
    if mode == "clean":
        clean_main()
    else:
        generate_main()
