"""Layer 7 — Evaluation test set.

Defines the EvalCase contract and JSON load/save helpers. The test set must
cover three case types (dev manual requirement):

    positive   (~60%)  definitive-answer questions          e.g. "AAPL 2024 net income"
    cross_file (~20%)  questions spanning years/companies    e.g. "AAPL gross margin 2023 vs 2024"
    negative   (~20%)  questions with NO answer in the corpus e.g. "AAPL 2025 revenue forecast"

Negative samples are the point: they test whether the system REFUSES
(has_answer=false) instead of hallucinating. A test set without them inflates
results.

All questions are written in English — the corpus is English 10-K filings and
the embedder (BGE-large) is English; Chinese queries retrieve poorly.

ground_truth_chunk_id must be a PARENT chunk_id (Layer 5 returns parent chunks).
It is empty for negative cases (no correct chunk exists) and is filled for
positive/cross_file cases by manually inspecting retrieval — the dev manual's
"take 10 questions, inspect the results" step.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CaseType = Literal["positive", "cross_file", "negative"]
# Where the answer lives — THE segmentation for the table-enrichment A/B.
# Table enrichment should only move `table` metrics; `narrative` is the control.
# `none` for negative cases (no answer exists anywhere).
AnswerLocation = Literal["table", "narrative", "none"]


class EvalCase(BaseModel):
    """A single evaluation question with its ground truth."""

    question: str
    reference_answer: str = ""          # expected answer, for reference/reporting
    ground_truth_chunk_id: str = ""     # parent/table chunk_id; empty for negative cases
    case_type: CaseType = "positive"
    answer_location: AnswerLocation = "narrative"
    expected_has_answer: bool = True    # False for negative cases (system should refuse)
    filters: Optional[dict] = None      # optional metadata filter for retrieval


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load a list of EvalCase from a JSON file ({"cases": [...]})."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(**c) for c in data["cases"]]


def save_dataset(cases: list[EvalCase], path: str | Path) -> None:
    """Write a list of EvalCase to a JSON file."""
    payload = {"cases": [c.model_dump() for c in cases]}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def filter_by_type(cases: list[EvalCase], case_type: CaseType) -> list[EvalCase]:
    """Return only cases of the given type."""
    return [c for c in cases if c.case_type == case_type]


def scored_for_retrieval(cases: list[EvalCase]) -> list[EvalCase]:
    """Cases eligible for Hit Rate/MRR: those with a ground-truth chunk_id.

    Negative cases (no correct chunk) are excluded — they are judged on refusal
    behaviour (has_answer), not on retrieval ranking.
    """
    return [c for c in cases if c.ground_truth_chunk_id]
