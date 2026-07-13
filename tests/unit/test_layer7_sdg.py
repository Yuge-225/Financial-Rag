"""Unit tests for Layer 7 SDG (synthetic test-set generation).

The LLM is mocked. Covers: candidate loading (table vs narrative), deterministic
sampling, case generation (gold auto-labeling + answer_location), and negative
mutation (year / company).
"""
from __future__ import annotations

import json

import pytest

from evaluation.sdg import (
    clean_dataset,
    generate_case,
    load_candidate_chunks,
    make_negative,
    sample,
    verify_case,
)
from evaluation.dataset import EvalCase
from tests.fixtures.fake_metadata import make_filing_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeLLM:
    def __init__(self, response) -> None:
        self._response = response

    def complete(self, messages):
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _chunk(chunk_id, content, chunk_type="text", parent_chunk_id=None,
           ticker="AAPL", fiscal_year=2024) -> dict:
    m = make_filing_metadata(ticker=ticker, fiscal_year=fiscal_year)
    return {
        "chunk_id": chunk_id,
        "content": content,
        "chunk_type": chunk_type,
        "item_section": "Item 8",
        "page_start": 1,
        "page_end": 2,
        "parent_chunk_id": parent_chunk_id,
        "filing": {
            "ticker": m.ticker,
            "company_name": m.company_name,
            "cik": m.cik,
            "fiscal_year": m.fiscal_year,
            "filing_date": str(m.filing_date),
            "file_path": str(m.file_path),
            "file_hash": m.file_hash,
        },
    }


def _write(tmp_path, chunks):
    out = tmp_path / "AAPL" / "2024"
    out.mkdir(parents=True)
    (out / "chunks.json").write_text(json.dumps({"chunks": chunks}), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. load_candidate_chunks
# ---------------------------------------------------------------------------

def test_load_candidates_splits_table_and_narrative_parents(tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    tid = "AAPL_2024_item8_e0050_1000"
    _write(tmp_path, [
        _chunk(pid, "Narrative parent.", chunk_type="text", parent_chunk_id=None),
        _chunk(cid, "Narrative child.", chunk_type="text", parent_chunk_id=pid),
        _chunk(tid, "| Net income | 93,736 |", chunk_type="table", parent_chunk_id=None),
    ])
    tables, narratives = load_candidate_chunks(chunks_dir=tmp_path)
    assert [c["chunk_id"] for c in tables] == [tid]
    assert [c["chunk_id"] for c in narratives] == [pid]  # child excluded


# ---------------------------------------------------------------------------
# 2. sample
# ---------------------------------------------------------------------------

def test_sample_is_deterministic_with_seed():
    items = [{"chunk_id": str(i)} for i in range(20)]
    a = sample(items, 5, seed=42)
    b = sample(items, 5, seed=42)
    assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]


def test_sample_returns_all_when_n_exceeds_population():
    items = [{"chunk_id": str(i)} for i in range(3)]
    assert len(sample(items, 10, seed=1)) == 3


# ---------------------------------------------------------------------------
# 3. generate_case
# ---------------------------------------------------------------------------

def test_generate_case_table_labels_answer_location_table(tmp_path):
    tid = "AAPL_2024_item8_e0050_1000"
    chunk = _chunk(tid, "| Net income | $ | 93,736 |", chunk_type="table")
    llm = _FakeLLM(json.dumps({
        "question": "What was Apple's net income in fiscal 2024?",
        "reference_answer": "$93,736 million",
    }))
    case = generate_case(chunk, llm)
    assert case is not None
    assert case.ground_truth_chunk_id == tid       # gold = source chunk
    assert case.answer_location == "table"
    assert case.case_type == "positive"
    assert case.filters == {"fiscal_year": {"$eq": 2024}}


def test_generate_case_text_labels_narrative():
    chunk = _chunk("AAPL_2024_item7_e0001_0000", "Apple discussed services growth.", chunk_type="text")
    llm = _FakeLLM(json.dumps({"question": "What did Apple discuss?", "reference_answer": "Services growth."}))
    case = generate_case(chunk, llm)
    assert case.answer_location == "narrative"


def test_generate_case_returns_none_on_bad_json():
    chunk = _chunk("c1", "content")
    assert generate_case(chunk, _FakeLLM("not json")) is None


def test_generate_case_returns_none_on_empty_question():
    chunk = _chunk("c1", "content")
    llm = _FakeLLM(json.dumps({"question": "  ", "reference_answer": "x"}))
    assert generate_case(chunk, llm) is None


# ---------------------------------------------------------------------------
# 4. make_negative
# ---------------------------------------------------------------------------

def test_make_negative_mutates_year_out_of_range():
    pos = EvalCase(question="What was Apple's net income in fiscal 2024?",
                   answer_location="table", ground_truth_chunk_id="t1")
    neg = make_negative(pos)
    assert neg is not None
    assert "2027" in neg.question
    assert "2024" not in neg.question
    assert neg.expected_has_answer is False
    assert neg.case_type == "negative"
    assert neg.ground_truth_chunk_id == ""
    assert neg.answer_location == "none"


def test_make_negative_mutates_company_when_no_year():
    pos = EvalCase(question="What products does Apple sell?", answer_location="narrative")
    neg = make_negative(pos)
    assert neg is not None
    assert "Microsoft" in neg.question
    assert neg.expected_has_answer is False


def test_make_negative_returns_none_when_not_mutable():
    pos = EvalCase(question="What was the total revenue reported?", answer_location="narrative")
    assert make_negative(pos) is None  # no year, no 'Apple'


# ---------------------------------------------------------------------------
# 5. verify_case + clean_dataset
# ---------------------------------------------------------------------------

def test_verify_case_valid():
    llm = _FakeLLM(json.dumps({"valid": True, "reason": "supported"}))
    ok, reason = verify_case("Net income $93,736", "Net income?", "$93,736", llm)
    assert ok is True


def test_verify_case_invalid():
    llm = _FakeLLM(json.dumps({"valid": False, "reason": "wrong line item"}))
    ok, reason = verify_case("...", "q", "a", llm)
    assert ok is False
    assert "wrong" in reason


def test_verify_case_bad_json_is_invalid():
    ok, reason = verify_case("...", "q", "a", _FakeLLM("garbage"))
    assert ok is False


def test_clean_dataset_drops_invalid_positive_keeps_negatives(tmp_path):
    tid = "AAPL_2024_item8_e0050_1000"
    _write(tmp_path, [_chunk(tid, "| Net income | 93,736 |", chunk_type="table")])
    cases = [
        EvalCase(question="good Q", reference_answer="$93,736",
                 ground_truth_chunk_id=tid, case_type="positive", answer_location="table"),
        EvalCase(question="bad Q", reference_answer="wrong",
                 ground_truth_chunk_id=tid, case_type="positive", answer_location="table"),
        EvalCase(question="neg Q", case_type="negative", answer_location="none",
                 expected_has_answer=False),
    ]

    class _SeqLLM:
        def __init__(self, verdicts): self._v = verdicts; self.i = 0
        def complete(self, messages):
            r = self._v[self.i]; self.i += 1; return r

    # first positive valid, second invalid
    llm = _SeqLLM([
        json.dumps({"valid": True, "reason": "ok"}),
        json.dumps({"valid": False, "reason": "unsupported"}),
    ])
    kept, dropped = clean_dataset(cases, llm, chunks_dir=tmp_path)
    kept_qs = [c.question for c in kept]
    assert "good Q" in kept_qs
    assert "neg Q" in kept_qs          # negatives kept without verification
    assert "bad Q" not in kept_qs      # invalid positive dropped
    assert len(dropped) == 1
