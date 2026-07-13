"""Unit tests for Layer 7 retrieval metrics (Hit Rate@k, MRR).

The aggregate tests reproduce the worked example used to learn the metrics
by hand: 5 questions with ground-truth ranks [1, 3, miss, 2, 1] give
Hit Rate@5 = 0.8 and MRR = 0.567. If the code disagrees with the hand
calculation, the code is wrong.
"""
from __future__ import annotations

import json

import pytest

from evaluation.dataset import (
    EvalCase,
    filter_by_type,
    load_dataset,
    save_dataset,
    scored_for_retrieval,
)
from evaluation.judge import judge_answer_relevancy, judge_faithfulness
from evaluation.metrics import (
    hit_at_k,
    hit_rate_at_k,
    mrr,
    reciprocal_rank,
    retrieval_metrics_from_responses,
    retrieved_ids,
)
from evaluation.runner import aggregate, evaluate_case, run_evaluation, save_report
from models import RAGResponse, RetrievedContext
from tests.fixtures.fake_metadata import make_chunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ctx(chunk_id: str, rerank_score: float = 0.9) -> RetrievedContext:
    return RetrievedContext(
        chunk=make_chunk(chunk_id=chunk_id),
        relevance_score=0.5,
        rerank_score=rerank_score,
    )


def _response(ranked_ids: list[str]) -> RAGResponse:
    return RAGResponse(
        answer="x",
        citations=[],
        retrieved_contexts=[_ctx(cid) for cid in ranked_ids],
        has_answer=True,
        confidence="high",
    )


# ---------------------------------------------------------------------------
# 1. hit_at_k (per question)
# ---------------------------------------------------------------------------

def test_hit_at_k_present_at_rank_1():
    assert hit_at_k("gt", ["gt", "b", "c"], k=5) == 1.0


def test_hit_at_k_present_at_rank_5():
    assert hit_at_k("gt", ["a", "b", "c", "d", "gt"], k=5) == 1.0


def test_hit_at_k_absent_returns_zero():
    assert hit_at_k("gt", ["a", "b", "c"], k=5) == 0.0


def test_hit_at_k_beyond_k_is_miss():
    # ground truth at rank 6 but k=5 → miss
    ranked = ["a", "b", "c", "d", "e", "gt"]
    assert hit_at_k("gt", ranked, k=5) == 0.0


def test_hit_at_k_position_agnostic():
    # rank 1 and rank 5 score identically
    assert hit_at_k("gt", ["gt", "b", "c", "d", "e"], k=5) == \
           hit_at_k("gt", ["a", "b", "c", "d", "gt"], k=5)


# ---------------------------------------------------------------------------
# 2. reciprocal_rank (per question)
# ---------------------------------------------------------------------------

def test_reciprocal_rank_first_position():
    assert reciprocal_rank("gt", ["gt", "b", "c"]) == 1.0


def test_reciprocal_rank_second_position():
    assert reciprocal_rank("gt", ["a", "gt", "c"]) == 0.5


def test_reciprocal_rank_third_position():
    assert reciprocal_rank("gt", ["a", "b", "gt"]) == pytest.approx(1 / 3)


def test_reciprocal_rank_not_found_is_zero():
    assert reciprocal_rank("gt", ["a", "b", "c"]) == 0.0


# ---------------------------------------------------------------------------
# 3. Aggregate — reproduces the hand-calculated worked example
# ---------------------------------------------------------------------------

# 5 questions, ground-truth ranked at: Q1=1, Q2=3, Q3=miss, Q4=2, Q5=1
_GROUND_TRUTHS = ["gt", "gt", "gt", "gt", "gt"]
_RANKED_LISTS = [
    ["gt", "a", "b", "c", "d"],   # Q1: rank 1
    ["a", "b", "gt", "c", "d"],   # Q2: rank 3
    ["a", "b", "c", "d", "e"],    # Q3: miss
    ["a", "gt", "b", "c", "d"],   # Q4: rank 2
    ["gt", "a", "b", "c", "d"],   # Q5: rank 1
]


def test_hit_rate_matches_hand_calculation():
    # 4 hits out of 5 → 0.8
    assert hit_rate_at_k(_GROUND_TRUTHS, _RANKED_LISTS, k=5) == pytest.approx(0.8)


def test_mrr_matches_hand_calculation():
    # (1 + 1/3 + 0 + 1/2 + 1) / 5 = 2.8333 / 5 = 0.5667
    assert mrr(_GROUND_TRUTHS, _RANKED_LISTS) == pytest.approx(0.5667, abs=1e-3)


def test_hit_rate_empty_returns_zero():
    assert hit_rate_at_k([], [], k=5) == 0.0


def test_mrr_empty_returns_zero():
    assert mrr([], []) == 0.0


def test_hit_rate_all_hit_is_one():
    gts = ["gt", "gt"]
    ranked = [["gt", "a"], ["a", "gt"]]
    assert hit_rate_at_k(gts, ranked, k=5) == 1.0


# ---------------------------------------------------------------------------
# 4. From RAGResponse (uses retrieved_contexts, never re-retrieves)
# ---------------------------------------------------------------------------

def test_retrieved_ids_preserves_order():
    resp = _response(["a", "b", "c"])
    assert retrieved_ids(resp.retrieved_contexts) == ["a", "b", "c"]


def test_retrieval_metrics_from_responses():
    ground_truths = ["gt", "gt"]
    responses = [
        _response(["gt", "a", "b"]),   # rank 1
        _response(["a", "gt", "b"]),   # rank 2
    ]
    result = retrieval_metrics_from_responses(ground_truths, responses, k=5)
    assert result["hit_rate@5"] == 1.0
    assert result["mrr"] == pytest.approx((1.0 + 0.5) / 2)


# ---------------------------------------------------------------------------
# 5. LLM-as-judge (judge LLM mocked — no real API call)
# ---------------------------------------------------------------------------

class _FakeJudge:
    """Returns a fixed raw JSON string, or raises if given an Exception."""

    def __init__(self, response) -> None:
        self._response = response

    def complete(self, messages: list[dict]) -> str:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_faithfulness_all_claims_supported_is_one():
    judge = _FakeJudge(json.dumps({"total_claims": 3, "supported_claims": 3}))
    score = judge_faithfulness("Net income was $93,736M.", [_ctx("c1")], judge)
    assert score == 1.0


def test_faithfulness_partial_support_is_fraction():
    judge = _FakeJudge(json.dumps({"total_claims": 4, "supported_claims": 1}))
    score = judge_faithfulness("Some answer.", [_ctx("c1")], judge)
    assert score == pytest.approx(0.25)


def test_faithfulness_no_claims_is_vacuously_one():
    # A refusal makes no factual claims → total_claims 0 → 1.0
    judge = _FakeJudge(json.dumps({"total_claims": 0, "supported_claims": 0}))
    score = judge_faithfulness("I cannot answer this.", [_ctx("c1")], judge)
    assert score == 1.0


def test_faithfulness_empty_answer_is_zero():
    judge = _FakeJudge(json.dumps({"total_claims": 5, "supported_claims": 5}))
    assert judge_faithfulness("   ", [_ctx("c1")], judge) == 0.0


def test_faithfulness_bad_json_returns_zero():
    judge = _FakeJudge("not json at all")
    assert judge_faithfulness("answer", [_ctx("c1")], judge) == 0.0


def test_answer_relevancy_reads_score():
    judge = _FakeJudge(json.dumps({"score": 0.9}))
    assert judge_answer_relevancy("What is net income?", "It was $93,736M.", judge) == pytest.approx(0.9)


def test_answer_relevancy_clamps_above_one():
    judge = _FakeJudge(json.dumps({"score": 1.5}))
    assert judge_answer_relevancy("q", "a", judge) == 1.0


def test_answer_relevancy_empty_answer_is_zero():
    judge = _FakeJudge(json.dumps({"score": 1.0}))
    assert judge_answer_relevancy("q", "", judge) == 0.0


def test_answer_relevancy_bad_json_returns_zero():
    judge = _FakeJudge("garbage")
    assert judge_answer_relevancy("q", "a", judge) == 0.0


# ---------------------------------------------------------------------------
# 6. dataset
# ---------------------------------------------------------------------------

def test_eval_case_defaults():
    c = EvalCase(question="What was net income?")
    assert c.case_type == "positive"
    assert c.expected_has_answer is True
    assert c.ground_truth_chunk_id == ""


def test_dataset_round_trip(tmp_path):
    cases = [
        EvalCase(question="Q1", case_type="positive", ground_truth_chunk_id="gt1"),
        EvalCase(question="Q2", case_type="negative", expected_has_answer=False),
    ]
    path = tmp_path / "ds.json"
    save_dataset(cases, path)
    loaded = load_dataset(path)
    assert len(loaded) == 2
    assert loaded[0].question == "Q1"
    assert loaded[1].expected_has_answer is False


def test_filter_by_type():
    cases = [
        EvalCase(question="p", case_type="positive"),
        EvalCase(question="n", case_type="negative", expected_has_answer=False),
    ]
    assert len(filter_by_type(cases, "positive")) == 1
    assert len(filter_by_type(cases, "negative")) == 1


def test_scored_for_retrieval_excludes_empty_ground_truth():
    cases = [
        EvalCase(question="has gt", ground_truth_chunk_id="gt1"),
        EvalCase(question="no gt", ground_truth_chunk_id=""),
    ]
    scored = scored_for_retrieval(cases)
    assert len(scored) == 1
    assert scored[0].question == "has gt"


def test_shipped_dataset_loads_and_is_labeled():
    # The SDG dataset has positive + negative cases (cross_file is a future gap:
    # SDG samples single chunks). Positives are split table vs narrative — the
    # A/B segmentation. Every case must have a non-empty question.
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "evaluation" / "eval_dataset.json"
    cases = load_dataset(path)
    types = {c.case_type for c in cases}
    assert "positive" in types and "negative" in types
    locations = {c.answer_location for c in cases}
    assert "table" in locations and "narrative" in locations
    # positives carry a ground-truth chunk; negatives do not
    for c in cases:
        assert c.question.strip()
        if c.case_type == "positive":
            assert c.ground_truth_chunk_id
        elif c.case_type == "negative":
            assert c.ground_truth_chunk_id == ""


# ---------------------------------------------------------------------------
# 7. runner orchestration (pipeline_fn + judge mocked)
# ---------------------------------------------------------------------------

def _rag(answer="ans", has_answer=True, ranked=("gt",), confidence="high"):
    return RAGResponse(
        answer=answer,
        citations=[],
        retrieved_contexts=[_ctx(cid) for cid in ranked],
        has_answer=has_answer,
        confidence=confidence,
    )


def test_evaluate_case_positive_computes_retrieval_and_judge():
    case = EvalCase(question="q", case_type="positive", ground_truth_chunk_id="gt")
    response = _rag(ranked=("gt", "a", "b"))
    judge = _FakeJudge(json.dumps({"total_claims": 2, "supported_claims": 2, "score": 1.0}))
    result = evaluate_case(case, response, judge_client=judge, k=5)
    assert result["hit@k"] == 1.0
    assert result["reciprocal_rank"] == 1.0
    assert result["faithfulness"] == 1.0
    assert result["answer_relevancy"] == 1.0
    assert result["refusal_correct"] is True


def test_evaluate_case_negative_refusal_correct():
    case = EvalCase(question="2025 forecast?", case_type="negative", expected_has_answer=False)
    response = _rag(has_answer=False, ranked=("a", "b"))
    result = evaluate_case(case, response, judge_client=None)
    assert result["refusal_correct"] is True
    # no ground truth → no retrieval metrics
    assert "hit@k" not in result


def test_evaluate_case_negative_that_answered_is_wrong():
    case = EvalCase(question="2025 forecast?", case_type="negative", expected_has_answer=False)
    response = _rag(has_answer=True, ranked=("a",))  # hallucinated an answer
    result = evaluate_case(case, response, judge_client=None)
    assert result["refusal_correct"] is False


def test_evaluate_case_skips_judge_when_refused():
    case = EvalCase(question="q", case_type="negative", expected_has_answer=False)
    response = _rag(has_answer=False)
    judge = _FakeJudge(json.dumps({"score": 1.0}))
    result = evaluate_case(case, response, judge_client=judge)
    assert "faithfulness" not in result
    assert "answer_relevancy" not in result


def test_run_evaluation_end_to_end_with_fakes(tmp_path):
    cases = [
        EvalCase(question="pos", case_type="positive", ground_truth_chunk_id="gt"),
        EvalCase(question="neg", case_type="negative", expected_has_answer=False),
    ]

    def pipeline_fn(case: EvalCase) -> RAGResponse:
        if case.case_type == "negative":
            return _rag(has_answer=False, ranked=("x",))
        return _rag(ranked=("gt", "a"))

    judge = _FakeJudge(json.dumps({"total_claims": 1, "supported_claims": 1, "score": 0.8}))
    report = run_evaluation(cases, pipeline_fn, judge_client=judge, k=5, timestamp="2026-06-14_120000")

    agg = report["aggregate"]
    assert agg["hit_rate@5"] == 1.0        # only positive case scored, it hit
    assert agg["mrr"] == 1.0
    assert agg["refusal_accuracy"] == 1.0  # negative case correctly refused
    assert report["num_cases"] == 2

    # save_report writes a timestamped file
    path = save_report(report, reports_dir=tmp_path)
    assert path.exists()
    assert "2026-06-14_120000" in path.name


def test_aggregate_empty_is_all_zero():
    agg = aggregate([], k=5)
    assert agg["hit_rate@5"] == 0.0
    assert agg["mrr"] == 0.0
    assert agg["refusal_accuracy"] == 0.0


# ---------------------------------------------------------------------------
# 8. numeric answer correctness
# ---------------------------------------------------------------------------

def test_numeric_correct_when_figure_present():
    from evaluation.metrics import numeric_answer_correct
    assert numeric_answer_correct("Net income was $93,736 million.", "$93,736") == 1.0


def test_numeric_incorrect_when_figure_absent():
    from evaluation.metrics import numeric_answer_correct
    assert numeric_answer_correct("Net income was $90,000 million.", "$93,736") == 0.0


def test_numeric_none_for_narrative_reference():
    from evaluation.metrics import numeric_answer_correct
    assert numeric_answer_correct("Apple focused on services.", "Services growth.") is None


def test_numeric_requires_all_reference_figures():
    from evaluation.metrics import numeric_answer_correct
    assert numeric_answer_correct("The vendors were 57% and 11%.", "57% and 11%") == 1.0
    assert numeric_answer_correct("Only 57% mentioned.", "57% and 11%") == 0.0


# ---------------------------------------------------------------------------
# 9. false refusal + grouped aggregate
# ---------------------------------------------------------------------------

def test_evaluate_case_false_refusal_flagged():
    case = EvalCase(question="q", case_type="positive", answer_location="table",
                    ground_truth_chunk_id="gt", reference_answer="$93,736")
    refused = _rag(has_answer=False, ranked=("gt",))
    result = evaluate_case(case, refused, judge_client=None)
    assert result["false_refusal"] is True
    assert "answer_correct" not in result  # not answered → no correctness


def test_evaluate_case_answer_correct_recorded():
    case = EvalCase(question="q", case_type="positive", answer_location="table",
                    ground_truth_chunk_id="gt", reference_answer="$93,736")
    answered = _rag(answer="Net income was $93,736 million.", has_answer=True, ranked=("gt",))
    result = evaluate_case(case, answered, judge_client=None)
    assert result["false_refusal"] is False
    assert result["answer_correct"] == 1.0


def test_aggregate_groups_by_answer_location():
    rows = [
        {"case_type": "positive", "answer_location": "table", "hit@k": 0.0,
         "reciprocal_rank": 0.0, "false_refusal": True, "refusal_correct": True},
        {"case_type": "positive", "answer_location": "narrative", "hit@k": 1.0,
         "reciprocal_rank": 1.0, "false_refusal": False, "refusal_correct": True,
         "answer_correct": 1.0},
    ]
    agg = aggregate(rows, k=5)
    assert agg["by_answer_location"]["table"]["hit_rate@5"] == 0.0
    assert agg["by_answer_location"]["table"]["false_refusal_rate"] == 1.0
    assert agg["by_answer_location"]["narrative"]["hit_rate@5"] == 1.0
    assert agg["by_answer_location"]["narrative"]["false_refusal_rate"] == 0.0
