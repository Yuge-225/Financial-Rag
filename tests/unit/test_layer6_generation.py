"""Unit tests for Layer 6 generation.

The LLM is always mocked (FakeLLM) — no network, no API key needed.
Covers: prompt construction, hallucination validator, LLM client factory,
and the generate() orchestration (refusal guards, citation enrichment,
confidence computation, hallucination downgrade, JSON retry).
"""
from __future__ import annotations

import json

import pytest

from config import Settings
from generation.chain import (
    _confidence_from_scores,
    _downgrade,
    _strip_code_fences,
    generate,
)
from generation.llm import get_llm_client
from generation.prompt import build_messages
from generation.validator import detect_hallucination, extract_figures
from models import RetrievedContext
from tests.fixtures.fake_metadata import make_chunk, make_filing_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeLLM:
    """Returns canned responses in order; raises if a response is an Exception.

    After the list is exhausted, keeps returning the last entry.
    """

    def __init__(self, responses: list) -> None:
        self._responses = responses
        self.calls = 0

    def complete(self, messages: list[dict]) -> str:
        r = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        if isinstance(r, Exception):
            raise r
        return r


def _ctx(
    chunk_id: str = "AAPL_2024_item8_e0052_0003",
    content: str = "Net income: $93,736 million for fiscal 2024.",
    rerank_score: float = 0.95,
    ticker: str = "AAPL",
    fiscal_year: int = 2024,
    item_section: str = "Item 8",
) -> RetrievedContext:
    chunk = make_chunk(
        chunk_id=chunk_id,
        content=content,
        item_section=item_section,
        filing=make_filing_metadata(ticker=ticker, fiscal_year=fiscal_year),
    )
    return RetrievedContext(chunk=chunk, relevance_score=0.5, rerank_score=rerank_score)


def _json(answer: str, has_answer: bool, citations: list[dict]) -> str:
    return json.dumps({"answer": answer, "has_answer": has_answer, "citations": citations})


# ---------------------------------------------------------------------------
# 1. prompt.build_messages
# ---------------------------------------------------------------------------

def test_build_messages_has_system_and_user():
    msgs = build_messages("What was net income?", [_ctx()])
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"


def test_build_messages_system_contains_hard_constraints():
    msgs = build_messages("q", [_ctx()])
    system = msgs[0]["content"]
    assert "ONLY using the provided Context" in system
    assert "has_answer" in system


def test_build_messages_user_contains_query_and_chunk_id():
    msgs = build_messages("What was net income?", [_ctx()])
    user = msgs[1]["content"]
    assert "What was net income?" in user
    assert "AAPL_2024_item8_e0052_0003" in user
    assert "Net income: $93,736 million" in user


def test_build_messages_multiple_contexts_all_present():
    contexts = [
        _ctx(chunk_id="AAPL_2024_item8_e0001_0001", content="Revenue was $391,035 million."),
        _ctx(chunk_id="AAPL_2024_item8_e0002_0001", content="Gross margin expanded."),
    ]
    user = build_messages("q", contexts)[1]["content"]
    assert "AAPL_2024_item8_e0001_0001" in user
    assert "AAPL_2024_item8_e0002_0001" in user


# ---------------------------------------------------------------------------
# 2. validator
# ---------------------------------------------------------------------------

def test_extract_figures_finds_money_and_percent():
    figs = extract_figures("Net income was $93,736 million, up 15% from before.")
    cores = {f for f in figs}
    assert any("93,736" in f for f in cores)
    assert any("15%" in f for f in cores)


def test_extract_figures_ignores_single_digit():
    # "1" alone is not a financial figure
    figs = extract_figures("There is 1 item and $2,500 in fees.")
    assert "1" not in figs
    assert any("2,500" in f for f in figs)


def test_detect_hallucination_grounded_figure_passes():
    contexts = [_ctx(content="Net income: $93,736 million.")]
    result = detect_hallucination("Net income was $93,736 million.", contexts)
    assert result.is_grounded
    assert result.unverified_figures == []


def test_detect_hallucination_fabricated_figure_flagged():
    contexts = [_ctx(content="Net income: $93,736 million.")]
    result = detect_hallucination("Net income was $99,999 million.", contexts)
    assert not result.is_grounded
    assert any("99,999" in f for f in result.unverified_figures)


def test_detect_hallucination_no_figures_is_grounded():
    contexts = [_ctx(content="Apple discussed its strategy.")]
    result = detect_hallucination("Apple focused on services growth.", contexts)
    assert result.is_grounded
    assert result.total_figures == 0


# ---------------------------------------------------------------------------
# 3. llm.get_llm_client
# ---------------------------------------------------------------------------

def test_get_llm_client_deepseek_returns_client():
    s = Settings(llm_provider="deepseek", deepseek_api_key="x")
    client = get_llm_client(s)
    assert hasattr(client, "complete")


def test_get_llm_client_unknown_provider_raises():
    s = Settings(llm_provider="bogus")
    with pytest.raises(ValueError):
        get_llm_client(s)


# ---------------------------------------------------------------------------
# 4. chain helpers
# ---------------------------------------------------------------------------

def test_strip_code_fences_removes_json_wrapper():
    raw = '```json\n{"a": 1}\n```'
    assert json.loads(_strip_code_fences(raw)) == {"a": 1}


def test_confidence_high_medium_low():
    assert _confidence_from_scores([_ctx(rerank_score=0.95)]) == "high"
    assert _confidence_from_scores([_ctx(rerank_score=0.80)]) == "medium"
    assert _confidence_from_scores([_ctx(rerank_score=0.50)]) == "low"


def test_confidence_none_score_is_low():
    assert _confidence_from_scores([_ctx(rerank_score=None)]) == "low"


def test_downgrade_steps_down_one_level():
    assert _downgrade("high") == "medium"
    assert _downgrade("medium") == "low"
    assert _downgrade("low") == "low"


# ---------------------------------------------------------------------------
# 5. generate() — orchestration
# ---------------------------------------------------------------------------

def test_generate_empty_contexts_refuses_without_llm():
    llm = FakeLLM(["should not be called"])
    resp = generate("q", [], llm_client=llm)
    assert resp.has_answer is False
    assert resp.citations == []
    assert llm.calls == 0  # LLM never invoked


def test_generate_normal_answer_builds_rag_response():
    contexts = [_ctx()]
    llm = FakeLLM([_json(
        "Net income was $93,736 million.",
        True,
        [{"chunk_id": "AAPL_2024_item8_e0052_0003", "quote": "Net income: $93,736 million"}],
    )])
    resp = generate("What was net income?", contexts, llm_client=llm)
    assert resp.has_answer is True
    assert resp.answer == "Net income was $93,736 million."
    assert len(resp.citations) == 1
    assert resp.citations[0].chunk_id == "AAPL_2024_item8_e0052_0003"
    assert resp.citations[0].ticker == "AAPL"
    assert resp.retrieved_contexts == contexts


def test_generate_llm_refusal_forces_empty_citations():
    contexts = [_ctx()]
    llm = FakeLLM([_json("I cannot answer this.", False,
                         [{"chunk_id": "AAPL_2024_item8_e0052_0003", "quote": "x"}])])
    resp = generate("q", contexts, llm_client=llm)
    assert resp.has_answer is False
    assert resp.citations == []


def test_generate_drops_citation_with_unknown_chunk_id():
    contexts = [_ctx(chunk_id="AAPL_2024_item8_e0052_0003")]
    llm = FakeLLM([_json(
        "Some grounded statement.",
        True,
        [{"chunk_id": "BOGUS_CHUNK_ID", "quote": "fabricated"}],
    )])
    resp = generate("q", contexts, llm_client=llm)
    assert resp.has_answer is True
    assert resp.citations == []  # unknown chunk_id dropped


def test_generate_grounded_answer_keeps_high_confidence():
    contexts = [_ctx(content="Net income: $93,736 million.", rerank_score=0.95)]
    llm = FakeLLM([_json(
        "Net income was $93,736 million.",
        True,
        [{"chunk_id": "AAPL_2024_item8_e0052_0003", "quote": "Net income: $93,736 million"}],
    )])
    resp = generate("q", contexts, llm_client=llm)
    assert resp.confidence == "high"


def test_generate_hallucinated_figure_downgrades_confidence():
    contexts = [_ctx(content="Net income: $93,736 million.", rerank_score=0.95)]
    llm = FakeLLM([_json(
        "Net income was $99,999 million.",  # not in context
        True,
        [],
    )])
    resp = generate("q", contexts, llm_client=llm)
    # high → medium because the figure is ungrounded
    assert resp.confidence == "medium"


def test_generate_retries_then_succeeds_on_valid_json():
    contexts = [_ctx()]
    good = _json("Apple focused on services.", True, [])
    llm = FakeLLM(["not valid json", good])
    resp = generate("q", contexts, llm_client=llm)
    assert resp.has_answer is True
    assert llm.calls == 2  # first failed, second succeeded


def test_generate_all_malformed_json_returns_refusal():
    contexts = [_ctx()]
    llm = FakeLLM(["nope", "still nope", "bad", "bad", "bad"])
    resp = generate("q", contexts, llm_client=llm)
    assert resp.has_answer is False
    assert resp.citations == []


def test_generate_code_fenced_json_parses():
    contexts = [_ctx()]
    fenced = '```json\n' + _json("Apple focused on services.", True, []) + '\n```'
    llm = FakeLLM([fenced])
    resp = generate("q", contexts, llm_client=llm)
    assert resp.has_answer is True
    assert resp.answer == "Apple focused on services."