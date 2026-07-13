"""Unit tests for api/schemas.py.

Confirms AskRequest validation is purely STRUCTURAL — a well-formed but
nonsensical question ("hello") is valid; only malformed shapes (empty string,
missing required field, wrong type) are rejected. Semantic rejection happens
later, in retrieval + generation, not here.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.schemas import AskRequest, CompaniesResponse, HealthResponse


# ---------------------------------------------------------------------------
# AskRequest — structural validation only
# ---------------------------------------------------------------------------

def test_ask_request_minimal_valid():
    req = AskRequest(question="What was Apple's net income in fiscal 2024?")
    assert req.ticker is None
    assert req.fiscal_year is None
    assert req.conversation_id is None


def test_ask_request_all_fields():
    req = AskRequest(
        question="What was net income?", ticker="AAPL", fiscal_year=2024,
        conversation_id="conv-123",
    )
    assert req.ticker == "AAPL"
    assert req.fiscal_year == 2024
    assert req.conversation_id == "conv-123"


def test_ask_request_nonsensical_but_well_formed_question_passes():
    # Structural validation cannot and should not judge "is this a real question" —
    # that's decided later by retrieval (finds nothing relevant) + generation
    # (has_answer=false refusal), not by schemas.py.
    req = AskRequest(question="hello")
    assert req.question == "hello"


def test_ask_request_empty_question_rejected():
    with pytest.raises(ValidationError):
        AskRequest(question="")


def test_ask_request_missing_question_rejected():
    with pytest.raises(ValidationError):
        AskRequest()


def test_ask_request_wrong_type_fiscal_year_rejected():
    with pytest.raises(ValidationError):
        AskRequest(question="q", fiscal_year="not-a-number")


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

def test_health_response_default():
    assert HealthResponse().status == "ok"


def test_companies_response_shape():
    resp = CompaniesResponse(tickers=["AAPL"], fiscal_years=[2020, 2021])
    assert resp.tickers == ["AAPL"]
    assert resp.fiscal_years == [2020, 2021]
