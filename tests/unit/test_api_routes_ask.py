"""Unit tests for api/routes/ask.py.

retrieve() and generate() are patched where they're IMPORTED into
api.routes.ask (not where they're defined) — the standard mocking rule.
TestClient is used WITHOUT `with` so lifespan never fires (see test_api_main.py).
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.deps import AppState, get_app_state
from api.main import app
from api.routes.ask import build_filters
from models import RAGResponse, RetrievedContext
from tests.fixtures.fake_metadata import make_chunk


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def _fake_state() -> AppState:
    return AppState(
        collection="fake-collection", embed_model="fake-embed-model",
        rerank_model="fake-rerank-model", bm25_index="fake-bm25",
        chunk_store={}, llm_client="fake-llm",
        tickers=["AAPL"], fiscal_years=[2024],
    )


def _rag_response(answer="Net income was $93,736 million.") -> RAGResponse:
    ctx = RetrievedContext(chunk=make_chunk(), relevance_score=0.5, rerank_score=0.95)
    return RAGResponse(answer=answer, citations=[], retrieved_contexts=[ctx],
                       has_answer=True, confidence="high")


# ---------------------------------------------------------------------------
# 1. build_filters — pure function, no HTTP needed
# ---------------------------------------------------------------------------

def test_build_filters_none_when_nothing_set():
    assert build_filters(None, None) is None


def test_build_filters_ticker_only():
    assert build_filters("AAPL", None) == {"ticker": {"$eq": "AAPL"}}


def test_build_filters_fiscal_year_only():
    assert build_filters(None, 2024) == {"fiscal_year": {"$eq": 2024}}


def test_build_filters_both_wrapped_in_and():
    result = build_filters("AAPL", 2024)
    assert result == {"$and": [{"ticker": {"$eq": "AAPL"}}, {"fiscal_year": {"$eq": 2024}}]}


# ---------------------------------------------------------------------------
# 2. POST /ask — full endpoint, retrieve()/generate() mocked
# ---------------------------------------------------------------------------

def test_ask_returns_rag_response_json():
    app.dependency_overrides[get_app_state] = _fake_state
    with patch("api.routes.ask.retrieve") as mock_retrieve, \
         patch("api.routes.ask.generate") as mock_generate:
        mock_retrieve.return_value = ["fake-context"]
        mock_generate.return_value = _rag_response()

        client = TestClient(app)
        resp = client.post("/ask", json={"question": "What was Apple's net income in fiscal 2024?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["has_answer"] is True
    assert "93,736" in body["answer"]


def test_ask_passes_filters_to_retrieve():
    app.dependency_overrides[get_app_state] = _fake_state
    with patch("api.routes.ask.retrieve") as mock_retrieve, \
         patch("api.routes.ask.generate") as mock_generate:
        mock_retrieve.return_value = []
        mock_generate.return_value = _rag_response()

        client = TestClient(app)
        client.post("/ask", json={"question": "q", "ticker": "AAPL", "fiscal_year": 2024})

    call_kwargs = mock_retrieve.call_args.kwargs
    assert call_kwargs["filters"] == {
        "$and": [{"ticker": {"$eq": "AAPL"}}, {"fiscal_year": {"$eq": 2024}}]
    }


def test_ask_no_filters_when_ticker_and_year_absent():
    app.dependency_overrides[get_app_state] = _fake_state
    with patch("api.routes.ask.retrieve") as mock_retrieve, \
         patch("api.routes.ask.generate") as mock_generate:
        mock_retrieve.return_value = []
        mock_generate.return_value = _rag_response()

        client = TestClient(app)
        client.post("/ask", json={"question": "q"})

    assert mock_retrieve.call_args.kwargs["filters"] is None


def test_ask_rejects_empty_question():
    app.dependency_overrides[get_app_state] = _fake_state
    client = TestClient(app)
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422  # FastAPI's validation-error status code


def test_ask_retrieve_exception_returns_safe_refusal_not_500():
    app.dependency_overrides[get_app_state] = _fake_state
    with patch("api.routes.ask.retrieve") as mock_retrieve:
        mock_retrieve.side_effect = RuntimeError("ChromaDB connection failed")

        client = TestClient(app)
        resp = client.post("/ask", json={"question": "q"})

    assert resp.status_code == 200          # not a raw 500
    body = resp.json()
    assert body["has_answer"] is False
    assert body["citations"] == []
