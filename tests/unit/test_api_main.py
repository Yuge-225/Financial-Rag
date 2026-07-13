"""Unit tests for api/main.py.

Uses FastAPI's TestClient WITHOUT the `with` context-manager form — that form
triggers the real `lifespan` (which would call load_app_state() for real:
load BGE-large, connect to a real ChromaDB collection, etc — slow and requires
real data). Plain `TestClient(app)` never fires lifespan, so tests only
exercise route logic via `dependency_overrides`, never touching real resources.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.deps import AppState, get_app_state
from api.main import app


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def _fake_state(tickers=("AAPL",), fiscal_years=(2020, 2021, 2022, 2023, 2024)) -> AppState:
    return AppState(
        collection="fake-collection",
        embed_model="fake-embed-model",
        rerank_model="fake-rerank-model",
        bm25_index="fake-bm25",
        chunk_store={},
        llm_client="fake-llm",
        tickers=list(tickers),
        fiscal_years=list(fiscal_years),
    )


# ---------------------------------------------------------------------------

def test_health_returns_ok():
    client = TestClient(app)  # no `with` — lifespan never fires
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_companies_uses_overridden_state():
    app.dependency_overrides[get_app_state] = lambda: _fake_state(
        tickers=["AAPL"], fiscal_years=[2020, 2021, 2022, 2023, 2024]
    )
    client = TestClient(app)
    resp = client.get("/companies")
    assert resp.status_code == 200
    assert resp.json() == {"tickers": ["AAPL"], "fiscal_years": [2020, 2021, 2022, 2023, 2024]}


def test_companies_without_override_returns_500_when_state_not_loaded():
    # No override set, and lifespan never ran (no `with`) → get_app_state()
    # raises RuntimeError("AppState not loaded...") → FastAPI turns it into a 500.
    # This confirms the "fail loudly, don't serve half-broken" behavior from deps.py.
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/companies")
    assert resp.status_code == 500


def test_cors_headers_present():
    client = TestClient(app)
    resp = client.get("/health", headers={"Origin": "http://example.com"})
    assert resp.headers.get("access-control-allow-origin") == "*"
