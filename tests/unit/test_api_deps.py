"""Unit tests for api/deps.py.

No real model loading here — load_app_state() hits real disk/network, so it's
exercised manually (tools/ask.py) not in unit tests. These tests cover:
  - discover_available_filings() reads embedding_status correctly
  - get_app_state() raises before load (fail loudly, don't serve half-broken)
  - the fake-AppState pattern used by dependency_overrides in route tests
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import api.deps as deps
from api.deps import AppState, discover_available_filings, get_app_state
from tests.fixtures.fake_metadata import make_chunk


@pytest.fixture(autouse=True)
def _reset_state():
    """Ensure the module-level singleton doesn't leak between tests."""
    deps._state = None
    yield
    deps._state = None


def _make_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "state.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE embedding_status (ticker TEXT, fiscal_year INTEGER, status TEXT)")
    conn.executemany(
        "INSERT INTO embedding_status VALUES (?, ?, ?)",
        [
            ("AAPL", 2023, "done"),
            ("AAPL", 2024, "done"),
            ("AAPL", 2022, "failed"),   # not done -> excluded
            ("MSFT", 2024, "pending"),  # not done -> excluded
        ],
    )
    conn.commit()
    conn.close()
    return db_path


# ---------------------------------------------------------------------------

def test_discover_available_filings_only_done_rows(tmp_path):
    db_path = _make_db(tmp_path)
    tickers, years = discover_available_filings(db_path)
    assert tickers == ["AAPL"]          # MSFT excluded (pending)
    assert years == [2023, 2024]        # 2022 excluded (failed)


def test_get_app_state_raises_before_load():
    with pytest.raises(RuntimeError, match="not loaded"):
        get_app_state()


def test_get_app_state_returns_loaded_singleton():
    fake = AppState(
        collection=object(), embed_model=object(), rerank_model=object(),
        bm25_index=object(), chunk_store={"id1": make_chunk(chunk_id="id1")},
        llm_client=object(), tickers=["AAPL"], fiscal_years=[2024],
    )
    deps._state = fake
    assert get_app_state() is fake  # same object, not rebuilt


def test_fake_app_state_pattern_for_route_tests():
    # This is the pattern route tests will use with dependency_overrides:
    # heavy fields mocked, cheap fields (chunk_store) real.
    fake = AppState(
        collection="fake-collection",
        embed_model="fake-embed-model",
        rerank_model="fake-rerank-model",
        bm25_index="fake-bm25",
        chunk_store={"AAPL_2024_item8_e0001_0000": make_chunk()},
        llm_client="fake-llm",
        tickers=["AAPL"],
        fiscal_years=[2024],
    )
    assert "AAPL_2024_item8_e0001_0000" in fake.chunk_store
    assert fake.tickers == ["AAPL"]
