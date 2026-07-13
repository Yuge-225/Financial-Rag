"""
Integration test for Layer 1: real network download from SEC EDGAR.

Hits the actual SEC API — requires internet access.
Run with:
    pytest tests/integration/ -v -m integration

Skip during normal unit test runs:
    pytest tests/unit/ -v
"""
from __future__ import annotations

import asyncio
import re
import sqlite3
from pathlib import Path

import pytest

from database.init_db import init_database
from ingestion.downloader import Downloader

# One real company to verify the full download flow.
# AAPL is large, stable, and always available on EDGAR.
TEST_TICKER = "AAPL"
TEST_CIK = "0000320193"
TEST_FISCAL_YEAR = 2024


def _insert_pending(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO filing_status (ticker, cik, fiscal_year, status) VALUES (?, ?, ?, 'pending')",
        (TEST_TICKER, TEST_CIK, TEST_FISCAL_YEAR),
    )
    conn.commit()
    conn.close()


def _get_record(db_path: Path) -> sqlite3.Row:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM filing_status WHERE ticker=? AND fiscal_year=?",
        (TEST_TICKER, TEST_FISCAL_YEAR),
    ).fetchone()
    conn.close()
    return row


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_real_download_status_becomes_done(tmp_path: Path) -> None:
    """After a real download, status must be 'done'."""
    db_path = tmp_path / "state.db"
    init_database(db_path)
    _insert_pending(db_path)

    downloader = Downloader(db_path=db_path, output_dir=tmp_path)
    asyncio.run(downloader.run())

    record = _get_record(db_path)
    assert record["status"] == "done", (
        f"Expected status=done, got status={record['status']} "
        f"error={record['error_msg']}"
    )


@pytest.mark.integration
def test_real_download_file_exists_on_disk(tmp_path: Path) -> None:
    """The downloaded file must exist on disk and not be empty."""
    db_path = tmp_path / "state.db"
    init_database(db_path)
    _insert_pending(db_path)

    downloader = Downloader(db_path=db_path, output_dir=tmp_path)
    asyncio.run(downloader.run())

    record = _get_record(db_path)
    assert record["file_path"] is not None

    file_path = Path(record["file_path"])
    assert file_path.exists(), f"File not found at {file_path}"
    assert file_path.stat().st_size > 10_000, (
        f"File too small ({file_path.stat().st_size} bytes) — likely not a real 10-K"
    )


@pytest.mark.integration
def test_real_download_file_hash_is_sha256(tmp_path: Path) -> None:
    """The stored file_hash must be a valid SHA256 hex string."""
    db_path = tmp_path / "state.db"
    init_database(db_path)
    _insert_pending(db_path)

    downloader = Downloader(db_path=db_path, output_dir=tmp_path)
    asyncio.run(downloader.run())

    record = _get_record(db_path)
    file_hash = record["file_hash"]
    assert file_hash is not None
    assert re.fullmatch(r"[0-9a-f]{64}", file_hash), (
        f"file_hash '{file_hash}' is not a valid SHA256 hex string"
    )


@pytest.mark.integration
def test_real_download_file_is_html(tmp_path: Path) -> None:
    """The downloaded file must contain HTML — not an error page or empty body."""
    db_path = tmp_path / "state.db"
    init_database(db_path)
    _insert_pending(db_path)

    downloader = Downloader(db_path=db_path, output_dir=tmp_path)
    asyncio.run(downloader.run())

    record = _get_record(db_path)
    content = Path(record["file_path"]).read_text(encoding="utf-8", errors="ignore")

    assert "<html" in content.lower(), "File does not appear to be HTML"
    assert "10-K" in content or "annual report" in content.lower(), (
        "File does not appear to be a 10-K filing"
    )


@pytest.mark.integration
def test_real_download_get_metadata_returns_correct_fields(tmp_path: Path) -> None:
    """get_metadata() must return a FilingMetadata with correct ticker, cik, fiscal_year."""
    db_path = tmp_path / "state.db"
    init_database(db_path)
    _insert_pending(db_path)

    downloader = Downloader(db_path=db_path, output_dir=tmp_path)
    asyncio.run(downloader.run())

    metadata = downloader.get_metadata(TEST_TICKER, TEST_FISCAL_YEAR)

    assert metadata.ticker == TEST_TICKER
    assert metadata.cik == TEST_CIK
    assert metadata.fiscal_year == TEST_FISCAL_YEAR
    assert metadata.file_path.exists()
    assert metadata.file_hash is not None
