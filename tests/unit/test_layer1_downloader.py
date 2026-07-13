from __future__ import annotations

import asyncio
import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from database.init_db import init_database
from models import FilingMetadata
from tests.fixtures.fake_metadata import (
    SAMPLE_FISCAL_YEARS,
    SAMPLE_TICKERS,
    make_filing_metadata,
    make_filing_metadata_for,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAKE_HTML = b"<html><body>Fake 10-K filing content</body></html>"
FAKE_HTML_HASH = hashlib.sha256(FAKE_HTML).hexdigest()
MAX_CONCURRENT = 5  # must match Downloader's semaphore limit


# ---------------------------------------------------------------------------
# Debug helper
# ---------------------------------------------------------------------------


def print_db_state(db_path: Path) -> None:
    """Print all rows in filing_status to stdout for debugging.

    Run pytest with -s to see this output:
        pytest tests/unit/test_layer1_downloader.py -v -s
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM filing_status ORDER BY ticker, fiscal_year").fetchall()
    conn.close()

    print("\n" + "=" * 70)
    print(f"DB STATE  path={db_path}  rows={len(rows)}")
    print("=" * 70)
    for row in rows:
        hash_preview = (row["file_hash"][:8] + "...") if row["file_hash"] else "None"
        print(
            f"  {row['ticker']:<6} {row['fiscal_year']}  "
            f"status={row['status']:<12} "
            f"retry={row['retry_count']}  "
            f"hash={hash_preview}  "
            f"error={row['error_msg']}"
        )
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Create a fresh temporary database for each test."""
    path = tmp_path / "test_state.db"
    init_database(db_path=path)
    return path


def _insert_record(
    db_path: Path,
    ticker: str,
    cik: str,
    fiscal_year: int,
    status: str = "pending",
    retry_count: int = 0,
    file_path: str | None = None,
    file_hash: str | None = None,
    error_msg: str | None = None,
) -> None:
    """Helper: insert a filing_status row directly into the test database."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT OR REPLACE INTO filing_status
            (ticker, cik, fiscal_year, status, retry_count,
             file_path, file_hash, error_msg)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (ticker, cik, fiscal_year, status, retry_count,
         file_path, file_hash, error_msg),
    )
    conn.commit()
    conn.close()


def _get_record(db_path: Path, ticker: str, fiscal_year: int) -> sqlite3.Row | None:
    """Helper: fetch a single filing_status row by primary key."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM filing_status WHERE ticker=? AND fiscal_year=?",
        (ticker, fiscal_year),
    ).fetchone()
    conn.close()
    return row


def _count_records(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM filing_status").fetchone()[0]
    conn.close()
    return count


# ---------------------------------------------------------------------------
# 1. State machine — pending records are downloaded
# ---------------------------------------------------------------------------


def test_pending_records_are_downloaded(db_path: Path, tmp_path: Path) -> None:
    """All pending records must be downloaded and transition to done."""
    tickers = [
        ("AAPL", "0000320193"),
        ("MSFT", "0000789019"),
        ("NVDA", "0001045810"),
    ]
    for ticker, cik in tickers:
        _insert_record(db_path, ticker, cik, 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    for ticker, _ in tickers:
        record = _get_record(db_path, ticker, 2024)
        assert record["status"] == "done", f"{ticker} should be done"

    assert mock_fetch.call_count == 3

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 2. State machine — done records are skipped
# ---------------------------------------------------------------------------


def test_done_records_are_skipped(db_path: Path, tmp_path: Path) -> None:
    """Records with status=done must be skipped; network is not called for them."""
    _insert_record(
        db_path, "AAPL", "0000320193", 2024,
        status="done",
        file_path=str(tmp_path / "AAPL/2024/10-K.html"),
        file_hash="a" * 64,
    )
    _insert_record(db_path, "MSFT", "0000789019", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    # AAPL must still be done (unchanged)
    assert _get_record(db_path, "AAPL", 2024)["status"] == "done"
    # MSFT must now be done
    assert _get_record(db_path, "MSFT", 2024)["status"] == "done"
    # Network was called exactly once (only for MSFT)
    assert mock_fetch.call_count == 1

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 3. State machine — failed with low retry count is retried
# ---------------------------------------------------------------------------


def test_failed_record_with_low_retry_is_retried(db_path: Path, tmp_path: Path) -> None:
    """A failed record with retry_count < 3 must be retried and transition to done."""
    _insert_record(
        db_path, "AAPL", "0000320193", 2024,
        status="failed", retry_count=2,
        error_msg="Connection reset by peer",
    )

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    assert record["status"] == "done"
    assert mock_fetch.call_count == 1

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 4. State machine — failed with max retry count is skipped
# ---------------------------------------------------------------------------


def test_failed_record_with_max_retry_is_skipped(db_path: Path, tmp_path: Path) -> None:
    """A failed record with retry_count >= 3 must be skipped entirely."""
    _insert_record(
        db_path, "AAPL", "0000320193", 2024,
        status="failed", retry_count=3,
        error_msg="Repeated timeout",
    )

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    # Status must remain failed — downloader did not touch it
    assert record["status"] == "failed"
    assert record["retry_count"] == 3
    assert mock_fetch.call_count == 0

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 5. Idempotency — same ticker triggered twice, downloaded once
# ---------------------------------------------------------------------------


def test_idempotency_same_ticker_downloaded_once(db_path: Path, tmp_path: Path) -> None:
    """Running the downloader twice for the same ticker must produce one record
    and one network request."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        # First run
        asyncio.run(downloader.run())
        # Second run — record is now done, must be skipped
        asyncio.run(downloader.run())

    assert _count_records(db_path) == 1
    assert _get_record(db_path, "AAPL", 2024)["status"] == "done"
    # Network called exactly once across both runs
    assert mock_fetch.call_count == 1

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 6. State machine — downloading status is reset and retried
# ---------------------------------------------------------------------------


def test_downloading_status_is_reset_and_retried(db_path: Path, tmp_path: Path) -> None:
    """A record left in downloading (crash residue) must be reset to pending
    and retried without incrementing retry_count."""
    _insert_record(
        db_path, "AAPL", "0000320193", 2024,
        status="downloading", retry_count=0,
    )

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    assert record["status"] == "done"
    # retry_count must NOT have been incremented — crash ≠ failure
    assert record["retry_count"] == 0
    assert mock_fetch.call_count == 1

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 7. FilingMetadata — all fields are correct after download
# ---------------------------------------------------------------------------


def test_metadata_fields_are_correct_after_download(db_path: Path, tmp_path: Path) -> None:
    """get_metadata() must return a FilingMetadata with all fields populated
    correctly after a successful download."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())
        metadata: FilingMetadata = downloader.get_metadata("AAPL", 2024)

    assert metadata.ticker == "AAPL"
    assert metadata.cik == "0000320193"
    assert metadata.fiscal_year == 2024
    assert isinstance(metadata.fiscal_year, int)
    assert metadata.filing_date is not None
    assert metadata.file_path is not None

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 8. FilingMetadata — file_hash is SHA256 after download, None before
# ---------------------------------------------------------------------------


def test_file_hash_is_sha256_after_download(db_path: Path, tmp_path: Path) -> None:
    """file_hash must be None before download and a 64-char hex string after."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    # Before download
    record_before = _get_record(db_path, "AAPL", 2024)
    assert record_before["file_hash"] is None

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    # After download
    record_after = _get_record(db_path, "AAPL", 2024)
    file_hash = record_after["file_hash"]
    assert file_hash is not None
    assert len(file_hash) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", file_hash), (
        f"file_hash '{file_hash}' is not a valid SHA256 hex string"
    )
    # Hash must match the fake content we provided
    assert file_hash == FAKE_HTML_HASH

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 9. FilingMetadata — file exists on disk after download
# ---------------------------------------------------------------------------


def test_file_exists_on_disk_after_download(db_path: Path, tmp_path: Path) -> None:
    """The downloaded file must physically exist at the path stored in file_path."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = FAKE_HTML
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    assert record["file_path"] is not None
    assert Path(record["file_path"]).exists(), (
        f"Expected file at {record['file_path']} but it does not exist"
    )
    # File must not be empty
    assert Path(record["file_path"]).stat().st_size > 0

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 10. Error handling — network timeout
# ---------------------------------------------------------------------------


def test_network_timeout_sets_failed_status(db_path: Path, tmp_path: Path) -> None:
    """A TimeoutError from the network layer must set status=failed and
    record the error message."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.side_effect = TimeoutError("Connection timed out after 30s")
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    assert record["status"] == "failed"
    assert record["retry_count"] == 1
    assert record["error_msg"] is not None
    assert "timeout" in record["error_msg"].lower()

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 11. Error handling — ticker not found (404)
# ---------------------------------------------------------------------------


def test_ticker_not_found_sets_failed_status(db_path: Path, tmp_path: Path) -> None:
    """A 404 response from EDGAR must set status=failed with an informative
    error message."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.side_effect = FileNotFoundError("HTTP 404: Filing not found on EDGAR")
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    assert record["status"] == "failed"
    assert record["error_msg"] is not None
    assert "404" in record["error_msg"]

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 12. Error handling — empty response body
# ---------------------------------------------------------------------------


def test_empty_response_sets_failed_status(db_path: Path, tmp_path: Path) -> None:
    """An empty byte response must be treated as a failed download."""
    _insert_record(db_path, "AAPL", "0000320193", 2024, status="pending")

    with patch("ingestion.downloader.fetch_filing", new_callable=AsyncMock) as mock_fetch:
        mock_fetch.return_value = b""  # empty body
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    record = _get_record(db_path, "AAPL", 2024)
    assert record["status"] == "failed"
    assert record["error_msg"] is not None
    assert len(record["error_msg"]) > 0

    print_db_state(db_path)


# ---------------------------------------------------------------------------
# 13. Concurrency — semaphore limits simultaneous downloads
# ---------------------------------------------------------------------------


def test_concurrent_downloads_respect_semaphore(db_path: Path, tmp_path: Path) -> None:
    """At most MAX_CONCURRENT downloads must run simultaneously."""
    # Insert 10 pending records across different tickers and years
    records = [
        ("AAPL",  "0000320193", 2020),
        ("AAPL",  "0000320193", 2021),
        ("AAPL",  "0000320193", 2022),
        ("MSFT",  "0000789019", 2020),
        ("MSFT",  "0000789019", 2021),
        ("MSFT",  "0000789019", 2022),
        ("NVDA",  "0001045810", 2020),
        ("NVDA",  "0001045810", 2021),
        ("GOOGL", "0001652044", 2020),
        ("GOOGL", "0001652044", 2021),
    ]
    for ticker, cik, year in records:
        _insert_record(db_path, ticker, cik, year, status="pending")

    # Track peak concurrency
    active_count = 0
    peak_concurrent = 0

    async def controlled_fetch(*args: Any, **kwargs: Any) -> bytes:
        nonlocal active_count, peak_concurrent
        active_count += 1
        peak_concurrent = max(peak_concurrent, active_count)
        await asyncio.sleep(0.01)  # simulate network latency
        active_count -= 1
        return FAKE_HTML

    with patch("ingestion.downloader.fetch_filing", side_effect=controlled_fetch):
        from ingestion.downloader import Downloader
        downloader = Downloader(db_path=db_path, output_dir=tmp_path)
        asyncio.run(downloader.run())

    # All 10 records must be done
    for ticker, _, year in records:
        assert _get_record(db_path, ticker, year)["status"] == "done"

    # Peak concurrency must not exceed the semaphore limit
    assert peak_concurrent <= MAX_CONCURRENT, (
        f"Peak concurrency was {peak_concurrent}, "
        f"expected <= {MAX_CONCURRENT}"
    )

    print_db_state(db_path)

# ---------------------------------------------------------------------------
# _find_10k_in_batch — fiscal-year selection (off-by-one regression)
#
# The bug: the batch is newest-first and the old logic matched on filingDate
# with a (fiscal_year, fiscal_year+1) window, so it grabbed the filing one year
# too late. These tests lock in reportDate-based exact matching.
# ---------------------------------------------------------------------------

class _FakeDocResp:
    """Async context manager returning the requested URL as the document bytes."""

    def __init__(self, url: str) -> None:
        self._url = url
        self.status = 200

    async def __aenter__(self) -> "_FakeDocResp":
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    def raise_for_status(self) -> None:
        pass

    async def read(self) -> bytes:
        return self._url.encode()


class _FakeSession:
    def get(self, url: str) -> _FakeDocResp:
        return _FakeDocResp(url)


def _apple_batch() -> dict:
    # newest-first: the FY2025 10-K is listed BEFORE the FY2024 one.
    return {
        "form": ["10-K", "10-K"],
        "reportDate": ["2025-09-27", "2024-09-28"],
        "filingDate": ["2025-11-01", "2024-11-01"],
        "accessionNumber": ["0000320193-25-000123", "0000320193-24-000106"],
        "primaryDocument": ["aapl-20250927.htm", "aapl-20240928.htm"],
    }


def test_find_10k_selects_by_report_date_not_newest() -> None:
    from ingestion.downloader import _find_10k_in_batch

    # Ask for FY2024. The newest filing is FY2025 (reportDate 2025). The old
    # filingDate-window logic grabbed FY2025; reportDate matching must pick FY2024.
    result = asyncio.run(_find_10k_in_batch(_FakeSession(), _apple_batch(), 2024, "320193"))
    assert b"aapl-20240928.htm" in result
    assert b"aapl-20250927.htm" not in result


def test_find_10k_selects_fy2025_correctly() -> None:
    from ingestion.downloader import _find_10k_in_batch

    result = asyncio.run(_find_10k_in_batch(_FakeSession(), _apple_batch(), 2025, "320193"))
    assert b"aapl-20250927.htm" in result


def test_find_10k_returns_none_when_year_absent() -> None:
    from ingestion.downloader import _find_10k_in_batch

    # fiscal_year 2023 is not present in this batch → no match
    result = asyncio.run(_find_10k_in_batch(_FakeSession(), _apple_batch(), 2023, "320193"))
    assert result is None


def test_find_10k_skips_non_10k_forms() -> None:
    from ingestion.downloader import _find_10k_in_batch

    batch = {
        "form": ["8-K", "10-Q", "10-K"],
        "reportDate": ["2024-09-28", "2024-06-29", "2024-09-28"],
        "filingDate": ["2024-10-01", "2024-07-01", "2024-11-01"],
        "accessionNumber": ["a-8k", "a-10q", "a-10k"],
        "primaryDocument": ["eightk.htm", "tenq.htm", "tenk.htm"],
    }
    result = asyncio.run(_find_10k_in_batch(_FakeSession(), batch, 2024, "320193"))
    assert b"tenk.htm" in result  # picks the 10-K, not the 8-K with the same reportDate
