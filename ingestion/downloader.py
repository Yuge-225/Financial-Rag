from __future__ import annotations

import asyncio
import hashlib
import sqlite3
from datetime import date, datetime
from pathlib import Path

import aiohttp

from models import FilingMetadata
from observability.logger import get_layer_logger

logger = get_layer_logger("layer1_download")

# SEC rate limit is 10 req/s; Semaphore(5) stays safely below that
MAX_CONCURRENT = 5
_MAX_RETRY = 3
_EDGAR_HEADERS = {"User-Agent": "financial-rag-project yx692@cornell.edu"}
# Wait times (seconds) for successive 429 responses within a single fetch_filing call.
# These retries happen inside fetch_filing and do not consume the outer retry_count.
_429_BACKOFF = [30, 60, 120]


async def _find_10k_in_batch(
    session: aiohttp.ClientSession,
    batch: dict,
    fiscal_year: int,
    cik_int: str,
) -> bytes | None:
    """Search one filings batch for a 10-K matching fiscal_year.

    Returns the raw HTML bytes if found, None otherwise.

    Matching is on reportDate (the fiscal period-end date), NOT filingDate.
    A 10-K's reportDate year IS its fiscal year (e.g. Apple FY2024 → 2024-09-28).
    filingDate is the submission date — a few months later and ambiguous across
    adjacent fiscal years: matching on it (with a fiscal_year / fiscal_year+1
    window) plus newest-first ordering silently selected the filing one year too
    late. reportDate is exact, so there is no window and no order dependence.

    Caveat: this assumes reportDate year == fiscal_year, true for companies whose
    fiscal year ends in the same calendar year (Apple/Sept, Dec-year filers).
    Fiscal years ending in Jan/Feb would need per-company handling at scale-out.
    """
    forms = batch.get("form", [])
    report_dates = batch.get("reportDate", [])
    accessions = batch.get("accessionNumber", [])
    primary_docs = batch.get("primaryDocument", [])

    for i, form in enumerate(forms):
        if form not in ("10-K", "10-K/A"):
            continue
        report_date = report_dates[i] if i < len(report_dates) else ""
        if not report_date or int(report_date[:4]) != fiscal_year:
            continue

        accession_clean = accessions[i].replace("-", "")
        doc_name = primary_docs[i]
        file_url = (
            f"https://www.sec.gov/Archives/edgar/data/"
            f"{cik_int}/{accession_clean}/{doc_name}"
        )
        async with session.get(file_url) as file_resp:
            if file_resp.status == 404:
                raise FileNotFoundError(f"HTTP 404: Document not found at {file_url}")
            file_resp.raise_for_status()
            return await file_resp.read()

    return None


def _batch_is_too_old(batch: dict, fiscal_year: int) -> bool:
    """Return True if this batch contains no filings newer than fiscal_year - 1.

    Batches are newest-first, so the last entry is the oldest date.
    If the oldest date is already before fiscal_year - 1, deeper pages
    cannot contain the filing we need.
    """
    dates = batch.get("filingDate", [])
    if not dates:
        return True
    oldest_year = int(dates[-1][:4])
    return oldest_year < fiscal_year - 1


async def fetch_filing(cik: str, fiscal_year: int) -> bytes:
    """Download the primary 10-K HTML document from SEC EDGAR and return raw bytes.

    Checks the 'recent' batch first, then walks through paginated 'files' batches
    until the filing is found or all pages are exhausted.

    429 responses are retried internally with increasing wait times (_429_BACKOFF)
    and do not count against the caller's retry_count.
    """
    padded_cik = cik.zfill(10)
    submissions_url = f"https://data.sec.gov/submissions/CIK{padded_cik}.json"
    cik_int = str(int(cik))

    for attempt, backoff in enumerate([0] + _429_BACKOFF):
        if backoff:
            logger.warning("429 from EDGAR for CIK %s — waiting %ds (attempt %d)", cik, backoff, attempt)
            await asyncio.sleep(backoff)

        async with aiohttp.ClientSession(headers=_EDGAR_HEADERS) as session:
            async with session.get(submissions_url) as resp:
                if resp.status == 429:
                    continue  # sleep and retry via the outer loop
                if resp.status == 404:
                    raise FileNotFoundError(f"HTTP 404: CIK {cik} not found on EDGAR")
                resp.raise_for_status()
                data = await resp.json(content_type=None)

            filings = data.get("filings", {})

            # Step 1: check the recent batch
            recent = filings.get("recent", {})
            result = await _find_10k_in_batch(session, recent, fiscal_year, cik_int)
            if result is not None:
                return result

            if _batch_is_too_old(recent, fiscal_year):
                raise FileNotFoundError(
                    f"HTTP 404: No 10-K found for CIK {cik}, fiscal year {fiscal_year}"
                )

            # Step 2: walk through paginated archive files
            for page_ref in filings.get("files", []):
                page_url = f"https://data.sec.gov/submissions/{page_ref['name']}"
                async with session.get(page_url) as page_resp:
                    page_resp.raise_for_status()
                    page_data = await page_resp.json(content_type=None)

                result = await _find_10k_in_batch(session, page_data, fiscal_year, cik_int)
                if result is not None:
                    return result

                if _batch_is_too_old(page_data, fiscal_year):
                    break

            raise FileNotFoundError(
                f"HTTP 404: No 10-K found for CIK {cik}, fiscal year {fiscal_year}"
            )

    raise RuntimeError(f"Exhausted 429 retries for CIK {cik} fiscal year {fiscal_year}")


class Downloader:
    def __init__(self, db_path: Path, output_dir: Path) -> None:
        self.db_path = db_path
        self.output_dir = output_dir
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    # ------------------------------------------------------------------
    # Database helpers
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _reset_downloading(self) -> None:
        # A crash leaves rows stuck in 'downloading'. Reset them to 'pending'
        # so they are retried on the next run. retry_count is not incremented
        # because a crash is not a download failure.
        conn = self._get_conn()
        conn.execute("UPDATE filing_status SET status='pending' WHERE status='downloading'")
        conn.commit()
        conn.close()

    def _pending_records(self) -> list[sqlite3.Row]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM filing_status
            WHERE status = 'pending'
               OR (status = 'failed' AND retry_count < ?)
            """,
            (_MAX_RETRY,),
        ).fetchall()
        conn.close()
        return rows

    def _mark_downloading(self, ticker: str, fiscal_year: int) -> None:
        conn = self._get_conn()
        conn.execute(
            "UPDATE filing_status SET status='downloading', updated_at=? "
            "WHERE ticker=? AND fiscal_year=?",
            (datetime.now().isoformat(), ticker, fiscal_year),
        )
        conn.commit()
        conn.close()

    def _mark_done(
        self, ticker: str, fiscal_year: int, file_path: str, file_hash: str
    ) -> None:
        conn = self._get_conn()
        conn.execute(
            "UPDATE filing_status "
            "SET status='done', file_path=?, file_hash=?, updated_at=? "
            "WHERE ticker=? AND fiscal_year=?",
            (file_path, file_hash, datetime.now().isoformat(), ticker, fiscal_year),
        )
        conn.commit()
        conn.close()

    def _mark_failed(self, ticker: str, fiscal_year: int, error_msg: str) -> None:
        conn = self._get_conn()
        conn.execute(
            "UPDATE filing_status "
            "SET status='failed', retry_count=retry_count+1, error_msg=?, updated_at=? "
            "WHERE ticker=? AND fiscal_year=?",
            (error_msg, datetime.now().isoformat(), ticker, fiscal_year),
        )
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------
    # Download logic
    # ------------------------------------------------------------------

    async def _download_one(self, row: sqlite3.Row) -> None:
        ticker: str = row["ticker"]
        cik: str = row["cik"]
        fiscal_year: int = row["fiscal_year"]

        self._mark_downloading(ticker, fiscal_year)
        logger.debug("Queued: %s %s", ticker, fiscal_year)

        async with self._semaphore:
            try:
                data = await fetch_filing(cik, fiscal_year)

                if not data:
                    error = "Empty response body from EDGAR"
                    self._mark_failed(ticker, fiscal_year, error)
                    logger.error("FAILED %s %s — %s", ticker, fiscal_year, error)
                    return

                out_dir = self.output_dir / ticker / str(fiscal_year)
                out_dir.mkdir(parents=True, exist_ok=True)
                file_path = out_dir / "10-K.html"
                file_path.write_bytes(data)

                file_hash = hashlib.sha256(data).hexdigest()
                self._mark_done(ticker, fiscal_year, str(file_path), file_hash)
                logger.info("OK     %s %s  size=%dKB  hash=%s...", ticker, fiscal_year, len(data) // 1024, file_hash[:8])

            except TimeoutError as exc:
                error = f"timeout: {exc}"
                self._mark_failed(ticker, fiscal_year, error)
                logger.error("FAILED %s %s — %s", ticker, fiscal_year, error)
            except Exception as exc:
                self._mark_failed(ticker, fiscal_year, str(exc))
                logger.error("FAILED %s %s — %s", ticker, fiscal_year, exc)

    async def run(self) -> None:
        """Reset stale records, then concurrently download all pending filings."""
        self._reset_downloading()
        records = self._pending_records()
        logger.info("Starting download: %d filings to process", len(records))
        await asyncio.gather(*[self._download_one(row) for row in records])
        logger.info("Download pipeline finished")

    # ------------------------------------------------------------------
    # Metadata retrieval
    # ------------------------------------------------------------------

    def get_metadata(self, ticker: str, fiscal_year: int) -> FilingMetadata:
        """Return the FilingMetadata for a completed download, for use by Layer 2."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM filing_status WHERE ticker=? AND fiscal_year=?",
            (ticker, fiscal_year),
        ).fetchone()
        conn.close()

        if row is None or row["status"] != "done":
            raise ValueError(f"No completed filing for {ticker} {fiscal_year}")

        return FilingMetadata(
            ticker=row["ticker"],
            company_name=row["ticker"],
            cik=row["cik"],
            fiscal_year=int(row["fiscal_year"]),
            filing_date=date(int(row["fiscal_year"]), 12, 31),
            file_path=Path(row["file_path"]),
            file_hash=row["file_hash"],
        )
