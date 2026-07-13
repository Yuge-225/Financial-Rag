from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from models import Chunk, FilingMetadata, ParsedElement


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_TICKERS: list[str] = [
    # Technology
    "AAPL",   # Apple Inc.
    "MSFT",   # Microsoft Corporation
    "NVDA",   # NVIDIA Corporation
    "GOOGL",  # Alphabet Inc.
    # Financials
    "JPM",    # JPMorgan Chase & Co.
    "BAC",    # Bank of America Corporation
    # Healthcare
    "JNJ",    # Johnson & Johnson
    "UNH",    # UnitedHealth Group Incorporated
    # Energy
    "XOM",    # Exxon Mobil Corporation
    # Consumer Staples
    "WMT",    # Walmart Inc.
]

SAMPLE_FISCAL_YEARS: list[int] = [2020, 2021, 2022, 2023, 2024]


# ---------------------------------------------------------------------------
# CIK lookup — real EDGAR CIKs for the sample tickers
# ---------------------------------------------------------------------------

_CIK_MAP: dict[str, tuple[str, str]] = {
    #  ticker → (cik, company_name)
    "AAPL":  ("0000320193", "Apple Inc."),
    "MSFT":  ("0000789019", "Microsoft Corporation"),
    "NVDA":  ("0001045810", "NVIDIA Corporation"),
    "GOOGL": ("0001652044", "Alphabet Inc."),
    "JPM":   ("0000019617", "JPMorgan Chase & Co."),
    "BAC":   ("0000070858", "Bank of America Corporation"),
    "JNJ":   ("0000200406", "Johnson & Johnson"),
    "UNH":   ("0000731766", "UnitedHealth Group Incorporated"),
    "XOM":   ("0000034088", "Exxon Mobil Corporation"),
    "WMT":   ("0000104169", "Walmart Inc."),
}


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def make_filing_metadata(**kwargs: Any) -> FilingMetadata:
    """
    Create a FilingMetadata instance with sensible defaults.

    All fields default to AAPL fiscal year 2024 values.
    Pass keyword arguments to override any individual field.

    Examples
    --------
    >>> make_filing_metadata()                          # AAPL 2024
    >>> make_filing_metadata(ticker="MSFT", fiscal_year=2022)
    >>> make_filing_metadata(status_override_for_db="done")  # extra kwargs ignored by model
    """
    defaults: dict[str, Any] = {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "cik": "0000320193",
        "fiscal_year": 2024,
        "filing_date": date(2024, 11, 1),
        "file_path": Path("./data/raw/AAPL/2024/10-K.html"),
        "file_hash": "a" * 64,
    }
    defaults.update(kwargs)
    return FilingMetadata(**defaults)


def make_filing_metadata_for(ticker: str, fiscal_year: int) -> FilingMetadata:
    """
    Create a FilingMetadata instance for a specific ticker and fiscal year.

    Uses real EDGAR CIK values and company names from _CIK_MAP.
    Raises KeyError if ticker is not in SAMPLE_TICKERS.

    Examples
    --------
    >>> make_filing_metadata_for("MSFT", 2022)
    >>> make_filing_metadata_for("NVDA", 2023)
    """
    if ticker not in _CIK_MAP:
        raise KeyError(
            f"Ticker '{ticker}' not in _CIK_MAP. "
            f"Available tickers: {list(_CIK_MAP.keys())}"
        )

    cik, company_name = _CIK_MAP[ticker]

    return make_filing_metadata(
        ticker=ticker,
        company_name=company_name,
        cik=cik,
        fiscal_year=fiscal_year,
        file_path=Path(f"./data/raw/{ticker}/{fiscal_year}/10-K.html"),
        # file_hash stays as the default "aaa..."; real hash computed after download
    )


def make_parsed_element(**kwargs: Any) -> ParsedElement:
    """
    Create a ParsedElement instance with sensible defaults.

    Defaults represent a typical text paragraph from Item 7 of AAPL 2024.
    Pass keyword arguments to override any individual field.

    Examples
    --------
    >>> make_parsed_element()
    >>> make_parsed_element(element_type="table", item_section="Item 8")
    >>> make_parsed_element(filing=make_filing_metadata_for("MSFT", 2023))
    """
    defaults: dict[str, Any] = {
        "element_type": "text",
        "item_section": "Item 7",
        "content": "iPhone net sales increased during fiscal 2024.",
        "page_number": 21,
        "filing": make_filing_metadata(),
    }
    defaults.update(kwargs)
    return ParsedElement(**defaults)


def make_chunk(**kwargs: Any) -> Chunk:
    """
    Create a Chunk instance with sensible defaults.

    Defaults represent a parent text chunk from Item 7 of AAPL 2024.
    Pass keyword arguments to override any individual field.

    Examples
    --------
    >>> make_chunk()                                    # parent chunk
    >>> make_chunk(parent_chunk_id="AAPL_2024_item7_p021_001")  # child chunk
    >>> make_chunk(chunk_type="table", item_section="Item 8")
    >>> make_chunk(filing=make_filing_metadata_for("JPM", 2022))
    """
    defaults: dict[str, Any] = {
        "chunk_id": "AAPL_2024_item7_p021_001",
        "content": "iPhone net sales increased during fiscal 2024.",
        "chunk_type": "text",
        "item_section": "Item 7",
        "page_start": 21,
        "page_end": 21,
        "parent_chunk_id": None,
        "filing": make_filing_metadata(),
    }
    defaults.update(kwargs)
    return Chunk(**defaults)


SAMPLE_TICKERS: list[str] = [
    "AAPL", "MSFT", "NVDA", "GOOGL",
    "JPM", "BAC",
    "JNJ", "UNH",
    "XOM", "WMT",
]

SAMPLE_FISCAL_YEARS: list[int] = [2020, 2021, 2022, 2023, 2024]