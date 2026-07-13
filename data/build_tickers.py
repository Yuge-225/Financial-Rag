"""
One-time setup script: queries EDGAR's public company_tickers.json to resolve
CIK numbers for the 100 target companies, then writes data/tickers.csv.

Usage:
    python data/build_tickers.py
"""
from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# Target companies: 100 companies across 5 sectors
# Source: financial_rag_开发手册.md — Data Strategy section
# ---------------------------------------------------------------------------

COMPANIES_BY_SECTOR: dict[str, list[str]] = {
    "tech": [
        "AAPL", "MSFT", "GOOGL", "META", "AMZN",
        "NVDA", "AMD", "INTC", "QCOM", "AVGO",
        "ADBE", "CRM", "ORCL", "NOW", "SNOW", "PLTR",
        "NFLX", "UBER", "SNAP",
        "TSLA", "TXN",
    ],
    "finance": [
        "JPM", "BAC", "WFC", "C", "GS", "MS",
        "BRK-B", "AIG", "MET", "PRU",
        "BLK", "BX", "APO", "KKR",
        "V", "MA", "PYPL",
    ],
    "healthcare": [
        "JNJ", "PFE", "MRK", "ABBV", "LLY",
        "ABT", "MDT", "SYK", "BSX",
        "UNH", "CVS", "HUM", "CI", "ISRG",
    ],
    "energy": [
        "XOM", "CVX", "COP", "SLB", "EOG",
        "NEE", "FSLR", "ENPH", "OKE", "WMB",
    ],
    "consumer": [
        "WMT", "COST", "PG", "KO", "PEP",
        "HD", "NKE", "MCD", "SBUX", "DIS", "TGT",
    ],
}

OUTPUT_PATH = Path(__file__).parent / "tickers.csv"
EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_HEADERS = {"User-Agent": "financial-rag-project yx692@cornell.edu"}


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def fetch_edgar_ticker_map() -> dict[str, dict[str, str]]:
    """Download EDGAR's full ticker→CIK mapping.

    Returns:
        {ticker: {"cik": "0000320193", "company_name": "Apple Inc."}}
    """
    print("Fetching EDGAR company ticker map...")
    req = urllib.request.Request(EDGAR_TICKERS_URL, headers=EDGAR_HEADERS)
    with urllib.request.urlopen(req, timeout=30) as response:
        raw = json.loads(response.read())

    # EDGAR returns {index: {"cik_str": int, "ticker": str, "title": str}}
    return {
        entry["ticker"].upper(): {
            "cik": str(entry["cik_str"]).zfill(10),
            "company_name": entry["title"],
        }
        for entry in raw.values()
    }


def verify_cik_has_10k(cik: str) -> bool:
    """Return True if this CIK has at least one 10-K filing on EDGAR."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    req = urllib.request.Request(url, headers=EDGAR_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        forms = data.get("filings", {}).get("recent", {}).get("form", [])
        return "10-K" in forms
    except Exception:
        return False


def search_cik_by_name(company_name: str) -> dict[str, str] | None:
    """Search EDGAR for the entity that filed a recent 10-K under this name.

    Returns {"cik": ..., "company_name": ...} or None if not found.
    """
    query = urllib.parse.quote(f'"{company_name}"')
    url = (
        f"https://efts.sec.gov/LATEST/search-index?"
        f"q={query}&forms=10-K&dateRange=custom&startdt=2024-01-01&enddt=2025-12-31"
    )
    req = urllib.request.Request(url, headers=EDGAR_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        hits = data.get("hits", {}).get("hits", [])
        if not hits:
            return None
        source = hits[0].get("_source", {})
        cik = str(source.get("entity_id", "")).zfill(10)
        names = source.get("display_names", [])
        name = names[0] if names else company_name
        return {"cik": cik, "company_name": name}
    except Exception:
        return None


def build_ticker_rows(
    edgar_map: dict[str, dict[str, str]],
) -> tuple[list[dict], list[str]]:
    """Look up each target ticker in the EDGAR map.

    Returns:
        rows:    list of dicts ready to write to CSV
        missing: tickers that were not found in EDGAR
    """
    rows: list[dict] = []
    missing: list[str] = []

    for sector, tickers in COMPANIES_BY_SECTOR.items():
        for ticker in tickers:
            entry = edgar_map.get(ticker.upper())
            if entry is None:
                missing.append(ticker)
                continue

            cik = entry["cik"]
            company_name = entry["company_name"]

            # Verify the CIK actually has 10-K filings.
            # company_tickers.json sometimes maps to subsidiary or legacy entities.
            if not verify_cik_has_10k(cik):
                print(f"  {ticker}: CIK {cik} has no 10-K — searching by name...")
                result = search_cik_by_name(company_name)
                if result:
                    print(f"  {ticker}: {cik} → {result['cik']} ({result['company_name']})")
                    cik = result["cik"]
                    company_name = result["company_name"]
                else:
                    print(f"  {ticker}: WARNING — could not find correct CIK, using original")
            else:
                print(f"  {ticker}: CIK {cik} OK")

            time.sleep(0.15)  # stay within EDGAR rate limit

            rows.append({
                "ticker": ticker,
                "company_name": company_name,
                "cik": cik,
                "sector": sector,
            })

    return rows, missing


def write_tickers_csv(rows: list[dict], output_path: Path) -> None:
    """Write the resolved ticker list to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["ticker", "company_name", "cik", "sector"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Written {len(rows)} rows to {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    edgar_map = fetch_edgar_ticker_map()
    rows, missing = build_ticker_rows(edgar_map)

    if missing:
        print(f"\nWARNING: {len(missing)} ticker(s) not found in EDGAR:")
        for t in missing:
            print(f"  {t}")

    write_tickers_csv(rows, OUTPUT_PATH)

    total_target = sum(len(t) for t in COMPANIES_BY_SECTOR.values())
    print(f"\nResult: {len(rows)}/{total_target} tickers resolved.")


if __name__ == "__main__":
    main()
