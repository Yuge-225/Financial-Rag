"""
One-time setup script: reads data/tickers.csv and inserts one pending
filing_status row per (ticker, fiscal_year) combination into SQLite.

Idempotent: existing rows are left untouched (INSERT OR IGNORE).

Usage:
    python database/seed.py
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from database.init_db import init_database

TICKERS_CSV = Path("data/tickers.csv")
DB_PATH = Path("database/state.db")
FISCAL_YEARS = [2020, 2021, 2022, 2023, 2024]


def seed(db_path: Path = DB_PATH, tickers_csv: Path = TICKERS_CSV) -> None:
    init_database(db_path)

    with open(tickers_csv, newline="", encoding="utf-8") as f:
        companies = list(csv.DictReader(f))

    rows = [
        (company["ticker"], company["cik"], year)
        for company in companies
        for year in FISCAL_YEARS
    ]

    conn = sqlite3.connect(db_path)
    conn.executemany(
        """
        INSERT OR IGNORE INTO filing_status (ticker, cik, fiscal_year, status)
        VALUES (?, ?, ?, 'pending')
        """,
        rows,
    )
    conn.commit()
    inserted = conn.total_changes
    conn.close()

    total = len(companies) * len(FISCAL_YEARS)
    print(f"Seeded {inserted} new rows ({total} total slots, {total - inserted} already existed).")


if __name__ == "__main__":
    seed()
