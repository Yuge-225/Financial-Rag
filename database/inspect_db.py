"""
Utility script: prints a summary of the current filing_status table.

Usage:
    python database/inspect_db.py
    python database/inspect_db.py --failed     # show failed rows in detail
    python database/inspect_db.py --ticker AAPL
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

DB_PATH = Path("database/state.db")


def print_summary(conn: sqlite3.Connection) -> None:
    print("\n=== Overall Status ===")
    rows = conn.execute(
        """
        SELECT status, COUNT(*) as count
        FROM filing_status
        GROUP BY status
        ORDER BY status
        """
    ).fetchall()
    total = sum(r[1] for r in rows)
    for status, count in rows:
        bar = "█" * (count // 5)
        print(f"  {status:<12} {count:>4}  {bar}")
    print(f"  {'TOTAL':<12} {total:>4}")


def print_sector_breakdown(conn: sqlite3.Connection) -> None:
    print("\n=== Done / Total by Sector ===")

    # Join with tickers.csv data via a CTE — read sectors from CSV instead
    # so we don't need a separate sectors table in the DB.
    rows = conn.execute(
        """
        SELECT
            ticker,
            COUNT(*) as total,
            SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) as done,
            SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed,
            SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) as pending
        FROM filing_status
        GROUP BY ticker
        ORDER BY ticker
        """
    ).fetchall()

    print(f"  {'Ticker':<8} {'Done':>5} {'Failed':>7} {'Pending':>8} {'Total':>6}")
    print("  " + "-" * 40)
    for ticker, total, done, failed, pending in rows:
        print(f"  {ticker:<8} {done:>5} {failed:>7} {pending:>8} {total:>6}")


def print_failed_detail(conn: sqlite3.Connection) -> None:
    print("\n=== Failed Rows ===")
    rows = conn.execute(
        """
        SELECT ticker, fiscal_year, retry_count, error_msg
        FROM filing_status
        WHERE status = 'failed'
        ORDER BY ticker, fiscal_year
        """
    ).fetchall()
    if not rows:
        print("  No failed rows.")
        return
    for ticker, year, retries, error in rows:
        print(f"  {ticker} {year}  retries={retries}  error={error}")


def print_ticker_detail(conn: sqlite3.Connection, ticker: str) -> None:
    print(f"\n=== {ticker.upper()} ===")
    rows = conn.execute(
        """
        SELECT fiscal_year, status, retry_count, file_hash, error_msg
        FROM filing_status
        WHERE ticker = ?
        ORDER BY fiscal_year
        """,
        (ticker.upper(),),
    ).fetchall()
    if not rows:
        print(f"  No records found for {ticker}.")
        return
    for year, status, retries, file_hash, error in rows:
        hash_preview = (file_hash[:8] + "...") if file_hash else "—"
        error_preview = (error[:40] + "...") if error and len(error) > 40 else (error or "—")
        print(f"  {year}  {status:<12} retries={retries}  hash={hash_preview}  error={error_preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the filing_status database.")
    parser.add_argument("--failed", action="store_true", help="Show failed rows in detail.")
    parser.add_argument("--ticker", metavar="TICKER", help="Show all years for one ticker.")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to the SQLite database.")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        print("Run: python database/seed.py")
        return

    conn = sqlite3.connect(db_path)

    print_summary(conn)

    if args.ticker:
        print_ticker_detail(conn, args.ticker)
    elif args.failed:
        print_failed_detail(conn)
    else:
        print_sector_breakdown(conn)

    conn.close()


if __name__ == "__main__":
    main()
