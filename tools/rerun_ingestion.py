"""One-key re-ingestion for AAPL after the Layer 1 fiscal-year (off-by-one) fix.

The downloader previously selected the 10-K one fiscal year too late (matched on
filingDate instead of reportDate). The fix is in place; this script rebuilds the
whole AAPL corpus from scratch with the corrected downloader:

    STEP 0  reset AAPL status rows to 'pending' + delete old artifacts
            (data/raw, data/parsed, data/chunks, and the ENTIRE ChromaDB)
    STEP 1  Layer 1  download   → data/raw/AAPL/*
    STEP 2  Layer 2  parse      → data/parsed/AAPL/*
    STEP 3  Layer 3  chunk      → data/chunks/AAPL/*
    STEP 4  Layer 4  embed      → ChromaDB filings_tech

Each step prints the per-year status table and stops if any year is not 'done'.

Run in the project venv (chromadb / sentence-transformers needed):
    .venv/bin/python -m tools.rerun_ingestion
"""
from __future__ import annotations

import asyncio
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DB_PATH = Path("database/state.db")
TICKER = "AAPL"

_ARTIFACT_DIRS = [
    Path("data/raw/AAPL"),
    Path("data/parsed/AAPL"),
    Path("data/chunks/AAPL"),
    Path("data/chroma_db"),   # entire vector store (option a: full wipe)
]

_RESETS = {
    "filing_status": "status='pending', retry_count=0, file_path=NULL, file_hash=NULL, error_msg=NULL",
    "parsing_status": "status='pending', quality=NULL, element_count=NULL, output_path=NULL, error_msg=NULL, parsed_at=NULL",
    "chunking_status": "status='pending', chunk_count=NULL, parent_count=NULL, child_count=NULL, table_count=NULL, output_path=NULL, error_msg=NULL, chunked_at=NULL",
    "embedding_status": "status='pending', collection_name=NULL, model_name=NULL, embedded_count=NULL, child_count=NULL, error_msg=NULL, embedded_at=NULL",
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def banner(title: str) -> None:
    log("\n" + "=" * 64)
    log(title)
    log("=" * 64)


def print_status(table: str, cols: list[str]) -> list[sqlite3.Row]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"SELECT * FROM {table} WHERE ticker=? ORDER BY fiscal_year", (TICKER,)
    ).fetchall()
    conn.close()
    log(f"  {table} ({len(rows)} rows):")
    for r in rows:
        log("    " + " | ".join(f"{c}={r[c]}" for c in cols))
    return rows


def all_done(table: str) -> tuple[bool, list[str]]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        f"SELECT fiscal_year, status FROM {table} WHERE ticker=?", (TICKER,)
    ).fetchall()
    conn.close()
    if not rows:
        return False, ["<no rows>"]
    bad = [f"{r['fiscal_year']}={r['status']}" for r in rows if r["status"] != "done"]
    return (not bad), bad


def reset_and_clean() -> None:
    banner("STEP 0: reset status + delete old artifacts")
    conn = sqlite3.connect(DB_PATH)
    for table, assignment in _RESETS.items():
        n = conn.execute(
            f"UPDATE {table} SET {assignment} WHERE ticker=?", (TICKER,)
        ).rowcount
        log(f"  reset {table}: {n} rows → pending")
    conn.commit()
    conn.close()

    for path in _ARTIFACT_DIRS:
        if path.exists():
            shutil.rmtree(path)
            log(f"  deleted {path}")
        else:
            log(f"  (absent) {path}")


def step_download() -> bool:
    banner("STEP 1: Layer 1 — download (fixed reportDate selection)")
    from ingestion.downloader import Downloader

    asyncio.run(Downloader(db_path=DB_PATH, output_dir=Path("data/raw")).run())
    print_status("filing_status", ["fiscal_year", "status", "file_hash"])
    ok, bad = all_done("filing_status")
    if not ok:
        log(f"  STOP: download incomplete → {bad}")
    return ok


def step_parse() -> bool:
    banner("STEP 2: Layer 2 — parse")
    from ingestion.parser import parse_all_filings

    parse_all_filings(tickers=[TICKER])
    print_status("parsing_status", ["fiscal_year", "status", "quality", "element_count"])
    ok, bad = all_done("parsing_status")
    if not ok:
        log(f"  STOP: parse incomplete → {bad}")
    return ok


def step_chunk() -> bool:
    banner("STEP 3: Layer 3 — chunk")
    from ingestion.chunker import chunk_all_filings

    chunk_all_filings(tickers=[TICKER])
    print_status("chunking_status", ["fiscal_year", "status", "child_count", "parent_count", "table_count"])
    ok, bad = all_done("chunking_status")
    if not ok:
        log(f"  STOP: chunk incomplete → {bad}")
    return ok


def step_embed() -> bool:
    banner("STEP 4: Layer 4 — embed")
    from ingestion.vectorizer import embed_all_filings

    embed_all_filings(tickers=[TICKER])
    print_status("embedding_status", ["fiscal_year", "status", "embedded_count", "collection_name"])
    ok, bad = all_done("embedding_status")
    if not ok:
        log(f"  STOP: embed incomplete → {bad}")
    return ok


def main() -> None:
    if not DB_PATH.exists():
        log(f"Database not found at {DB_PATH}")
        sys.exit(1)

    reset_and_clean()

    for step in (step_download, step_parse, step_chunk, step_embed):
        if not step():
            log("\nRe-ingestion halted — fix the failing step above and re-run.")
            sys.exit(1)

    banner("RE-INGESTION COMPLETE")
    log("Next: .venv/bin/python -m tools.ask \"What was Apple's net income in fiscal 2024?\"")


if __name__ == "__main__":
    main()
