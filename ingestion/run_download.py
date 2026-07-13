"""
Run the full Layer 1 download pipeline against the real database.

Downloads all pending / retryable filings and saves them to data/raw/.
Progress is logged to both console and logs/layer1_download.log.

Usage:
    python -m ingestion.run_download

Monitor in another terminal:
    python -m database.inspect_db
    python -m database.inspect_db --failed
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from ingestion.downloader import Downloader
from observability.logger import get_layer_logger

DB_PATH = Path("database/state.db")
OUTPUT_DIR = Path("data/raw")

logger = get_layer_logger("layer1_download")


async def main() -> None:
    if not DB_PATH.exists():
        logger.error("Database not found at %s — run: python -m database.seed", DB_PATH)
        return

    logger.info("=" * 60)
    logger.info("Layer 1 Download Pipeline")
    logger.info("Database : %s", DB_PATH)
    logger.info("Output   : %s", OUTPUT_DIR)
    logger.info("=" * 60)

    downloader = Downloader(db_path=DB_PATH, output_dir=OUTPUT_DIR)
    await downloader.run()

    logger.info("=" * 60)
    logger.info("Run 'python -m database.inspect_db' to see final status")
    logger.info("Run 'python -m database.inspect_db --failed' to review errors")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
