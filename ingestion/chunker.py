"""Layer 3: Chunking strategy.

Converts parsed elements into retrieval-ready Chunk objects:
  - table elements  → one chunk per table (never split; splitting destroys row-column structure)
  - text elements   → parent-child architecture
      parent (~parent_size chars): returned to the LLM for rich context
      children (~child_size chars each): embedded in the vector store for precise retrieval
  - title elements  → prepended to every text chunk under that title; not emitted standalone

Child chunking uses sentence-boundary splitting with configurable sentence overlap:
  - Children always start and end at sentence boundaries (no mid-sentence cuts)
  - The last `overlap` sentences of child N are repeated at the start of child N+1,
    ensuring cross-boundary retrieval coverage.

chunk_id format: {TICKER}_{YEAR}_{ITEM}_e{IDX}_{SEQ}
  e{IDX} = element index from ParsedElement.page_number (not a physical page — EDGAR HTML has none)
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from models import Chunk, FilingMetadata, ParsedElement
from observability.logger import get_layer_logger

logger = get_layer_logger("layer3_chunker")

DB_PATH    = Path("database/state.db")
PARSED_DIR = Path("data/parsed")
CHUNKS_DIR = Path("data/chunks")
TICKERS_CSV = Path("data/tickers.csv")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_parsed(parsed_path: Path) -> tuple[FilingMetadata, list[ParsedElement]]:
    """Load a parsed_elements.json and reconstruct typed objects.

    Also used by chunk_inspector.py for in-process re-chunking with live sliders.
    """
    data = json.loads(parsed_path.read_text(encoding="utf-8"))
    if not data["elements"]:
        raise ValueError(f"No elements in {parsed_path}")

    raw_filing = data["elements"][0]["filing"]
    raw_filing = {**raw_filing, "file_path": Path(raw_filing["file_path"])}
    metadata = FilingMetadata.model_validate(raw_filing)

    elements = [
        ParsedElement.model_validate({**e, "filing": metadata})
        for e in data["elements"]
    ]
    return metadata, elements


def chunk_filing(
    metadata: FilingMetadata,
    child_size: int = 200,
    parent_size: int = 800,
    overlap: int = 1,
) -> list[Chunk]:
    """Chunk one filing into Chunk objects.

    Reads from data/parsed/{ticker}/{fiscal_year}/parsed_elements.json.
    Returns a flat list: parent chunks, their children, and standalone table chunks.
    overlap: number of sentences repeated between adjacent child chunks (Strategy B).
    """
    parsed_path = PARSED_DIR / metadata.ticker / str(metadata.fiscal_year) / "parsed_elements.json"
    _, elements = load_parsed(parsed_path)

    builder = _ChunkBuilder(metadata, child_size, parent_size, overlap)
    for element in elements:
        builder.feed(element)
    return builder.finalize()


def chunk_all_filings(
    db_path: Path = DB_PATH,
    tickers: list[str] | None = None,
    child_size: int = 200,
    parent_size: int = 800,
    overlap: int = 1,
) -> None:
    """Chunk all filings that have been parsed (parsing_status = done) but not yet chunked.

    Auto-inserts chunking_status rows for newly eligible filings.
    Safe to re-run: already-done rows are skipped.
    overlap: sentence overlap between adjacent child chunks (Strategy B).
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        # Ensure chunking_status rows exist for all done parses
        conn.execute("""
            INSERT OR IGNORE INTO chunking_status (ticker, fiscal_year, status)
            SELECT ticker, fiscal_year, 'pending'
            FROM parsing_status
            WHERE status = 'done'
        """)
        conn.commit()

        # Fetch pending rows (optionally filtered by ticker)
        if tickers:
            placeholders = ",".join("?" * len(tickers))
            rows = conn.execute(
                f"""
                SELECT cs.ticker, cs.fiscal_year,
                       fs.cik, fs.file_path, fs.file_hash
                FROM chunking_status cs
                JOIN filing_status fs
                  ON cs.ticker = fs.ticker AND cs.fiscal_year = fs.fiscal_year
                WHERE cs.status = 'pending'
                  AND cs.ticker IN ({placeholders})
                ORDER BY cs.ticker, cs.fiscal_year
                """,
                tickers,
            ).fetchall()
        else:
            rows = conn.execute("""
                SELECT cs.ticker, cs.fiscal_year,
                       fs.cik, fs.file_path, fs.file_hash
                FROM chunking_status cs
                JOIN filing_status fs
                  ON cs.ticker = fs.ticker AND cs.fiscal_year = fs.fiscal_year
                WHERE cs.status = 'pending'
                ORDER BY cs.ticker, cs.fiscal_year
            """).fetchall()

    logger.info(f"Found {len(rows)} filings to chunk")

    ticker_info = _load_ticker_info()

    for row in rows:
        ticker = row["ticker"]
        fiscal_year = row["fiscal_year"]

        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE chunking_status SET status='chunking', updated_at=CURRENT_TIMESTAMP "
                "WHERE ticker=? AND fiscal_year=?",
                (ticker, fiscal_year),
            )

        try:
            metadata = _build_metadata(
                ticker=ticker,
                fiscal_year=fiscal_year,
                cik=row["cik"],
                file_path=row["file_path"],
                file_hash=row["file_hash"] or "",
                ticker_info=ticker_info,
            )
            chunks = chunk_filing(metadata, child_size=child_size, parent_size=parent_size, overlap=overlap)
            out_path = _write_output(chunks, metadata, child_size, parent_size)

            parents = sum(1 for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is None)
            children = sum(1 for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is not None)
            tables = sum(1 for c in chunks if c.chunk_type == "table")

            with sqlite3.connect(db_path) as conn:
                _update_db(
                    conn, ticker, fiscal_year,
                    status="done",
                    chunk_count=len(chunks),
                    parent_count=parents,
                    child_count=children,
                    table_count=tables,
                    child_size=child_size,
                    parent_size=parent_size,
                    output_path=out_path,
                )
            logger.info(
                f"{ticker} {fiscal_year}: done — {len(chunks)} chunks "
                f"(parents={parents}, children={children}, tables={tables}), path={out_path}"
            )

        except Exception as exc:
            logger.error(f"{ticker} {fiscal_year}: failed — {exc}", exc_info=True)
            with sqlite3.connect(db_path) as conn:
                _update_db(conn, ticker, fiscal_year, status="failed", error_msg=str(exc)[:500])


# ---------------------------------------------------------------------------
# Core chunking logic
# ---------------------------------------------------------------------------

# Sentence boundary: period/!/? followed by whitespace and an uppercase letter.
# Lowercase-starting words after punctuation (e.g. "Inc. the") are treated as
# continuing the same sentence, which handles most financial abbreviations correctly.
_SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')


def _split_sentences(text: str) -> list[str]:
    """Split text into sentence-level segments.

    Splits first at newlines (preserving list items and paragraph structure),
    then at sentence-end punctuation within each line.
    """
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = _SENT_RE.split(line)
        sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


def _pack_sentences(sentences: list[str], child_size: int, overlap: int) -> list[str]:
    """Pack sentences into child-sized chunks with sentence-level overlap.

    Each chunk contains as many complete sentences as fit within child_size.
    The last `overlap` sentences of chunk N are repeated at the start of chunk N+1.
    A single sentence that exceeds child_size is kept as its own chunk (never truncated).
    """
    if not sentences:
        return []

    chunks: list[str] = []
    i = 0
    while i < len(sentences):
        bucket: list[str] = []
        chars = 0
        j = i
        while j < len(sentences):
            sep = " " if bucket else ""
            add = len(sep) + len(sentences[j])
            if bucket and chars + add > child_size:
                break
            bucket.append(sentences[j])
            chars += add
            j += 1

        if not bucket:
            # Single sentence exceeds child_size — include it whole, never truncate
            bucket = [sentences[i]]
            j = i + 1

        chunks.append(" ".join(bucket))
        # Advance by at least 1; go back `overlap` sentences for the next chunk
        i = max(i + 1, j - overlap)

    return chunks


def _section_slug(section: str) -> str:
    """Normalize item section to a compact lowercase slug for chunk_id.
    "Item 7A" → "item7a", "unknown" → "unknown"
    """
    return re.sub(r"\s+", "", section).lower()


class _ChunkBuilder:
    """State machine that converts a stream of ParsedElements into Chunks.

    State:
      _current_title: the most recently seen title text; prepended to all subsequent text chunks
      _pending: accumulated text elements not yet flushed into parent+child chunks
    """

    def __init__(
        self,
        metadata: FilingMetadata,
        child_size: int,
        parent_size: int,
        overlap: int = 1,
    ) -> None:
        self.metadata = metadata
        self.child_size = child_size
        self.parent_size = parent_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._seq = 0
        self._current_title: str | None = None
        self._pending: list[ParsedElement] = []

    def feed(self, element: ParsedElement) -> None:
        if element.element_type == "title":
            self._flush()
            self._current_title = element.content
        elif element.element_type == "table":
            self._flush()
            self._emit_table(element)
        else:
            self._pending.append(element)

    def finalize(self) -> list[Chunk]:
        self._flush()
        return self.chunks

    # ── private ──────────────────────────────────────────────────────────────

    def _flush(self) -> None:
        if not self._pending:
            return
        title_prefix = (self._current_title + "\n") if self._current_title else ""
        for group in self._group_elements(self._pending, title_prefix):
            self._emit_parent_children(group, title_prefix)
        self._pending.clear()

    def _group_elements(
        self,
        elements: list[ParsedElement],
        title_prefix: str,
    ) -> list[list[ParsedElement]]:
        """Pack elements into groups where each group's text fits within parent_size."""
        groups: list[list[ParsedElement]] = []
        current: list[ParsedElement] = []
        chars = len(title_prefix)

        for elem in elements:
            # +1 for the newline separator between consecutive elements
            add = len(elem.content) + (1 if current else 0)
            if current and chars + add > self.parent_size:
                groups.append(current)
                current = [elem]
                chars = len(title_prefix) + len(elem.content)
            else:
                current.append(elem)
                chars += add

        if current:
            groups.append(current)
        return groups

    def _emit_parent_children(
        self,
        group: list[ParsedElement],
        title_prefix: str,
    ) -> None:
        body = "\n".join(e.content for e in group)
        parent_content = title_prefix + body
        page_start = group[0].page_number
        page_end = group[-1].page_number
        section = group[0].item_section

        parent_id = self._next_id(section, page_start)
        self.chunks.append(Chunk(
            chunk_id=parent_id,
            content=parent_content,
            chunk_type="text",
            item_section=section,
            page_start=page_start,
            page_end=page_end,
            parent_chunk_id=None,
            filing=self.metadata,
        ))

        for child in self._make_children(parent_content, parent_id, section, page_start, page_end):
            self.chunks.append(child)

    def _make_children(
        self,
        text: str,
        parent_id: str,
        section: str,
        page_start: int,
        page_end: int,
    ) -> list[Chunk]:
        sentences = _split_sentences(text)
        child_texts = _pack_sentences(sentences, self.child_size, self.overlap)
        children: list[Chunk] = []
        for content in child_texts:
            if content:
                children.append(Chunk(
                    chunk_id=self._next_id(section, page_start),
                    content=content,
                    chunk_type="text",
                    item_section=section,
                    page_start=page_start,
                    page_end=page_end,
                    parent_chunk_id=parent_id,
                    filing=self.metadata,
                ))
        return children

    def _emit_table(self, element: ParsedElement) -> None:
        self.chunks.append(Chunk(
            chunk_id=self._next_id(element.item_section, element.page_number),
            content=element.content,
            chunk_type="table",
            item_section=element.item_section,
            page_start=element.page_number,
            page_end=element.page_number,
            parent_chunk_id=None,
            filing=self.metadata,
        ))

    def _next_id(self, section: str, elem_idx: int) -> str:
        chunk_id = (
            f"{self.metadata.ticker}_{self.metadata.fiscal_year}"
            f"_{_section_slug(section)}_e{elem_idx:04d}_{self._seq:04d}"
        )
        self._seq += 1
        return chunk_id


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _write_output(
    chunks: list[Chunk],
    metadata: FilingMetadata,
    child_size: int,
    parent_size: int,
) -> Path:
    out_dir = CHUNKS_DIR / metadata.ticker / str(metadata.fiscal_year)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "chunks.json"

    parents = [c for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is None]
    children = [c for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is not None]
    tables = [c for c in chunks if c.chunk_type == "table"]

    payload = {
        "metadata": {
            "ticker": metadata.ticker,
            "fiscal_year": metadata.fiscal_year,
            "child_size": child_size,
            "parent_size": parent_size,
            "chunk_count": len(chunks),
            "parent_count": len(parents),
            "child_count": len(children),
            "table_count": len(tables),
            "chunked_at": datetime.now(timezone.utc).isoformat(),
        },
        "chunks": [c.model_dump(mode="json") for c in chunks],
    }

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def _update_db(
    conn: sqlite3.Connection,
    ticker: str,
    fiscal_year: int,
    status: str,
    chunk_count: int | None = None,
    parent_count: int | None = None,
    child_count: int | None = None,
    table_count: int | None = None,
    child_size: int | None = None,
    parent_size: int | None = None,
    output_path: Path | None = None,
    error_msg: str | None = None,
) -> None:
    conn.execute(
        """
        UPDATE chunking_status
        SET status       = ?,
            chunk_count  = ?,
            parent_count = ?,
            child_count  = ?,
            table_count  = ?,
            child_size   = ?,
            parent_size  = ?,
            output_path  = ?,
            error_msg    = ?,
            chunked_at   = CURRENT_TIMESTAMP,
            updated_at   = CURRENT_TIMESTAMP
        WHERE ticker = ? AND fiscal_year = ?
        """,
        (
            status, chunk_count, parent_count, child_count, table_count,
            child_size, parent_size,
            str(output_path) if output_path else None,
            error_msg, ticker, fiscal_year,
        ),
    )
    conn.commit()


def _load_ticker_info() -> dict[str, dict]:
    info: dict[str, dict] = {}
    with open(TICKERS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            info[row["ticker"]] = {
                "company_name": row.get("company_name", row["ticker"]),
                "cik": row.get("cik", ""),
            }
    return info


def _build_metadata(
    ticker: str,
    fiscal_year: int,
    cik: str,
    file_path: str,
    file_hash: str,
    ticker_info: dict[str, dict],
) -> FilingMetadata:
    company_name = ticker_info.get(ticker, {}).get("company_name", ticker)
    return FilingMetadata(
        ticker=ticker,
        company_name=company_name,
        cik=cik,
        fiscal_year=fiscal_year,
        filing_date=date(fiscal_year, 1, 1),
        file_path=Path(file_path),
        file_hash=file_hash,
    )


if __name__ == "__main__":
    chunk_all_filings(tickers=["AAPL"])
