from __future__ import annotations

import csv
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from bs4 import BeautifulSoup, NavigableString

from models import FilingMetadata, ParsedElement
from observability.logger import get_layer_logger

logger = get_layer_logger("layer2_parser")

DB_PATH = Path("database/state.db")
TICKERS_CSV = Path("data/tickers.csv")
PARSED_DIR = Path("data/parsed")

# Matches "Item 7", "Item 7.", "Item 7A", "ITEM 7A." — SEC-required section headings.
# Reliable across all companies and years because the text content is mandated by SEC.
_ITEM_RE = re.compile(r"(?i)\bitem\s+(\d+[A-Za-z]?)\b\.?")

# XBRL patterns: the ix:header block is in a hidden <div> at the top of the file;
# inline ix: tags wrap financial figures throughout the body.
_XBRL_HEADER_RE = re.compile(r"<ix:header.*?</ix:header>", re.DOTALL | re.IGNORECASE)
_XBRL_TAG_RE = re.compile(r"</?ix:[A-Za-z]+[^>]*>", re.IGNORECASE)


@dataclass
class _RawElement:
    """Internal pre-state-machine element, shared across all three parsing tiers."""
    type: Literal["text", "table", "title"]
    content: str


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_filing(metadata: FilingMetadata) -> tuple[list[ParsedElement], Literal["high", "medium", "low"]]:
    """Parse one 10-K HTML file into a structured element list.

    Returns (elements, quality) where quality reflects which tier succeeded.
    Raises only if all three tiers fail (should not happen on valid HTML).
    """
    html_path = Path(metadata.file_path)
    raw: list[_RawElement] | None = None
    quality: Literal["high", "medium", "low"]

    # Tier 1: unstructured (ML-based structure detection)
    try:
        raw = _parse_with_unstructured(html_path)
        quality = "high"
        logger.info(
            f"{metadata.ticker} {metadata.fiscal_year}: unstructured ok "
            f"({len(raw)} raw elements)"
        )
    except Exception as exc:
        logger.warning(
            f"{metadata.ticker} {metadata.fiscal_year}: unstructured failed "
            f"({exc!r}), falling back to BS4"
        )

    # Tier 2: BeautifulSoup (structure-agnostic DOM walk + regex)
    if raw is None:
        try:
            raw = _parse_with_bs4(html_path)
            quality = "medium"
            logger.warning(
                f"{metadata.ticker} {metadata.fiscal_year}: BS4 fallback used "
                f"({len(raw)} raw elements)"
            )
        except Exception as exc:
            logger.warning(
                f"{metadata.ticker} {metadata.fiscal_year}: BS4 failed "
                f"({exc!r}), falling back to plain text"
            )

    # Tier 3: plain text (last resort — no table structure, regex only)
    if raw is None:
        raw = _parse_plain_text(html_path)
        quality = "low"
        logger.warning(
            f"{metadata.ticker} {metadata.fiscal_year}: plain-text fallback used "
            f"({len(raw)} raw elements)"
        )

    elements = _build_elements(raw, metadata)
    return elements, quality


def parse_all_filings(
    db_path: Path = DB_PATH,
    tickers: list[str] | None = None,
) -> None:
    """Parse all filings whose parsing_status is 'pending'.

    Args:
        tickers: Optional list of ticker symbols to process. If None, all pending
                 filings are processed. Pass e.g. ["AAPL"] for single-company runs.
    """
    ticker_info = _load_ticker_info()

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        if tickers:
            placeholders = ",".join("?" * len(tickers))
            rows = conn.execute(
                f"""
                SELECT ps.ticker, ps.fiscal_year,
                       fs.cik, fs.file_path, fs.file_hash
                FROM parsing_status ps
                JOIN filing_status fs
                  ON ps.ticker = fs.ticker AND ps.fiscal_year = fs.fiscal_year
                WHERE ps.status = 'pending'
                  AND fs.status = 'done'
                  AND ps.ticker IN ({placeholders})
                ORDER BY ps.ticker, ps.fiscal_year
                """,
                tickers,
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT ps.ticker, ps.fiscal_year,
                       fs.cik, fs.file_path, fs.file_hash
                FROM parsing_status ps
                JOIN filing_status fs
                  ON ps.ticker = fs.ticker AND ps.fiscal_year = fs.fiscal_year
                WHERE ps.status = 'pending'
                  AND fs.status = 'done'
                ORDER BY ps.ticker, ps.fiscal_year
                """
            ).fetchall()

    logger.info(f"Found {len(rows)} filings to parse")

    for row in rows:
        ticker = row["ticker"]
        fiscal_year = row["fiscal_year"]

        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE parsing_status SET status='parsing', updated_at=CURRENT_TIMESTAMP "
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
            elements, quality = parse_filing(metadata)
            out_path = _write_output(elements, metadata, quality)

            with sqlite3.connect(db_path) as conn:
                _update_db(
                    conn, ticker, fiscal_year,
                    status="done",
                    quality=quality,
                    element_count=len(elements),
                    output_path=out_path,
                )
            logger.info(
                f"{ticker} {fiscal_year}: done — {len(elements)} elements, "
                f"quality={quality}, path={out_path}"
            )

        except Exception as exc:
            logger.error(f"{ticker} {fiscal_year}: failed — {exc}", exc_info=True)
            with sqlite3.connect(db_path) as conn:
                _update_db(
                    conn, ticker, fiscal_year,
                    status="failed",
                    error_msg=str(exc)[:500],
                )


# ---------------------------------------------------------------------------
# Parsing tiers
# ---------------------------------------------------------------------------

def _parse_with_unstructured(html_path: Path) -> list[_RawElement]:
    from unstructured.partition.html import partition_html

    html = html_path.read_text(encoding="utf-8", errors="replace")
    html = _clean_xbrl(html)
    us_elements = partition_html(text=html)

    raw: list[_RawElement] = []
    for elem in us_elements:
        content = str(elem).strip()
        if not content:
            continue
        category = elem.category
        if category == "Title":
            elem_type: Literal["text", "table", "title"] = "title"
        elif category == "Table":
            elem_type = "table"
        else:
            elem_type = "text"
        raw.append(_RawElement(type=elem_type, content=content))

    return raw


def _parse_with_bs4(html_path: Path) -> list[_RawElement]:
    """Structure-agnostic DOM walk.

    Does NOT rely on CSS styles or company-specific tag patterns.
    Only universal rules:
      - <table> tags → Markdown (standard HTML across all filers)
      - Any text matching Item X regex → title
      - Everything else → text
    """
    html = html_path.read_text(encoding="utf-8", errors="replace")
    html = _clean_xbrl(html)
    soup = BeautifulSoup(html, "lxml")

    # Remove noise: hidden containers (ix:header lands here), scripts, styles
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()
    for tag in soup.find_all(["script", "style", "head"]):
        tag.decompose()

    raw: list[_RawElement] = []
    pending: list[str] = []

    # Tags that mark a logical block boundary — flush accumulated text before/after
    _BLOCK = {
        "div", "p", "section", "article",
        "li", "ul", "ol",
        "h1", "h2", "h3", "h4", "h5", "h6",
        "br", "hr",
    }

    def flush() -> None:
        text = " ".join(pending).strip()
        pending.clear()
        if not text or len(text) < 3:
            return
        elem_type = "title" if _ITEM_RE.search(text) else "text"
        raw.append(_RawElement(type=elem_type, content=text))

    def walk(node: object) -> None:
        if isinstance(node, NavigableString):
            text = str(node).strip()
            if text:
                pending.append(text)
            return

        if not hasattr(node, "name") or not node.name:
            return

        # Tables: emit as Markdown, do not recurse into their children
        if node.name == "table":
            flush()
            md = _table_to_markdown(node)
            if md.strip():
                raw.append(_RawElement(type="table", content=md))
            return

        is_block = node.name in _BLOCK
        if is_block:
            flush()
        for child in node.children:
            walk(child)
        if is_block:
            flush()

    body = soup.find("body") or soup
    walk(body)
    flush()

    return raw


def _parse_plain_text(html_path: Path) -> list[_RawElement]:
    """Last-resort tier: strip all HTML tags, apply regex only. No table detection."""
    html = html_path.read_text(encoding="utf-8", errors="replace")
    html = _clean_xbrl(html)
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text(separator="\n")

    raw: list[_RawElement] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or len(line) < 3:
            continue
        elem_type = "title" if _ITEM_RE.search(line) else "text"
        raw.append(_RawElement(type=elem_type, content=line))
    return raw


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _clean_xbrl(html: str) -> str:
    """Strip XBRL markup while preserving the wrapped text content.

    Two passes:
      1. Remove the entire hidden ix:header block (XBRL taxonomy metadata).
      2. Strip inline ix: wrapper tags but keep their text content, e.g.
         <ix:nonFraction>93,736</ix:nonFraction> → 93,736
    """
    html = _XBRL_HEADER_RE.sub("", html)
    html = _XBRL_TAG_RE.sub("", html)
    return html


def _table_to_markdown(table_tag: object) -> str:
    """Convert a BeautifulSoup <table> element to a Markdown table string.

    Expands each cell by its colspan so that all rows share the same column
    grid. After expansion, columns that are empty in every row are removed
    (these are HTML spacer columns). Tables where every cell is empty after
    pruning are discarded entirely (layout tables used for visual formatting).
    """
    rows = table_tag.find_all("tr")
    if not rows:
        return ""

    grid: list[list[str]] = []
    for row in rows:
        cells = row.find_all(["td", "th"])
        row_data: list[str] = []
        for cell in cells:
            text = cell.get_text(separator=" ", strip=True)
            # Expand cell across its column span; extra slots are left empty
            colspan = max(1, int(cell.get("colspan", 1)))
            row_data.append(text)
            row_data.extend([""] * (colspan - 1))
        grid.append(row_data)

    if not grid:
        return ""

    max_cols = max(len(r) for r in grid)
    for row in grid:
        while len(row) < max_cols:
            row.append("")

    # Remove columns that are empty across every row (HTML spacer columns)
    keep_cols = [c for c in range(max_cols) if any(row[c] for row in grid)]
    if not keep_cols:
        return ""  # All columns empty → layout/formatting table, discard

    grid = [[row[c] for c in keep_cols] for row in grid]

    # Remove rows that are still entirely blank after column pruning
    grid = [row for row in grid if any(cell for cell in row)]
    if not grid:
        return ""

    n_cols = len(grid[0])
    lines: list[str] = []
    for i, row in enumerate(grid):
        lines.append("| " + " | ".join(row) + " |")
        if i == 0:
            lines.append("|" + "|".join(["---"] * n_cols) + "|")

    return "\n".join(lines)


def _build_elements(
    raw: list[_RawElement],
    metadata: FilingMetadata,
) -> list[ParsedElement]:
    """Apply the Item-section state machine and assign sequential element indices.

    page_number = 1-based sequential index (not a physical page — EDGAR HTML has none).
    item_section is updated whenever a title element matches the Item X regex.

    Known limitation: if a filer's Table of Contents is rendered in plain div/span HTML
    (not inside a <table>), the ToC entries fire the state machine early and the actual
    section content gets mis-tagged. This affects table-heavy filers like JPM.
    The unstructured Tier 1 parser handles this correctly; BS4 Tier 2 does not.
    """
    current_section = "unknown"
    result: list[ParsedElement] = []

    for idx, elem in enumerate(raw):
        if elem.type == "title":
            m = _ITEM_RE.search(elem.content)
            if m:
                current_section = f"Item {m.group(1).upper()}"

        result.append(
            ParsedElement(
                element_type=elem.type,
                item_section=current_section,
                content=elem.content,
                page_number=idx + 1,
                filing=metadata,
            )
        )

    return result


def _write_output(
    elements: list[ParsedElement],
    metadata: FilingMetadata,
    quality: str,
) -> Path:
    """Serialize parsed elements to data/parsed/{ticker}/{fiscal_year}/parsed_elements.json."""
    out_dir = PARSED_DIR / metadata.ticker / str(metadata.fiscal_year)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "parsed_elements.json"

    payload = {
        "metadata": {
            "ticker": metadata.ticker,
            "fiscal_year": metadata.fiscal_year,
            "quality": quality,
            "element_count": len(elements),
            "parsed_at": datetime.now(timezone.utc).isoformat(),
            # Clarify that page_number is a sequential element index, not a real page number.
            "page_number_type": "element_index",
        },
        "elements": [e.model_dump(mode="json") for e in elements],
    }

    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def _update_db(
    conn: sqlite3.Connection,
    ticker: str,
    fiscal_year: int,
    status: str,
    quality: str | None = None,
    element_count: int | None = None,
    output_path: Path | None = None,
    error_msg: str | None = None,
) -> None:
    conn.execute(
        """
        UPDATE parsing_status
        SET status        = ?,
            quality       = ?,
            element_count = ?,
            output_path   = ?,
            error_msg     = ?,
            parsed_at     = CURRENT_TIMESTAMP,
            updated_at    = CURRENT_TIMESTAMP
        WHERE ticker = ? AND fiscal_year = ?
        """,
        (
            status, quality, element_count,
            str(output_path) if output_path else None,
            error_msg, ticker, fiscal_year,
        ),
    )
    conn.commit()


def _load_ticker_info() -> dict[str, dict]:
    """Load ticker → {company_name, cik, sector} from tickers.csv."""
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
    """Reconstruct a FilingMetadata from DB row + tickers.csv.

    filing_date defaults to Jan 1 of fiscal_year because the DB does not store it.
    This placeholder propagates into ParsedElement.filing but is not used for parsing.
    """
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
    parse_all_filings()
