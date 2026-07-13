from __future__ import annotations

import pytest
from bs4 import BeautifulSoup

from ingestion.parser import _RawElement, _build_elements, _clean_xbrl, _table_to_markdown
from tests.fixtures.fake_metadata import make_filing_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _table_tag(html: str):
    """Parse minimal HTML and return the first <table> BeautifulSoup tag."""
    return BeautifulSoup(html, "lxml").find("table")


def _raw(type_: str, content: str) -> _RawElement:
    return _RawElement(type=type_, content=content)


# ---------------------------------------------------------------------------
# 1. _clean_xbrl
# ---------------------------------------------------------------------------

def test_clean_xbrl_removes_header_block():
    html = "<html><body><ix:header>XBRL taxonomy data</ix:header><p>Real content</p></body></html>"
    result = _clean_xbrl(html)
    assert "XBRL taxonomy data" not in result
    assert "ix:header" not in result
    assert "Real content" in result


def test_clean_xbrl_strips_inline_ix_tags_preserves_content():
    html = "<p>Net income: <ix:nonFraction>93,736</ix:nonFraction> million</p>"
    result = _clean_xbrl(html)
    assert "ix:nonFraction" not in result
    assert "93,736" in result


def test_clean_xbrl_strips_multiline_ix_header():
    html = (
        "<html><body>"
        "<ix:header>\n  <ix:references/>\n  <ix:resources/>\n</ix:header>"
        "<p>Content after header</p>"
        "</body></html>"
    )
    result = _clean_xbrl(html)
    assert "<ix:header>" not in result
    assert "Content after header" in result


def test_clean_xbrl_leaves_plain_html_unchanged():
    html = "<html><body><p>Plain content without XBRL.</p></body></html>"
    assert _clean_xbrl(html) == html


# ---------------------------------------------------------------------------
# 2. _table_to_markdown
# ---------------------------------------------------------------------------

def test_table_to_markdown_basic_structure():
    html = """
    <table>
      <tr><th>Year</th><th>Revenue</th></tr>
      <tr><td>2024</td><td>$390B</td></tr>
    </table>
    """
    result = _table_to_markdown(_table_tag(html))
    assert "Year" in result
    assert "Revenue" in result
    assert "2024" in result
    assert "$390B" in result
    assert "---" in result  # separator row after header


def test_table_to_markdown_removes_spacer_columns():
    # The middle column is empty across all rows → should be pruned
    html = """
    <table>
      <tr><td>A</td><td></td><td>B</td></tr>
      <tr><td>C</td><td></td><td>D</td></tr>
    </table>
    """
    result = _table_to_markdown(_table_tag(html))
    for line in result.splitlines():
        if "|" in line and "---" not in line:
            # strip leading/trailing pipes and split
            inner = line.strip().strip("|")
            cols = [c.strip() for c in inner.split("|")]
            assert len(cols) == 2, f"Expected 2 cols after pruning, got {len(cols)}: {line}"


def test_table_to_markdown_expands_colspan():
    html = """
    <table>
      <tr><td colspan="3">Full Width Header</td></tr>
      <tr><td>A</td><td>B</td><td>C</td></tr>
    </table>
    """
    result = _table_to_markdown(_table_tag(html))
    # colspan=3 means the header row expands to 3 columns
    assert result != ""
    assert "Full Width Header" in result


def test_table_to_markdown_returns_empty_for_all_blank_table():
    html = """
    <table>
      <tr><td></td><td>   </td></tr>
      <tr><td>  </td><td></td></tr>
    </table>
    """
    result = _table_to_markdown(_table_tag(html))
    assert result == ""


def test_table_to_markdown_returns_empty_for_no_rows():
    html = "<table></table>"
    result = _table_to_markdown(_table_tag(html))
    assert result == ""


def test_table_to_markdown_income_statement_shape():
    html = """
    <table>
      <tr><th></th><th>2024</th><th>2023</th></tr>
      <tr><td>Net income</td><td>$93,736M</td><td>$96,995M</td></tr>
      <tr><td>Revenue</td><td>$390,758M</td><td>$383,285M</td></tr>
    </table>
    """
    result = _table_to_markdown(_table_tag(html))
    lines = [l for l in result.splitlines() if l.strip()]
    # header + separator + 2 data rows = 4 lines
    assert len(lines) == 4
    assert "Net income" in result
    assert "$93,736M" in result


# ---------------------------------------------------------------------------
# 3. _build_elements — section state machine
# ---------------------------------------------------------------------------

def test_build_elements_empty_input():
    assert _build_elements([], make_filing_metadata()) == []


def test_build_elements_assigns_sequential_page_numbers():
    raw = [_raw("text", "First."), _raw("text", "Second."), _raw("text", "Third.")]
    elements = _build_elements(raw, make_filing_metadata())
    assert [e.page_number for e in elements] == [1, 2, 3]


def test_build_elements_section_starts_as_unknown():
    raw = [_raw("text", "Content before any heading.")]
    elements = _build_elements(raw, make_filing_metadata())
    assert elements[0].item_section == "unknown"


def test_build_elements_updates_section_on_item_title():
    raw = [
        _raw("title", "Item 7. Management's Discussion and Analysis"),
        _raw("text", "Revenue grew significantly."),
    ]
    elements = _build_elements(raw, make_filing_metadata())
    assert elements[0].item_section == "Item 7"
    assert elements[1].item_section == "Item 7"


def test_build_elements_section_persists_across_multiple_elements():
    raw = [
        _raw("title", "Item 1. Business"),
        _raw("text", "We are Apple."),
        _raw("text", "We make iPhones."),
        _raw("table", "| Product | Revenue |"),
    ]
    elements = _build_elements(raw, make_filing_metadata())
    for e in elements:
        assert e.item_section == "Item 1"


def test_build_elements_multiple_section_transitions():
    raw = [
        _raw("text", "Before any heading."),
        _raw("title", "Item 1. Business"),
        _raw("text", "Business content."),
        _raw("title", "Item 7. MD&A"),
        _raw("text", "MD&A content."),
        _raw("title", "Item 8. Financial Statements"),
        _raw("text", "Financial content."),
    ]
    elements = _build_elements(raw, make_filing_metadata())
    assert elements[0].item_section == "unknown"
    assert elements[1].item_section == "Item 1"
    assert elements[2].item_section == "Item 1"
    assert elements[3].item_section == "Item 7"
    assert elements[4].item_section == "Item 7"
    assert elements[5].item_section == "Item 8"
    assert elements[6].item_section == "Item 8"


def test_build_elements_item_number_normalized_to_uppercase():
    # regex group is uppercased in _build_elements: f"Item {m.group(1).upper()}"
    raw = [_raw("title", "item 7a. Quantitative Disclosures")]
    elements = _build_elements(raw, make_filing_metadata())
    assert elements[0].item_section == "Item 7A"


def test_build_elements_preserves_element_content():
    content = "iPhone net sales increased during fiscal 2024."
    raw = [_raw("text", content)]
    elements = _build_elements(raw, make_filing_metadata())
    assert elements[0].content == content


def test_build_elements_propagates_filing_metadata():
    metadata = make_filing_metadata(ticker="MSFT", fiscal_year=2022)
    raw = [_raw("text", "Some content.")]
    elements = _build_elements(raw, metadata)
    assert elements[0].filing.ticker == "MSFT"
    assert elements[0].filing.fiscal_year == 2022


def test_build_elements_element_type_preserved():
    raw = [
        _raw("title", "Item 7. MD&A"),
        _raw("text", "Text content."),
        _raw("table", "| Col1 | Col2 |"),
    ]
    elements = _build_elements(raw, make_filing_metadata())
    assert elements[0].element_type == "title"
    assert elements[1].element_type == "text"
    assert elements[2].element_type == "table"
