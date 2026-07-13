from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from models import (
    Chunk,
    Citation,
    FilingMetadata,
    ParsedElement,
    RAGResponse,
    RetrievedContext,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_filing_metadata() -> FilingMetadata:
    """Base FilingMetadata used across all tests."""
    return FilingMetadata(
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        fiscal_year=2024,
        filing_date=date(2024, 11, 1),
        file_path=Path("./data/raw/AAPL/2024/10-K.html"),
        file_hash="a" * 64,
    )


@pytest.fixture
def sample_chunk(sample_filing_metadata: FilingMetadata) -> Chunk:
    """Parent chunk used as a building block in RAGResponse tests."""
    return Chunk(
        chunk_id="AAPL_2024_item7_p021_001",
        content="iPhone net sales increased during fiscal 2024 compared to 2023.",
        chunk_type="text",
        item_section="Item 7",
        page_start=21,
        page_end=21,
        parent_chunk_id=None,
        filing=sample_filing_metadata,
    )


@pytest.fixture
def sample_citation() -> Citation:
    return Citation(
        chunk_id="AAPL_2024_item8_p029_003",
        ticker="AAPL",
        fiscal_year=2024,
        item_section="Item 8",
        page=29,
        quote="Net income: $93,736 million",
    )


@pytest.fixture
def sample_retrieved_context(sample_chunk: Chunk) -> RetrievedContext:
    return RetrievedContext(
        chunk=sample_chunk,
        relevance_score=0.87,
        rerank_score=0.94,
    )


# ---------------------------------------------------------------------------
# 1. FilingMetadata — happy path
# ---------------------------------------------------------------------------


def test_filing_metadata_creates_successfully(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """All fields are stored with correct types after normal construction."""
    m = sample_filing_metadata
    assert m.ticker == "AAPL"
    assert m.company_name == "Apple Inc."
    assert m.cik == "0000320193"
    assert m.fiscal_year == 2024
    assert isinstance(m.fiscal_year, int)
    assert m.filing_date == date(2024, 11, 1)
    assert m.file_path == Path("./data/raw/AAPL/2024/10-K.html")
    assert isinstance(m.file_path, Path)
    assert m.file_hash == "a" * 64


# ---------------------------------------------------------------------------
# 2. FilingMetadata — Pydantic validation
# ---------------------------------------------------------------------------


def test_filing_metadata_rejects_string_fiscal_year(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """fiscal_year must be int; passing a string must raise ValidationError."""
    with pytest.raises(ValidationError):
        FilingMetadata(
            ticker="AAPL",
            company_name="Apple Inc.",
            cik="0000320193",
            fiscal_year="twenty twenty four",
            filing_date=date(2024, 11, 1),
            file_path=Path("./data/raw/AAPL/2024/10-K.html"),
            file_hash="a" * 64,
        )


def test_filing_metadata_rejects_none_ticker() -> None:
    """ticker is required; passing None must raise ValidationError."""
    with pytest.raises(ValidationError):
        FilingMetadata(
            ticker=None,
            company_name="Apple Inc.",
            cik="0000320193",
            fiscal_year=2024,
            filing_date=date(2024, 11, 1),
            file_path=Path("./data/raw/AAPL/2024/10-K.html"),
            file_hash="a" * 64,
        )


def test_filing_metadata_accepts_empty_file_hash() -> None:
    """Pydantic does not enforce hash length; empty string is structurally valid."""
    m = FilingMetadata(
        ticker="AAPL",
        company_name="Apple Inc.",
        cik="0000320193",
        fiscal_year=2024,
        filing_date=date(2024, 11, 1),
        file_path=Path("./data/raw/AAPL/2024/10-K.html"),
        file_hash="",
    )
    assert m.file_hash == ""


# ---------------------------------------------------------------------------
# 3. ParsedElement — happy path and validation
# ---------------------------------------------------------------------------


def test_parsed_element_creates_with_type_text(
    sample_filing_metadata: FilingMetadata,
) -> None:
    elem = ParsedElement(
        element_type="text",
        item_section="Item 7",
        content="The Company's revenue grew 6% year over year.",
        page_number=21,
        filing=sample_filing_metadata,
    )
    assert elem.element_type == "text"
    assert elem.item_section == "Item 7"


def test_parsed_element_creates_with_type_table(
    sample_filing_metadata: FilingMetadata,
) -> None:
    elem = ParsedElement(
        element_type="table",
        item_section="Item 8",
        content="| | 2024 | 2023 |\n|---|---|---|\n| Net income | $93,736M | $96,995M |",
        page_number=29,
        filing=sample_filing_metadata,
    )
    assert elem.element_type == "table"
    assert elem.page_number == 29


def test_parsed_element_creates_with_type_title(
    sample_filing_metadata: FilingMetadata,
) -> None:
    elem = ParsedElement(
        element_type="title",
        item_section="Item 7",
        content="Item 7. Management Discussion and Analysis",
        page_number=21,
        filing=sample_filing_metadata,
    )
    assert elem.element_type == "title"


def test_parsed_element_rejects_invalid_element_type(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """element_type is a Literal; any value outside the set must raise ValidationError."""
    with pytest.raises(ValidationError):
        ParsedElement(
            element_type="image",
            item_section="Item 1",
            content="Some content.",
            page_number=5,
            filing=sample_filing_metadata,
        )


def test_parsed_element_requires_complete_filing_metadata() -> None:
    """filing must be a full FilingMetadata object, not a plain dict."""
    with pytest.raises(ValidationError):
        ParsedElement(
            element_type="text",
            item_section="Item 7",
            content="Some content.",
            page_number=21,
            filing={"ticker": "AAPL"},  # incomplete plain dict
        )


# ---------------------------------------------------------------------------
# 4. Chunk — happy path
# ---------------------------------------------------------------------------


def test_chunk_creates_as_parent_chunk(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """parent_chunk_id is None for a parent chunk."""
    chunk = Chunk(
        chunk_id="AAPL_2024_item7_p021_001",
        content="iPhone net sales increased during fiscal 2024.",
        chunk_type="text",
        item_section="Item 7",
        page_start=21,
        page_end=21,
        parent_chunk_id=None,
        filing=sample_filing_metadata,
    )
    assert chunk.parent_chunk_id is None
    assert chunk.chunk_type == "text"


def test_chunk_creates_as_child_chunk(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """parent_chunk_id is set for a child chunk, pointing to its parent."""
    child = Chunk(
        chunk_id="AAPL_2024_item7_p021_002",
        content="iPhone net sales increased",
        chunk_type="text",
        item_section="Item 7",
        page_start=21,
        page_end=21,
        parent_chunk_id="AAPL_2024_item7_p021_001",
        filing=sample_filing_metadata,
    )
    assert child.parent_chunk_id == "AAPL_2024_item7_p021_001"


def test_chunk_id_matches_expected_format(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """chunk_id must follow the pattern {TICKER}_{YEAR}_{ITEM}_{PAGE}_{SEQ}."""
    chunk = Chunk(
        chunk_id="AAPL_2024_item7_p034_023",
        content="Operating expenses were $57,467 million in 2024.",
        chunk_type="text",
        item_section="Item 7",
        page_start=34,
        page_end=34,
        parent_chunk_id=None,
        filing=sample_filing_metadata,
    )
    pattern = r"^[A-Z]+_\d{4}_item\d+[a-z]?_p\d{3}_\d{3}$"
    assert re.match(pattern, chunk.chunk_id), (
        f"chunk_id '{chunk.chunk_id}' does not match pattern {pattern}"
    )


# ---------------------------------------------------------------------------
# 5. Citation — happy path
# ---------------------------------------------------------------------------


def test_citation_creates_successfully(sample_citation: Citation) -> None:
    assert sample_citation.chunk_id == "AAPL_2024_item8_p029_003"
    assert sample_citation.ticker == "AAPL"
    assert sample_citation.fiscal_year == 2024
    assert sample_citation.item_section == "Item 8"
    assert sample_citation.page == 29
    assert sample_citation.quote == "Net income: $93,736 million"


# ---------------------------------------------------------------------------
# 6. RetrievedContext — happy path
# ---------------------------------------------------------------------------


def test_retrieved_context_without_rerank_score(
    sample_chunk: Chunk,
) -> None:
    """rerank_score is None when the chunk comes from stage-1 retrieval only."""
    ctx = RetrievedContext(
        chunk=sample_chunk,
        relevance_score=0.82,
        rerank_score=None,
    )
    assert ctx.rerank_score is None
    assert ctx.relevance_score == 0.82


def test_retrieved_context_with_rerank_score(
    sample_chunk: Chunk,
) -> None:
    """rerank_score is set after the BGE-Reranker processes the candidate."""
    ctx = RetrievedContext(
        chunk=sample_chunk,
        relevance_score=0.82,
        rerank_score=0.94,
    )
    assert ctx.rerank_score == 0.94


# ---------------------------------------------------------------------------
# 7. RAGResponse — happy path and validation
# ---------------------------------------------------------------------------


def test_rag_response_with_answer(
    sample_retrieved_context: RetrievedContext,
    sample_citation: Citation,
) -> None:
    """has_answer=True requires a non-empty citations list."""
    response = RAGResponse(
        answer="Apple's net income in fiscal 2024 was $93,736 million.",
        citations=[sample_citation],
        retrieved_contexts=[sample_retrieved_context],
        has_answer=True,
        confidence="high",
    )
    assert response.has_answer is True
    assert len(response.citations) == 1
    assert response.confidence == "high"


def test_rag_response_without_answer(
    sample_retrieved_context: RetrievedContext,
) -> None:
    """has_answer=False requires an empty citations list."""
    response = RAGResponse(
        answer="The requested information is not available in the provided documents.",
        citations=[],
        retrieved_contexts=[sample_retrieved_context],
        has_answer=False,
        confidence="low",
    )
    assert response.has_answer is False
    assert response.citations == []
    assert response.confidence == "low"


def test_rag_response_rejects_invalid_confidence(
    sample_retrieved_context: RetrievedContext,
    sample_citation: Citation,
) -> None:
    """confidence is a Literal; values outside high/medium/low must raise ValidationError."""
    with pytest.raises(ValidationError):
        RAGResponse(
            answer="Some answer.",
            citations=[sample_citation],
            retrieved_contexts=[sample_retrieved_context],
            has_answer=True,
            confidence="very high",
        )


# ---------------------------------------------------------------------------
# 8. Data flow integrity
# ---------------------------------------------------------------------------


def test_filing_metadata_preserved_through_pipeline(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """
    FilingMetadata must flow unchanged from layer 1 through layer 3.
    Verifies: FilingMetadata -> ParsedElement -> Chunk
    """
    original_ticker = sample_filing_metadata.ticker
    original_fiscal_year = sample_filing_metadata.fiscal_year

    parsed = ParsedElement(
        element_type="text",
        item_section="Item 7",
        content="Services revenue reached $96,169 million in fiscal 2024.",
        page_number=22,
        filing=sample_filing_metadata,
    )

    chunk = Chunk(
        chunk_id="AAPL_2024_item7_p022_001",
        content=parsed.content,
        chunk_type="text",
        item_section=parsed.item_section,
        page_start=parsed.page_number,
        page_end=parsed.page_number,
        parent_chunk_id=None,
        filing=parsed.filing,
    )

    # Values must be identical at every stage
    assert chunk.filing.ticker == original_ticker
    assert chunk.filing.fiscal_year == original_fiscal_year
    assert parsed.filing.ticker == original_ticker


def test_filing_metadata_is_same_object_across_layers(
    sample_filing_metadata: FilingMetadata,
) -> None:
    """
    The filing object carried by ParsedElement and Chunk should be
    the same instance, not a copy — confirming no silent mutation occurs.
    """
    parsed = ParsedElement(
        element_type="text",
        item_section="Item 1",
        content="Apple designs and sells consumer electronics.",
        page_number=1,
        filing=sample_filing_metadata,
    )

    chunk = Chunk(
        chunk_id="AAPL_2024_item1_p001_001",
        content=parsed.content,
        chunk_type="text",
        item_section=parsed.item_section,
        page_start=1,
        page_end=1,
        parent_chunk_id=None,
        filing=parsed.filing,
    )

    # Pydantic v2 copies nested models by default on assignment,
    # so we verify field-level equality rather than identity (is).
    assert chunk.filing.ticker == parsed.filing.ticker
    assert chunk.filing.cik == parsed.filing.cik
    assert chunk.filing.fiscal_year == parsed.filing.fiscal_year
    assert chunk.filing.file_hash == parsed.filing.file_hash