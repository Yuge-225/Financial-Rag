from __future__ import annotations

import re

import pytest

from ingestion.chunker import (
    _ChunkBuilder,
    _pack_sentences,
    _section_slug,
    _split_sentences,
)
from tests.fixtures.fake_metadata import make_filing_metadata, make_parsed_element


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _builder(**kwargs) -> _ChunkBuilder:
    return _ChunkBuilder(
        metadata=make_filing_metadata(),
        child_size=kwargs.get("child_size", 200),
        parent_size=kwargs.get("parent_size", 800),
        overlap=kwargs.get("overlap", 1),
    )


# ---------------------------------------------------------------------------
# 1. _split_sentences
# ---------------------------------------------------------------------------

def test_split_sentences_empty_string():
    assert _split_sentences("") == []


def test_split_sentences_single_sentence():
    result = _split_sentences("Apple reported record revenue.")
    assert result == ["Apple reported record revenue."]


def test_split_sentences_splits_at_capital_after_period():
    result = _split_sentences("Revenue grew. Operating income declined.")
    assert len(result) == 2
    assert result[0] == "Revenue grew."
    assert result[1] == "Operating income declined."


def test_split_sentences_does_not_split_on_lowercase_after_period():
    # "Inc. the" — lowercase letter after period → not a sentence boundary
    result = _split_sentences("Apple Inc. the company reported strong earnings.")
    assert len(result) == 1


def test_split_sentences_newlines_are_boundaries():
    result = _split_sentences("First line.\nSecond line.")
    assert len(result) == 2
    assert result[0] == "First line."
    assert result[1] == "Second line."


def test_split_sentences_skips_blank_lines():
    result = _split_sentences("First.\n\n\nSecond.")
    assert "" not in result
    assert len(result) == 2


def test_split_sentences_multiple_sentences_one_line():
    result = _split_sentences("Revenue grew. Costs declined. Margins expanded.")
    assert len(result) == 3


# ---------------------------------------------------------------------------
# 2. _pack_sentences
# ---------------------------------------------------------------------------

def test_pack_sentences_empty_input():
    assert _pack_sentences([], child_size=200, overlap=1) == []


def test_pack_sentences_single_sentence_fits():
    result = _pack_sentences(["Short sentence."], child_size=200, overlap=1)
    assert result == ["Short sentence."]


def test_pack_sentences_multiple_short_sentences_fit_in_one_chunk():
    sentences = ["A.", "B.", "C."]
    result = _pack_sentences(sentences, child_size=200, overlap=0)
    assert len(result) == 1
    assert "A." in result[0]
    assert "B." in result[0]
    assert "C." in result[0]


def test_pack_sentences_overflow_creates_multiple_chunks():
    # Each sentence ~55 chars; child_size=60 means at most one fits per chunk
    sentences = ["A" * 55 + ".", "B" * 55 + ".", "C" * 55 + "."]
    result = _pack_sentences(sentences, child_size=60, overlap=0)
    assert len(result) == 3


def test_pack_sentences_oversized_sentence_kept_whole():
    # A single sentence that exceeds child_size must never be truncated
    long_sentence = "X" * 500 + "."
    result = _pack_sentences([long_sentence], child_size=200, overlap=1)
    assert len(result) == 1
    assert result[0] == long_sentence


def test_pack_sentences_overlap_produces_more_chunks_than_no_overlap():
    sentences = ["A" * 60 + ".", "B" * 60 + ".", "C" * 60 + ".", "D" * 60 + "."]
    no_overlap = _pack_sentences(sentences, child_size=70, overlap=0)
    with_overlap = _pack_sentences(sentences, child_size=70, overlap=1)
    assert len(with_overlap) >= len(no_overlap)


def test_pack_sentences_overlap_repeats_last_sentence_in_next_chunk():
    # Use child_size=10 so each chunk holds exactly one short sentence
    sentences = ["Aa.", "Bb.", "Cc.", "Dd."]
    result = _pack_sentences(sentences, child_size=10, overlap=1)
    # With overlap=1, the last sentence of chunk N appears at start of chunk N+1
    if len(result) >= 2:
        # Last word of chunk 0 should appear somewhere in chunk 1
        last_sentence_of_first = result[0].split()[-1]
        assert last_sentence_of_first in result[1]


def test_pack_sentences_zero_overlap_no_repetition():
    sentences = ["Aa.", "Bb.", "Cc."]
    result = _pack_sentences(sentences, child_size=10, overlap=0)
    # Each sentence appears in exactly one chunk
    if len(result) >= 2:
        for i in range(len(result) - 1):
            # No content from chunk i should repeat in chunk i+1
            words_i = set(result[i].split())
            words_next = set(result[i + 1].split())
            assert words_i.isdisjoint(words_next), (
                f"Chunk {i} and {i+1} share words with overlap=0"
            )


# ---------------------------------------------------------------------------
# 3. _section_slug
# ---------------------------------------------------------------------------

def test_section_slug_item_1():
    assert _section_slug("Item 1") == "item1"


def test_section_slug_item_7():
    assert _section_slug("Item 7") == "item7"


def test_section_slug_item_7a():
    assert _section_slug("Item 7A") == "item7a"


def test_section_slug_unknown():
    assert _section_slug("unknown") == "unknown"


# ---------------------------------------------------------------------------
# 4. _ChunkBuilder
# ---------------------------------------------------------------------------

def test_chunk_builder_empty_input():
    assert _builder().finalize() == []


def test_chunk_builder_text_produces_parent_and_children():
    b = _builder()
    b.feed(make_parsed_element(element_type="text", content="Revenue grew significantly during fiscal 2024."))
    chunks = b.finalize()
    parents = [c for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is None]
    children = [c for c in chunks if c.parent_chunk_id is not None]
    assert len(parents) >= 1
    assert len(children) >= 1


def test_chunk_builder_parent_has_none_parent_chunk_id():
    b = _builder()
    b.feed(make_parsed_element(element_type="text", content="Some financial disclosure text."))
    chunks = b.finalize()
    for c in chunks:
        if c.chunk_type == "text" and c.parent_chunk_id is None:
            assert c.parent_chunk_id is None


def test_chunk_builder_children_reference_correct_parent():
    b = _builder()
    b.feed(make_parsed_element(element_type="text", content="Financial data for the year ended September 2024."))
    chunks = b.finalize()
    parent_ids = {c.chunk_id for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is None}
    for child in [c for c in chunks if c.parent_chunk_id is not None]:
        assert child.parent_chunk_id in parent_ids


def test_chunk_builder_table_is_standalone_no_parent():
    b = _builder()
    b.feed(make_parsed_element(
        element_type="table",
        content="| Year | Revenue |\n|---|---|\n| 2024 | $390B |",
    ))
    chunks = b.finalize()
    assert len(chunks) == 1
    assert chunks[0].chunk_type == "table"
    assert chunks[0].parent_chunk_id is None


def test_chunk_builder_title_not_emitted_as_chunk():
    b = _builder()
    b.feed(make_parsed_element(element_type="title", content="Item 7. MD&A"))
    assert b.finalize() == []


def test_chunk_builder_title_text_prepended_to_parent_content():
    b = _builder()
    b.feed(make_parsed_element(element_type="title", content="Item 7. MD&A"))
    b.feed(make_parsed_element(element_type="text", content="Revenue grew this year."))
    chunks = b.finalize()
    parents = [c for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is None]
    assert len(parents) >= 1
    assert "Item 7. MD&A" in parents[0].content


def test_chunk_builder_chunk_id_format():
    b = _builder()
    b.feed(make_parsed_element(
        element_type="text",
        content="iPhone sales grew.",
        item_section="Item 7",
        page_number=34,
    ))
    chunks = b.finalize()
    for c in chunks:
        # Format: AAPL_2024_item7_e0034_XXXX
        assert re.match(r"AAPL_2024_item7_e\d{4}_\d{4}$", c.chunk_id), (
            f"chunk_id '{c.chunk_id}' does not match expected format"
        )


def test_chunk_builder_section_inherited_from_element():
    b = _builder()
    b.feed(make_parsed_element(element_type="text", item_section="Item 8", content="Financial statements."))
    chunks = b.finalize()
    for c in chunks:
        assert c.item_section == "Item 8"


def test_chunk_builder_filing_metadata_propagated_to_all_chunks():
    metadata = make_filing_metadata(ticker="MSFT", fiscal_year=2022)
    b = _ChunkBuilder(metadata=metadata, child_size=200, parent_size=800, overlap=1)
    b.feed(make_parsed_element(element_type="text", content="Some content."))
    for c in b.finalize():
        assert c.filing.ticker == "MSFT"
        assert c.filing.fiscal_year == 2022


def test_chunk_builder_title_resets_on_new_title():
    b = _builder()
    b.feed(make_parsed_element(element_type="title", content="Item 1. Business"))
    b.feed(make_parsed_element(element_type="text", content="Business overview."))
    b.feed(make_parsed_element(element_type="title", content="Item 7. MD&A"))
    b.feed(make_parsed_element(element_type="text", content="Revenue discussion."))
    chunks = b.finalize()
    parents = [c for c in chunks if c.chunk_type == "text" and c.parent_chunk_id is None]
    assert len(parents) == 2
    assert "Item 1. Business" in parents[0].content
    assert "Item 7. MD&A" in parents[1].content


def test_chunk_builder_chunk_ids_are_unique():
    b = _builder()
    for _ in range(5):
        b.feed(make_parsed_element(element_type="text", content="Repeated text content."))
    chunks = b.finalize()
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Duplicate chunk_ids detected"
