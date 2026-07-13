"""
Layer 3 Chunk Inspector — dashboard-style debugging tool.

Workflow:
  1. Select a filing and adjust parameters (sliders sync with number inputs).
  2. Click "Confirm & Preview" — chunking runs ONCE, results appear below.
  3. Inspect stats and preview. Chunks are auto-saved to disk on confirm.

Usage (run from project root):
    streamlit run tools/chunk_inspector.py
"""

from __future__ import annotations

import sqlite3
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingestion.chunker import (
    DB_PATH,
    _ChunkBuilder,
    _update_db,
    _write_output,
    load_parsed,
)

PARSED_DIR = Path("data/parsed")
PREVIEW_LIMIT = 20  # max chunk groups shown at once; use section filter to navigate

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
_DEFAULTS = {
    # Logical parameter values (source of truth)
    "child_size": 200,
    "parent_size": 800,
    "overlap": 1,
    "preview_chunks": None,
    "preview_label": "",
    # Widget keys — must be initialized here so widgets don't receive both
    # value= and a session_state override simultaneously (Streamlit conflict).
    "_child_slider": 200,
    "_child_input": 200,
    "_parent_slider": 800,
    "_parent_input": 800,
    "_overlap": 1,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Chunk Inspector", layout="wide", page_icon="🔪")

# ---------------------------------------------------------------------------
# Sidebar — Control Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🗂️ Filing")
    json_files: list[Path] = sorted(PARSED_DIR.glob("*/*/parsed_elements.json"))
    if not json_files:
        st.error("No parsed files. Run Layer 2 first.")
        st.stop()

    selected_label = st.radio(
        "Select filing",
        [str(p) for p in json_files],
        label_visibility="collapsed",
    )
    json_path = Path(selected_label)
    ticker = json_path.parts[-3]
    year   = json_path.parts[-2]
    st.markdown(f"**Ticker:** `{ticker}`  \n**Year:** `{year}`")

    st.markdown("---")
    st.markdown("## ⚙️ Chunk Parameters")
    st.caption("Adjust, then click **Confirm** — chunking runs only on confirm.")

    # ── Child size: slider ↔ number input (two-way sync via session_state) ──
    def _on_child_slider() -> None:
        v = st.session_state["_child_slider"]
        st.session_state["child_size"] = v
        st.session_state["_child_input"] = v

    def _on_child_input() -> None:
        v = int(st.session_state["_child_input"])
        v = max(50, min(500, round(v / 25) * 25))  # snap to slider step
        st.session_state["child_size"] = v
        st.session_state["_child_slider"] = v

    st.markdown("**Child chunk size** (chars)")
    col_s, col_n = st.columns([3, 1])
    col_s.slider(
        "child_slider_label", 50, 500, step=25,
        key="_child_slider", on_change=_on_child_slider,
        label_visibility="collapsed",
    )
    col_n.number_input(
        "child_input_label", 50, 500, step=25,
        key="_child_input", on_change=_on_child_input,
        label_visibility="collapsed",
    )

    # ── Parent size: slider ↔ number input ──────────────────────────────────
    def _on_parent_slider() -> None:
        v = st.session_state["_parent_slider"]
        st.session_state["parent_size"] = v
        st.session_state["_parent_input"] = v

    def _on_parent_input() -> None:
        v = int(st.session_state["_parent_input"])
        v = max(200, min(2000, round(v / 50) * 50))
        st.session_state["parent_size"] = v
        st.session_state["_parent_slider"] = v

    st.markdown("**Parent chunk size** (chars)")
    col_s2, col_n2 = st.columns([3, 1])
    col_s2.slider(
        "parent_slider_label", 200, 2000, step=50,
        key="_parent_slider", on_change=_on_parent_slider,
        label_visibility="collapsed",
    )
    col_n2.number_input(
        "parent_input_label", 200, 2000, step=50,
        key="_parent_input", on_change=_on_parent_input,
        label_visibility="collapsed",
    )

    # ── Sentence overlap ─────────────────────────────────────────────────────
    def _on_overlap() -> None:
        st.session_state["overlap"] = st.session_state["_overlap"]

    st.markdown("**Sentence overlap**")
    st.slider(
        "overlap_label", 0, 3, step=1,
        key="_overlap", on_change=_on_overlap,
        label_visibility="collapsed",
        help="Sentences repeated between adjacent children. 0 = hard cut. 1–2 recommended.",
    )

    child_size  = st.session_state["child_size"]
    parent_size = st.session_state["parent_size"]
    overlap     = st.session_state["overlap"]

    if child_size >= parent_size:
        st.error("⚠️ Child size must be smaller than parent size.")
        st.stop()

    st.markdown("---")

    confirm = st.button(
        "▶ Confirm & Preview",
        type="primary",
        use_container_width=True,
        help="Run chunking with current parameters, save to disk, and show preview below.",
    )

    st.markdown("---")
    st.markdown("## 🔍 Preview Filters")
    # Populated after a confirm run; options come from session_state chunks
    existing_sections: list[str] = []
    if st.session_state["preview_chunks"]:
        existing_sections = sorted(
            set(c["item_section"] for c in st.session_state["preview_chunks"])
        )
    selected_sections = st.multiselect(
        "item_section", options=existing_sections, placeholder="All sections"
    )
    type_filter = st.multiselect(
        "Show chunk types",
        options=["parent", "table"],
        default=["parent", "table"],
    )


# ---------------------------------------------------------------------------
# Confirm handler — chunking runs HERE and only here
# ---------------------------------------------------------------------------
if confirm:
    if child_size >= parent_size:
        st.error("Child size must be smaller than parent size.")
        st.stop()

    with st.spinner(f"Chunking {ticker} {year} (child={child_size}, parent={parent_size}, overlap={overlap})…"):
        metadata, elements = load_parsed(json_path)
        builder = _ChunkBuilder(metadata, child_size, parent_size, overlap)
        for elem in elements:
            builder.feed(elem)
        chunks_list = builder.finalize()

        out_path = _write_output(chunks_list, metadata, child_size, parent_size)

        p_count = sum(1 for c in chunks_list if c.chunk_type == "text" and c.parent_chunk_id is None)
        c_count = sum(1 for c in chunks_list if c.chunk_type == "text" and c.parent_chunk_id is not None)
        t_count = sum(1 for c in chunks_list if c.chunk_type == "table")

        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO chunking_status (ticker, fiscal_year, status) VALUES (?,?,'pending')",
                (ticker, int(year)),
            )
            _update_db(
                conn, ticker, int(year),
                status="done",
                chunk_count=len(chunks_list),
                parent_count=p_count,
                child_count=c_count,
                table_count=t_count,
                child_size=child_size,
                parent_size=parent_size,
                output_path=out_path,
            )

        st.session_state["preview_chunks"] = [c.model_dump(mode="json") for c in chunks_list]
        st.session_state["preview_label"] = (
            f"{ticker} {year} · child={child_size} · parent={parent_size} · overlap={overlap}"
        )

    st.success(
        f"✅ Saved **{len(chunks_list)} chunks** → `{out_path}`  \n"
        f"parents={p_count} · children={c_count} · tables={t_count}"
    )


# ---------------------------------------------------------------------------
# Main area — only renders after at least one confirm
# ---------------------------------------------------------------------------
st.markdown("## 🔪 Layer 3 Chunk Inspector")

if st.session_state["preview_chunks"] is None:
    st.info(
        "**No preview yet.**  \n"
        "Select a filing, adjust parameters in the sidebar, then click **▶ Confirm & Preview**."
    )
    st.stop()

all_chunks = st.session_state["preview_chunks"]
st.caption(f"Showing results for: **{st.session_state['preview_label']}**")
st.markdown("---")

parents  = [c for c in all_chunks if c["chunk_type"] == "text" and c["parent_chunk_id"] is None]
children = [c for c in all_chunks if c["chunk_type"] == "text" and c["parent_chunk_id"] is not None]
tables   = [c for c in all_chunks if c["chunk_type"] == "table"]

# ── Metrics ──────────────────────────────────────────────────────────────────
avg_parent = int(sum(len(c["content"]) for c in parents) / len(parents)) if parents else 0
avg_child  = int(sum(len(c["content"]) for c in children) / len(children)) if children else 0

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Total",    len(all_chunks))
m2.metric("Parents",  len(parents),  help="Returned to LLM after retrieval")
m3.metric("Children", len(children), help="Embedded in vector store")
m4.metric("Tables",   len(tables),   help="Never split — one chunk per table")
m5.metric("Avg parent", f"{avg_parent} ch")
m6.metric("Avg child",  f"{avg_child} ch")

st.markdown("---")

# ── Charts ───────────────────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("#### Chunks by Section")
    section_counts = Counter(c["item_section"] for c in all_chunks)

    def _section_sort_key(name: str) -> tuple:
        # Sort by numeric part first, then alpha suffix.
        # "unknown" → (999, ""), "Item 7A" → (7, "A"), "Item 8" → (8, "")
        if name.lower() == "unknown":
            return (999, "")
        parts = name.split()
        if len(parts) >= 2:
            raw = parts[1]  # e.g. "7A", "1B", "10"
            num = int("".join(c for c in raw if c.isdigit()) or "0")
            suffix = "".join(c for c in raw if c.isalpha())
            return (num, suffix)
        return (0, name)

    sorted_sections = sorted(section_counts.items(), key=lambda x: _section_sort_key(x[0]))
    st.bar_chart({k: v for k, v in sorted_sections}, height=220)

with col_right:
    st.markdown("#### Parent Size Distribution")
    lengths = [len(c["content"]) for c in parents]
    if lengths:
        bin_size = max(50, (max(lengths) // 10))
        bins: dict[int, int] = {}
        for ln in lengths:
            b = (ln // bin_size) * bin_size
            bins[b] = bins.get(b, 0) + 1
        # Sort numerically, then format labels
        sorted_bins = {f"{b}–{b + bin_size}": cnt for b, cnt in sorted(bins.items())}
        st.bar_chart(sorted_bins, height=220)

st.markdown("---")

# ── Preview ───────────────────────────────────────────────────────────────────
st.markdown("#### Chunk Preview")

# Apply filters
show_parents = "parent" in type_filter
show_tables  = "table"  in type_filter

display_parents = parents if show_parents else []
display_tables  = tables  if show_tables  else []
if selected_sections:
    display_parents = [p for p in display_parents if p["item_section"] in selected_sections]
    display_tables  = [t for t in display_tables  if t["item_section"] in selected_sections]

total_groups = len(display_parents) + len(display_tables)
shown_groups = min(total_groups, PREVIEW_LIMIT)

if total_groups == 0:
    st.info("No chunks match current filters.")
    st.stop()

if total_groups > PREVIEW_LIMIT:
    st.caption(
        f"Showing first **{PREVIEW_LIMIT}** of {total_groups} chunk groups. "
        "Use the **item_section** filter to navigate to a specific section."
    )
else:
    st.caption(f"Showing all {total_groups} chunk groups.")

# Build parent → children lookup
children_by_parent: dict[str, list[dict]] = {}
for c in children:
    children_by_parent.setdefault(c["parent_chunk_id"], []).append(c)

rendered = 0

# ── Parent chunks ─────────────────────────────────────────────────────────
for parent in display_parents:
    if rendered >= PREVIEW_LIMIT:
        break
    kids = children_by_parent.get(parent["chunk_id"], [])
    label = (
        f"📄 **{parent['chunk_id']}**  ·  {parent['item_section']}  ·  "
        f"{len(parent['content'])} chars  ·  {len(kids)} children"
    )
    with st.expander(label, expanded=False):
        tab_p, tab_c = st.tabs(
            ["Parent → LLM", f"Children ×{len(kids)} → Vector Store"]
        )
        with tab_p:
            st.code(parent["content"], language=None)
        with tab_c:
            for i, kid in enumerate(kids, 1):
                st.markdown(
                    f"<div style='padding:8px 12px; background:#fffbeb; "
                    f"border-left:3px solid #f59e0b; border-radius:4px; margin-bottom:8px;'>"
                    f"<small><code>{kid['chunk_id']}</code> · {len(kid['content'])} chars</small>"
                    f"<pre style='margin:6px 0 0 0; font-size:12px; "
                    f"white-space:pre-wrap; font-family:monospace;'>"
                    f"{kid['content']}</pre></div>",
                    unsafe_allow_html=True,
                )
    rendered += 1

# ── Table chunks ──────────────────────────────────────────────────────────
for table in display_tables:
    if rendered >= PREVIEW_LIMIT:
        break
    label = (
        f"📊 **{table['chunk_id']}**  ·  {table['item_section']}  ·  "
        f"{len(table['content'])} chars"
    )
    with st.expander(label, expanded=False):
        st.caption("One chunk per table — never split.")
        st.markdown(table["content"])
    rendered += 1
