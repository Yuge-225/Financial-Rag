"""
Layer 2 Parse Inspector — standalone debugging tool.

Left  : filtered parsed_elements.json (select any text to search)
Right : original 10-K HTML — matching text is highlighted orange on selection

Usage (run from project root):
    streamlit run tools/parse_inspector.py
"""

import html as html_lib
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingestion.parser import _clean_xbrl

PARSED_DIR = Path("data/parsed")
RAW_DIR    = Path("data/raw")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Parse Inspector", layout="wide")
st.title("Layer 2 Parse Inspector")
st.caption("Select any text in the JSON panel → it will be highlighted in the HTML panel.")

# ---------------------------------------------------------------------------
# Sidebar: file selector
# ---------------------------------------------------------------------------
st.sidebar.header("JSON Source Files")

json_files: list[Path] = sorted(PARSED_DIR.glob("*/*/parsed_elements.json"))
if not json_files:
    st.error(f"No parsed files found under `{PARSED_DIR}/`. Run Layer 2 first.")
    st.stop()

file_labels = [str(p) for p in json_files]
selected_label = st.sidebar.radio("Select filing", file_labels)
json_path = Path(selected_label)

ticker    = json_path.parts[-3]
year      = json_path.parts[-2]
html_path = RAW_DIR / ticker / year / "10-K.html"

st.sidebar.markdown(f"**Ticker:** {ticker}  \n**Year:** {year}")

# ---------------------------------------------------------------------------
# Load files (cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_elements(path: str) -> tuple[dict, list[dict]]:
    """Return (metadata_dict, elements_list) with the filing field stripped."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = data["metadata"]
    elements = [
        {k: v for k, v in e.items() if k != "filing"}
        for e in data["elements"]
    ]
    return meta, elements


@st.cache_data
def load_html_clean(path: str) -> str:
    """Return cleaned HTML: XBRL stripped, HTML entities decoded."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    return html_lib.unescape(_clean_xbrl(raw))


meta, all_elements = load_elements(str(json_path))

if not html_path.exists():
    st.error(f"HTML not found: {html_path}")
    st.stop()

html_clean = load_html_clean(str(html_path))

# ---------------------------------------------------------------------------
# Sidebar: filters (all optional, combinable)
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("Filters")

all_sections = sorted(set(e.get("item_section", "") for e in all_elements))
all_types    = sorted(set(e.get("element_type", "") for e in all_elements))

selected_sections = st.sidebar.multiselect(
    "item_section",
    options=all_sections,
    placeholder="All sections",
)
selected_types = st.sidebar.multiselect(
    "element_type",
    options=all_types,
    placeholder="All types",
)
content_query = st.sidebar.text_input(
    "content contains",
    placeholder="keyword search…",
)

# Apply filters — only active when a value is set
filtered = all_elements
if selected_sections:
    filtered = [e for e in filtered if e.get("item_section") in selected_sections]
if selected_types:
    filtered = [e for e in filtered if e.get("element_type") in selected_types]
if content_query.strip():
    q = content_query.strip().lower()
    filtered = [e for e in filtered if q in e.get("content", "").lower()]

total   = len(all_elements)
showing = len(filtered)
st.sidebar.caption(f"Showing **{showing}** of {total} elements")

if showing == 0:
    st.warning("No elements match the current filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Stats row
# ---------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total elements", total)
col2.metric("Filtered",       showing)
col3.metric("Quality",        meta["quality"])
col4.metric("Page index type", meta.get("page_number_type", "element_index"))

# ---------------------------------------------------------------------------
# Build the two-panel HTML component
# ---------------------------------------------------------------------------
compact  = {"metadata": meta, "elements": filtered}
json_str = json.dumps(compact, indent=2, ensure_ascii=False)


def _js_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")


json_for_js = _js_escape(json_str)
html_for_js = _js_escape(html_clean)

component_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    height: 100vh;
    overflow: hidden;
  }}

  #toolbar {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 12px;
    background: #1f2937;
    color: #f9fafb;
    font-size: 12px;
    border-bottom: 1px solid #374151;
  }}
  #toolbar span {{ opacity: 0.6; }}
  #status-badge {{
    margin-left: auto;
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 11px;
    background: #374151;
    color: #9ca3af;
    transition: all 0.2s;
  }}
  #status-badge.found  {{ background: #065f46; color: #6ee7b7; }}
  #status-badge.missed {{ background: #7f1d1d; color: #fca5a5; }}

  #panels {{
    display: flex;
    height: calc(100vh - 36px);
  }}

  /* ---- LEFT: JSON ---- */
  #left-panel {{
    width: 50%;
    border-right: 2px solid #374151;
    overflow-y: auto;
    background: #0d1117;
  }}
  #left-panel-header {{
    position: sticky;
    top: 0;
    background: #161b22;
    padding: 6px 12px;
    font-size: 11px;
    color: #8b949e;
    border-bottom: 1px solid #30363d;
    user-select: none;
  }}
  #json-content {{
    padding: 12px;
    color: #c9d1d9;
    font-family: "JetBrains Mono", "Fira Code", "Cascadia Code", monospace;
    font-size: 12px;
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
    user-select: text;
    cursor: text;
  }}
  .j-key  {{ color: #79c0ff; }}
  .j-str  {{ color: #a5d6ff; }}
  .j-num  {{ color: #79c0ff; }}
  .j-bool {{ color: #ff7b72; }}
  .j-null {{ color: #ff7b72; }}

  /* ---- RIGHT: HTML ---- */
  #right-panel {{
    width: 50%;
    overflow-y: auto;
    background: #ffffff;
  }}
  #right-panel-header {{
    position: sticky;
    top: 0;
    background: #f8f9fa;
    padding: 6px 12px;
    font-size: 11px;
    color: #6c757d;
    border-bottom: 1px solid #dee2e6;
    user-select: none;
  }}
  #html-content {{
    padding: 16px;
    font-size: 13px;
    line-height: 1.6;
  }}
  mark.hl {{
    background: #FF6B35;
    color: #000;
    padding: 2px 4px;
    border-radius: 4px;
    font-weight: 700;
    scroll-margin-top: 80px;
  }}
</style>
</head>
<body>

<div id="toolbar">
  <strong>Parse Inspector</strong>
  <span>|  Select text in JSON → highlighted in HTML</span>
  <span id="status-badge">waiting for selection</span>
</div>

<div id="panels">

  <!-- LEFT: JSON -->
  <div id="left-panel">
    <div id="left-panel-header">parsed_elements.json  (filing field omitted · filtered view)</div>
    <div id="json-content"></div>
  </div>

  <!-- RIGHT: HTML -->
  <div id="right-panel">
    <div id="right-panel-header">Original 10-K HTML  (XBRL stripped)</div>
    <div id="html-content"></div>
  </div>

</div>

<script>
const jsonStr = `{json_for_js}`;
const htmlStr = `{html_for_js}`;

document.getElementById('json-content').innerHTML = syntaxHighlightJSON(jsonStr);
document.getElementById('html-content').innerHTML = htmlStr;

const badge = document.getElementById('status-badge');
let debounce;

document.addEventListener('mouseup', function (e) {{
  if (!e.target.closest('#left-panel')) return;
  clearTimeout(debounce);
  debounce = setTimeout(function () {{
    const sel = window.getSelection().toString().trim();
    if (sel.length < 3) return;
    search(sel);
  }}, 150);
}});

function search(text) {{
  const container = document.getElementById('html-content');
  container.querySelectorAll('mark.hl').forEach(function (m) {{
    const t = document.createTextNode(m.textContent);
    m.parentNode.replaceChild(t, m);
  }});
  container.normalize();

  const found = highlightFirst(container, text);
  if (found) {{
    const mark = container.querySelector('mark.hl');
    if (mark) mark.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
    badge.textContent = '✓ found: "' + text.substring(0, 45) + (text.length > 45 ? '…' : '') + '"';
    badge.className = 'found';
  }} else {{
    badge.textContent = '✗ not found: "' + text.substring(0, 45) + (text.length > 45 ? '…' : '') + '"';
    badge.className = 'missed';
  }}
}}

function highlightFirst(root, text) {{
  const lowerText = text.toLowerCase();
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, null);
  let node;
  while ((node = walker.nextNode())) {{
    const content = node.textContent;
    const idx = content.toLowerCase().indexOf(lowerText);
    if (idx >= 0) {{
      const before = document.createTextNode(content.substring(0, idx));
      const mark   = document.createElement('mark');
      mark.className = 'hl';
      mark.textContent = content.substring(idx, idx + text.length);
      const after  = document.createTextNode(content.substring(idx + text.length));
      const parent = node.parentNode;
      parent.replaceChild(after, node);
      parent.insertBefore(mark, after);
      parent.insertBefore(before, mark);
      return true;
    }}
  }}
  return false;
}}

function syntaxHighlightJSON(json) {{
  json = json.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  return json.replace(
    /("(\\u[a-zA-Z0-9]{{4}}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
    function (match) {{
      let cls = 'j-num';
      if (/^"/.test(match)) {{
        cls = /:$/.test(match) ? 'j-key' : 'j-str';
      }} else if (/true|false/.test(match)) {{
        cls = 'j-bool';
      }} else if (/null/.test(match)) {{
        cls = 'j-null';
      }}
      return '<span class="' + cls + '">' + match + '</span>';
    }}
  );
}}
</script>
</body>
</html>
"""

st.components.v1.html(component_html, height=720, scrolling=False)
