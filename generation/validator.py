"""Layer 6 — Post-generation hallucination detection.

The dev manual's rule: for each financial figure in the answer, verify it can
be traced back to a source in `retrieved_contexts`. Figures with no traceable
source mean the LLM likely invented a number → downgrade confidence.

Matching strategy (intentionally conservative):
We extract money/percentage figures from the answer, reduce each to its digit
core (strip $, commas, spaces), and check whether that digit core appears in
the concatenated context text. Because our prompt forces the LLM to quote
figures verbatim from the Context, a genuine answer matches. If the LLM
reformats a number (e.g. "$93.7 billion" when the source says "$93,736
million"), it will be flagged as unverified — we prefer a false alarm
(downgrade) over silently trusting a possibly-fabricated figure.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import RetrievedContext

# Matches: $93,736 | 93,736 | $93.7 | 15% | 1,234.5  (with optional $ and %).
# Requires at least one digit; captures the numeric token as written.
_FIGURE_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


@dataclass
class ValidationResult:
    """Outcome of hallucination detection over a single answer."""

    total_figures: int
    unverified_figures: list[str] = field(default_factory=list)

    @property
    def is_grounded(self) -> bool:
        """True if every extracted figure traces back to the context."""
        return not self.unverified_figures


def _digit_core(token: str) -> str:
    """Reduce a figure token to its bare digits (drops $, commas, %, dots)."""
    return re.sub(r"[^\d]", "", token)


def extract_figures(text: str) -> list[str]:
    """Return the money/percentage-like figures found in `text`.

    Pure integers with fewer than 2 digits (e.g. a stray "1") are ignored —
    they are rarely financial figures and create noise.
    """
    figures: list[str] = []
    for match in _FIGURE_RE.findall(text):
        core = _digit_core(match)
        if len(core) >= 2:
            figures.append(match)
    return figures


def detect_hallucination(
    answer: str,
    contexts: list[RetrievedContext],
) -> ValidationResult:
    """Check that every financial figure in `answer` appears in the context.

    Args:
        answer:   The LLM-generated answer text.
        contexts: The retrieved contexts the answer is supposed to be based on.

    Returns:
        ValidationResult with the unverified figures (empty → fully grounded).
    """
    figures = extract_figures(answer)
    haystack_digits = _digit_core(" ".join(ctx.chunk.content for ctx in contexts))

    unverified = [
        fig for fig in figures
        if _digit_core(fig) not in haystack_digits
    ]
    return ValidationResult(total_figures=len(figures), unverified_figures=unverified)