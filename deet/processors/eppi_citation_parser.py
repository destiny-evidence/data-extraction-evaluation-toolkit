"""Parse raw EPPI citation markup into page and highlight fields."""

import re
from dataclasses import dataclass

from deet.data_models.eppi import EppiItemAttributeFullTextDetails
from deet.utils.text_normalisation import clean_extracted_text

# ``Page 7:`` (case-insensitive); captures the page number.
_PAGE_PATTERN = re.compile(r"Page\s+(\d+)\s*:", re.IGNORECASE)
# Highlight span between EPPI start/end markers; markers are structure — do not
# strip them before matching.
_HIGHLIGHT_PATTERN = re.compile(r"\[¬s\](.*?)\[¬e\]", re.DOTALL)
# Unclosed highlight: ``[¬s]`` present but no ``[¬e]`` — take remainder of text.
_UNCLOSED_HIGHLIGHT_PATTERN = re.compile(r"\[¬s\](.*)", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ParsedEppiCitation:
    """
    Structured fields extracted from a raw EPPI ``Text`` citation block.

    Attributes
        page: Page number from a ``Page N:`` prefix, or ``None`` if absent/invalid.
        highlight_text: Cleaned highlight content (quotes/residual markup removed).
        raw: Original input string retained for audit.

    """

    page: int | None
    highlight_text: str
    raw: str


def parse_eppi_citation_text(raw_text: str) -> ParsedEppiCitation:
    """
    Parse raw EPPI ``item_attribute_full_text_details`` markup.

    Operates on **raw** markup so ``[¬s]`` / ``[¬e]`` can be used as structure.
    Extracted highlight fragments are cleaned via :func:`clean_extracted_text`.

    Example::

        Page 7:
        [¬s]"Odds ratio[¬e]"

    yields ``page=7``, ``highlight_text="Odds ratio"``.

    Args:
        raw_text: Raw EPPI ``Text`` field value.

    Returns:
        :class:`ParsedEppiCitation` with best-effort page and highlight fields.

    """
    raw = raw_text or ""
    page = _extract_page(raw)
    highlight_text = _extract_highlight(raw)
    return ParsedEppiCitation(page=page, highlight_text=highlight_text, raw=raw)


def highlight_spans_from_raw_text(raw_text: str) -> list[str]:
    """
    Return each cleaned highlight span from one EPPI ``Text`` value.

    Closed ``[¬s]...[¬e]`` spans stay separate so a prediction can match any
    one of them. Quotes are stripped per span. When no span is closed, fall
    back to the single highlight from :func:`parse_eppi_citation_text`
    (unclosed marker, or plain text with a ``Page N:`` prefix removed).

    The joined highlight used for ``citation_highlight_text`` is unchanged.

    Args:
        raw_text: Raw EPPI ``Text`` field value.

    Returns:
        Cleaned spans in order. Empty fragments are omitted. Empty input
        yields ``[]``.

    """
    raw = raw_text or ""
    closed = _HIGHLIGHT_PATTERN.findall(raw)
    if closed:
        spans: list[str] = []
        for part in closed:
            span = clean_extracted_text(part)
            if span:
                spans.append(span)
        return spans

    single = parse_eppi_citation_text(raw).highlight_text
    return [single] if single else []


def highlight_spans_from_details(
    details: list[EppiItemAttributeFullTextDetails] | None,
) -> list[str]:
    """
    Return cleaned highlight spans from every full-text detail entry.

    Each detail is parsed on its own. Several ``[¬s]...[¬e]`` spans inside
    one ``Text`` are not joined.

    Args:
        details: EPPI full-text details, or ``None`` when the annotation has
            none.

    Returns:
        Spans in detail order. Empty input yields ``[]``.

    """
    spans: list[str] = []
    for detail in details or []:
        text = detail.text
        if text is not None and text.strip():
            spans.extend(highlight_spans_from_raw_text(text))
    return spans


def parse_eppi_citations_from_details(
    details: list[EppiItemAttributeFullTextDetails],
) -> list[ParsedEppiCitation]:
    """
    Parse each EPPI full-text detail entry independently.

    Args:
        details: List of :class:`EppiItemAttributeFullTextDetails` (use ``[]`` when
            absent).

    Returns:
        One :class:`ParsedEppiCitation` per detail with a non-empty ``text``.
        Empty input yields ``[]``.

    """
    parsed: list[ParsedEppiCitation] = []
    for detail in details:
        text = detail.text
        if text is not None and text.strip():
            parsed.append(parse_eppi_citation_text(text))
    return parsed


def format_parsed_citations(
    citations: list[ParsedEppiCitation],
) -> tuple[str, str]:
    """
    Join multiple parsed citations for CSV export.

    Uses ``": "`` as the separator (same convention as the raw
    ``item_attribute_full_text_details`` column).

    Args:
        citations: Parsed citation list (may be empty).

    Returns:
        ``(citation_page, citation_highlight_text)`` strings. Missing pages are
        omitted from the page string; empty highlights are omitted from the
        highlight string.

    """
    pages = [str(c.page) for c in citations if c.page is not None]
    highlights = [c.highlight_text for c in citations if c.highlight_text]
    return ": ".join(pages), ": ".join(highlights)


def _extract_page(raw: str) -> int | None:
    """Return the first ``Page N:`` number in ``raw``, or ``None``."""
    match = _PAGE_PATTERN.search(raw)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _extract_highlight(raw: str) -> str:
    """
    Extract and clean highlight text from EPPI markup.

    Prefer closed ``[¬s]...[¬e]`` spans (joined with a space when several exist).
    Fall back to unclosed ``[¬s]...`` remainder, then to plain text with the page
    prefix removed when no markup is present.
    """
    closed = _HIGHLIGHT_PATTERN.findall(raw)
    if closed:
        cleaned_parts = [clean_extracted_text(part) for part in closed]
        return " ".join(part for part in cleaned_parts if part)

    unclosed = _UNCLOSED_HIGHLIGHT_PATTERN.search(raw)
    if unclosed is not None:
        return clean_extracted_text(unclosed.group(1))

    # Plain text: strip a leading ``Page N:`` prefix if present, then clean.
    without_page = _PAGE_PATTERN.sub("", raw, count=1)
    return clean_extracted_text(without_page)
