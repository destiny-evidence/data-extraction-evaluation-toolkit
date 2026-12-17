"""Helpers for source-fidelity checks and row-level match status."""

import re
from collections.abc import Sequence

from rapidfuzz.distance import Levenshtein

from deet.data_models.base import AttributeType
from deet.utils.text_normalisation import normalize_string_for_match

_NUMERIC_TOKEN_PATTERN = re.compile(
    r"(?<![0-9])(?:[0-9]+\.[0-9]+|[0-9]+|\.[0-9]+)(?![0-9])"
)


SOURCE_FIDELITY_ATTRIBUTE_TYPES: frozenset[AttributeType] = frozenset(
    {
        AttributeType.STRING,
        AttributeType.INTEGER,
        AttributeType.FLOAT,
    }
)


def parse_numeric_tokens(text: str | None) -> list[float]:
    """
    Parse standalone numeric tokens from free text.

    Tokens must be digit sequences optionally with a decimal point (e.g.
    ``1000``, ``0.11``). Thousand separators such as ``1,000`` are **not**
    recognised: comma-separated forms are treated as separate tokens, which
    is locale-ambiguous (``1,015`` may mean one thousand fifteen or one
    point zero one five).

    Args:
        text: Source text to scan.

    Returns:
        List of parsed float values. Invalid tokens are ignored.

    """
    values: list[float] = []
    if not text:
        return values
    for token in _NUMERIC_TOKEN_PATTERN.findall(text):
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def _string_near_match_in_haystack(
    gold_text: str, haystack_text: str, threshold: float
) -> bool:
    """
    Check approximate string presence via n-gram window similarity.

    Args:
        gold_text: Normalised gold text.
        haystack_text: Normalised haystack.
        threshold: Minimum normalised similarity in ``[0, 1]``.

    Returns:
        True if any equal-length n-gram window reaches ``threshold``.

    """
    gold_tokens = gold_text.split()
    haystack_tokens = haystack_text.split()
    if not gold_tokens or len(gold_tokens) > len(haystack_tokens):
        return False
    window_size = len(gold_tokens)
    for start in range(len(haystack_tokens) - window_size + 1):
        window = " ".join(haystack_tokens[start : start + window_size])
        if Levenshtein.normalized_similarity(gold_text, window) >= threshold:
            return True
    return False


def is_gold_value_in_text(
    *,
    gold_value: object,
    haystack_text: str | None,
    attribute_type: AttributeType,
    edit_distance_threshold: float,
    allow_string_near_match: bool,
) -> bool:
    """
    Check whether a gold value can be found in source text.

    Args:
        gold_value: Gold-standard output_data.
        haystack_text: Citation/context text to search.
        attribute_type: Attribute output type.
        edit_distance_threshold: Similarity threshold used for optional
            string near-match.
        allow_string_near_match: Whether approximate match fallback is enabled.

    Returns:
        True when the gold value is considered present in the haystack.

    """
    if haystack_text is None or haystack_text.strip() == "":
        return False

    if attribute_type == AttributeType.STRING:
        gold_text = normalize_string_for_match(str(gold_value))
        haystack_normalised = normalize_string_for_match(haystack_text)
        if not gold_text:
            present = False
        elif gold_text in haystack_normalised:
            present = True
        elif allow_string_near_match:
            present = _string_near_match_in_haystack(
                gold_text, haystack_normalised, edit_distance_threshold
            )
        else:
            present = False
        return present

    if attribute_type in {AttributeType.INTEGER, AttributeType.FLOAT}:
        try:
            gold_float = float(str(gold_value))
        except (TypeError, ValueError):
            return False
        return any(value == gold_float for value in parse_numeric_tokens(haystack_text))

    return False


def is_any_gold_value_in_text(
    *,
    gold_values: Sequence[object],
    haystack_text: str | None,
    attribute_type: AttributeType,
    edit_distance_threshold: float,
    allow_string_near_match: bool,
) -> bool:
    """
    Check whether any scored gold candidate is present in source text.

    Args:
        gold_values: Gold candidates eligible for this row.
        haystack_text: Citation or context text to search.
        attribute_type: Attribute output type.
        edit_distance_threshold: Similarity threshold used for optional
            string near-match.
        allow_string_near_match: Whether approximate match fallback is enabled.

    Returns:
        True when any candidate is considered present in the haystack.

    """
    return any(
        is_gold_value_in_text(
            gold_value=gold_value,
            haystack_text=haystack_text,
            attribute_type=attribute_type,
            edit_distance_threshold=edit_distance_threshold,
            allow_string_near_match=allow_string_near_match,
        )
        for gold_value in gold_values
    )


def select_scored_gold_candidate(
    candidates: Sequence[object],
    predicted_value: object | None,
    attribute_type: AttributeType,
) -> object:
    """
    Pick the gold candidate that existing metrics should score.

    One candidate is returned unchanged. With several, strings use the
    highest normalised Levenshtein similarity and numbers use the smallest
    absolute error. Ties keep the earlier candidate. A missing prediction
    keeps the first candidate.

    Args:
        candidates: Eligible gold values. Must be non-empty.
        predicted_value: Model output, or ``None`` when extraction failed.
        attribute_type: Attribute output type.

    Returns:
        The candidate passed to accuracy, edit distance, and numeric error.

    """
    if len(candidates) == 1 or predicted_value is None:
        return candidates[0]

    if attribute_type == AttributeType.STRING:
        predicted_norm = normalize_string_for_match(str(predicted_value))
        best = candidates[0]
        best_score = -1.0
        for candidate in candidates:
            score = Levenshtein.normalized_similarity(
                normalize_string_for_match(str(candidate)),
                predicted_norm,
            )
            if score > best_score:
                best_score = score
                best = candidate
        return best

    if attribute_type in {AttributeType.INTEGER, AttributeType.FLOAT}:
        try:
            predicted_number = float(str(predicted_value))
        except (TypeError, ValueError):
            return candidates[0]
        best = candidates[0]
        best_gap = float("inf")
        for candidate in candidates:
            try:
                gap = abs(float(str(candidate)) - predicted_number)
            except (TypeError, ValueError):
                continue
            if gap < best_gap:
                best_gap = gap
                best = candidate
        return best

    return candidates[0]


def classify_match_status(
    *,
    gold_value: object,
    predicted_value: object | None,
    gold_in_context: bool,
    attribute_type: AttributeType,
    edit_distance_threshold: float,
) -> str | None:
    """
    Classify row-level match status for STRING / INTEGER / FLOAT attributes.

    Args:
        gold_value: Gold-standard value.
        predicted_value: Model predicted value.
        gold_in_context: Whether gold is found in parsed context.
        attribute_type: Attribute output type.
        edit_distance_threshold: Similarity threshold for STRING near-match.

    Returns:
        One of ``exact_match``, ``near_match``, ``missing_prediction``,
        ``extraction_error_bad_source``, or ``extraction_error_good_source``
        for STRING/INTEGER/FLOAT, else ``None``.

    """
    if attribute_type not in SOURCE_FIDELITY_ATTRIBUTE_TYPES:
        return None
    if predicted_value is None:
        return "missing_prediction"
    if predicted_value == gold_value:
        return "exact_match"
    if attribute_type == AttributeType.STRING:
        gold_text = normalize_string_for_match(str(gold_value))
        pred_text = normalize_string_for_match(str(predicted_value))
        similarity = Levenshtein.normalized_similarity(gold_text, pred_text)
        if similarity >= edit_distance_threshold:
            return "near_match"
    if not gold_in_context:
        return "extraction_error_bad_source"
    return "extraction_error_good_source"
