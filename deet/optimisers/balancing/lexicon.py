"""
Guidance lexicon for the clustered balancing strategy.

A lexicon maps topic categories (taken from the screening guidance) to terms, for
example ``{"heat": ["heatwave", "heat stroke"], "vector-borne disease": ["malaria"]}``.
It is used in two ways, both without any network or LLM call:

* Anchor features: every document gets one score per category, so that clustering
  can follow the guidance topics instead of the general topic of the abstract.
* Cluster labels: terms and categories that occur in a cluster, ranked by tf-idf.

Pure functions: no file or network access.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import (  # type:ignore[import-untyped]
    TfidfTransformer,
)

# An optional plural ending, so that "flood" also finds "floods" and "storm" "storms".
_PLURAL = r"(?:e?s)?"
# A standard deviation below this is rounding noise, not spread.
_MIN_SPREAD = 1e-9


@dataclass(frozen=True)
class LexiconTerms:
    """The unique terms of a lexicon, and which categories each term belongs to."""

    categories: list[str]
    terms: list[str]
    # terms[i] belongs to the categories at these positions of ``categories``.
    term_categories: list[list[int]]


@dataclass(frozen=True)
class LexiconScores:
    """Tf-idf of the lexicon terms and categories in each document (rows: documents)."""

    terms: list[str]
    term_tfidf: np.ndarray
    categories: list[str]
    category_tfidf: np.ndarray


def _clean(term: str) -> str:
    """Lower-case a term and collapse its whitespace."""
    return " ".join(term.lower().split())


def lexicon_terms(lexicon: Mapping[str, Sequence[str]]) -> LexiconTerms:
    """Flatten a lexicon. Terms are lower-cased and unique, in order of appearance."""
    categories = list(lexicon)
    terms: list[str] = []
    term_categories: list[list[int]] = []
    position: dict[str, int] = {}
    for category_index, category in enumerate(categories):
        for raw in lexicon[category]:
            term = _clean(raw)
            if term not in position:
                position[term] = len(terms)
                terms.append(term)
                term_categories.append([])
            if category_index not in term_categories[position[term]]:
                term_categories[position[term]].append(category_index)
    return LexiconTerms(categories, terms, term_categories)


def match_counts(texts: Sequence[str], terms: Sequence[str]) -> np.ndarray:
    """
    Count how often each term occurs in each text (rows: texts, columns: terms).

    Matching is case-insensitive and on whole words, so "oil" does not match "boil".
    A trailing "s" or "es" is allowed.
    """
    patterns = [
        re.compile(rf"(?<!\w){re.escape(term)}{_PLURAL}(?!\w)") for term in terms
    ]
    lowered = [text.lower() for text in texts]
    counts = np.zeros((len(lowered), len(patterns)), dtype=np.float64)
    for row, text in enumerate(lowered):
        for column, pattern in enumerate(patterns):
            counts[row, column] = len(pattern.findall(text))
    return counts


def score_texts(
    lexicon: Mapping[str, Sequence[str]], texts: Sequence[str]
) -> LexiconScores:
    """Return the tf-idf of every lexicon term and category in every text."""
    flat = lexicon_terms(lexicon)
    counts = match_counts(texts, flat.terms)
    if counts.shape[0] == 0 or not counts.any():
        term_tfidf = np.zeros_like(counts)
    else:
        term_tfidf = np.asarray(
            TfidfTransformer(sublinear_tf=True).fit_transform(counts).todense()
        )
    category_tfidf = np.zeros((counts.shape[0], len(flat.categories)))
    for term_index, category_indices in enumerate(flat.term_categories):
        for category_index in category_indices:
            category_tfidf[:, category_index] += term_tfidf[:, term_index]
    return LexiconScores(flat.terms, term_tfidf, flat.categories, category_tfidf)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to unit length. Zero rows stay zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def anchor_scores(
    doc_vectors: np.ndarray,
    term_vectors: np.ndarray,
    lexicon: LexiconTerms,
) -> np.ndarray:
    """
    Return one score per document and category (rows: documents, columns: categories).

    The score is the highest cosine similarity between the document and any term of
    the category. Each column is then standardised across the documents (mean 0,
    standard deviation 1), so that every category counts equally and the clusters
    follow which categories a document is relatively close to. A column with no
    spread becomes zero.
    """
    similarity = (
        _normalise(np.asarray(doc_vectors, dtype=np.float64))
        @ _normalise(np.asarray(term_vectors, dtype=np.float64)).T
    )
    scores = np.zeros((similarity.shape[0], len(lexicon.categories)))
    for category_index in range(len(lexicon.categories)):
        columns = [
            i
            for i, categories in enumerate(lexicon.term_categories)
            if category_index in categories
        ]
        scores[:, category_index] = similarity[:, columns].max(axis=1)
    spread = scores.std(axis=0)
    centred = scores - scores.mean(axis=0)
    return np.divide(
        centred, spread, out=np.zeros_like(centred), where=spread > _MIN_SPREAD
    )


def combine_features(
    embeddings: np.ndarray,
    anchors: np.ndarray | None,
    mode: str,
    anchor_weight: float,
) -> np.ndarray:
    """
    Return the matrix that is clustered.

    ``embedding``: the embeddings. ``anchors``: the anchor scores. ``concat``: both,
    each scaled to unit rows first, the anchors times ``anchor_weight``.
    """
    if mode == "embedding":
        return embeddings
    if anchors is None:
        msg = f"feature_mode {mode!r} needs anchor scores."
        raise ValueError(msg)
    if mode == "anchors":
        return anchors
    return np.hstack([_normalise(embeddings), anchor_weight * _normalise(anchors)])
