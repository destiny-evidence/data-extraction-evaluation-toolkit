"""The guidance lexicon: matching, anchor features, config loading, cluster labels."""

import csv
import io
import random
from pathlib import Path

import numpy as np
import pytest

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing import drop_excludes_clustered
from deet.optimisers.balancing.base import BalancingContext
from deet.optimisers.balancing.clustering import cluster_embeddings, summarise_clusters
from deet.optimisers.balancing.configs import (
    ClusteringConfig,
    balancing_strategy_params,
)
from deet.optimisers.balancing.drop_excludes_clustered import (
    balance_drop_excludes_clustered,
)
from deet.optimisers.balancing.lexicon import (
    anchor_scores,
    combine_features,
    lexicon_terms,
    match_counts,
    score_texts,
)

LEXICON = {
    "heat": ["heatwave", "Heat  Stroke"],
    "vector": ["malaria", "mosquito"],
    "fuel": ["oil", "coal"],
}
BASE = {"embedding_model": "fake-model", "n_clusters": 3, "min_cluster_size": 2}


def _cfg(**overrides) -> ClusteringConfig:
    return ClusteringConfig.model_validate({**BASE, **overrides})


def test_terms_are_lowercased_unique_and_know_their_categories():
    flat = lexicon_terms({"a": ["Oil", "coal"], "b": ["oil", "  Heat   stroke"]})
    assert flat.categories == ["a", "b"]
    assert flat.terms == ["oil", "coal", "heat stroke"]
    assert flat.term_categories == [[0, 1], [0], [1]]


def test_matching_is_whole_word_case_insensitive_and_allows_plurals():
    texts = [
        "Oil spills, oils and BOIL water",
        "no match here",
        "PM2.5 and heat stroke",
    ]
    counts = match_counts(texts, ["oil", "pm2.5", "heat stroke"])
    assert counts.tolist() == [[2, 0, 0], [0, 0, 0], [0, 1, 1]]


def test_score_texts_gives_terms_and_categories_and_handles_no_match():
    texts = ["malaria and mosquito bites", "coal and oil", "heatwave", "nothing"]
    scores = score_texts(LEXICON, texts)
    assert scores.categories == ["heat", "vector", "fuel"]
    assert scores.category_tfidf.shape == (4, 3)
    assert scores.category_tfidf[0].argmax() == 1
    assert scores.category_tfidf[1].argmax() == 2
    assert not scores.category_tfidf[3].any()

    empty = score_texts(LEXICON, ["abc", "def"])
    assert not empty.term_tfidf.any()


def test_anchor_scores_follow_the_closest_category_and_are_standardised():
    flat = lexicon_terms({"x": ["a", "b"], "y": ["c"]})
    terms = np.array([[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0]])
    docs = np.array([[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0.1], [0.1, 1.0, 0]])
    scores = anchor_scores(docs, terms, flat)
    assert scores.shape == (4, 2)
    assert np.allclose(scores.mean(axis=0), 0)
    assert np.allclose(scores.std(axis=0), 1)
    assert scores[0, 0] > scores[0, 1]
    assert scores[2, 1] > scores[2, 0]


def test_anchor_column_without_spread_becomes_zero():
    flat = lexicon_terms({"x": ["a"]})
    scores = anchor_scores(np.ones((3, 2)), np.ones((1, 2)), flat)
    assert not scores.any()


def test_combine_features_modes():
    emb = np.array([[3.0, 4.0], [0.0, 2.0]])
    anc = np.array([[1.0, 0.0, 0.0], [0.0, 3.0, 4.0]])
    assert combine_features(emb, None, "embedding", 1.0) is emb
    assert combine_features(emb, anc, "anchors", 1.0) is anc
    both = combine_features(emb, anc, "concat", 2.0)
    assert both.shape == (2, 5)
    assert np.allclose(np.linalg.norm(both[:, :2], axis=1), 1)
    assert np.allclose(np.linalg.norm(both[:, 2:], axis=1), 2)
    with pytest.raises(ValueError, match="needs anchor scores"):
        combine_features(emb, None, "anchors", 1.0)


def test_config_with_lexicon_file_loads_content_relative_to_the_config(tmp_path):
    sub = tmp_path / "configs"
    sub.mkdir()
    (sub / "lex.yaml").write_text("heat: [heatwave]\nfuel: [oil, coal]\n")
    (sub / "c.yaml").write_text(
        "embedding_model: m\nn_clusters: 3\nmin_cluster_size: 2\n"
        "lexicon_path: lex.yaml\nfeature_mode: anchors\n"
    )
    cfg = ClusteringConfig.from_yaml(sub / "c.yaml")
    assert cfg.lexicon == {"heat": ["heatwave"], "fuel": ["oil", "coal"]}
    assert cfg.feature_mode == "anchors"


def test_config_errors(tmp_path):
    with pytest.raises(ValueError, match="needs a lexicon_path"):
        _cfg(feature_mode="anchors")
    with pytest.raises(ValueError, match="at least one term"):
        _cfg(lexicon={"a": []})
    with pytest.raises(ValueError, match="at least one category"):
        _cfg(lexicon={})
    (tmp_path / "c.yaml").write_text(
        "embedding_model: m\nn_clusters: 3\nlexicon_path: missing.yaml\n"
    )
    with pytest.raises(FileNotFoundError, match="Lexicon file not found"):
        ClusteringConfig.from_yaml(tmp_path / "c.yaml")
    (tmp_path / "both.yaml").write_text(
        "embedding_model: m\nn_clusters: 3\nlexicon_path: x.yaml\nlexicon: {a: [oil]}\n"
    )
    with pytest.raises(ValueError, match="not both"):
        ClusteringConfig.from_yaml(tmp_path / "both.yaml")


def test_stored_set_identity_is_unchanged_without_lexicon_settings():
    plain = balancing_strategy_params(BalancingStrategy.DROP_EXCLUDES_CLUSTERED, _cfg())
    assert not {"lexicon", "lexicon_path", "feature_mode", "anchor_weight"} & set(
        plain["config"]
    )
    guided = balancing_strategy_params(
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
        _cfg(lexicon=LEXICON, feature_mode="anchors"),
    )
    assert guided["config"]["lexicon"] == LEXICON
    assert guided["config"]["feature_mode"] == "anchors"
    assert "lexicon_path" not in guided["config"]


def _blobs():
    ids, rows = [], []
    for label in range(3):
        for i in range(10):
            ids.append(label * 10 + i + 1)
            rows.append(np.eye(3)[label] * 5 + 0.01 * i)
    return ids, np.vstack(rows)


def test_summaries_without_lexicon_keep_their_keys():
    ids, matrix = _blobs()
    result = cluster_embeddings(ids, matrix, _cfg(), seed=0)
    texts = dict.fromkeys(ids, "some text")
    summaries = summarise_clusters(result, ids, matrix, texts, top_terms=3)
    assert all(
        set(s) == {"cluster", "size", "top_terms", "nearest_doc_ids"} for s in summaries
    )


def test_summaries_with_lexicon_use_lexicon_terms_and_drop_stop_words():
    ids, matrix = _blobs()
    topics = ["malaria mosquito", "coal oil", "heatwave heat stroke"]
    texts = {
        d: f"we were at the study of {topics[(d - 1) // 10]} sampling" for d in ids
    }
    result = cluster_embeddings(ids, matrix, _cfg(), seed=0)
    summaries = summarise_clusters(
        result, ids, matrix, texts, top_terms=3, lexicon=LEXICON
    )
    by_category = {}
    for summary in summaries:
        assert {"top_categories", "other_terms"} <= set(summary)
        assert set(summary["top_terms"]) <= {
            t for ts in LEXICON.values() for t in ts
        } | {"heat stroke"}
        assert not {"we", "were", "at", "the", "of"} & set(summary["other_terms"])
        by_category[summary["top_categories"][0]] = summary["cluster"]
    assert set(by_category) == {"heat", "vector", "fuel"}


# --- the whole strategy with anchors ---------------------------------------------

ALL_IDS = list(range(1, 61))
INCLUDES = set(range(1, 11))
# Excludes 11..60: topic follows the *anchor* axis, while the plain embedding is
# dominated by an unrelated axis, so only anchors recover the topics.
TOPIC = {d: (d // 3) % 3 for d in ALL_IDS if d not in INCLUDES}
TERM_AXIS = {"malaria": 0, "mosquito": 0, "oil": 1, "coal": 1, "heatwave": 2}


def _fake_embed(texts, *, model_name, batch_size, cache_dir):
    out = {}
    for key, text in texts.items():
        vec = np.zeros(6)
        if isinstance(text, str) and text in TERM_AXIS:
            vec[TERM_AXIS[text]] = 1.0
        else:
            vec[TOPIC[key]] = 1.0
            vec[3 + (key % 3)] = 5.0  # strong off-topic axis that misleads KMeans
        out[key] = vec
    return out


def test_anchor_mode_clusters_by_guidance_topic_and_writes_extra_columns(monkeypatch):
    monkeypatch.setattr(drop_excludes_clustered, "embed_texts", _fake_embed)
    lexicon = {
        "vector": ["malaria", "mosquito"],
        "fuel": ["oil", "coal"],
        "heat": ["heatwave"],
    }
    cfg = _cfg(
        lexicon=lexicon,
        feature_mode="anchors",
        pca_components=None,
        min_val_per_cluster=1,
    )
    texts = dict.fromkeys(ALL_IDS, "an abstract")
    context = BalancingContext(
        texts=texts, config=cfg, workdir=Path("unused"), seed=0, cache_dir=None
    )
    train = [d for d in ALL_IDS if d % 4 != 0]
    val = [d for d in ALL_IDS if d % 4 == 0]
    sets = balance_drop_excludes_clustered(
        train,
        val,
        {d: d in INCLUDES for d in ALL_IDS},
        random.Random(0),  # noqa: S311
        context,
    )
    clusters = {
        int(r["doc_id"]): int(r["cluster"])
        for r in csv.DictReader(io.StringIO(sets.artefacts["clusters.csv"]))
    }
    for topic in range(3):
        assert len({clusters[d] for d in TOPIC if TOPIC[d] == topic}) == 1
    assert len(set(clusters.values())) == 3
    header = sets.artefacts["cluster_summary.csv"].splitlines()[0].split(",")
    assert header[6:9] == ["top_terms", "top_categories", "other_terms"]
