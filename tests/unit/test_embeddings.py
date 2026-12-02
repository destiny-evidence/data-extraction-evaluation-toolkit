"""Embedding of the exclude abstracts, with a cache in the development folder."""

import hashlib
import json
import sys

import numpy as np
import pytest

from deet.exceptions import ClusteringFailedError
from deet.optimisers.balancing import embeddings
from deet.optimisers.balancing.embeddings import embed_texts


class _Recorder:
    """Stands in for fastembed. Records every batch of texts it is asked to embed."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def load(self, model_name: str) -> "_FakeModel":
        del model_name
        return _FakeModel(self)

    @property
    def embedded(self) -> list[str]:
        return [text for batch in self.batches for text in batch]


class _FakeModel:
    def __init__(self, recorder: _Recorder) -> None:
        self._recorder = recorder

    def embed(self, texts):
        batch = list(texts)
        self._recorder.batches.append(batch)
        for text in batch:
            seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
            yield np.random.default_rng(seed).normal(size=6)


@pytest.fixture
def recorder(monkeypatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr(embeddings, "_load_model", rec.load)
    return rec


TEXTS = {1: "first abstract", 2: "second abstract", 3: "third abstract"}


def _cache_file(folder, model_name: str):
    key = hashlib.sha256(
        json.dumps(
            {"backend": "fastembed", "model": model_name},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:8]
    return folder / f"embeddings_{key}.npz"


def test_first_call_embeds_everything_and_writes_the_cache(tmp_path, recorder):
    """With no cache every text is embedded, in batches, and the cache file appears."""
    result = embed_texts(TEXTS, model_name="m", batch_size=2, cache_dir=tmp_path)
    assert [len(batch) for batch in recorder.batches] == [2, 1]
    assert sorted(result) == [1, 2, 3]
    assert _cache_file(tmp_path, "m").exists()


def test_second_call_embeds_nothing_and_returns_the_same_vectors(tmp_path, recorder):
    """A cache hit with the same texts makes no call to the model."""
    first = embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)
    calls_after_first = len(recorder.batches)
    second = embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)

    assert len(recorder.batches) == calls_after_first
    for doc_id in TEXTS:
        np.testing.assert_array_equal(first[doc_id], second[doc_id])
        assert second[doc_id].dtype == np.float32


def test_changed_text_is_the_only_one_embedded_again(tmp_path, recorder):
    """A text that changed is re-embedded; the unchanged ones come from the cache."""
    embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)
    recorder.batches.clear()

    changed = {**TEXTS, 2: "second abstract, revised"}
    embed_texts(changed, model_name="m", batch_size=8, cache_dir=tmp_path)
    assert recorder.embedded == ["second abstract, revised"]


def test_another_model_gets_its_own_cache_file(tmp_path, recorder):
    """The model name is part of the cache key, so the cache is not shared."""
    embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)
    recorder.batches.clear()
    embed_texts(TEXTS, model_name="other", batch_size=8, cache_dir=tmp_path)

    assert sorted(recorder.embedded) == sorted(TEXTS.values())
    assert _cache_file(tmp_path, "m") != _cache_file(tmp_path, "other")
    assert _cache_file(tmp_path, "other").exists()


def test_no_cache_dir_writes_nothing(tmp_path, recorder, monkeypatch):
    """With cache_dir None nothing is read or written."""
    monkeypatch.chdir(tmp_path)
    embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=None)
    embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=None)
    assert len(recorder.embedded) == 2 * len(TEXTS)
    assert list(tmp_path.iterdir()) == []


def test_unreadable_cache_is_replaced(tmp_path, recorder):
    """A corrupt cache is ignored, all texts are embedded and the file rewritten."""
    path = _cache_file(tmp_path, "m")
    path.write_bytes(b"not a numpy archive")
    result = embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)
    assert sorted(result) == [1, 2, 3]
    assert len(recorder.embedded) == len(TEXTS)
    recorder.batches.clear()
    embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)
    assert recorder.embedded == []


def test_cache_is_loaded_without_pickle(tmp_path, recorder):
    """The cache holds no Python objects, so it loads with allow_pickle=False."""
    embed_texts(TEXTS, model_name="m", batch_size=8, cache_dir=tmp_path)
    with np.load(_cache_file(tmp_path, "m"), allow_pickle=False) as data:
        assert set(data.files) == {"ids", "text_hashes", "vectors"}
        assert data["ids"].dtype == np.int64
        assert data["vectors"].dtype == np.float32


def test_missing_fastembed_raises_with_the_extra_named(monkeypatch):
    """Without fastembed the error names the 'semantic' extra, not ImportError."""
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(ClusteringFailedError, match="semantic"):
        embeddings._load_model("m")
