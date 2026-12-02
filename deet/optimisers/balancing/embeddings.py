"""
Embeddings of the exclude abstracts for the clustered balancing strategy.

Vectors come from a local fastembed model. They are cached in one ``.npz`` file per
model in the development folder, so every clustering setting that uses the same
model reuses them. A cached row is used only if its document ID and text hash match.
"""

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from deet.exceptions import ClusteringFailedError
from deet.optimisers.balancing.canonical import canonical_json, short_hash

BACKEND = "fastembed"
_EXTRA_HINT = (
    "The clustered balancing strategy needs fastembed embeddings, which need the"
    " 'semantic' extra. Install deet with it: `uv sync --extra deet` or"
    " `pip install destiny-deet[semantic]`. For help installing deet with extras, see"
    " the docs page: https://destiny-evidence.github.io/"
    "data-extraction-evaluation-toolkit/development/setup/installation"
    "#installing-optional-features"
)


def _load_model(model_name: str) -> Any:  # noqa: ANN401
    """Return a fastembed ``TextEmbedding`` for ``model_name``. Imports lazily."""
    try:
        from fastembed import TextEmbedding  # noqa: PLC0415
    except ImportError as e:
        raise ClusteringFailedError(_EXTRA_HINT) from e
    try:
        return TextEmbedding(model_name=model_name)
    except ValueError as e:
        msg = f"fastembed does not support the embedding model {model_name!r}: {e}"
        raise ClusteringFailedError(msg) from e


def _text_hash(text: str) -> str:
    """Return the SHA-256 hex digest of a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_path(cache_dir: Path, model_name: str) -> Path:
    """Return the cache file for ``model_name`` inside ``cache_dir``."""
    key = short_hash(canonical_json({"backend": BACKEND, "model": model_name}))
    return cache_dir / f"embeddings_{key}.npz"


def _read_cache(path: Path) -> dict[int, tuple[str, np.ndarray]]:
    """Return ``{doc_id: (text_hash, vector)}`` from a cache file, or {} if unusable."""
    if not path.exists():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            ids = data["ids"]
            hashes = data["text_hashes"]
            vectors = data["vectors"]
    except (OSError, ValueError, KeyError) as e:
        logger.warning("Ignoring unreadable embedding cache {}: {}", path, e)
        return {}
    return {
        int(doc_id): (str(text_hash), np.asarray(vector, dtype=np.float32))
        for doc_id, text_hash, vector in zip(ids, hashes, vectors, strict=True)
    }


def _write_cache(path: Path, rows: Mapping[int, tuple[str, np.ndarray]]) -> None:
    """Write the rows to ``path`` through a temporary file, then move it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc_ids = sorted(rows)
    dim = len(rows[doc_ids[0]][1]) if doc_ids else 0
    ids = np.asarray(doc_ids, dtype=np.int64)
    text_hashes = np.asarray([rows[d][0] for d in doc_ids], dtype=str)
    vectors = (
        np.vstack([rows[d][1] for d in doc_ids]).astype(np.float32)
        if doc_ids
        else np.zeros((0, dim), dtype=np.float32)
    )
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, ids=ids, text_hashes=text_hashes, vectors=vectors)
    tmp.replace(path)


def embed_texts(
    texts: Mapping[int, str],
    *,
    model_name: str,
    batch_size: int,
    cache_dir: Path | None,
) -> dict[int, np.ndarray]:
    """
    Return one embedding per document ID, reusing cached rows that still match.

    Only the texts that are missing from the cache, or whose text changed, are
    embedded. With ``cache_dir`` None nothing is read or written.
    """
    hashes = {doc_id: _text_hash(text) for doc_id, text in texts.items()}
    path = cache_path(cache_dir, model_name) if cache_dir is not None else None
    cached = _read_cache(path) if path is not None else {}

    rows: dict[int, tuple[str, np.ndarray]] = {}
    missing: list[int] = []
    for doc_id in sorted(texts):
        hit = cached.get(doc_id)
        if hit is not None and hit[0] == hashes[doc_id]:
            rows[doc_id] = hit
        else:
            missing.append(doc_id)

    if missing:
        logger.info(
            "Embedding {} of {} exclude abstracts with {}",
            len(missing),
            len(texts),
            model_name,
        )
        model = _load_model(model_name)
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            embedded = list(model.embed([texts[d] for d in batch]))
            if len(embedded) != len(batch):
                msg = (
                    f"fastembed returned {len(embedded)} vectors for {len(batch)} texts"
                )
                raise ClusteringFailedError(msg)
            for doc_id, vector in zip(batch, embedded, strict=True):
                rows[doc_id] = (hashes[doc_id], np.asarray(vector, dtype=np.float32))
        if path is not None:
            _write_cache(path, rows)

    return {doc_id: rows[doc_id][1] for doc_id in sorted(texts)}
