"""
Store the optimiser train and val sets, so the same settings reuse the same sets.

Layout, under the project's ``train_val_splits_dir``::

    n_samples_<N>_<snapshot_hash>/
        development_snapshot.json          copy of evaluation_splits.json
        <strategy folder>_<params_hash>/
            splits.json
            labels.json                    {"<doc_id>": "include" | "exclude"}
            manifest.json                  written last (marks a complete set)
            <extra files from the balancer>

A stored set is reused only after it is checked against the current settings and
gold labels. A mismatch raises ``StoredSplitsMismatchError``: it is never silently
reused or silently regenerated.
"""

import hashlib
import json
import shutil
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.splits import OptimisationSplits

SCHEMA_VERSION = 1
SNAPSHOT_NAME = "development_snapshot.json"
SPLITS_NAME = "splits.json"
LABELS_NAME = "labels.json"
MANIFEST_NAME = "manifest.json"
RESERVED_NAMES = frozenset({SPLITS_NAME, LABELS_NAME, MANIFEST_NAME})


class StoredSplitsMismatchError(Exception):
    """A stored train/val set does not match the current settings or gold labels."""


def _canonical(obj: Any) -> str:  # noqa: ANN401
    """Return the canonical JSON text used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _short_hash(text: str) -> str:
    """Return the first 8 hex characters of the SHA-256 of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _snapshot_content(evaluation_splits_path: Path) -> str:
    """Return the canonical content of the evaluation splits file."""
    return _canonical(json.loads(evaluation_splits_path.read_text(encoding="utf-8")))


def store_key(
    evaluation_splits_path: Path, params: Mapping[str, Any]
) -> tuple[str, str]:
    """Return ``(snapshot_hash, params_hash)`` identifying a stored set."""
    snapshot_hash = _short_hash(_snapshot_content(evaluation_splits_path))
    params_hash = _short_hash(_canonical(dict(params)))
    return snapshot_hash, params_hash


def strategy_dir(
    root: Path,
    n_documents: int,
    strategy: BalancingStrategy,
    snapshot_hash: str,
    params_hash: str,
) -> Path:
    """Return the folder for one stored set, given its key."""
    return (
        root
        / f"n_samples_{n_documents}_{snapshot_hash}"
        / f"{strategy.folder_name}_{params_hash}"
    )


def _label_text(labels: Mapping[int, str]) -> dict[str, str]:
    """JSON keys are strings, so document IDs are converted."""
    return {str(doc_id): value for doc_id, value in labels.items()}


def _read_json(path: Path) -> Any:  # noqa: ANN401
    """Read a json file as UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def _verify(
    strategy_dir: Path,
    splits: OptimisationSplits,
    *,
    params: Mapping[str, Any],
    labels: Mapping[int, str],
    evaluation_splits_path: Path,
) -> None:
    """Raise ``StoredSplitsMismatchError`` unless the stored set matches."""
    problems: list[str] = []

    snapshot_path = strategy_dir.parent / SNAPSHOT_NAME
    if not snapshot_path.exists():
        problems.append(f"{SNAPSHOT_NAME} is missing")
    elif _canonical(_read_json(snapshot_path)) != _snapshot_content(
        evaluation_splits_path
    ):
        problems.append("the evaluation splits changed since the sets were made")

    manifest = _read_json(strategy_dir / MANIFEST_NAME)
    problems.extend(
        f"{key} is {manifest.get(key)!r} in the manifest but"
        f" {params.get(key)!r} in the current settings"
        for key in ("strategy", "seed", "val_fraction", "attribute_id", "screening")
        if manifest.get(key) != params.get(key)
    )

    stored_labels = _read_json(strategy_dir / LABELS_NAME)
    if stored_labels != _label_text(labels):
        problems.append("the gold labels changed since the sets were made")

    unknown = sorted(
        {str(doc_id) for doc_id in [*splits.train_ids, *splits.val_ids]}
        - set(stored_labels)
    )
    if unknown:
        problems.append(f"{len(unknown)} stored IDs have no label, e.g. {unknown[:5]}")

    if problems:
        reasons = "; ".join(problems)
        msg = (
            f"Stored optimiser train/val sets in {strategy_dir} do not match"
            f" the current settings: {reasons}. Delete this folder to regenerate"
            " the sets."
        )
        raise StoredSplitsMismatchError(msg)


def load_stored_splits(
    strategy_dir: Path,
    *,
    params: Mapping[str, Any],
    labels: Mapping[int, str],
    evaluation_splits_path: Path,
) -> OptimisationSplits | None:
    """
    Return the stored sets, or ``None`` if there is no complete set to reuse.

    A set is complete only when its splits, labels and manifest all exist.
    Raises ``StoredSplitsMismatchError`` if a complete set fails verification.
    """
    required = (SPLITS_NAME, LABELS_NAME, MANIFEST_NAME)
    if not all((strategy_dir / name).exists() for name in required):
        return None

    splits = OptimisationSplits.model_validate_json(
        (strategy_dir / SPLITS_NAME).read_text(encoding="utf-8")
    )
    _verify(
        strategy_dir,
        splits,
        params=params,
        labels=labels,
        evaluation_splits_path=evaluation_splits_path,
    )
    return splits


def save_splits(  # noqa: PLR0913
    strategy_dir: Path,
    splits: OptimisationSplits,
    *,
    params: Mapping[str, Any],
    labels: Mapping[int, str],
    evaluation_splits_path: Path,
    artefacts: Mapping[str, str],
) -> None:
    """
    Write a set and its key, with ``manifest.json`` written last.

    A crash before the manifest leaves an incomplete folder, which the next
    ``load_stored_splits`` treats as a miss and rebuilds in place.
    """
    clashes = RESERVED_NAMES & set(artefacts)
    if clashes:
        msg = f"Balancer artefacts clash with reserved file names: {sorted(clashes)}"
        raise ValueError(msg)

    strategy_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = strategy_dir.parent / SNAPSHOT_NAME
    if not snapshot_path.exists():
        shutil.copy2(evaluation_splits_path, snapshot_path)

    (strategy_dir / SPLITS_NAME).write_text(
        splits.model_dump_json(indent=2), encoding="utf-8"
    )
    (strategy_dir / LABELS_NAME).write_text(
        json.dumps(_label_text(labels), indent=2, sort_keys=True), encoding="utf-8"
    )
    for name, text in artefacts.items():
        (strategy_dir / name).write_text(text, encoding="utf-8")

    snapshot_hash, params_hash = store_key(evaluation_splits_path, params)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "strategy": params["strategy"],
        "seed": splits.seed,
        "val_fraction": splits.val_fraction,
        "source_stage": splits.source_stage,
        "attribute_id": params["attribute_id"],
        "screening": params["screening"],
        "stratified_on_attribute_id": splits.stratified_on_attribute_id,
        "n_documents": len(labels),
        "snapshot_hash": snapshot_hash,
        "params_hash": params_hash,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (strategy_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
