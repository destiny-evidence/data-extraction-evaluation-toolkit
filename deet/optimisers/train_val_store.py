"""
Store the optimiser train and val sets, so the same settings reuse the same sets.

Layout, under the project's ``train_val_splits_dir``::

    n_samples_<N>_<snapshot_hash>/
        development_snapshot.json          copy of evaluation_splits.json
        <strategy folder>_r<ratio>_<params_hash>/
            splits.json
            labels.json                    {"<doc_id>": "include" | "exclude"}
            manifest.json                  written last (marks a complete set)
            synthetic_examples.csv         synthetic includes (synthesize_includes)
            balancing_config.yaml          copy of the balancing config file
            clusters.csv                   exclude clusters (drop_excludes_clustered)
            cluster_summary.csv            per-cluster summary (drop_excludes_clustered)
            balancing_report.json          quotas, repairs and warnings (clustered)
            _partial/                      checkpoints of an unfinished run (removed)
            <extra files from the balancer>

The ``<ratio>`` part is ``r0.50``-style, the include ratio of the strategy, and is
left out for strategy ``none``, which has no ratio. Sets made before 2026-12-09 have
no ratio in their folder name (``<strategy folder>_<params_hash>``). They are the
sets of ratio 0.5. ``_load_or_create_splits`` reads them from there, without renaming
or writing into them (see ``legacy_strategy_dir``). A manifest without an
``include_ratio`` key is read as 0.5.

The embedding cache of the clustered strategy is one level up, in the development
folder, so it is shared by every clustering setting that uses the same model.

A stored set is reused only after it is checked against the current settings and
gold labels. A mismatch raises ``StoredSplitsMismatchError``: it is never silently
reused or silently regenerated.
"""

import csv
import io
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing.base import (
    PARTIAL_DIR_NAME,
    SyntheticExample,
)
from deet.optimisers.balancing.canonical import canonical_json as _canonical
from deet.optimisers.balancing.canonical import short_hash as _short_hash
from deet.optimisers.balancing.configs import CONFIG_MODELS
from deet.optimisers.balancing.ratio import DEFAULT_INCLUDE_RATIO, folder_suffix
from deet.optimisers.splits import OptimisationSplits

SCHEMA_VERSION = 1
SNAPSHOT_NAME = "development_snapshot.json"
SPLITS_NAME = "splits.json"
LABELS_NAME = "labels.json"
MANIFEST_NAME = "manifest.json"
SYNTHETIC_NAME = "synthetic_examples.csv"
BALANCING_CONFIG_NAME = "balancing_config.yaml"
CLUSTERS_NAME = "clusters.csv"
CLUSTER_SUMMARY_NAME = "cluster_summary.csv"
BALANCING_REPORT_NAME = "balancing_report.json"
RESERVED_NAMES = frozenset(
    {
        SPLITS_NAME,
        LABELS_NAME,
        MANIFEST_NAME,
        SYNTHETIC_NAME,
        BALANCING_CONFIG_NAME,
    }
)
CLUSTER_COLUMNS = ["doc_id", "cluster", "original_side", "final_side"]
SYNTHETIC_COLUMNS = [
    "synthetic_id",
    "source_doc_id",
    "side",
    "label",
    "mode",
    "variant",
    "model",
    "created_at",
    "context",
]


class StoredSplitsMismatchError(Exception):
    """A stored train/val set does not match the current settings or gold labels."""


@dataclass(frozen=True)
class StoredSplits:
    """A complete stored set: the splits and the synthetic examples they include."""

    splits: OptimisationSplits
    synthetic_examples: list[SyntheticExample]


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


def strategy_dir(  # noqa: PLR0913, PLR0917
    root: Path,
    n_documents: int,
    strategy: BalancingStrategy,
    snapshot_hash: str,
    params_hash: str,
    include_ratio: float = DEFAULT_INCLUDE_RATIO,
) -> Path:
    """
    Return the folder for one stored set, given its key.

    The folder name carries the ratio, e.g. ``drop_excludes_random_r0.30_<hash>``.
    Strategy ``none`` has no ratio, so its folder is ``unbalanced_<hash>``.
    """
    if strategy == BalancingStrategy.NONE:
        name = f"{strategy.folder_name}_{params_hash}"
    else:
        name = f"{strategy.folder_name}_{folder_suffix(include_ratio)}_{params_hash}"
    return root / f"n_samples_{n_documents}_{snapshot_hash}" / name


def legacy_strategy_dir(
    root: Path,
    n_documents: int,
    strategy: BalancingStrategy,
    snapshot_hash: str,
    params_hash: str,
) -> Path:
    """
    Return the folder that sets made before include_ratio were stored in.

    That was ``<strategy folder>_<params_hash>``, without the ratio. It is the folder of
    ratio 0.5. Nothing is written to it.
    """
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


def _synthetic_csv(examples: Sequence[SyntheticExample]) -> str:
    """Return the synthetic examples as csv text, sorted by ID."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SYNTHETIC_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for example in sorted(examples, key=lambda e: e.synthetic_id):
        writer.writerow(
            {
                "synthetic_id": example.synthetic_id,
                "source_doc_id": example.source_doc_id,
                "side": example.side,
                "label": example.label,
                "mode": example.mode,
                "variant": example.variant,
                "model": example.model,
                "created_at": example.created_at,
                "context": example.context,
            }
        )
    return buffer.getvalue()


def _read_synthetic_csv(path: Path) -> list[SyntheticExample]:
    """Read the synthetic examples back. Raises on a file with the wrong columns."""
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != SYNTHETIC_COLUMNS:
            msg = (
                f"{path} has columns {reader.fieldnames}, expected {SYNTHETIC_COLUMNS}."
            )
            raise StoredSplitsMismatchError(msg)
        return [
            SyntheticExample.model_validate(
                {
                    "synthetic_id": int(row["synthetic_id"]),
                    "source_doc_id": int(row["source_doc_id"]),
                    "side": row["side"],
                    "context": row["context"],
                    "label": row["label"],
                    "mode": row["mode"],
                    "variant": int(row["variant"]),
                    "model": row["model"],
                    "created_at": row["created_at"],
                }
            )
            for row in reader
        ]


def _config_problems(strategy_dir: Path, params: Mapping[str, Any]) -> list[str]:
    """
    Check the stored balancing config against the settings it was made with.

    Compares the parsed and validated values, so comment-only edits do not count.
    """
    strategy_params = params.get("strategy_params", {})
    if "config" not in strategy_params:
        return []
    path = strategy_dir / BALANCING_CONFIG_NAME
    if not path.exists():
        return [f"{BALANCING_CONFIG_NAME} is missing"]
    model_cls = CONFIG_MODELS[BalancingStrategy(params["strategy"])]
    try:
        stored = model_cls.model_validate(
            yaml.safe_load(path.read_text(encoding="utf-8"))
        ).model_dump(mode="json")
    except (yaml.YAMLError, ValidationError) as e:
        return [f"{BALANCING_CONFIG_NAME} is not a valid config: {e}"]
    if stored != strategy_params["config"]:
        return ["the balancing config changed since the sets were made"]
    return []


def _synthetic_problems(
    splits: OptimisationSplits,
    labels: Mapping[str, str],
    synthetic_examples: Sequence[SyntheticExample],
) -> list[str]:
    """Check that the synthetic examples and the split IDs agree with each other."""
    problems: list[str] = []
    by_id = {example.synthetic_id: example for example in synthetic_examples}
    side_ids = {"train": set(splits.train_ids), "val": set(splits.val_ids)}

    split_synthetic = {d for d in [*splits.train_ids, *splits.val_ids] if d < 0}
    if split_synthetic != set(by_id):
        problems.append(
            "the synthetic IDs in the splits do not match the synthetic examples file"
        )
    for example in synthetic_examples:
        if labels.get(str(example.source_doc_id)) != "include":
            problems.append(
                f"synthetic {example.synthetic_id} comes from document"
                f" {example.source_doc_id}, which is not a stored include"
            )
        if example.synthetic_id not in side_ids[example.side]:
            problems.append(
                f"synthetic {example.synthetic_id} is on the {example.side} side in"
                " the examples file but not in that side of the splits"
            )
    return problems


def _clustering_problems(
    strategy_dir: Path,
    stored_labels: Mapping[str, str],
    splits: OptimisationSplits,
) -> list[str]:
    """
    Check the stored cluster files of ``drop_excludes_clustered`` against the splits.

    Every stored exclude must have one row in ``clusters.csv``, with a cluster below
    the report's ``k_effective``, and its ``final_side`` must be the side it is in.
    """
    missing = [
        name
        for name in (CLUSTERS_NAME, BALANCING_REPORT_NAME)
        if not (strategy_dir / name).exists()
    ]
    if missing:
        return [f"{', '.join(missing)} missing"]
    try:
        k_effective = int(
            _read_json(strategy_dir / BALANCING_REPORT_NAME)["k_effective"]
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        return [f"{BALANCING_REPORT_NAME} is not valid: {e}"]

    with (strategy_dir / CLUSTERS_NAME).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CLUSTER_COLUMNS:
            columns_msg = (
                f"{CLUSTERS_NAME} has columns {reader.fieldnames}, expected"
                f" {CLUSTER_COLUMNS}"
            )
            return [columns_msg]
        rows = list(reader)

    problems: list[str] = []
    final_side: dict[int, str] = {}
    for row in rows:
        try:
            doc_id = int(row["doc_id"])
            cluster = int(row["cluster"])
        except (TypeError, ValueError):
            problems.append(f"{CLUSTERS_NAME} has a row that is not a number")
            continue
        if not 0 <= cluster < k_effective:
            problems.append(f"document {doc_id} is in cluster {cluster}, not in range")
        final_side[doc_id] = row["final_side"]

    stored_excludes = {
        int(doc_id) for doc_id, value in stored_labels.items() if value == "exclude"
    }
    if len(rows) != len(final_side) or set(final_side) != stored_excludes:
        problems.append(f"the documents in {CLUSTERS_NAME} are not the stored excludes")
    for side, ids in (("train", splits.train_ids), ("val", splits.val_ids)):
        problems.extend(
            f"exclude {doc_id} is on the {side} side but"
            f" {CLUSTERS_NAME} says {final_side.get(doc_id)!r}"
            for doc_id in ids
            if doc_id in stored_excludes and final_side.get(doc_id) != side
        )
    return problems


def _verify(  # noqa: PLR0913
    strategy_dir: Path,
    splits: OptimisationSplits,
    *,
    params: Mapping[str, Any],
    labels: Mapping[int, str],
    evaluation_splits_path: Path,
    synthetic_examples: Sequence[SyntheticExample],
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
    # Manifests written before balancing configs existed have no strategy_params.
    stored_strategy_params = manifest.get("strategy_params", {})
    if stored_strategy_params != params.get("strategy_params", {}):
        problems.append(
            "the balancing settings are"
            f" {stored_strategy_params!r} in the manifest but"
            f" {params.get('strategy_params', {})!r} in the current settings"
        )
    # Manifests written before include_ratio existed were made at the default 0.5.
    stored_ratio = manifest.get("include_ratio", DEFAULT_INCLUDE_RATIO)
    current_ratio = params.get("strategy_params", {}).get(
        "include_ratio", DEFAULT_INCLUDE_RATIO
    )
    if stored_ratio != current_ratio:
        problems.append(
            f"include_ratio is {stored_ratio!r} in the manifest but {current_ratio!r}"
            " in the current settings"
        )
    if manifest.get("n_synthetic", 0) != len(synthetic_examples):
        problems.append("the number of synthetic examples differs from the manifest")
    problems.extend(_config_problems(strategy_dir, params))

    stored_labels = _read_json(strategy_dir / LABELS_NAME)
    if stored_labels != _label_text(labels):
        problems.append("the gold labels changed since the sets were made")

    synthetic_ids = {example.synthetic_id for example in synthetic_examples}
    unknown = sorted(
        {
            str(doc_id)
            for doc_id in [*splits.train_ids, *splits.val_ids]
            if doc_id not in synthetic_ids
        }
        - set(stored_labels)
    )
    if unknown:
        problems.append(f"{len(unknown)} stored IDs have no label, e.g. {unknown[:5]}")
    problems.extend(_synthetic_problems(splits, stored_labels, synthetic_examples))

    if params["strategy"] == BalancingStrategy.DROP_EXCLUDES_CLUSTERED.value:
        problems.extend(
            _clustering_problems(strategy_dir, stored_labels, splits),
        )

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
) -> StoredSplits | None:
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
    synthetic_path = strategy_dir / SYNTHETIC_NAME
    synthetic = _read_synthetic_csv(synthetic_path) if synthetic_path.exists() else []
    _verify(
        strategy_dir,
        splits,
        params=params,
        labels=labels,
        evaluation_splits_path=evaluation_splits_path,
        synthetic_examples=synthetic,
    )
    return StoredSplits(splits=splits, synthetic_examples=synthetic)


def save_splits(  # noqa: PLR0913
    strategy_dir: Path,
    splits: OptimisationSplits,
    *,
    params: Mapping[str, Any],
    labels: Mapping[int, str],
    evaluation_splits_path: Path,
    artefacts: Mapping[str, str],
    synthetic_examples: Sequence[SyntheticExample] = (),
    balancing_config_path: Path | None = None,
) -> None:
    """
    Write a set and its key, with ``manifest.json`` written last.

    A crash before the manifest leaves an incomplete folder, which the next
    ``load_stored_splits`` treats as a miss and rebuilds in place. The ``_partial``
    checkpoints are removed once the manifest is written.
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
    if synthetic_examples:
        # newline="" keeps the line breaks inside abstracts exactly as written.
        with (strategy_dir / SYNTHETIC_NAME).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            f.write(_synthetic_csv(synthetic_examples))
    if balancing_config_path is not None:
        shutil.copy2(balancing_config_path, strategy_dir / BALANCING_CONFIG_NAME)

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
        "strategy_params": params.get("strategy_params", {}),
        "include_ratio": params.get("strategy_params", {}).get(
            "include_ratio", DEFAULT_INCLUDE_RATIO
        ),
        "n_documents": len(labels),
        "n_synthetic": len(synthetic_examples),
        "snapshot_hash": snapshot_hash,
        "params_hash": params_hash,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (strategy_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    partial = strategy_dir / PARTIAL_DIR_NAME
    if partial.exists():
        shutil.rmtree(partial)
