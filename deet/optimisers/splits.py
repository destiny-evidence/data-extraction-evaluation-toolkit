"""Sub-split of the development set into optimiser train/val sets."""

import random
from collections import defaultdict
from collections.abc import Collection, Hashable, Mapping
from pathlib import Path

from pydantic import BaseModel

from deet.exceptions import SplitsValidationError


def _balance(
    ids: list[int],
    strata: Mapping[int, Hashable],
    labels: set[Hashable],
    rng: random.Random,
    *,
    side: str,
) -> list[int]:
    """
    Pad every stratum in ``ids`` up to the size of the largest stratum.

    Each short stratum gets extra IDs from a shuffled copy of itself, cycling
    through that copy as needed. Every label in ``labels`` must appear in ``ids``.
    """
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for doc_id in ids:
        groups[strata.get(doc_id)].append(doc_id)

    missing = labels - set(groups)
    if missing:
        empty = (
            f"Cannot balance optimiser {side} set: no documents for strata"
            f" {sorted(map(str, missing))}. Use a larger development set or a"
            " smaller val_fraction."
        )
        raise SplitsValidationError(empty)

    n_max = max(len(group) for group in groups.values())
    balanced: list[int] = []
    for key in sorted(groups, key=str):
        group = groups[key]
        cycle = list(group)
        rng.shuffle(cycle)
        extra = [cycle[i % len(cycle)] for i in range(n_max - len(group))]
        balanced.extend(group + extra)
    return balanced


class OptimisationSplits(BaseModel):
    """Record of how development documents were divided for the optimiser."""

    seed: int
    val_fraction: float
    source_stage: str
    stratified_on_attribute_id: int | None = None
    balanced: bool = False
    train_ids: list[int]
    val_ids: list[int]

    @classmethod
    def create(  # noqa: PLR0913
        cls,
        doc_ids: Collection[int],
        *,
        val_fraction: float,
        seed: int,
        source_stage: str,
        strata: Mapping[int, Hashable] | None = None,
        stratified_on_attribute_id: int | None = None,
        balance: bool = False,
    ) -> "OptimisationSplits":
        """
        Deterministically split ``doc_ids`` into train and val.

        With ``strata``, each stratum (e.g. gold label) is split separately so
        both sets keep the label balance. Same inputs + seed => same split.

        With ``balance`` and ``strata``, the train and val sets are then padded
        so every stratum has as many entries as the largest one, by repeating
        IDs of the smaller strata. Same inputs + seed => same balanced split.
        """
        rng = random.Random(seed)  # noqa: S311
        groups: dict[Hashable, list[int]] = defaultdict(list)
        for doc_id in sorted(set(doc_ids)):
            groups[strata.get(doc_id) if strata else None].append(doc_id)

        train: list[int] = []
        val: list[int] = []
        for key in sorted(groups, key=str):
            ids = groups[key]
            rng.shuffle(ids)
            n_val = round(len(ids) * val_fraction)
            val.extend(ids[:n_val])
            train.extend(ids[n_val:])

        if not train or not val:
            too_few = (
                f"Cannot split {len(set(doc_ids))} documents into non-empty"
                f" train and val sets with val_fraction={val_fraction}."
            )
            raise SplitsValidationError(too_few)

        balanced = balance and strata is not None
        if balanced:
            labels = {strata.get(doc_id) for doc_id in set(doc_ids)}
            train = _balance(train, strata, labels, rng, side="train")
            val = _balance(val, strata, labels, rng, side="val")

        return cls(
            seed=seed,
            val_fraction=val_fraction,
            source_stage=source_stage,
            stratified_on_attribute_id=stratified_on_attribute_id,
            balanced=balanced,
            train_ids=sorted(train),
            val_ids=sorted(val),
        )

    def dump_to_json(self, path: Path) -> None:
        """Persist the split to json."""
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
