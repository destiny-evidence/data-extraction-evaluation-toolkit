"""Sub-split of the development set into optimiser train/val sets."""

import random
from collections import defaultdict
from collections.abc import Collection, Hashable, Mapping
from pathlib import Path

from pydantic import BaseModel

from deet.exceptions import SplitsValidationError


class OptimisationSplits(BaseModel):
    """Record of how development documents were divided for the optimiser."""

    seed: int
    val_fraction: float
    source_stage: str
    stratified_on_attribute_id: int | None = None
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
    ) -> "OptimisationSplits":
        """
        Deterministically split ``doc_ids`` into train and val.

        With ``strata``, each stratum (e.g. gold label) is split separately so
        both sets keep the label balance. Same inputs + seed => same split.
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

        return cls(
            seed=seed,
            val_fraction=val_fraction,
            source_stage=source_stage,
            stratified_on_attribute_id=stratified_on_attribute_id,
            train_ids=sorted(train),
            val_ids=sorted(val),
        )

    def dump_to_json(self, path: Path) -> None:
        """Persist the split to json."""
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
