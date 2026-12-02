"""Sub-split of the development set into optimiser train and val sets."""

import random
from collections import defaultdict
from collections.abc import Collection, Hashable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from deet.data_models.enums import BalancingStrategy
from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing import BalancedSets, BalancingContext, get_balancer


def include_flag(label: Any) -> bool:  # noqa: ANN401
    """
    Return True for an include and False for an exclude.

    Accepts a bool, or an int that is 0 or 1 (the screening output can be an
    integer attribute). Anything else, including None, is an error, because
    ``bool()`` would read it as an include or an exclude without meaning.
    """
    if isinstance(label, bool):
        return label
    if isinstance(label, int) and label in (0, 1):
        return bool(label)
    msg = (
        f"Cannot read include/exclude from the gold label {label!r}: expected"
        " true/false or 1/0."
    )
    raise SplitsValidationError(msg)


class OptimisationSplits(BaseModel):
    """Record of how development documents were divided for the optimiser."""

    seed: int
    val_fraction: float
    source_stage: str
    stratified_on_attribute_id: int
    balancing_strategy: BalancingStrategy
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
        strata: Mapping[int, Hashable],
        stratified_on_attribute_id: int,
        balancing_strategy: BalancingStrategy = BalancingStrategy.NONE,
        balancing_context: BalancingContext | None = None,
    ) -> "OptimisationSplits":
        """Return the splits. See ``create_with_artefacts``."""
        splits, _ = cls.create_with_artefacts(
            doc_ids,
            val_fraction=val_fraction,
            seed=seed,
            source_stage=source_stage,
            strata=strata,
            stratified_on_attribute_id=stratified_on_attribute_id,
            balancing_strategy=balancing_strategy,
            balancing_context=balancing_context,
        )
        return splits

    @classmethod
    def create_with_artefacts(  # noqa: PLR0913
        cls,
        doc_ids: Collection[int],
        *,
        val_fraction: float,
        seed: int,
        source_stage: str,
        strata: Mapping[int, Hashable],
        stratified_on_attribute_id: int,
        balancing_strategy: BalancingStrategy = BalancingStrategy.NONE,
        balancing_context: BalancingContext | None = None,
    ) -> tuple["OptimisationSplits", BalancedSets]:
        """
        Deterministically split ``doc_ids`` into train and val, then balance them.

        Each stratum (the gold label) is split separately, so both sets keep the
        label share. Then ``balancing_strategy`` balances train and val on their
        own. Same inputs + seed => same split.

        ``balancing_context`` carries the texts, the strategy config and a work
        folder. It may be omitted for strategies that need none of them.

        Returns the splits and what the balancing strategy produced: extra files and
        synthetic examples.
        """
        context = balancing_context or BalancingContext(
            texts={}, config=None, workdir=Path(), seed=seed
        )
        unique_ids = sorted(set(doc_ids))
        missing = [doc_id for doc_id in unique_ids if doc_id not in strata]
        if missing:
            no_stratum = (
                f"No stratum (gold label) for {len(missing)} documents, e.g."
                f" {missing[:5]}. Every document needs a label to be stratified."
            )
            raise SplitsValidationError(no_stratum)

        rng = random.Random(seed)  # noqa: S311
        groups: dict[Hashable, list[int]] = defaultdict(list)
        for doc_id in unique_ids:
            groups[strata[doc_id]].append(doc_id)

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
                f"Cannot split {len(unique_ids)} documents into non-empty"
                f" train and val sets with val_fraction={val_fraction}."
            )
            raise SplitsValidationError(too_few)

        is_include = {doc_id: include_flag(strata[doc_id]) for doc_id in unique_ids}
        balanced = get_balancer(balancing_strategy)(
            train, val, is_include, rng, context
        )

        splits = cls(
            seed=seed,
            val_fraction=val_fraction,
            source_stage=source_stage,
            stratified_on_attribute_id=stratified_on_attribute_id,
            balancing_strategy=balancing_strategy,
            train_ids=sorted(balanced.train_ids),
            val_ids=sorted(balanced.val_ids),
        )
        return splits, balanced

    def dump_to_json(self, path: Path) -> None:
        """Persist the split to json."""
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
