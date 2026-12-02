"""Types shared by the balancing strategies."""

import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class BalancedSets:
    """The balanced train and val sets, plus any extra files to store with them."""

    train_ids: list[int]
    val_ids: list[int]
    # Maps a file name to its text content, written into the strategy folder.
    artefacts: dict[str, str] = field(default_factory=dict)


class Balancer(Protocol):
    """Balance the train and val sets, given the include/exclude value of each ID."""

    def __call__(
        self,
        train_ids: list[int],
        val_ids: list[int],
        is_include: Mapping[int, bool],
        rng: random.Random,
        /,
    ) -> BalancedSets:
        """Return the balanced sets. ``is_include`` covers every ID in both sets."""
        ...
