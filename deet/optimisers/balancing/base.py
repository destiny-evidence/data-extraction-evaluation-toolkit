"""Types shared by the balancing strategies."""

import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, Field

# Folder, inside a strategy folder, for checkpoints of an unfinished balancing run.
PARTIAL_DIR_NAME = "_partial"


@dataclass(frozen=True)
class BalancingContext:
    """Inputs a balancer may need beyond the IDs and labels."""

    # Abstract text (the dspy ``context``) of every document being split.
    texts: Mapping[int, str]
    # The validated per-strategy config, or None for strategies without one.
    config: BaseModel | None
    # Folder for checkpoints. Created lazily by a strategy that needs it.
    workdir: Path
    seed: int
    # Folder shared by all strategies of one development set, for caches such as the
    # exclude embeddings. None = do not cache.
    cache_dir: Path | None = None
    # Share of includes (INCLUDES/ALL) each side aims for. 0.5 = equal counts.
    include_ratio: float = 0.5


class SyntheticExample(BaseModel):
    """One synthetic include, made from a real include of the same side."""

    synthetic_id: int = Field(lt=0)
    source_doc_id: int = Field(gt=0)
    side: Literal["train", "val"]
    context: str
    label: Literal["include"] = "include"
    mode: str
    variant: int = Field(ge=1)
    model: str
    created_at: str


@dataclass
class BalancedSets:
    """The balanced train and val sets, plus any extra files to store with them."""

    train_ids: list[int]
    val_ids: list[int]
    # Maps a file name to its text content, written into the strategy folder.
    artefacts: dict[str, str] = field(default_factory=dict)
    synthetic_examples: list[SyntheticExample] = field(default_factory=list)


class Balancer(Protocol):
    """Balance the train and val sets, given the include/exclude value of each ID."""

    def __call__(
        self,
        train_ids: list[int],
        val_ids: list[int],
        is_include: Mapping[int, bool],
        rng: random.Random,
        context: BalancingContext,
        /,
    ) -> BalancedSets:
        """Return the balanced sets. ``is_include`` covers every ID in both sets."""
        ...
