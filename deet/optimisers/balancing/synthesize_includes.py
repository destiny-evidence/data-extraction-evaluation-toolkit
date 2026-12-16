"""
The `synthesize_includes` strategy: an LLM rewrites include abstracts until the
includes of each side equal its excludes.

Synthetic includes are ordinary includes for the optimiser (train and val alike).
Each one is a rewrite of a real include of the same side and keeps its label.
Accepted examples are checkpointed one JSON line at a time in
``<workdir>/synthetic.jsonl``, so an interrupted run resumes without repeating them.
"""

import difflib
import hashlib
import json
import random
import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import ValidationError

from deet.exceptions import SplitsValidationError, SynthesisFailedError
from deet.optimisers.balancing.base import (
    BalancedSets,
    BalancingContext,
    SyntheticExample,
)
from deet.optimisers.balancing.configs import MutationConfig
from deet.optimisers.balancing.ratio import needed_includes
from deet.optimisers.dspy_setup import build_lm, require_dspy
from deet.optimisers.usage import UsageMonitor, get_active_monitor

CHECKPOINT_NAME = "synthetic.jsonl"
MUTATION_PHASE = "balance"
MUTATION_ROLE = "mutation"


@dataclass(frozen=True)
class _Slot:
    """One synthetic example that the plan says must exist."""

    synthetic_id: int
    side: Literal["train", "val"]
    source_doc_id: int
    variant: int  # 1-based, per source
    mode: str


def _sha256(text: str) -> str:
    """Return the SHA-256 hex digest of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _plan(  # noqa: PLR0913, PLR0917
    train_ids: Sequence[int],
    val_ids: Sequence[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    cfg: MutationConfig,
    include_ratio: float = 0.5,
) -> list[_Slot]:
    """
    Decide every synthetic example, without any API call.

    Per side, each include is a source. ``n_needed`` is the number of includes that
    makes the includes ``include_ratio`` of the side, minus the includes it has.
    Sources are shuffled, and each gets ``n_needed // n_inc`` variants, the first
    ``n_needed % n_inc`` one extra. Modes cycle over the variants. Synthetic IDs are
    negative, assigned in the order of (side, source, variant).
    """
    modes = list(cfg.mutation_modes)
    planned: list[tuple[Literal["train", "val"], int, int, str]] = []
    sides: list[tuple[Literal["train", "val"], Sequence[int]]] = [
        ("train", train_ids),
        ("val", val_ids),
    ]
    for side, ids in sides:
        includes = sorted(doc_id for doc_id in ids if is_include[doc_id])
        n_excl = sum(1 for doc_id in ids if not is_include[doc_id])
        n_needed = needed_includes(n_excl, include_ratio) - len(includes)
        if n_needed < 0:
            too_many = (
                f"Optimiser {side} set has {len(includes)} includes for {n_excl}"
                f" excludes, a larger share than include_ratio {include_ratio:.2f}."
                " synthesize_includes only adds includes, so use a lower"
                " include_ratio or a drop_excludes strategy for this set."
            )
            raise SplitsValidationError(too_many)
        if n_needed == 0:
            continue
        if not includes:
            no_sources = (
                f"Cannot synthesise includes for the optimiser {side} set: it has no"
                " includes to rewrite. Use a larger development set or a smaller"
                " val_fraction."
            )
            raise SplitsValidationError(no_sources)

        rng.shuffle(includes)
        base, extra = divmod(n_needed, len(includes))
        for source_index, source in enumerate(includes):
            n_variants = base + (1 if source_index < extra else 0)
            for variant in range(1, n_variants + 1):
                mode = modes[(source_index + variant) % len(modes)]
                planned.append((side, source, variant, mode))

    per_side: dict[str, int] = {"train": 0, "val": 0}
    for item in planned:
        per_side[item[0]] += 1
    if cfg.max_synthetic_per_side is not None:
        for name, count in per_side.items():
            if count > cfg.max_synthetic_per_side:
                too_many = (
                    f"synthesize_includes would make {count} synthetic includes for the"
                    f" optimiser {name} set (train {per_side['train']}, val"
                    f" {per_side['val']}), above max_synthetic_per_side"
                    f" {cfg.max_synthetic_per_side}. Raise the cap in the balancing"
                    " config or use a smaller development set."
                )
                raise SynthesisFailedError(too_many)

    planned.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        _Slot(
            synthetic_id=-(index + 1),
            side=side,
            source_doc_id=source,
            variant=variant,
            mode=mode,
        )
        for index, (side, source, variant, mode) in enumerate(planned)
    ]


def _read_checkpoint(
    path: Path,
    slots: Mapping[int, _Slot],
    source_hashes: Mapping[int, str],
    model: str,
) -> dict[int, SyntheticExample]:
    """
    Return the examples of earlier runs that still match the plan.

    A line is reused only if its identifying fields match the current plan. Lines
    that do not parse (for example one cut short by a crash) are skipped.
    """
    if not path.exists():
        return {}
    reused: dict[int, SyntheticExample] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            example = SyntheticExample.model_validate(record)
        except (json.JSONDecodeError, ValidationError):
            continue
        slot = slots.get(example.synthetic_id)
        if slot is None:
            continue
        matches = (
            example.side == slot.side
            and example.source_doc_id == slot.source_doc_id
            and example.variant == slot.variant
            and example.mode == slot.mode
            and example.model == model
            and record.get("source_text_hash") == source_hashes[slot.source_doc_id]
        )
        if matches:
            reused[slot.synthetic_id] = example
    return reused


def _append_checkpoint(
    path: Path,
    lock: threading.Lock,
    example: SyntheticExample,
    source_text_hash: str,
) -> None:
    """Append one accepted example to the checkpoint file as one JSON line."""
    record = {**example.model_dump(mode="json"), "source_text_hash": source_text_hash}
    line = json.dumps(record, ensure_ascii=False)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _user_message(
    cfg: MutationConfig, slot: _Slot, source_text: str, attempt: int
) -> str:
    """Build the user message. Variant and attempt numbers make each request unique."""
    return "\n\n".join(
        [
            "Inclusion criteria. The new abstract must still satisfy them:",
            cfg.inclusion_criteria.strip(),
            f"Change to make ({slot.mode}): {cfg.mutation_modes[slot.mode].strip()}",
            f"Variant {slot.variant}, attempt {attempt}.",
            "Original abstract:",
            source_text.strip(),
            "Return only the new abstract text, no title, no commentary.",
        ]
    )


def _similarity(a: str, b: str) -> float:
    """Return the difflib similarity ratio of two texts, from 0 to 1."""
    return difflib.SequenceMatcher(None, a, b).ratio()


def _gate_failure(
    candidate: str,
    source_text: str,
    accepted: Sequence[str],
    cfg: MutationConfig,
) -> str | None:
    """Return the name of the first quality gate the candidate fails, or None."""
    if not candidate:
        return "non-empty"
    words = len(candidate.split())
    if words < cfg.min_words:
        return "min_words"
    length_ratio = words / max(len(source_text.split()), 1)
    if not cfg.min_length_ratio <= length_ratio <= cfg.max_length_ratio:
        return "length"
    if _similarity(candidate, source_text) > cfg.max_similarity or any(
        _similarity(candidate, other) > cfg.max_similarity for other in accepted
    ):
        return "similarity"
    return None


def _over_cost_limit(monitor: UsageMonitor | None) -> bool:
    """Return True once the monitor's total cost has reached its limit."""
    return (
        monitor is not None
        and monitor.max_cost is not None
        and monitor.total_cost() >= monitor.max_cost
    )


def _request_text(lm: Any, lm15: Any, cfg: MutationConfig, user_text: str) -> str:  # noqa: ANN401
    """
    Send one request to the LM and return the text of the reply.

    dspy 3.5 removed the ``messages=`` argument. ``lm(Request)`` takes a
    ``dspy.lm15.Request`` and returns one ``dspy.lm15.Response``. The request holds
    the system text and the generation settings, so they do not depend on the LM's
    defaults. dspy's response cache stays on (the default) and keys on the whole
    request, so an identical request is answered from the cache, not re-sent.
    """
    request = lm15.Request(
        model=lm.model,
        messages=(lm15.Message.user(user_text),),
        system=cfg.instructions,
        config=lm15.Config(temperature=cfg.temperature, max_tokens=cfg.max_tokens),
    )
    response = lm(request)
    return (response.message.text or "").strip()


def _generate(  # noqa: PLR0913, PLR0917
    slot: _Slot,
    source_text: str,
    accepted: Sequence[str],
    cfg: MutationConfig,
    lm: Any,  # noqa: ANN401
    lm15: Any,  # noqa: ANN401
    stop: threading.Event,
    monitor: UsageMonitor | None,
) -> str | None:
    """
    Return an accepted rewrite for ``slot``, or None if the cost limit stopped it.

    A failed quality gate is retried, up to ``max_retries`` times. Raises
    ``SynthesisFailedError`` when the last attempt fails too.
    """
    gate = "non-empty"
    attempts = cfg.max_retries + 1
    for attempt in range(1, attempts + 1):
        if stop.is_set() or _over_cost_limit(monitor):
            stop.set()
            return None
        candidate = _request_text(
            lm, lm15, cfg, _user_message(cfg, slot, source_text, attempt)
        )
        failure = _gate_failure(candidate, source_text, accepted, cfg)
        if failure is None:
            return candidate
        gate = failure
        logger.debug(
            "Synthetic include {} (source {}, attempt {}) failed the {} gate.",
            slot.synthetic_id,
            slot.source_doc_id,
            attempt,
            failure,
        )
    failed = (
        f"Could not synthesise an include from source document {slot.source_doc_id}"
        f" ({slot.side} side) after {attempts} attempts: the {gate} gate failed each"
        " time. Check the mutation config, or raise max_retries."
    )
    raise SynthesisFailedError(failed)


def _run_source(  # noqa: PLR0913, PLR0917
    slots: Sequence[_Slot],
    source_text: str,
    reused: Mapping[int, SyntheticExample],
    cfg: MutationConfig,
    lm: Any,  # noqa: ANN401
    lm15: Any,  # noqa: ANN401
    checkpoint: Path,
    lock: threading.Lock,
    stop: threading.Event,
    monitor: UsageMonitor | None,
) -> dict[int, SyntheticExample]:
    """Make the missing variants of one source, in variant order."""
    source_hash = _sha256(source_text)
    accepted: list[str] = []
    made: dict[int, SyntheticExample] = {}
    for slot in slots:
        if slot.synthetic_id in reused:
            accepted.append(reused[slot.synthetic_id].context)
            continue
        text = _generate(slot, source_text, accepted, cfg, lm, lm15, stop, monitor)
        if text is None:
            break
        example = SyntheticExample(
            synthetic_id=slot.synthetic_id,
            source_doc_id=slot.source_doc_id,
            side=slot.side,
            context=text,
            mode=slot.mode,
            variant=slot.variant,
            model=cfg.model,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        _append_checkpoint(checkpoint, lock, example, source_hash)
        made[slot.synthetic_id] = example
        accepted.append(text)
    return made


def _generate_all(
    missing: Sequence[_Slot],
    all_slots: Sequence[_Slot],
    reused: Mapping[int, SyntheticExample],
    context: BalancingContext,
    cfg: MutationConfig,
) -> dict[int, SyntheticExample]:
    """Make every missing example, one task per source, and return the new ones."""
    lm = build_lm(
        cfg.provider,
        cfg.model,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        max_context_tokens=cfg.max_context_tokens,
        role=MUTATION_ROLE,
    )
    lm15 = require_dspy().lm15

    slots_by_source: dict[int, list[_Slot]] = defaultdict(list)
    for slot in sorted(all_slots, key=lambda s: (s.source_doc_id, s.variant)):
        slots_by_source[slot.source_doc_id].append(slot)
    missing_sources = sorted({slot.source_doc_id for slot in missing})

    checkpoint = context.workdir / CHECKPOINT_NAME
    lock = threading.Lock()
    stop = threading.Event()
    monitor = get_active_monitor()
    previous_phase = monitor.phase if monitor is not None else ""
    if monitor is not None:
        monitor.phase = MUTATION_PHASE

    made: dict[int, SyntheticExample] = {}
    try:
        with ThreadPoolExecutor(max_workers=cfg.num_threads) as pool:
            futures = [
                pool.submit(
                    _run_source,
                    slots_by_source[source],
                    context.texts[source],
                    reused,
                    cfg,
                    lm,
                    lm15,
                    checkpoint,
                    lock,
                    stop,
                    monitor,
                )
                for source in missing_sources
            ]
            try:
                for future in as_completed(futures):
                    made.update(future.result())
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                raise
    finally:
        if monitor is not None:
            monitor.phase = previous_phase

    unfinished = len(all_slots) - len(reused) - len(made)
    if unfinished:
        limit = monitor.max_cost if monitor is not None else None
        stopped = (
            f"cost limit reached (${limit}) with {unfinished} synthetic includes not"
            f" yet made. The finished ones are kept in {checkpoint}. The sets were not"
            " stored. Raise the cost limit and rerun to finish them."
        )
        raise SynthesisFailedError(stopped)
    return made


def balance_synthesize_includes(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """
    Add synthetic includes to train and val until includes are ``include_ratio``
    of each side.

    The plan is fixed before any call (see ``_plan``). Examples in the checkpoint
    file are reused when they still match the plan, and only the missing ones are
    requested from the LM.
    """
    cfg = context.config
    if not isinstance(cfg, MutationConfig):
        msg = "synthesize_includes needs a MutationConfig in the balancing context."
        raise TypeError(msg)
    if any(doc_id <= 0 for doc_id in [*train_ids, *val_ids]):
        msg = (
            "synthesize_includes needs positive document IDs (negatives are reserved)."
        )
        raise SplitsValidationError(msg)

    slots = _plan(
        train_ids, val_ids, is_include, rng, cfg, include_ratio=context.include_ratio
    )
    if not slots:
        return BalancedSets(train_ids=sorted(train_ids), val_ids=sorted(val_ids))

    missing_texts = sorted({s.source_doc_id for s in slots} - set(context.texts))
    if missing_texts:
        no_text = (
            f"No abstract text for {len(missing_texts)} source documents, e.g."
            f" {missing_texts[:5]}. Synthesis needs the abstract of every include."
        )
        raise SplitsValidationError(no_text)

    slots_by_id = {slot.synthetic_id: slot for slot in slots}
    source_hashes = {
        s.source_doc_id: _sha256(context.texts[s.source_doc_id]) for s in slots
    }
    reused = _read_checkpoint(
        context.workdir / CHECKPOINT_NAME, slots_by_id, source_hashes, cfg.model
    )
    missing = [slot for slot in slots if slot.synthetic_id not in reused]
    n_train = sum(1 for s in slots if s.side == "train")
    logger.info(
        "synthesize_includes: {} synthetic includes planned (train {}, val {}) with"
        " model {}; {} reused from checkpoint, {} LLM calls to make.",
        len(slots),
        n_train,
        len(slots) - n_train,
        cfg.model,
        len(reused),
        len(missing),
    )

    made = _generate_all(missing, slots, reused, context, cfg) if missing else {}
    examples = sorted([*reused.values(), *made.values()], key=lambda e: e.synthetic_id)
    train_out = [*train_ids, *(e.synthetic_id for e in examples if e.side == "train")]
    val_out = [*val_ids, *(e.synthetic_id for e in examples if e.side == "val")]
    return BalancedSets(
        train_ids=sorted(train_out),
        val_ids=sorted(val_out),
        synthetic_examples=examples,
    )
