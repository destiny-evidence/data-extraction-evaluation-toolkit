"""The synthesize_includes balancer, with a fake LM. No network calls are made."""

import json
import random
import threading
from collections import Counter
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import typer

from deet.data_models.base import AttributeType
from deet.data_models.enums import BalancingStrategy
from deet.exceptions import SplitsValidationError, SynthesisFailedError
from deet.optimisers import cli_helpers, dspy_setup
from deet.optimisers.balancing import BalancingContext
from deet.optimisers.balancing import synthesize_includes as module
from deet.optimisers.balancing.base import SyntheticExample
from deet.optimisers.balancing.configs import (
    MutationConfig,
    load_balancing_config,
)
from deet.optimisers.balancing.synthesize_includes import (
    CHECKPOINT_NAME,
    balance_synthesize_includes,
)
from deet.optimisers.config import GEPAConfig, OptimisationConfig
from deet.optimisers.examples import build_synthetic_examples
from deet.optimisers.program import attribute_field_name
from deet.optimisers.usage import UsageMonitor, get_active_monitor, set_active_monitor
from deet.settings import LLMProvider

CRITERIA = "A record is an include when it is about climate and health."
PARAPHRASE = "Rewrite in different words."
SETTING = "Move the study to another region."
VOCAB = [
    "heat",
    "wave",
    "hospital",
    "admission",
    "older",
    "adult",
    "region",
    "season",
    "cohort",
    "income",
    "climate",
    "exposure",
    "model",
    "risk",
    "flood",
    "drought",
    "policy",
    "adaptation",
    "emissions",
    "temperature",
    "mortality",
    "clinic",
    "district",
    "study",
    "design",
    "result",
    "finding",
]
SOURCE_WORDS = [
    "adults",
    "older",
    "cohort",
    "admissions",
    "hospital",
    "heat",
    "exposure",
    "season",
    "region",
    "income",
    "adjusted",
    "models",
    "risk",
    "climate",
    "records",
    "registry",
    "linked",
    "over",
    "years",
    "every",
    "district",
    "reported",
    "daily",
    "temperature",
    "outcomes",
    "and",
    "seasonal",
    "patterns",
    "with",
    "clear",
    "methods",
    "results",
    "and",
    "conclusions",
    "for",
    "public",
    "health",
    "services",
]


def source_text(doc_id: int) -> str:
    """Return an abstract of about 40 words, so the default answers pass the gates."""
    return f"Study {doc_id}: " + " ".join(SOURCE_WORDS[:44])


def default_answer(prompt: str) -> str:
    """Return a 48-word text that depends only on the prompt, so requests differ."""
    rng = random.Random(prompt)  # noqa: S311
    return " ".join(rng.choice(VOCAB) for _ in range(48))


class FakeLM:
    """Stands in for dspy.LM: it records requests and answers with a responder."""

    def __init__(
        self,
        responder: Callable[[str], str] | None = None,
        *,
        cost: float = 0.0,
        monitor: UsageMonitor | None = None,
    ) -> None:
        """Record nothing yet; answers come from ``responder`` or the default."""
        self.model = "azure/gpt-5.6-terra"
        self.requests: list = []
        self.phases: list = []
        self._responder = responder or default_answer
        self._cost = cost
        self._monitor = monitor
        self._lock = threading.Lock()

    def __call__(self, request: Any) -> SimpleNamespace:  # noqa: ANN401
        """Record the request and return a reply shaped like dspy's Response."""
        prompt = request.messages[-1].text
        with self._lock:
            self.requests.append(request)
            self.phases.append(self._monitor.phase if self._monitor else None)
        if self._monitor is not None and self._cost:
            self._monitor.record(
                "mutation", {"usage": {"prompt_tokens": 1}, "cost": self._cost}
            )
        return SimpleNamespace(message=SimpleNamespace(text=self._responder(prompt)))


@pytest.fixture(autouse=True)
def no_dspy_disk_cache(monkeypatch):
    """Keep dspy from configuring its disk cache in the user's cache folder."""
    monkeypatch.setattr(dspy_setup, "_configure_cache", lambda *_: None)


@pytest.fixture
def fake_lm(monkeypatch):
    """Install a FakeLM as the mutation LM. Returns a function to build one."""

    def install(responder=None, *, cost=0.0, monitor=None) -> FakeLM:
        lm = FakeLM(responder, cost=cost, monitor=monitor)
        monkeypatch.setattr(module, "build_lm", lambda *_args, **_kw: lm)
        return lm

    return install


def _config(**overrides) -> MutationConfig:
    fields = {
        "provider": LLMProvider.AZURE,
        "model": "gpt-5.6-terra",
        "inclusion_criteria": CRITERIA,
        "instructions": "Write a realistic abstract.",
        "mutation_modes": {"paraphrase": PARAPHRASE, "change_setting": SETTING},
        "num_threads": 4,
        "max_retries": 2,
    }
    fields.update(overrides)
    return MutationConfig(**fields)


def _context(
    tmp_path: Path, texts_for, config=None, include_ratio=0.5
) -> BalancingContext:
    return BalancingContext(
        texts={doc_id: source_text(doc_id) for doc_id in texts_for},
        config=config or _config(),
        workdir=tmp_path / "_partial",
        seed=42,
        include_ratio=include_ratio,
    )


# Train: 4 includes and 16 excludes (12 synthetic). Val: 2 includes, 8 excludes (6).
TRAIN = list(range(1, 21))
VAL = list(range(21, 31))
IS_INCLUDE = {doc_id: doc_id in {1, 2, 3, 4, 21, 22} for doc_id in [*TRAIN, *VAL]}


def _run(tmp_path, *, train=TRAIN, val=VAL, is_include=IS_INCLUDE, seed=42, **kw):
    config = kw.pop("config", None) or _config()
    include_ratio = kw.pop("include_ratio", 0.5)
    context = _context(
        tmp_path, [*train, *val], config=config, include_ratio=include_ratio
    )
    return balance_synthesize_includes(
        list(train),
        list(val),
        is_include,
        random.Random(seed),  # noqa: S311
        context,
    )


def _contents(examples) -> list[dict]:
    """Return the examples without created_at, the time each was made."""
    return [example.model_dump(exclude={"created_at"}) for example in examples]


def _with_synthetic_flags(result) -> dict[int, bool]:
    flags = dict(IS_INCLUDE)
    flags.update({example.synthetic_id: True for example in result.synthetic_examples})
    return flags


def test_planned_counts_make_includes_equal_excludes_per_side(tmp_path, fake_lm):
    """Each side ends with as many includes as excludes, as planned."""
    lm = fake_lm()
    result = _run(tmp_path)

    per_side = Counter(example.side for example in result.synthetic_examples)
    assert per_side == {"train": 12, "val": 6}
    assert len(lm.requests) == 18
    flags = _with_synthetic_flags(result)
    for ids in (result.train_ids, result.val_ids):
        counts = Counter(flags[doc_id] for doc_id in ids)
        assert counts[True] == counts[False], counts


def test_variants_per_source_differ_by_at_most_one(tmp_path, fake_lm):
    """With an uneven need, the first sources get one extra variant."""
    fake_lm()
    train = [1, 2, 3, *range(4, 14)]  # 3 includes, 10 excludes: 7 needed, 2 each + 1
    is_include = {d: d <= 3 for d in train}
    result = _run(tmp_path, train=train, val=[], is_include=is_include)

    per_source = Counter(example.source_doc_id for example in result.synthetic_examples)
    assert sum(per_source.values()) == 7
    assert max(per_source.values()) - min(per_source.values()) <= 1
    assert set(per_source) == {1, 2, 3}


def test_modes_cycle_over_the_variants_of_a_source(tmp_path, fake_lm):
    """Consecutive variants of one source use different modes when there are two."""
    fake_lm()
    result = _run(tmp_path)
    by_source: dict[int, list[SyntheticExample]] = {}
    for example in result.synthetic_examples:
        by_source.setdefault(example.source_doc_id, []).append(example)

    assert {e.mode for e in result.synthetic_examples} == {
        "paraphrase",
        "change_setting",
    }
    for examples in by_source.values():
        modes = [e.mode for e in sorted(examples, key=lambda e: e.variant)]
        assert all(a != b for a, b in pairwise(modes)), modes


def test_synthetic_ids_are_negative_unique_and_deterministic(tmp_path, fake_lm):
    """IDs run -1..-N and the same seed gives the same examples."""
    fake_lm()
    first = _run(tmp_path, seed=7)
    ids = [example.synthetic_id for example in first.synthetic_examples]
    assert ids == sorted(ids)
    assert sorted(ids) == list(range(-len(ids), 0))

    fake_lm()
    second = _run(tmp_path / "again", seed=7)
    assert _contents(first.synthetic_examples) == _contents(second.synthetic_examples)
    assert first.train_ids == second.train_ids


def test_synthetic_examples_stay_on_their_source_side(tmp_path, fake_lm):
    """A synthetic include sits on the same side as the real include it came from."""
    fake_lm()
    result = _run(tmp_path)
    train, val = set(TRAIN), set(VAL)
    for example in result.synthetic_examples:
        home = train if example.side == "train" else val
        assert example.source_doc_id in home
        assert example.label == "include"
        assert example.synthetic_id in (
            result.train_ids if home is train else result.val_ids
        )


def test_a_side_without_includes_raises_before_any_call(tmp_path, monkeypatch):
    """Nothing to rewrite on a side: a clear error, and the LM is never built."""

    def must_not_build(*_args: object, **_kwargs: object) -> None:
        msg = "the LM must not be built"
        raise AssertionError(msg)

    monkeypatch.setattr(module, "build_lm", must_not_build)
    is_include = {d: d > 5 for d in range(1, 16)}  # train has only excludes 1..5
    with pytest.raises(SplitsValidationError, match="train"):
        _run(
            tmp_path,
            train=list(range(1, 6)),
            val=list(range(6, 16)),
            is_include=is_include,
        )


def test_cap_is_checked_before_any_call(tmp_path, monkeypatch):
    """A plan above max_synthetic_per_side fails with the numbers, before any call."""

    def must_not_build(*_args: object, **_kwargs: object) -> None:
        msg = "the LM must not be built"
        raise AssertionError(msg)

    monkeypatch.setattr(module, "build_lm", must_not_build)
    config = _config(max_synthetic_per_side=10)
    with pytest.raises(SynthesisFailedError, match="max_synthetic_per_side") as info:
        _run(tmp_path, config=config)
    assert "train 12" in str(info.value)


def test_request_contains_criteria_mode_variant_and_settings(tmp_path, fake_lm):
    """The prompt names the criteria, mode and variant; settings go in the request."""
    lm = fake_lm()
    _run(tmp_path)
    request = lm.requests[0]
    text = request.messages[-1].text
    assert CRITERIA in text
    assert "Variant 1" in text
    assert PARAPHRASE in text or SETTING in text
    assert "Return only the new abstract text" in text
    assert request.system == "Write a realistic abstract."
    assert request.config.temperature == 1.0
    assert request.config.max_tokens == 16000


def test_every_request_is_unique(tmp_path, fake_lm):
    """Unique requests keep dspy's cache from returning one text for two variants."""
    lm = fake_lm()
    _run(tmp_path)
    texts = [request.messages[-1].text for request in lm.requests]
    assert len(set(texts)) == len(texts)


def _one_include_set():
    """Train: include 1, excludes 2-4 (2 needed). Val: include 5, exclude 6 (none)."""
    is_include = {1: True, 2: False, 3: False, 4: False, 5: True, 6: False}
    return [1, 2, 3, 4], [5, 6], is_include


def _study_one(prompt: str) -> bool:
    return "Study 1:" in prompt


@pytest.mark.parametrize(
    ("bad_reply", "gate"),
    [
        ("", "non-empty"),
        ("Too short.", "min_words"),
        (" ".join(["word"] * 200), "length"),
        (source_text(1), "similarity"),
    ],
)
def test_each_quality_gate_triggers_a_retry(tmp_path, fake_lm, bad_reply, gate):
    """A failed gate is retried with the next attempt number, then accepted."""

    def responder(prompt):
        if _study_one(prompt) and "Variant 1, attempt 1." in prompt:
            return bad_reply
        return default_answer(prompt)

    lm = fake_lm(responder)
    train, val, is_include = _one_include_set()
    result = _run(tmp_path, train=train, val=val, is_include=is_include)

    # Variant 1: the failing first attempt and the retry. Variant 2: one attempt.
    study_one = [r for r in lm.requests if _study_one(r.messages[-1].text)]
    assert len(study_one) == 3, gate
    assert len(result.synthetic_examples) == 2
    assert all(example.context != bad_reply for example in result.synthetic_examples)


def test_similarity_to_an_accepted_variant_is_a_gate_failure(tmp_path, fake_lm):
    """A variant that repeats an earlier variant of the same source is retried."""
    first_answer: dict[str, str] = {}

    def responder(prompt):
        if _study_one(prompt) and "Variant 1, attempt 1." in prompt:
            first_answer["text"] = default_answer(prompt)
            return first_answer["text"]
        if _study_one(prompt) and "Variant 2, attempt 1." in prompt:
            return first_answer["text"]
        return default_answer(prompt)

    lm = fake_lm(responder)
    train, val, is_include = _one_include_set()
    result = _run(
        tmp_path,
        train=train,
        val=val,
        is_include=is_include,
        config=_config(num_threads=1),
    )
    variant_two = [e for e in result.synthetic_examples if e.variant == 2]
    assert variant_two[0].context != first_answer["text"]
    assert len([r for r in lm.requests if "Variant 2," in r.messages[-1].text]) == 2


def test_exhausted_retries_raise_naming_the_source_and_gate(tmp_path, fake_lm):
    """After max_retries + 1 failed attempts the run stops with a named error."""
    lm = fake_lm(lambda _prompt: "")
    train, val, is_include = _one_include_set()
    with pytest.raises(SynthesisFailedError, match="source document 1") as info:
        _run(tmp_path, train=train, val=val, is_include=is_include)
    assert "non-empty" in str(info.value)
    assert len(lm.requests) == 3  # max_retries (2) + the first attempt


def test_resume_makes_only_the_missing_calls(tmp_path, fake_lm):
    """Checkpoint lines are reused; only the missing examples are requested."""
    first_lm = fake_lm()
    first = _run(tmp_path)
    checkpoint = tmp_path / "_partial" / CHECKPOINT_NAME
    lines = checkpoint.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 18
    checkpoint.write_text("\n".join(lines[:10]) + "\n", encoding="utf-8")

    second_lm = fake_lm()
    second = _run(tmp_path)
    assert len(first_lm.requests) == 18
    assert len(second_lm.requests) == 8
    assert _contents(second.synthetic_examples) == _contents(first.synthetic_examples)


def test_checkpoint_line_with_another_source_hash_is_ignored(tmp_path, fake_lm):
    """A line whose source abstract changed is not reused, so it is requested again."""
    fake_lm()
    first = _run(tmp_path)
    checkpoint = tmp_path / "_partial" / CHECKPOINT_NAME
    records = [
        json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()
    ]
    records[0]["source_text_hash"] = "not-the-hash"
    checkpoint.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    second_lm = fake_lm()
    second = _run(tmp_path)
    assert len(second_lm.requests) == 1
    assert _contents(second.synthetic_examples) == _contents(first.synthetic_examples)


def test_a_torn_checkpoint_line_is_skipped(tmp_path, fake_lm):
    """A last line cut off by a crash does not stop the run."""
    fake_lm()
    _run(tmp_path)
    checkpoint = tmp_path / "_partial" / CHECKPOINT_NAME
    checkpoint.write_text(
        checkpoint.read_text(encoding="utf-8") + '{"synthetic_id": -3, "con',
        encoding="utf-8",
    )
    second_lm = fake_lm()
    _run(tmp_path)
    assert second_lm.requests == []


def test_monitor_phase_is_restored_after_success(tmp_path, fake_lm):
    """During the balancing the phase is `balance`; afterwards it is what it was."""
    monitor = UsageMonitor()
    monitor.phase = "optimise"
    set_active_monitor(monitor)
    try:
        lm = fake_lm(monitor=monitor)
        _run(tmp_path)
        assert set(lm.phases) == {"balance"}
        assert monitor.phase == "optimise"
        assert get_active_monitor() is monitor
    finally:
        set_active_monitor(None)


def test_monitor_phase_is_restored_after_an_error(tmp_path, fake_lm):
    """A failed run also gives the monitor its phase back."""
    monitor = UsageMonitor()
    monitor.phase = "optimise"
    set_active_monitor(monitor)
    try:
        fake_lm(lambda _prompt: "", monitor=monitor)
        train, val, is_include = _one_include_set()
        with pytest.raises(SynthesisFailedError):
            _run(tmp_path, train=train, val=val, is_include=is_include)
        assert monitor.phase == "optimise"
    finally:
        set_active_monitor(None)


def test_cost_limit_stops_submitting_and_keeps_the_partial_file(tmp_path, fake_lm):
    """At the cost limit no more calls are made, and the run fails."""
    monitor = UsageMonitor(max_cost=0.5)
    set_active_monitor(monitor)
    try:
        lm = fake_lm(cost=0.3, monitor=monitor)
        with pytest.raises(SynthesisFailedError, match="cost limit reached"):
            _run(tmp_path, config=_config(num_threads=1))
        assert len(lm.requests) == 2
        checkpoint = tmp_path / "_partial" / CHECKPOINT_NAME
        assert len(checkpoint.read_text(encoding="utf-8").splitlines()) == 2
    finally:
        set_active_monitor(None)


def test_build_synthetic_examples_keeps_label_and_input_keys():
    """A synthetic example is its source with a new context and ID, labels unchanged."""
    dspy = pytest.importorskip("dspy")
    source = dspy.Example(
        context="Real abstract.", document_id=4, include=True
    ).with_inputs("context")
    row = SyntheticExample(
        synthetic_id=-1,
        source_doc_id=4,
        side="train",
        context="New abstract.",
        mode="paraphrase",
        variant=1,
        model="gpt-5.6-terra",
        created_at="2026-12-02T10:00:00+00:00",
    )
    made = build_synthetic_examples([row], {4: source})[-1]
    assert made.context == "New abstract."
    assert made.document_id == -1
    assert made.include is True
    assert set(made.inputs().keys()) == {"context"}
    assert source.context == "Real abstract."


# --- the CLI helper with a stored set -------------------------------------------

SYNTH_YAML = """\
provider: azure
model: gpt-5.6-terra
inclusion_criteria: Climate and health.
instructions: Write an abstract.
mutation_modes:
  paraphrase: Rewrite in other words.
  change_setting: Move the study to another region.
num_threads: 4
max_retries: 2
"""
ATTRIBUTE_ID = 9
DEV_IDS = list(range(1, 41))


def _dev_labels() -> dict[int, bool]:
    return {doc_id: doc_id % 4 == 0 for doc_id in DEV_IDS}


def _dev_examples() -> dict[int, dict]:
    field = attribute_field_name(
        SimpleNamespace(attribute_id=ATTRIBUTE_ID), screening=False
    )
    return {
        doc_id: {field: value, "context": source_text(doc_id)}
        for doc_id, value in _dev_labels().items()
    }


def _dev_processed():
    attribute = SimpleNamespace(
        attribute_id=ATTRIBUTE_ID, output_data_type=AttributeType.BOOL
    )
    return SimpleNamespace(attributes=[attribute])


def _project(tmp_path: Path):
    eval_path = tmp_path / "evaluation_splits.json"
    eval_path.write_text(
        json.dumps({"current_stage": "development", "development": DEV_IDS}),
        encoding="utf-8",
    )
    return SimpleNamespace(
        evaluation_splits_path=eval_path,
        train_val_splits_dir=tmp_path / "train-val_splits",
    )


def _synth_opt_config(config_path: Path) -> OptimisationConfig:
    return OptimisationConfig(
        val_fraction=0.25,
        seed=42,
        balancing_strategy=BalancingStrategy.SYNTHESIZE_INCLUDES,
        balancing_config_path=config_path,
        gepa=GEPAConfig(
            auto="light",
            reflection_provider=LLMProvider.OLLAMA,
            reflection_model="llama3",
        ),
    )


def _write_config(tmp_path: Path, text: str = SYNTH_YAML) -> Path:
    path = tmp_path / "mutation.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _load_set(project, config_path: Path):
    opt_config = _synth_opt_config(config_path)
    balancing_config = load_balancing_config(
        BalancingStrategy.SYNTHESIZE_INCLUDES, config_path
    )
    return cli_helpers._load_or_create_splits(
        project,
        opt_config,
        _dev_examples(),
        _dev_processed(),
        "development",
        balancing_config,
    )


def test_first_call_stores_the_set_and_second_call_makes_no_calls(tmp_path, fake_lm):
    """The first call writes the full set; the second loads it with zero LM calls."""
    project = _project(tmp_path)
    config_path = _write_config(tmp_path)

    lm = fake_lm()
    splits, synthetic = _load_set(project, config_path)
    assert len(lm.requests) == 20
    assert len(synthetic) == 20

    folder = next((tmp_path / "train-val_splits").rglob("manifest.json")).parent
    assert folder.name.startswith("synthesize_includes_")
    for name in (
        "splits.json",
        "labels.json",
        "synthetic_examples.csv",
        "balancing_config.yaml",
        "manifest.json",
    ):
        assert (folder / name).exists(), name
    assert not (folder / "_partial").exists()

    second_lm = fake_lm()
    splits_again, synthetic_again = _load_set(project, config_path)
    assert second_lm.requests == []
    assert splits_again == splits
    assert synthetic_again == synthetic
    assert set(splits.train_ids) >= {
        e.synthetic_id for e in synthetic if e.side == "train"
    }


@pytest.mark.parametrize("cap", [2])
def test_failed_synthesis_leaves_no_stored_set(tmp_path, fake_lm, cap):
    """A balancing error stores no splits.json or manifest.json."""
    project = _project(tmp_path)
    config_path = _write_config(
        tmp_path, SYNTH_YAML + f"max_synthetic_per_side: {cap}\n"
    )
    fake_lm()
    with pytest.raises(typer.Exit):
        _load_set(project, config_path)
    root = tmp_path / "train-val_splits"
    assert list(root.rglob("splits.json")) == []
    assert list(root.rglob("manifest.json")) == []


@pytest.mark.parametrize(
    ("include_ratio", "train_synthetic", "val_synthetic"),
    [(0.3, 3, 1), (0.7, 33, 17)],
)
def test_ratio_sets_how_many_synthetic_includes_each_side_gets(
    include_ratio, train_synthetic, val_synthetic
):
    """Train has 4 includes and 16 excludes, val 2 and 8. The ratio sets the count."""
    slots = module._plan(
        TRAIN,
        VAL,
        IS_INCLUDE,
        random.Random(42),  # noqa: S311
        _config(),
        include_ratio=include_ratio,
    )
    per_side = Counter(slot.side for slot in slots)
    assert per_side == {"train": train_synthetic, "val": val_synthetic}


def test_half_ratio_plans_the_same_as_the_default():
    """Passing 0.5 explicitly plans exactly what the default plans."""
    default = module._plan(TRAIN, VAL, IS_INCLUDE, random.Random(42), _config())  # noqa: S311
    explicit = module._plan(
        TRAIN,
        VAL,
        IS_INCLUDE,
        random.Random(42),  # noqa: S311
        _config(),
        include_ratio=0.5,
    )
    assert explicit == default
    assert len(default) == 18


def test_ratio_below_the_current_share_raises_before_any_call(tmp_path, monkeypatch):
    """
    Train has 4 includes for 16 excludes, above a 0.10 share: no LM is built.

    Synthesis only adds includes, so it fails with a clear message instead.
    """

    def must_not_build(*_args: object, **_kwargs: object) -> None:
        msg = "the LM must not be built"
        raise AssertionError(msg)

    monkeypatch.setattr(module, "build_lm", must_not_build)
    with pytest.raises(SplitsValidationError, match=r"include_ratio 0\.10"):
        _run(tmp_path, include_ratio=0.1)
