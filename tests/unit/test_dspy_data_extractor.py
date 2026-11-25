"""Compiled-program extraction with dspy (skipped when the dspy extra is missing)."""

import pytest

dspy = pytest.importorskip("dspy")

from dspy.utils import DummyLM  # noqa: E402

from deet.data_models.base import AnnotationType, Attribute, AttributeType  # noqa: E402
from deet.extractors.base_extractor import (  # noqa: E402
    DataExtractionConfig,
    ExtractionMethod,
)
from deet.extractors.dspy_data_extractor import DSPyDataExtractor  # noqa: E402
from deet.optimisers import dspy_setup  # noqa: E402
from deet.optimisers.metrics import exact_match_metric  # noqa: E402
from deet.optimisers.program import (  # noqa: E402
    build_instructions,
    build_program,
    load_program,
    predictor_instructions,
    save_program,
)
from deet.settings import LLMProvider, get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_dspy(tmp_path, monkeypatch):
    """Keep dspy and deet caches out of the real cache folders."""
    monkeypatch.setattr(get_settings(), "base_disk_cache_dir", tmp_path)
    monkeypatch.setattr(dspy_setup, "_configure_cache", lambda *_: None)
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)


@pytest.fixture
def bool_attr() -> Attribute:
    return Attribute(
        attribute_id=11,
        attribute_label="Include",
        output_data_type=AttributeType.BOOL,
        prompt="Include the record if it reports a randomised trial.",
    )


@pytest.fixture
def two_attrs() -> list[Attribute]:
    return [
        Attribute(
            attribute_id=1,
            attribute_label="Population",
            output_data_type=AttributeType.STRING,
            prompt="Name the population.",
        ),
        Attribute(
            attribute_id=2,
            attribute_label="Design",
            output_data_type=AttributeType.STRING,
            prompt="Name the study design.",
        ),
    ]


def test_build_instructions_contains_every_attribute_prompt(two_attrs):
    """Each attribute prompt is in the seed instructions, under its own block."""
    text = build_instructions("System prompt.", two_attrs)

    assert text.startswith("System prompt.")
    for attribute in two_attrs:
        assert attribute.prompt in text
        assert f"### attribute_{attribute.attribute_id}" in text


def test_save_then_load_restores_optimised_instructions(tmp_path, two_attrs):
    """Loading a saved program restores its instructions over the seed ones."""
    seed = build_instructions("Seed.", two_attrs)
    program = build_program(two_attrs, seed)
    _, predictor = next(iter(program.named_predictors()))
    predictor.signature = predictor.signature.with_instructions("OPTIMISED TEXT")

    path = tmp_path / "optimised_program.json"
    save_program(program, path)
    loaded = load_program(two_attrs, seed, path)

    assert list(predictor_instructions(loaded).values()) == ["OPTIMISED TEXT"]


def test_extract_with_dummy_lm_returns_llm_annotation(tmp_path, bool_attr, monkeypatch):
    """A saved program run with a dummy LM gives one LLM annotation."""
    program_path = tmp_path / "optimised_program.json"
    save_program(build_program([bool_attr], "Seed."), program_path)

    answers = [{"plan": "The record reports a trial.", "attribute_11": "True"}]
    monkeypatch.setattr(dspy_setup, "build_task_lm", lambda _config: DummyLM(answers))

    config = DataExtractionConfig(
        method=ExtractionMethod.DSPY,
        provider=LLMProvider.OLLAMA,
        model="llama3",
        program_path=program_path,
    )
    result = DSPyDataExtractor(config).extract_from_document(
        attributes=[bool_attr], payload="A randomised trial of 40 adults."
    )

    assert len(result.annotations) == 1
    annotation = result.annotations[0]
    assert annotation.annotation_type == AnnotationType.LLM
    assert annotation.output_data is True


def test_extract_without_program_path_raises(bool_attr):
    """Extraction needs a compiled program; a missing program_path is a ValueError."""
    config = DataExtractionConfig(
        method=ExtractionMethod.DSPY,
        provider=LLMProvider.OLLAMA,
        model="llama3",
    )
    with pytest.raises(ValueError, match="program_path"):
        DSPyDataExtractor(config).extract_from_document(
            attributes=[bool_attr], payload="text"
        )


def _example(**labels) -> "dspy.Example":
    return dspy.Example(context="doc", document_id=1, **labels).with_inputs("context")


def test_exact_match_scores_one_when_every_attribute_matches():
    """A perfect prediction scores 1.0 with the all-correct feedback."""
    gold = _example(attribute_11=True, attribute_12="x")
    pred = dspy.Prediction(attribute_11=True, attribute_12="x")

    result = exact_match_metric(gold, pred)
    assert result.score == 1.0
    assert result.feedback == "All attributes correct."


def test_exact_match_scores_zero_and_explains_a_full_mismatch():
    """A wrong prediction scores 0.0 and the feedback names the wrong attributes."""
    gold = _example(attribute_11=True, attribute_12="x")
    pred = dspy.Prediction(attribute_11=False, attribute_12="y")

    result = exact_match_metric(gold, pred)
    assert result.score == 0.0
    assert "attribute_11" in result.feedback
    assert "attribute_12" in result.feedback


def test_exact_match_scores_partial_credit():
    """Half the attributes right scores 0.5."""
    gold = _example(attribute_11=True, attribute_12="x")
    pred = dspy.Prediction(attribute_11=True, attribute_12="y")

    assert exact_match_metric(gold, pred).score == 0.5
