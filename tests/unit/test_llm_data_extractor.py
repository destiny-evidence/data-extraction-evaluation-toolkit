"""Tests for the LLM data extractor module."""

import json
import threading
import time
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import litellm
import pytest
from litellm.types.decisions import (
    DecisionsResponse,
    OpenAIChoiceAnswer,
    OpenAIChoiceProbability,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
    OpenAIPredicateAnswer,
    OpenAIRefusalAnswer,
)
from loguru import logger
from pydantic import ValidationError

from deet.data_models.base import (
    AnnotationType,
    Attribute,
    AttributeType,
    CategoricalOption,
    GoldStandardAnnotation,
    LLMInputSchema,
    build_llm_response_model,
)
from deet.data_models.documents import ContextType, Document
from deet.data_models.eppi import (
    EppiAttribute,
    EppiAttributeSelectionType,
    EppiDocument,
)
from deet.data_models.extraction import DocumentExtractionResult, ExtractionRunOutput
from deet.exceptions import (
    ContextTooLongError,
    LLMModelNotFoundError,
    LLMQuotaExceededError,
    NoDocumentsExtractedError,
    RepeatedDocumentFailuresError,
    RunAbortingError,
    UnsupportedModelParamsError,
)
from deet.extractors.base_extractor import (
    DEFAULT_MAX_CONSECUTIVE_FAILURES,
    DataExtractionConfig,
    PromptConfig,
)
from deet.extractors.llm_data_extractor import (
    LLMDataExtractor,
)
from deet.processors.csv_annotation_converter import CSVAnnotationConverter
from deet.settings import DataExtractionSettings, DecisionApiType, LLMProvider
from deet.utils.tokenisation import count_tokens

# @pytest.fixture(autouse=True)
# def mock_settings(monkeypatch):
#     """
#     Fixture to mock the module-level settings object in llm_data_extractor.
#     This is necessary because the module loads settings at import time.
#     `autouse=True` ensures it runs for every test in this file.
#     """
#     mock_settings_obj = MagicMock()
#     mock_settings_obj.llm_model = "test-model"
#     mock_settings_obj.llm_temperature = 0.1
#     mock_settings_obj.llm_max_tokens = 1024
#     mock_settings_obj.llm_max_context_tokens = None
#     mock_settings_obj.azure_deployment = "test-deployment"
#     mock_settings_obj.azure_api_key.get_secret_value.return_value = "test-key"
#     mock_settings_obj.azure_api_base.get_secret_value.return_value = "test-base"
#     mock_settings_obj.llm_provider = "ollama"

#     monkeypatch.setattr(
#         "deet.extractors.llm_data_extractor.settings", mock_settings_obj
#     )
#     return mock_settings_obj


@pytest.fixture
def mock_settings() -> MagicMock:
    """
    Fixture providing a mock DataExtractionSettings instance.

    Settings are now injected explicitly into LLMDataExtractor rather than
    loaded at module import time, so this is passed directly to the
    constructor in tests instead of being patched onto the module.

    Every provider receives the same test key and base.
    """
    mock_settings_obj = MagicMock(spec=DataExtractionSettings)
    mock_settings_obj.credentials_for.return_value = ("test-key", "test-base")
    return mock_settings_obj


@pytest.fixture
def sample_eppi_document() -> EppiDocument:
    """Fixture for a sample EppiDocument."""
    reference = {
        "document_id": 12345,
        "name": "Test Document",
        "context": "This is the abstract.",
        "Abstract": "The document's abstract.",
    }
    return EppiDocument.model_validate(reference)


@pytest.fixture
def sample_eppi_attributes() -> list[EppiAttribute]:
    """Fixture for a list of sample EppiAttributes."""
    return [
        EppiAttribute(  # type: ignore [call-arg] # old
            attribute_id=1234,
            attribute_label="Attribute 1",
            output_data_type=AttributeType.BOOL,
            attribute_set_description="Is attribute 1 present?",
            attribute_type=EppiAttributeSelectionType.SELECTABLE,
        ),
        EppiAttribute(  # type: ignore [call-arg]# new
            attribute_id=2345,
            prompt="What is the question?",
            attribute_label="Attribute 2",
            output_data_type=AttributeType.BOOL,
            attribute_set_description="foo",
            attribute_type=EppiAttributeSelectionType.SELECTABLE,
        ),
    ]


@pytest.fixture
def default_config() -> DataExtractionConfig:
    """Fixture for a default DataExtractionConfig."""
    return DataExtractionConfig()


@pytest.fixture
def llm_extractor(request, default_config, mock_settings) -> LLMDataExtractor:
    """Fixture for an LLMDataExtractor instance."""
    # Patch file reads in the PromptConfig validator
    with patch("pathlib.Path.read_text", return_value="Default system prompt"):
        return LLMDataExtractor(config=default_config, settings=mock_settings)


def create_llm_extractor(default_config, mock_settings) -> LLMDataExtractor:
    """
    Create an LLMDataExtractor instance.

    Useful when we want to test different configuration options.
    """
    with patch("pathlib.Path.read_text", return_value="Default system prompt"):
        return LLMDataExtractor(config=default_config, settings=mock_settings)


@pytest.fixture
def mock_litellm_completion():
    """Fixture to mock the litellm.completion call."""
    with patch("litellm.completion") as mock_completion:
        response_content = {
            "attribute_1234": {
                "output_data": True,
                "reasoning": "Found in text.",
                "additional_text": "Citation here.",
            },
            "attribute_2345": {
                "output_data": False,
                "reasoning": "Not found in text.",
                "additional_text": "No citation.",
            },
        }
        mock_response = MagicMock()
        mock_response.choices[0].message.content = json.dumps(response_content)
        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 100
        mock_usage.completion_tokens = 42
        mock_usage.prompt_tokens_details.cached_tokens = 30
        mock_response.usage = mock_usage
        mock_completion.return_value = mock_response
        with patch(
            "deet.utils.tokenisation.litellm.completion_cost",
            return_value=0.0012,
        ):
            yield mock_completion


# config
def test_prompt_config_load_from_file(tmp_path: Path):
    """Test that PromptConfig loads the system prompt from a file."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Custom system prompt")
    config = PromptConfig(system_prompt=prompt_file)
    assert config.system_prompt == "Custom system prompt"


def test_prompt_config_missing_file(tmp_path: Path):
    """Test that PromptConfig raises ValueError for a missing prompt file."""
    with pytest.raises(ValueError, match="not found"):
        PromptConfig(system_prompt=tmp_path / "nonexistent.txt")


def test_model_validator_populates_max_context_tokens(mock_settings):
    """Test that model_validator sets max_context_tokens from model when None."""
    with patch(
        "deet.extractors.base_extractor.get_model_max_tokens",
        return_value=128000,
    ):
        config = DataExtractionConfig()
    assert config.max_context_tokens == 128000


def test_model_validator_respects_user_override(mock_settings):
    """Test that model_validator does not override explicit max_context_tokens."""
    with patch(
        "deet.extractors.base_extractor.get_model_max_tokens",
        return_value=128000,
    ):
        config = DataExtractionConfig(max_context_tokens=5000)
    assert config.max_context_tokens == 5000


# core class
def test_llm_extractor_logs_max_tokens_when_set(mock_settings):
    """Test that LLMDataExtractor logs max_tokens when config has it set."""
    log_buf = StringIO()
    handler_id = logger.add(log_buf, format="{message}")
    try:
        config = DataExtractionConfig(max_tokens=512)
        with patch("pathlib.Path.read_text", return_value="Default system prompt"):
            LLMDataExtractor(config=config, settings=mock_settings)
        assert "max_tokens=512" in log_buf.getvalue()
    finally:
        logger.remove(handler_id)


def test_llm_extractor_init_custom_prompt(
    default_config, tmp_path: Path, mock_settings
):
    """Test LLMDataExtractor initialization with a custom system prompt."""
    custom_prompt_file = tmp_path / "custom.txt"
    custom_prompt_file.write_text("This is a custom prompt.")

    # path for default config
    with patch("pathlib.Path.read_text", return_value="Default system prompt"):
        config = DataExtractionConfig()

    extractor = LLMDataExtractor(
        config=config,
        settings=mock_settings,
        custom_system_prompt_file=custom_prompt_file,
    )
    assert extractor.config.prompt_config.system_prompt == "This is a custom prompt."


def test_settings_resolved_at_construction_only_when_not_injected(
    default_config, mock_settings
):
    """get_settings() is called by __init__ when settings is None, never otherwise."""
    with (
        patch(
            "deet.extractors.llm_data_extractor.get_settings",
            return_value=mock_settings,
        ) as mock_get_settings,
        patch("pathlib.Path.read_text", return_value="Default system prompt"),
    ):
        LLMDataExtractor(config=default_config)
        mock_get_settings.assert_called_once()

        mock_get_settings.reset_mock()
        LLMDataExtractor(config=default_config, settings=mock_settings)
        mock_get_settings.assert_not_called()


def test_filter_attributes(llm_extractor, sample_eppi_attributes):
    """Test the _filter_attributes method."""
    filter_ids = [1234]
    filtered = llm_extractor._filter_attributes(
        sample_eppi_attributes, filter_ids=filter_ids
    )
    assert len(filtered) == 1
    assert filtered[0].attribute_id == 1234


def test_filter_attributes_no_selection(llm_extractor, sample_eppi_attributes):
    """Test _filter_attributes when no IDs are selected."""
    filtered = llm_extractor._filter_attributes(sample_eppi_attributes, filter_ids=None)
    assert len(filtered) == 2


@pytest.mark.parametrize(
    "filter_ids",
    [
        ["bad_id_1", "bad_id_2", 12345, 6789],
        ["bad_id_1", "bad_id_2"],
        [{"test_key": "test_value"}, [1, 2, 3]],
    ],
)
def test_extract_from_document_bad_filter_list(
    llm_extractor, sample_eppi_document, sample_eppi_attributes, filter_ids
):
    """
    Test extract_from_document raises ValueError if the filter list cannot
    entirely be cast to integers.
    """
    payload = "This is the full text of the document."
    with pytest.raises(ValueError, match="No attributes selected"):
        llm_extractor.extract_from_document(
            attributes=sample_eppi_attributes,
            payload=payload,
            filter_attribute_ids=filter_ids,
            context_type=ContextType.FULL_DOCUMENT,
        )


def test_prepare_context_full_document_context_in_config(
    llm_extractor, sample_eppi_document
):
    """Test _prepare_context with FULL_DOCUMENT type."""
    payload = "This is the full text."
    llm_extractor.config.default_context_type = ContextType.FULL_DOCUMENT
    context = llm_extractor._prepare_context(payload=payload)
    assert context == payload


def test_prepare_context_abstract_only(llm_extractor, sample_eppi_document):
    """Test _prepare_context with ABSTRACT_ONLY type."""
    llm_extractor.config.default_context_type = ContextType.ABSTRACT_ONLY
    sample_eppi_document.set_abstract_context()
    assert sample_eppi_document.context == sample_eppi_document.abstract


def test_enforce_context_limit_raises_when_buffer_leaves_no_room(llm_extractor):
    """Overhead that fits max_context_tokens but not the buffered budget raises."""
    context = "word " * 100
    overhead = "word " * 100
    llm_extractor.config.max_context_tokens = (
        count_tokens(llm_extractor.model, overhead) + 10
    )
    llm_extractor.config.truncate_on_overflow = True
    with pytest.raises(ValueError, match="leaves no room"):
        llm_extractor._enforce_context_limit(context, overhead, llm_extractor.model)
    truncated = llm_extractor._enforce_context_limit(
        context, overhead, llm_extractor.model, buffer=0
    )
    assert 0 < len(truncated) < len(context)


def test_generate_user_message_json(llm_extractor, sample_eppi_attributes):
    """Test the generation of the structured JSON user message."""
    context = "Sample context"
    json_str = llm_extractor._generate_user_message_json(
        context, sample_eppi_attributes
    )
    payload = json.loads(json_str)
    assert "context" in payload
    assert "attributes" in payload
    assert len(payload.keys()) == 2

    one_input_item = LLMInputSchema(**payload["attributes"][0])
    second_input_item = LLMInputSchema(**payload["attributes"][1])
    assert isinstance(one_input_item, LLMInputSchema)

    # we didn't tell it what to use as prompt, so use
    # whatever's in `attribute_label`
    assert one_input_item.prompt == "Attribute 1"
    assert one_input_item.prompt == sample_eppi_attributes[0].attribute_label

    # for att 2, we gave it a prompt
    assert second_input_item.prompt == "What is the question?"
    assert second_input_item.prompt != sample_eppi_attributes[1].attribute_label


def test_generate_user_message_json_lists_categorical_options(llm_extractor):
    """A categorical attribute lists its options, with descriptions where given."""
    attribute = Attribute(
        output_data_type=AttributeType.CATEGORICAL,
        attribute_id=1,
        attribute_label="Study design",
        options=[
            CategoricalOption(value="RCT", description="Randomised controlled trial"),
            CategoricalOption(value="Cohort"),
        ],
    )

    payload = json.loads(
        llm_extractor._generate_user_message_json("Sample context", [attribute])
    )

    assert payload["attributes"][0]["options"] == [
        {"value": "RCT", "description": "Randomised controlled trial"},
        {"value": "Cohort"},
    ]


def test_generate_user_message_json_omits_options_of_other_types(
    llm_extractor, sample_eppi_attributes
):
    """Attributes that aren't categorical carry no options key."""
    payload = json.loads(
        llm_extractor._generate_user_message_json(
            "Sample context", sample_eppi_attributes
        )
    )

    assert all("options" not in entry for entry in payload["attributes"])


@pytest.mark.parametrize("llm_provider", [*list(LLMProvider), "unsupported_provider"])
def test_call_llm(
    mock_litellm_completion, mock_settings, llm_provider, sample_eppi_attributes
):
    """Test the _call_llm method."""
    prompt = '{"key": "value"}'
    response_model = build_llm_response_model(sample_eppi_attributes)

    if llm_provider in [member.value for member in LLMProvider]:
        config = DataExtractionConfig(model="test-model", provider=llm_provider)

        llm_extractor = create_llm_extractor(config, mock_settings)
        call = llm_extractor._call_llm(prompt, response_model=response_model)
        response = call.response_content
        messages = call.messages
        output_tokens = call.output_tokens
        input_tokens = call.input_tokens

        mock_litellm_completion.assert_called_once()
        call_args = mock_litellm_completion.call_args
        assert call_args.kwargs["model"] == f"{llm_provider}/test-model"
        assert call_args.kwargs["response_format"]["type"] == "json_schema"
        assert (
            "llm_annotation_response"
            in call_args.kwargs["response_format"]["json_schema"]["name"]
        )
        assert response is not None
        assert isinstance(messages, list)
        assert len(messages) >= 1
        assert output_tokens == 42
        assert input_tokens == 100
        assert call.cached_input_tokens == 30
        assert call.total_cost_usd == pytest.approx(0.0012)
    else:
        with pytest.raises(ValidationError, match=r"provider"):
            DataExtractionConfig(model="test-model", provider=llm_provider)


def test_call_llm_forwards_ollama_num_ctx(
    mock_litellm_completion, mock_settings, sample_eppi_attributes
):
    """Ollama requests should pass num_ctx matching max_context_tokens."""
    mock_settings.llm_provider = LLMProvider.OLLAMA
    config = DataExtractionConfig(
        model="test-model",
        provider=LLMProvider.OLLAMA,
        max_context_tokens=16384,
    )
    llm_extractor = create_llm_extractor(config, mock_settings)
    response_model = build_llm_response_model(sample_eppi_attributes)

    llm_extractor._call_llm('{"key": "value"}', response_model=response_model)

    call_args = mock_litellm_completion.call_args
    assert call_args.kwargs["num_ctx"] == 16384


def test_call_llm_forwards_max_retries(
    mock_litellm_completion, mock_settings, sample_eppi_attributes
):
    """The configured retry count is passed to litellm as ``max_retries``."""
    config = DataExtractionConfig(model="test-model", max_retries=5)
    llm_extractor = create_llm_extractor(config, mock_settings)
    response_model = build_llm_response_model(sample_eppi_attributes)

    llm_extractor._call_llm('{"key": "value"}', response_model=response_model)

    kwargs = mock_litellm_completion.call_args.kwargs
    assert kwargs["max_retries"] == 5
    # ``num_retries`` would switch litellm to its own retry wrapper, which needs
    # ``tenacity`` (not installed) and replaces every error with a generic one,
    # so the registry in ``llm_errors`` could no longer recognise them.
    assert "num_retries" not in kwargs


def _unsupported_temperature_error() -> litellm.UnsupportedParamsError:
    """Build the error litellm raises for temperature != 1 on O-series models."""
    return litellm.UnsupportedParamsError(
        message=(
            "O-series models don't support temperature=0.1. "
            "Only temperature=1 is supported. To drop unsupported openai "
            "params from the call, set `litellm.drop_params = True`"
        ),
        llm_provider="openai",
        model="o4-mini",
    )


def test_call_llm_raises_unsupported_model_params_error(
    mock_litellm_completion, mock_settings, sample_eppi_attributes
):
    """A param rejected by the model is re-raised with an actionable message."""
    config = DataExtractionConfig(model="o4-mini", temperature=0.1)
    llm_extractor = create_llm_extractor(config, mock_settings)
    response_model = build_llm_response_model(sample_eppi_attributes)
    mock_litellm_completion.side_effect = _unsupported_temperature_error()

    with pytest.raises(UnsupportedModelParamsError) as exc_info:
        llm_extractor._call_llm('{"key": "value"}', response_model=response_model)

    message = str(exc_info.value)
    # litellm's message is shown in full ...
    assert str(exc_info.value.__cause__) in message
    # ... followed by deet's guidance on how to fix it.
    assert "o4-mini" in message
    assert "extraction config" in message
    assert isinstance(exc_info.value.__cause__, litellm.UnsupportedParamsError)


def test_parse_llm_response(
    llm_extractor, sample_eppi_attributes, sample_eppi_document
):
    """Test successful parsing of a valid keyed LLM response."""
    response_model = build_llm_response_model(sample_eppi_attributes)
    response_content = json.dumps(
        {
            "attribute_1234": {
                "output_data": True,
                "reasoning": "Found.",
                "additional_text": "Citation.",
            },
            "attribute_2345": {
                "output_data": False,
                "reasoning": "Not found.",
                "additional_text": "No citation.",
            },
        }
    )
    annotations = llm_extractor._parse_llm_response(
        response_content, response_model, sample_eppi_attributes
    )
    # The dynamic schema requires a response for every selected attribute.
    assert len(annotations) == 2
    by_id = {a.attribute.attribute_id: a for a in annotations}
    assert all(isinstance(a, GoldStandardAnnotation) for a in annotations)
    assert by_id[1234].output_data is True
    assert by_id[2345].output_data is False
    assert by_id[1234].annotation_type == AnnotationType.LLM


def test_parse_llm_response_missing_attribute_raises(
    llm_extractor,
    sample_eppi_attributes,
):
    """A response omitting a required attribute must fail validation."""
    response_model = build_llm_response_model(sample_eppi_attributes)
    # Only one of the two required attributes is present.
    incomplete_response = json.dumps(
        {
            "attribute_1234": {
                "output_data": True,
                "reasoning": "Found.",
                "additional_text": "Citation.",
            }
        }
    )
    with pytest.raises(ValidationError):
        llm_extractor._parse_llm_response(
            incomplete_response, response_model, sample_eppi_attributes
        )


def test_parse_llm_response_attribute_lookup_mismatch_raises(
    llm_extractor,
    sample_eppi_attributes,
):
    """A validated model field with no matching attribute must raise."""
    response_model = build_llm_response_model(sample_eppi_attributes)
    valid_response = json.dumps(
        {
            "attribute_1234": {
                "output_data": True,
                "reasoning": "Found.",
                "additional_text": "Citation.",
            },
            "attribute_2345": {
                "output_data": False,
                "reasoning": "Not found.",
                "additional_text": "No citation.",
            },
        }
    )
    mismatched_attributes = [sample_eppi_attributes[0]]
    with pytest.raises(ValueError, match="No attribute found for ID: 2345"):
        llm_extractor._parse_llm_response(
            valid_response, response_model, mismatched_attributes
        )


def test_parse_llm_response_validation_error(
    llm_extractor,
    sample_eppi_attributes,
):
    """Test that _parse_llm_response raises ValidationError for bad schema."""
    response_model = build_llm_response_model(sample_eppi_attributes)
    invalid_response = json.dumps(
        {
            "attribute_1234": {"output_data": True},
            "attribute_2345": {"output_data": False},
        }
    )  # Missing additional_text/reasoning fields
    with pytest.raises(ValidationError):
        llm_extractor._parse_llm_response(
            invalid_response, response_model, sample_eppi_attributes
        )


def test_parse_llm_response_json_decode_error(
    llm_extractor,
    sample_eppi_attributes,
):
    """Test that _parse_llm_response raises ValueError for invalid JSON."""
    response_model = build_llm_response_model(sample_eppi_attributes)
    invalid_json = "this is not json"
    with pytest.raises(ValueError, match="Invalid JSON"):
        llm_extractor._parse_llm_response(
            invalid_json, response_model, sample_eppi_attributes
        )


def test_extract_from_document(
    llm_extractor,
    sample_eppi_document,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """Test the end-to-end flow of extract_from_document."""
    payload = "This is the full text of the document."
    result = llm_extractor.extract_from_document(
        sample_eppi_attributes,
        payload=payload,
        context_type=ContextType.FULL_DOCUMENT,
    )
    assert isinstance(result, DocumentExtractionResult)
    # The dynamic schema requires a response for every selected attribute.
    assert len(result.annotations) == 2
    assert isinstance(result.messages, list)
    assert len(result.messages) >= 1
    assert result.output_tokens == 42
    assert result.input_tokens == 100
    assert result.cached_input_tokens == 30
    assert result.total_cost_usd == pytest.approx(0.0012)
    assert result.model is not None
    assert result.timestamp is not None
    assert {a.attribute.attribute_id for a in result.annotations} == {1234, 2345}
    mock_litellm_completion.assert_called_once()


def test_extract_from_document_no_attributes(
    llm_extractor, sample_eppi_document, sample_eppi_attributes
):
    """Test extract_from_document raises ValueError if no attributes are selected."""
    payload = "This is the full text of the document."
    with pytest.raises(ValueError, match="No attributes selected"):
        llm_extractor.extract_from_document(
            sample_eppi_attributes,
            filter_attribute_ids=[999999],
            payload=payload,
            context_type=ContextType.FULL_DOCUMENT,
        )


def test_extract_from_documents(
    llm_extractor,
    sample_eppi_document,
    sample_eppi_attributes,
    mock_litellm_completion,
    tmp_path,
):
    """Test extracting from multiple documents (document mode)."""
    sample_eppi_documents = [sample_eppi_document]
    llm_extractor.config.default_context_type = ContextType.ABSTRACT_ONLY
    output_file = tmp_path / "results.json"
    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=sample_eppi_documents,
        output_file=output_file,
    )
    assert isinstance(run_output, ExtractionRunOutput)
    assert len(run_output.annotated_documents) == 1
    assert mock_litellm_completion.call_count == 1

    saved = json.loads(output_file.read_text())
    assert "annotated_documents" in saved
    assert "metadata" in saved
    assert len(saved["annotated_documents"]) == 1

    meta = saved["metadata"]
    assert meta["total_input_tokens"] == 100
    assert meta["total_output_tokens"] == 42
    assert meta["total_cached_input_tokens"] == 30
    assert meta["total_cost_usd"] == pytest.approx(0.0012)
    doc_id_str = str(sample_eppi_document.safe_identity.document_id)
    assert meta["per_document"][doc_id_str]["input_tokens"] == 100
    assert meta["per_document"][doc_id_str]["output_tokens"] == 42
    assert meta["per_document"][doc_id_str]["cached_input_tokens"] == 30
    assert "cached_input_tokens" in meta["notes"]["per_document"]


def test_extract_from_documents_skips_document_missing_abstract(
    llm_extractor,
    mock_litellm_completion,
):
    """
    Test that a document with no abstract is skipped (not raised) under
    ABSTRACT_ONLY context, a warning is logged, and other documents still
    process normally.
    """
    # The dynamic schema requires a response for every selected attribute, so
    # both ids here must match the keys in mock_litellm_completion's response.
    attributes = [
        Attribute(
            attribute_id=1234,
            attribute_label="Attribute 1",
            output_data_type=AttributeType.BOOL,
        ),
        Attribute(
            attribute_id=2345,
            attribute_label="Attribute 2",
            output_data_type=AttributeType.BOOL,
        ),
    ]

    converter = CSVAnnotationConverter(base_output_dir=None)
    mapping = {"abstract": "abstract"}
    doc_with_abstract = Document(
        name="Has Abstract",
        document_id=1,
        citation=converter.build_destiny_reference(
            {"abstract": "The abstract."}, mapping
        ),
    )
    doc_without_abstract = Document(
        name="No Abstract",
        document_id=2,
        citation=converter.build_destiny_reference({}, mapping={}),
    )

    messages = []
    logger_id = logger.add(messages.append, level="WARNING")
    run_output = llm_extractor.extract_from_documents(
        attributes=attributes,
        documents=[doc_without_abstract, doc_with_abstract],
        context_type=ContextType.ABSTRACT_ONLY,
    )
    logger.remove(logger_id)

    assert len(run_output.annotated_documents) == 1
    assert run_output.annotated_documents[0].document.name == "Has Abstract"
    assert any("No abstract found" in str(m) for m in messages)


def test_extract_from_documents_continues_on_error(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """When one document fails, processing continues with the next one."""
    mock_litellm_completion.side_effect = [
        ValueError("LLM call failed"),
        mock_litellm_completion.return_value,
    ]
    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=_abstract_documents(2),
        context_type=ContextType.ABSTRACT_ONLY,
    )
    assert isinstance(run_output, ExtractionRunOutput)
    assert [d.document.name for d in run_output.annotated_documents] == ["Doc 2"]
    assert mock_litellm_completion.call_count == 2


def test_call_llm_leaves_unknown_errors_unchanged(
    llm_extractor, mock_litellm_completion, sample_eppi_attributes
):
    """An error that is not in the registry is re-raised as it is."""
    response_model = build_llm_response_model(sample_eppi_attributes)
    error = ValueError("LLM call failed")
    mock_litellm_completion.side_effect = error

    with pytest.raises(ValueError, match="LLM call failed") as exc_info:
        llm_extractor._call_llm('{"key": "value"}', response_model=response_model)

    assert exc_info.value is error


def test_extract_from_documents_warns_and_continues_on_skipped_document(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """A known per-document error skips that document with a warning."""
    documents = [
        EppiDocument.model_validate(
            {
                "document_id": document_id,
                "name": f"Doc {document_id}",
                "Abstract": "The document's abstract.",
            }
        )
        for document_id in (1, 2)
    ]
    content_filter_error = litellm.ContentPolicyViolationError(
        message="The response was filtered.",
        model="gpt-4o",
        llm_provider="azure",
    )
    mock_litellm_completion.side_effect = [
        content_filter_error,
        mock_litellm_completion.return_value,
    ]

    messages = []
    logger_id = logger.add(messages.append, level="WARNING")
    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=documents,
        context_type=ContextType.ABSTRACT_ONLY,
    )
    logger.remove(logger_id)

    assert [d.document.name for d in run_output.annotated_documents] == ["Doc 2"]
    skipped = [m for m in messages if "Skipping Doc 1" in str(m)]
    assert len(skipped) == 1
    assert skipped[0].record["level"].name == "WARNING"
    assert "content filter" in str(skipped[0])


def test_extract_from_documents_warns_and_skips_document_over_context_limit(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """A document over max_context_tokens is skipped with a warning, not an error."""
    long_document = EppiDocument.model_validate(
        {
            "document_id": 1,
            "name": "Long Doc",
            "Abstract": " ".join(["word"] * 2000),
        }
    )
    short_document = EppiDocument.model_validate(
        {"document_id": 2, "name": "Short Doc", "Abstract": "A short abstract."}
    )
    llm_extractor.config.max_context_tokens = 1000
    llm_extractor.config.truncate_on_overflow = False

    messages = []
    logger_id = logger.add(messages.append, level="WARNING")
    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=[long_document, short_document],
        context_type=ContextType.ABSTRACT_ONLY,
    )
    logger.remove(logger_id)

    assert [d.document.name for d in run_output.annotated_documents] == ["Short Doc"]
    assert mock_litellm_completion.call_count == 1
    skipped = [m for m in messages if "Skipping Long Doc" in str(m)]
    assert len(skipped) == 1
    assert skipped[0].record["level"].name == "WARNING"
    assert "exceeds max_context_tokens" in str(skipped[0])


@pytest.mark.parametrize("max_workers", [1, 4])
def test_extract_from_documents_aborts_on_unsupported_model_params(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
    max_workers,
):
    """
    Unsupported model params abort the whole run instead of being swallowed
    per document, both sequentially and on the thread pool.
    """
    documents = [
        EppiDocument.model_validate(
            {
                "document_id": document_id,
                "name": f"Doc {document_id}",
                "Abstract": "The document's abstract.",
            }
        )
        for document_id in (1, 2, 3)
    ]
    llm_extractor.config.max_workers = max_workers
    mock_litellm_completion.side_effect = _unsupported_temperature_error()

    with pytest.raises(UnsupportedModelParamsError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=documents,
            context_type=ContextType.ABSTRACT_ONLY,
        )

    if max_workers == 1:
        # Sequential runs must stop at the first failing document.
        assert mock_litellm_completion.call_count == 1


def test_extract_from_documents_cancels_queued_documents_on_unsupported_params(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """
    On the thread pool, documents still queued when the error surfaces are
    cancelled rather than processed before the run stops.
    """
    documents = [
        EppiDocument.model_validate(
            {
                "document_id": document_id,
                "name": f"Doc {document_id}",
                "Abstract": "The document's abstract.",
            }
        )
        for document_id in range(1, 21)
    ]
    llm_extractor.config.max_workers = 2

    def slow_unsupported_params_error(**_kwargs):
        # Keep each call busy briefly so most documents are still queued
        # when the first error reaches the main thread.
        time.sleep(0.05)
        raise _unsupported_temperature_error()

    mock_litellm_completion.side_effect = slow_unsupported_params_error

    with pytest.raises(UnsupportedModelParamsError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=documents,
            context_type=ContextType.ABSTRACT_ONLY,
        )

    assert mock_litellm_completion.call_count < len(documents) // 2


@pytest.mark.parametrize("max_workers", [1, 2])
def test_extract_from_documents_saves_finished_documents_when_run_stops(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
    tmp_path,
    max_workers,
):
    """A mid-run stop still writes the documents that finished before it."""
    documents = [
        EppiDocument.model_validate(
            {
                "document_id": document_id,
                "name": f"Doc {document_id}",
                "Abstract": "The document's abstract.",
            }
        )
        for document_id in (1, 2, 3)
    ]
    llm_extractor.config.max_workers = max_workers
    quota_error = litellm.RateLimitError(
        message="You exceeded your current quota, please check your plan.",
        model="gpt-4o",
        llm_provider="openai",
        body={"code": "insufficient_quota"},
    )
    finished = mock_litellm_completion.return_value
    calls = iter(range(len(documents)))
    lock = threading.Lock()

    def first_call_succeeds(**_kwargs):
        with lock:
            call = next(calls)
        if call == 0:
            return finished
        time.sleep(0.05)  # let the first document finish on the thread pool
        raise quota_error

    mock_litellm_completion.side_effect = first_call_succeeds
    output_file = tmp_path / "results.json"
    prompt_outfile = tmp_path / "prompts.json"

    with pytest.raises(LLMQuotaExceededError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=documents,
            context_type=ContextType.ABSTRACT_ONLY,
            output_file=output_file,
            prompt_outfile=prompt_outfile,
        )

    saved = json.loads(output_file.read_text())
    assert len(saved["annotated_documents"]) == 1
    assert len(json.loads(prompt_outfile.read_text())) == 1


def _abstract_documents(count: int) -> list[EppiDocument]:
    return [
        EppiDocument.model_validate(
            {
                "document_id": document_id,
                "name": f"Doc {document_id}",
                "Abstract": "The document's abstract.",
            }
        )
        for document_id in range(1, count + 1)
    ]


def _connection_error() -> litellm.APIConnectionError:
    return litellm.APIConnectionError(
        message="Cannot connect to host localhost:11434",
        model="llama3",
        llm_provider="ollama",
    )


@pytest.mark.parametrize("max_workers", [1, 2])
def test_extract_from_documents_stops_after_consecutive_unexpected_failures(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
    max_workers,
):
    """The same unknown error failing every document stops the run."""
    documents = _abstract_documents(3 * DEFAULT_MAX_CONSECUTIVE_FAILURES)
    llm_extractor.config.max_workers = max_workers
    mock_litellm_completion.side_effect = _connection_error()

    with pytest.raises(RepeatedDocumentFailuresError) as exc_info:
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=documents,
            context_type=ContextType.ABSTRACT_ONLY,
        )

    assert isinstance(exc_info.value.__cause__, litellm.APIConnectionError)
    assert "APIConnectionError" in str(exc_info.value)
    if max_workers == 1:
        assert mock_litellm_completion.call_count == DEFAULT_MAX_CONSECUTIVE_FAILURES
    else:
        assert mock_litellm_completion.call_count < len(documents)


def test_extract_from_documents_success_resets_consecutive_failures(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """Failures separated by a success do not stop the run."""
    error = _connection_error()
    below_limit = [error] * (DEFAULT_MAX_CONSECUTIVE_FAILURES - 1)
    mock_litellm_completion.side_effect = [
        *below_limit,
        mock_litellm_completion.return_value,
        *below_limit,
    ]
    documents = _abstract_documents(2 * len(below_limit) + 1)

    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=documents,
        context_type=ContextType.ABSTRACT_ONLY,
    )

    assert len(run_output.annotated_documents) == 1


def test_extract_from_documents_known_skips_do_not_reset_consecutive_failures(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """A known skip between unexpected failures does not hide a setup problem."""
    error = _connection_error()
    content_filter_error = litellm.ContentPolicyViolationError(
        message="The response was filtered.", model="gpt-4o", llm_provider="azure"
    )
    mock_litellm_completion.side_effect = [
        error,
        error,
        content_filter_error,
        *[error] * (DEFAULT_MAX_CONSECUTIVE_FAILURES - 2),
    ]

    with pytest.raises(RepeatedDocumentFailuresError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=_abstract_documents(DEFAULT_MAX_CONSECUTIVE_FAILURES + 2),
            context_type=ContextType.ABSTRACT_ONLY,
        )

    assert mock_litellm_completion.call_count == DEFAULT_MAX_CONSECUTIVE_FAILURES + 1


def test_extract_from_documents_mixed_errors_try_every_document_then_fail(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """
    Alternating error types don't trigger the consecutive-failure stop.

    Checks two things: every document is still tried, and the final check then
    fails the run because none succeeded.
    """
    documents = _abstract_documents(2 * DEFAULT_MAX_CONSECUTIVE_FAILURES)
    mock_litellm_completion.side_effect = [
        _connection_error() if i % 2 else KeyError("annotations")
        for i in range(len(documents))
    ]

    with pytest.raises(NoDocumentsExtractedError) as exc_info:
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=documents,
            context_type=ContextType.ABSTRACT_ONLY,
        )

    assert mock_litellm_completion.call_count == len(documents)
    assert "10 x KeyError" in str(exc_info.value)
    assert "10 x APIConnectionError" in str(exc_info.value)


def test_extract_from_documents_fails_when_every_document_is_skipped(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
    tmp_path,
):
    """Known skips on every document fail the run, with the reasons saved."""
    long_documents = [
        EppiDocument.model_validate(
            {
                "document_id": document_id,
                "name": f"Long Doc {document_id}",
                "Abstract": " ".join(["word"] * 2000),
            }
        )
        for document_id in (1, 2)
    ]
    llm_extractor.config.max_context_tokens = 1000
    llm_extractor.config.truncate_on_overflow = False
    output_file = tmp_path / "llm_annotations.json"

    with pytest.raises(NoDocumentsExtractedError) as exc_info:
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=long_documents,
            context_type=ContextType.ABSTRACT_ONLY,
            output_file=output_file,
        )

    assert isinstance(exc_info.value, RunAbortingError)
    assert "2 x ContextTooLongError" in str(exc_info.value)
    assert mock_litellm_completion.call_count == 0
    metadata = ExtractionRunOutput.model_validate_json(output_file.read_text()).metadata
    assert set(metadata.failed_documents) == {"1", "2"}
    assert metadata.stopped_by is not None
    assert metadata.stopped_by.error_type == "NoDocumentsExtractedError"


def test_extract_from_documents_empty_input_is_not_an_error(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """No documents in gives an empty output, not a NoDocumentsExtractedError."""
    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=[],
        context_type=ContextType.ABSTRACT_ONLY,
    )

    assert run_output.annotated_documents == []
    assert run_output.metadata.failed_documents == {}
    assert run_output.metadata.stopped_by is None
    assert mock_litellm_completion.call_count == 0


def test_extract_from_documents_logs_unexpected_error_type(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """The error type is logged, so errors with terse messages stay readable."""
    mock_litellm_completion.side_effect = [
        KeyError("annotations"),
        mock_litellm_completion.return_value,
    ]

    messages = []
    logger_id = logger.add(messages.append, level="ERROR")
    llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=_abstract_documents(2),
        context_type=ContextType.ABSTRACT_ONLY,
    )
    logger.remove(logger_id)

    assert any(
        "Failed to process Doc 1: KeyError: 'annotations'" in str(m) for m in messages
    )


def test_extract_from_documents_consecutive_failure_limit_is_configurable(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """``max_consecutive_failures`` sets how many failures in a row stop the run."""
    llm_extractor.config.max_consecutive_failures = 2
    mock_litellm_completion.side_effect = _connection_error()

    with pytest.raises(RepeatedDocumentFailuresError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=_abstract_documents(5),
            context_type=ContextType.ABSTRACT_ONLY,
        )

    assert mock_litellm_completion.call_count == 2


@pytest.mark.parametrize("max_workers", [1, 2])
def test_extract_from_documents_stops_when_every_document_fails(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
    max_workers,
):
    """With fewer documents than the limit, all failing the same way still stops."""
    llm_extractor.config.max_workers = max_workers
    mock_litellm_completion.side_effect = _connection_error()
    documents = _abstract_documents(DEFAULT_MAX_CONSECUTIVE_FAILURES - 7)

    with pytest.raises(RepeatedDocumentFailuresError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=documents,
            context_type=ContextType.ABSTRACT_ONLY,
        )


def test_extract_from_documents_records_failed_documents_in_metadata(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
):
    """Skipped and failed documents are listed in the run metadata."""
    content_filter_error = litellm.ContentPolicyViolationError(
        message="The response was filtered.", model="gpt-4o", llm_provider="azure"
    )
    mock_litellm_completion.side_effect = [
        content_filter_error,
        KeyError("annotations"),
        mock_litellm_completion.return_value,
    ]

    run_output = llm_extractor.extract_from_documents(
        attributes=sample_eppi_attributes,
        documents=_abstract_documents(3),
        context_type=ContextType.ABSTRACT_ONLY,
    )

    failed = run_output.metadata.failed_documents
    assert set(failed) == {"1", "2"}
    assert failed["1"].error_type == "LLMContentFilterError"
    assert failed["2"].error_type == "KeyError"
    assert "annotations" in failed["2"].message
    assert set(run_output.metadata.per_document) == {"3"}
    assert run_output.metadata.stopped_by is None


def test_extract_from_documents_saves_stopping_error_in_metadata(
    llm_extractor,
    sample_eppi_attributes,
    mock_litellm_completion,
    tmp_path,
):
    """The error that stopped the run is saved with the finished documents."""
    llm_extractor.config.max_consecutive_failures = 2
    mock_litellm_completion.side_effect = [
        mock_litellm_completion.return_value,
        _connection_error(),
        _connection_error(),
    ]
    output_file = tmp_path / "llm_annotations.json"

    with pytest.raises(RepeatedDocumentFailuresError):
        llm_extractor.extract_from_documents(
            attributes=sample_eppi_attributes,
            documents=_abstract_documents(4),
            context_type=ContextType.ABSTRACT_ONLY,
            output_file=output_file,
        )

    metadata = ExtractionRunOutput.model_validate_json(output_file.read_text()).metadata
    assert metadata.stopped_by is not None
    assert metadata.stopped_by.error_type == "RepeatedDocumentFailuresError"
    assert set(metadata.failed_documents) == {"2"}


def make_decision_response(
    answers: list, input_tokens: int = 90, output_tokens: int = 0
) -> OpenAIDecisionResponse:
    """Build a litellm decisions response to serve from mocks."""
    return OpenAIDecisionResponse(
        model="s1-dep",
        answers=tuple(answers),
        usage=OpenAIDecisionUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


def make_completion_response(content: dict) -> MagicMock:
    """Build a litellm completion response to serve from mocks."""
    response = MagicMock()
    response.choices[0].message.content = json.dumps(content)
    response.usage.prompt_tokens = 80
    response.usage.completion_tokens = 20
    return response


def create_decision_extractor(
    mock_settings: MagicMock,
    decision_api_type: DecisionApiType = DecisionApiType.OPENAI,
    decision_threshold: float = 0.5,
    decision_template: str | None = None,
) -> LLMDataExtractor:
    """Build an Azure-provider extractor with decision routing configured."""
    with patch("pathlib.Path.read_text", return_value="Default system prompt"):
        config = DataExtractionConfig(
            model="test-model",
            provider=LLMProvider.AZURE,
            decision_model="s1-dep",
            decision_api_type=decision_api_type,
            decision_threshold=decision_threshold,
        )
        extractor = LLMDataExtractor(config=config, settings=mock_settings)
    if decision_template is not None:
        extractor.config.prompt_config.decision_question_template = decision_template
    return extractor


@pytest.fixture
def mock_litellm_decisions():
    """Fixture to mock the litellm.decisions call for both sample bool attrs."""
    with patch("litellm.decisions") as mock_decisions:
        mock_decisions.return_value = make_decision_response(
            [
                OpenAIPredicateAnswer(name="attribute_1234", probability=0.93),
                OpenAIPredicateAnswer(name="attribute_2345", probability=0.12),
            ]
        )
        yield mock_decisions


@pytest.fixture
def sample_bool_attrs(make_attr) -> list[Attribute]:
    """Two bool attributes matching the names the canned mocks answer."""
    return [make_attr(1234), make_attr(2345, "What is the question?")]


@pytest.fixture
def categorical_attr() -> Attribute:
    """Return a categorical attribute with two options, one of them described."""
    return Attribute(
        attribute_id=5678,
        attribute_label="Study region",
        prompt="In which region was the study carried out?",
        output_data_type=AttributeType.CATEGORICAL,
        options=[
            CategoricalOption(value="Asia", description="Includes China"),
            CategoricalOption(value="Europe"),
        ],
    )


def region_choice(choice: str) -> OpenAIChoiceAnswer:
    """Answer the categorical attribute with ``choice``; Asia has probability 0.8."""
    return OpenAIChoiceAnswer(
        name="attribute_5678",
        choice=choice,
        probabilities=(
            OpenAIChoiceProbability(value="Asia", probability=0.8),
            OpenAIChoiceProbability(value="Europe", probability=0.2),
        ),
        confidence=0.8,
    )


class TestDecisionRouteConstruction:
    """__init__ turns decision config into the model prefix and api_base."""

    def test_openai_route_builds_prefix_and_base(self, mock_settings):
        """openai mode prefixes the deployment and mounts the /openai route."""
        extractor = create_decision_extractor(mock_settings)
        assert extractor.decision_model == "openai/s1-dep"
        assert extractor.decision_api_base == "test-base/openai"

    def test_system_one_route_builds_prefix_and_base(self, mock_settings):
        """system_one mode uses azure_ai at the bare api_base."""
        extractor = create_decision_extractor(
            mock_settings, decision_api_type=DecisionApiType.SYSTEM_ONE
        )
        assert extractor.decision_model == "azure_ai/s1-dep"
        assert extractor.decision_api_base == "test-base"

    def test_decision_model_requires_azure_provider(self, mock_settings):
        """Configuring a decision model on a non-Azure provider is refused."""
        with pytest.raises(
            ValueError, match="decision_model requires the azure or azure_ai provider"
        ):
            create_llm_extractor(
                DataExtractionConfig(
                    model="test-model",
                    provider=LLMProvider.OLLAMA,
                    decision_model="s1-dep",
                ),
                mock_settings,
            )


class TestAnnotateRouting:
    """_annotate splits attributes by type across the two endpoints."""

    def test_without_decision_model_uses_completion_only(
        self,
        llm_extractor,
        mock_litellm_decisions,
        mock_litellm_completion,
        sample_bool_attrs,
    ):
        """With decision_model unset, every attribute goes to completions."""
        calls = llm_extractor._annotate(
            context="doc text", attributes=sample_bool_attrs
        )
        assert len(calls) == 1
        mock_litellm_decisions.assert_not_called()
        mock_litellm_completion.assert_called_once()

    def test_all_bool_calls_decision_only(
        self, mock_settings, mock_litellm_decisions, sample_bool_attrs
    ):
        """All-boolean attribute sets never hit the completion endpoint."""
        with patch("litellm.completion") as mock_completion:
            extractor = create_decision_extractor(mock_settings)
            calls = extractor._annotate(
                context="doc text", attributes=sample_bool_attrs
            )
        mock_completion.assert_not_called()
        mock_litellm_decisions.assert_called_once()
        kwargs = mock_litellm_decisions.call_args.kwargs
        assert kwargs["model"] == "openai/s1-dep"
        assert kwargs["api_key"] == "test-key"
        assert kwargs["api_base"] == "test-base/openai"
        assert kwargs["input"] == "doc text"
        assert [q["name"] for q in kwargs["questions"]] == [
            "attribute_1234",
            "attribute_2345",
        ]
        result = DocumentExtractionResult.combine(calls)
        assert {a.attribute.attribute_id for a in result.annotations} == {1234, 2345}

    def test_categorical_goes_to_decision_model(
        self, mock_settings, mock_litellm_decisions, sample_bool_attrs, categorical_attr
    ):
        """Categorical attributes are asked in the same decisions call as booleans."""
        with patch("litellm.completion") as mock_completion:
            extractor = create_decision_extractor(mock_settings)
            extractor._annotate(
                context="doc text", attributes=[*sample_bool_attrs, categorical_attr]
            )
        mock_completion.assert_not_called()
        mock_litellm_decisions.assert_called_once()
        questions = mock_litellm_decisions.call_args.kwargs["questions"]
        assert [(q["type"], q["name"]) for q in questions] == [
            ("predicate", "attribute_1234"),
            ("predicate", "attribute_2345"),
            ("choice", "attribute_5678"),
        ]

    def test_none_bool_calls_completion_only(
        self, mock_settings, mock_litellm_decisions, make_attr
    ):
        """Non-boolean attribute sets never hit the decision endpoint."""
        string_attr = make_attr(
            3456, "Summarise the method.", output_data_type=AttributeType.STRING
        )
        completion_payload = {
            "attribute_3456": {
                "output_data": "A stated method.",
                "reasoning": "r",
                "additional_text": "",
            }
        }
        with patch(
            "litellm.completion",
            return_value=make_completion_response(completion_payload),
        ) as mock_completion:
            extractor = create_decision_extractor(mock_settings)
            calls = extractor._annotate(context="doc text", attributes=[string_attr])
        mock_litellm_decisions.assert_not_called()
        mock_completion.assert_called_once()
        assert len(calls) == 1
        assert calls[0].model == "azure/test-model"

    def test_mixed_calls_both_endpoints_and_merges(
        self,
        mock_settings,
        mock_litellm_decisions,
        sample_bool_attrs,
        make_attr,
    ):
        """Mixed sets split across endpoints and merge into one combined result."""
        string_attr = make_attr(
            3456, "Summarise the method.", output_data_type=AttributeType.STRING
        )
        completion_payload = {
            "attribute_3456": {
                "output_data": "A stated method.",
                "reasoning": "cited",
                "additional_text": "",
            }
        }
        with patch(
            "litellm.completion",
            return_value=make_completion_response(completion_payload),
        ) as mock_completion:
            extractor = create_decision_extractor(mock_settings)
            calls = extractor._annotate(
                context="doc text",
                attributes=[*sample_bool_attrs, string_attr],
            )
        mock_litellm_decisions.assert_called_once()
        mock_completion.assert_called_once()
        names = [
            q["name"] for q in mock_litellm_decisions.call_args.kwargs["questions"]
        ]
        assert names == ["attribute_1234", "attribute_2345"]
        result = DocumentExtractionResult.combine(calls)
        assert {a.attribute.attribute_id for a in result.annotations} == {
            1234,
            2345,
            3456,
        }
        assert result.model == "openai/s1-dep + azure/test-model"


class TestCallDecision:
    """The decision call sends the questions and assembles the extraction result."""

    def test_categorical_is_asked_as_a_choice(
        self, mock_settings, mock_litellm_decisions, categorical_attr
    ):
        """A categorical attribute becomes a choice question over its options."""
        mock_litellm_decisions.return_value = make_decision_response(
            [region_choice("Asia")]
        )
        extractor = create_decision_extractor(mock_settings)
        extractor._annotate(context="doc text", attributes=[categorical_attr])

        assert mock_litellm_decisions.call_args.kwargs["questions"] == [
            {
                "type": "choice",
                "name": "attribute_5678",
                "instructions": "In which region was the study carried out?",
                "choices": [
                    {"value": "Asia", "description": "Includes China"},
                    {"value": "Europe"},
                ],
            }
        ]

    def test_assembles_result(
        self, mock_settings, mock_litellm_decisions, sample_bool_attrs
    ):
        """The result carries annotations, messages, tokens and model."""
        extractor = create_decision_extractor(mock_settings)
        [result] = extractor._annotate(context="doc text", attributes=sample_bool_attrs)
        assert [a.raw_data for a in result.annotations] == [True, False]
        assert result.input_tokens == 90
        assert result.output_tokens == 0
        assert result.model == "openai/s1-dep"
        assert result.messages[0]["role"] == "system"
        assert "decisions_questions" in result.messages[0]["content"]
        assert result.messages[1] == {"role": "user", "content": "doc text"}

    def test_raises_on_unexpected_response_type(
        self, mock_settings, mock_litellm_decisions, sample_bool_attrs
    ):
        """A response in the System One DecisionsResponse shape is refused."""
        mock_litellm_decisions.return_value = DecisionsResponse(answers={})
        extractor = create_decision_extractor(mock_settings)
        with pytest.raises(TypeError, match="unexpected response type"):
            extractor._annotate(context="doc text", attributes=sample_bool_attrs)

    def test_error_guidance_names_decision_model(
        self, mock_settings, mock_litellm_decisions, sample_bool_attrs
    ):
        """Guidance names the decision deployment the call was sent to."""
        mock_litellm_decisions.side_effect = litellm.NotFoundError(
            message="provider said no", model="openai/s1-dep", llm_provider="openai"
        )
        extractor = create_decision_extractor(mock_settings)

        with pytest.raises(LLMModelNotFoundError, match="'openai/s1-dep'"):
            extractor._annotate(context="doc text", attributes=sample_bool_attrs)


def completion_context_sent(completion, _decisions) -> str:
    """Document text inside the prompt JSON sent to litellm.completion."""
    prompt = completion.call_args.kwargs["messages"][1]["content"]
    return json.loads(prompt)["context"]


def decision_context_sent(_completion, decisions) -> str:
    """Document text sent to litellm.decisions as input."""
    return decisions.call_args.kwargs["input"]


def create_completion_extractor(mock_settings: MagicMock) -> LLMDataExtractor:
    """Build an Azure-provider extractor without decision routing."""
    return create_llm_extractor(
        DataExtractionConfig(model="test-model", provider=LLMProvider.AZURE),
        mock_settings,
    )


ROUTES = [
    pytest.param(
        create_completion_extractor,
        LLMDataExtractor._call_completion,
        completion_context_sent,
        id="completion",
    ),
    pytest.param(
        create_decision_extractor,
        LLMDataExtractor._annotate,
        decision_context_sent,
        id="decision",
    ),
]


@pytest.mark.parametrize(("create_extractor", "call", "context_sent"), ROUTES)
class TestContextLimit:
    """Both routes enforce max_context_tokens before calling litellm."""

    def test_raises_when_context_exceeds_max(
        self,
        mock_settings,
        mock_litellm_completion,
        mock_litellm_decisions,
        sample_bool_attrs,
        create_extractor,
        call,
        context_sent,
    ):
        """Over-budget input with truncation off raises before the API call."""
        extractor = create_extractor(mock_settings)
        extractor.config.max_context_tokens = 1000
        extractor.config.truncate_on_overflow = False
        with pytest.raises(ContextTooLongError, match="exceeds max_context_tokens"):
            call(extractor, context="word " * 2000, attributes=sample_bool_attrs)
        mock_litellm_completion.assert_not_called()
        mock_litellm_decisions.assert_not_called()

    def test_truncates_when_truncate_on_overflow_enabled(
        self,
        mock_settings,
        mock_litellm_completion,
        mock_litellm_decisions,
        sample_bool_attrs,
        create_extractor,
        call,
        context_sent,
    ):
        """With truncate_on_overflow, a shortened context is sent."""
        extractor = create_extractor(mock_settings)
        extractor.config.max_context_tokens = 1000
        extractor.config.truncate_on_overflow = True
        long_context = "word " * 2000
        call(extractor, context=long_context, attributes=sample_bool_attrs)
        sent = context_sent(mock_litellm_completion, mock_litellm_decisions)
        assert 0 < len(sent) < len(long_context)

    def test_raises_when_overhead_leaves_no_room(
        self,
        mock_settings,
        mock_litellm_completion,
        mock_litellm_decisions,
        sample_bool_attrs,
        create_extractor,
        call,
        context_sent,
    ):
        """Overhead that leaves no room for the document raises before the call."""
        extractor = create_extractor(mock_settings)
        extractor.config.max_context_tokens = 5
        extractor.config.truncate_on_overflow = True
        with pytest.raises(ValueError, match="leaves no room"):
            call(extractor, context="doc text", attributes=sample_bool_attrs)
        mock_litellm_completion.assert_not_called()
        mock_litellm_decisions.assert_not_called()


class TestParseDecisionResponse:
    """Decision answers become annotations."""

    @staticmethod
    def parse(
        extractor: LLMDataExtractor, answers: list, attributes: list[Attribute]
    ) -> tuple[list[GoldStandardAnnotation], list[str]]:
        """Ask the decision model about attributes, capturing warnings."""
        messages: list[str] = []
        logger_id = logger.add(messages.append, level="WARNING")
        try:
            with patch(
                "litellm.decisions", return_value=make_decision_response(answers)
            ):
                calls = extractor._annotate(context="doc text", attributes=attributes)
        finally:
            logger.remove(logger_id)
        return DocumentExtractionResult.combine(calls).annotations, messages

    def test_thresholds_probability_into_raw_data(
        self, mock_settings, sample_bool_attrs
    ):
        """raw_data holds the thresholded bool, reasoning the raw probability."""
        extractor = create_decision_extractor(mock_settings)
        annotations, messages = self.parse(
            extractor,
            [
                OpenAIPredicateAnswer(name="attribute_1234", probability=0.93),
                OpenAIPredicateAnswer(name="attribute_2345", probability=0.12),
            ],
            sample_bool_attrs,
        )
        assert [a.raw_data for a in annotations] == [True, False]
        assert [a.reasoning for a in annotations] == ["0.9300", "0.1200"]
        assert [a.annotation_type for a in annotations] == [
            AnnotationType.LLM,
            AnnotationType.LLM,
        ]
        assert messages == []

    def test_threshold_is_inclusive_and_configurable(
        self, mock_settings, sample_bool_attrs
    ):
        """probability >= decision_threshold yields True, at or above the set value."""
        extractor = create_decision_extractor(mock_settings, decision_threshold=0.3)
        annotations, _ = self.parse(
            extractor,
            [
                OpenAIPredicateAnswer(name="attribute_1234", probability=0.3),
                OpenAIPredicateAnswer(name="attribute_2345", probability=0.3),
            ],
            sample_bool_attrs,
        )
        assert [a.raw_data for a in annotations] == [True, True]

    def test_refusal_skips_attribute(self, mock_settings, sample_bool_attrs):
        """A non-predicate (refusal) answer produces no annotation for that attr."""
        extractor = create_decision_extractor(mock_settings)
        annotations, messages = self.parse(
            extractor,
            [
                OpenAIPredicateAnswer(name="attribute_1234", probability=0.8),
                OpenAIRefusalAnswer(name="attribute_2345"),
            ],
            sample_bool_attrs,
        )
        assert [a.attribute.attribute_id for a in annotations] == [1234]
        assert len(messages) == 1
        assert "no answer for 1 of 2" in str(messages[0])

    def test_unexpected_answer_names_warn(self, mock_settings, sample_bool_attrs):
        """Answers under names that match no attribute are reported."""
        extractor = create_decision_extractor(mock_settings)
        annotations, messages = self.parse(
            extractor,
            [
                OpenAIPredicateAnswer(name="attribute_1234", probability=0.8),
                OpenAIPredicateAnswer(name="renamed_2345", probability=0.8),
            ],
            sample_bool_attrs,
        )
        assert [a.attribute.attribute_id for a in annotations] == [1234]
        assert any("['attribute_2345']" in str(m) for m in messages)
        assert any("['renamed_2345']" in str(m) for m in messages)

    def test_choice_becomes_raw_data(self, mock_settings, categorical_attr):
        """raw_data holds the chosen option, reasoning that option's probability."""
        extractor = create_decision_extractor(mock_settings)
        annotations, messages = self.parse(
            extractor, [region_choice("Asia")], [categorical_attr]
        )
        assert [a.raw_data for a in annotations] == ["Asia"]
        assert [a.reasoning for a in annotations] == ["0.8000"]
        assert messages == []

    def test_choice_outside_the_options_skips_attribute(
        self, mock_settings, categorical_attr
    ):
        """A choice that is not one of the options produces no annotation."""
        extractor = create_decision_extractor(mock_settings)
        annotations, messages = self.parse(
            extractor, [region_choice("Africa")], [categorical_attr]
        )
        assert annotations == []
        assert any("'Africa'" in str(m) for m in messages)

    def test_answer_of_the_wrong_type_skips_attribute(
        self, mock_settings, categorical_attr
    ):
        """A predicate answer to a categorical attribute produces no annotation."""
        extractor = create_decision_extractor(mock_settings)
        annotations, messages = self.parse(
            extractor,
            [OpenAIPredicateAnswer(name="attribute_5678", probability=0.9)],
            [categorical_attr],
        )
        assert annotations == []
        assert any("with a predicate answer" in str(m) for m in messages)


class TestDecisionInstructions:
    """_decision_instructions frames attribute prompts as predicate questions."""

    def test_pass_through_question_prompts(self, mock_settings, make_attr):
        """Prompts already ending in '?' are sent unchanged."""
        extractor = create_decision_extractor(mock_settings)
        attribute = make_attr(2345, "What is the question?")
        assert extractor._decision_instructions(attribute) == "What is the question?"

    def test_apply_default_template(self, mock_settings, make_attr):
        """Non-question prompts are framed by the default template."""
        attribute = make_attr(4567, "Heat waves as an adaptation measure")
        extractor = create_decision_extractor(mock_settings)
        assert extractor._decision_instructions(attribute) == (
            "Does this document concern Attribute 4567?"
            " Heat waves as an adaptation measure"
        )

    def test_raw_template_passes_prompt_through(self, mock_settings, make_attr):
        """A '$prompt' template sends the attribute prompt as-is."""
        attribute = make_attr(4567, "Heat waves as an adaptation measure")
        extractor = create_decision_extractor(
            mock_settings, decision_template="$prompt"
        )
        assert (
            extractor._decision_instructions(attribute)
            == "Heat waves as an adaptation measure"
        )


class TestDecisionQuestionTemplateValidation:
    """PromptConfig rejects templates that would fail at substitution time."""

    @pytest.mark.parametrize(
        "template",
        ["$prompt", "Is $label relevant? $prompt", "Costs $$5? $prompt"],
    )
    def test_accepts_valid_templates(self, template):
        """Templates using only $label, $prompt and escaped '$$' are accepted."""
        config = PromptConfig(system_prompt="sys", decision_question_template=template)
        assert config.decision_question_template == template

    @pytest.mark.parametrize(
        "template",
        ["Does it concern $topic?", "Costs $5? $prompt", "Trailing $"],
    )
    def test_rejects_invalid_templates(self, template):
        """Unknown placeholders and stray '$' fail at config load."""
        with pytest.raises(ValidationError, match="decision_question_template"):
            PromptConfig(system_prompt="sys", decision_question_template=template)
