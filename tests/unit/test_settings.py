"""Tests for provider credential lookup in DataExtractionSettings."""

import pytest

from deet.settings import DataExtractionSettings, LLMProvider

ALL_REQUIRED = {
    "azure_api_key": "key",
    "azure_api_base": "https://azure.invalid",
    "azure_ai_api_key": "key",
    "azure_ai_api_base": "https://foundry.invalid",
    "openai_api_key": "key",
    "huggingface_api_key": "key",
}


def _settings(**values: str | None) -> DataExtractionSettings:
    """Build settings from the given credentials, with every other credential unset."""
    unset = {
        name: None
        for name in DataExtractionSettings.model_fields
        if name.endswith(("_api_key", "_api_base"))
    }
    return DataExtractionSettings(_env_file=None, **{**unset, **values})


@pytest.mark.parametrize(
    ("provider", "values", "expected"),
    [
        (
            LLMProvider.AZURE,
            {"azure_api_key": "key", "azure_api_base": "https://azure.invalid"},
            ("key", "https://azure.invalid"),
        ),
        (
            LLMProvider.AZURE_AI,
            {"azure_ai_api_key": "key", "azure_ai_api_base": "https://foundry.invalid"},
            ("key", "https://foundry.invalid"),
        ),
        (
            LLMProvider.OPENAI,
            {"openai_api_key": "key", "openai_api_base": "http://localhost:8000/v1"},
            ("key", "http://localhost:8000/v1"),
        ),
        (LLMProvider.HUGGINGFACE, {"huggingface_api_key": "key"}, ("key", None)),
        (LLMProvider.OLLAMA, {}, (None, None)),
    ],
)
def test_credentials_for_returns_provider_values(provider, values, expected):
    """Each provider gets its own key and base, with unset optional values as None."""
    assert _settings(**values).credentials_for(provider) == expected


@pytest.mark.parametrize(
    ("provider", "missing"),
    [
        (LLMProvider.AZURE, "azure_api_key"),
        (LLMProvider.AZURE, "azure_api_base"),
        (LLMProvider.AZURE_AI, "azure_ai_api_key"),
        (LLMProvider.AZURE_AI, "azure_ai_api_base"),
        (LLMProvider.OPENAI, "openai_api_key"),
        (LLMProvider.HUGGINGFACE, "huggingface_api_key"),
    ],
)
def test_credentials_for_raises_when_required_value_unset(provider, missing):
    """An unset required value raises an error naming its environment variable."""
    settings = _settings(**{**ALL_REQUIRED, missing: None})
    with pytest.raises(ValueError, match=missing.upper()):
        settings.credentials_for(provider)
