"""Tests for provider credential lookup in DataExtractionSettings."""

from typing import Any

import pytest

from deet.settings import DataExtractionSettings, LLMProvider

ALL_REQUIRED = {
    "azure_api_key": "key",
    "azure_api_base": "https://azure.invalid",
    "openai_api_key": "key",
    "huggingface_api_key": "key",
    "anthropic_api_key": "key",
}


def _settings(**values: str | None) -> DataExtractionSettings:
    """Build settings from the given credentials, with every other credential unset."""
    unset = {
        name: None
        for name in DataExtractionSettings.model_fields
        if name.endswith(("_api_key", "_api_base"))
    }
    fields: dict[str, Any] = {**unset, **values}
    return DataExtractionSettings(_env_file=None, **fields)  # type: ignore[call-arg]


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
        (
            LLMProvider.ANTHROPIC,
            {"anthropic_api_key": "key"},
            ("key", "https://api.anthropic.com"),
        ),
        (LLMProvider.OLLAMA, {}, (None, None)),
    ],
)
def test_credentials_for_returns_provider_values(provider, values, expected):
    """Each provider gets its own key and base, with unset optional values as None."""
    assert _settings(**values).credentials_for(provider) == expected


def test_azure_ai_falls_back_to_azure_credentials():
    """azure_ai uses the azure key and base when its own are unset."""
    settings = _settings(azure_api_key="key", azure_api_base="https://azure.invalid")
    assert settings.credentials_for(LLMProvider.AZURE_AI) == (
        "key",
        "https://azure.invalid",
    )


@pytest.mark.parametrize(
    ("provider", "missing", "variable"),
    [
        (LLMProvider.AZURE, "azure_api_key", "AZURE_API_KEY"),
        (LLMProvider.AZURE, "azure_api_base", "AZURE_API_BASE"),
        (LLMProvider.AZURE_AI, "azure_api_key", "AZURE_AI_API_KEY"),
        (LLMProvider.AZURE_AI, "azure_api_base", "AZURE_AI_API_BASE"),
        (LLMProvider.OPENAI, "openai_api_key", "OPENAI_API_KEY"),
        (LLMProvider.HUGGINGFACE, "huggingface_api_key", "HUGGINGFACE_API_KEY"),
        (LLMProvider.ANTHROPIC, "anthropic_api_key", "ANTHROPIC_API_KEY"),
    ],
)
def test_credentials_for_raises_when_required_value_unset(provider, missing, variable):
    """An unset required value raises an error naming its environment variable."""
    settings = _settings(**{**ALL_REQUIRED, missing: None})
    with pytest.raises(ValueError, match=variable):
        settings.credentials_for(provider)
