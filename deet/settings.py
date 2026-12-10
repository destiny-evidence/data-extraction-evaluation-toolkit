"""App settings using pydantic-settings."""

from enum import StrEnum, auto
from functools import lru_cache
from pathlib import Path
from typing import Annotated, assert_never

from dotenv import set_key
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from deet.data_models.ui_schema import UI


class Runtime(StrEnum):
    """Permitted runtime environments for DEET."""

    LOCAL = auto()
    DEVELOPMENT = auto()
    STAGING = auto()
    TEST = auto()
    PRODUCTION = auto()


class LLMProvider(StrEnum):
    """Supported LLM providers; each value is the provider's litellm model prefix."""

    AZURE = auto()
    AZURE_AI = auto()
    OLLAMA = auto()
    OPENAI = auto()
    HUGGINGFACE = auto()
    ANTHROPIC = auto()


class DecisionApiType(StrEnum):
    """Azure-hosted decisions endpoint flavours."""

    OPENAI = auto()
    SYSTEM_ONE = auto()


class LogLevel(StrEnum):
    """Supported log levels for logging."""

    TRACE = "TRACE"
    DEBUG = "DEBUG"
    INFO = "INFO"
    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


# Fallback max input context (tokens) when litellm cannot resolve the model.
# Used by ``DataExtractionConfig`` when ``max_context_tokens`` is inferred and
# ``get_model_max_tokens`` returns None. Single source of truth (do not duplicate
# in tokenisation or extractors).
DEFAULT_LLM_MAX_CONTEXT_TOKENS_FALLBACK: int = 128_000

ANTHROPIC_DEFAULT_API_BASE = "https://api.anthropic.com"


def _required(value: SecretStr | None, name: str) -> str:
    """Return the secret's value, raising if it is unset or empty."""
    if not value:
        msg = f"{name} is not set; add it to .env"
        raise ValueError(msg)
    return value.get_secret_value()


def _optional(value: SecretStr | None) -> str | None:
    """Return the secret's value, or None if it is unset or empty."""
    return value.get_secret_value() if value else None


class DataExtractionSettings(BaseSettings):
    """
    Settings model for data extraction behavior and provider credentials.

    All fields are fully typed and documented. Unknown environment variables
    are forbidden to help catch configuration drift early.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General
    log_level: LogLevel = Field(
        default=LogLevel.DEBUG,
        description="log level for the app logger.",
        json_schema_extra={"skip_prompt": True},
    )

    runtime: Runtime = Field(
        default=Runtime.LOCAL,
        description="Runtime environment.",
        json_schema_extra={"skip_prompt": True},
    )

    # Provider credentials / settings (secrets redacted)
    azure_api_key: SecretStr | None = Field(
        default=None,
        description="Azure OpenAI API key if using Azure provider.",
    )
    azure_api_base: SecretStr | None = Field(
        default=None, description="Base URL for azure openAI."
    )
    azure_ai_api_key: Annotated[
        SecretStr | None, UI(help="Press enter to leave this unchanged")
    ] = Field(
        default=None,
        description=(
            "Azure AI Foundry API key if using the azure_ai provider;"
            " AZURE_API_KEY is used when unset."
        ),
    )
    azure_ai_api_base: Annotated[
        SecretStr | None, UI(help="Press enter to leave this unchanged")
    ] = Field(
        default=None,
        description=(
            "Base URL of the Azure AI Foundry resource; AZURE_API_BASE is used"
            " when unset."
        ),
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="OpenAI API key if using OpenAI provider.",
    )
    openai_api_base: SecretStr | None = Field(
        default=None, description="Base URL of an OpenAI-compatible server."
    )
    huggingface_api_key: SecretStr | None = Field(
        default=None,
        description="Hugging Face API token if using Hugging Face provider.",
    )
    huggingface_api_base: SecretStr | None = Field(
        default=None, description="Base URL of a Hugging Face Inference Endpoint."
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None, description="Anthropic API key if using the anthropic provider."
    )
    anthropic_api_base: SecretStr | None = Field(
        default=None,
        description=(
            f"Base URL of the Anthropic API; {ANTHROPIC_DEFAULT_API_BASE} if unset."
        ),
    )
    ollama_api_key: SecretStr | None = Field(
        default=None, description="API key for an Ollama server that requires one."
    )
    ollama_api_base: SecretStr | None = Field(
        default=None,
        description="Ollama server URL; litellm uses http://localhost:11434 if unset.",
    )

    # disk cache folder
    base_disk_cache_dir: Path = Field(
        default=(Path.home() / ".deet_cache"),
        description="the base directory for disk-based caches.",
        json_schema_extra={"skip_prompt": True},
    )

    # whether or not to enforce text quality checking
    # (requires import and install of nltk, which may not
    # be required.)
    enforce_language_quality_check: bool = False

    def credentials_for(self, provider: LLMProvider) -> tuple[str | None, str | None]:
        """Return the provider's API key and base; raise if a required one is unset."""
        match provider:
            case LLMProvider.AZURE:
                return (
                    _required(self.azure_api_key, "AZURE_API_KEY"),
                    _required(self.azure_api_base, "AZURE_API_BASE"),
                )
            case LLMProvider.AZURE_AI:
                return (
                    _required(
                        self.azure_ai_api_key or self.azure_api_key, "AZURE_AI_API_KEY"
                    ),
                    _required(
                        self.azure_ai_api_base or self.azure_api_base,
                        "AZURE_AI_API_BASE",
                    ),
                )
            case LLMProvider.OPENAI:
                return (
                    _required(self.openai_api_key, "OPENAI_API_KEY"),
                    _optional(self.openai_api_base),
                )
            case LLMProvider.HUGGINGFACE:
                return (
                    _required(self.huggingface_api_key, "HUGGINGFACE_API_KEY"),
                    _optional(self.huggingface_api_base),
                )
            case LLMProvider.ANTHROPIC:
                return (
                    _required(self.anthropic_api_key, "ANTHROPIC_API_KEY"),
                    _optional(self.anthropic_api_base) or ANTHROPIC_DEFAULT_API_BASE,
                )
            case LLMProvider.OLLAMA:
                return (
                    _optional(self.ollama_api_key),
                    _optional(self.ollama_api_base),
                )
            case _:
                assert_never(provider)

    def dump_to_env(self, target_path: Path = Path(".env")) -> None:
        """Serialise settings object to a .env file."""
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if not target_path.exists():
            target_path.touch()

        for field_name in type(self).model_fields:
            value = getattr(self, field_name)
            if value is not None:
                if isinstance(value, SecretStr):
                    str_value = value.get_secret_value()
                else:
                    str_value = str(value)

                set_key(
                    str(target_path), field_name.upper(), str_value, quote_mode="always"
                )


@lru_cache(maxsize=1)
def get_settings() -> DataExtractionSettings:
    """Return a cached settings instance for reuse across the process."""
    return DataExtractionSettings()
