"""Single entry point for importing and configuring dspy."""

import functools
import os
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from deet.optimisers.usage import get_active_monitor
from deet.settings import LLMProvider, get_settings

if TYPE_CHECKING:
    from deet.extractors.base_extractor import DataExtractionConfig


def require_dspy() -> ModuleType:
    """
    Import dspy with deet's cache directory and return the module.

    The cache lives under deet's ``base_disk_cache_dir``. ``DSPY_CACHEDIR`` is set
    before the first import so dspy never creates its default ``~/.dspy_cache``.

    Returns:
        The imported ``dspy`` module.

    Raises:
        ImportError: If the optional ``dspy`` extra is not installed.

    """
    cache_dir = get_settings().base_disk_cache_dir / "dspy"
    os.environ.setdefault("DSPY_CACHEDIR", str(cache_dir))

    try:
        import dspy  # noqa: PLC0415
    except ImportError as e:
        msg = "DSPy features need the optional extra: install destiny-deet[dspy]."
        raise ImportError(msg) from e

    _configure_cache(dspy, cache_dir)
    return dspy


@functools.cache
def _configure_cache(dspy: ModuleType, cache_dir: Path) -> None:
    """Create the dspy cache directory and point dspy at it (once per process)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dspy.configure_cache(disk_cache_dir=str(cache_dir))


def build_lm(  # noqa: PLR0913
    provider: LLMProvider,
    model: str,
    *,
    temperature: float,
    max_tokens: int | None,
    max_context_tokens: int | None = None,
    reasoning_effort: str | None = None,
    role: str | None = None,
) -> Any:  # noqa: ANN401 - returns a dspy.LM, typed as Any to keep dspy out of the signature
    """
    Build a ``dspy.LM`` for a provider, mirroring ``LLMDataExtractor.__init__``.

    Gotcha: dspy rejects OpenAI reasoning models (``gpt-5*``, ``o*``) unless
    ``temperature == 1.0`` and ``max_tokens`` is ``None`` or ``>= 16000``.

    Args:
        provider: The LLM provider.
        model: The model name, without the provider prefix.
        temperature: Sampling temperature.
        max_tokens: Output token limit. Omitted from the LM when ``None``.
        max_context_tokens: Context window, passed as ``num_ctx`` for Ollama.
            Omitted when ``None``.
        reasoning_effort: Reasoning effort passed to the LM (e.g. ``"medium"``
            for gpt-5). Omitted when ``None``, so dspy's default applies.
        role: Label for usage tracking (e.g. "student", "reflection"). The LM is
            attached to the active ``UsageMonitor``, if there is one.

    Returns:
        The configured ``dspy.LM``.

    Raises:
        ValueError: If the provider is not supported.

    """
    dspy = require_dspy()
    kwargs: dict[str, Any] = {"temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort

    if provider == LLMProvider.AZURE:
        settings = get_settings()
        lm = dspy.LM(
            f"azure/{model}",
            api_key=settings.azure_api_key.get_secret_value(),  # type: ignore[union-attr]
            api_base=settings.azure_api_base.get_secret_value(),  # type: ignore[union-attr]
            **kwargs,
        )
    elif provider == LLMProvider.OLLAMA:
        if max_context_tokens is not None:
            kwargs["num_ctx"] = max_context_tokens
        lm = dspy.LM(f"ollama/{model}", **kwargs)
    else:
        msg = f"Unsupported LLM provider: {provider}"
        raise ValueError(msg)

    monitor = get_active_monitor()
    if monitor is not None and role is not None:
        monitor.attach(lm, role)
    return lm


def build_task_lm(config: "DataExtractionConfig") -> Any:  # noqa: ANN401
    """
    Build the student (task) LM from an extraction config.

    Args:
        config: The experiment's extraction config (provider, model, sampling).

    Returns:
        The configured ``dspy.LM``.

    """
    return build_lm(
        config.provider,
        config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_context_tokens=config.max_context_tokens,
        reasoning_effort=config.reasoning_effort,
        role="student",
    )
