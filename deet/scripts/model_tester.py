"""
Check that an LLM can be reached with the Azure credentials in deet's settings.

Run from the command line with:

    uv run python -m deet.scripts.model_tester gpt-5.6-luna
    uv run python -m deet.scripts.model_tester gpt-luna-6 --max-tokens 50

The model is asked for a greeting. Exit code 0 means the model answered.
"""

import os
import sys
from typing import Annotated

import litellm
import typer
from loguru import logger

from deet.settings import get_settings

DEFAULT_MAX_TOKENS = 1000
PROMPT = "Reply with a short greeting."


def check_model(model: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
    """
    Ask an Azure-hosted model for a greeting to confirm it is reachable.

    Args:
        model: The model name without the provider prefix, e.g. ``gpt-5.6-luna``.
        max_tokens: Output token limit for the reply.

    Returns:
        The model's reply.

    Raises:
        RuntimeError: If the Azure key or base URL is missing from the settings.
        Exception: Any litellm error (authentication, unknown deployment, network).

    """
    settings = get_settings()
    if settings.azure_api_key is None or settings.azure_api_base is None:
        msg = (
            "azure_api_key and azure_api_base must be set in .conf/secret.env or .env."
        )
        raise RuntimeError(msg)

    print(model)
    print(f"azure_api_base: {os.getenv('AZURE_API_BASE')}")
    print(f"azure_api_base from settings: {settings.azure_api_base.get_secret_value()}")
    # litellm._turn_on_debug()

    response = litellm.completion(
        model=f"azure/{model}",
        messages=[{"role": "user", "content": PROMPT}],
        api_key=settings.azure_api_key.get_secret_value(),
        api_base=settings.azure_api_base.get_secret_value(),
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    model: Annotated[str, typer.Argument(help="Model name, e.g. gpt-5.6-luna")],
    max_tokens: Annotated[
        int, typer.Option(help="Output token limit.")
    ] = DEFAULT_MAX_TOKENS,
) -> None:
    """Send a greeting request to MODEL and print the reply."""
    try:
        reply = check_model(model, max_tokens=max_tokens)
    except Exception as e:  # noqa: BLE001 - report any failure and exit non-zero
        logger.error(f"{model} is not reachable: {e}")
        sys.exit(1)
    typer.echo(f"{model} reachable: {reply}")

if __name__ == "__main__":
    app()
