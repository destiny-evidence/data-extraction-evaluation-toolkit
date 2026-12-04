# ruff: noqa: PLC0415
"""A CLI app to run deet pipelines."""

import contextlib
import sys
import warnings
from importlib.metadata import version as get_version
from typing import Annotated

import typer

from deet.exceptions import UserFacingError
from deet.logger import configure_logging, logger
from deet.scripts.commands import experiments, project
from deet.scripts.commands.deprecated import (
    export_config_template_legacy,
    extract_data_legacy,
    init_linkage_mapping_file_legacy,
    init_prompt_csv_legacy,
    link_documents_fulltexts_legacy,
    test_llm_config_legacy,
)
from deet.scripts.typer_context import CLIState
from deet.settings import LogLevel
from deet.ui import notify
from deet.ui.terminal import console, render_template
from deet.ui.terminal.components import info_panel
from deet.ui.terminal.templates import APP_HELP

app = typer.Typer(help=APP_HELP, add_completion=True, rich_markup_mode="rich")

app.add_typer(project.app, name="project")
app.add_typer(experiments.app, name="experiments")

# Legacy commands - these just return instructions on how to use the new CLI
app.command(name="export-config-template", hidden=True)(export_config_template_legacy)
app.command(name="extract-data", hidden=True)(extract_data_legacy)
app.command(name="init-linkage-mapping-file", hidden=True)(
    init_linkage_mapping_file_legacy
)
app.command(name="init-prompt-csv", hidden=True)(init_prompt_csv_legacy)
app.command(name="link-documents-fulltexts", hidden=True)(
    link_documents_fulltexts_legacy
)
app.command(name="test-llm-config", hidden=True)(test_llm_config_legacy)


def version_callback(value: Annotated[bool, typer.Option(hidden=True)]) -> None:
    """Print version and exit if --version is passed."""
    if value:
        typer.echo(f"deet {get_version('destiny-deet')}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def global_options(
    typer_context: typer.Context,
    *,
    verbose: bool = typer.Option(default=False, help="Display verbose logs."),
    _version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            callback=version_callback,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = False,
) -> None:
    """Set global options for all deet commands."""
    from deet.data_models.project import DeetProject

    configure_logging()
    log_level = "DEBUG" if verbose else "INFO"
    logger.add(
        typer.echo,
        colorize=True,
        level=log_level,
        filter=lambda record: "is_echo" not in record["extra"],
    )
    if not verbose:
        warnings.filterwarnings("ignore", message=".*is ill-defined.*")

    cli_state = CLIState()

    with contextlib.suppress(FileNotFoundError):
        cli_state.project = DeetProject.load()

    typer_context.obj = cli_state

    if typer_context.invoked_subcommand is None:
        md_text = render_template("welcome", project=cli_state.project)
        console.clear()
        console.print(info_panel(md_text))


def main() -> None:
    """Run CLI app, reporting user-facing errors without a traceback."""
    try:
        app()
    except UserFacingError as e:
        notify(str(e), level=LogLevel.ERROR)
        sys.exit(1)


if __name__ == "__main__":
    main()
