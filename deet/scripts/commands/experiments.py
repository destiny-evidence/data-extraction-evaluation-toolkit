# ruff: noqa: PLC0415
"""CLI sub-commands for running data extraction experiments (and evaluating them)."""

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

if TYPE_CHECKING:
    from deet.data_models.project import DeetProject

from deet.data_models.enums import CustomPromptPopulationMethod
from deet.scripts.typer_context import project_required

app = typer.Typer(
    help=(
        "Commands to create and evaluate data extraction "
        "experiments within your project."
    )
)

# Shared options
ConfigPathOption = Annotated[
    Path | None,
    typer.Option(
        help="A path to a config file containing options for data "
        "extraction configuration. A template with defaults is generated"
        " on project setup."
        "\nLeave this blank to configure interactively."
    ),
]

PromptPopulationOption = Annotated[
    CustomPromptPopulationMethod | None,
    typer.Option(
        help="A method to define custom prompts for your attributes to be "
        "extracted. Leave blank to use the prompts in your gold standard "
        "data. Set to `file` to provide a file of prompt definitions "
        "(make sure this is supplied below). Set to `cli` to define prompts"
        " interactively in the CLI. With `file`, only attributes that appear "
        "in the CSV with a non-empty `prompt` are kept for extraction and "
        "evaluation (see also `--csv-path`)."
    ),
]

RunNameOption = Annotated[
    str,
    typer.Option(
        help="A name for the run (which will appended to a timestamp) "
        "to help you identify this run later"
    ),
]

PromptPathOption = Annotated[
    Path | None,
    typer.Option(
        help=(
            "A custom location of a csv file to read prompts from"
            " (if not default project location)"
        )
    ),
]


@app.command()
@project_required
def evaluate(  # noqa: PLR0913
    typer_context: typer.Context,
    config_path: ConfigPathOption = None,
    prompt_population: PromptPopulationOption = CustomPromptPopulationMethod.FILE,
    prompt_csv_path: PromptPathOption = None,
    run_name: RunNameOption = "",
    custom_evaluation_metrics: Annotated[
        list[str] | None,
        typer.Option(
            help="A list of additional sklearn metrics that you wish to "
            " calculate. Use this option for each additional metric you "
            " would like to add, e.g. `deet extract-data "
            "--custom-evaluation-metrics brier_score_loss "
            "--custom-evaluation-metrics cohen_kappa_score`"
        ),
    ] = None,
) -> None:
    """
    Extract data from documents and evaluate.

    Load gold standard annotation data, and use an LLM to extract data from the
    documents in your dataset. Evaluate by comparing the results to the gold
    standard data.
    """
    from deet.evaluators.gold_standard_llm_evaluator import GoldStandardLLMEvaluator
    from deet.evaluators.metrics import EvaluationMetricSettings
    from deet.extractors.cli_helpers import run_extraction_pipeline

    deet_project: DeetProject = typer_context.obj.project

    run_output, processed_annotation_data, experiment_artefacts, config = (
        run_extraction_pipeline(
            deet_project=deet_project,
            prompt_csv_path=prompt_csv_path,
            config_path=config_path,
            prompt_population=prompt_population,
            run_name=run_name,
        )
    )

    evaluator = GoldStandardLLMEvaluator(
        gold_standard_annotated_documents=processed_annotation_data.annotated_documents,
        llm_annotated_documents=run_output.annotated_documents,
        attributes=processed_annotation_data.attributes,
        custom_metrics=custom_evaluation_metrics,
        extraction_run_id=experiment_artefacts.run_id,
        metric_settings=EvaluationMetricSettings(
            edit_distance_match_threshold=config.edit_distance_match_threshold,
        ),
    )
    evaluator.evaluate_llm_annotations()
    evaluator.write_metrics_to_csv(experiment_artefacts.metrics)
    evaluator.write_metrics_to_json(experiment_artefacts.metrics_json)
    evaluator.export_llm_comparison(experiment_artefacts.comparison)
    evaluator.display_metrics()


@app.command()
@project_required
def predict(  # noqa: PLR0913
    typer_context: typer.Context,
    config_path: ConfigPathOption = None,
    prompt_population: PromptPopulationOption = CustomPromptPopulationMethod.FILE,
    prompt_csv_path: PromptPathOption = None,
    run_name: RunNameOption = "",
    ignore_references: bool = typer.Option(  # noqa: FBT001
        default=False,
        help=(
            "Ignore references in gold standard data and just"
            "extract from whatever is in your pdf_dir"
        ),
    ),
) -> None:
    """
    Extract data from documents without evaluating.

    Load gold standard annotation data, and use an LLM to extract data from the
    documents in your dataset. When used with ignore_references = True,
    documents are created directly from the files contained in pdf_dir.
    """
    from deet.evaluators.gold_standard_llm_evaluator import GoldStandardLLMEvaluator
    from deet.extractors.cli_helpers import run_extraction_pipeline

    deet_project: DeetProject = typer_context.obj.project

    (run_output, processed_annotation_data, experiment_artefacts, _config) = (
        run_extraction_pipeline(
            deet_project=deet_project,
            prompt_csv_path=prompt_csv_path,
            config_path=config_path,
            prompt_population=prompt_population,
            run_name=run_name,
            ignore_references=ignore_references,
        )
    )

    evaluator = GoldStandardLLMEvaluator(
        gold_standard_annotated_documents=[],
        llm_annotated_documents=run_output.annotated_documents,
        attributes=processed_annotation_data.attributes,
        extraction_run_id=experiment_artefacts.run_id,
    )
    evaluator.export_llm_csv(experiment_artefacts.llm_annotation_csv)


@app.command()
@project_required
def splits(
    typer_context: typer.Context,
    action: Annotated[
        str | None,
        typer.Option("--action", "-a", help="add-dev | validate"),
    ] = None,
    size: Annotated[
        int | None,
        typer.Option("--size", "-s", help="Documents to sample (bypasses prompt)."),
    ] = None,
) -> None:
    """Manage evaluation splits for this project."""
    deet_project: DeetProject = typer_context.obj.project
    deet_project.load_evaluation_strategy().run_splits_wizard(
        project=deet_project, action=action, size=size
    )


@app.command()
@project_required
def optimise(  # noqa: PLR0913, PLR0917
    typer_context: typer.Context,
    optimisation_config_path: Annotated[
        Path,
        typer.Option(help="A yaml file with prompt optimisation (GEPA) settings."),
    ],
    config_path: ConfigPathOption = None,
    prompt_csv_path: PromptPathOption = None,
    run_name: RunNameOption = "GEPA",
    max_cost: Annotated[
        float | None,
        typer.Option(
            help=(
                "Stop GEPA once the LM cost (USD, student plus reflection) reaches"
                " this limit. The final evaluation still runs."
            ),
        ),
    ] = None,
) -> None:
    """
    Optimise prompts automatically with DSPy (GEPA) on the development set.

    Splits the development documents into an optimiser train and val set,
    compiles a DSPy program, saves it, and evaluates it on the development set.
    Token usage and cost are written to token_usage.json in the run folder.
    Needs the optional ``dspy`` extra.
    """
    from deet.optimisers.cli_helpers import run_optimisation_pipeline

    deet_project: DeetProject = typer_context.obj.project
    run_optimisation_pipeline(
        deet_project=deet_project,
        optimisation_config_path=optimisation_config_path,
        config_path=config_path,
        prompt_csv_path=prompt_csv_path,
        run_name=run_name,
        max_cost=max_cost,
    )
