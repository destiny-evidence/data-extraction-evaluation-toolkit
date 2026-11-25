# ruff: noqa: PLC0415
"""Helper functions to run prompt optimisation via the CLI."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pydantic import ValidationError

from deet.data_models.base import AttributeType
from deet.data_models.documents import Document
from deet.data_models.enums import CustomPromptPopulationMethod, EvaluationStrategyName
from deet.data_models.processed_gold_standard_annotations import ProcessedAnnotationData
from deet.data_models.project import DeetProject, ExperimentArtefacts
from deet.evaluators.gold_standard_llm_evaluator import GoldStandardLLMEvaluator
from deet.evaluators.metrics import EvaluationMetricSettings
from deet.extractors.base_extractor import DataExtractionConfig, ExtractionMethod
from deet.extractors.cli_helpers import load_or_init_config, prepare_documents
from deet.extractors.extractor_registry import get_data_extractor
from deet.optimisers import get_optimiser
from deet.optimisers.config import OptimisationConfig, SeedPrompt
from deet.optimisers.dspy_setup import build_task_lm, require_dspy
from deet.optimisers.examples import build_examples
from deet.optimisers.program import (
    attribute_field_name,
    build_instructions,
    build_program,
    predictor_instructions,
    save_program,
)
from deet.optimisers.splits import OptimisationSplits
from deet.ui import fail_with_message, notify


def _require_dspy_or_exit() -> None:
    """Fail early, before any folder is created, if the dspy extra is missing."""
    try:
        require_dspy()
    except ImportError as e:
        fail_with_message(str(e))


def _load_optimisation_config(path: Path) -> OptimisationConfig:
    """Load the optimisation config, or fail with an informative message."""
    try:
        return OptimisationConfig.from_yaml(path)
    except FileNotFoundError:
        fail_with_message(f"Optimisation config file not found: {path}")
    except yaml.YAMLError as e:
        fail_with_message(f"YAML Syntax Error in {path}:\n{e}")
    except ValidationError as e:
        fail_with_message(f"Optimisation config validation error in {path}:\n{e}")


def _require_development_stage(deet_project: DeetProject) -> Any:  # noqa: ANN401
    """
    Return the evaluation strategy, failing unless it is dev_val_test in development.

    This keeps validation and test documents away from the optimiser.
    """
    from deet.data_models.evaluation_strategies.dev_val_test import (
        DevValTestEvaluationStage,
    )

    strategy = deet_project.load_evaluation_strategy()
    if (
        strategy.name != EvaluationStrategyName.DEV_VAL_TEST
        or strategy.splits.current_stage != DevValTestEvaluationStage.DEVELOPMENT
    ):
        fail_with_message(
            "Prompt optimisation needs the dev_val_test strategy in the development"
            " stage, so validation and test documents never reach the optimiser."
        )
    return strategy


def _populate_prompts(
    processed: ProcessedAnnotationData,
    prompt_csv_path: Path | None,
    deet_project: DeetProject,
) -> None:
    """Load the attribute prompts from csv, failing if none are selected."""
    csv_path = prompt_csv_path or deet_project.prompt_csv_path
    if not csv_path.exists():
        fail_with_message(f"Prompt csv {csv_path} cannot be found")
    processed.populate_custom_prompts(
        method=CustomPromptPopulationMethod.FILE,
        filepath=csv_path,
    )
    if not processed.attributes:
        fail_with_message(
            "No attributes selected. Perhaps you forgot to edit your prompt file"
        )


def _create_splits(
    opt_config: OptimisationConfig,
    examples: dict[int, Any],
    processed: ProcessedAnnotationData,
    source_stage: str,
) -> OptimisationSplits:
    """
    Split the development documents into optimiser train and val sets.

    Stratifies on the label when there is exactly one boolean attribute.
    """
    strata: dict[int, Any] | None = None
    stratified_on: int | None = None
    if opt_config.stratify:
        if len(processed.attributes) == 1 and (
            processed.attributes[0].output_data_type == AttributeType.BOOL
        ):
            attribute = processed.attributes[0]
            field = attribute_field_name(attribute)
            strata = {doc_id: ex[field] for doc_id, ex in examples.items()}
            stratified_on = attribute.attribute_id
        else:
            logger.info("Not stratifying: needs exactly one boolean attribute.")

    return OptimisationSplits.create(
        list(examples),
        val_fraction=opt_config.val_fraction,
        seed=opt_config.seed,
        source_stage=source_stage,
        strata=strata,
        stratified_on_attribute_id=stratified_on,
    )


def _build_seed(
    opt_config: OptimisationConfig,
    config: DataExtractionConfig,
    processed: ProcessedAnnotationData,
) -> SeedPrompt:
    """Return the seed prompt from the seed file, or generate one from the config."""
    if opt_config.seed_prompt_path is None:
        return SeedPrompt(
            instructions=build_instructions(
                str(config.prompt_config.system_prompt), processed.attributes
            ),
            source="generated from system prompt and attribute prompts",
        )
    path = opt_config.seed_prompt_path
    try:
        return SeedPrompt.from_yaml(path)
    except FileNotFoundError:
        fail_with_message(f"Seed prompt file not found: {path}")
    except yaml.YAMLError as e:
        fail_with_message(f"YAML Syntax Error in {path}:\n{e}")
    except ValidationError as e:
        fail_with_message(f"Seed prompt validation error in {path}:\n{e}")


def _write_prompt_history(rows: list[dict[str, Any]], path: Path) -> None:
    """Write one csv row per prompt candidate, seed first."""
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_on_development(
    processed: ProcessedAnnotationData,
    documents: Sequence[Document],
    parsing: dict[str, Any],
    dspy_config: DataExtractionConfig,
    artefacts: ExperimentArtefacts,
) -> None:
    """Run the optimised program over the development set and write the artefacts."""
    extractor = get_data_extractor(config=dspy_config)
    run_output = extractor.extract_from_documents(
        attributes=processed.attributes,
        documents=documents,
        context_type=dspy_config.default_context_type,
        output_file=artefacts.llm_annotations,
        document_parsing=parsing,
        show_progress=True,
    )
    processed.export_attributes_csv_file(artefacts.prompts_snapshot)
    artefacts.config_snapshot.write_text(
        yaml.safe_dump(dspy_config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    artefacts.extraction_metadata.write_text(
        run_output.metadata.model_dump_json(indent=2),
        encoding="utf-8",
    )
    _write_metrics(processed, run_output.annotated_documents, artefacts, dspy_config)


def _write_metrics(
    processed: ProcessedAnnotationData,
    llm_annotated_documents: Any,  # noqa: ANN401
    artefacts: ExperimentArtefacts,
    config: DataExtractionConfig,
) -> None:
    """Score the run against gold standard, as the `evaluate` command does."""
    evaluator = GoldStandardLLMEvaluator(
        gold_standard_annotated_documents=processed.annotated_documents,
        llm_annotated_documents=llm_annotated_documents,
        attributes=processed.attributes,
        extraction_run_id=artefacts.run_id,
        metric_settings=EvaluationMetricSettings(
            edit_distance_match_threshold=config.edit_distance_match_threshold,
        ),
    )
    evaluator.evaluate_llm_annotations()
    evaluator.write_metrics_to_csv(artefacts.metrics)
    evaluator.write_metrics_to_json(artefacts.metrics_json)
    evaluator.export_llm_comparison(artefacts.comparison)
    evaluator.display_metrics()


def run_optimisation_pipeline(
    deet_project: DeetProject,
    optimisation_config_path: Path,
    config_path: Path | None = None,
    prompt_csv_path: Path | None = None,
    run_name: str = "GEPA",
) -> ExperimentArtefacts:
    """
    Optimise prompts with DSPy (GEPA) on the development set, then evaluate them.

    Args:
        deet_project: The project to run in.
        optimisation_config_path: YAML file with the optimisation settings.
        config_path: Extraction config (the student model). Wizard if None.
        prompt_csv_path: Prompt csv. Defaults to the project prompt file.
        run_name: Name appended to the run folder's timestamp.

    Returns:
        The experiment artefacts for the run.

    """
    _require_dspy_or_exit()
    opt_config = _load_optimisation_config(optimisation_config_path)
    strategy = _require_development_stage(deet_project)

    processed = deet_project.process_data()
    config = load_or_init_config(config_path)
    artefacts = ExperimentArtefacts.create(
        deet_project.experiments_dir, run_name=run_name
    )
    _populate_prompts(processed, prompt_csv_path, deet_project)

    strategy.snapshot(artefacts)
    processed.filter_documents_by_ids(strategy.get_active_ids(deet_project))
    if not processed.documents:
        fail_with_message(
            "No documents in evaluation stage"
            f" '{strategy.splits.current_stage}'."
            "\n\nManage evaluation splits with `deet experiments splits`"
        )

    documents, parsing = prepare_documents(
        processed.documents,
        config,
        linked_document_path=deet_project.linked_documents_path,
        pdf_dir=deet_project.pdf_dir_abspath,
        link_map_path=deet_project.link_map_path,
    )
    if not documents:
        fail_with_message("No documents could be prepared for optimisation.")

    examples = build_examples(
        processed, documents, processed.attributes, config.default_context_type
    )
    splits = _create_splits(
        opt_config, examples, processed, str(strategy.splits.current_stage)
    )
    splits.dump_to_json(artefacts.optimisation_splits_snapshot)
    artefacts.optimisation_config_snapshot.write_text(
        yaml.safe_dump(opt_config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    notify(
        f"Optimiser split: {len(splits.train_ids)} train,"
        f" {len(splits.val_ids)} val documents."
    )

    seed = _build_seed(opt_config, config, processed)
    seed.to_yaml(artefacts.seed_prompt_snapshot)
    student = build_program(processed.attributes, seed.instructions)
    task_lm = build_task_lm(config)

    trainset = [examples[i] for i in splits.train_ids]
    valset = [examples[i] for i in splits.val_ids]
    artefacts.optimisation_log_dir.mkdir()
    result = get_optimiser(opt_config, config).optimise(
        student,
        trainset,
        valset,
        task_lm=task_lm,
        log_dir=artefacts.optimisation_log_dir,
    )

    save_program(result.program, artefacts.optimised_program)
    artefacts.optimised_prompt.write_text(
        "\n\n".join(predictor_instructions(result.program).values()),
        encoding="utf-8",
    )
    artefacts.optimisation_report.write_text(
        json.dumps(result.report, indent=2, default=str), encoding="utf-8"
    )
    _write_prompt_history(result.prompt_history, artefacts.optimisation_prompts)

    dspy_config = config.model_copy(
        update={
            "method": ExtractionMethod.DSPY,
            "program_path": artefacts.optimised_program.relative_to(deet_project.root),
        }
    )
    _evaluate_on_development(processed, documents, parsing, dspy_config, artefacts)
    notify(
        f"Optimisation run {artefacts.run_id} finished."
        " Validate with `deet experiments splits --action validate`."
    )
    return artefacts
