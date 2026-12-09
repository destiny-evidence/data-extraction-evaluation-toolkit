# ruff: noqa: PLC0415
"""Helper functions to run prompt optimisation via the CLI."""

import csv
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from loguru import logger
from pydantic import ValidationError

from deet.data_models.base import AttributeType
from deet.data_models.documents import Document
from deet.data_models.enums import (
    BalancingStrategy,
    CustomPromptPopulationMethod,
    EvaluationStrategyName,
)
from deet.data_models.processed_gold_standard_annotations import ProcessedAnnotationData
from deet.data_models.project import DeetProject, ExperimentArtefacts
from deet.evaluators.gold_standard_llm_evaluator import GoldStandardLLMEvaluator
from deet.evaluators.metrics import EvaluationMetricSettings
from deet.exceptions import (
    ClusteringFailedError,
    SplitsValidationError,
    SynthesisFailedError,
)
from deet.extractors.base_extractor import DataExtractionConfig, ExtractionMethod
from deet.extractors.cli_helpers import load_or_init_config, prepare_documents
from deet.extractors.extractor_registry import get_data_extractor
from deet.optimisers import get_optimiser
from deet.optimisers.balancing.base import (
    PARTIAL_DIR_NAME,
    BalancedSets,
    BalancingContext,
    SyntheticExample,
)
from deet.optimisers.balancing.configs import (
    BalancingConfig,
    balancing_strategy_params,
    load_balancing_config,
)
from deet.optimisers.balancing.ratio import DEFAULT_INCLUDE_RATIO
from deet.optimisers.config import OptimisationConfig, SeedPrompt
from deet.optimisers.dspy_setup import build_task_lm, require_dspy
from deet.optimisers.examples import build_examples, build_synthetic_examples
from deet.optimisers.metrics import get_metric, snapshot_metric
from deet.optimisers.program import (
    attribute_field_name,
    build_instructions,
    build_program,
    predictor_instructions,
    save_program,
)
from deet.optimisers.splits import OptimisationSplits, include_flag
from deet.optimisers.train_val_store import (
    StoredSplitsMismatchError,
    legacy_strategy_dir,
    load_stored_splits,
    save_splits,
    store_key,
    strategy_dir,
)
from deet.optimisers.usage import UsageMonitor, set_active_monitor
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


def _load_balancing_config(opt_config: OptimisationConfig) -> BalancingConfig | None:
    """Load the balancing strategy's settings, or fail with an informative message."""
    path = opt_config.balancing_config_path
    try:
        return load_balancing_config(opt_config.balancing_strategy, path)
    except FileNotFoundError:
        fail_with_message(f"Balancing config file not found: {path}")
    except yaml.YAMLError as e:
        fail_with_message(f"YAML Syntax Error in {path}:\n{e}")
    except ValueError as e:  # includes pydantic's ValidationError
        fail_with_message(f"Balancing config validation error in {path}:\n{e}")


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


def _select_attribute(processed: ProcessedAnnotationData, attribute_id: int) -> None:
    """Keep only one attribute of the gold standard data, failing if it is absent."""
    selected = [a for a in processed.attributes if a.attribute_id == attribute_id]
    if not selected:
        available = {a.attribute_id: a.attribute_label for a in processed.attributes}
        fail_with_message(
            f"Attribute {attribute_id} not found in the gold standard data."
            f" Available: {available}"
        )
    processed.attributes = selected


def _snapshot_metric(metric: str, artefacts: ExperimentArtefacts) -> None:
    """Fail on an unusable metric, then copy its source into the run folder."""
    try:
        get_metric(metric)
        snapshot_metric(metric, artefacts.metric_snapshot_dir)
    except ValueError as e:
        fail_with_message(str(e))


def _build_strata(
    opt_config: OptimisationConfig,
    examples: dict[int, Any],
    processed: ProcessedAnnotationData,
) -> tuple[dict[int, Any], int]:
    """
    Return the gold label of every example, and the id of the attribute it is.

    The optimiser splits are always stratified on one attribute: a boolean one, or
    any type when screening is on.
    """
    if len(processed.attributes) != 1 or (
        not opt_config.screening
        and processed.attributes[0].output_data_type != AttributeType.BOOL
    ):
        fail_with_message(
            "Optimiser splits are stratified on one boolean attribute. Set"
            " attribute_id to choose it and, for a non-boolean attribute, set"
            " screening: true."
        )
    attribute = processed.attributes[0]
    field = attribute_field_name(attribute, screening=opt_config.screening)
    strata = {doc_id: ex[field] for doc_id, ex in examples.items()}
    return strata, attribute.attribute_id


def _create_splits(
    opt_config: OptimisationConfig,
    strata: dict[int, Any],
    attribute_id: int,
    source_stage: str,
    balancing_context: BalancingContext,
) -> tuple[OptimisationSplits, BalancedSets]:
    """Split the development documents and balance them, as the config says."""
    return OptimisationSplits.create_with_artefacts(
        list(strata),
        val_fraction=opt_config.val_fraction,
        seed=opt_config.seed,
        source_stage=source_stage,
        strata=strata,
        stratified_on_attribute_id=attribute_id,
        balancing_strategy=opt_config.balancing_strategy,
        balancing_context=balancing_context,
    )


def _store_params(
    opt_config: OptimisationConfig,
    attribute_id: int,
    balancing_config: BalancingConfig | None,
) -> dict[str, Any]:
    """Return the settings that identify a stored train/val set."""
    return {
        "strategy": opt_config.balancing_strategy.value,
        "seed": opt_config.seed,
        "val_fraction": opt_config.val_fraction,
        "attribute_id": attribute_id,
        "screening": opt_config.screening,
        "strategy_params": balancing_strategy_params(
            opt_config.balancing_strategy,
            balancing_config,
            opt_config.include_ratio,
        ),
    }


def _has_legacy_folder(opt_config: OptimisationConfig) -> bool:
    """
    Return True if sets for these settings may sit in a folder without the ratio.

    Only the default ratio has one, and strategy none never had its folder renamed.
    """
    return (
        opt_config.include_ratio == DEFAULT_INCLUDE_RATIO
        and opt_config.balancing_strategy != BalancingStrategy.NONE
    )


def _load_or_create_splits(  # noqa: PLR0913, PLR0917
    deet_project: DeetProject,
    opt_config: OptimisationConfig,
    examples: dict[int, Any],
    processed: ProcessedAnnotationData,
    source_stage: str,
    balancing_config: BalancingConfig | None,
) -> tuple[OptimisationSplits, list[SyntheticExample]]:
    """
    Return the stored train/val sets for these settings, creating them if needed.

    Used for every balancing strategy. An unimplemented strategy fails before
    any folder is written. Returns the splits and the synthetic examples they use.
    """
    strata, attribute_id = _build_strata(opt_config, examples, processed)
    try:
        labels = {
            doc_id: "include" if include_flag(value) else "exclude"
            for doc_id, value in strata.items()
        }
    except SplitsValidationError as e:
        fail_with_message(str(e))
    params = _store_params(opt_config, attribute_id, balancing_config)
    evaluation_splits_path = deet_project.evaluation_splits_path
    snapshot_hash, params_hash = store_key(evaluation_splits_path, params)
    root = deet_project.train_val_splits_dir
    folder = strategy_dir(
        root,
        len(strata),
        opt_config.balancing_strategy,
        snapshot_hash,
        params_hash,
        include_ratio=opt_config.include_ratio,
    )

    try:
        stored = load_stored_splits(
            folder,
            params=params,
            labels=labels,
            evaluation_splits_path=evaluation_splits_path,
        )
        if stored is not None:
            notify(f"Loaded stored train/val sets from {folder}")
            return stored.splits, stored.synthetic_examples

        # Sets made before include_ratio used the folder name without the ratio.
        # They are the same sets at 0.5, so reuse them rather than recreate them.
        if _has_legacy_folder(opt_config):
            legacy_folder = legacy_strategy_dir(
                root,
                len(strata),
                opt_config.balancing_strategy,
                snapshot_hash,
                params_hash,
            )
            stored = load_stored_splits(
                legacy_folder,
                params=params,
                labels=labels,
                evaluation_splits_path=evaluation_splits_path,
            )
            if stored is not None:
                notify(
                    f"Loaded stored train/val sets from legacy folder {legacy_folder}"
                )
                return stored.splits, stored.synthetic_examples
    except StoredSplitsMismatchError as e:
        fail_with_message(str(e))

    texts = {doc_id: str(ex["context"]) for doc_id, ex in examples.items()}
    context = BalancingContext(
        texts=texts,
        config=balancing_config,
        workdir=folder / PARTIAL_DIR_NAME,
        seed=opt_config.seed,
        cache_dir=folder.parent,
        include_ratio=opt_config.include_ratio,
    )
    try:
        splits, balanced = _create_splits(
            opt_config, strata, attribute_id, source_stage, context
        )
    except (
        SplitsValidationError,
        SynthesisFailedError,
        ClusteringFailedError,
    ) as e:
        fail_with_message(str(e))
    save_splits(
        folder,
        splits,
        params=params,
        labels=labels,
        evaluation_splits_path=evaluation_splits_path,
        artefacts=balanced.artefacts,
        synthetic_examples=balanced.synthetic_examples,
        balancing_config_path=opt_config.balancing_config_path,
    )
    notify(f"Stored train/val sets in {folder}")
    return splits, balanced.synthetic_examples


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


def _write_token_usage(
    monitor: UsageMonitor,
    artefacts: ExperimentArtefacts,
    gepa_report: dict[str, Any] | None,
) -> None:
    """Write the monitor totals and GEPA's own counts to token_usage.json."""
    data = monitor.to_dict()
    report = gepa_report or {}
    data["gepa"] = {
        key: report.get(key)
        for key in ("total_metric_calls", "num_full_val_evals", "n_train", "n_val")
    }
    artefacts.token_usage.write_text(
        json.dumps(data, indent=2, default=str), encoding="utf-8"
    )


def _report_token_usage(monitor: UsageMonitor) -> None:
    """Print the usage summary and warn about gaps in the cost figures."""
    notify(monitor.summary_line())
    if monitor.stopped_by_cost:
        notify(
            f"GEPA stopped early: cost limit ${monitor.max_cost} reached."
            " The prompt is the best candidate found so far."
        )
    unpriced = monitor.to_dict()["totals"]["all"]["unpriced_calls"]
    if unpriced:
        logger.warning(
            "{} LM calls had no cost reported, so the cost total is incomplete.",
            unpriced,
        )


def run_optimisation_pipeline(  # noqa: PLR0913, PLR0917
    deet_project: DeetProject,
    optimisation_config_path: Path,
    config_path: Path | None = None,
    prompt_csv_path: Path | None = None,
    run_name: str = "GEPA",
    max_cost: float | None = None,
) -> ExperimentArtefacts:
    """
    Optimise prompts with DSPy (GEPA) on the development set, then evaluate them.

    Token usage and cost of the student and reflection LMs are written to
    ``token_usage.json`` in the run folder.

    Args:
        deet_project: The project to run in.
        optimisation_config_path: YAML file with the optimisation settings.
        config_path: Extraction config (the student model). Wizard if None.
        prompt_csv_path: Prompt csv. Defaults to the project prompt file.
        run_name: Name appended to the run folder's timestamp.
        max_cost: Cost limit in USD over the student and reflection LMs. GEPA
            stops gracefully once it is reached. The final evaluation still runs.

    Returns:
        The experiment artefacts for the run.

    """
    monitor = UsageMonitor(max_cost=max_cost)
    set_active_monitor(monitor)
    try:
        return _run_optimisation_pipeline(
            deet_project=deet_project,
            optimisation_config_path=optimisation_config_path,
            config_path=config_path,
            prompt_csv_path=prompt_csv_path,
            run_name=run_name,
            monitor=monitor,
        )
    finally:
        set_active_monitor(None)


def _run_optimisation_pipeline(  # noqa: PLR0913, PLR0915
    deet_project: DeetProject,
    optimisation_config_path: Path,
    config_path: Path | None,
    prompt_csv_path: Path | None,
    run_name: str,
    *,
    monitor: UsageMonitor,
) -> ExperimentArtefacts:
    """Run the optimisation pipeline. ``monitor`` must already be the active monitor."""
    _require_dspy_or_exit()
    opt_config = _load_optimisation_config(optimisation_config_path)
    balancing_config = _load_balancing_config(opt_config)
    strategy = _require_development_stage(deet_project)

    processed = deet_project.process_data()
    config = load_or_init_config(config_path)
    artefacts = ExperimentArtefacts.create(
        deet_project.experiments_dir, run_name=run_name
    )
    if opt_config.attribute_id is None:
        _populate_prompts(processed, prompt_csv_path, deet_project)
    else:
        _select_attribute(processed, opt_config.attribute_id)
    _snapshot_metric(opt_config.metric, artefacts)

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
        processed,
        documents,
        processed.attributes,
        config.default_context_type,
        screening=opt_config.screening,
    )
    splits, synthetic = _load_or_create_splits(
        deet_project,
        opt_config,
        examples,
        processed,
        str(strategy.splits.current_stage),
        balancing_config,
    )
    examples.update(build_synthetic_examples(synthetic, examples))
    splits.dump_to_json(artefacts.optimisation_splits_snapshot)
    artefacts.optimisation_config_snapshot.write_text(
        yaml.safe_dump(opt_config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    notify(
        f"Optimiser split: {len(splits.train_ids)} train,"
        f" {len(splits.val_ids)} val documents"
        f" (balancing_strategy: {splits.balancing_strategy.value})."
    )
    if synthetic:
        n_train = sum(1 for example in synthetic if example.side == "train")
        notify(
            f"{len(synthetic)} synthetic includes"
            f" ({n_train} train, {len(synthetic) - n_train} val)."
        )

    seed = _build_seed(opt_config, config, processed)
    if opt_config.seed_prompt_path is None:
        seed.to_yaml(artefacts.seed_prompt_snapshot)
    else:
        shutil.copy2(opt_config.seed_prompt_path, artefacts.seed_prompt_snapshot)
    student = build_program(
        processed.attributes, seed.instructions, screening=opt_config.screening
    )
    task_lm = build_task_lm(config)

    trainset = [examples[i] for i in splits.train_ids]
    valset = [examples[i] for i in splits.val_ids]
    artefacts.optimisation_log_dir.mkdir()
    try:
        result = get_optimiser(opt_config, config).optimise(
            student,
            trainset,
            valset,
            task_lm=task_lm,
            log_dir=artefacts.optimisation_log_dir,
        )
    finally:
        # Keep the usage so far, even if the optimisation crashed or was interrupted.
        _write_token_usage(monitor, artefacts, None)
    monitor.phase = "evaluate"
    _write_token_usage(monitor, artefacts, result.report)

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
            "dspy_screening": opt_config.screening,
        }
    )
    _evaluate_on_development(processed, documents, parsing, dspy_config, artefacts)
    _write_token_usage(monitor, artefacts, result.report)
    _report_token_usage(monitor)
    notify(
        f"Optimisation run {artefacts.run_id} finished."
        " Validate with `deet experiments splits --action validate`."
    )
    return artefacts
