"""DSPy GEPA optimiser."""

from pathlib import Path
from typing import Any

from loguru import logger

from deet.data_models.enums import OptimiserName
from deet.optimisers.base_optimiser import BaseOptimiser, OptimisationResult
from deet.optimisers.dspy_setup import build_lm, require_dspy
from deet.optimisers.metrics import get_metric
from deet.optimisers.program import predictor_instructions
from deet.optimisers.usage import get_active_monitor


class _ProposalRecorder:
    """
    GEPA callback that records rejected proposals and accepted candidate iterations.

    Passed through ``gepa_kwargs={"callbacks": [...]}``, which is gepa's public
    callback protocol, so nothing is monkey-patched. gepa skips methods that a
    callback does not define.
    """

    def __init__(self) -> None:
        """Start with no proposals recorded."""
        self.iteration_by_candidate: dict[int, int] = {}
        self.rejected: list[dict[str, Any]] = []
        self._proposals: dict[int, dict[str, str]] = {}

    def on_proposal_end(self, event: Any) -> None:  # noqa: ANN401
        """Remember the instructions proposed in an iteration."""
        self._proposals[event["iteration"]] = dict(event["new_instructions"])

    def on_candidate_accepted(self, event: Any) -> None:  # noqa: ANN401
        """Record the iteration that produced an accepted candidate."""
        self.iteration_by_candidate[event["new_candidate_idx"]] = event["iteration"]

    def on_merge_accepted(self, event: Any) -> None:  # noqa: ANN401
        """Record the iteration that produced an accepted merged candidate."""
        self.iteration_by_candidate[event["new_candidate_idx"]] = event["iteration"]

    def on_candidate_rejected(self, event: Any) -> None:  # noqa: ANN401
        """Record a rejected proposal with the instructions it proposed."""
        iteration = event["iteration"]
        instructions = self._proposals.get(iteration)
        if instructions:
            self.rejected.append({"iteration": iteration, "instructions": instructions})


def _render_instructions(instructions: dict[str, str]) -> str:
    """Render predictor instructions as one string (labelled blocks if several)."""
    if len(instructions) == 1:
        return next(iter(instructions.values()))
    return "\n\n".join(f"[{name}]\n{text}" for name, text in instructions.items())


def _candidate_text(candidate: Any) -> str:  # noqa: ANN401
    """Return the rendered instruction text of a GEPA candidate (module or dict)."""
    if isinstance(candidate, dict):
        return _render_instructions(candidate)
    return _render_instructions(predictor_instructions(candidate))


def _at(values: list[Any] | None, idx: int) -> Any:  # noqa: ANN401
    """Return ``values[idx]``, or ``None`` when the list is missing or too short."""
    if values is None or idx >= len(values):
        return None
    return values[idx]


def build_prompt_history(
    results: Any,  # noqa: ANN401
    seed_instructions: str,
    final_instructions: str,
    *,
    iteration_by_candidate: dict[int, int] | None = None,
    rejected: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Build one history row per prompt GEPA produced, seed first.

    Accepted candidates come from ``results.candidates`` (candidate 0 is the seed).
    Rejected proposals come from the recorder and have ``accepted = False``.

    Args:
        results: GEPA's ``DspyGEPAResult`` (``detailed_results``), or ``None``.
        seed_instructions: Rendered seed instructions, used when ``results`` has no
            candidates.
        final_instructions: Rendered final instructions, used in the same fallback.
        iteration_by_candidate: Iteration that produced each accepted candidate.
        rejected: Rejected proposals, each with ``iteration`` and ``instructions``.

    Returns:
        Rows with the keys ``candidate_idx``, ``is_seed``, ``accepted``,
        ``iteration``, ``parents``, ``discovery_metric_calls``,
        ``val_aggregate_score``, ``is_best`` and ``instructions``.

    """
    candidates = getattr(results, "candidates", None)
    if not candidates:
        logger.warning(
            "GEPA exposed no candidates; history has the seed and final prompt only."
        )
        return [
            _row(0, is_seed=True, instructions=seed_instructions),
            _row(None, is_seed=False, instructions=final_instructions),
        ]

    best_idx = getattr(results, "best_idx", None)
    parents = getattr(results, "parents", None)
    discovery = getattr(results, "discovery_eval_counts", None)
    val_scores = getattr(results, "val_aggregate_scores", None)
    iterations = iteration_by_candidate or {}

    rows: list[dict[str, Any]] = []
    for idx, candidate in enumerate(candidates):
        is_seed = idx == 0
        parent_ids = _at(parents, idx) or []
        rows.append(
            _row(
                idx,
                is_seed=is_seed,
                accepted=True,
                iteration=None if is_seed else iterations.get(idx),
                parents=";".join(str(p) for p in parent_ids if p is not None),
                discovery_metric_calls=_at(discovery, idx),
                val_aggregate_score=_at(val_scores, idx),
                is_best=idx == best_idx,
                instructions=_candidate_text(candidate),
            )
        )

    rows.extend(
        _row(
            None,
            is_seed=False,
            accepted=False,
            iteration=proposal["iteration"],
            instructions=_render_instructions(proposal["instructions"]),
        )
        for proposal in rejected or []
    )

    # Seed first; then by iteration. The sort is stable, so accepted rows keep
    # their order within an iteration.
    rows.sort(key=lambda r: (not r["is_seed"], _sort_iteration(r["iteration"])))
    return rows


def _sort_iteration(iteration: int | None) -> int:
    """Sort key for an iteration: missing iterations go first."""
    return -1 if iteration is None else iteration


def _row(  # noqa: PLR0913
    candidate_idx: int | None,
    *,
    is_seed: bool,
    instructions: str,
    accepted: bool = True,
    iteration: int | None = None,
    parents: str = "",
    discovery_metric_calls: int | None = None,
    val_aggregate_score: float | None = None,
    is_best: bool | None = False,
) -> dict[str, Any]:
    """Build one prompt history row."""
    return {
        "candidate_idx": candidate_idx,
        "is_seed": is_seed,
        "accepted": accepted,
        "iteration": iteration,
        "parents": parents,
        "discovery_metric_calls": discovery_metric_calls,
        "val_aggregate_score": val_aggregate_score,
        "is_best": is_best,
        "instructions": instructions,
    }


class GEPAOptimiser(BaseOptimiser):
    """Optimise the instructions of an extraction program with DSPy's GEPA."""

    name = OptimiserName.GEPA

    def optimise(
        self,
        student: Any,  # noqa: ANN401
        trainset: list[Any],
        valset: list[Any],
        *,
        task_lm: Any,  # noqa: ANN401
        log_dir: Path,
    ) -> OptimisationResult:
        """
        Run GEPA on the student program and return the compiled program and a report.

        Args:
            student: The program to optimise, built from the seed instructions.
            trainset: Labelled examples GEPA learns from.
            valset: Labelled examples GEPA selects candidates on.
            task_lm: The student LM, used while GEPA evaluates candidates.
            log_dir: Directory for GEPA's own logs.

        Returns:
            The compiled program, a json-serialisable report and the prompt history.

        """
        dspy = require_dspy()
        g = self.config.gepa
        reflection_lm = build_lm(
            g.reflection_provider,
            g.reflection_model,
            temperature=g.reflection_temperature,
            max_tokens=g.reflection_max_tokens,
            role="reflection",
        )
        recorder = _ProposalRecorder()
        gepa_kwargs: dict[str, Any] = {"callbacks": [recorder]}
        monitor = get_active_monitor()
        stoppers: list[Any] = []
        if monitor is not None and monitor.max_cost is not None:
            stoppers.append(monitor.stopper)
        if g.no_improvement_iterations is not None or g.score_threshold is not None:
            from gepa.utils.stop_condition import (  # noqa: PLC0415
                NoImprovementStopper,
                ScoreThresholdStopper,
            )

            if g.no_improvement_iterations is not None:
                stoppers.append(NoImprovementStopper(g.no_improvement_iterations))
            if g.score_threshold is not None:
                stoppers.append(ScoreThresholdStopper(g.score_threshold))
        if stoppers:
            gepa_kwargs["stop_callbacks"] = stoppers
        optimiser = dspy.GEPA(
            metric=get_metric(self.config.metric),
            auto=g.auto,
            max_full_evals=g.max_full_evals,
            max_metric_calls=g.max_metric_calls,
            reflection_minibatch_size=g.reflection_minibatch_size,
            candidate_selection_strategy=g.candidate_selection_strategy,
            reflection_lm=reflection_lm,
            use_merge=g.use_merge,
            num_threads=self.extraction_config.max_workers,
            log_dir=str(log_dir),
            track_stats=True,
            seed=self.config.seed,
            gepa_kwargs=gepa_kwargs,
        )
        with dspy.context(lm=task_lm):
            compiled = optimiser.compile(student, trainset=trainset, valset=valset)

        results = getattr(compiled, "detailed_results", None)
        best = getattr(results, "best_candidate", None)
        final_instructions = _render_instructions(predictor_instructions(compiled))
        report = {
            "optimiser": self.name.value,
            "n_train": len(trainset),
            "n_val": len(valset),
            "best_idx": getattr(results, "best_idx", None),
            "val_aggregate_scores": getattr(results, "val_aggregate_scores", None),
            "total_metric_calls": getattr(results, "total_metric_calls", None),
            "num_full_val_evals": getattr(results, "num_full_val_evals", None),
            # The candidate module is not json-serialisable, so keep its instructions.
            "best_candidate": (
                predictor_instructions(best) if best is not None else None
            ),
            "optimised_instructions": predictor_instructions(compiled),
        }
        prompt_history = build_prompt_history(
            results,
            seed_instructions=_render_instructions(predictor_instructions(student)),
            final_instructions=final_instructions,
            iteration_by_candidate=recorder.iteration_by_candidate,
            rejected=recorder.rejected,
        )
        return OptimisationResult(
            program=compiled,
            report=report,
            prompt_history=prompt_history,
        )
