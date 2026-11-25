"""
Optimiser metrics.

PLACEHOLDER: exact match per attribute. The real metric is designed later.
"""

from collections.abc import Callable
from typing import Any

from deet.optimisers.dspy_setup import require_dspy


def exact_match_metric(
    gold: Any,  # noqa: ANN401
    pred: Any,  # noqa: ANN401
    trace: Any = None,  # noqa: ANN401, ARG001
    pred_name: str | None = None,  # noqa: ARG001
    pred_trace: Any = None,  # noqa: ANN401, ARG001
) -> Any:  # noqa: ANN401
    """
    Score a prediction by exact match on each attribute, with textual feedback.

    Follows the GEPA feedback-metric signature. The score is the fraction of
    attributes predicted correctly.

    Args:
        gold: The labelled ``dspy.Example``.
        pred: The ``dspy.Prediction`` to score.
        trace: Unused. Required by the GEPA signature.
        pred_name: Unused. Required by the GEPA signature.
        pred_trace: Unused. Required by the GEPA signature.

    Returns:
        A ``dspy.Prediction`` with ``score`` and ``feedback``.

    """
    keys = [k for k in gold.labels().keys() if k.startswith("attribute_")]  # noqa: SIM118
    wrong = [k for k in keys if getattr(pred, k, None) != gold[k]]
    score = 1.0 - len(wrong) / len(keys) if keys else 0.0
    feedback = (
        "All attributes correct."
        if not wrong
        else "; ".join(
            f"{k}: predicted {getattr(pred, k, None)!r}, expected {gold[k]!r}"
            for k in wrong
        )
    )
    return require_dspy().Prediction(score=score, feedback=feedback)


METRIC_REGISTRY: dict[str, Callable[..., Any]] = {"exact_match": exact_match_metric}


def get_metric(name: str) -> Callable[..., Any]:
    """
    Look up a metric by name.

    Args:
        name: A key of ``METRIC_REGISTRY``.

    Returns:
        The metric function.

    Raises:
        ValueError: If the name is not registered.

    """
    if name not in METRIC_REGISTRY:
        msg = f"Unknown metric {name!r}. Valid names: {sorted(METRIC_REGISTRY)}"
        raise ValueError(msg)
    return METRIC_REGISTRY[name]
