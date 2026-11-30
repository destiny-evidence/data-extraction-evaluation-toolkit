"""
Optimiser metrics.

PLACEHOLDER: exact match per attribute. The real metric is designed later.
"""

import importlib
import importlib.util
import shutil
from collections.abc import Callable
from pathlib import Path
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
    Look up a metric by registry name or by import path.

    Args:
        name: A key of ``METRIC_REGISTRY``, or an import path
            ``"package.module:function"``.

    Returns:
        The metric function.

    Raises:
        ValueError: If the name is not registered, the import path cannot be
            imported, the attribute is missing, or it is not callable.

    """
    if name in METRIC_REGISTRY:
        return METRIC_REGISTRY[name]
    if name.count(":") != 1:
        msg = f"Unknown metric {name!r}. Valid names: {sorted(METRIC_REGISTRY)}"
        raise ValueError(msg)
    module_path, attr = name.split(":")
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        msg = f"Cannot import metric module {module_path!r} from {name!r}: {exc}"
        raise ValueError(msg) from exc
    if not hasattr(module, attr):
        msg = f"Module {module_path!r} has no attribute {attr!r} (metric {name!r})."
        raise ValueError(msg)
    metric = getattr(module, attr)
    if not callable(metric):
        msg = f"Metric {name!r} is not callable."
        raise ValueError(msg)  # noqa: TRY004 (spec: ValueError for all lookup errors)
    return metric



def snapshot_metric(name: str, dest_dir: Path) -> list[Path]:
    """
    Copy the source of an import-path metric into ``dest_dir``.

    A metric module usually imports helpers from its package, so the whole
    package directory is copied (``*.py`` only, relative layout kept). A
    top-level module is copied alone. Registry metrics live in deet and are
    not copied.

    Args:
        name: A key of ``METRIC_REGISTRY``, or ``"package.module:function"``.
        dest_dir: Directory to copy into. Created if there is something to copy.

    Returns:
        The copied files in ``dest_dir``, empty for a registry metric.

    Raises:
        ValueError: If the module's source file cannot be located.

    """
    if name in METRIC_REGISTRY:
        return []
    module_path = name.split(":", maxsplit=1)[0]
    spec = importlib.util.find_spec(module_path)
    if spec is None or spec.origin is None:
        msg = f"Cannot locate the source of metric module {module_path!r}."
        raise ValueError(msg)
    origin = Path(spec.origin)
    if spec.parent:
        root = origin.parent
        sources = sorted(
            p for p in root.rglob("*.py") if "__pycache__" not in p.parts
        )
    else:
        root, sources = origin.parent, [origin]

    copied: list[Path] = []
    for source in sources:
        target = dest_dir / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(target)
    return copied
