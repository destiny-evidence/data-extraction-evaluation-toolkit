"""Token and cost monitor for the LMs used in a prompt optimisation run."""

import threading
from collections import defaultdict
from typing import Any

from loguru import logger

_COUNTERS = (
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_prompt_tokens",
    "cost",
    "unpriced_calls",
)


def _empty() -> dict[str, Any]:
    """Return zeroed counters."""
    return dict.fromkeys(_COUNTERS, 0)


class UsageMonitor:
    """
    Accumulate tokens and cost per (phase, role) from dspy LM calls.

    Attach it to an LM with ``attach``. Calls served from dspy's cache (empty
    ``usage``) are skipped, so only real spend is counted.
    """

    def __init__(self, max_cost: float | None = None, log_every: int = 25) -> None:
        """Create a monitor. ``max_cost`` (USD) is enforced by ``stopper``."""
        self.max_cost = max_cost
        self.log_every = log_every
        self.phase = "optimise"
        self.stopped_by_cost = False
        self.models: dict[str, str] = {}
        self._totals: dict[tuple[str, str], dict[str, Any]] = defaultdict(_empty)
        self._lock = threading.Lock()
        self._n_calls = 0

    def attach(self, lm: Any, role: str) -> None:  # noqa: ANN401
        """Record every call of ``lm`` under ``role`` (e.g. "student", "reflection")."""
        original = type(lm).update_history

        def update_history(entry: Any) -> None:  # noqa: ANN401
            self.record(role, entry)
            original(lm, entry)

        lm.update_history = update_history

    def record(self, role: str, entry: dict[str, Any]) -> None:
        """Add one dspy history entry to the totals (no-op for cache hits)."""
        usage = entry.get("usage") or {}
        if not usage:
            return
        cost = entry.get("cost")
        prompt_details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        with self._lock:
            totals = self._totals[(self.phase, role)]
            totals["calls"] += 1
            totals["prompt_tokens"] += usage.get("prompt_tokens") or 0
            totals["completion_tokens"] += usage.get("completion_tokens") or 0
            totals["reasoning_tokens"] += (
                completion_details.get("reasoning_tokens") or 0
            )
            totals["cached_prompt_tokens"] += prompt_details.get("cached_tokens") or 0
            if cost is None:
                totals["unpriced_calls"] += 1
            else:
                totals["cost"] += cost
            if entry.get("model"):
                self.models[role] = entry["model"]
            self._n_calls += 1
            log_now = self.log_every > 0 and self._n_calls % self.log_every == 0
        if log_now:
            logger.info(self.summary_line())

    def total_cost(self) -> float:
        """Return the cost over all phases and roles, in USD."""
        with self._lock:
            return sum(t["cost"] for t in self._totals.values())

    def stopper(self, gepa_state: Any) -> bool:  # noqa: ANN401
        """GEPA stop callback: True once ``max_cost`` is reached."""
        if self.max_cost is not None and self.total_cost() >= self.max_cost:
            if not self.stopped_by_cost:
                logger.warning("Stopping GEPA: cost limit ${} reached.", self.max_cost)
            self.stopped_by_cost = True
            return True
        return False

    def summary_line(self) -> str:
        """Return a one line running total per role."""
        parts = [
            f"{role}: {t['calls']} calls,"
            f" {t['prompt_tokens']}+{t['completion_tokens']} tok, ${t['cost']:.4f}"
            for role, t in self._by_role().items()
        ]
        return "Token usage | " + " | ".join(parts)

    def _by_role(self) -> dict[str, dict[str, Any]]:
        """Sum the totals over phases, per role."""
        with self._lock:
            out: dict[str, dict[str, Any]] = {}
            for (_, role), t in self._totals.items():
                acc = out.setdefault(role, _empty())
                for name in _COUNTERS:
                    acc[name] += t[name]
            return out

    def to_dict(self) -> dict[str, Any]:
        """Return a json-serialisable report."""
        by_role = self._by_role()
        everything = _empty()
        for t in by_role.values():
            for name in _COUNTERS:
                everything[name] += t[name]
        with self._lock:
            by_phase: dict[str, dict[str, Any]] = {}
            for (phase, role), t in self._totals.items():
                by_phase.setdefault(phase, {})[role] = dict(t)
        return {
            "currency": "USD",
            "cost_source": "response cost from litellm via dspy (litellm price map)",
            "max_cost": self.max_cost,
            "stopped_by_cost": self.stopped_by_cost,
            "models": dict(self.models),
            "by_phase_and_role": by_phase,
            "totals": {**by_role, "all": everything},
        }


_ACTIVE: UsageMonitor | None = None


def set_active_monitor(monitor: UsageMonitor | None) -> None:
    """Set (or clear, with ``None``) the monitor that ``build_lm`` attaches LMs to."""
    global _ACTIVE  # noqa: PLW0603
    _ACTIVE = monitor


def get_active_monitor() -> UsageMonitor | None:
    """Return the active monitor, or ``None`` outside an optimisation run."""
    return _ACTIVE
