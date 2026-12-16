"""Tests for the optimisation token and cost monitor. No network, no dspy needed."""

import subprocess
import sys
import threading

from deet.optimisers.usage import (
    UsageMonitor,
    get_active_monitor,
    set_active_monitor,
)


class FakeLM:
    """Stand-in for dspy.LM: keeps a history like dspy does."""

    def __init__(self) -> None:
        """Start with an empty history."""
        self.history: list[dict] = []

    def update_history(self, entry: dict) -> None:
        """Store the entry, as dspy's base LM does."""
        self.history.append(entry)


def _entry(  # noqa: PLR0917
    model: str = "azure/gpt-5.6-luna",
    prompt: int = 100,
    completion: int = 10,
    cost: float | None = 0.001,
    reasoning: int = 0,
    cached: int = 0,
) -> dict:
    """Build a dspy-style history entry for a real (non cached) call."""
    return {
        "model": model,
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
        "cost": cost,
    }


def test_attach_records_usage_and_keeps_original_history():
    """A call through the attached LM is counted and still lands in the LM history."""
    monitor = UsageMonitor()
    lm = FakeLM()
    monitor.attach(lm, "student")

    lm.update_history(_entry(reasoning=4, cached=20))

    assert len(lm.history) == 1
    totals = monitor.to_dict()["totals"]["student"]
    assert totals["calls"] == 1
    assert totals["prompt_tokens"] == 100
    assert totals["completion_tokens"] == 10
    assert totals["reasoning_tokens"] == 4
    assert totals["cached_prompt_tokens"] == 20
    assert totals["cost"] == 0.001
    assert totals["unpriced_calls"] == 0


def test_cache_hit_with_empty_usage_is_ignored():
    """dspy reports an empty usage on cache hits, so they are not counted."""
    monitor = UsageMonitor()
    lm = FakeLM()
    monitor.attach(lm, "student")

    lm.update_history({"model": "azure/gpt-5.6-luna", "usage": {}, "cost": 0.5})

    assert monitor.total_cost() == 0
    assert monitor.to_dict()["totals"]["all"]["calls"] == 0


def test_missing_cost_counts_as_unpriced():
    """A call without a cost adds no cost but is flagged as unpriced."""
    monitor = UsageMonitor()
    lm = FakeLM()
    monitor.attach(lm, "reflection")

    lm.update_history(_entry(cost=None))

    totals = monitor.to_dict()["totals"]["reflection"]
    assert totals["calls"] == 1
    assert totals["unpriced_calls"] == 1
    assert totals["cost"] == 0


def test_roles_and_phases_are_kept_apart():
    """Student and reflection totals are separate, and phases split the same role."""
    monitor = UsageMonitor()
    student, reflection = FakeLM(), FakeLM()
    monitor.attach(student, "student")
    monitor.attach(reflection, "reflection")

    student.update_history(_entry(model="azure/gpt-5.6-luna", cost=0.001))
    reflection.update_history(_entry(model="azure/gpt-5.6-terra", cost=0.01))
    monitor.phase = "evaluate"
    student.update_history(_entry(model="azure/gpt-5.6-luna", cost=0.002))

    report = monitor.to_dict()
    assert report["models"] == {
        "student": "azure/gpt-5.6-luna",
        "reflection": "azure/gpt-5.6-terra",
    }
    assert report["by_phase_and_role"]["optimise"]["student"]["cost"] == 0.001
    assert report["by_phase_and_role"]["evaluate"]["student"]["cost"] == 0.002
    assert report["totals"]["student"]["cost"] == 0.003
    assert report["totals"]["reflection"]["cost"] == 0.01
    assert report["totals"]["all"]["calls"] == 3


def test_stopper_fires_at_the_limit_only():
    """The GEPA stopper returns True once the total cost reaches max_cost."""
    monitor = UsageMonitor(max_cost=0.01)
    lm = FakeLM()
    monitor.attach(lm, "student")

    assert monitor.stopper(None) is False
    lm.update_history(_entry(cost=0.005))
    assert monitor.stopper(None) is False
    lm.update_history(_entry(cost=0.005))
    assert monitor.stopper(None) is True
    assert monitor.stopped_by_cost is True
    assert monitor.to_dict()["stopped_by_cost"] is True


def test_stopper_never_fires_without_a_limit():
    """With no max_cost the stopper never stops the run."""
    monitor = UsageMonitor(max_cost=None)
    lm = FakeLM()
    monitor.attach(lm, "student")
    lm.update_history(_entry(cost=1000.0))

    assert monitor.stopper(None) is False


def test_recording_is_thread_safe():
    """Concurrent calls from several threads are all counted."""
    monitor = UsageMonitor(log_every=0)
    lm = FakeLM()
    monitor.attach(lm, "student")

    def worker() -> None:
        for _ in range(100):
            lm.update_history(_entry())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert monitor.to_dict()["totals"]["all"]["calls"] == 800


def test_active_monitor_round_trip():
    """set_active_monitor makes a monitor visible, and None clears it."""
    monitor = UsageMonitor()
    set_active_monitor(monitor)
    try:
        assert get_active_monitor() is monitor
    finally:
        set_active_monitor(None)
    assert get_active_monitor() is None


def test_usage_module_does_not_load_dspy():
    """Importing the monitor never loads dspy, so default deet behaviour holds."""
    code = "import sys\nimport deet.optimisers.usage\nprint('dspy' in sys.modules)\n"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "False"
