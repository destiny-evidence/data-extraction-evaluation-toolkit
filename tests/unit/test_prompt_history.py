"""Prompt history rows built from GEPA results (no LM calls, no dspy needed)."""

from types import SimpleNamespace

from deet.optimisers.gepa import build_prompt_history


def _fake_results(best_idx: int = 2) -> SimpleNamespace:
    """Three accepted candidates: the seed, then two children of the seed."""
    return SimpleNamespace(
        candidates=[
            {"extract.predict": "SEED"},
            {"extract.predict": "CHILD ONE"},
            {"extract.predict": "CHILD TWO"},
        ],
        parents=[[None], [0], [0]],
        discovery_eval_counts=[0, 40, 90],
        val_aggregate_scores=[0.5, 0.6, 0.8],
        best_idx=best_idx,
    )


def test_rows_follow_candidate_order_with_seed_first():
    """Row order matches the candidate list, and row 0 is the seed."""
    rows = build_prompt_history(_fake_results(), "SEED", "CHILD TWO")

    assert [r["candidate_idx"] for r in rows] == [0, 1, 2]
    assert rows[0]["is_seed"] is True
    assert rows[0]["instructions"] == "SEED"
    assert rows[0]["parents"] == ""
    assert rows[1]["parents"] == "0"


def test_is_best_marks_best_idx():
    """Only the row at best_idx is marked as best."""
    rows = build_prompt_history(_fake_results(best_idx=2), "SEED", "CHILD TWO")
    assert [r["is_best"] for r in rows] == [False, False, True]


def test_scores_and_discovery_counts_are_taken_per_candidate():
    """Each row carries its own validation score and discovery count."""
    rows = build_prompt_history(_fake_results(), "SEED", "CHILD TWO")
    assert [r["val_aggregate_score"] for r in rows] == [0.5, 0.6, 0.8]
    assert [r["discovery_metric_calls"] for r in rows] == [0, 40, 90]


def test_missing_results_fall_back_to_seed_and_final_rows():
    """With no GEPA results, the history is the seed row and the final row."""
    rows = build_prompt_history(None, "SEED", "FINAL")

    assert len(rows) == 2
    assert rows[0]["is_seed"] is True
    assert rows[0]["instructions"] == "SEED"
    assert rows[1]["instructions"] == "FINAL"
    assert rows[1]["is_seed"] is False


def test_rejected_proposals_are_listed_as_not_accepted():
    """Rejected proposals appear as rows with accepted=False and their iteration."""
    rejected = [{"iteration": 4, "instructions": {"extract.predict": "REJECTED"}}]
    rows = build_prompt_history(
        _fake_results(),
        "SEED",
        "CHILD TWO",
        iteration_by_candidate={1: 2, 2: 3},
        rejected=rejected,
    )

    not_accepted = [r for r in rows if not r["accepted"]]
    assert len(not_accepted) == 1
    assert not_accepted[0]["iteration"] == 4
    assert not_accepted[0]["instructions"] == "REJECTED"
    assert rows[0]["is_seed"] is True
