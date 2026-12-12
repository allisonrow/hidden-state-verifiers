"""Leakage guards in ``analysis.splits``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import splits  # noqa: E402
from analysis.common import ANALYSIS_FROZEN, load_assignments  # noqa: E402



def test_training_problems_exclude_duplicates_and_held_out_subject():
    problems = splits.training_problems("qwen3-4b-nonthinking")
    assert len(problems) == 209  # 210 minus the confirmed duplicate
    assert "math:geometry:train:00485:a9cee46308b7" not in problems
    held_out = splits.training_problems("qwen3-4b-nonthinking", held_out_subject="algebra")
    assert len(held_out) == 179
    assignments = load_assignments()
    assert all(assignments[p]["subject"] != "algebra" for p in held_out)
    assert all(assignments[p]["official_split"] == "train" for p in problems)


def test_thinking_fit_uses_only_named_blocks():
    with pytest.raises(ValueError, match="complete blocks"):
        splits.training_problems("qwen3-1.7b-thinking")
    problems = splits.training_problems("qwen3-1.7b-thinking", blocks=[0, 1])
    assignments = load_assignments()
    assert {assignments[p]["thinking_block"] for p in problems} == {0, 1}
    assert len(problems) == 14


def test_a_test_problem_is_refused():
    test_id = next(pid for pid, row in load_assignments().items() if row.get("official_split") == "test")
    with pytest.raises(splits.LeakageError, match="not a training problem"):
        splits.training_labels("qwen3-4b-nonthinking", [test_id])


def test_sealed_scores_stay_closed_without_a_pin(tmp_path):
    with pytest.raises(splits.LeakageError, match="stay closed"):
        splits.sealed_scores_path(frozen=tmp_path)
    (tmp_path / splits.SEALED_PIN).write_text(json.dumps({}))
    splits.sealed_scores_path(frozen=tmp_path)
    with pytest.raises(splits.LeakageError, match="pins no sealed manifest"):
        splits.allowed_sealed_manifest(frozen=tmp_path)


def test_diagnostic_rows_never_include_the_outer_fold():
    folds = {"a": 0, "b": 1, "c": 0, "d": 2}
    allowed = splits.diagnostic_training_rows(list(folds), 0, folds)
    assert allowed == ["b", "d"]
    splits.check_diagnostic_rows(allowed, 0, folds)
    with pytest.raises(splits.LeakageError, match="own outer fold"):
        splits.check_diagnostic_rows(["a", "b"], 0, folds)


def test_logic_fold_extension_keeps_assignments_and_groups():
    from analysis.folds import extend_logic_folds

    def puzzle(pid, houses, attributes, position, group):
        return {"problem_id": pid, "domain": "zebra", "houses": houses, "attributes": attributes,
                "order_position": position, "related_group": group}

    rows = [puzzle(f"o{i}", 3, 2, i, f"g{i}") for i in range(5)]
    original = {f"o{i}": (i + 2) % 5 for i in range(5)}
    rows += [puzzle("n0", 3, 2, 5, "g2"), puzzle("n1", 3, 2, 6, "new"), puzzle("n2", 4, 2, 0, "new")]
    folds, stats = extend_logic_folds(rows, original)
    assert all(folds[p] == f for p, f in original.items())
    assert folds["n0"] == original["o2"]  # joins its group's existing fold
    assert folds["n1"] == folds["n2"]  # a new group stays whole
    assert stats["new_puzzles"] == 3 and stats["new_puzzles_joining_an_assigned_group"] == 1
    with pytest.raises(ValueError):
        extend_logic_folds(rows + [puzzle("o9", 3, 2, 9, "g0")], {**original, "o9": (original["o0"] + 1) % 5})


def test_frozen_logic_fold_extension_matches_the_original_map():
    path = ANALYSIS_FROZEN / "folds-logic-extended.json"
    if not path.exists():
        pytest.skip("extended logic folds not written")
    extended = json.loads(path.read_text())["folds"]
    original = json.loads((ANALYSIS_FROZEN / "folds-logic.json").read_text())["folds"]
    assert len(extended) == 560 and all(extended[p] == f for p, f in original.items())
