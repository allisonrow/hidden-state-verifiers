"""The pairwise selection intervals reproduce the main evaluation's saved comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import evaluate, selection_pairwise  # noqa: E402


def _solutions(problems=40, n=8, grouped=False, seed=0):
    """MATH-like candidates (subject strata, one unit per problem) or logic-like ones (no strata, shared groups)."""

    rng = np.random.default_rng(seed)
    out = []
    for p in range(problems):
        stratum, unit = (None, f"g{p // 3}") if grouped else (f"s{p % 4}", f"p{p}")
        skill = rng.random()
        for i in range(n):
            correct = bool(rng.random() < skill)
            answer = [int(correct)] if correct else ([int(rng.integers(2, 4))] if i % 3 else None)
            out.append(evaluate.Solution(f"p{p}:{i}", f"p{p}", i, stratum, unit, correct, float(rng.normal()),
                                         answer, "math"))
    return out


@pytest.mark.parametrize("grouped", [False, True])
def test_reproduces_the_saved_residual_and_weighted_vote_intervals(grouped):
    solutions = _solutions(grouped=grouped)
    rng = np.random.default_rng(1)
    residual = {s.solution_id: float(s.correct) + float(rng.normal()) for s in solutions}
    control = {s.solution_id: float(rng.normal()) for s in solutions}
    saved = evaluate.compare(solutions, residual, control, ns=(1, 2, 4, 8), bootstrap_resamples=400)["selection"]["8"]
    report = selection_pairwise.pairwise(solutions, residual, control, resamples=400)
    check = selection_pairwise.reproduction(report, saved)
    assert check["passed"] and check["max_abs_difference"] == 0.0
    assert check["values_checked"] == 7 + 3 * 4 + 3 * 3  # accuracies, residual_minus, weighted comparisons


def _table(correct_sets, problems=400):
    """Per-problem correctness for hand-built rules: each rule is correct on a given set of problems."""

    table = {f"p{i:03d}": {rule: float(i in hits) for rule, hits in correct_sets.items()} for i in range(problems)}
    return table, {p: None for p in table}, {p: p for p in table}


def test_every_rule_sharing_the_top_accuracy_is_best_regardless_of_row_order():
    # A, B, and C are all right on 240 of 400 problems; C is identical to A. F is right on 220,
    # all of them problems A also gets, so A minus F is +0.05 with no problem favoring F and its
    # interval lies above 0.01. B disagrees with F on 180 problems, so B minus F is +0.05 with a
    # wide interval that reaches below 0.01. F is tied with B only, which makes it bold. D is far below.
    table, strata, units = _table({
        "A": set(range(240)), "B": set(range(140)) | set(range(240, 340)), "C": set(range(240)),
        "F": set(range(220)), "D": set(range(120)),
    })
    for order in (["A", "B", "C", "F", "D"], ["D", "F", "C", "B", "A"]):
        bold = selection_pairwise.bold_sets(table, strata, units, order)
        assert set(bold["best"]) == {"A", "B", "C"}
        assert set(bold["bold"]) == {"A", "B", "C", "F"}
        assert set(bold["alternative_not_used"]["zero_rule"]) == {"A", "B", "C", "F"}
        assert bold["best_minus"]["A"]["F"]["low"] > 0.01 >= bold["best_minus"]["B"]["F"]["low"]


def test_one_point_rule_and_zero_rule_on_one_sided_differences():
    # A is the only best rule. E loses to A on one problem, G on eight, D on 120, and none wins any.
    # E: interval [0, 0.0075], tied under both rules. G: interval [0.0075, 0.035], tied under the
    # one-point rule only. D: interval far above 0.01, tied under neither.
    table, strata, units = _table({"A": set(range(240)), "E": set(range(239)), "G": set(range(232)),
                                   "D": set(range(120))})
    bold = selection_pairwise.bold_sets(table, strata, units, ["A", "E", "G", "D"])
    assert bold["best"] == ["A"]
    assert bold["best_minus"]["A"]["E"]["low"] == 0.0
    assert 0 < bold["best_minus"]["A"]["G"]["low"] <= 0.01
    assert bold["bold"] == ["A", "E", "G"]
    assert bold["alternative_not_used"]["zero_rule"] == ["A", "E"]
