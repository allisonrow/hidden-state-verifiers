"""Selection and comparison tables on synthetic candidates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import evaluate  # noqa: E402


def _solutions(problems=12, n=4, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for p in range(problems):
        correct = rng.random(n) < 0.5
        for i in range(n):
            out.append(evaluate.Solution(
                f"p{p}:{i}", f"p{p}", i, f"s{p % 3}", f"p{p}", bool(correct[i]),
                float(rng.normal()), [int(correct[i])] if i % 2 == 0 else None, "math",
            ))
    return out


def test_a_perfect_verifier_reaches_the_oracle():
    solutions = _solutions()
    perfect = {s.solution_id: float(s.correct) + 0.01 * s.sample_index for s in solutions}
    table = evaluate.selections(solutions, {"residual": perfect}, 4)
    assert all(row["residual"] == row["oracle"] for row in table.values())
    assert all(0 <= row["average"] <= 1 for row in table.values())


def test_nested_n_uses_only_the_first_candidates():
    solutions = _solutions()
    scores = {s.solution_id: -float(s.sample_index) for s in solutions}  # always picks index 0
    table = evaluate.selections(solutions, {"residual": scores}, 1)
    first = {s.problem_id: s.correct for s in solutions if s.sample_index == 0}
    assert all(row["residual"] == row["oracle"] == float(first[p]) for p, row in table.items())


def test_compare_reports_counts_and_all_four_baselines():
    solutions = _solutions(problems=30)
    perfect = {s.solution_id: float(s.correct) for s in solutions}
    rng = np.random.default_rng(1)
    noise = {s.solution_id: float(rng.normal()) for s in solutions}
    report = evaluate.compare(solutions, perfect, noise, ns=(1, 2, 4), bootstrap_resamples=300)
    mixed = sum(1 for p in {s.problem_id for s in solutions}
                if 0 < sum(s.correct for s in solutions if s.problem_id == p) < 4)
    assert report["ranking"]["mixed_problems"] == mixed
    assert report["ranking"]["residual"]["value"] == pytest.approx(1.0)
    assert set(report["selection"]["4"]["residual_minus"]) == {"average", "majority", "logprob", "control"}
    assert "residual_minus" not in report["selection"]["2"]


def test_contested_selection_and_the_share_identity():
    """Off contested problems every selector agrees, so overall gain = share x contested gain."""

    from analysis.voting import math_answer

    one, zero = math_answer(r"\boxed{1}", False, ""), math_answer(r"\boxed{0}", False, "")
    rng = np.random.default_rng(3)
    solutions = []
    for p in range(40):
        kind = p % 3  # 0: unanimous and correct, 1: unanimous and wrong, 2: split answers
        for i in range(4):
            answer = one if kind == 0 else zero if kind == 1 else (one if i % 2 else zero)
            correct = kind == 0 or (kind == 2 and i % 2 == 1)
            solutions.append(evaluate.Solution(f"p{p}:{i}", f"p{p}", i, "s", f"p{p}", correct,
                                               float(rng.normal()), answer, "math"))
    perfect = {s.solution_id: float(s.correct) for s in solutions}
    noise = {s.solution_id: float(rng.normal()) for s in solutions}
    report = evaluate.compare(solutions, perfect, noise, ns=(4,), bootstrap_resamples=300)
    entry = report["selection"]["4"]
    split = sum(1 for p in range(40) if p % 3 == 2)
    assert entry["contested"]["problems"] == split
    assert entry["contested"]["accuracy"]["residual"] == pytest.approx(1.0)
    share = entry["contested"]["share"]
    for baseline in ("average", "majority", "logprob", "control"):
        overall = entry["residual_minus"][baseline]["estimate"]
        within = entry["contested"]["residual_minus"][baseline]["estimate"]
        assert overall == pytest.approx(share * within)
    assert "h3_practical_against_all_four" in entry and "practical_against_all_four" in entry["contested"]


def test_verdicts_follow_the_proposal_threshold():
    assert evaluate.verdict({"low": 0.011, "high": 0.05}) == "beats"
    assert evaluate.verdict({"low": -0.02, "high": 0.009}) == "falls short"
    assert evaluate.verdict({"low": 0.002, "high": 0.03}) == "inconclusive"
    beats, short, open_ = {"low": 0.02, "high": 0.04}, {"low": -0.05, "high": -0.01}, {"low": 0.0, "high": 0.03}
    assert evaluate.h3_verdict({"a": beats, "b": beats, "c": beats, "d": beats}) == "supported"
    assert evaluate.h3_verdict({"a": beats, "b": short, "c": open_, "d": beats}) == "refuted"
    assert evaluate.h3_verdict({"a": beats, "b": open_, "c": beats, "d": beats}) == "inconclusive"


def test_weighted_selection_matches_an_independent_implementation():
    """Recompute the weighted vote from answers and scores without analysis.voting's group code."""

    import math

    rng = np.random.default_rng(7)
    solutions, scores = [], {}
    for p in range(60):
        answers = rng.integers(0, 3, size=8)
        key = int(rng.integers(0, 3))
        for i in range(8):
            abstain = rng.random() < 0.1
            text = "none" if abstain else rf"\boxed{{{answers[i]}}}"
            from analysis.voting import math_answer
            solutions.append(evaluate.Solution(f"p{p}:{i}", f"p{p}", i, f"s{p % 4}", f"p{p}",
                                               (not abstain) and int(answers[i]) == key, float(rng.normal()),
                                               math_answer(text, False, ""), "math"))
            scores[f"p{p}:{i}"] = float(rng.normal())
    table = evaluate.selections(solutions, {"residual": scores}, 8)
    for p, candidates in evaluate._problems(solutions).items():
        groups: dict = {}
        for c in candidates:
            if c.answer is not None:
                groups.setdefault(c.answer[0] if isinstance(c.answer, list) else str(c.answer), []).append(c)
        if not groups:
            chosen = max(candidates, key=lambda c: (scores[c.solution_id], -c.sample_index))
        else:
            def rank(members):
                return (sum(1 / (1 + math.exp(-scores[c.solution_id])) for c in members), len(members),
                        sum(c.mean_logprob for c in members) / len(members), -members[0].sample_index)
            best = max(groups.values(), key=rank)
            chosen = max(best, key=lambda c: (scores[c.solution_id], -c.sample_index))
        assert table[p]["residual_weighted"] == float(chosen.correct)


def test_compare_reports_weighted_voting_and_descriptives_at_the_primary_n():
    solutions = _solutions(problems=30, n=8)
    rng = np.random.default_rng(2)
    good = {s.solution_id: float(s.correct) + rng.normal(scale=0.5) for s in solutions}
    noise = {s.solution_id: float(rng.normal()) for s in solutions}
    report = evaluate.compare(solutions, good, noise, ns=(1, 2, 4, 8), bootstrap_resamples=200, primary_n=4)
    entry = report["selection"]["4"]
    assert set(entry["secondary_weighted_voting"]["comparisons"]) == {
        "residual_weighted_minus_majority", "residual_weighted_minus_control_weighted",
        "control_weighted_minus_majority"}
    assert entry["h3_verdict"] in {"supported", "refuted", "inconclusive"}
    assert "residual_minus" not in report["selection"]["8"]
    assert 0.5 < report["descriptive"]["residual"]["auroc"] <= 1.0
