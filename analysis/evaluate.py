"""Selection, ranking comparisons, and prediction tables (``docs/analysis-plan.md``).

Every table and figure is built from prediction rows: one row per (fit,
solution) with the verifier score. This module turns scored candidates into:

- ranking: per mixed problem, residual AUC minus control AUC, summarized with
  equal subject weighting and a paired bootstrap;
- selection at nested N (the first N sample indices): residual-verifier
  selection against average single-candidate accuracy, majority vote,
  mean-log-probability selection, and control-verifier selection, with
  Oracle@N reported alongside;
- the secondary verifier-weighted vote: plain majority vote,
  control-weighted vote, and residual-weighted vote on the same answer groups,
  reported apart from H3;
- descriptive solution-level AUROC, AUPRC, and Brier score, which no
  hypothesis uses.

Verdicts follow the submitted proposal: a method *beats* its comparison when
the whole 95% interval of the paired difference lies above 0.01, *falls short*
when it lies entirely below 0.01, and is otherwise inconclusive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Mapping, Sequence

import numpy as np

from analysis import voting
from analysis.metrics import PRACTICAL_THRESHOLD, paired_bootstrap, ranking_summary, within_problem_auc
from analysis.verifier import select_top


@dataclass(frozen=True)
class Solution:
    solution_id: str
    problem_id: str
    sample_index: int
    stratum: Hashable | None  # MATH subject, or None for logic and MathArena
    unit: Hashable  # bootstrap unit: the problem for MATH, the related group for logic
    correct: bool
    mean_logprob: float
    answer: Any  # key-free majority-vote answer, or None to abstain
    domain: str
    truncated: bool = False  # stopped at the token cap
    unparsable: bool = False  # the scorer's parse status was not "ok"


def _problems(solutions: Sequence[Solution]) -> dict[str, list[Solution]]:
    grouped: dict[str, list[Solution]] = {}
    for s in solutions:
        grouped.setdefault(s.problem_id, []).append(s)
    return {p: sorted(c, key=lambda s: s.sample_index) for p, c in grouped.items()}


def selections(
    solutions: Sequence[Solution], scores: Mapping[str, Mapping[str, float]], n: int
) -> dict[str, dict[str, float]]:
    """Per problem, the correctness of each method's choice among the first ``n`` candidates.

    ``scores`` maps a verifier name to solution scores. ``average`` is the
    fraction of the first ``n`` candidates that are correct; ``oracle`` is 1 if
    any is; ``contested`` is 1 if the candidates disagree (not a method). Each
    verifier also gets ``<name>_weighted``, its verifier-weighted vote.
    """

    result: dict[str, dict[str, float]] = {}
    for problem, candidates in _problems(solutions).items():
        first = [c for c in candidates if c.sample_index < n]
        if len(first) < n:
            raise ValueError(f"{problem} has {len(first)} of the first {n} candidates")
        row = {
            "average": float(np.mean([c.correct for c in first])),
            "oracle": float(any(c.correct for c in first)),
            "logprob": float(first[select_top([c.mean_logprob for c in first], [c.sample_index for c in first])].correct),
        }
        voters = [voting.Candidate(c.sample_index, c.mean_logprob, c.answer) for c in first]
        row["majority"] = float(first[voting.majority_vote(voters, first[0].domain)].correct)
        row["contested"] = float(voting.contested(voters, first[0].domain))
        for name, table in scores.items():
            values = [table[c.solution_id] for c in first]
            row[name] = float(first[select_top(values, [c.sample_index for c in first])].correct)
            row[f"{name}_weighted"] = float(first[voting.weighted_vote(voters, values, first[0].domain)].correct)
        result[problem] = row
    return result


def ranking_aucs(solutions: Sequence[Solution], scores: Mapping[str, float]) -> dict[str, float]:
    return {
        problem: auc
        for problem, candidates in _problems(solutions).items()
        if (auc := within_problem_auc([scores[c.solution_id] for c in candidates],
                                      [c.correct for c in candidates])) is not None
    }


def verdict(interval: Mapping[str, Any]) -> str:
    """``beats``, ``falls short``, or ``inconclusive`` under the proposal's 0.01 rule."""

    if interval.get("low") is None:
        return "unavailable"
    if interval["low"] > PRACTICAL_THRESHOLD:
        return "beats"
    if interval["high"] < PRACTICAL_THRESHOLD:
        return "falls short"
    return "inconclusive"


def h3_verdict(residual_minus: Mapping[str, Mapping[str, Any]]) -> str:
    """H3 is supported if residual selection beats all four baselines and refuted if it falls short of any."""

    verdicts = [verdict(v) for v in residual_minus.values()]
    if "unavailable" in verdicts:
        return "unavailable"
    if "falls short" in verdicts:
        return "refuted"
    if all(v == "beats" for v in verdicts):
        return "supported"
    return "inconclusive"


def descriptive(solutions: Sequence[Solution], scores: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Solution-level AUROC, AUPRC, and Brier score of sigmoid(score); descriptive only."""

    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.array([s.correct for s in solutions], dtype=int)
    out: dict[str, Any] = {"solutions": len(labels), "correct": int(labels.sum())}
    for name, table in scores.items():
        values = np.array([table[s.solution_id] for s in solutions], dtype=np.float64)
        probability = np.array([voting.sigmoid(v) for v in values])
        both = 0 < labels.sum() < len(labels)
        out[name] = {
            "auroc": float(roc_auc_score(labels, values)) if both else None,
            "auprc": float(average_precision_score(labels, values)) if both else None,
            "brier": float(np.mean((probability - labels) ** 2)) if len(labels) else None,
        }
    return out


def ranking_comparison(
    solutions: Sequence[Solution], residual: Mapping[str, float], control: Mapping[str, float],
    bootstrap_resamples: int | None = None,
) -> dict[str, Any]:
    """Ranking only, for subsets where selection is undefined (the sensitivity analysis)."""

    extra = {} if bootstrap_resamples is None else {"resamples": bootstrap_resamples}
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    residual_auc, control_auc = ranking_aucs(solutions, residual), ranking_aucs(solutions, control)
    difference = {p: residual_auc[p] - control_auc[p] for p in residual_auc}
    interval = paired_bootstrap(difference, strata, units, **extra)
    return {
        "problems": len(strata),
        "mixed_problems": len(difference),
        "residual": ranking_summary(residual_auc, strata),
        "control": ranking_summary(control_auc, strata),
        "difference": interval,
        "verdict": verdict(interval),
        "missing_strata": sorted({str(s) for s in strata.values()} - {str(strata[p]) for p in difference}),
    }


def compare(
    solutions: Sequence[Solution],
    residual: Mapping[str, float],
    control: Mapping[str, float],
    ns: Sequence[int] = (1, 2, 4, 8),
    bootstrap_resamples: int | None = None,
    primary_n: int | None = None,
) -> dict:
    """The primary comparisons for one evaluation set.

    Paired intervals are computed at ``primary_n`` (default: the largest N),
    which is 8 for every hypothesis test. Panel curves pass larger N values
    and keep ``primary_n`` at 8 so their larger-N points stay descriptive.
    """

    extra = {} if bootstrap_resamples is None else {"resamples": bootstrap_resamples}
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    ranking = ranking_comparison(solutions, residual, control, bootstrap_resamples)
    report: dict[str, Any] = {
        "problems": len(strata),
        "ranking": {key: ranking[key] for key in ("mixed_problems", "residual", "control", "difference",
                                                  "verdict", "missing_strata")},
        "descriptive": descriptive(solutions, {"residual": residual, "control": control}),
        "selection": {},
    }
    primary = max(ns) if primary_n is None else primary_n
    for n in ns:
        table = selections(solutions, {"residual": residual, "control": control}, n)
        entry = _selection_entry(table, strata, units, n == primary, extra)
        if "practical_against_all_four" in entry:  # the confirmatory H3 test is on all problems
            entry["h3_practical_against_all_four"] = entry.pop("practical_against_all_four")
            entry["h3_verdict"] = h3_verdict(entry["residual_minus"])
            entry["secondary_weighted_voting"] = _weighted_entry(table, strata, units, extra)
        contested_table = {p: row for p, row in table.items() if row["contested"]}
        contested_entry: dict[str, Any] = {
            "problems": len(contested_table),
            "share": len(contested_table) / len(table) if table else None,
            "missing_strata": sorted({str(strata[p]) for p in table} - {str(strata[p]) for p in contested_table}),
        }
        if contested_table:
            contested_entry.update(_selection_entry(contested_table, strata, units, n == primary, extra))
        entry["contested"] = contested_entry
        report["selection"][str(n)] = entry
    return report


METHODS = ("residual", "control", "majority", "logprob", "average", "oracle", "residual_weighted",
           "control_weighted")
BASELINES = ("average", "majority", "logprob", "control")
# The secondary verifier-weighted vote comparison (docs/analysis-plan.md).
WEIGHTED_COMPARISONS = (
    ("residual_weighted", "majority"),
    ("residual_weighted", "control_weighted"),
    ("control_weighted", "majority"),
)


def _accuracy(table, strata) -> dict[str, float]:
    return {method: ranking_summary({p: row[method] for p, row in table.items()}, strata)["value"]
            for method in METHODS}


def _selection_entry(table, strata, units, paired: bool, extra) -> dict[str, Any]:
    entry: dict[str, Any] = {"accuracy": _accuracy(table, strata)}
    if paired:
        entry["residual_minus"] = {
            baseline: paired_bootstrap(
                {p: row["residual"] - row[baseline] for p, row in table.items()}, strata, units, **extra
            )
            for baseline in BASELINES
        }
        entry["practical_against_all_four"] = all(
            v["practical_improvement"] for v in entry["residual_minus"].values()
        )
    return entry


def _weighted_entry(table, strata, units, extra) -> dict[str, Any]:
    comparisons = {}
    for left, right in WEIGHTED_COMPARISONS:
        interval = paired_bootstrap({p: row[left] - row[right] for p, row in table.items()}, strata, units, **extra)
        comparisons[f"{left}_minus_{right}"] = {**interval, "verdict": verdict(interval)}
    return {
        "accuracy": {m: ranking_summary({p: row[m] for p, row in table.items()}, strata)["value"]
                     for m in ("majority", "control_weighted", "residual_weighted")},
        "comparisons": comparisons,
    }
