"""Ranking, selection, and paired-bootstrap metrics.

Definitions follow ``docs/analysis-plan.md``:

- Within-problem AUC: every correct-incorrect pair scores 1 when the correct
  candidate is higher, 0.5 for a tie, 0 otherwise; only mixed problems count.
- MATH summaries average problems within each subject, then subjects equally,
  over the subjects that have an eligible problem. Logic (stratum ``None``)
  averages problems equally.
- The paired bootstrap resamples whole units within each stratum: MATH
  problems within subject, logic related-puzzle groups. Nothing is refit.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Mapping, Sequence

import numpy as np

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261129
PRACTICAL_THRESHOLD = 0.01


def within_problem_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Pairwise ranking accuracy for one problem, or ``None`` if it is not mixed."""

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    correct, incorrect = scores[labels], scores[~labels]
    if len(correct) == 0 or len(incorrect) == 0:
        return None
    diff = correct[:, None] - incorrect[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def ranking_summary(
    values: Mapping[str, float], strata: Mapping[str, Hashable | None]
) -> dict:
    """Equal-stratum mean of per-problem values; logic (stratum None) is a plain mean."""

    by_stratum: dict = defaultdict(list)
    for problem, value in values.items():
        by_stratum[strata[problem]].append(value)
    if not by_stratum:
        return {"value": None, "per_stratum": {}, "problems": 0}
    per_stratum = {s: float(np.mean(v)) for s, v in by_stratum.items()}
    if set(by_stratum) == {None}:
        value = per_stratum[None]
    else:
        value = float(np.mean(list(per_stratum.values())))
    return {
        "value": value,
        "per_stratum": {str(s): v for s, v in sorted(per_stratum.items(), key=lambda kv: str(kv[0]))},
        "problems": len(values),
        "problems_per_stratum": {str(s): len(v) for s, v in by_stratum.items()},
    }


def paired_bootstrap(
    difference: Mapping[str, float],
    strata: Mapping[str, Hashable | None],
    units: Mapping[str, Hashable],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """95% percentile interval for an equal-stratum mean of per-problem paired differences.

    ``difference`` maps each eligible problem to (method A - method B).
    ``units`` maps each problem to its resampling unit (the problem itself for
    MATH, the related-puzzle group for logic). Units are resampled with
    replacement within each stratum, with all their problems, and the
    equal-stratum mean is recomputed on every resample.
    """

    problems = sorted(difference)
    if not problems:
        return {"estimate": None, "low": None, "high": None}
    estimate = ranking_summary(difference, strata)["value"]
    rng = np.random.default_rng(seed)
    stratum_keys = sorted({strata[p] for p in problems}, key=str)
    # For each stratum: unit sums and unit sizes, so a resample is two gathers.
    totals = np.zeros((resamples, len(stratum_keys)))
    counts = np.zeros((resamples, len(stratum_keys)))
    for column, stratum in enumerate(stratum_keys):
        members: dict = defaultdict(list)
        for p in problems:
            if strata[p] == stratum:
                members[units[p]].append(difference[p])
        unit_ids = sorted(members, key=str)
        sums = np.array([sum(members[u]) for u in unit_ids])
        sizes = np.array([len(members[u]) for u in unit_ids])
        draws = rng.integers(0, len(unit_ids), size=(resamples, len(unit_ids)))
        totals[:, column] = sums[draws].sum(axis=1)
        counts[:, column] = sizes[draws].sum(axis=1)
    means = totals / counts
    if stratum_keys == [None]:
        statistic = means[:, 0]
    else:
        statistic = means.mean(axis=1)
    low, high = np.percentile(statistic, [2.5, 97.5])
    return {
        "estimate": estimate,
        "low": float(low),
        "high": float(high),
        "statistical_improvement": bool(low > 0),
        "practical_improvement": bool(low > PRACTICAL_THRESHOLD),
        "resamples": resamples,
        "seed": seed,
        "problems": len(problems),
    }
