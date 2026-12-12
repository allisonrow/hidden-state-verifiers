"""Learning curve on training cross-validation (a secondary, descriptive analysis).

The question is whether the verifiers were still improving with more training
problems, which tells us whether more training data would have helped. It uses
training labels only and is reported as descriptive.

For each of the five frozen outer folds, the verifiers are trained on a
seeded subsample of the other four folds' problems (a fixed fraction of each
subject's problems) and score the held-out fold. Fractions are 1/4, 1/2, 3/4,
and all, with five subsamples for each fraction below 1. Out-of-fold scores
are pooled across folds into the same ranking score as the tuning
(within-problem AUC over mixed problems, subjects weighted equally), for the
control verifier, the residual verifier, and their difference.

Two versions:

- Fixed (the default): each verifier keeps the setting
  the full-training tuning chose (``k`` and ``C``). A PCA size above a
  subsample's numerical rank is capped at the rank and recorded.
- Nested (``nested=True``): each subsample tunes its own setting by
  cross-validation over its own problems (the frozen folds other than the
  held-out one), then scores the held-out fold.

The nested version exists because the full-data point of the fixed version is
the tuning's selected maximum, and selecting the best of 13 or 65 grid points
on few mixed problems inflates it. On Qwen3-1.7B thinking (34 mixed problems),
under labels shuffled within problems, the grid average was about 0.50 but the
selected maximum was about 0.04 higher for the control and 0.07 higher for the
residual verifier. Only the full-data point
carries this selection, so the fixed curve's slope is biased upward at its end.
The nested version has no selected point.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from analysis import verifier

from analysis.pca import Standardizer, fold_scores
from analysis.verifier import Data, FoldCache, fit_final, fit_logistic, tune, tuning_score

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
REPEATS = 5
SEED = 20261129


def subsample(problems: list[str], strata: dict[str, object], fraction: float, rng: np.random.Generator) -> set[str]:
    """``fraction`` of each stratum's problems (rounded up), drawn without replacement."""

    by_stratum: dict[object, list[str]] = {}
    for problem in sorted(problems):
        by_stratum.setdefault(strata[problem], []).append(problem)
    chosen: set[str] = set()
    for stratum in sorted(by_stratum, key=str):
        members = by_stratum[stratum]
        size = min(len(members), max(1, math.ceil(fraction * len(members))))
        chosen.update(rng.choice(members, size=size, replace=False).tolist())
    return chosen


def _designs(data: Data, train: np.ndarray, validation: np.ndarray, k: int | None,
             cache: FoldCache | None = None):
    """Training and validation designs at PCA size ``k`` and the size used (capped at the rank).
    ``cache``, if given, holds this exact train/validation split's PCA scores (the full-data point)."""

    scaler = Standardizer().fit(data.control[train])
    design_train = scaler.transform(data.control[train])
    design_validation = scaler.transform(data.control[validation])
    k_used = None
    if k:
        if cache is not None and cache.residual_train.shape[1] >= min(k, cache.rank):
            k_used = min(k, cache.rank)
            train_scores, validation_scores = cache.residual_train[:, :k_used], cache.residual_validation[:, :k_used]
        else:
            if verifier.SOLVER == "torch":
                from analysis.pca import fold_scores_torch
                from analysis.torch_lbfgs import devices
                train_scores, validation_scores, rank = fold_scores_torch(data.residual, train, validation, k,
                                                                          devices()[0])
            else:
                train_scores, validation_scores, rank = fold_scores(data.residual, train, validation, k)
            k_used = train_scores.shape[1]
        design_train = np.hstack([design_train, train_scores])
        design_validation = np.hstack([design_validation, validation_scores])
    return design_train, design_validation, k_used


def _fit_and_score(data: Data, train: np.ndarray, validation: np.ndarray, c: float, k: int | None,
                   cache: FoldCache | None = None):
    design_train, design_validation, k_used = _designs(data, train, validation, k, cache)
    model = fit_logistic(design_train, data.labels[train], c)
    if model is None:
        return None, k_used
    return model.decision_function(design_validation), k_used


def _fit_all(tasks: list) -> list:
    """Fit (design_train, labels, design_validation, C) tasks; in parallel as the tuning's fits are."""

    if verifier.N_JOBS > 1 and len(tasks) > 1:
        with threadpool_limits(limits=int(verifier.FIT_THREADS)) if verifier.FIT_THREADS else contextlib.nullcontext():
            return Parallel(n_jobs=verifier.N_JOBS, backend=verifier.BACKEND)(
                delayed(verifier._fit_and_decide)(*task) for task in tasks)
    return [verifier._fit_and_decide(*task) for task in tasks]


def _tune_and_score(data: Data, folds: np.ndarray, train: np.ndarray, validation: np.ndarray, residual: bool,
                    fallback: tuple):
    """Nested version: tune on ``train`` only (its own frozen folds), refit, score ``validation``."""

    sub = Data(data.labels[train], data.problems[train], data.strata[train], data.control[train],
               None if data.residual is None else np.asarray(data.residual[train]))
    tuned = tune(sub, folds[train], residual=residual, fallback=fallback)
    fitted = fit_final(sub, tuned.k, tuned.c)
    values = fitted.score(data.control[validation],
                          np.asarray(data.residual[validation]) if tuned.k else None)
    return values, {"k": tuned.k, "c": tuned.c, "used_fallback": tuned.used_fallback}


def learning_curve(
    data: Data,
    folds: np.ndarray,
    control_setting: tuple[None, float],
    residual_setting: tuple[int, float],
    fractions=FRACTIONS,
    repeats: int = REPEATS,
    seed: int = SEED,
    nested: bool = False,
    caches: list[FoldCache] | None = None,
) -> dict:
    """``control_setting`` and ``residual_setting`` are the fixed settings, or the
    fallbacks for a fold without a mixed validation problem when ``nested``.
    ``caches`` (the tuning's fold caches) save the PCA at the full-data point."""

    strata = {p: s for p, s in zip(data.problems.tolist(), data.strata.tolist())}
    points = []
    for fraction in fractions:
        for repeat in range(1 if fraction >= 1 else repeats):
            scores = {"control": np.full(len(data.labels), np.nan), "residual": np.full(len(data.labels), np.nan)}
            sizes, capped, skipped, settings = [], [], [], []
            # Fixed version: the PCA runs fold by fold, then all ten fits run together.
            pending = []  # (fold, verifier, validation rows, task index or None, k used)
            tasks = []
            for fold in sorted(set(folds.tolist())):
                outer = folds != fold
                validation = np.flatnonzero(~outer)
                rng = np.random.default_rng([seed, int(fold), round(fraction * 1000), repeat])
                chosen = subsample(sorted(set(data.problems[outer].tolist())), strata, fraction, rng)
                train = np.flatnonzero(outer & np.isin(data.problems, list(chosen)))
                sizes.append(len(chosen))
                if len(set(data.labels[train].tolist())) < 2:
                    skipped.append(int(fold))
                    continue
                for name, (k, c) in (("control", control_setting), ("residual", residual_setting)):
                    if nested:
                        values, chosen_setting = _tune_and_score(data, folds, train, validation, name == "residual",
                                                                 (k, c))
                        settings.append({"fold": int(fold), "verifier": name, **chosen_setting})
                        pending.append((fold, name, validation, values, None))
                        continue
                    cache = None
                    if caches is not None and fraction >= 1:
                        cache = caches[sorted(set(folds.tolist())).index(fold)]
                        if not (np.array_equal(cache.train, train) and np.array_equal(cache.validation, validation)):
                            cache = None
                    design_train, design_validation, k_used = _designs(data, train, validation, k, cache)
                    tasks.append((design_train, data.labels[train], design_validation, c))
                    pending.append((fold, name, validation, len(tasks) - 1, k_used))
            results = _fit_all(tasks)
            for fold, name, validation, values, k_used in pending:
                if not nested:
                    values = results[values]
                    if name == "residual" and k_used != residual_setting[0]:
                        capped.append({"fold": int(fold), "k": k_used})
                if values is None:
                    skipped.append(f"{fold}:{name}")
                    continue
                scores[name][validation] = values
            rows = np.flatnonzero(~np.isnan(scores["control"]) & ~np.isnan(scores["residual"]))
            control = tuning_score(scores["control"], data, rows, data.labels) if len(rows) else None
            residual = tuning_score(scores["residual"], data, rows, data.labels) if len(rows) else None
            points.append({
                "fraction": fraction, "repeat": repeat,
                "training_problems_per_fold": float(np.mean(sizes)),
                "control": control, "residual": residual,
                "difference": None if control is None or residual is None else residual - control,
                "capped_pca": capped, "skipped": skipped, "nested_settings": settings,
            })
    summary = []
    for fraction in fractions:
        group = [p for p in points if p["fraction"] == fraction and p["difference"] is not None]
        if not group:
            summary.append({"fraction": fraction, "subsamples": 0})
            continue
        entry = {"fraction": fraction, "subsamples": len(group),
                 "training_problems_per_fold": group[0]["training_problems_per_fold"]}
        for key in ("control", "residual", "difference"):
            values = [p[key] for p in group]
            entry[key] = {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}
        summary.append(entry)
    return {
        "nested": nested,
        "settings": {"control": list(control_setting), "residual": list(residual_setting)},
        "fractions": list(fractions), "repeats": repeats, "seed": seed,
        "summary": summary, "points": points,
    }
