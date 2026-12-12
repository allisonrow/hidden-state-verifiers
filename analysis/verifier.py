"""Control and residual-state verifiers: tuning, final fit, and folded weights.

Rules are in ``docs/analysis-plan.md``. In brief:

- Control columns are standardized on the training rows; both verifiers use
  them identically.
- The residual verifier adds exact-PCA components of the standardized residual
  block, each scaled to unit training variance.
- Logistic regression: L2, unpenalized intercept (lbfgs), unweighted rows,
  ``max_iter`` 5,000, ``tol`` 1e-6, one retry at 20,000 iterations.
- Tuning picks the grid point with the best out-of-fold within-problem ranking
  score; ties go to fewer components, then stronger penalty (smaller C).
- The residual verifier's PCA sizes are every power of two from 16 below the
  folds' numerical-rank cap. A C winner on a grid edge that beats its inside
  neighbor extends the grid by three half-decade steps, at most twice per
  direction.
- A fold whose training rows hold one class is skipped. If no fold has a mixed
  validation problem, the predeclared fallback setting is used.

Every function receives row indices into arrays the caller built from a
training set that ``analysis.splits`` has already checked, so nothing here can
reach evaluation rows on its own.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from analysis.metrics import ranking_summary, within_problem_auc
from analysis.pca import ExactPCA, Standardizer, fold_scores

PCA_GRID = (16, 32, 64, 128, 256)
# Residual tuning searches every power of two from 16 up to the folds'
# numerical-rank cap from the start ("full"). The alternative rule ("edge")
# starts at PCA_GRID and doubles only when the largest size wins and beats its
# neighbor, so a near-tie at 256 can stop the search early.
PCA_SEARCH = "full"


def full_pca_sizes(rank_cap: int) -> list[int]:
    """Every power of two from 16 below ``rank_cap``."""

    sizes, k = [], 16
    while k < rank_cap:
        sizes.append(k)
        k *= 2
    return sizes
C_GRID = tuple(float(c) for c in np.logspace(-4, 2, 13))
HALF_DECADE = 10 ** 0.5
MAX_ITER, RETRY_ITER, TOL = 5_000, 20_000, 1e-6
MAX_C_EXTENSIONS = 2


@dataclass
class Data:
    """One configuration's training rows, aligned by row index."""

    labels: np.ndarray  # 0/1 per candidate
    problems: np.ndarray  # problem ID per candidate
    strata: np.ndarray  # MATH subject per candidate, or None for logic
    control: np.ndarray  # n x p control features
    residual: np.ndarray | None = None  # n x d residual block (may be a memory map)


# Threads for each logistic fit, if set. On Kaggle's 4-vCPU machines a fit of
# a few hundred rows runs about 3 times slower at 4 BLAS threads than at 1,
# while the PCA products run twice as fast at 4, so Kaggle sessions limit only
# the fits. Unset on the local machine.
FIT_THREADS = os.environ.get("DLS_FIT_THREADS")
# "sklearn" (scikit-learn's lbfgs, one fit at a time), "batched"
# (analysis.batched_lbfgs: the same objective and stopping rules, all C values
# of one design solved together), or "torch" (analysis.torch_lbfgs: the same
# algorithm on GPUs in float64, one C at a time, folds split across GPUs).
# Results from different solvers are kept apart: the solver is part of every
# saved point's key and tuning record.
SOLVER = os.environ.get("DLS_SOLVER", "sklearn")


def fit_logistic(features: np.ndarray, labels: np.ndarray, c: float) -> LogisticRegression | None:
    """Fit one grid point; ``None`` if it fails to converge after the retry."""

    if SOLVER in ("batched", "torch"):
        if SOLVER == "torch":
            import torch
            from analysis.torch_lbfgs import devices, fit_one
            device = devices()[0]
            fit = fit_one(torch.as_tensor(np.asarray(features, dtype=np.float64), device=device),
                          torch.as_tensor(np.asarray(labels, dtype=np.float64), device=device), c, TOL, RETRY_ITER)
        else:
            from analysis.batched_lbfgs import fit_many
            fit = fit_many(features, labels, [c], tol=TOL, max_iter=RETRY_ITER)[0]
        if fit is None:
            return None
        return _BatchedModel(fit)

    limit = threadpool_limits(limits=int(FIT_THREADS)) if FIT_THREADS else contextlib.nullcontext()
    with limit:
        return _fit_logistic(features, labels, c)


def _fit_logistic(features: np.ndarray, labels: np.ndarray, c: float) -> LogisticRegression | None:
    for iterations in (MAX_ITER, RETRY_ITER):
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=iterations, tol=TOL)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                model.fit(features, labels)
                return model
            except ConvergenceWarning:
                continue
    return None


class _BatchedModel:
    """The parts of a fitted ``LogisticRegression`` the analysis reads."""

    def __init__(self, fit):
        self.coef_ = fit.coef[None, :]
        self.intercept_ = np.array([fit.intercept])
        self.n_iter_ = np.array([fit.n_iter])
        self._fit = fit

    def decision_function(self, features):
        return self._fit.decision_function(features)


@dataclass
class FoldCache:
    """Label-free preprocessing for one fold, reused across the whole grid.

    Only the component scores are kept, never the PCA basis (a Qwen3-4B basis
    at 4,096 components is 12 GB per fold). The residual scores can be saved
    and reloaded (``save_caches``, ``load_caches``), so the PCA runs once per
    training pool and later sessions start fitting at once.
    """

    train: np.ndarray
    validation: np.ndarray
    control_train: np.ndarray
    control_validation: np.ndarray
    rank: int = 0
    residual_train: np.ndarray | None = None
    residual_validation: np.ndarray | None = None
    _device_index: int = 0  # which GPU computes this fold's PCA (torch solver)

    def fit_residual(self, source: np.ndarray, max_components: int | str) -> None:
        """``max_components="full"`` keeps every power-of-two PCA size below this fold's rank."""

        limit = None if max_components == "full" else max_components
        if SOLVER == "torch":
            from analysis.pca import fold_scores_torch
            from analysis.torch_lbfgs import devices
            train, validation, self.rank = fold_scores_torch(source, self.train, self.validation, limit,
                                                             devices()[self._device_index % len(devices())])
        else:
            train, validation, self.rank = fold_scores(source, self.train, self.validation, limit)
        if max_components == "full":
            keep = max(full_pca_sizes(self.rank), default=0)
            train, validation = train[:, :keep], validation[:, :keep]
        self.residual_train, self.residual_validation = train, validation


def _control_cache(data: Data, train: np.ndarray, validation: np.ndarray) -> FoldCache:
    scaler = Standardizer().fit(data.control[train])
    return FoldCache(train, validation, scaler.transform(data.control[train]),
                     scaler.transform(data.control[validation]))


def _fold_rows(folds: np.ndarray):
    for fold in sorted(set(folds.tolist())):
        yield fold, np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)


def prepare_folds(data: Data, folds: np.ndarray, max_components: int | str | None) -> list[FoldCache]:
    caches = [_control_cache(data, train, validation) for _, train, validation in _fold_rows(folds)]
    if max_components is None or data.residual is None:
        return caches

    def one(i):
        started = time.perf_counter()
        caches[i]._device_index = i
        caches[i].fit_residual(data.residual, max_components)
        print(json.dumps({"fold_pca": i, "rank": caches[i].rank, "components": caches[i].residual_train.shape[1],
                          "seconds": round(time.perf_counter() - started, 1)}), flush=True)

    if SOLVER == "torch":  # one fold per GPU at a time
        from concurrent.futures import ThreadPoolExecutor
        from analysis.torch_lbfgs import devices
        with ThreadPoolExecutor(len(devices())) as pool:
            list(pool.map(one, range(len(caches))))
    else:
        for i in range(len(caches)):
            one(i)
    return caches


def save_caches(directory: Path, caches: list[FoldCache], key: dict) -> None:
    """Save each fold's residual scores; ``key`` identifies the training pool and folds."""

    directory.mkdir(parents=True, exist_ok=True)
    for i, cache in enumerate(caches):
        target = directory / f"fold-{i}.npz"
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as handle:
            np.savez(handle, train=cache.train, validation=cache.validation, rank=np.array(cache.rank),
                     residual_train=cache.residual_train, residual_validation=cache.residual_validation)
        os.replace(handle.name, target)
    (directory / "key.json").write_text(json.dumps({**key, "folds": len(caches)}, indent=1, sort_keys=True))


def load_caches(directory: Path, data: Data, folds: np.ndarray, key: dict) -> list[FoldCache] | None:
    """Saved fold caches for this pool and folds, with control columns rebuilt; ``None`` if absent."""

    key_path = directory / "key.json"
    if not key_path.exists():
        return None
    saved = json.loads(key_path.read_text())
    if saved != {**key, "folds": len(set(folds.tolist()))}:
        raise ValueError(f"{directory} holds fold caches of a different training pool or folds; move it aside")
    caches = []
    for i, (_, train, validation) in enumerate(_fold_rows(folds)):
        with np.load(directory / f"fold-{i}.npz") as archive:
            if not (np.array_equal(archive["train"], train) and np.array_equal(archive["validation"], validation)):
                raise ValueError(f"{directory}/fold-{i}.npz has different rows")
            cache = _control_cache(data, train, validation)
            cache.rank = int(archive["rank"])
            cache.residual_train = archive["residual_train"]
            cache.residual_validation = archive["residual_validation"]
        caches.append(cache)
    return caches


def _design(cache: FoldCache, k: int | None, validation: bool) -> np.ndarray:
    control = cache.control_validation if validation else cache.control_train
    if not k:
        return control
    residual = cache.residual_validation if validation else cache.residual_train
    return np.hstack([control, residual[:, :k]])


def tuning_score(scores: np.ndarray, data: Data, rows: np.ndarray, labels: np.ndarray) -> float | None:
    """Out-of-fold ranking score over mixed validation problems, or ``None`` if none is mixed.

    ``labels`` are the labels being tuned on, which differ from ``data.labels``
    in a shuffled-label repeat.
    """

    by_problem: dict[str, list[int]] = {}
    for row in rows:
        by_problem.setdefault(data.problems[row], []).append(row)
    aucs, strata = {}, {}
    for problem, members in by_problem.items():
        value = within_problem_auc(scores[members], labels[members])
        if value is not None:
            aucs[problem] = value
            strata[problem] = data.strata[members[0]]
    if not aucs:
        return None
    return ranking_summary(aucs, strata)["value"]


@dataclass
class TuningResult:
    k: int | None
    c: float
    score: float | None
    used_fallback: bool
    grid_scores: dict = field(default_factory=dict)
    skipped_folds: list = field(default_factory=list)
    excluded_points: list = field(default_factory=list)
    extensions: list = field(default_factory=list)


N_JOBS = int(os.environ.get("DLS_N_JOBS", "1"))  # parallel fits give little speedup
BACKEND = os.environ.get("DLS_BACKEND", "loky")


def _fit_and_decide(design_train, labels_train, design_validation, c):
    model = fit_logistic(design_train, labels_train, c)
    return None if model is None else model.decision_function(design_validation)


class PointStore:
    """Out-of-fold decision values of each scored grid point, one file per point.

    A point is written as soon as all its folds are fitted and is never
    rewritten, so a stopped session loses at most the PCA size it was working
    on, and points scored in separate sessions combine into one tuning. The
    directory's ``key.json`` names the training pool, folds, and labels the
    points were scored on; a different key raises instead of mixing them.
    """

    def __init__(self, directory: Path, key: dict):
        self.directory = Path(directory)
        self.key = key

    @staticmethod
    def _name(point) -> str:
        k, c = point
        return f"{'control' if k is None else f'k{k}'}-c{float(c)!r}"

    @staticmethod
    def _point(name: str):
        k_part, c_part = name.split("-c", 1)
        return (None if k_part == "control" else int(k_part[1:]), float(c_part))

    def _check_key(self) -> None:
        path = self.directory / "key.json"
        if path.exists():
            if json.loads(path.read_text()) != self.key:
                raise ValueError(f"{self.directory} holds points of a different pool, folds, or labels; move it aside")
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.key, indent=1, sort_keys=True))

    def load(self) -> dict:
        if not self.directory.exists():
            return {}
        self._check_key()
        done = {}
        for path in sorted(self.directory.glob("*.npy")):
            done[self._point(path.stem)] = np.load(path)
        for path in sorted(self.directory.glob("*.failed")):
            done[self._point(path.stem)] = None
        return done

    def save(self, point, scores: np.ndarray | None) -> None:
        self._check_key()
        name = self._name(point)
        if scores is None:
            (self.directory / f"{name}.failed").write_text("")
            return
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".npy", delete=False) as handle:
            np.save(handle, scores)
        os.replace(handle.name, self.directory / f"{name}.npy")


def _evaluate_points(data, caches, points, labels, done, store: PointStore | None = None):
    """Out-of-fold scores for new grid points; a point failing in any fold is excluded.

    Fits can run in parallel (``DLS_N_JOBS`` workers, default 1; ``DLS_BACKEND``), one PCA
    size at a time so only that size's design matrices exist. Each fit is the
    same as a serial one, so results do not depend on the number of workers.
    Each finished point goes to ``store`` at once.
    """

    pending = [point for point in points if point not in done]
    # threadpoolctl limits are process-wide, so with the threading backend the
    # per-fit limit is also held around the whole loop: a fit finishing in one
    # thread must not restore full BLAS threads under the others.
    limit = FIT_THREADS and SOLVER == "sklearn"  # the other solvers use every thread (or a GPU)
    with threadpool_limits(limits=int(FIT_THREADS)) if limit else contextlib.nullcontext():
        _evaluate_pending(data, caches, pending, labels, done, store)
    return done


def _evaluate_pending(data, caches, pending, labels, done, store):
    for k in sorted({k for k, _ in pending}, key=lambda value: value or 0):
        started = time.perf_counter()
        cs = [c for kk, c in pending if kk == k]
        usable = [cache for cache in caches if len(set(labels[cache.train].tolist())) >= 2]
        designs = [(_design(cache, k, False), labels[cache.train], _design(cache, k, True)) for cache in usable]
        tasks = [(c, i) for c in cs for i in range(len(usable))]
        if SOLVER == "torch":
            # One thread per GPU; each fold's design stays on its GPU across all C values.
            from concurrent.futures import ThreadPoolExecutor
            from analysis.torch_lbfgs import devices, fit_grid
            gpus = devices()
            def fold_job(i):
                design_train, labels_train, design_validation = designs[i]
                return fit_grid(design_train, labels_train, design_validation, cs, gpus[i % len(gpus)], TOL, RETRY_ITER)
            with ThreadPoolExecutor(len(gpus)) as pool:
                per_fold = list(pool.map(fold_job, range(len(designs))))
            results = [per_fold[i][cs.index(c)] for c, i in tasks]
        elif SOLVER == "batched":
            from analysis.batched_lbfgs import fit_many
            results = [None] * len(tasks)
            for i, (design_train, labels_train, design_validation) in enumerate(designs):
                fits = fit_many(design_train, labels_train, cs, tol=TOL, max_iter=RETRY_ITER)
                for c, fit in zip(cs, fits):
                    results[tasks.index((c, i))] = None if fit is None else fit.decision_function(design_validation)
        elif N_JOBS > 1 and len(tasks) > 1:
            results = Parallel(n_jobs=N_JOBS, backend=BACKEND)(
                delayed(_fit_and_decide)(*designs[i], c) for c, i in tasks
            )
        else:
            results = [_fit_and_decide(*designs[i], c) for c, i in tasks]
        by_point: dict = {}
        for (c, i), values in zip(tasks, results):
            by_point.setdefault(c, []).append((usable[i], values))
        for c in cs:
            scores = np.full(len(labels), np.nan)
            failed = False
            for cache, values in by_point.get(c, []):
                if values is None:
                    failed = True
                    break
                scores[cache.validation] = values
            done[(k, c)] = None if failed else scores
            if store is not None:
                store.save((k, c), done[(k, c)])
        print(json.dumps({"scored_k": k, "points": len(cs), "fits": len(tasks), "workers": N_JOBS, "solver": SOLVER,
                          "seconds": round(time.perf_counter() - started, 1)}), flush=True)


def grid_sizes(caches: list[FoldCache], labels: np.ndarray, residual: bool, pca_search: str = PCA_SEARCH) -> list:
    """The PCA sizes the tuning starts from: every power of two below the rank cap
    ("full"), the starting grid ("edge"), or ``[None]`` for the control verifier."""

    if not residual:
        return [None]
    usable = [cache for cache in caches if len(set(labels[cache.train].tolist())) >= 2]
    rank_cap = min((cache.rank for cache in usable), default=0)
    return list(full_pca_sizes(rank_cap)) if pca_search == "full" else [k for k in PCA_GRID if k < rank_cap]


def score_grid_part(data: Data, caches: list[FoldCache], ks: list, labels: np.ndarray, store: PointStore) -> None:
    """Score the starting grid's points at PCA sizes ``ks`` (``None`` is the control
    verifier) and save them, for a tuning split across sessions. Points already
    in ``store`` are skipped; ``tune`` with the same store finishes the search."""

    done = store.load()
    for k in ks:
        _evaluate_points(data, caches, [(k, c) for c in C_GRID], labels, done, store)


def tune(
    data: Data,
    folds: np.ndarray,
    residual: bool,
    fallback: tuple[int | None, float],
    labels: np.ndarray | None = None,
    caches: list[FoldCache] | None = None,
    pca_search: str = PCA_SEARCH,
    store: PointStore | None = None,
) -> TuningResult:
    """Choose (PCA size, C) for one verifier by out-of-fold ranking.

    ``pca_search="full"`` scores every PCA size from 16 below the rank cap;
    ``"edge"`` starts from ``PCA_GRID`` and extends it from the edge. C uses the
    edge rule in both.
    Points already in ``store`` are reused and new ones are saved to it; the
    selection only ever looks at the current grid, so the result is the same
    as a run that scored every point itself.
    """

    if pca_search not in ("full", "edge"):
        raise ValueError(f"unknown PCA search {pca_search!r}")

    labels = data.labels if labels is None else labels
    if caches is None:
        caches = prepare_folds(data, folds, ("full" if pca_search == "full" else max(PCA_GRID)) if residual else None)
    skipped = [i for i, cache in enumerate(caches) if len(set(labels[cache.train].tolist())) < 2]
    usable = [cache for i, cache in enumerate(caches) if i not in skipped]
    rank_cap = min((cache.rank for cache in usable), default=0) if residual else 0
    if residual and pca_search == "full":
        ks: list[int | None] = list(full_pca_sizes(rank_cap))
        if ks and any(cache.residual_train.shape[1] < max(ks) for cache in usable):
            for cache in usable:
                cache.fit_residual(data.residual, "full")
    else:
        ks = [k for k in PCA_GRID if k < rank_cap] if residual else [None]
    if residual and not ks:
        raise ValueError("no PCA size fits below the folds' numerical rank")
    cs = list(C_GRID)
    done: dict = {} if store is None else store.load()
    extensions: list[str] = []
    c_steps = {"low": 0, "high": 0}
    validation_rows = np.concatenate([cache.validation for cache in usable]) if usable else np.array([], int)

    def scored(grid):
        table = {}
        for point, scores in done.items():
            if scores is None or point not in grid:
                continue
            value = tuning_score(scores, data, validation_rows, labels) if len(validation_rows) else None
            if value is not None:
                table[point] = value
        return table

    while True:
        _evaluate_points(data, usable, [(k, c) for k in ks for c in cs], labels, done, store)
        grid = {(k, c) for k in ks for c in cs}
        table = scored(grid)
        if not table:
            k, c = fallback
            return TuningResult(k, c, None, True, {}, skipped,
                                [p for p, s in done.items() if s is None and p in grid], extensions)
        best = max(table.items(), key=lambda item: (round(item[1], 12), -(item[0][0] or 0), -item[0][1]))
        (k_best, c_best), value = best
        grew = False

        def strictly_better(neighbor) -> bool:
            # An edge winner extends the grid only if it beats its inside
            # neighbor; a tie on a plateau keeps the edge.
            if neighbor is None or neighbor not in table:
                return True
            return round(table[(k_best, c_best)], 12) > round(table[neighbor], 12)

        ordered_ks, ordered_cs = sorted(ks, key=lambda k: k or 0), sorted(cs)
        k_neighbor = (ordered_ks[-2], c_best) if len(ordered_ks) > 1 else None
        low_neighbor = (k_best, ordered_cs[1]) if len(ordered_cs) > 1 else None
        high_neighbor = (k_best, ordered_cs[-2]) if len(ordered_cs) > 1 else None
        if (residual and pca_search == "edge" and k_best == max(ks) and 2 * k_best < rank_cap
                and strictly_better(k_neighbor)):
            # Re-fit PCA only if the cache is too small for the doubled size.
            needed = 2 * k_best
            if any(cache.residual_train.shape[1] < needed for cache in usable):
                for cache in usable:
                    cache.fit_residual(data.residual, needed)
                done = {}
                if store is not None:
                    raise ValueError("the edge rule's PCA refit cannot reuse stored points")
            ks.append(needed)
            extensions.append(f"pca:{needed}")
            grew = True
        if c_best == min(cs) and c_steps["low"] < MAX_C_EXTENSIONS and strictly_better(low_neighbor):
            cs = sorted(cs + [min(cs) / HALF_DECADE ** i for i in (1, 2, 3)])
            c_steps["low"] += 1
            extensions.append(f"c_low:{min(cs):.3g}")
            grew = True
        elif c_best == max(cs) and c_steps["high"] < MAX_C_EXTENSIONS and strictly_better(high_neighbor):
            cs = sorted(cs + [max(cs) * HALF_DECADE ** i for i in (1, 2, 3)])
            c_steps["high"] += 1
            extensions.append(f"c_high:{max(cs):.3g}")
            grew = True
        if not grew:
            return TuningResult(
                k_best, c_best, value, False,
                {f"{p[0]}|{p[1]:.6g}": v for p, v in table.items()},
                skipped, [p for p, s in done.items() if s is None and p in grid], extensions,
            )


@dataclass
class FittedVerifier:
    """A final fit folded onto raw features:

    score = intercept + (control - control_mean) @ control_weights
                      + (residual - residual_mean) @ residual_weights

    The training means stay separate from the intercept, so scoring never
    subtracts two huge numbers.
    """

    k: int | None
    c: float
    intercept: float
    control_mean: np.ndarray
    control_weights: np.ndarray
    residual_mean: np.ndarray | None
    residual_weights: np.ndarray | None

    def score(self, control: np.ndarray, residual: np.ndarray | None = None) -> np.ndarray:
        control = np.asarray(control, dtype=np.float64)
        values = self.intercept + (control - self.control_mean) @ self.control_weights
        if self.residual_weights is not None:
            values = values + (np.asarray(residual, dtype=np.float64) - self.residual_mean) @ self.residual_weights
        return values


def fit_final(data: Data, k: int | None, c: float, labels: np.ndarray | None = None) -> FittedVerifier:
    labels = data.labels if labels is None else labels
    if len(set(labels.tolist())) < 2:
        raise ValueError("the training set has one class; this result is unavailable")
    rows = np.arange(len(labels))
    scaler = Standardizer().fit(data.control)
    design = scaler.transform(data.control)
    pca = None
    if k:
        pca = ExactPCA(k, keep_components=False).fit(data.residual, rows)
        design = np.hstack([design, pca.train_scores[:, :k]])
    model = fit_logistic(design, labels, c)
    if model is None:
        raise RuntimeError(f"final fit did not converge (k={k}, C={c})")
    weights = model.coef_[0]
    p = int(scaler.kept.sum())
    return FittedVerifier(
        k, c, float(model.intercept_[0]),
        scaler.mean, scaler.raw_weights(weights[:p]),
        None if pca is None else pca.mean,
        None if pca is None else pca.raw_weights(weights[p:]),
    )


def shuffle_within_problems(labels: np.ndarray, problems: np.ndarray, seed: int) -> np.ndarray:
    """Permute labels inside each problem, keeping every problem's accuracy."""

    rng = np.random.default_rng(seed)
    shuffled = labels.copy()
    for problem in sorted(set(problems.tolist())):
        members = np.flatnonzero(problems == problem)
        shuffled[members] = labels[rng.permutation(members)]
    return shuffled


def select_top(scores: Sequence[float], sample_indices: Sequence[int]) -> int:
    """Position of the highest score; a tie goes to the lower sample index."""

    order = sorted(range(len(scores)), key=lambda i: (-scores[i], sample_indices[i]))
    return order[0]


ScoreFunction = Callable[[np.ndarray], np.ndarray]
