"""Matched refit: hidden states on top of the log-probability-statistics control (exploratory, post hoc).

The refit uses only training labels. For each partition of
one pooled configuration (all subjects, or one MATH subject held out):

  features  the frozen control columns, the nine token log-probability
            statistics of text_control.py, and the residual-state summaries
            (all layers, all four summaries), i.e. the text-control `logprob`
            design plus hidden states
  PCA       the residual block uses the partition's frozen PCA size (from the
            frozen pair in artifacts/analysis/math-fits), with the frozen fold
            PCA scores reused from the earlier Kaggle sessions' caches when they
            are attached, and recomputed per fold otherwise
  C         tuned on the frozen folds with the spec's grid, edge rule, and
            tuning score; the final fit uses every training row of the partition

This matches the December 7 ordered-text combined verifier, which also kept
each split's frozen PCA size and tuned only C. The frozen pairs searched the
PCA size as well. Fits are folded to raw coordinates and saved with
fit_math.save_pair under the name "matched".

  python -m followup_matched.matched_fit --config CONFIG --partitions all-subjects held-out-geometry --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np  # noqa: E402

from analysis import train_cv, verifier  # noqa: E402
from analysis.common import sha256_file  # noqa: E402
from analysis.pca import ExactPCA, Standardizer, fold_scores  # noqa: E402

HERE = Path(__file__).resolve().parent
FROZEN_SETTINGS = HERE / "frozen-settings.json"
STATS = HERE / "stats"


def stats_matrix(ids: list[str], runs: list[str], stats_dir: Path = STATS) -> np.ndarray:
    tables = {}
    for run in sorted(set(runs)):
        with np.load(stats_dir / f"{run}.npz") as data:
            tables[run] = dict(zip(data["solution_ids"].tolist(), data["stats"]))
    return np.stack([tables[r][s] for s, r in zip(ids, runs)]).astype(np.float64)


def partition_pool(partition: str, strata: np.ndarray) -> tuple[str | None, np.ndarray]:
    if partition == "all-subjects":
        return None, np.arange(len(strata))
    subject = partition.removeprefix("held-out-")
    if subject not in set(strata.tolist()):
        raise ValueError(f"unknown subject {subject!r}")
    return subject, np.flatnonzero(strata != subject)


def fold_caches(config, subject, data, folds, source, pool, k):
    """Frozen fold caches for this partition if attached; otherwise fold PCAs at size k."""

    _, _, meta = train_cv.load(config, residual=False, control=False, held_out=subject)
    caches = verifier.load_caches(train_cv.cache_dir(train_cv.result_key(config, subject)), data, folds,
                                  train_cv._cache_key(meta))
    if caches is not None:
        return caches, True
    caches = verifier.prepare_folds(data, folds, None)
    for i, cache in enumerate(caches):
        started = time.perf_counter()
        train, val, rank = fold_scores(source, pool[cache.train], pool[cache.validation], k)
        cache.residual_train, cache.residual_validation, cache.rank = train, val, rank
        print(json.dumps({"fold_pca": i, "rank": rank, "seconds": round(time.perf_counter() - started, 1)}),
              flush=True)
    return caches, False


def fit_partition(config, partition, rows, folds, control, stats, source, frozen, out, dry_run):
    labels = np.array([int(r.correct) for r in rows])
    problems = np.array([r.problem_id for r in rows])
    strata = np.array([r.subject for r in rows], dtype=object)
    subject, pool = partition_pool(partition, strata)
    k = int(frozen["k"])
    features = np.column_stack((control, stats))
    data = verifier.Data(labels[pool], problems[pool], strata[pool], features[pool], None)
    started = time.perf_counter()
    caches, cached = fold_caches(config, subject, data, folds[pool], source, pool, k)
    rank = min(c.rank for c in caches)
    if k > rank or any(c.residual_train.shape[1] < k for c in caches):
        raise ValueError(f"{partition}: frozen PCA size {k} exceeds the fold caches (rank {rank})")
    joined = [replace(c, control_train=np.column_stack((c.control_train, c.residual_train[:, :k])),
                      control_validation=np.column_stack((c.control_validation, c.residual_validation[:, :k])))
              for c in caches]
    pca_seconds = time.perf_counter() - started
    tuned = verifier.tune(data, folds[pool], False, (None, frozen["c"]), caches=joined)
    if tuned.used_fallback:
        raise RuntimeError(f"{partition}: no valid training CV result")
    tune_seconds = time.perf_counter() - started - pca_seconds
    scale = Standardizer().fit(features[pool])
    states = ExactPCA(k, keep_components=False).fit(source, pool)
    design = np.column_stack((scale.transform(features[pool]), states.train_scores))
    model = verifier.fit_logistic(design, labels[pool], tuned.c)
    if model is None:
        raise RuntimeError(f"{partition}: final fit did not converge")
    weights = model.coef_[0]
    p = int(scale.kept.sum())
    fitted = verifier.FittedVerifier(k, tuned.c, float(model.intercept_[0]), scale.mean, scale.raw_weights(weights[:p]),
                                     states.mean, states.raw_weights(weights[p:]))
    check = np.asarray(source[pool[:4]])
    np.testing.assert_allclose(fitted.score(features[pool[:4]], check), model.decision_function(design[:4]),
                               rtol=1e-8, atol=1e-8)
    metadata = {
        "settings": {"matched": {"k": k, "c": tuned.c}},
        "partition": partition, "configuration": config, "training_problems": len(set(problems[pool].tolist())),
        "training_solutions": len(pool), "cv": tuned.score, "grid_scores": tuned.grid_scores,
        "extensions": tuned.extensions, "excluded_points": [list(x) for x in tuned.excluded_points],
        "used_frozen_fold_caches": cached, "fold_rank_min": rank, "solver": verifier.SOLVER, "dry_run": dry_run,
        "frozen_pair_sha256": frozen["sha256"], "code": sha256_file(Path(__file__)),
        "folds": sha256_file(train_cv.fold_file(config)),
        "labels": train_cv._lock_digest(sorted({r.run_id for r in rows})),
        "seconds": {"caches": round(pca_seconds, 1), "tuning": round(tune_seconds, 1),
                    "total": round(time.perf_counter() - started, 1)},
    }
    target = out / f"{partition}.npz"
    fit_math_save(target, fitted, metadata)
    print(json.dumps({"partition": partition, "k": k, "c": tuned.c, "cv": tuned.score, "cached": cached,
                      "seconds": metadata["seconds"]}), flush=True)
    return target


def fit_math_save(path: Path, fitted: verifier.FittedVerifier, metadata: dict) -> None:
    """Like fit_math.save_pair, for one verifier named 'matched'."""
    import os
    import tempfile
    arrays = {}
    for key in ("intercept", "control_mean", "control_weights", "residual_mean", "residual_weights"):
        value = np.asarray(getattr(fitted, key))
        if not np.isfinite(value).all():
            raise ValueError(f"{key} contains non-finite values")
        arrays[f"matched_{key}"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        temporary = Path(work) / path.name
        np.savez(temporary, metadata=np.array(json.dumps(metadata, sort_keys=True)), **arrays)
        load_matched(temporary)
        os.replace(temporary, path)


def load_matched(path: Path) -> tuple[verifier.FittedVerifier, dict]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        s = metadata["settings"]["matched"]
        return verifier.FittedVerifier(s["k"], s["c"], float(archive["matched_intercept"].item()),
                                       archive["matched_control_mean"], archive["matched_control_weights"],
                                       archive["matched_residual_mean"], archive["matched_residual_weights"]), metadata


def main(argv=None, source_override=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--partitions", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--stats", type=Path, default=STATS)
    parser.add_argument("--frozen-settings", type=Path, default=FROZEN_SETTINGS)
    parser.add_argument("--dry-run", action="store_true", help="two C values, no C extension")
    args = parser.parse_args(argv)
    if args.dry_run:
        verifier.C_GRID = (0.01, 0.1)
        verifier.MAX_C_EXTENSIONS = 0
    from scripts.stage3.followup_fit import read_matrices, residual_matrix, training_rows

    started = time.perf_counter()
    frozen = json.loads(args.frozen_settings.read_text())[args.config]
    rows, fold_map = training_rows(args.config)
    folds = np.array([fold_map[row.problem_id] for row in rows])
    control, _ = read_matrices(rows, args.out / "no-extra-text", None)
    stats = stats_matrix([r.solution_id for r in rows], [r.run_id for r in rows], args.stats)
    source = source_override if source_override is not None else residual_matrix(rows, args.scratch or args.out / "scratch")
    print(json.dumps({"config": args.config, "rows": len(rows), "control_columns": control.shape[1],
                      "stat_columns": stats.shape[1], "residual_columns": source.shape[1],
                      "load_seconds": round(time.perf_counter() - started)}), flush=True)
    for partition in args.partitions:
        target = args.out / f"{partition}.npz"
        if target.exists() and load_matched(target)[1].get("dry_run") == args.dry_run:
            print(f"{partition} already fitted", flush=True)
            continue
        print(f"PARTITION {partition}", flush=True)
        fit_partition(args.config, partition, rows, folds, control, stats, source, frozen[partition], args.out,
                      args.dry_run)


if __name__ == "__main__":
    main()
