"""Fit the 4B ordered-text comparisons or the training-only global shuffle."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from analysis import drive_features, fit_math, main_eval, splits, train_cv, verifier
from analysis.common import ANALYSIS, check_disk_reserve, json_sha256, sha256_file, write_json
from analysis.pca import ExactPCA, Standardizer, fold_scores
from analysis.text_features import OUT as BASE_TEXT, control_matrix
from scripts.stage3.ordered_text import OUT as ORDERED_TEXT

OUT = ANALYSIS / "followup"
CONFIGURATION = "qwen3-4b-nonthinking-pooled"


def training_rows(configuration):
    problems = splits.training_problems(configuration)
    rows = splits.training_labels(configuration, problems)
    fold_map = json.loads(train_cv.fold_file(configuration).read_text())["folds"]
    return rows, fold_map


def by_run(rows):
    runs = defaultdict(list)
    for i, row in enumerate(rows):
        runs[row.run_id].append(i)
    return runs


def base_path(run, extra_text):
    existing = BASE_TEXT / f"{run}.npz"
    return existing if existing.exists() else extra_text / existing.name


def ordered_matrix(path, ids):
    with np.load(path) as archive:
        index = {sid: i for i, sid in enumerate(archive["solution_ids"])}
        positions = [index[sid] for sid in ids]
        vectors = archive["vectors"][positions].reshape(len(ids), -1)
        return np.column_stack((vectors, archive["presence"][positions]))


def read_matrices(rows, extra_text, ordered_dir):
    control, ordered = None, None
    for run, indices in by_run(rows).items():
        ids = [rows[i].solution_id for i in indices]
        base = control_matrix(base_path(run, extra_text), ids)
        if control is None:
            control = np.empty((len(rows), base.shape[1]), dtype=base.dtype)
        control[indices] = base
        if ordered_dir is not None:
            block = ordered_matrix(ordered_dir / f"{run}.npz", ids)
            if ordered is None:
                ordered = np.empty((len(rows), block.shape[1]), dtype=block.dtype)
            ordered[indices] = block
    return control, ordered


def residual_matrix(rows, scratch):
    runs = by_run(rows)
    width, = {drive_features.residual_width(run) for run in runs}
    path = scratch / "training-residual.npy"
    index = path.with_suffix(".json")
    ids = [row.solution_id for row in rows]
    if path.exists() and index.exists():
        contents = json.loads(index.read_text())
        if contents["solution_ids"] != ids:
            raise ValueError(f"{path}: saved residual rows disagree with locked training rows")
        if path.stat().st_size != contents["size_bytes"]:
            raise ValueError(f"{path}: saved residual file size changed")
        return np.load(path, mmap_mode="r")
    check_disk_reserve(len(rows) * width * 4 + drive_features.ARCHIVE_BYTES * drive_features.FETCH_WORKERS)
    scratch.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    if partial.exists():
        partial.unlink()  # only this script's interrupted output
    matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(rows), width))
    for run, indices in runs.items():
        staged = f"train-{run}"
        if (drive_features.STAGED / f"{staged}.npy").exists():
            block, order = drive_features.load_staged(staged)
            lookup = {sid: i for i, sid in enumerate(order)}
            for start in range(0, len(indices), 64):
                selected = indices[start:start + 64]
                matrix[selected] = block[[lookup[ids[i]] for i in selected]]
            print(f"Restored {run} from the prepared training input", flush=True)
            continue

        def copy(block, positions):
            matrix[np.asarray(indices)[positions]] = block
            return np.zeros(len(positions))

        drive_features.stream_scores(run, [ids[i] for i in indices], copy, scratch_root=scratch)
        print(f"Staged {run}", flush=True)
    matrix.flush()
    matrix = None
    partial.replace(path)
    write_json(index, {"solution_ids": ids, "size_bytes": path.stat().st_size})
    return np.load(path, mmap_mode="r")


def residual_fold_scores(caches, source, pool, residual_k):
    """Each fold's residual PCA scores; on GPUs with the torch solver, one fold per GPU at a time."""

    if verifier.SOLVER != "torch":
        return [fold_scores(source, pool[c.train], pool[c.validation], residual_k) for c in caches]
    from concurrent.futures import ThreadPoolExecutor
    from analysis.pca import fold_scores_torch
    from analysis.torch_lbfgs import devices
    gpus = devices()

    def one(i):
        cache = caches[i]
        return fold_scores_torch(source, pool[cache.train], pool[cache.validation], residual_k, gpus[i % len(gpus)])

    with ThreadPoolExecutor(len(gpus)) as executor:
        return list(executor.map(one, range(len(caches))))


def append_residual(caches, source, pool, text_k, residual_k):
    result = []
    for cache, (train, val, rank) in zip(caches, residual_fold_scores(caches, source, pool, residual_k)):
        if rank < residual_k:
            raise ValueError(f"frozen residual PCA size {residual_k} exceeds rank {rank}")
        result.append(replace(cache, control_train=np.column_stack((cache.control_train,
                                                                    cache.residual_train[:, :text_k], train)),
                              control_validation=np.column_stack((cache.control_validation,
                                                                   cache.residual_validation[:, :text_k], val))))
    return result


def fit_ordered_pair(data, folds, source, pool, residual_k, settings_dir, key):
    caches = verifier.prepare_folds(data, folds, "full")
    baseline = verifier.tune(data, folds, True, (16, 0.01), caches=caches,
                             store=verifier.PointStore(settings_dir / "ordered", key))
    if baseline.used_fallback:
        raise ValueError("ordered control did not produce a valid training CV result")
    print(f"Ordered control tuned to PCA {baseline.k}, C {baseline.c:g}", flush=True)
    combined = append_residual(caches, source, pool, baseline.k, residual_k)
    stronger = verifier.tune(data, folds, False, (None, baseline.c), caches=combined,
                             store=verifier.PointStore(settings_dir / "residual", {**key, "ordered_k": baseline.k,
                                                                                 "residual_k": residual_k}))
    if stronger.used_fallback:
        raise ValueError("ordered plus residual verifier did not produce a valid training CV result")
    scale = Standardizer().fit(data.control)
    text = ExactPCA(baseline.k).fit(data.residual, np.arange(len(pool)))
    states = ExactPCA(residual_k, keep_components=False).fit(source, pool)
    control_design = np.column_stack((scale.transform(data.control), text.train_scores))
    models = {}
    for name, setting in (("control", baseline), ("residual", stronger)):
        use_states = name == "residual"
        design = np.column_stack((control_design, states.train_scores)) if use_states else control_design
        model = verifier.fit_logistic(design, data.labels, setting.c)
        if model is None:
            raise RuntimeError(f"{name} final fit did not converge")
        weights = model.coef_[0]
        p = int(scale.kept.sum())
        models[name] = verifier.FittedVerifier(
            residual_k if use_states else None, setting.c, float(model.intercept_[0]),
            np.concatenate((scale.mean, text.mean)),
            np.concatenate((scale.raw_weights(weights[:p]), text.raw_weights(weights[p:p + baseline.k]))),
            states.mean if use_states else None, states.raw_weights(weights[p + baseline.k:]) if use_states else None)
        # Verify the folded weights on a few rows without materializing the training state matrix.
        raw_control = np.column_stack((data.control[:4], data.residual[:4]))
        raw_states = source[pool[:4]] if use_states else None
        np.testing.assert_allclose(models[name].score(raw_control, raw_states),
                                   model.decision_function(design[:4]), rtol=1e-8, atol=1e-8)
    return models, {"ordered_k": baseline.k, "ordered_cv": baseline.score, "combined_cv": stronger.score}


def global_shuffle(data, caches, settings, seeds):
    indices = np.arange(len(data.labels))
    results = []
    for seed in seeds:
        labels = np.random.default_rng(seed).permutation(data.labels)
        scores = {}
        for name, model in settings.items():
            out = np.full(len(indices), np.nan)
            for cache in caches:
                train, val = cache.control_train, cache.control_validation
                if model.k:
                    if cache.residual_train.shape[1] < model.k:
                        raise ValueError(f"cached residual PCA has fewer than {model.k} columns")
                    train = np.column_stack((train, cache.residual_train[:, :model.k]))
                    val = np.column_stack((val, cache.residual_validation[:, :model.k]))
                fit = verifier.fit_logistic(train, labels[cache.train], model.c)
                if fit is None:
                    raise RuntimeError(f"{name} did not converge for shuffle seed {seed}")
                out[cache.validation] = fit.decision_function(val)
            if not np.isfinite(out).all():
                raise ValueError("global shuffle left validation rows without a score")
            scores[name] = verifier.tuning_score(out, data, indices, labels)
        results.append({"seed": seed, "control": scores["control"], "residual": scores["residual"],
                        "difference": scores["residual"] - scores["control"]})
        print(json.dumps(results[-1]), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("ordered", "global-shuffle"))
    parser.add_argument("--extra-text", type=Path, default=OUT / "base-text")
    parser.add_argument("--ordered-text", type=Path, default=ORDERED_TEXT)
    parser.add_argument("--scratch", type=Path, default=OUT / "scratch")
    parser.add_argument("--fold-cache", type=Path, help="Use the existing pooled 4B fold cache for the global shuffle")
    parser.add_argument("--subjects", nargs="+", help="Run selected subject holdouts or all-subjects")
    parser.add_argument("--dry-run", action="store_true",
                        help="Pipeline check on all rows with one PCA size, two C values, and one shuffle seed")
    args = parser.parse_args()
    if args.dry_run:
        verifier.full_pca_sizes = lambda rank_cap: [16]
        verifier.C_GRID = (0.01, 0.1)
        verifier.MAX_C_EXTENSIONS = 0
    rows, fold_map = training_rows(CONFIGURATION)
    folds = np.array([fold_map[row.problem_id] for row in rows])
    ordered_dir = args.ordered_text if args.analysis == "ordered" else None
    control, ordered = read_matrices(rows, args.extra_text, ordered_dir)
    data = verifier.Data(np.array([int(r.correct) for r in rows]), np.array([r.problem_id for r in rows]),
                         np.array([r.subject for r in rows]), control, ordered)
    if args.analysis == "global-shuffle":
        fit = main_eval.FITS / CONFIGURATION / "all-subjects.npz"
        settings, _ = fit_math.load_pair(fit)
        if args.fold_cache:
            _, _, meta = train_cv.load(CONFIGURATION, residual=False, control=False)
            caches = verifier.load_caches(args.fold_cache, data, folds, train_cv._cache_key(meta))
            if caches is None:
                raise FileNotFoundError(f"{args.fold_cache} has no fold cache key")
        else:
            source = residual_matrix(rows, args.scratch)
            caches = verifier.prepare_folds(replace(data, residual=source), folds, settings["residual"].k)
        seeds = range(train_cv.SHUFFLE_SEED, train_cv.SHUFFLE_SEED + (1 if args.dry_run else 5))
        results = global_shuffle(data, caches, settings, seeds)
        write_json(OUT / "global-shuffle.json", {"configuration": CONFIGURATION, "frozen_fit_sha256": sha256_file(fit),
                                                 "dry_run": args.dry_run, "solver": verifier.SOLVER,
                                                 "repeats": results})
        return
    source = residual_matrix(rows, args.scratch)
    destination = OUT / "ordered-fits"
    runs = by_run(rows)
    provenance = {"code": sha256_file(Path(__file__)), "solver": verifier.SOLVER, "dry_run": args.dry_run,
                  "folds": json_sha256(fold_map),
                  "labels": train_cv._lock_digest(sorted(runs)),
                  "base": {r: sha256_file(base_path(r, args.extra_text)) for r in runs},
                  "ordered": {r: sha256_file(ordered_dir / f"{r}.npz") for r in runs}}
    subjects = args.subjects or ["all-subjects", *sorted(set(data.strata))]
    for subject in subjects:
        all_subjects = subject == "all-subjects"
        if not all_subjects and subject not in data.strata:
            raise ValueError(f"unknown MATH subject {subject!r}")
        partition = subject if all_subjects else f"held-out-{subject}"
        pool = np.arange(len(rows)) if all_subjects else np.flatnonzero(data.strata != subject)
        fit = main_eval.FITS / CONFIGURATION / f"{partition}.npz"
        settings, _ = fit_math.load_pair(fit)
        key = {**provenance, "frozen_fit": sha256_file(fit), "partition": partition}
        target = destination / f"{partition}.npz"
        if target.exists() and fit_math.load_pair(target)[1]["inputs"] == key:
            continue
        print(f"Fitting {partition}", flush=True)
        subset = verifier.Data(data.labels[pool], data.problems[pool], data.strata[pool], control[pool], ordered[pool])
        models, cv = fit_ordered_pair(subset, folds[pool], source, pool, settings["residual"].k,
                                      destination / "cv" / partition, key)
        fit_math.save_pair(target, models, {"inputs": key, "training_problems": len(set(subset.problems)), "cv": cv,
                                           "settings": {n: {"k": m.k, "c": m.c} for n, m in models.items()}})
        print(target, flush=True)


if __name__ == "__main__":
    main()
