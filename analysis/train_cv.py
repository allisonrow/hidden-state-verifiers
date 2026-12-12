"""Training cross-validation for the three MATH verifier configurations.

Training data only. Problems and labels come through ``analysis.splits``
(official training problems, confirmed duplicate excluded, locked labels), and
residual features are staged from Drive only for those problems' archives, so
no test archive is downloaded and no sealed score is read.

For each configuration this runs, as separately requested parts:

- ``prepare``: stage the residual features and compute each fold's PCA scores
  once, saved under ``training-cv/caches/<configuration>/``. Tuning and
  shuffled repeats then start from these and never need the residual matrix;
- ``tuning``: the all-subject tuning (control: C; residual: PCA size and C) on
  the frozen MATH folds;
- ``curve`` and ``nested``: the learning curve (``analysis.learning_curve``) at
  the selected settings, and its nested version;
- ``shuffles``: the shuffled-label check (labels permuted within each
  problem, full re-tuning).

Each part is saved to its own file under ``artifacts/analysis/training-cv/`` as
soon as it finishes: the tuning to ``<configuration>.json`` (read by
``analysis.fit_math``), the others to ``<configuration>-learning-curve.json``,
``<configuration>-learning-curve-nested.json``, and
``<configuration>-shuffle-<repeat>.json``. Within the tuning and each shuffled
repeat, every grid point's out-of-fold scores are saved as soon as they exist
(``training-cv/points/<configuration>/<labels>/``), so nothing finished is
ever recomputed. ``--ks`` scores only the given PCA sizes (``control`` for the
control verifier) and stops, which splits one tuning across parallel
sessions; a later run without ``--ks`` reuses those points and finishes it.

Usage, from the project root::

    .venv/bin/python -m analysis.train_cv --configs qwen3-4b-nonthinking \\
        [--parts prepare tuning curve nested shuffles] [--shuffles 5] [--first-shuffle 0] \\
        [--ks control 16 32]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis import drive_features, learning_curve, splits, verifier
from analysis.common import ANALYSIS, ANALYSIS_FROZEN, json_sha256, sha256_file, write_json
from analysis.text_features import OUT as TEXT, control_matrix

OUT = ANALYSIS / "training-cv"
THINKING_BLOCKS = list(range(10))
PROVISIONAL_FALLBACK = {"control": (None, 1.0), "residual": (32, 1.0)}  # pilot rehearsal choice
SHUFFLE_SEED = 20261129
# The pooled fits use the pooled fold file (analysis.folds --pooled), in which
# every original problem keeps its fold. Both pools cover the same 840 problems.
FOLD_FILES = {"qwen3-4b-nonthinking-pooled": "folds-math-pooled.json",
              "qwen3-1.7b-nonthinking-pooled": "folds-math-pooled.json"}


def fold_file(configuration: str) -> Path:
    return ANALYSIS_FROZEN / FOLD_FILES.get(configuration, "folds-math.json")


def _lock_digest(runs: list[str], *, legacy: bool = False) -> str:
    """Hash the score-shard checksums for the runs this pool uses."""

    lock = json.loads((ANALYSIS_FROZEN / "train-labels.json").read_text())
    entries = {run: lock["runs"][run] for run in runs}
    if legacy:
        return json_sha256({"runs": entries, "duplicate_verdicts": lock["duplicate_verdicts"]})
    return json_sha256({run: {name: info["sha256"] for name, info in entry["files"].items()}
                        for run, entry in entries.items()})


def same_training_pool(saved: dict, current: dict) -> bool:
    """Compare training inputs, including reports with the original whole-file digests."""
    if "folds_sha256" in saved and "fold_assignments_sha256" in current:
        current = current.copy()
        current.pop("fold_assignments_sha256")
        current.pop("label_shards_sha256")
        current["folds_sha256"] = sha256_file(ANALYSIS_FROZEN / current["folds_file"])
        current["label_lock_sha256"] = _lock_digest(current["runs"], legacy=True)
    return saved == current


def load(configuration: str, residual: bool = True, control: bool = True,
         held_out: str | None = None) -> tuple[verifier.Data, np.ndarray, dict]:
    """Training rows, folds, and provenance. ``residual=False`` skips staging and
    reading the residual matrix (enough when the fold caches exist);
    ``control=False`` skips the control features (enough to prepare the caches).
    ``held_out`` drops one MATH subject (``analysis.splits`` checks the split);
    its rows are read from the same staged matrices as the all-subject pool."""

    blocks = THINKING_BLOCKS if configuration == "qwen3-1.7b-thinking" else None
    problems = splits.training_problems(configuration, held_out_subject=held_out, blocks=blocks)
    if held_out is not None and len(problems) == len(splits.training_problems(configuration, blocks=blocks)):
        raise ValueError(f"{configuration} has no training problem in subject {held_out!r}")
    rows = splits.training_labels(configuration, problems)
    by_run: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_run[row.run_id].append(i)

    n = len(rows)
    control_matrix_ = np.zeros((n, 0))
    if control:
        parts = [(positions, control_matrix(TEXT / f"{run_id}.npz", [rows[i].solution_id for i in positions]))
                 for run_id, positions in sorted(by_run.items())]
        control_matrix_ = np.empty((n, parts[0][1].shape[1]))
        for positions, block in parts:
            control_matrix_[positions] = block

    widths = {drive_features.residual_width(run_id) for run_id in by_run}
    if len(widths) != 1:
        raise ValueError(f"{configuration}: runs disagree on the residual width {sorted(widths)}")
    residual_matrix = None
    if residual:
        residual_parts = []
        # Matrices are staged for the whole pool, so a held-out-subject fit reuses them.
        pool_ids: dict[str, list[str]] = defaultdict(list)
        pool_rows = rows if held_out is None else splits.training_labels(
            configuration, splits.training_problems(configuration, blocks=blocks))
        for row in pool_rows:
            pool_ids[row.run_id].append(row.solution_id)
        for run_id, positions in sorted(by_run.items()):
            ids = [rows[i].solution_id for i in positions]
            name = f"train-{run_id}"
            if not (drive_features.STAGED / f"{name}.npy").exists():
                started = time.perf_counter()
                drive_features.stage_matrix(name, run_id, pool_ids[run_id])
                print(json.dumps({"staged": name, "rows": len(pool_ids[run_id]),
                                  "seconds": round(time.perf_counter() - started)}), flush=True)
            matrix, order = drive_features.load_staged(name)
            if order != pool_ids[run_id]:
                raise ValueError(f"{name} holds a different solution order; delete it and stage again")
            if ids != order:
                index = {sid: i for i, sid in enumerate(order)}
                matrix = matrix[[index[sid] for sid in ids]]
            residual_parts.append((positions, matrix))
        if len(residual_parts) == 1 and residual_parts[0][0] == list(range(n)):
            residual_matrix = residual_parts[0][1]  # keep the memory map
        else:
            residual_matrix = np.empty((n, residual_parts[0][1].shape[1]), dtype=np.float32)
            for positions, block in residual_parts:
                residual_matrix[positions] = block

    path = fold_file(configuration)
    fold_map = json.loads(path.read_text())["folds"]
    folds = np.array([fold_map[row.problem_id] for row in rows])
    data = verifier.Data(
        np.array([int(row.correct) for row in rows]),
        np.array([row.problem_id for row in rows]),
        np.array([row.subject for row in rows], dtype=object),
        control_matrix_, residual_matrix,
    )
    per_problem: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        per_problem[row.problem_id].append(int(row.correct))
    meta = {
        "problems": len(problems),
        "problem_ids_sha256": hashlib.sha256("\n".join(sorted(problems)).encode()).hexdigest(),
        "solutions": n, "correct": int(data.labels.sum()),
        "mixed_problems": sum(1 for v in per_problem.values() if 0 < sum(v) < len(v)),
        "control_columns": control_matrix_.shape[1] if control else None, "residual_columns": widths.pop(),
        "runs": sorted(by_run), "label_shards_sha256": _lock_digest(sorted(by_run)),
        "folds_file": path.name, "fold_assignments_sha256": json_sha256(fold_map),
    }
    if held_out is not None:
        meta["held_out_subject"] = held_out
    return data, folds, meta


def result_key(configuration: str, held_out: str | None = None) -> str:
    """The name a fit's files go under: the configuration, or ``<configuration>-held-out-<subject>``."""

    return configuration if held_out is None else f"{configuration}-held-out-{held_out}"


def cache_dir(configuration: str) -> Path:
    return OUT / "caches" / configuration


def points_dir(configuration: str, labels: str) -> Path:
    return OUT / "points" / configuration / labels


def _cache_key(meta: dict) -> dict:
    """The fold caches depend on the rows, folds, and residual features, not on the control features."""

    return {**{k: v for k, v in meta.items() if k != "control_columns"}, "pca": "fold_scores, every power of two"}


def caches_for(configuration: str, data: verifier.Data, folds: np.ndarray, meta: dict,
               held_out: str | None = None) -> list[verifier.FoldCache]:
    """Saved fold caches, or new ones computed (staging the residual matrix if needed) and saved."""

    key = result_key(configuration, held_out)
    caches = verifier.load_caches(cache_dir(key), data, folds, _cache_key(meta))
    if caches is not None:
        return caches
    if os.environ.get("DLS_REQUIRE_CACHES"):
        raise FileNotFoundError(f"{cache_dir(key)} has no fold caches for this pool; this session "
                                "expected them from its inputs")
    source = data
    if data.residual is None:
        source, _, _ = load(configuration, residual=True, control=False, held_out=held_out)
        source = verifier.Data(data.labels, data.problems, data.strata, data.control, source.residual)
    started = time.perf_counter()
    caches = verifier.prepare_folds(source, folds, "full")
    verifier.save_caches(cache_dir(key), caches, _cache_key(meta))
    print(json.dumps({"configuration": key, "fold_caches_saved": len(caches),
                      "seconds": round(time.perf_counter() - started)}), flush=True)
    return caches


def _tuning_record(result: verifier.TuningResult, seconds: float) -> dict:
    return {
        "k": result.k, "c": result.c, "score": result.score, "used_fallback": result.used_fallback,
        "extensions": result.extensions, "skipped_folds": result.skipped_folds,
        "excluded_points": [list(p) for p in result.excluded_points],
        "grid_scores": result.grid_scores, "seconds": round(seconds, 1),
        **({"solver": verifier.SOLVER} if verifier.SOLVER != "sklearn" else {}),
    }


PARTS = ("prepare", "tuning", "curve", "nested", "shuffles")


def result_path(configuration: str, part: str, repeat: int | None = None) -> Path:
    """Each part is saved to its own file as soon as it finishes and is never rewritten."""

    names = {"prepare": f"caches/{configuration}/key.json", "tuning": f"{configuration}.json", "curve": f"{configuration}-learning-curve.json",
             "nested": f"{configuration}-learning-curve-nested.json",
             "shuffles": f"{configuration}-shuffle-{repeat}.json"}
    path = OUT / names[part]
    if verifier.SOLVER != "sklearn" and part != "prepare":  # fold caches do not depend on the solver
        path = path.with_name(path.stem + f"-{verifier.SOLVER}.json")
    return path


def _saved(path: Path, meta: dict) -> dict | None:
    """The saved result at ``path`` if it was made from the same training pool and folds."""

    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if not same_training_pool(saved.get("data") or {}, meta):
        raise ValueError(f"{path} was made from a different training pool or folds; move it aside first")
    return saved


def _save(path: Path, configuration: str, meta: dict, body: dict, started: float) -> dict:
    report = {"configuration": configuration, "data": meta, "pca_search": verifier.PCA_SEARCH, **body,
              "seconds": round(time.perf_counter() - started, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    return report


def _summary(curve: dict) -> list[dict]:
    return [{k: s.get(k) for k in ("fraction", "training_problems_per_fold", "difference")} for s in curve["summary"]]


def _sizes(ks: list[str], caches: list[verifier.FoldCache], labels: np.ndarray) -> dict[str, list]:
    """``--ks`` values split by verifier, checked against the starting grid."""

    grid = verifier.grid_sizes(caches, labels, residual=True)
    chosen = {"control": [None] if "control" in ks else [],
              "residual": [int(k) for k in ks if k != "control"]}
    outside = [k for k in chosen["residual"] if k not in grid]
    if outside:
        raise ValueError(f"PCA sizes {outside} are not in this pool's grid {grid}")
    return chosen


def _tune_both(configuration: str, data, folds, caches, labels, label_set: str, meta: dict,
               ks: list[str] | None) -> dict | None:
    """Tune both verifiers on ``labels``, reusing and saving every scored point.
    With ``ks``, only score those PCA sizes and return ``None``."""

    key = {**meta, "labels": label_set}
    if verifier.SOLVER != "sklearn":
        key["solver"] = verifier.SOLVER
    store = verifier.PointStore(points_dir(configuration, label_set) if verifier.SOLVER == "sklearn"
                                else points_dir(configuration, label_set).with_name(f"{label_set}-{verifier.SOLVER}"), key)
    if ks is not None:
        for name, sizes in _sizes(ks, caches, labels).items():
            if sizes:
                verifier.score_grid_part(data, caches, sizes, labels, store)
        return None
    records = {}
    for name, residual in (("control", False), ("residual", True)):
        t = time.perf_counter()
        result = verifier.tune(data, folds, residual=residual, fallback=PROVISIONAL_FALLBACK[name],
                               labels=labels, caches=caches, store=store)
        records[name] = (result, time.perf_counter() - t)
    return records


def run(configuration: str, parts: tuple[str, ...] = ("tuning", "curve"), shuffles: int = 0,
        first_shuffle: int = 0, ks: list[str] | None = None, held_out: str | None = None) -> None:
    """Run the requested parts in order: fold caches, tuning (the settings
    ``fit_math`` uses), the learning curve at the tuned settings, the nested
    learning curve, and shuffled repeats ``first_shuffle`` to
    ``first_shuffle + shuffles - 1``. A part whose file already exists for the
    same pool and folds is skipped, and every scored grid point is reused, so a
    stopped run resumes where it left off. With ``held_out``, only the fold
    caches and tuning of that held-out-subject fit are run (the seven
    held-out-subject fits have no curve or shuffled repeats)."""

    if held_out is not None and set(parts) - {"prepare", "tuning"}:
        raise ValueError("a held-out-subject fit runs only --parts prepare tuning")
    key = result_key(configuration, held_out)

    needs_matrix = bool({"curve", "nested"} & set(parts))
    data, folds, meta = load(configuration, residual=needs_matrix, control="prepare" not in parts or len(parts) > 1,
                             held_out=held_out)
    cached: list = []

    def caches():
        if not cached:
            cached.append(caches_for(configuration, data, folds, meta, held_out))
        return cached[0]

    if "prepare" in parts:
        caches()
        if parts == ("prepare",):
            return

    tuning = _saved(result_path(key, "tuning"), meta)
    if "tuning" in parts and tuning is None:
        started = time.perf_counter()
        records = _tune_both(key, data, folds, caches(), data.labels, "real", meta, ks)
        if records is not None:
            body = {name: _tuning_record(result, seconds) for name, (result, seconds) in records.items()}
            for name in ("control", "residual"):
                print(json.dumps({"configuration": key, "tuned": name,
                                  **{k: body[name][k] for k in ("k", "c", "score", "extensions", "seconds")}}),
                      flush=True)
            scores = [body[name]["score"] for name in ("control", "residual")]
            body["difference"] = None if None in scores else scores[1] - scores[0]
            tuning = _save(result_path(key, "tuning"), configuration, meta, {"tuning": body}, started)

    if ks is None and "curve" in parts and _saved(result_path(key, "curve"), meta) is None:
        if tuning is None:
            raise ValueError(f"{configuration}: the learning curve needs the tuning result; run --parts tuning first")
        started = time.perf_counter()
        settings = tuning["tuning"]
        curve = learning_curve.learning_curve(data, folds, (None, settings["control"]["c"]),
                                              (settings["residual"]["k"], settings["residual"]["c"]),
                                              caches=caches())
        _save(result_path(key, "curve"), configuration, meta, {"learning_curve": curve}, started)
        print(json.dumps({"configuration": configuration, "learning_curve": _summary(curve)}), flush=True)

    if ks is None and "nested" in parts and _saved(result_path(key, "nested"), meta) is None:
        started = time.perf_counter()
        curve = learning_curve.learning_curve(data, folds, PROVISIONAL_FALLBACK["control"],
                                              PROVISIONAL_FALLBACK["residual"], nested=True)
        _save(result_path(key, "nested"), configuration, meta, {"learning_curve_nested": curve}, started)
        print(json.dumps({"configuration": configuration, "learning_curve_nested": _summary(curve)}), flush=True)

    if "shuffles" in parts:
        for repeat in range(first_shuffle, first_shuffle + shuffles):
            path = result_path(key, "shuffles", repeat)
            if _saved(path, meta) is not None:
                continue
            started = time.perf_counter()
            labels = verifier.shuffle_within_problems(data.labels, data.problems, SHUFFLE_SEED + repeat)
            records = _tune_both(key, data, folds, caches(), labels, f"shuffle-{repeat}", meta, ks)
            if records is None:
                continue
            entry = {"repeat": repeat}
            for name, (result, _) in records.items():
                entry[name] = {"k": result.k, "c": result.c, "score": result.score}
            entry["seconds"] = round(time.perf_counter() - started, 1)
            if verifier.SOLVER != "sklearn":
                entry["solver"] = verifier.SOLVER
            _save(path, configuration, meta, {"shuffled": entry}, started)
            print(json.dumps({"configuration": configuration, "shuffled": entry}), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", default=list(splits.CONFIGURATIONS))
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=["tuning", "curve"],
                        help="parts to run, in the order tuning, curve, nested, shuffles")
    parser.add_argument("--shuffles", type=int, default=0, help="number of shuffled repeats (with --parts shuffles)")
    parser.add_argument("--first-shuffle", type=int, default=0, help="seed offset of the first shuffled repeat")
    parser.add_argument("--ks", nargs="+", help="score only these PCA sizes (control = the control verifier) and stop")
    parser.add_argument("--held-out", nargs="+", default=[None], metavar="SUBJECT",
                        help="held-out-subject fits to prepare and tune, one after another")
    args = parser.parse_args(argv)
    if ("shuffles" in args.parts) != (args.shuffles > 0):
        parser.error("give --shuffles N together with --parts shuffles")
    if args.ks is not None and not {"tuning", "shuffles"} & set(args.parts):
        parser.error("--ks applies to --parts tuning or shuffles")
    parts = tuple(part for part in PARTS if part in args.parts)
    for configuration in args.configs:
        for held_out in args.held_out:
            run(configuration, parts, args.shuffles, args.first_shuffle, args.ks, held_out)


if __name__ == "__main__":
    main()
