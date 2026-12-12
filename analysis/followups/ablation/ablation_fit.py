"""Layer and summary ablation of the pooled Qwen3-4B hidden-state verifier (exploratory, post hoc).

The ablation reads training labels only: every variant is scored by the spec's out-of-fold tuning score on the
frozen pooled MATH training folds. No evaluation candidate is touched.

A variant is a set of columns of the residual matrix, which flattens each
solution's [layers, 4 summaries, hidden] block in that order. For each variant
the fold PCA is fitted on the variant's columns of the training rows, the PCA
size is fixed at min(512, the folds' smallest rank) (512 is the frozen pooled
choice), the leading component scores are joined to the standardized control
columns exactly as in the frozen residual verifier, and only C is tuned, with
the spec's grid and edge rule. The "all" variant reuses the frozen pool's
saved fold caches when they are present, as a check against the frozen
tuning score (0.7044 at PCA 512).

  python -m analysis.followups.ablation.ablation_fit --out DIR --variants all summary-1 layer-35
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np  # noqa: E402

from analysis import drive_features, train_cv, verifier  # noqa: E402
from analysis.common import sha256_file, write_json  # noqa: E402

CONFIGURATION = "qwen3-4b-nonthinking-pooled"
FROZEN_K = 512
SUMMARIES = ("reasoning_endpoint", "answer_endpoint", "reasoning_mean", "prompt_to_reasoning_delta")
VARIANTS = ("all", *(f"summary-{s}" for s in range(4)), *(f"layer-{l}" for l in range(3, 36, 4)), "top-4-layers")
BLOCK_ROWS = 256


def shape_of(rows) -> tuple[int, int, int]:
    """(layers, summaries, hidden) from the feature records of the pool's runs."""

    shapes = set()
    for run in sorted({r.run_id for r in rows}):
        path = next(iter(sorted((drive_features.MAIN / run / "model-run" / "features").glob("part-*.jsonl"))))
        record = json.loads(path.open().readline())
        family = record["signal_names"].index("block_output")
        if family != 0 or record["summary_names"] != list(SUMMARIES):
            raise ValueError(f"{run}: unexpected feature layout")
        shapes.add(tuple(record["array_shape"][1:]))
    if len(shapes) != 1:
        raise ValueError(f"runs disagree on the feature shape {shapes}")
    return shapes.pop()


def columns(variant: str, layers: int, summaries: int, hidden: int) -> np.ndarray | None:
    """Residual columns of a variant; None means every column."""

    def block(layer, summary):
        start = (layer * summaries + summary) * hidden
        return np.arange(start, start + hidden)

    if variant == "all":
        return None
    kind, _, value = variant.partition("-")
    if kind == "summary":
        s = int(value)
        return np.concatenate([block(l, s) for l in range(layers)])
    if kind == "layer":
        l = int(value)
        return np.concatenate([block(l, s) for s in range(summaries)])
    if variant == "top-4-layers":
        return np.concatenate([block(l, s) for l in range(layers - 4, layers) for s in range(summaries)])
    raise ValueError(f"unknown variant {variant!r}")


def extract(source: np.ndarray, selections: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each selection's columns as an in-memory float32 matrix, in one pass over the rows."""

    out = {name: np.empty((source.shape[0], len(cols)), dtype=np.float32) for name, cols in selections.items()}
    for start in range(0, source.shape[0], BLOCK_ROWS):
        rows = slice(start, min(start + BLOCK_ROWS, source.shape[0]))
        block = np.asarray(source[rows])
        for name, cols in selections.items():
            out[name][rows] = block[:, cols]
    return out


def score_variant(data, folds, caches_or_matrix, k_cap=FROZEN_K):
    """Tune C at a fixed PCA size; returns the tuning record."""

    started = time.perf_counter()
    if isinstance(caches_or_matrix, list):
        caches = caches_or_matrix
    else:
        caches = verifier.prepare_folds(replace(data, residual=caches_or_matrix), folds, k_cap)
    rank = min(c.rank for c in caches)
    k = min(k_cap, rank)
    joined = [replace(c, control_train=np.column_stack((c.control_train, c.residual_train[:, :k])),
                      control_validation=np.column_stack((c.control_validation, c.residual_validation[:, :k])))
              for c in caches]
    pca_seconds = time.perf_counter() - started
    result = verifier.tune(replace(data, residual=None), folds, False, (None, 0.01), caches=joined)
    if result.used_fallback:
        raise RuntimeError("no valid training CV result")
    return {"k": k, "fold_rank_min": rank, "c": result.c, "cv": result.score, "grid_scores": result.grid_scores,
            "extensions": result.extensions, "excluded_points": [list(p) for p in result.excluded_points],
            "solver": verifier.SOLVER, "pca_seconds": round(pca_seconds, 1),
            "seconds": round(time.perf_counter() - started, 1)}


def main(argv=None, source_override=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--scratch", type=Path, default=None)
    parser.add_argument("--configuration", default=CONFIGURATION)
    parser.add_argument("--dry-run", action="store_true", help="two C values, no C extension")
    args = parser.parse_args(argv)
    if args.dry_run:
        verifier.C_GRID = (0.01, 0.1)
        verifier.MAX_C_EXTENSIONS = 0
    from scripts.stage3.followup_fit import read_matrices, residual_matrix, training_rows

    started = time.perf_counter()
    rows, fold_map = training_rows(args.configuration)
    folds = np.array([fold_map[row.problem_id] for row in rows])
    control, _ = read_matrices(rows, args.out / "no-extra-text", None)
    data = verifier.Data(np.array([int(r.correct) for r in rows]), np.array([r.problem_id for r in rows]),
                         np.array([r.subject for r in rows]), control, None)
    if source_override is not None:
        source, (layers, summaries, hidden) = source_override
    else:
        source = residual_matrix(rows, args.scratch or args.out / "scratch")
        layers, summaries, hidden = shape_of(rows)
    if source.shape[1] != layers * summaries * hidden:
        raise ValueError(f"residual width {source.shape[1]} is not {layers} x {summaries} x {hidden}")
    print(json.dumps({"rows": len(rows), "control_columns": control.shape[1], "residual_columns": source.shape[1],
                      "layout": [layers, summaries, hidden], "load_seconds": round(time.perf_counter() - started)}),
          flush=True)
    provenance = {"code": sha256_file(Path(__file__)), "configuration": args.configuration,
                  "folds": sha256_file(train_cv.fold_file(args.configuration)),
                  "labels": train_cv._lock_digest(sorted({r.run_id for r in rows})), "dry_run": args.dry_run,
                  "solver": verifier.SOLVER, "fixed_pca_size_cap": FROZEN_K}
    args.out.mkdir(parents=True, exist_ok=True)
    selections = {v: columns(v, layers, summaries, hidden) for v in args.variants}
    matrices = extract(source, {v: c for v, c in selections.items() if c is not None})
    for variant in args.variants:
        target = args.out / f"{variant}.json"
        if target.exists() and json.loads(target.read_text())["provenance"] == provenance:
            continue
        print(f"VARIANT {variant}", flush=True)
        if variant == "all":
            _, _, meta = train_cv.load(args.configuration, residual=False, control=False)
            caches = verifier.load_caches(train_cv.cache_dir(args.configuration), data, folds,
                                          train_cv._cache_key(meta))
            record = score_variant(data, folds, caches if caches is not None else source)
            record["used_frozen_fold_caches"] = caches is not None
        else:
            record = score_variant(data, folds, matrices.pop(variant))
        record["columns"] = int(source.shape[1] if selections[variant] is None else len(selections[variant]))
        write_json(target, {"variant": variant, "provenance": provenance, **record})
        print(json.dumps({"variant": variant, "cv": record["cv"], "c": record["c"], "k": record["k"],
                          "seconds": record["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
