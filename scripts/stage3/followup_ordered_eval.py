"""Evaluate fitted ordered-text verifiers on the original 4B test sets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from analysis import drive_features, evaluate, fit_math, main_eval, metrics, splits, verifier
from analysis.common import sha256_file, write_json
from scripts.stage3.followup_fit import ORDERED_TEXT, OUT, ordered_matrix
from scripts.stage3.followup_saved import EVALUATION, load_scores
from analysis.text_features import control_matrix


class ScoreRow(NamedTuple):
    solution_id: str
    run_id: str
    problem_id: str
    domain: str


def unlabeled_rows(env, runs, domain):
    for run in runs:
        with np.load(env.text / f"{run}.npz") as features:
            for sid, pid, index in zip(features["solution_ids"], features["problem_ids"], features["sample_index"]):
                if index >= 8 or splits.is_training(pid, env.assignments):
                    raise ValueError(f"{run} contains rows outside the ordered-text evaluation")
                yield ScoreRow(str(sid), run, str(pid), domain)


def partition_of(candidate, env):
    if candidate.domain == "math":
        return f"held-out-{env.assignments[candidate.problem_id]['subject']}"
    return "all-subjects"


def dry_run_sample(rows, env, models, per_run=3):
    """The first few problems of each run whose partition has a fit, for the CPU dry run."""

    kept, problems = [], defaultdict(list)
    for row in rows:
        if partition_of(row, env) not in models:
            continue
        seen = problems[row.run_id]
        if row.problem_id not in seen:
            if len(seen) == per_run:
                continue
            seen.append(row.problem_id)
        kept.append(row)
    return kept


def fitted_scores(candidates, env, models, ordered):
    by_run = defaultdict(list)
    for candidate in candidates:
        by_run[candidate.run_id].append(candidate)
    output = {"ordered": {}, "ordered_residual": {}}
    for run, rows in by_run.items():
        ids = [c.solution_id for c in rows]
        control = np.column_stack((control_matrix(env.text / f"{run}.npz", ids),
                                   ordered_matrix(ordered / f"{run}.npz", ids)))
        partitions = [partition_of(c, env) for c in rows]
        subsets = {p: np.flatnonzero(np.asarray(partitions) == p) for p in set(partitions)}
        base = np.empty(len(ids))
        for partition, selection in subsets.items():
            pair = models[partition]
            ordered_scores = pair["control"].score(control[selection])
            output["ordered"].update((ids[i], float(value)) for i, value in zip(selection, ordered_scores))
            combined = pair["residual"]
            base[selection] = combined.intercept + (control[selection] - combined.control_mean) @ combined.control_weights

        def add_residual(block, indices):
            values = base[indices].copy()
            block_partitions = np.array([partitions[i] for i in indices])
            for partition in set(block_partitions):
                mask = block_partitions == partition
                model = models[partition]["residual"]
                values[mask] += (block[mask].astype(np.float64) - model.residual_mean) @ model.residual_weights
            return values

        scores = drive_features.stream_scores(run, ids, add_residual, scratch_root=OUT / "scratch")
        output["ordered_residual"].update(zip(ids, scores.tolist()))
        print(f"Scored {run}", flush=True)
    return output


def summarize(candidates, env, followup, frozen):
    solutions = [main_eval.to_solution(c, env.assignments) for c in candidates]
    methods = {"pooled": frozen["control"], "pooled_residual": frozen["residual"], **followup}
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    rows = evaluate.selections(solutions, methods, 8)
    ranking = {name: evaluate.ranking_aucs(solutions, scores) for name, scores in methods.items()}
    selection = {name: {p: row[name] for p, row in rows.items()} for name in (*methods, "majority")}
    comparisons = (("ordered", "pooled"), ("ordered_residual", "ordered"), ("ordered_residual", "pooled_residual"),
                   ("pooled_residual", "ordered"))

    def paired(tables, pairs):
        return {f"{a}_minus_{b}": metrics.paired_bootstrap({p: value - tables[b][p] for p, value in tables[a].items()},
                                                           strata, units) for a, b in pairs}

    return {"problems": len(rows), "mixed": len(ranking["pooled"]),
            "ranking": {name: metrics.ranking_summary(table, strata)["value"] for name, table in ranking.items()},
            "selection": {name: metrics.ranking_summary(table, strata)["value"] for name, table in selection.items()},
            "ranking_differences": paired(ranking, comparisons),
            "selection_differences": paired(selection, (*comparisons, ("ordered_residual", "majority")))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordered-text", type=Path, default=ORDERED_TEXT)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--write-scores", action="store_true", help="Write label-free scores for local evaluation")
    stages.add_argument("--read-scores", type=Path, help="Evaluate previously generated label-free scores locally")
    parser.add_argument("--dry-run", action="store_true",
                        help="With --write-scores: score a few problems per run with whichever fits exist")
    args = parser.parse_args()
    if args.dry_run and not args.write_scores:
        parser.error("--dry-run only applies to --write-scores")
    arm = main_eval.ARMS[0]
    env = main_eval.Env()
    model_files = {"all-subjects": OUT / "ordered-fits" / "all-subjects.npz"}
    for path in (main_eval.FITS / arm.fits).glob("held-out-*.npz"):
        model_files[path.stem] = OUT / "ordered-fits" / path.name
    if args.dry_run:
        model_files = {name: path for name, path in model_files.items() if path.exists()}
    models: dict[str, dict[str, verifier.FittedVerifier]] = {}
    for name, path in model_files.items():
        models[name], provenance = fit_math.load_pair(path)
        if provenance["inputs"]["frozen_fit"] != sha256_file(main_eval.FITS / arm.fits / path.name):
            raise ValueError(f"{path}: fit used different frozen settings")
        if provenance["inputs"].get("dry_run", False) != args.dry_run:
            raise ValueError(f"{path}: dry-run fits and real fits must not be mixed")
    sources = (("math", arm.math_runs, "held_out"), ("zebra", arm.logic_runs, "all"))
    fit_hashes = {n: sha256_file(p) for n, p in model_files.items()}
    if args.write_scores:
        result = {}
        for domain, runs, _ in sources:
            rows = list(unlabeled_rows(env, runs, domain))
            if args.dry_run:
                rows = dry_run_sample(rows, env, models)
            result[domain] = fitted_scores(rows, env, models, args.ordered_text)
        write_json(OUT / "ordered-text-scores.json", {"fit_hashes": fit_hashes, "dry_run": args.dry_run,
                                                      "scores": result})
        return
    saved = json.loads(args.read_scores.read_text()) if args.read_scores else None
    if saved and saved.get("dry_run"):
        raise ValueError("dry-run scores cannot be evaluated")
    if saved and saved["fit_hashes"] != fit_hashes:
        raise ValueError("saved scores used different ordered-text fits")
    baseline = load_scores()[arm.name]
    result = {"inputs": {"frozen_predictions": sha256_file(EVALUATION / "predictions.jsonl"), "fit_hashes": fit_hashes},
              "status": "Secondary comparison using fixed MATH training and evaluation splits."}
    if saved:
        result["inputs"]["label_free_scores"] = sha256_file(args.read_scores)
    for domain, runs, fit in sources:
        candidates = [row for run in runs for row in main_eval.load_candidates(
            env, run, lambda problem, assignment: problem["domain"] == domain)]
        scores = saved["scores"][domain] if saved else fitted_scores(candidates, env, models, args.ordered_text)
        if any(set(table) != {c.solution_id for c in candidates} for table in scores.values()):
            raise ValueError(f"{domain}: label-free score IDs differ from the locked evaluation candidates")
        result[domain] = summarize(candidates, env, scores, baseline[fit])
    write_json(OUT / "ordered-text-evaluation.json", result)


if __name__ == "__main__":
    main()
