"""Evaluate the matched refit (exploratory, post hoc).

Joins the label-free Kaggle scores (results/<config>/scores.json) with the
locked evaluation labels, once, and compares with the paired bootstrap:

  matched minus logprob control   the matched comparison (both batched solver)
  matched minus frozen hidden-state verifier
  matched minus majority vote     (selection)
  references: frozen hidden-state minus frozen control, logprob minus frozen control

The logprob control's scores are recomputed from the saved text-control fits.
Evaluations as in the frozen evaluation: MATH held-out subject (held-out fits),
MATH familiar subject and ZebraLogic (all-subject fits).

  python -m analysis.followups.matched.matched_eval --config qwen3-4b-nonthinking-pooled
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np  # noqa: E402

from analysis.followups import text_control as tc  # noqa: E402
from analysis import evaluate, main_eval, metrics  # noqa: E402
from analysis.common import ANALYSIS, sha256_file, write_json  # noqa: E402

RESULTS = ANALYSIS / "followup/matched"


def summarize(candidates, env, methods):
    solutions = [main_eval.to_solution(c, env.assignments) for c in candidates]
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    table = evaluate.selections(solutions, methods, 8)
    ranking = {m: evaluate.ranking_aucs(solutions, scores) for m, scores in methods.items()}
    selection = {m: {p: row[m] for p, row in table.items()} for m in (*methods, "majority")}
    pairs = (("matched", "logprob"), ("matched", "frozen_residual"), ("frozen_residual", "frozen_control"),
             ("logprob", "frozen_control"))

    def paired(tables, chosen):
        out = {}
        for a, b in chosen:
            interval = metrics.paired_bootstrap({p: v - tables[b][p] for p, v in tables[a].items()}, strata, units)
            out[f"{a}_minus_{b}"] = {**interval, "verdict": evaluate.verdict(interval)}
        return out

    return {"problems": len(table), "mixed": len(ranking["frozen_control"]),
            "ranking": {m: metrics.ranking_summary(t, strata)["value"] for m, t in ranking.items()},
            "selection": {m: metrics.ranking_summary(t, strata)["value"] for m, t in selection.items()},
            "ranking_differences": paired(ranking, pairs),
            "selection_differences": paired(selection, (*pairs, ("matched", "majority"), ("logprob", "majority")))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=sorted(tc.ARM_OF))
    parser.add_argument("--fits", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    arm = tc.ARM_OF[args.config]
    folder = RESULTS / args.config
    fits = args.fits or folder
    scores_path = args.scores or folder / "scores.json"
    output = args.out or folder / "evaluation.json"
    saved = json.loads(scores_path.read_text())
    if saved["dry_run"] or saved["config"] != args.config:
        raise ValueError("scores are from a dry run or another configuration")
    fit_hashes = {p.stem: sha256_file(p) for p in fits.glob("*.npz")}
    if fit_hashes != saved["fit_hashes"]:
        raise ValueError("collected fits differ from the fits the scores were made with")
    logprob = {}
    setattr(sys.modules["__main__"], "Boosted", tc.Boosted)  # the pickles were written by text_control.py run as __main__
    for path in (tc.WORK / args.config).glob("*.pkl"):
        with path.open("rb") as handle:
            logprob[path.stem] = pickle.load(handle)["logprob"]
    env = main_eval.Env(stream=lambda *a: None, residual_matrix=lambda *a: None)
    from scripts.stage3.followup_saved import load_scores
    frozen = load_scores()[arm.name]
    result = {"status": "Exploratory, post hoc (labels unsealed December 5, 2026). Fits tuned on frozen MATH "
                        "training folds only; evaluation labels joined once, here, after all fits and scores were saved.",
              "configuration": args.config,
              "inputs": {"scores": sha256_file(scores_path), "fits": fit_hashes,
                         "frozen_predictions": sha256_file(main_eval.OUT / "predictions.jsonl")},
              "fits": {p.stem: json.loads(str(np.load(p)["metadata"])) for p in sorted(fits.glob("*.npz"))}}
    for p in result["fits"].values():
        p.pop("grid_scores", None)
    evaluations = (("math_held_out", "math", arm.math_runs, "held_out"),
                   ("math_familiar", "math", arm.math_runs, "all"),
                   ("zebra_math_trained", "zebra", arm.logic_runs, "all"))
    for name, domain, runs, kind in evaluations:
        candidates = [c for run in runs for c in main_eval.load_candidates(
            env, run, lambda problem, assignment: problem["domain"] == domain) if c.sample_index < 8]
        matched = saved["scores"][domain][kind]
        if set(matched) != {c.solution_id for c in candidates}:
            raise ValueError(f"{name}: matched scores do not cover exactly the evaluation candidates")
        control, stats = tc.features([c.run_id for c in candidates], [c.solution_id for c in candidates])
        parts = ([f"held-out-{env.assignments[c.problem_id]['subject']}" for c in candidates] if kind == "held_out"
                 else ["all-subjects"] * len(candidates))
        lp = {}
        for part in set(parts):
            idx = np.flatnonzero(np.asarray(parts) == part)
            values = logprob[part].score(np.column_stack((control[idx], stats[idx])))
            lp.update(zip([candidates[i].solution_id for i in idx], values.tolist()))
        methods = {"frozen_control": frozen[kind]["control"], "frozen_residual": frozen[kind]["residual"],
                   "logprob": lp, "matched": matched}
        result[name] = summarize(candidates, env, methods)
        print(name, json.dumps({k: result[name][k] for k in ("problems", "mixed", "ranking")}), flush=True)
    write_json(output, result)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
