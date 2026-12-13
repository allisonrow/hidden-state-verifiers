"""Analyze the process-reward-model scores with the paper's own evaluation code.

Exploratory, post hoc follow-up (December 12, 2026). This plan was written before any score was
seen. For each non-thinking setting (Qwen3-4B and Qwen3-1.7B; held-out-subject fits on MATH and
MATH-trained fits on ZebraLogic, as in the paper's Table 3), at eight candidates:

Primary, with the minimum step reward as the PRM's score:
  - selection accuracy of the PRM's top-scoring candidate, and paired differences PRM minus majority
    vote, PRM minus the hidden-state verifier, and PRM minus the control verifier;
  - ranking accuracy (within-problem AUC over mixed problems), and paired differences PRM minus the
    hidden-state verifier and PRM minus the control verifier.
Secondary (descriptive): other aggregates of the step rewards (last step, product, mean), and the
PRM-weighted vote (with the PRM score passed as a logit, the scale the vote expects; corrected after review 1). Verdict words follow the paper's rule: a practical gain needs the paired 95%
interval entirely above one point.

  python -B followups/prm/analyze_prm.py [--scores FILE ...] [--out DIR]   # from the release root
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

from analysis import evaluate, main_eval, selection_pairwise
from analysis.candidate_records import RECORDS
from analysis.metrics import paired_bootstrap, ranking_summary

HERE = Path(__file__).resolve().parent
SETTINGS = (("qwen3-4b-nonthinking", "math", "held_out"), ("qwen3-4b-nonthinking", "logic", "all"),
            ("qwen3-1.7b-nonthinking", "math", "held_out"), ("qwen3-1.7b-nonthinking", "logic", "all"))
AGGREGATES = {
    "min": min,
    "last": lambda r: r[-1],
    "product": lambda r: math.exp(sum(math.log(max(x, 1e-12)) for x in r)),
    "mean": lambda r: sum(r) / len(r),
}


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def load_prm(paths: list[Path]) -> dict[str, list[float]]:
    rewards: dict[str, list[float]] = {}
    for path in paths:
        for line in path.open():
            row = json.loads(line)
            rewards.setdefault(row["solution_id"], row["step_rewards"])
    return rewards


def verdict(interval: dict) -> str:
    return evaluate.verdict(interval)


def pct(interval: dict) -> dict:
    return {"estimate": 100 * interval["estimate"], "low": 100 * interval["low"], "high": 100 * interval["high"],
            "verdict": verdict(interval)}


def analyze(env, frozen, rewards: dict[str, list[float]]) -> dict:
    arms = {a.name: a for a in main_eval.ARMS}
    report = {}
    for arm_name, domain, fit in SETTINGS:
        groups = main_eval.load_groups(env, arms[arm_name])
        solutions = [s for s in main_eval._solutions(groups[domain], env.assignments) if s.sample_index < 8]
        missing = [s.solution_id for s in solutions if s.solution_id not in rewards]
        if missing:
            raise ValueError(f"{arm_name} {domain}: {len(missing)} candidates have no PRM score, e.g. {missing[:2]}")
        strata = {s.problem_id: s.stratum for s in solutions}
        units = {s.problem_id: s.unit for s in solutions}
        hidden = frozen[(arm_name, fit)]["residual"]
        control = frozen[(arm_name, fit)]["control"]
        tables = {"hidden": hidden, "control": control}
        for name, aggregate in AGGREGATES.items():
            # Stored as a logit: the weighted vote applies a sigmoid to verifier scores (voting.weighted_vote),
            # and the logit leaves the order, hence selection and ranking, unchanged.
            tables[f"prm_{name}"] = {s.solution_id: logit(aggregate(rewards[s.solution_id])) for s in solutions}
        rows = evaluate.selections(solutions, tables, 8)

        def acc(method):
            return 100 * ranking_summary({p: r[method] for p, r in rows.items()}, strata)["value"]

        def diff(a, b):
            return pct(paired_bootstrap({p: r[a] - r[b] for p, r in rows.items()}, strata, units))

        aucs = {name: evaluate.ranking_aucs(solutions, table) for name, table in tables.items()}
        mixed = sorted(aucs["hidden"])

        def rank(name):
            return 100 * ranking_summary({p: aucs[name][p] for p in mixed}, strata)["value"]

        def rank_diff(a, b):
            return pct(paired_bootstrap({p: aucs[a][p] - aucs[b][p] for p in mixed}, strata, units))

        key = f"{arm_name}/{domain}"
        report[key] = {
            "problems": len(rows), "mixed_problems": len(mixed),
            "selection_accuracy": {m: acc(m) for m in ("prm_min", "hidden", "control", "majority", "random_check",
                                                        "oracle", "prm_min_weighted", "prm_last", "prm_product",
                                                        "prm_mean") if m != "random_check"},
            "selection_differences": {"prm_min - majority": diff("prm_min", "majority"),
                                      "prm_min - hidden": diff("prm_min", "hidden"),
                                      "prm_min - control": diff("prm_min", "control"),
                                      "prm_min_weighted - majority": diff("prm_min_weighted", "majority")},
            "ranking_accuracy": {name: rank(name) for name in tables},
            "ranking_differences": {"prm_min - hidden": rank_diff("prm_min", "hidden"),
                                    "prm_min - control": rank_diff("prm_min", "control")},
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", default=[HERE / "outputs" / "prm-scores.jsonl"])
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    parser.add_argument("--check-with-hidden", action="store_true",
                        help="pipeline check: use the hidden-state verifier's scores as fake one-step PRM rewards")
    args = parser.parse_args()
    with gzip.open(RECORDS, "rt") as source:
        env = main_eval.Env(compact_records=json.load(source))
    frozen = selection_pairwise.load_scores(main_eval.OUT / "predictions.jsonl")
    if args.check_with_hidden:
        rewards = {}
        for arm_name, domain, fit in SETTINGS:
            for sid, score in frozen[(arm_name, fit)]["residual"].items():
                rewards.setdefault(sid, [score])
    else:
        rewards = load_prm(args.scores)
    report = analyze(env, frozen, rewards)
    args.out.mkdir(parents=True, exist_ok=True)
    name = "prm-analysis-check.json" if args.check_with_hidden else "prm-analysis.json"
    (args.out / name).write_text(json.dumps(report, indent=2) + "\n")
    for key, r in report.items():
        s, d, rk, rd = r["selection_accuracy"], r["selection_differences"], r["ranking_accuracy"], r["ranking_differences"]
        fmt = lambda x: f"{x['estimate']:+.1f} [{x['low']:.1f}, {x['high']:.1f}] {x['verdict']}"
        print(f"{key}: problems {r['problems']}, mixed {r['mixed_problems']}")
        print(f"  selection PRM {s['prm_min']:.1f}  hidden {s['hidden']:.1f}  control {s['control']:.1f}  "
              f"majority {s['majority']:.1f}  oracle {s['oracle']:.1f}  PRM-weighted {s['prm_min_weighted']:.1f}")
        print(f"  PRM-majority {fmt(d['prm_min - majority'])}; PRM-hidden {fmt(d['prm_min - hidden'])}")
        print(f"  ranking PRM {rk['prm_min']:.1f}  hidden {rk['hidden']:.1f}  control {rk['control']:.1f};  "
              f"PRM-hidden {fmt(rd['prm_min - hidden'])}")


if __name__ == "__main__":
    main()
