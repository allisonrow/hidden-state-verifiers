"""Paired intervals between every pair of selection rules, for bolding the paper's selection table.

The main evaluation (``analysis.main_eval``) saved paired intervals only for
residual selection against each other rule. This script adds the other pairs
at N = 8 with the same per-problem selections (``evaluate.selections``), the
same equal-subject weighting on MATH, the same puzzle-group resampling on
ZebraLogic, and the same resamples and seed (``metrics.paired_bootstrap``).

These intervals are descriptive. They were computed after the test labels
were opened, to decide which table entries share the bold type, and they are
not hypothesis tests.

Inputs: the saved verifier scores in ``predictions.jsonl``, the locked
evaluation labels and raw candidates read through ``main_eval.load_groups``
(the same verified label gate as the main evaluation), and ``summary.json``
for the reproduction check. Nothing is refit and no existing output changes.

Usage::

    .venv/bin/python -m analysis.selection_pairwise
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis import evaluate, main_eval, voting
from analysis.common import ROOT, sha256_file, write_json
from analysis.metrics import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, PRACTICAL_THRESHOLD, paired_bootstrap, ranking_summary

EVALUATION = main_eval.OUT
OUT = EVALUATION / "selection-pairwise-intervals.json"
N = main_eval.PRIMARY_N
# The five rules of the paper's selection table, in its row order.
RULES = ("average", "logprob", "control", "residual", "majority")
WEIGHTED = ("residual_weighted", "control_weighted")
LABELS = {"average": "Single candidate", "logprob": "Highest log probability", "control": "Control verifier",
          "residual": "Residual verifier", "majority": "Majority vote",
          "residual_weighted": "Residual-weighted vote", "control_weighted": "Control-weighted vote"}
# Selection evaluations in summary.json: (candidate group, score view in predictions.jsonl).
# The paper's table uses math_held_out and logic_transfer.
EVALUATIONS = {"math_held_out": ("math", "held_out"), "math_familiar": ("math", "all"),
               "logic_transfer": ("logic", "all"), "logic_diagnostic": ("logic", "diagnostic")}
# Pair orientation: <a>_minus_<b> with a earlier here, so the saved residual_minus_* and weighted-vote
# comparisons in summary.json are recomputed directly rather than by flipping signs.
PAIR_ORDER = ("residual_weighted", "control_weighted", "residual", "majority", "control", "logprob", "average")
TOLERANCE = 1e-12
# Rules whose accuracies differ by at most this much share the top observed accuracy.
TIE = 1e-12
NOTE = ("Descriptive paired 95% bootstrap intervals between selection rules at N = 8, computed after the "
        "evaluation labels were opened, to decide which entries of the paper's selection table share the "
        "bold type. They are not hypothesis tests; the predeclared H3 comparisons remain those in summary.json.")


def _interval(values: Mapping[str, float], strata, units, resamples: int) -> dict[str, Any]:
    out = paired_bootstrap(values, strata, units, resamples=resamples)
    return {k: out[k] for k in ("estimate", "low", "high", "problems")}


def bold_sets(table: Mapping[str, Mapping[str, float]], strata, units, members: Sequence[str],
              resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Which of ``members`` are bold, from per-problem correctness ``table[problem][rule]``.

    Every rule with the top observed accuracy is a best rule and is bold. Any
    other rule is bold if it is tied with at least one best rule, so the result
    does not depend on row order. Under the one-point rule, which the paper
    uses, a rule is tied unless the paired 95% interval for (best minus rule)
    lies entirely above 0.01. The zero rule (ends included) is recorded as an
    alternative that is not used.
    """

    accuracy = {r: ranking_summary({p: row[r] for p, row in table.items()}, strata)["value"] for r in members}
    top = max(accuracy.values())
    best = [r for r in members if accuracy[r] >= top - TIE]
    gaps = {b: {r: _interval({p: row[b] - row[r] for p, row in table.items()}, strata, units, resamples)
                for r in members if r not in best} for b in best}

    def tied(rule: str, test) -> bool:
        return rule in best or any(test(gaps[b][rule]) for b in best)

    return {
        "best": best,
        "best_minus": gaps,
        "bold": [r for r in members if tied(r, lambda g: g["low"] <= PRACTICAL_THRESHOLD)],
        "alternative_not_used": {
            "zero_rule": [r for r in members if tied(r, lambda g: g["low"] <= 0 <= g["high"])],
        },
    }


def pairwise(solutions: Sequence[evaluate.Solution], residual: Mapping[str, float], control: Mapping[str, float],
             weighted: bool = True, resamples: int = BOOTSTRAP_RESAMPLES, n: int = N) -> dict[str, Any]:
    """Accuracy of each rule, every pairwise interval, and the bold sets."""

    table = evaluate.selections(solutions, {"residual": residual, "control": control}, n)
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    rules = RULES + (WEIGHTED if weighted else ())
    accuracy = {r: ranking_summary({p: row[r] for p, row in table.items()}, strata)["value"] for r in rules}
    ordered = [r for r in PAIR_ORDER if r in rules]
    pairs = {f"{a}_minus_{b}": _interval({p: row[a] - row[b] for p, row in table.items()}, strata, units, resamples)
             for a, b in itertools.combinations(ordered, 2)}
    report: dict[str, Any] = {"problems": len(table), "accuracy": accuracy, "pairs": pairs, "bold": {}}
    report["bold"]["table_rules"] = bold_sets(table, strata, units, RULES, resamples)
    if weighted:
        report["bold"]["with_weighted_votes"] = bold_sets(table, strata, units, rules, resamples)
    report["candidates_sha256"] = candidates_hash(solutions)
    return report


def candidates_hash(solutions: Sequence[evaluate.Solution]) -> str:
    """SHA-256 of the cell's candidate rows that are not in predictions.jsonl: label, vote answer, log probability."""

    lines = sorted(f"{s.solution_id}\t{int(s.correct)}\t{s.mean_logprob!r}\t{voting.group_key(s.answer)}"
                   for s in solutions)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def reproduction(report: Mapping[str, Any], saved: Mapping[str, Any]) -> dict[str, Any]:
    """Largest absolute gap between recomputed and saved accuracies and intervals."""

    checks = {}
    for rule in report["accuracy"]:
        checks[f"accuracy {rule}"] = (report["accuracy"][rule], saved["accuracy"][rule])
    saved_intervals = {f"residual_minus_{b}": v for b, v in saved["residual_minus"].items()}
    if "residual_weighted" in report["accuracy"]:
        saved_intervals.update(saved["secondary_weighted_voting"]["comparisons"])
    for name, interval in saved_intervals.items():
        for key in ("estimate", "low", "high"):
            checks[f"{name} {key}"] = (report["pairs"][name][key], interval[key])
    gaps = {k: abs(mine - theirs) for k, (mine, theirs) in checks.items()}
    worst = max(gaps, key=gaps.get)
    return {"values_checked": len(gaps), "max_abs_difference": gaps[worst], "worst": worst,
            "passed": gaps[worst] <= TOLERANCE}


def load_scores(path: Path) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """``{(arm, fit view): {verifier: {solution_id: score}}}`` from ``predictions.jsonl``."""

    out: dict = defaultdict(lambda: defaultdict(dict))
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            out[(row["arm"], row["fit"])][row["verifier"]][row["solution_id"]] = row["score"]
    return out


def run(evaluation: Path = EVALUATION, resamples: int = BOOTSTRAP_RESAMPLES, *,
        env: main_eval.Env | None = None) -> dict[str, Any]:
    summary = json.loads((evaluation / "summary.json").read_text())
    scores = load_scores(evaluation / "predictions.jsonl")
    env = main_eval.Env(resamples=resamples) if env is None else env
    arms = {a.name: a for a in main_eval.ARMS}
    results: dict[str, Any] = {}
    checks: dict[str, Any] = {}
    for saved_arm in summary["arms"]:
        arm = arms[saved_arm["arm"]]
        # Only the MATH and ZebraLogic candidates; the panel, MathArena, and thinking comparator are not needed.
        arm = dataclasses.replace(arm, panel_runs=(), panel_max_n=0, matharena_runs=(), thinking_comparator=())
        groups = main_eval.load_groups(env, arm)
        results[arm.name] = {"role": saved_arm["role"]}
        for key, (group, view) in EVALUATIONS.items():
            if key not in saved_arm:
                continue
            table = scores[(arm.name, view)]
            solutions = main_eval._solutions(groups[group], env.assignments)
            if view == "diagnostic":  # as in main_eval.analyze_arm: drop puzzles from an unavailable fold
                solutions = main_eval._covered(solutions, table["residual"], table["control"])
            saved = saved_arm[key]["selection"][str(N)]
            report = pairwise(solutions, table["residual"], table["control"],
                              weighted="secondary_weighted_voting" in saved, resamples=resamples)
            check = reproduction(report, saved)
            report["reproduction"] = check
            results[arm.name][key] = report
            checks[f"{arm.name} / {key}"] = check
            print(json.dumps({"arm": arm.name, "evaluation": key, "problems": report["problems"],
                              "bold": report["bold"]["table_rules"]["bold"],
                              "reproduction_max_abs_difference": check["max_abs_difference"]}), flush=True)
    inputs = [evaluation / "predictions.jsonl", evaluation / "summary.json", env.frozen / "eval-labels.json"]
    code = [Path(__file__), *(ROOT / "analysis" / f for f in ("metrics.py", "evaluate.py", "main_eval.py",
                                                               "voting.py"))]
    return {
        "note": NOTE,
        "provenance": {
            "script": "analysis/selection_pairwise.py",
            "command": ".venv/bin/python -m analysis.selection_pairwise",
            "inputs_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs},
            "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in code},
            "resamples": resamples,
            "seed": BOOTSTRAP_SEED,
            "n": N,
            "resampling": "MATH problems within subject, subjects weighted equally; ZebraLogic related-puzzle groups",
        },
        "definitions": {
            "rules": {r: LABELS[r] for r in RULES + WEIGHTED},
            "average": "expected accuracy of one uniformly random candidate among the eight",
            "pairs": "<a>_minus_<b>: accuracy of rule a minus rule b, with a paired 95% percentile interval",
            "best": "every rule with the top observed accuracy (within 1e-12); all of them are bold, and row order "
                    "plays no part",
            "best_minus": "<best rule> -> <other rule>: accuracy of that best rule minus the other rule, with a paired "
                          "95% interval",
            "bold": "the one-point tie rule, which the paper uses: every best rule, plus every "
                    "rule tied with at least one best rule, where a rule is tied unless the paired 95% interval for "
                    "(best minus rule) lies entirely above 0.01 (one percentage point)",
            "alternative_not_used": {
                "zero_rule": "recorded for reference and not used: every best rule, plus every rule whose interval "
                             "for (best minus rule) includes 0, ends included (low <= 0 <= high), for at least one "
                             "best rule"},
            "candidates_sha256": "SHA-256 of the cell's sorted (solution ID, correct, mean log probability, vote "
                                 "answer) rows, the inputs that predictions.jsonl does not hold",
            "table_rules": "bolding among the five rules in the paper's selection table",
            "with_weighted_votes": "bolding if the two verifier-weighted votes were added as rows",
            "evaluations": {"math_held_out": "MATH, verifier trained without the test subject (paper table)",
                            "math_familiar": "MATH, all-subject verifier",
                            "logic_transfer": "ZebraLogic, MATH-trained all-subject verifier (paper table)",
                            "logic_diagnostic": "ZebraLogic, logic-trained five-fold verifier"},
        },
        "reproduction": {"tolerance": TOLERANCE, "passed": all(c["passed"] for c in checks.values()),
                         "checks": checks},
        "arms": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; move it first so no saved output is overwritten")
    report = run(args.evaluation)
    if not report["reproduction"]["passed"]:
        failed = {k: v for k, v in report["reproduction"]["checks"].items() if not v["passed"]}
        raise SystemExit(f"recomputed intervals differ from summary.json; nothing written: {failed}")
    write_json(args.out, main_eval._plain(report))
    print(json.dumps({"written": str(args.out), "reproduction": "passed"}))


if __name__ == "__main__":
    main()
