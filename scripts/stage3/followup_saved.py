"""Analyze the frozen predictions and production timing without refitting."""

from __future__ import annotations

import argparse

import json
from collections import Counter, defaultdict

import numpy as np

from analysis import evaluate, main_eval, metrics
from analysis.common import ANALYSIS, read_jsonl, sha256_file, write_json

OUT = ANALYSIS / "followup"
EVALUATION = ANALYSIS / "evaluation"
SELECTION_RULES = ("residual", "control", "majority")


def load_scores() -> dict:
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    with (EVALUATION / "predictions.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["fit"] in ("held_out", "all"):
                scores[row["arm"]][row["fit"]][row["verifier"]][row["solution_id"]] = row["score"]
    return scores


def by_problem(solutions):
    groups = defaultdict(list)
    for solution in solutions:
        groups[solution.problem_id].append(solution)
    return {problem: sorted(rows, key=lambda row: row.sample_index) for problem, rows in groups.items()}


def verify_accuracy(rows, frozen, strata):
    for rule, expected in frozen.items():
        accuracy = metrics.ranking_summary({p: row[rule] for p, row in rows.items()}, strata)["value"]
        if abs(accuracy - expected) > 1e-12:
            raise ValueError(f"{rule}: {accuracy} differs from the frozen accuracy {expected}")


def selection_diagnostic(candidates, env, scores, frozen):
    solutions = [main_eval.to_solution(c, env.assignments) for c in candidates]
    groups = by_problem(solutions)
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    selections = evaluate.selections(solutions, scores, 8)
    verify_accuracy(selections, frozen["selection"]["8"]["accuracy"], strata)
    ranks = {rule: evaluate.ranking_aucs(solutions, scores[rule]) for rule in ("residual", "control")}
    counts = {p: sum(row.correct for row in rows) for p, rows in groups.items()}
    result = {"all_wrong": sum(n == 0 for n in counts.values()), "all_correct": sum(n == 8 for n in counts.values()),
              "mixed_bins": []}
    for lo, hi in ((1, 1), (2, 3), (4, 7)):
        ids = [p for p, n in counts.items() if lo <= n <= hi]
        result["mixed_bins"].append({
            "correct_count_range": [lo, hi], "problems": len(ids),
            "per_subject": dict(Counter(strata[p] for p in ids)),
            "accuracy": {rule: metrics.ranking_summary({p: selections[p][rule] for p in ids}, strata)["value"]
                         for rule in SELECTION_RULES},
            "ranking": {rule: metrics.ranking_summary({p: ranks[rule][p] for p in ids}, strata)["value"]
                        for rule in ranks},
            "residual_minus_majority": metrics.paired_bootstrap(
                {p: selections[p]["residual"] - selections[p]["majority"] for p in ids}, strata, units),
            "residual_only_correct": sum(selections[p]["residual"] > selections[p]["majority"] for p in ids),
            "majority_only_correct": sum(selections[p]["majority"] > selections[p]["residual"] for p in ids),
        })
    return result


def compare_at_thinking_cost(groups, env, scores, frozen):
    result = {}
    for domain in ("math", "logic"):
        cost = frozen["cost"][domain]
        limit = cost["thinking_comparator"]["generation_seconds_per_problem"]
        candidates = groups[f"panel_{domain}"]
        if any(c.gpu != main_eval.COST_REFERENCE_GPU or c.state_pass_seconds is None for c in candidates):
            raise ValueError(f"{domain}: missing direct T4 generation or state timing")
        solutions = [main_eval.to_solution(c, env.assignments) for c in candidates]
        strata = {s.problem_id: s.stratum for s in solutions}
        units = {s.problem_id: s.unit for s in solutions}
        thinking = {c.problem_id: float(c.correct) for c in groups["comparator"] if c.domain == candidates[0].domain}
        if set(thinking) != set(strata):
            raise ValueError(f"{domain}: thinking and non-thinking problems differ")
        verify_accuracy(evaluate.selections(solutions, scores, 8),
                        frozen["panel"][domain]["selection"]["8"]["accuracy"], strata)
        generation = {int(n): seconds for n, seconds in cost["generation_seconds_per_problem_by_prefix"].items()}
        state = {n: sum(c.state_pass_seconds for c in candidates if c.sample_index < n) / len(thinking)
                 for n in generation}
        np.testing.assert_allclose(state[8], cost["state_pass_seconds_per_problem_first_8"], rtol=1e-12)
        rows = []
        for reads_states, rules in ((False, ("majority", "logprob", "control", "control_weighted")),
                                   (True, ("residual", "residual_weighted"))):
            gpu_costs = {n: sec + (state[n] if reads_states else 0) for n, sec in generation.items()}
            n = max(n for n, sec in gpu_costs.items() if sec <= limit)
            selections = evaluate.selections(solutions, scores, n)
            lengths = [c.generated_tokens for c in candidates if c.sample_index < n]
            for rule in rules:
                rows.append({"rule": rule, "candidates": n, "t4_seconds_per_problem": gpu_costs[n],
                             "state_seconds_per_problem": state[n] if reads_states else 0,
                             "generated_tokens_per_problem": sum(lengths) / len(thinking),
                             "accuracy": metrics.ranking_summary({p: row[rule] for p, row in selections.items()}, strata)["value"],
                             "thinking_minus_rule": metrics.paired_bootstrap(
                                 {p: thinking[p] - selections[p][rule] for p in thinking}, strata, units)})
        result[domain] = {
            "problems": len(thinking), "budget_t4_seconds_per_problem": limit,
            "thinking_accuracy": metrics.ranking_summary(thinking, strata)["value"],
            "thinking_generated_tokens_per_problem": sum(c.generated_tokens for c in groups["comparator"]
                                                          if c.domain == candidates[0].domain) / len(thinking),
            "peak_state_pass_gpu_bytes": cost["peak_state_pass_gpu_bytes"], "rules": rows,
        }
    return result


def resource_rows(arm, env):
    per_run = []
    for run in (*arm.math_runs, *arm.logic_runs, *arm.panel_runs):
        folder = env.main / run / "model-run"
        records = [r for p in (folder / "features").glob("part-*.jsonl") for r in read_jsonl(p)]
        sizes = []
        for shard, digest in {r["shard_path"]: r["shard_sha256"] for r in records}.items():
            receipt = json.loads((folder / "transfer-receipts" / f"{shard}.json").read_text())
            if receipt["sha256"] != digest:
                raise ValueError(f"{run}/{shard}: receipt and feature record disagree")
            sizes.append(receipt["size"])
        text = json.loads((env.text / f"{run}.json").read_text())
        per_run.append({"run": run, "solutions": len(records), "compressed_archive_bytes_all_three_families": sum(sizes),
                        "text_build_wall_seconds_including_io": text["seconds"],
                        "minilm_cpu_wall_seconds": text["minilm_seconds"], "text_feature_rows": text["solutions"]})
    return per_run


def resource_accounting(per_run, frozen):
    total_solutions = sum(row["solutions"] for row in per_run)
    return {"runs": per_run, "archive_bytes_per_solution_all_three_families":
            sum(row["compressed_archive_bytes_all_three_families"] for row in per_run) / total_solutions,
            "pooled_text_build_wall_seconds_per_solution_including_io":
            sum(row["text_build_wall_seconds_including_io"] for row in per_run) /
            sum(row["text_feature_rows"] for row in per_run),
            "aggregate_frozen_verifier_cpu_seconds_per_solution": frozen["cost"]["verifier_cpu_seconds_per_solution"]}


def precision_table(reports):
    # Planning estimates for the original allocation, from the Stage 3 design.
    projections = ((168, .053, 98, .069), (126, .061, 38, .111), (21, .150, 21, .150))
    output = []
    for arm, projected in zip(main_eval.ARMS[:3], projections):
        final = reports[arm.name]
        original = reports.get(f"{arm.name} (original allocation)", final)
        for field, mixed, half_width in (("math_held_out", *projected[:2]), ("logic_transfer", *projected[2:])):
            output.append({"arm": arm.name, "analysis": field, "projected_mixed": mixed,
                           "projected_half_width": half_width,
                           "projection_subset": "2–4 houses" if field == "logic_transfer" and arm == main_eval.ARMS[0]
                           else None, "original": original[field]["ranking"], "final": final[field]["ranking"]})
    return output


def run(env, resources=None):
    scores = load_scores()
    reports = {row["arm"]: row for row in json.loads((EVALUATION / "summary.json").read_text())["arms"]}
    result = {"inputs": {p.name: sha256_file(p) for p in (EVALUATION / "predictions.jsonl", EVALUATION / "summary.json",
                                                         env.frozen / "eval-labels.json")}, "selection_diagnostic": {},
              "precision": precision_table(reports)}
    for arm in main_eval.ARMS[:2]:
        report = reports[arm.name]
        if arm == main_eval.ARMS[0]:
            groups = main_eval.load_groups(env, arm)
            result["equal_thinking_budget"] = compare_at_thinking_cost(groups, env, scores[arm.name]["all"], report)
            per_run = resource_rows(arm, env) if resources is None else resources
            result["resources"] = resource_accounting(per_run, report)
            candidates = groups["math"]
        else:
            candidates = [c for run in arm.math_runs for c in main_eval.load_candidates(
                env, run, lambda problem, assignment: problem["domain"] == "math")]
        result["selection_diagnostic"][arm.name] = selection_diagnostic(
            candidates, env, scores[arm.name]["held_out"], report["math_held_out"])
        print(arm.name, flush=True)
    return result


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = run(main_eval.Env())
    path = OUT / "saved-predictions.json"
    write_json(path, result)
    print(path)


if __name__ == "__main__":
    main()
