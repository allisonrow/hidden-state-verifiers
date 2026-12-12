"""Recompute the manuscript's statistical results from the released candidate inputs and scores."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from analysis import main_eval, selection_pairwise
from analysis.candidate_records import RECORDS
from analysis.common import ANALYSIS, write_json
from analysis.followups import text_control
from analysis.followups.matched import matched_eval
from scripts.stage3 import followup_ordered_eval, followup_saved

FOLLOWUP = ANALYSIS / "followup"


def read(path: Path):
    return json.loads(path.read_bytes())


def verify(actual, expected, name):
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key in expected:
            verify(actual[key], expected[key], f"{name}/{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (value, target) in enumerate(zip(actual, expected)):
            verify(value, target, f"{name}/{index}")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{name}: {actual!r} differs from {expected!r}")
    elif actual != expected:
        raise ValueError(f"{name}: values differ")


def core(env, frozen, out):
    saved_summary = read(main_eval.OUT / "summary.json")
    arms = {arm.name: arm for arm in main_eval.ARMS}
    reports = []
    candidate_counts = []
    for expected in saved_summary["arms"]:
        arm = arms[expected["arm"]]
        groups = main_eval.load_groups(env, arm)
        inputs = main_eval.ArmInputs(arm, groups, frozen[arm.name],
                                     expected["settings"], expected["timing"])
        report = main_eval.analyze_arm(inputs, env.assignments, env.resamples)
        verify(main_eval._plain(report), {key: value for key, value in expected.items() if key != "seconds"},
               arm.name)
        reports.append(report)
        if arm.role == "primary":
            for domain, label in (("math", "MATH"), ("logic", "ZebraLogic"), ("matharena", "MathArena")):
                if domain not in groups:
                    continue
                correct = Counter()
                for candidate in groups[domain]:
                    if candidate.sample_index < main_eval.PRIMARY_N:
                        correct[candidate.problem_id] += candidate.correct
                counts = Counter(correct.values())
                candidate_counts.append([arm.name, label, len(correct), counts[0],
                                         len(correct) - counts[0] - counts[8], counts[8]])
        print(f"Verified {arm.name}", flush=True)
    write_json(out / "summary.json", main_eval._plain({"note": saved_summary["note"], "arms": reports}))
    main_eval.export_tables_and_figures(reports, out, saved_summary["note"])
    with (out / "tables/candidate-counts.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("Configuration", "Benchmark", "Problems", "None correct", "Mixed", "All correct"))
        writer.writerows(candidate_counts)


def selection_intervals(env, frozen, out):
    intervals = selection_pairwise.run(env=env)
    expected = read(main_eval.OUT / "selection-pairwise-intervals.json")
    verify(intervals["arms"], expected["arms"], "selection rule intervals")
    write_json(out / "selection-pairwise-intervals.json", main_eval._plain(intervals))
    print("Verified the pairwise selection intervals", flush=True)


def controls(env, frozen, out):
    text_results = FOLLOWUP / "text-control"
    matched_folder = FOLLOWUP / "matched" / "qwen3-4b-nonthinking-pooled"
    matched_scores = read(matched_folder / "scores.json")["scores"]
    matched_expected = read(matched_folder / "evaluation.json")
    matched = {key: matched_expected[key] for key in ("status", "configuration", "inputs", "fits")}
    for config, arm in text_control.ARM_OF.items():
        folder = text_results / config
        with gzip.open(folder / "scores.json.gz", "rt") as source:
            saved_scores = json.load(source)
        expected = read(folder / "evaluation.json")
        verify(saved_scores["fits"], expected["inputs"]["fits"], f"{config} fit checksums")
        result = {key: expected[key] for key in ("status", "configuration", "arm", "inputs")}
        for name, domain, runs, fit in (
            ("math_held_out", "math", arm.math_runs, "held_out"),
            ("math_familiar", "math", arm.math_runs, "all"),
            ("zebra_math_trained", "zebra", arm.logic_runs, "all"),
        ):
            candidates = [c for run in runs for c in main_eval.load_candidates(
                env, run, lambda problem, assignment: problem["domain"] == domain) if c.sample_index < 8]
            new = saved_scores["scores"][name]
            ids = {c.solution_id for c in candidates}
            if any(scores.keys() != ids for scores in new.values()):
                raise ValueError(f"{config}/{name}: score IDs differ from released candidates")
            baseline = {"frozen_control": frozen[arm.name][fit]["control"],
                        "frozen_residual": frozen[arm.name][fit]["residual"]}
            result[name] = text_control.summarize(candidates, env, {**baseline, **new})
            verify(result[name], expected[name], f"{config}/{name}")
            if arm == main_eval.ARMS[0]:
                matched[name] = matched_eval.summarize(
                    candidates, env, {**baseline, "logprob": new["logprob"], "matched": matched_scores[domain][fit]},
                )
                verify(matched[name], matched_expected[name], f"matched refit/{name}")
        write_json(out / "text-control" / config / "evaluation.json", result)
        print(f"Verified stronger text controls for {config}", flush=True)
    write_json(out / "matched" / "evaluation.json", matched)
    print("Verified the matched refit", flush=True)


def other_followups(env, frozen, out):
    arm = main_eval.ARMS[0]
    ordered = read(FOLLOWUP / "ordered-text-scores.json")["scores"]
    expected = read(FOLLOWUP / "ordered-text-evaluation.json")
    result = {key: expected[key] for key in ("status", "inputs")}
    for domain, runs, fit in (("math", arm.math_runs, "held_out"), ("zebra", arm.logic_runs, "all")):
        candidates = [c for run in runs for c in main_eval.load_candidates(
            env, run, lambda problem, assignment: problem["domain"] == domain)]
        result[domain] = followup_ordered_eval.summarize(candidates, env, ordered[domain], frozen[arm.name][fit])
        verify(result[domain], expected[domain], f"ordered text/{domain}")
    write_json(out / "ordered-text-evaluation.json", result)

    resources = read(FOLLOWUP / "resource-records.json")
    diagnostics = followup_saved.run(env, resources)
    verify(diagnostics, read(FOLLOWUP / "saved-predictions.json"), "selection and compute diagnostics")
    write_json(out / "saved-predictions.json", diagnostics)
    print("Verified ordered text, selection by correct count, precision, and equal-budget comparisons", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    runners = {"core": core, "intervals": selection_intervals, "controls": controls, "followups": other_followups}
    parser.add_argument("--sections", nargs="+", choices=tuple(runners), default=tuple(runners))
    args = parser.parse_args()
    with gzip.open(RECORDS, "rt") as source:
        env = main_eval.Env(compact_records=json.load(source))
    frozen = {}
    for (arm, fit), scores in selection_pairwise.load_scores(main_eval.OUT / "predictions.jsonl").items():
        frozen.setdefault(arm, {})[fit] = scores
    for name in args.sections:
        runners[name](env, frozen, args.out)


if __name__ == "__main__":
    main()
