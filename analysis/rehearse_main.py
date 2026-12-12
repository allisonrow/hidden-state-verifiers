"""Rehearse the assembled main evaluation without reading any main-study label.

Two parts, both written to ``artifacts/analysis/rehearsal/main-eval-<date>/``:

1. Pilot. The pilot run ``stage2-qwen3-1.7b-nonthinking-v1`` (100 problems,
   N = 4, real responses, features, and timing) is laid out as a miniature main
   study in a temporary folder: half of each subject's MATH problems train the
   verifier fits (all-subject and seven held-out-subject pairs, saved and
   reloaded through ``fit_math``), the other half and all 50 puzzles are sealed
   evaluation data behind a temporary sealed-label pin, and the logic folds come
   from ``analysis.folds``. ``main_eval.run`` then loads, scores (streaming the
   local residual archives through ``drive_features.stream_scores``), fits the
   grouped logic diagnostic, analyzes, and exports exactly as it will for the
   main study.
2. Synthetic. Candidates for seven subjects, related logic puzzles, MathArena,
   a 64-candidate panel generated partly on a second GPU type, and a thinking
   comparator, with planted verifier signal. ``main_eval.analyze_arm`` and
   ``export`` run on them, and key numbers are recomputed independently.

Every check is recorded in ``checks.json``; the command exits non-zero if any
fails. These are engineering results; they test the code, not the hypotheses.

Usage::

    .venv/bin/python -m analysis.rehearse_main
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# The pilot archives are local, so no download happens and the 18 GiB reserve
# for a GPU session's recovery download is not needed here.
os.environ.setdefault("DLS_DISK_RESERVE_GIB", "1")

from analysis import drive_features, evaluate, folds, main_eval, splits, verifier, voting  # noqa: E402
from analysis.common import ANALYSIS, ROOT, read_jsonl, sha256_file, write_json  # noqa: E402
from analysis.fit_math import save_pair  # noqa: E402
from analysis.residual import local_matrix  # noqa: E402
from analysis import audit_train, lock_labels  # noqa: E402
from analysis.score_main import load_references, score_run, write_manifest  # noqa: E402
from analysis.text_features import control_matrix  # noqa: E402

PILOT = ROOT / "artifacts" / "stage2"
PILOT_RUN = "stage2-qwen3-1.7b-nonthinking-v1"
COMPARATOR_RUN = "stage2-qwen3-4b-thinking-screen-v1"
PILOT_PROBLEMS = ROOT / "artifacts" / "pilot" / "frozen" / "problem-list.jsonl"
PILOT_KEY = ROOT / "artifacts" / "pilot" / "frozen" / "answer-key.jsonl"
PILOT_TEXT = ANALYSIS / "rehearsal" / "text"
OUT = ANALYSIS / "rehearsal" / "main-eval-2026-12-05"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus")


class Checks:
    def __init__(self):
        self.items = []

    def __call__(self, name: str, ok: bool, detail=None):
        self.items.append({"check": name, "passed": bool(ok), **({"detail": detail} if detail is not None else {})})
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f": {detail}"), flush=True)

    @property
    def failed(self):
        return [c for c in self.items if not c["passed"]]


# Part 1: pilot --------------------------------------------------------------------------------------


def pilot_layout(work: Path, checks: Checks):
    problems = {row["problem_id"]: row for row in read_jsonl(PILOT_PROBLEMS)}
    raws = [row for p in sorted((PILOT / PILOT_RUN / "model-run" / "raw").glob("part-*.jsonl")) for row in read_jsonl(p)]
    run_problems = sorted({r["problem_id"] for r in raws})

    # Assignments: per subject, even-ranked MATH problems are training data, odd-ranked are test data.
    assignments, rank = {}, defaultdict(int)
    zebra_rows = []
    for position, pid in enumerate(run_problems):
        p = problems[pid]
        if p["domain"] == "math":
            subject = p["source_config"]
            r = rank[subject]
            rank[subject] += 1
            assignments[pid] = {"problem_id": pid, "domain": "math", "subject": subject, "order_position": r,
                                "official_split": "train" if r % 2 == 0 else "test", "sets": ["rehearsal"],
                                "shared_panel": r % 4 == 1, "related_group": None}
        else:
            row = {"problem_id": pid, "domain": "zebra", "subject": None, "official_split": None,
                   "houses": p["num_houses"], "attributes": len(p["answer_columns"]),
                   "order_position": p["source_row"], "related_group": f"size-{p['puzzle_size']}",
                   "sets": ["rehearsal"], "shared_panel": position % 2 == 0}
            assignments[pid] = row
            zebra_rows.append(row)

    # Logic folds through the same extension code the main study uses: half the puzzles are "original".
    full = folds.logic_folds(zebra_rows)
    original_ids = sorted(full)[: len(full) // 2]
    extended, stats = folds.extend_logic_folds(zebra_rows, {pid: full[pid] for pid in original_ids})
    checks("pilot logic folds: extension keeps the original half and every related group whole",
           all(extended[p] == full[p] for p in original_ids)
           and all(len({extended[r["problem_id"]] for r in zebra_rows if r["related_group"] == g}) == 1
                   for g in {r["related_group"] for r in zebra_rows}), stats)
    frozen = work / "frozen"
    frozen.mkdir()
    write_json(frozen / "folds-logic-extended.json", {"folds": extended})

    # Score both pilot runs with the current scorer, routed as the main study routes them:
    # training problems to a training-label folder, everything else to a sealed folder.
    sealed, train_labels = work / "sealed", work / "labels-train"
    references = load_references([PILOT_KEY])
    for run in (PILOT_RUN, COMPARATOR_RUN):
        score_run(PILOT / run, references, assignments, train_labels, sealed)
    write_manifest(sealed)
    scores = {row["solution_id"]: row for p in sorted(train_labels.glob("*/part-*.jsonl")) for row in read_jsonl(p)}
    try:
        splits.sealed_scores_path(frozen, sealed)
        checks("sealed-label guard refuses without a pin record", False)
    except splits.LeakageError:
        checks("sealed-label guard refuses without a pin record", True)
    pinned = sha256_file(sealed / "manifest.json")
    # A pin for another manifest must not open the sealed folder.
    write_json(frozen / splits.SEALED_PIN, {"sealed_manifest_sha256": "0" * 64})
    try:
        splits.verified_sealed_root(frozen, sealed)
        checks("sealed-label guard refuses a pin for another manifest", False)
    except splits.LeakageError:
        checks("sealed-label guard refuses a pin for another manifest", True)
    audit_dir = work / "audit"
    audit_args = ["--evaluation", "--labels", str(sealed), "--frozen", str(frozen), "--out", str(audit_dir),
                  "--main", str(PILOT), "--problems", str(PILOT_PROBLEMS), "--references", str(PILOT_KEY)]
    try:
        audit_train.main(audit_args)
        checks("evaluation-label audit is refused before the manifest is pinned", False)
    except splits.LeakageError:
        checks("evaluation-label audit is refused before the manifest is pinned", True)
    (frozen / splits.SEALED_PIN).unlink()
    splits.pin_sealed_manifest(frozen, sealed)
    # A label edited after the pin is caught by the pinned-manifest check before the checklist reads it.
    shard = sorted((sealed / PILOT_RUN).glob("part-*.jsonl"))[0]
    original = shard.read_bytes()
    rows = read_jsonl(shard)
    rows[0]["correct"] = not rows[0]["correct"]
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
    try:
        audit_train.main(audit_args)
        checks("evaluation-label audit refuses a shard that differs from the frozen manifest", False)
    except splits.LeakageError:
        checks("evaluation-label audit refuses a shard that differs from the frozen manifest", True)
    shard.write_bytes(original)
    audit_train.main(audit_args)
    plan = json.loads((audit_dir / "sample-plan.json").read_text())
    cases = len(list((audit_dir / "cases").glob("*.md")))
    checks("evaluation-label audit checklist builds after the pin with the training-audit case rule",
           cases == plan["cases"] and plan["sealed_manifest_sha256"] == pinned
           and all(r["sampled"] == min(40, r["solutions"] - r["flagged"]) for r in plan["runs"].values()),
           plan["runs"])
    env_probe = main_eval.Env(frozen=frozen, sealed=sealed, assignments=assignments, problems=problems,
                              stream=lambda *a: None, residual_matrix=lambda *a: None)
    try:
        main_eval._sealed_rows(env_probe, PILOT_RUN)
        checks("evaluation refuses labels that are not audited and locked", False)
    except splits.LeakageError:
        checks("evaluation refuses labels that are not audited and locked", True)
    # Stand-in verdicts that confirm each automated label (a rehearsal has no human auditor).
    index = read_jsonl(audit_dir / "index.jsonl")
    verdict_rows = [{"case": c["case"], "rule_label_correct": c["automated_label_correct"],
                     "agrees_with_automated_label": True, "note": "rehearsal stand-in"} for c in index]
    verdicts = work / "verdicts.jsonl"
    verdicts.write_text("".join(json.dumps(r) + "\n" for r in verdict_rows[:-1]))
    runs = [PILOT_RUN, COMPARATOR_RUN]
    try:
        lock_labels.lock_evaluation(runs, [verdicts], audit_dir, frozen, sealed)
        checks("evaluation-label lock is refused while an audit case has no verdict", False)
    except lock_labels.UnresolvedAudit:
        checks("evaluation-label lock is refused while an audit case has no verdict",
               not (frozen / "eval-labels.json").exists())
    verdicts.write_text("".join(json.dumps(r) + "\n" for r in verdict_rows))
    locked = lock_labels.lock_evaluation(runs, [verdicts], audit_dir, frozen, sealed)
    checks("evaluation-label lock is written once every case is resolved, under the pinned manifest",
           locked["sealed_manifest_sha256"] == pinned and set(locked["runs"]) == set(runs), len(index))

    # Fits from the training half only, saved and reloaded through fit_math.
    train_rows = [r for r in raws if splits.is_training(r["problem_id"], assignments)]
    ids = [r["solution_id"] for r in train_rows]
    data = verifier.Data(np.array([int(scores[s]["correct"]) for s in ids]),
                         np.array([r["problem_id"] for r in train_rows]),
                         np.array([assignments[r["problem_id"]]["subject"] for r in train_rows], dtype=object),
                         control_matrix(PILOT_TEXT / f"{PILOT_RUN}.npz", ids),
                         local_matrix([PILOT / PILOT_RUN], ids))
    fold_of = {pid: (a["order_position"] // 2) % 5 for pid, a in assignments.items() if a["domain"] == "math"}
    fits_dir = work / "fits" / "rehearsal"
    for subject in (None, *SUBJECTS):
        rows = np.flatnonzero(data.strata != subject) if subject else np.arange(len(ids))
        sub = verifier.Data(data.labels[rows], data.problems[rows], data.strata[rows], data.control[rows],
                            data.residual[rows])
        fold_array = np.array([fold_of[p] for p in sub.problems])
        models, settings = {}, {}
        for name, use_residual in (("control", False), ("residual", True)):
            tuned = verifier.tune(sub, fold_array, residual=use_residual, fallback=main_eval.DIAGNOSTIC_FALLBACK[name])
            models[name] = verifier.fit_final(sub, tuned.k, tuned.c)
            settings[name] = {"k": tuned.k, "c": tuned.c, "used_fallback": tuned.used_fallback}
        save_pair(fits_dir / (f"held-out-{subject}.npz" if subject else "all-subjects.npz"), models, {
            "configuration": "rehearsal", "held_out_subject": subject, "settings": settings,
            "training_problem_ids": sorted(set(sub.problems.tolist())), "training_solutions": len(rows)})
    return problems, assignments, frozen, sealed, work / "fits"


def run_pilot(checks: Checks, resamples: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="dls-rehearse-main-") as tmp:
        work = Path(tmp)
        problems, assignments, frozen, sealed, fits = pilot_layout(work, checks)
        streamed = []

        def stream(run_id, ids, score):
            streamed.append(run_id)
            return drive_features.stream_scores(run_id, ids, score, main=PILOT, scratch_root=work / "scratch")

        env = main_eval.Env(main=PILOT, frozen=frozen, sealed=sealed, fits=fits, text=PILOT_TEXT,
                            logic_folds=frozen / "folds-logic-extended.json", assignments=assignments,
                            problems=problems, stream=stream,
                            residual_matrix=lambda run, ids: local_matrix([PILOT / run], ids), resamples=resamples)
        arm = main_eval.Arm("pilot rehearsal (Qwen3-1.7B non-thinking, N = 4)", "rehearsal", (PILOT_RUN,), (PILOT_RUN,),
                            panel_max_n=4, diagnostic=True, thinking_comparator=(COMPARATOR_RUN,),
                            blocks=(("all pilot problems", (PILOT_RUN,)),))
        started = time.perf_counter()
        inputs = main_eval.load_arm(env, arm)
        report = main_eval.analyze_arm(inputs, assignments, resamples)
        report["seconds"] = round(time.perf_counter() - started, 1)
        written = main_eval.export([report], main_eval.predictions(inputs), OUT / "pilot",
                                   "Pilot rehearsal: engineering check only, N = 4, tiny samples.")

        # Independent checks against the loaded inputs.
        math_ids = [c.solution_id for c in inputs.candidates["math"]]
        checks("pilot: only evaluation problems are loaded",
               all(not splits.is_training(c.problem_id, assignments)
                   for g in inputs.candidates.values() for c in g))
        checks("pilot: every MATH test candidate has a held-out score and an all-subject score",
               all(s in inputs.scores["held_out"]["residual"] and s in inputs.scores["all"]["residual"]
                   for s in math_ids), len(math_ids))
        # Streamed residual scores equal scores computed from the local matrix with the reloaded fit.
        from analysis.fit_math import load_pair
        models, meta = load_pair(fits / "rehearsal" / "all-subjects.npz")
        ids = [c.solution_id for c in inputs.candidates["logic"]]
        direct = models["residual"].score(control_matrix(PILOT_TEXT / f"{PILOT_RUN}.npz", ids),
                                          local_matrix([PILOT / PILOT_RUN], ids))
        streamed_values = np.array([inputs.scores["all"]["residual"][s] for s in ids])
        checks("pilot: streamed residual scores equal direct scoring", np.allclose(direct, streamed_values, atol=1e-8),
               float(np.max(np.abs(direct - streamed_values))))
        # A held-out score comes from a fit that never saw its subject.
        leak = []
        for c in inputs.candidates["math"][:: 7]:
            subject = assignments[c.problem_id]["subject"]
            _, m = load_pair(fits / "rehearsal" / f"held-out-{subject}.npz")
            leak += [p for p in m["training_problem_ids"] if assignments[p]["subject"] == subject]
        checks("pilot: held-out fits contain no problem from their subject", not leak)
        # Selection recomputed from the exported predictions and the sealed labels.
        labels = {r["solution_id"]: r["correct"] for p in sealed.glob("*/part-*.jsonl") for r in read_jsonl(p)}
        preds = [json.loads(l) for l in (OUT / "pilot" / "predictions.jsonl").read_text().splitlines()]
        held = {r["solution_id"]: r["score"] for r in preds if r["fit"] == "held_out" and r["verifier"] == "residual"}
        by_problem = defaultdict(list)
        for c in inputs.candidates["math"]:
            by_problem[c.problem_id].append(c)
        per_subject = defaultdict(list)
        for pid, cs in by_problem.items():
            best = min(cs, key=lambda c: (-held[c.solution_id], c.sample_index))
            per_subject[assignments[pid]["subject"]].append(float(labels[best.solution_id]))
        independent = float(np.mean([np.mean(v) for v in per_subject.values()]))
        reported = report["math_held_out"]["selection"]["4"]["accuracy"]["residual"]
        checks("pilot: residual selection accuracy matches an independent recomputation from exported predictions",
               abs(independent - reported) < 1e-12, [independent, reported])
        diag = report["logic_diagnostic"]
        checks("pilot: grouped logic diagnostic ran on every outer fold",
               set(inputs.settings["diagnostic"]) == {str(f) for f in set(json.loads(
                   (frozen / "folds-logic-extended.json").read_text())["folds"].values())},
               {"puzzles_without_scores": diag["puzzles_without_scores"], "mixed": diag["ranking"]["mixed_problems"]})
        cost = report["cost"]["math"]
        checks("pilot: cost report ran and names missing state-pass timing",
               "control_prefix" in cost and cost["candidates_missing_state_timing"] >= 0,
               {k: cost[k] for k in ("control_prefix", "candidates_missing_state_timing")})
        checks("pilot: thinking comparator loaded one response per problem",
               len({c.problem_id for c in inputs.candidates["comparator"]}) == len(inputs.candidates["comparator"]) > 0,
               len(inputs.candidates["comparator"]))
        checks("pilot: export wrote every table and figure",
               set(written["tables"]) == {"hypotheses", "ranking", "selection", "weighted_voting", "subjects",
                                          "panel", "cost"} and len(written["figures"]) == 4, written)
        # Two arms sharing a run: the run is streamed once and the first arm's results are unchanged.
        streamed.clear()
        second = main_eval.Arm("pilot rehearsal, second arm on the same run", "rehearsal", (PILOT_RUN,), (PILOT_RUN,),
                               role="original allocation")
        main_eval.run(env, [arm, second], OUT / "pilot-two-arms", "Pilot rehearsal of shared scoring.", required_n=4)
        shared = json.loads((OUT / "pilot-two-arms" / "summary.json").read_text())["arms"]
        single = json.loads((OUT / "pilot" / "summary.json").read_text())["arms"][0]
        checks("pilot: shared scoring streams each run once for two arms", streamed.count(PILOT_RUN) == 1,
               streamed)
        checks("pilot: shared scoring gives the same results as the single-arm path",
               json.dumps(shared[0]["hypotheses"], sort_keys=True) == json.dumps(single["hypotheses"], sort_keys=True)
               and shared[0]["math_held_out"]["selection"] == single["math_held_out"]["selection"])
        # A tampered sealed shard is refused.
        tampered = work / "sealed-tampered"
        shutil.copytree(sealed, tampered)
        shard = sorted(tampered.glob(f"{PILOT_RUN}/part-*.jsonl"))[0]
        rows = read_jsonl(shard)
        rows[0]["correct"] = not rows[0]["correct"]  # flip one label
        shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
        try:
            main_eval._sealed_rows(main_eval.Env(frozen=frozen, sealed=tampered, assignments=assignments,
                                                 problems=problems, stream=stream, residual_matrix=lambda *a: None),
                                   PILOT_RUN)
            checks("pilot: a sealed shard that differs from its manifest is refused", False)
        except splits.LeakageError:
            checks("pilot: a sealed shard that differs from its manifest is refused", True)
        return {"seconds": report["seconds"], "streamed_runs": sorted(set(streamed)),
                "hypotheses": report["hypotheses"], "written": written}


# Part 2: synthetic -----------------------------------------------------------------------------------


def synthetic_inputs(seed: int = 20261205):
    rng = np.random.default_rng(seed)
    answers = {k: voting.math_answer(rf"\boxed{{{k}}}", False, "") for k in range(6)}
    assignments, groups = {}, defaultdict(list)

    def make(pid, domain, source, n, accuracy, run_of, gpu_of):
        key = 0
        out = []
        for i in range(n):
            correct = rng.random() < accuracy
            abstain = (not correct) and rng.random() < 0.08
            answer_value = key if correct else int(rng.integers(1, 4))
            tokens = int(rng.integers(200, 3000))
            gpu = gpu_of(i)
            per_token = 0.006 if gpu == "Tesla T4" else 0.0012
            out.append(main_eval.Candidate(
                f"{pid}:{i}", run_of(i), pid, i, domain, source, float(rng.normal(-0.3, 0.1)), tokens,
                tokens * per_token * float(rng.uniform(0.9, 1.1)), gpu, rng.random() < 0.02,
                None if abstain else (answers[answer_value] if domain == "math" else (answer_value,)),
                tokens * per_token * 0.05 if i < 8 else None, 4_000_000_000, bool(correct), abstain))
        return out

    t4 = lambda i: "Tesla T4"  # noqa: E731
    mixed_gpu = lambda i: "Tesla T4" if i < 8 else "NVIDIA A100-SXM4-40GB"  # noqa: E731
    for s, subject in enumerate(SUBJECTS):
        for j in range(40):
            pid = f"math:{subject}:test:{j}"
            panel = j < 10
            assignments[pid] = {"subject": subject, "domain": "math", "shared_panel": panel}
            block = "synthetic-math-a" if j % 2 else "synthetic-math-b"
            cands = make(pid, "math", "math", 64 if panel else 8, rng.uniform(0.2, 0.9),
                         lambda i, block=block: block if i < 8 else "synthetic-panel", mixed_gpu)
            groups["math"] += cands[:8]
            if panel:
                groups["panel_math"] += cands
                groups["comparator"].append(main_eval.Candidate(
                    f"{pid}:thinking", "synthetic-thinking", pid, 0, "math", "math", -0.2, 9000, 54.0, "Tesla T4",
                    False, answers[0], None, None, bool(rng.random() < 0.8), False))
    for j in range(120):
        pid = f"zebra:synthetic:{j}"
        panel = j < 70
        assignments[pid] = {"subject": None, "domain": "zebra", "related_group": f"g{j // 3}", "shared_panel": panel}
        cands = make(pid, "zebra", "zebra", 64 if panel else 8, rng.uniform(0.1, 0.8),
                     lambda i: "synthetic-logic" if i < 8 else "synthetic-panel", mixed_gpu)
        groups["logic"] += cands[:8]
        if panel:
            groups["panel_logic"] += cands
    for j in range(30):
        pid = f"matharena:synthetic:{j}"
        assignments[pid] = {"subject": None, "domain": "math", "shared_panel": False}
        groups["matharena"] += make(pid, "math", "matharena", 8, rng.uniform(0.05, 0.4),
                                    lambda i: "synthetic-arena", t4)
    # Verifier scores with planted signal: residual stronger than control.
    scores = {"all": {"residual": {}, "control": {}}, "held_out": {"residual": {}, "control": {}},
              "diagnostic": {"residual": {}, "control": {}}}
    everything = {c.solution_id: c for key in ("math", "logic", "matharena", "panel_math", "panel_logic")
                  for c in groups[key]}
    for sid, c in everything.items():
        signal = 1.2 if c.domain == "math" else 0.6
        for view in scores:
            scores[view]["residual"][sid] = float(signal * c.correct + rng.normal())
            scores[view]["control"][sid] = float(0.4 * c.correct + rng.normal())
    for view in ("held_out", "diagnostic"):  # only the evaluations that use these fits keep their scores
        keep = {c.solution_id for c in groups["math" if view == "held_out" else "logic"]}
        for v in scores[view]:
            scores[view][v] = {k: x for k, x in scores[view][v].items() if k in keep}
    arm = main_eval.Arm("synthetic (64-candidate panel, two GPU types)", "synthetic",
                        ("synthetic-math-a", "synthetic-math-b"), ("synthetic-logic",), panel_runs=("synthetic-panel",),
                        panel_max_n=64, matharena_runs=("synthetic-arena",), diagnostic=True,
                        thinking_comparator=("synthetic-thinking",),
                        blocks=(("odd problems", ("synthetic-math-a",)), ("even problems", ("synthetic-math-b",))))
    inputs = main_eval.ArmInputs(arm, dict(groups), scores, {"synthetic": True},
                                 {"verifier_cpu_seconds": 1.0, "solutions_scored": len(everything)})
    return inputs, assignments


def run_synthetic(checks: Checks, resamples: int) -> dict:
    inputs, assignments = synthetic_inputs()
    started = time.perf_counter()
    report = main_eval.analyze_arm(inputs, assignments, resamples)
    seconds = round(time.perf_counter() - started, 1)
    again = main_eval.analyze_arm(inputs, assignments, resamples)
    checks("synthetic: analysis is deterministic (identical report on a rerun)",
           json.dumps(main_eval._plain(report), sort_keys=True) == json.dumps(main_eval._plain(again), sort_keys=True))
    written = main_eval.export([report], main_eval.predictions(inputs), OUT / "synthetic",
                               "Synthetic rehearsal: planted signal, engineering check only.")

    # Independent cost recomputation.
    for domain in ("math", "logic"):
        cands = inputs.candidates[f"panel_{domain}"]
        ref = [c for c in cands if c.gpu == "Tesla T4" and c.sample_index < 8]
        rate = sum(c.generation_seconds for c in ref) / sum(c.generated_tokens for c in ref)
        per = defaultdict(list)
        for c in cands:
            per[c.problem_id].append(c)
        cost = lambda c: c.generation_seconds if c.gpu == "Tesla T4" else c.generated_tokens * rate  # noqa: E731
        budget = np.mean([sum(cost(c) + (c.state_pass_seconds or 0) for c in v if c.sample_index < 8)
                          for v in per.values()])
        prefix = max(n for n in range(1, 65)
                     if np.mean([sum(cost(c) for c in v if c.sample_index < n) for v in per.values()]) <= budget)
        got = report["cost"][domain]["control_prefix"]
        checks(f"synthetic: {domain} equal-cost prefix matches an independent recomputation", prefix == got,
               [prefix, got])
        checks(f"synthetic: {domain} second-GPU time is reported separately",
               "NVIDIA A100-SXM4-40GB" in report["cost"][domain]["other_gpu_seconds_reported_separately"])

    # Independent selection recomputation at N = 64 on the math panel (exact answer equality).
    per = defaultdict(list)
    for c in inputs.candidates["panel_math"]:
        per[c.problem_id].append(c)
    res = inputs.scores["all"]["residual"]
    acc = defaultdict(lambda: defaultdict(list))
    for pid, cs in per.items():
        subject = assignments[pid]["subject"]
        best = min(cs, key=lambda c: (-res[c.solution_id], c.sample_index))
        acc["residual"][subject].append(float(best.correct))
        votes = defaultdict(list)
        for c in sorted(cs, key=lambda c: c.sample_index):
            if c.answer is not None:
                votes[c.answer[0]].append(c)
        top = min(votes.values(), key=lambda g: (-len(g), -np.mean([c.mean_logprob for c in g]), g[0].sample_index))
        acc["majority"][subject].append(float(min(top, key=lambda c: (-c.mean_logprob, c.sample_index)).correct))
        weights = {k: math.fsum(1 / (1 + math.exp(-res[c.solution_id])) for c in g) for k, g in votes.items()}
        win = min(votes, key=lambda k: (-weights[k], -len(votes[k]), -np.mean([c.mean_logprob for c in votes[k]]),
                                       votes[k][0].sample_index))
        acc["residual_weighted"][subject].append(
            float(min(votes[win], key=lambda c: (-res[c.solution_id], c.sample_index)).correct))
    for method in ("residual", "majority", "residual_weighted"):
        independent = float(np.mean([np.mean(v) for v in acc[method].values()]))
        reported = report["panel"]["math"]["selection"]["64"]["accuracy"][method]
        checks(f"synthetic: panel N = 64 {method} accuracy matches an independent recomputation",
               abs(independent - reported) < 1e-12, [independent, reported])
    # Verdicts agree with their intervals everywhere.
    bad = []
    for key in ("math_held_out", "math_familiar", "logic_transfer", "logic_diagnostic", "matharena"):
        rank = report[key]["ranking"]
        if rank["verdict"] != evaluate.verdict(rank["difference"]):
            bad.append(key)
    checks("synthetic: ranking verdicts agree with their intervals", not bad, bad)
    checks("synthetic: planted residual signal is found on held-out MATH",
           report["math_held_out"]["ranking"]["difference"]["low"] > 0,
           report["math_held_out"]["ranking"]["difference"])
    checks("synthetic: H3 and the weighted-voting comparison are reported separately",
           "secondary_weighted_voting" in report["math_held_out"]["selection"]["8"]
           and "h3_verdict" in report["math_held_out"]["selection"]["8"])
    checks("synthetic: panel intervals are computed only at N = 8",
           all(("residual_minus" in e) == (n == "8") for n, e in report["panel"]["math"]["selection"].items()))
    checks("synthetic: export wrote every table and figure", len(written["figures"]) == 4, written)
    return {"seconds": seconds, "hypotheses": report["hypotheses"], "written": written,
            "cost_prefix": {d: report["cost"][d]["control_prefix"] for d in ("math", "logic")}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args(argv)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    checks = Checks()
    started = time.perf_counter()
    pilot = run_pilot(checks, args.resamples)
    synthetic = run_synthetic(checks, args.resamples)
    record = {
        "date": "2026-12-05", "resamples": args.resamples, "seconds": round(time.perf_counter() - started, 1),
        "passed": not checks.failed, "checks": checks.items, "pilot": pilot, "synthetic": synthetic,
        "note": "Engineering rehearsal. No main-study label, score, or archive was read.",
    }
    write_json(OUT / "checks.json", main_eval._plain(record))
    print(json.dumps({"passed": record["passed"], "failed": [c["check"] for c in checks.failed],
                      "seconds": record["seconds"]}))
    if checks.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
