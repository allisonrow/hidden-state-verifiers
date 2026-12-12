"""The main evaluation (``docs/analysis-plan.md``).

It reads sealed labels only through ``splits.verified_sealed_root``, so nothing
here runs on main-study data until ``artifacts/analysis/frozen/sealed-labels.json``
pins the sealed manifest, and it reads only labels that the evaluation-label
audit has locked in ``eval-labels.json``, each shard checked against its hash.

Loading and analysis are separate. ``load_arm`` turns raw records, sealed
labels, text features, and residual archives into an ``ArmInputs`` of scored
candidates; ``analyze_arm``, ``cost_report``, and ``export`` work only on that
object. The rehearsal (``analysis.rehearse_main``) builds the same object from
pilot data and from synthetic data and runs the same analysis and export code.

Usage, after the pin and the label lock::

    python -m analysis.main_eval --out artifacts/analysis/evaluation

Rebuild the tables and figures from a saved summary without any other data::

    python -m analysis.main_eval --from-summary artifacts/analysis/evaluation/summary.json --out <folder>
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from analysis import evaluate, splits, verifier, voting
from analysis.common import (
    ANALYSIS,
    ANALYSIS_FROZEN,
    MAIN,
    SEALED,
    frozen_paths,
    load_assignments,
    read_jsonl,
    sha256_file,
    write_json,
)
from analysis.fit_math import load_pair
from analysis.metrics import BOOTSTRAP_RESAMPLES, paired_bootstrap
from analysis.text_features import control_matrix

FITS = ANALYSIS / "math-fits"
TEXT = ANALYSIS / "features" / "text"
OUT = ANALYSIS / "evaluation"
LOGIC_FOLDS = ANALYSIS_FROZEN / "folds-logic-extended.json"
PRIMARY_NS = (1, 2, 4, 8)
PRIMARY_N = 8
# Fallback settings for a logic diagnostic fold with no mixed validation problem:
# the all-subject settings of the pilot rehearsal
# (artifacts/analysis/rehearsal/dec-02/stage2-qwen3-1.7b-nonthinking-v1/summary.json).
DIAGNOSTIC_FALLBACK = {"control": (None, 3.1622776601683788e-06), "residual": (128, 3.1622776601683788e-06)}
COST_REFERENCE_GPU = "Tesla T4"


@dataclass(frozen=True)
class Arm:
    """One set of MATH-trained verifier fits and the candidates it is evaluated on."""

    name: str
    fits: str  # folder under artifacts/analysis/math-fits
    math_runs: tuple[str, ...]
    logic_runs: tuple[str, ...]
    role: str = "primary"  # or "original allocation"
    panel_runs: tuple[str, ...] = ()  # runs holding panel candidates beyond the first 8
    panel_max_n: int = 0  # 0: no panel curve for this arm
    matharena_runs: tuple[str, ...] = ()
    diagnostic: bool = False
    thinking_comparator: tuple[str, ...] = ()  # single-response runs costed against this arm's panel
    blocks: tuple[tuple[str, tuple[str, ...]], ...] = ()  # MATH collection blocks: (label, runs)


FOUR_B_TEST_EXTENSION = tuple(f"main-qwen3-4b-nonthinking-math-test-{b}-extension-v1" for b in (1, 2, 3))
THINKING_BLOCKS = tuple(f"main-qwen3-1.7b-thinking-block-{b:02d}-v1" for b in range(10))

ARMS = (
    Arm("qwen3-4b-nonthinking", "qwen3-4b-nonthinking-pooled",
        ("main-qwen3-4b-nonthinking-math-test-v1", *FOUR_B_TEST_EXTENSION),
        ("main-qwen3-4b-nonthinking-logic-v1", "main-qwen3-4b-nonthinking-logic-extension-v1"),
        panel_runs=("main-qwen3-4b-nonthinking-panel-extension-v1",), panel_max_n=16,
        matharena_runs=("main-qwen3-4b-nonthinking-matharena-v2",), diagnostic=True,
        thinking_comparator=("main-qwen3-4b-thinking-panel-v1",),
        blocks=(("original problems, 8,192-token cap", ("main-qwen3-4b-nonthinking-math-test-v1",)),
                ("added problems, 16,384-token cap", FOUR_B_TEST_EXTENSION))),
    Arm("qwen3-1.7b-nonthinking", "qwen3-1.7b-nonthinking-pooled",
        ("main-qwen3-1.7b-nonthinking-math-v1", "main-qwen3-1.7b-nonthinking-math-test-extension-v1"),
        ("main-qwen3-1.7b-nonthinking-logic-v1",),
        panel_runs=("main-qwen3-1.7b-nonthinking-panel-extension-9-64-v1",), panel_max_n=64, diagnostic=True,
        blocks=(("original problems", ("main-qwen3-1.7b-nonthinking-math-v1",)),
                ("added problems", ("main-qwen3-1.7b-nonthinking-math-test-extension-v1",)))),
    Arm("qwen3-1.7b-thinking", "qwen3-1.7b-thinking", THINKING_BLOCKS, THINKING_BLOCKS, diagnostic=True),
    Arm("qwen3-4b-nonthinking (original allocation)", "qwen3-4b-nonthinking",
        ("main-qwen3-4b-nonthinking-math-test-v1",), ("main-qwen3-4b-nonthinking-logic-v1",),
        role="original allocation"),
    Arm("qwen3-1.7b-nonthinking (original allocation)", "qwen3-1.7b-nonthinking",
        ("main-qwen3-1.7b-nonthinking-math-v1",), ("main-qwen3-1.7b-nonthinking-logic-v1",),
        role="original allocation"),
)


# Loading ------------------------------------------------------------------------------------------


@dataclass
class Candidate:
    """One evaluation candidate before it becomes an ``evaluate.Solution``."""

    solution_id: str
    run_id: str
    problem_id: str
    sample_index: int
    domain: str
    source: str  # "math", "zebra", or "matharena"
    mean_logprob: float
    generated_tokens: int
    generation_seconds: float
    gpu: str
    truncated: bool
    answer: Any
    state_pass_seconds: float | None = None
    state_pass_peak_bytes: int | None = None
    correct: bool | None = None
    unparsable: bool | None = None


@dataclass
class Env:
    """Where inputs come from. The defaults are the main study; the rehearsal points them elsewhere."""

    main: Path = MAIN
    frozen: Path = ANALYSIS_FROZEN
    sealed: Path = SEALED
    fits: Path = FITS
    text: Path = TEXT
    logic_folds: Path = LOGIC_FOLDS
    assignments: dict | None = None
    problems: dict | None = None
    # (run_id, solution_ids, score(block, rows)) -> None; default streams archives from Drive.
    stream: Callable[..., Any] | None = None
    # (run_id, solution_ids) -> residual matrix for the logic diagnostic; default stages from Drive.
    residual_matrix: Callable[[str, list[str]], np.ndarray] | None = None
    resamples: int = BOOTSTRAP_RESAMPLES
    compact_records: dict[str, list[dict]] | None = None
    _compact_candidates: dict[str, list[Candidate]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.assignments is None:
            self.assignments = load_assignments()
        if self.problems is None:
            self.problems = {row["problem_id"]: row for path in frozen_paths("problem-list.jsonl")
                             for row in read_jsonl(path)}
        from analysis import drive_features  # needs rclone only when the defaults are used

        if self.stream is None:
            def stream(run_id, ids, score):
                return drive_features.stream_scores(run_id, ids, score, main=self.main)
            self.stream = stream
        if self.residual_matrix is None:
            def staged(run_id, ids):
                name = f"eval-{run_id}"
                drive_features.stage_matrix(name, run_id, ids, main=self.main)
                matrix, order = drive_features.load_staged(name)
                if order != ids:
                    raise ValueError(f"{name}: staged order differs")
                return np.asarray(matrix)
            self.residual_matrix = staged


def _verified_sealed(env: Env) -> tuple[Path, dict, str]:
    """The sealed folder after the pinned-manifest check, once per ``Env``."""

    if getattr(env, "_sealed_check", None) is None:
        root, manifest = splits.verified_sealed_root(env.frozen, env.sealed)
        env._sealed_check = (root, manifest, sha256_file(root / "manifest.json"))
    return env._sealed_check


def _sealed_rows(env: Env, run_id: str) -> dict[str, dict]:
    """Audited evaluation labels for one run.

    Before reading: the sealed manifest is the pinned one, and every shard
    matches it by path and hash (``splits.verified_sealed_root``). The run must be in
    ``eval-labels.json``, written after the audit under that same manifest, with the same
    shard hashes.
    """

    root, manifest, manifest_sha256 = _verified_sealed(env)
    lock_path = env.frozen / "eval-labels.json"
    if not lock_path.exists():
        raise splits.LeakageError("evaluation labels are not audited and locked (eval-labels.json)")
    lock = json.loads(lock_path.read_text())
    if lock.get("sealed_manifest_sha256") != manifest_sha256:
        raise splits.LeakageError("eval-labels.json was locked under a different sealed manifest; lock again")
    entry = lock["runs"].get(run_id)
    if entry is None:
        raise splits.LeakageError(f"{run_id} has no locked evaluation labels")
    listed = {rel.split("/", 1)[1]: info["sha256"] for rel, info in manifest.items() if rel.startswith(run_id + "/")}
    if {name: info["sha256"] for name, info in entry["files"].items()} != listed:
        raise splits.LeakageError(f"{run_id}: locked shards differ from the sealed manifest")
    rows = {}
    for name in sorted(listed):
        path = root / run_id / name
        if sha256_file(path) != listed[name]:
            raise splits.LeakageError(f"{run_id}/{name} changed after the manifest check")
        rows.update({row["solution_id"]: row for row in read_jsonl(path)})
    return rows


def _capture_rows(env: Env, run_id: str) -> dict[str, dict]:
    return {row["solution_id"]: row for path in sorted((env.main / run_id / "model-run" / "capture").glob("part-*.jsonl"))
            for row in read_jsonl(path)}


def _load_compact_candidates(env: Env, run_id: str) -> list[Candidate]:
    if run_id not in env._compact_candidates:
        candidates = []
        for record in env.compact_records[run_id]:
            row = record.copy()
            payload = row.pop("payload")
            problem = env.problems[row["problem_id"]]
            if row["domain"] == "math":
                answer = voting.math_payload_answer(payload, problem["problem_text"])
            else:
                schema = voting.puzzle_schema(problem["problem_text"], problem["answer_columns"])
                answer = voting.zebra_payload_answer(payload, schema, problem["num_houses"])
            candidates.append(Candidate(run_id=run_id, answer=answer, **row))
        env._compact_candidates[run_id] = candidates
    return env._compact_candidates[run_id]


def load_candidates(env: Env, run_id: str, keep: Callable[[dict, dict], bool]) -> list[Candidate]:
    """Evaluation candidates of one run whose problem passes ``keep(problem, assignment)``."""

    if env.compact_records is not None:
        return [c for c in _load_compact_candidates(env, run_id)
                if keep(env.problems[c.problem_id], env.assignments.get(c.problem_id, {}))]
    labels = _sealed_rows(env, run_id)
    capture = _capture_rows(env, run_id)
    out = []
    for path in sorted((env.main / run_id / "model-run" / "raw").glob("part-*.jsonl")):
        for row in read_jsonl(path):
            pid = row["problem_id"]
            assignment = env.assignments.get(pid, {})
            if splits.is_training(pid, env.assignments):
                continue  # 1.7B math-v1 and thinking blocks also hold training problems
            problem = env.problems[pid]
            if not keep(problem, assignment):
                continue
            source = "matharena" if pid.startswith("matharena:") else row["domain"]
            if row["domain"] == "math":
                answer = voting.math_answer(row["generated_text"], row["thinking"], problem["problem_text"])
            else:
                schema = voting.puzzle_schema(problem["problem_text"], problem["answer_columns"])
                answer = voting.zebra_answer(row["generated_text"], row["thinking"], schema, problem["num_houses"])
            score = labels[row["solution_id"]]
            cap = capture.get(row["solution_id"], {})
            out.append(Candidate(
                row["solution_id"], run_id, pid, int(row["sample_index"]), row["domain"], source,
                float(np.mean(row["generation_token_logprobs"])), len(row["generated_token_ids"]),
                float(row.get("generation_seconds") or 0.0), (row.get("environment") or {}).get("gpu_name", ""),
                bool(row["truncated"]), answer, cap.get("state_pass_seconds"),
                cap.get("state_pass_peak_gpu_memory_bytes"), bool(score["correct"]), score["parse_status"] != "ok",
            ))
    return out


def to_solution(c: Candidate, assignments: Mapping[str, dict]) -> evaluate.Solution:
    assignment = assignments.get(c.problem_id, {})
    if c.source == "math":
        stratum, unit = assignment["subject"], c.problem_id
    elif c.source == "zebra":
        stratum, unit = None, assignment["related_group"]
    else:  # MathArena problems are averaged equally
        stratum, unit = None, c.problem_id
    return evaluate.Solution(c.solution_id, c.problem_id, c.sample_index, stratum, unit, bool(c.correct),
                             c.mean_logprob, c.answer, c.domain, c.truncated, bool(c.unparsable))


def load_fits(env: Env, arm: Arm) -> dict[str, dict[str, verifier.FittedVerifier]]:
    fits = {}
    for path in sorted((env.fits / arm.fits).glob("*.npz")):
        models, metadata = load_pair(path)
        fits[path.stem] = models
    if "all-subjects" not in fits:
        raise FileNotFoundError(f"{arm.fits} has no all-subject fit")
    return fits


def score_candidates(env: Env, run_id: str, ids: list[str], fits: Mapping[str, Mapping[str, verifier.FittedVerifier]],
                     timing: dict) -> dict[tuple[str, str], np.ndarray]:
    """Scores of every fit for ``ids`` in one pass over the run's residual archives."""

    control = control_matrix(env.text / f"{run_id}.npz", ids)
    first_fit = next(iter(fits))
    started = time.process_time()
    out: dict[tuple[str, str], np.ndarray] = {}
    for fit, models in fits.items():
        out[(fit, "control")] = models["control"].score(control)
        model = models["residual"]
        out[(fit, "residual")] = model.intercept + (control - model.control_mean) @ model.control_weights
    timing["verifier_cpu_seconds"] = timing.get("verifier_cpu_seconds", 0.0) + time.process_time() - started

    def score(block: np.ndarray, rows: list[int]) -> np.ndarray:
        begun = time.process_time()
        block = np.asarray(block, dtype=np.float64)
        for fit, models in fits.items():
            model = models["residual"]
            if block.shape[1] != model.residual_mean.shape[0]:
                raise ValueError(f"{run_id}: residual width {block.shape[1]} does not match fit {fit}")
            out[(fit, "residual")][rows] += (block - model.residual_mean) @ model.residual_weights
        timing["verifier_cpu_seconds"] += time.process_time() - begun
        return out[(first_fit, "residual")][rows]

    env.stream(run_id, ids, score)
    timing["solutions_scored"] = timing.get("solutions_scored", 0) + len(ids)
    return out


@dataclass
class ArmInputs:
    """Everything ``analyze_arm`` needs for one arm."""

    arm: Arm
    candidates: dict[str, list[Candidate]]  # math, logic, matharena, panel_math, panel_logic, comparator
    scores: dict[str, dict[str, dict[str, float]]]  # fit view ("all", "held_out", "diagnostic") -> verifier -> sid
    settings: dict[str, Any] = field(default_factory=dict)
    timing: dict[str, Any] = field(default_factory=dict)


def _panel_keep(problem, assignment) -> bool:
    return bool(assignment.get("shared_panel"))


def load_groups(env: Env, arm: Arm) -> dict[str, list[Candidate]]:
    """The arm's evaluation candidates, with labels, key-free answers, and timing."""

    groups: dict[str, list[Candidate]] = defaultdict(list)
    math_keep = (lambda p, a: p["domain"] == "math" and not p["problem_id"].startswith("matharena:"))
    for run in arm.math_runs:
        groups["math"] += load_candidates(env, run, math_keep)
    for run in arm.logic_runs:
        groups["logic"] += load_candidates(env, run, lambda p, a: p["domain"] == "zebra")
    for run in arm.matharena_runs:
        groups["matharena"] += load_candidates(env, run, lambda p, a: True)
    if arm.panel_max_n:
        panel = [c for c in groups["math"] + groups["logic"] if env.assignments[c.problem_id].get("shared_panel")]
        for run in arm.panel_runs:
            panel += load_candidates(env, run, _panel_keep)
        groups["panel_math"] = [c for c in panel if c.domain == "math" and c.sample_index < arm.panel_max_n]
        groups["panel_logic"] = [c for c in panel if c.domain == "zebra" and c.sample_index < arm.panel_max_n]
    for run in arm.thinking_comparator:  # one response per problem: its first sample
        groups["comparator"] += [c for c in load_candidates(env, run, _panel_keep) if c.sample_index == 0]
    return dict(groups)


def _requests(arm: Arm, groups, fits) -> dict[str, tuple[list[str], dict]]:
    """Per run: the candidates to score and the fits that score them, keyed ``<fits folder>/<fit>``."""

    by_run: dict[str, list[str]] = defaultdict(list)
    seen = set()
    for key in ("math", "logic", "matharena", "panel_math", "panel_logic"):
        for c in groups.get(key, []):
            if c.solution_id not in seen:
                seen.add(c.solution_id)
                by_run[c.run_id].append(c.solution_id)
    out = {}
    for run, ids in by_run.items():
        names = [n for n in fits if n == "all-subjects" or (run in arm.math_runs and n.startswith("held-out-"))]
        out[run] = (ids, {f"{arm.fits}/{n}": fits[n] for n in names})
    return out


def score_all(env: Env, requests: Sequence[dict[str, tuple[list[str], dict]]], timing: dict) -> dict:
    """Score every requested run once, with the union of every arm's fits for it.

    Returns ``{(fit key, verifier): {solution_id: score}}``. Runs shared by two
    arms (the original-allocation fits reuse the original runs) are streamed once.
    """

    merged: dict[str, tuple[list[str], dict]] = {}
    for request in requests:
        for run, (ids, fits) in request.items():
            have_ids, have_fits = merged.setdefault(run, ([], {}))
            known = set(have_ids)
            have_ids.extend(i for i in ids if i not in known)
            have_fits.update(fits)
    values: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for run, (ids, fits) in sorted(merged.items()):
        started = time.perf_counter()
        scored = score_candidates(env, run, ids, fits, timing)
        for key, column in scored.items():
            values[key].update(zip(ids, map(float, column)))
        print(json.dumps({"scored": run, "solutions": len(ids), "fits": len(fits),
                          "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    return values


def assemble(env: Env, arm: Arm, groups, fits, values, timing) -> ArmInputs:
    scores: dict[str, dict[str, dict[str, float]]] = {"all": {"control": {}, "residual": {}},
                                                       "held_out": {"control": {}, "residual": {}}}
    for key in ("math", "logic", "matharena", "panel_math", "panel_logic"):
        for c in groups.get(key, []):
            for verifier_name in ("control", "residual"):
                scores["all"][verifier_name][c.solution_id] = values[(f"{arm.fits}/all-subjects", verifier_name)][
                    c.solution_id]
    for c in groups.get("math", []):
        subject = env.assignments[c.problem_id]["subject"]
        for verifier_name in ("control", "residual"):
            scores["held_out"][verifier_name][c.solution_id] = values[(f"{arm.fits}/held-out-{subject}",
                                                                       verifier_name)][c.solution_id]
    settings = {name: {v: {"k": m.k, "c": m.c} for v, m in models.items()} for name, models in fits.items()}
    inputs = ArmInputs(arm, groups, scores, settings, timing)
    if arm.diagnostic:
        inputs.scores["diagnostic"], inputs.settings["diagnostic"] = logic_diagnostic(env, groups["logic"])
    return inputs


def load_arm(env: Env, arm: Arm) -> ArmInputs:
    """Load, score, and assemble one arm (``run`` does the same for several arms with shared scoring)."""

    fits, groups, timing = load_fits(env, arm), load_groups(env, arm), {}
    values = score_all(env, [_requests(arm, groups, fits)], timing)
    return assemble(env, arm, groups, fits, values, timing)


def logic_diagnostic(env: Env, logic: list[Candidate], fallback: Mapping = DIAGNOSTIC_FALLBACK):
    """Grouped five-fold logic-trained verifiers; each outer fold is tuned on the other four only."""

    folds_map = json.loads(env.logic_folds.read_text())["folds"]
    by_run: dict[str, list[Candidate]] = defaultdict(list)
    for c in logic:
        by_run[c.run_id].append(c)
    ordered = [c for run in sorted(by_run) for c in by_run[run]]
    control = np.vstack([control_matrix(env.text / f"{run}.npz", [c.solution_id for c in by_run[run]])
                         for run in sorted(by_run)])
    residual = np.vstack([env.residual_matrix(run, [c.solution_id for c in by_run[run]]) for run in sorted(by_run)])
    labels = np.array([int(c.correct) for c in ordered])
    problems = np.array([c.problem_id for c in ordered])
    data = verifier.Data(labels, problems, np.array([None] * len(ordered), dtype=object), control, residual)
    folds = np.array([folds_map[p] for p in problems])
    out: dict[str, dict[str, float]] = {"control": {}, "residual": {}}
    settings: dict[str, Any] = {}
    for outer in sorted(set(folds.tolist())):
        train = np.flatnonzero(folds != outer)
        test = np.flatnonzero(folds == outer)
        splits.check_diagnostic_rows(sorted(set(problems[train].tolist())), outer, folds_map)
        sub = verifier.Data(labels[train], problems[train], data.strata[train], control[train], residual[train])
        settings[str(outer)] = {}
        for name, use_residual in (("control", False), ("residual", True)):
            try:
                tuned = verifier.tune(sub, folds[train], residual=use_residual, fallback=fallback[name])
                model = verifier.fit_final(sub, tuned.k, tuned.c)
            except ValueError as error:  # a one-class outer training set is reported as unavailable
                settings[str(outer)][name] = {"unavailable": str(error)}
                continue
            settings[str(outer)][name] = {"k": tuned.k, "c": tuned.c, "used_fallback": tuned.used_fallback,
                                          "extensions": tuned.extensions}
            values = model.score(control[test], residual[test] if use_residual else None)
            for row, value in zip(test, values):
                out[name][ordered[row].solution_id] = float(value)
    return out, settings


# Analysis -----------------------------------------------------------------------------------------


def _solutions(candidates: Sequence[Candidate], assignments) -> list[evaluate.Solution]:
    return [to_solution(c, assignments) for c in candidates]


def _covered(solutions, *tables):
    """Problems whose every candidate has a score in every table (the diagnostic skips an unavailable fold)."""

    by_problem: dict[str, list] = defaultdict(list)
    for s in solutions:
        by_problem[s.problem_id].append(s)
    return [s for members in by_problem.values() if all(m.solution_id in t for m in members for t in tables)
            for s in members]


def subject_differences(solutions, residual, control, resamples) -> dict[str, Any]:
    by_subject: dict[str, list] = defaultdict(list)
    for s in solutions:
        by_subject[s.stratum].append(s)
    return {str(subject): evaluate.ranking_comparison(members, residual, control, resamples)
            for subject, members in sorted(by_subject.items(), key=lambda kv: str(kv[0]))}


def analyze_arm(inputs: ArmInputs, assignments: Mapping[str, dict], resamples: int = BOOTSTRAP_RESAMPLES) -> dict:
    arm, groups, scores = inputs.arm, inputs.candidates, inputs.scores
    report: dict[str, Any] = {"arm": arm.name, "fits": arm.fits, "role": arm.role, "settings": inputs.settings}
    math = _solutions(groups.get("math", []), assignments)
    logic = _solutions(groups.get("logic", []), assignments)
    held, every = scores["held_out"], scores["all"]
    counts = defaultdict(int)
    for s in math:
        counts[s.problem_id] += 1
    primary = min(PRIMARY_N, min(counts.values()))  # 8 for every main-study arm; run() checks this
    ns = tuple(n for n in PRIMARY_NS if n <= primary)
    report["primary_n"] = primary

    report["math_held_out"] = evaluate.compare(math, held["residual"], held["control"], ns, resamples)
    report["math_held_out_by_subject"] = subject_differences(math, held["residual"], held["control"], resamples)
    report["math_familiar"] = evaluate.compare(math, every["residual"], every["control"], ns, resamples)
    report["logic_transfer"] = evaluate.compare(logic, every["residual"], every["control"], ns, resamples)
    clean = [s for s in math if not (s.truncated or s.unparsable)]
    report["sensitivity_clean_outputs"] = {
        "excluded_solutions": len(math) - len(clean),
        "truncated": sum(s.truncated for s in math), "unparsable": sum(s.unparsable for s in math),
        "math_held_out_ranking": evaluate.ranking_comparison(clean, held["residual"], held["control"], resamples),
    }
    if arm.blocks:
        report["math_held_out_by_block"] = {}
        for label, runs in arm.blocks:
            members = {c.solution_id for c in groups["math"] if c.run_id in runs}
            subset = [s for s in math if s.solution_id in members]
            report["math_held_out_by_block"][label] = evaluate.compare(
                subset, held["residual"], held["control"], ns, resamples)
    if groups.get("matharena"):
        arena = _solutions(groups["matharena"], assignments)
        report["matharena"] = evaluate.compare(arena, every["residual"], every["control"], ns, resamples)
    if "diagnostic" in scores:
        diag = scores["diagnostic"]
        covered = _covered(logic, diag["residual"], diag["control"])
        report["logic_diagnostic"] = {
            "puzzles_without_scores": len({s.problem_id for s in logic}) - len({s.problem_id for s in covered}),
            **evaluate.compare(covered, diag["residual"], diag["control"], ns, resamples),
        }
    if arm.panel_max_n:
        panel_ns = tuple(n for n in (1, 2, 4, 8, 16, 32, 64) if n <= arm.panel_max_n)
        report["panel"] = {}
        for domain in ("math", "logic"):
            panel = _solutions(groups[f"panel_{domain}"], assignments)
            report["panel"][domain] = evaluate.compare(panel, every["residual"], every["control"], panel_ns,
                                                       resamples, primary_n=primary)
        report["cost"] = cost_report(inputs, assignments, resamples, primary)
    report["hypotheses"] = hypotheses(report)
    report["timing"] = inputs.timing
    return report


def hypotheses(report: dict) -> dict[str, Any]:
    """The H1-H3 verdicts for one arm, each from its predeclared evaluation."""

    primary = report["primary_n"]
    out = {}
    for key, evaluation, question in (("H1", "math_held_out", "ranking on held-out MATH subjects"),
                                      ("H2", "logic_transfer", "ranking on ZebraLogic, MATH-trained")):
        rank = report[evaluation]["ranking"]
        out[key] = {"question": question, "verdict": rank["verdict"], "difference": rank["difference"],
                    "mixed_problems": rank["mixed_problems"]}
    for domain, evaluation in (("MATH", "math_held_out"), ("ZebraLogic", "logic_transfer")):
        entry = report[evaluation]["selection"][str(primary)]
        out[f"H3 {domain}"] = {"question": f"best-of-{primary} selection on {domain} against all four baselines",
                               "verdict": entry["h3_verdict"],
                               "residual_minus": {b: {k: v[k] for k in ("estimate", "low", "high")}
                                                  for b, v in entry["residual_minus"].items()}}
    if "matharena" in report:
        rank = report["matharena"]["ranking"]
        out["MathArena (reported apart from H1)"] = {"verdict": rank["verdict"], "difference": rank["difference"],
                                                     "mixed_problems": rank["mixed_problems"]}
    return out


def cost_report(inputs: ArmInputs, assignments, resamples: int, primary: int = PRIMARY_N) -> dict[str, Any]:
    """Equal-cost comparison on the panel, in T4 GPU-seconds per problem.

    Candidates generated on another GPU are costed at the T4 seconds per
    generated token measured for candidates 1-8 on the same panel problems;
    their own GPU time is reported separately. The
    verifier path is generating the first eight candidates plus reading their
    states. The control verifier gets the largest prefix whose average
    generation cost fits in that budget.
    """

    out: dict[str, Any] = {"reference_gpu": COST_REFERENCE_GPU, "verifier_candidates": primary}
    every = inputs.scores["all"]
    for domain in ("math", "logic"):
        cands = inputs.candidates[f"panel_{domain}"]
        reference = [c for c in cands if c.gpu == COST_REFERENCE_GPU and c.sample_index < primary]
        if not reference:
            out[domain] = {"unavailable": f"no {COST_REFERENCE_GPU} timing for candidates 1-8"}
            continue
        rate = sum(c.generation_seconds for c in reference) / sum(c.generated_tokens for c in reference)
        by_problem: dict[str, list[Candidate]] = defaultdict(list)
        for c in cands:
            by_problem[c.problem_id].append(c)
        max_n = min(len(v) for v in by_problem.values())

        def gen_cost(c: Candidate) -> float:
            return c.generation_seconds if c.gpu == COST_REFERENCE_GPU else c.generated_tokens * rate

        prefix_cost = {n: float(np.mean([sum(gen_cost(c) for c in sorted(v, key=lambda c: c.sample_index)[:n])
                                          for v in by_problem.values()])) for n in range(1, max_n + 1)}
        missing_state = sum(1 for c in cands if c.sample_index < primary and c.state_pass_seconds is None)
        state = float(np.mean([sum(c.state_pass_seconds or 0.0 for c in v if c.sample_index < primary)
                               for v in by_problem.values()]))
        budget = prefix_cost[primary] + state
        prefix = max(n for n, cost in prefix_cost.items() if cost <= budget)
        solutions = _solutions(cands, assignments)
        table8 = evaluate.selections(solutions, {"residual": every["residual"], "control": every["control"]}, primary)
        table_p = evaluate.selections(solutions, {"residual": every["residual"], "control": every["control"]}, prefix)
        strata = {s.problem_id: s.stratum for s in solutions}
        units = {s.problem_id: s.unit for s in solutions}
        comparison = {}
        for baseline in ("control", "majority"):
            interval = paired_bootstrap({p: table8[p]["residual"] - table_p[p][baseline] for p in table8},
                                        strata, units, resamples=resamples)
            comparison[f"residual_at_8_minus_{baseline}_at_prefix"] = {**interval,
                                                                        "verdict": evaluate.verdict(interval)}
        other_gpu = sorted({c.gpu for c in cands if c.gpu != COST_REFERENCE_GPU})
        entry = {
            "problems": len(by_problem),
            "t4_seconds_per_generated_token": rate,
            "generation_seconds_per_problem_by_prefix": prefix_cost,
            "state_pass_seconds_per_problem_first_8": state,
            "candidates_missing_state_timing": missing_state,
            "verifier_path_seconds_per_problem": budget,
            "state_pass_share_of_generation": state / prefix_cost[primary],
            "control_prefix": prefix,
            "accuracy": {"residual_at_8": evaluate.ranking_summary({p: r["residual"] for p, r in table8.items()},
                                                                   strata)["value"],
                         "control_at_prefix": evaluate.ranking_summary({p: r["control"] for p, r in table_p.items()},
                                                                       strata)["value"],
                         "majority_at_prefix": evaluate.ranking_summary(
                             {p: r["majority"] for p, r in table_p.items()}, strata)["value"]},
            "comparison": comparison,
            "other_gpu_seconds_reported_separately": {
                gpu: float(sum(c.generation_seconds for c in cands if c.gpu == gpu)) for gpu in other_gpu},
            "peak_state_pass_gpu_bytes": max((c.state_pass_peak_bytes or 0 for c in cands), default=0),
        }
        comparator = [c for c in inputs.candidates.get("comparator", []) if c.domain == ("math" if domain == "math"
                                                                                         else "zebra")]
        if comparator:
            entry["thinking_comparator"] = {
                "runs": sorted({c.run_id for c in comparator}), "problems": len(comparator),
                "accuracy": evaluate.ranking_summary(
                    {c.problem_id: float(c.correct) for c in comparator},
                    {c.problem_id: strata.get(c.problem_id) for c in comparator})["value"],
                "generation_seconds_per_problem": float(np.mean([gen_cost(c) for c in comparator])),
                "gpus": sorted({c.gpu for c in comparator}),
            }
        out[domain] = entry
    timing = inputs.timing
    if timing.get("solutions_scored"):
        out["verifier_cpu_seconds_per_solution"] = timing["verifier_cpu_seconds"] / timing["solutions_scored"]
    return out


# Export -------------------------------------------------------------------------------------------


def predictions(inputs: ArmInputs) -> list[dict]:
    rows = []
    for view, tables in inputs.scores.items():
        for verifier_name, table in tables.items():
            for sid, value in table.items():
                rows.append({"arm": inputs.arm.name, "fit": view, "verifier": verifier_name,
                             "solution_id": sid, "score": value})
    return rows


def _fmt(x, digits=3):
    return "" if x is None else f"{x:.{digits}f}"


def _ci(interval):
    if not interval or interval.get("estimate") is None:
        return ""
    return f"{interval['estimate']:+.3f} [{interval['low']:+.3f}, {interval['high']:+.3f}]"


EVALUATIONS = (("math_held_out", "MATH, held-out subject"), ("math_familiar", "MATH, familiar subject"),
               ("logic_transfer", "ZebraLogic, MATH-trained"), ("logic_diagnostic", "ZebraLogic, logic-trained"),
               ("matharena", "MathArena, MATH-trained"))


def tables(reports: Sequence[dict]) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    rows = [["Configuration", "Hypothesis", "Question", "Verdict", "Estimate [95% CI]"]]
    for r in reports:
        if r["role"] != "primary":
            continue
        for key, h in r["hypotheses"].items():
            if "difference" in h:
                rows.append([r["arm"], key, h.get("question", ""), h["verdict"], _ci(h["difference"])])
            else:
                worst = min(h["residual_minus"].items(), key=lambda kv: kv[1]["low"])
                rows.append([r["arm"], key, h["question"], h["verdict"],
                             f"weakest: vs {worst[0]} {_ci(worst[1])}"])
    out["hypotheses"] = rows
    rows = [["Configuration", "Role", "Evaluation", "Problems", "Mixed", "Residual", "Control",
             "Difference [95% CI]", "Verdict"]]
    for r in reports:
        for key, label in EVALUATIONS:
            if key in r:
                rank = r[key]["ranking"]
                rows.append([r["arm"], r["role"], label, str(r[key]["problems"]), str(rank["mixed_problems"]),
                             _fmt(rank["residual"]["value"]), _fmt(rank["control"]["value"]),
                             _ci(rank["difference"]), rank["verdict"]])
        sens = r["sensitivity_clean_outputs"]["math_held_out_ranking"]
        rows.append([r["arm"], r["role"], "MATH held-out, no truncated or unparsable outputs",
                     str(sens["problems"]), str(sens["mixed_problems"]), _fmt(sens["residual"]["value"]),
                     _fmt(sens["control"]["value"]), _ci(sens["difference"]), sens["verdict"]])
        for label, block in r.get("math_held_out_by_block", {}).items():
            rank = block["ranking"]
            rows.append([r["arm"], r["role"], f"MATH held-out, {label}", str(block["problems"]),
                         str(rank["mixed_problems"]), _fmt(rank["residual"]["value"]), _fmt(rank["control"]["value"]),
                         _ci(rank["difference"]), rank["verdict"]])
    out["ranking"] = rows
    methods = ("residual", "control", "majority", "logprob", "average", "oracle")
    rows = [["Configuration", "Role", "Evaluation", "Problems", *methods, *[f"residual - {b}" for b in evaluate.BASELINES],
             "H3 verdict"]]
    for r in reports:
        for key, label in EVALUATIONS:
            if key in r:
                entry = r[key]["selection"][str(r["primary_n"])]
                rows.append([r["arm"], r["role"], label, str(r[key]["problems"]),
                             *[_fmt(entry["accuracy"][m]) for m in methods],
                             *[_ci(entry["residual_minus"][b]) for b in evaluate.BASELINES], entry["h3_verdict"]])
    out["selection"] = rows
    rows = [["Configuration", "Role", "Evaluation", "Majority vote", "Control-weighted", "Residual-weighted",
             "Residual-weighted - majority", "Residual-weighted - control-weighted", "Control-weighted - majority"]]
    for r in reports:
        for key, label in EVALUATIONS:
            if key in r:
                w = r[key]["selection"][str(r["primary_n"])]["secondary_weighted_voting"]
                c = w["comparisons"]
                rows.append([r["arm"], r["role"], label, _fmt(w["accuracy"]["majority"]),
                             _fmt(w["accuracy"]["control_weighted"]), _fmt(w["accuracy"]["residual_weighted"]),
                             _ci(c["residual_weighted_minus_majority"]),
                             _ci(c["residual_weighted_minus_control_weighted"]),
                             _ci(c["control_weighted_minus_majority"])])
    out["weighted_voting"] = rows
    rows = [["Configuration", "Subject", "Mixed", "Residual", "Control", "Difference [95% CI]"]]
    for r in reports:
        if r["role"] != "primary":
            continue
        for subject, s in r["math_held_out_by_subject"].items():
            rows.append([r["arm"], subject, str(s["mixed_problems"]), _fmt(s["residual"]["value"]),
                         _fmt(s["control"]["value"]), _ci(s["difference"])])
    out["subjects"] = rows
    rows = [["Configuration", "Domain", "N", *("residual", "control", "majority", "logprob", "average", "oracle",
                                               "residual_weighted", "control_weighted")]]
    for r in reports:
        for domain, rep in r.get("panel", {}).items():
            for n, entry in rep["selection"].items():
                rows.append([r["arm"], domain, n, *[_fmt(entry["accuracy"][m]) for m in evaluate.METHODS]])
    out["panel"] = rows
    rows = [["Configuration", "Domain", "Generation s/problem (8)", "State pass s/problem (8)", "State share",
             "Control prefix", "Residual@8", "Control@prefix", "Majority@prefix", "Residual@8 - control@prefix",
             "Thinking accuracy", "Thinking s/problem"]]
    for r in reports:
        for domain in ("math", "logic"):
            c = r.get("cost", {}).get(domain)
            if not c or "unavailable" in c:
                continue
            t = c.get("thinking_comparator", {})
            rows.append([r["arm"], domain, _fmt(c["generation_seconds_per_problem_by_prefix"][r["primary_n"]], 1),
                         _fmt(c["state_pass_seconds_per_problem_first_8"], 1), _fmt(c["state_pass_share_of_generation"]),
                         str(c["control_prefix"]), _fmt(c["accuracy"]["residual_at_8"]),
                         _fmt(c["accuracy"]["control_at_prefix"]), _fmt(c["accuracy"]["majority_at_prefix"]),
                         _ci(c["comparison"]["residual_at_8_minus_control_at_prefix"]),
                         _fmt(t.get("accuracy")), _fmt(t.get("generation_seconds_per_problem"), 1)])
    out["cost"] = rows
    return out


def _latex(rows: list[list[str]]) -> str:
    def esc(text: str) -> str:
        return (text.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
                .replace("_", r"\_").replace("#", r"\#"))
    header, *body = rows
    lines = [r"\begin{tabular}{" + "l" * len(header) + "}", r"\toprule", " & ".join(map(esc, header)) + r" \\",
             r"\midrule"]
    lines += [" & ".join(map(esc, row)) + r" \\" for row in body]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _markdown(rows: list[list[str]]) -> str:
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines) + "\n"


def figures(reports: Sequence[dict], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    written = []
    out.mkdir(parents=True, exist_ok=True)

    # 1. Ranking differences with intervals, every arm and evaluation.
    items = []
    for r in reports:
        for key, label in EVALUATIONS:
            if key in r:
                d = r[key]["ranking"]["difference"]
                if d.get("estimate") is not None:
                    items.append((f"{r['arm']}\n{label}", d))
    if items:
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(items) + 1))
        for i, (label, d) in enumerate(items):
            ax.errorbar(d["estimate"], i, xerr=[[d["estimate"] - d["low"]], [d["high"] - d["estimate"]]],
                        fmt="o", color="#1f4e79", capsize=3)
        ax.axvline(0, color="#888", lw=0.8)
        ax.axvline(0.01, color="#c55a11", lw=0.8, ls="--", label="practical threshold (0.01)")
        ax.set_yticks(range(len(items)), [label for label, _ in items], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Within-problem ranking accuracy, residual minus control")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        written.append(out / "ranking-differences.pdf")
        fig.savefig(written[-1], metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / "ranking-differences.png", dpi=150)
        plt.close(fig)

    # 2. Panel selection curves.
    panels = [(r["arm"], domain, rep) for r in reports for domain, rep in r.get("panel", {}).items()]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2), squeeze=False)
        styles = {"residual": ("#1f4e79", "-"), "control": ("#7f7f7f", "-"), "majority": ("#c55a11", "-"),
                  "residual_weighted": ("#1f4e79", "--"), "logprob": ("#bfbfbf", ":"), "oracle": ("#000", ":")}
        for ax, (arm, domain, rep) in zip(axes[0], panels):
            ns = sorted(int(n) for n in rep["selection"])
            for method, (color, ls) in styles.items():
                ax.plot(ns, [rep["selection"][str(n)]["accuracy"][method] for n in ns], color=color, ls=ls,
                        marker="o", ms=3, label=method.replace("_", " "))
            ax.set_xscale("log", base=2)
            ax.set_xticks(ns, [str(n) for n in ns])
            ax.set_title(f"{arm}\n{domain} panel", fontsize=8)
            ax.set_xlabel("Candidates N")
            ax.set_ylabel("Selected-answer accuracy")
        axes[0][0].legend(fontsize=6)
        fig.tight_layout()
        written.append(out / "panel-selection.pdf")
        fig.savefig(written[-1], metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / "panel-selection.png", dpi=150)
        plt.close(fig)

    # 3. Held-out subject differences.
    primary = [r for r in reports if r["role"] == "primary"]
    if primary:
        fig, ax = plt.subplots(figsize=(7, 3))
        subjects = sorted({s for r in primary for s in r["math_held_out_by_subject"]})
        width = 0.8 / len(primary)
        for j, r in enumerate(primary):
            xs, ys, lo, hi = [], [], [], []
            for i, s in enumerate(subjects):
                d = r["math_held_out_by_subject"].get(s, {}).get("difference", {})
                if d.get("estimate") is None:
                    continue
                xs.append(i + (j - (len(primary) - 1) / 2) * width)
                ys.append(d["estimate"])
                lo.append(d["estimate"] - d["low"])
                hi.append(d["high"] - d["estimate"])
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", capsize=2, label=r["arm"])
        ax.axhline(0, color="#888", lw=0.8)
        ax.axhline(0.01, color="#c55a11", lw=0.8, ls="--")
        ax.set_xticks(range(len(subjects)), [s.replace("_", " ") for s in subjects], rotation=30, ha="right",
                      fontsize=7)
        ax.set_ylabel("Ranking difference, held-out subject")
        ax.legend(fontsize=7)
        fig.tight_layout()
        written.append(out / "held-out-subjects.pdf")
        fig.savefig(written[-1], metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / "held-out-subjects.png", dpi=150)
        plt.close(fig)

    # 4. Cost against accuracy on the panel.
    costs = [(r, domain, r["cost"][domain]) for r in reports for domain in ("math", "logic")
             if "cost" in r and domain in r["cost"] and "unavailable" not in r["cost"][domain]]
    if costs:
        fig, axes = plt.subplots(1, len(costs), figsize=(3.6 * len(costs), 3.2), squeeze=False)
        for ax, (r, domain, c) in zip(axes[0], costs):
            sel = r["panel"][domain]["selection"]
            ns = sorted(int(n) for n in sel)
            gen = {int(n): v for n, v in c["generation_seconds_per_problem_by_prefix"].items()}
            ax.plot([gen[n] for n in ns], [sel[str(n)]["accuracy"]["control"] for n in ns], "o-", color="#7f7f7f",
                    ms=3, label="control verifier")
            ax.plot([gen[n] for n in ns], [sel[str(n)]["accuracy"]["majority"] for n in ns], "o-", color="#c55a11",
                    ms=3, label="majority vote")
            ax.plot([c["verifier_path_seconds_per_problem"]], [c["accuracy"]["residual_at_8"]], "*", color="#1f4e79",
                    ms=10, label="residual verifier, N = 8")
            t = c.get("thinking_comparator")
            if t:
                ax.plot([t["generation_seconds_per_problem"]], [t["accuracy"]], "s", color="#548235",
                        label="thinking, one response")
            ax.set_xscale("log")
            # Label only round values in plain numbers; matplotlib's default minor labels overlap.
            low, high = ax.get_xlim()
            ticks = [t for t in (0.3, 1, 3, 10, 30, 100, 300, 1000, 3000) if low <= t <= high]
            ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_ylim(0, 1)
            ax.set_xlabel(f"{r['cost']['reference_gpu']} GPU-seconds per problem")
            ax.set_ylabel("Selected-answer accuracy")
            ax.set_title(f"{r['arm']}\n{domain} panel", fontsize=8)
        axes[0][0].legend(fontsize=6)
        fig.tight_layout()
        written.append(out / "cost-accuracy.pdf")
        fig.savefig(written[-1], metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / "cost-accuracy.png", dpi=150)
        plt.close(fig)
    return written


def _plain(value):
    """JSON-ready copy: numpy scalars to Python numbers, every key to a string."""

    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class _SavedMapping(dict):
    """A dict read from summary.json that also finds integer keys, which JSON saved as strings."""

    def __missing__(self, key):
        if isinstance(key, int) and str(key) in self:
            return self[str(key)]
        raise KeyError(key)

    def get(self, key, default=None):
        return self[key] if key in self or (isinstance(key, int) and str(key) in self) else default


def load_summary(path: Path) -> dict:
    """A saved ``summary.json`` in the shape ``tables`` and ``figures`` expect.

    ``write_json`` sorts keys, so the order the evaluation built is restored where
    tables follow it: panel domains (MATH first), panel candidate counts
    (numeric), and collection blocks (original problems first).
    """

    summary = json.loads(path.read_text(), object_hook=_SavedMapping)
    for report in summary["arms"]:
        panel = report.get("panel")
        if panel:
            ordered = _SavedMapping((d, panel[d]) for d in sorted(panel, key=lambda d: (d != "math", d)))
            for rep in ordered.values():
                rep["selection"] = _SavedMapping(sorted(rep["selection"].items(), key=lambda kv: int(kv[0])))
            report["panel"] = ordered
        blocks = report.get("math_held_out_by_block")
        if blocks:
            report["math_held_out_by_block"] = _SavedMapping(
                sorted(blocks.items(), key=lambda kv: not kv[0].startswith("original")))
    return summary


def export(reports: Sequence[dict], prediction_rows: Sequence[dict], out: Path, note: str = "") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", _plain({"note": note, "arms": list(reports)}))
    with (out / "predictions.jsonl").open("w") as handle:
        for row in prediction_rows:
            handle.write(json.dumps(row) + "\n")
    return {"summary": "summary.json", "predictions": "predictions.jsonl",
            **export_tables_and_figures(reports, out, note)}


def export_tables_and_figures(reports: Sequence[dict], out: Path, note: str = "") -> dict:
    """Write the CSV, LaTeX, and Markdown tables and the figures for ``reports``."""

    written: dict[str, list[str]] = {"tables": [], "figures": []}
    (out / "tables").mkdir(parents=True, exist_ok=True)
    markdown = [f"# Main evaluation tables\n\n{note}\n"]
    for name, rows in tables(reports).items():
        with (out / "tables" / f"{name}.csv").open("w", newline="") as handle:
            csv.writer(handle).writerows(rows)
        (out / "tables" / f"{name}.tex").write_text(_latex(rows))
        markdown.append(f"## {name}\n\n{_markdown(rows)}")
        written["tables"].append(name)
    (out / "tables" / "tables.md").write_text("\n".join(markdown))
    written["figures"] = [p.name for p in figures(reports, out / "figures")]
    return written


def run(env: Env, arms: Sequence[Arm], out: Path, note: str = "", required_n: int = PRIMARY_N) -> dict:
    reports, rows, timing = [], [], {}
    fits = {arm.name: load_fits(env, arm) for arm in arms}
    groups = {arm.name: load_groups(env, arm) for arm in arms}
    values = score_all(env, [_requests(arm, groups[arm.name], fits[arm.name]) for arm in arms], timing)
    for arm in arms:
        started = time.perf_counter()
        inputs = assemble(env, arm, groups[arm.name], fits[arm.name], values, timing)
        report = analyze_arm(inputs, env.assignments, env.resamples)
        report["seconds"] = round(time.perf_counter() - started, 1)
        if report["primary_n"] != required_n:
            raise ValueError(f"{arm.name}: some MATH problem has fewer than {required_n} candidates")
        reports.append(report)
        rows += predictions(inputs)
        print(json.dumps({"arm": arm.name, "seconds": report["seconds"],
                          "verdicts": {k: v["verdict"] for k, v in report["hypotheses"].items()}}), flush=True)
    return export(reports, rows, out, note)


def preflight(env: Env, arms: Sequence[Arm]) -> dict:
    """Check that every input of the evaluation exists and agrees, without reading any label.

    Reads raw records, capture and feature records, transfer receipts, text-feature
    solution IDs, fit metadata, and the sealed manifest's file names and hashes;
    never a sealed score row.
    """

    problems_ok, issues = {}, []
    sealed_files = json.loads((env.sealed / "manifest.json").read_text())["files"]
    for arm in arms:
        fits = load_fits(env, arm)
        width = {m["residual"].residual_mean.shape[0] for m in fits.values()}
        runs = sorted(set(arm.math_runs) | set(arm.logic_runs) | set(arm.panel_runs) | set(arm.matharena_runs))
        summary: dict[str, Any] = {"fits": sorted(fits), "runs": {}}
        for run in runs:
            raws = [row for p in sorted((env.main / run / "model-run" / "raw").glob("part-*.jsonl"))
                    for row in read_jsonl(p) if not splits.is_training(row["problem_id"], env.assignments)]
            ids = [r["solution_id"] for r in raws]
            features = {row["solution_id"]: row for p in sorted((env.main / run / "model-run" / "features").glob(
                "part-*.jsonl")) for row in read_jsonl(p)}
            receipts = {p.name.removesuffix(".json") for p in
                        (env.main / run / "model-run" / "transfer-receipts" / "features").glob("*.npz.json")}
            with np.load(env.text / f"{run}.npz") as text:
                text_ids = set(text["solution_ids"].tolist())
            capture = _capture_rows(env, run)
            per_problem: dict[str, int] = defaultdict(int)
            for r in raws:
                per_problem[r["problem_id"]] += 1
            widths = {int(np.prod(features[s]["array_shape"][1:])) for s in ids if s in features}
            shards = {Path(features[s]["shard_path"]).name for s in ids if s in features}
            entry = {
                "evaluation_solutions": len(ids), "problems": len(per_problem),
                "candidates_per_problem": sorted(set(per_problem.values())),
                "missing_feature_records": sum(s not in features for s in ids),
                "archives": len(shards), "archives_without_receipt": len(shards - receipts),
                "missing_text_features": sum(s not in text_ids for s in ids),
                "residual_width_matches_fits": widths == width,
                "sealed_shards": sum(1 for k in sealed_files if k.startswith(run + "/")),
                "missing_state_pass_seconds_first_8": sum(
                    1 for r in raws if r["sample_index"] < PRIMARY_N
                    and capture.get(r["solution_id"], {}).get("state_pass_seconds") is None),
                "gpus": sorted({(r.get("environment") or {}).get("gpu_name", "") for r in raws}),
            }
            for key in ("missing_feature_records", "archives_without_receipt", "missing_text_features"):
                if entry[key]:
                    issues.append(f"{arm.name} / {run}: {key} = {entry[key]}")
            if not entry["residual_width_matches_fits"]:
                issues.append(f"{arm.name} / {run}: residual width differs from the fits")
            if not entry["sealed_shards"]:
                issues.append(f"{arm.name} / {run}: no sealed shards")
            summary["runs"][run] = entry
        problems_ok[arm.name] = summary
    return {"passed": not issues, "issues": issues, "arms": problems_ok}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--arms", nargs="*", help="arm names; default every arm")
    parser.add_argument("--preflight", action="store_true",
                        help="check every input without reading any label, then stop")
    parser.add_argument("--from-summary", type=Path, metavar="SUMMARY",
                        help="rebuild the tables and figures from a saved summary.json into --out, then stop")
    args = parser.parse_args(argv)
    if args.from_summary:
        summary = load_summary(args.from_summary)
        written = export_tables_and_figures(summary["arms"], args.out, summary.get("note", ""))
        print(json.dumps(written, indent=2))
        return
    if args.preflight:
        arms = [a for a in ARMS if not args.arms or a.name in args.arms]
        report = preflight(Env(), arms)
        write_json(args.out.parent / "evaluation-preflight.json", _plain(report))
        print(json.dumps({"passed": report["passed"], "issues": report["issues"]}, indent=2))
        return
    splits.sealed_scores_path()  # refuse before any work if the sealed manifest is not pinned
    arms = [a for a in ARMS if not args.arms or a.name in args.arms]
    print(json.dumps(run(Env(), arms, args.out, "Frozen main evaluation."), indent=2))


if __name__ == "__main__":
    main()
