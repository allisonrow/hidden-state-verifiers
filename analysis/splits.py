"""The only path from fitting code to problems and labels.

Leakage rules (``docs/analysis-plan.md``):

- Training problems are official MATH training problems assigned to the
  configuration, minus confirmed duplicates of test problems, minus the
  held-out subject in a held-out-subject fit, and, for Qwen3-1.7B thinking,
  only problems in the listed complete blocks.
- Training labels come only from ``artifacts/analysis/labels/train/`` and only
  from runs locked in ``artifacts/analysis/frozen/train-labels.json``; every
  shard's hash must still match its lock.
- Sealed scores (test, logic, panel, MathArena) cannot be read until
  ``artifacts/analysis/frozen/sealed-labels.json`` pins the sealed manifest,
  and then only if the manifest and every shard still match it.
- A logic diagnostic fit may read only rows outside its own outer fold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from analysis.common import (
    ANALYSIS_FROZEN,
    MAIN,
    SEALED,
    TRAIN_LABELS,
    is_training,
    load_assignments,
    read_jsonl,
    sha256_file,
)

EXPANSION_TRAIN_RUNS = tuple(f"main-qwen3-4b-nonthinking-math-train-{b}-extension-v1" for b in (1, 2, 3))
CONFIGURATIONS = {
    "qwen3-4b-nonthinking": ("main-qwen3-4b-nonthinking-math-train-v1",),
    "qwen3-1.7b-nonthinking": ("main-qwen3-1.7b-nonthinking-math-v1",),
    "qwen3-1.7b-thinking": tuple(f"main-qwen3-1.7b-thinking-block-{b:02d}-v1" for b in range(10)),
    # The original 210 and the Modal expansion's 630 Qwen3-4B non-thinking
    # training problems, fitted as one pool.
    "qwen3-4b-nonthinking-pooled": ("main-qwen3-4b-nonthinking-math-train-v1", *EXPANSION_TRAIN_RUNS),
    # Qwen3-1.7B non-thinking on the same 840 training problems: its original
    # 210 and the extension run on the expansion's 630.
    "qwen3-1.7b-nonthinking-pooled": ("main-qwen3-1.7b-nonthinking-math-v1",
                                      "main-qwen3-1.7b-nonthinking-math-train-extension-v1"),
}
# The assignment sets each configuration trains on.
TRAINING_SETS = {
    "qwen3-4b-nonthinking": ("qwen3-4b-nonthinking:math-train",),
    "qwen3-1.7b-nonthinking": ("qwen3-1.7b-nonthinking:math-train",),
    "qwen3-1.7b-thinking": ("qwen3-1.7b-thinking:math-train",),
    "qwen3-4b-nonthinking-pooled": ("qwen3-4b-nonthinking:math-train",
                                    *(f"qwen3-4b-nonthinking:math-train-{b}" for b in (1, 2, 3))),
    # The extension's problems are registered once, through the Qwen3-4B
    # expansion's assignment sets (load_assignments refuses a problem listed
    # twice), and modal_runner.prepare_scale_logic checked that they are exactly
    # those problems with identical records. Labels still come only from the
    # Qwen3-1.7B runs above.
    "qwen3-1.7b-nonthinking-pooled": ("qwen3-1.7b-nonthinking:math-train",
                                      *(f"qwen3-4b-nonthinking:math-train-{b}" for b in (1, 2, 3))),
}


class LeakageError(RuntimeError):
    """A request that would let evaluation data reach fitting."""


@dataclass(frozen=True)
class LabeledSolution:
    solution_id: str
    problem_id: str
    run_id: str
    sample_index: int
    subject: str
    correct: bool


def excluded_duplicates(frozen: Path = ANALYSIS_FROZEN) -> set[str]:
    """Training problems confirmed as duplicates of a test problem: the
    original review and, when present, the expansion review."""

    path = frozen / "math-near-duplicate-verdicts.json"
    if not path.exists():
        raise LeakageError("the near-duplicate review has no recorded verdicts")
    excluded = set(json.loads(path.read_text())["excluded_from_training"])
    expansion = frozen / "math-near-duplicate-verdicts-expansion.json"
    if expansion.exists():
        excluded |= set(json.loads(expansion.read_text())["excluded_from_training"])
    return excluded


def training_problems(
    configuration: str,
    held_out_subject: str | None = None,
    blocks: list[int] | None = None,
    assignments: dict | None = None,
    frozen: Path = ANALYSIS_FROZEN,
) -> list[str]:
    """Training problem IDs for one fit, in frozen order."""

    assignments = load_assignments() if assignments is None else assignments
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"unknown configuration {configuration}")
    if configuration == "qwen3-1.7b-thinking" and blocks is None:
        raise ValueError("a thinking fit must name its complete blocks")
    tags = TRAINING_SETS[configuration]
    duplicates = excluded_duplicates(frozen)
    chosen = []
    for problem_id, row in assignments.items():
        if not any(tag in row.get("sets", []) for tag in tags):
            continue
        if not is_training(problem_id, assignments):
            raise LeakageError(f"{problem_id} is in {tags} but is not an official training problem")
        if problem_id in duplicates or row["subject"] == held_out_subject:
            continue
        if blocks is not None and row.get("thinking_block") not in blocks:
            continue
        chosen.append(problem_id)
    return sorted(chosen, key=lambda pid: (assignments[pid]["subject"], assignments[pid]["order_position"]))


def _checked_lock(run_id: str, labels: Path, frozen: Path) -> dict:
    lock_path = frozen / "train-labels.json"
    if not lock_path.exists():
        raise LeakageError("no training labels are locked")
    entry = json.loads(lock_path.read_text())["runs"].get(run_id)
    if entry is None:
        raise LeakageError(f"{run_id} has no locked training labels")
    for name, info in entry["files"].items():
        if sha256_file(labels / run_id / name) != info["sha256"]:
            raise LeakageError(f"{run_id}/{name} differs from its locked hash")
    return entry


def training_labels(
    configuration: str,
    problem_ids: list[str],
    assignments: dict | None = None,
    labels: Path = TRAIN_LABELS,
    frozen: Path = ANALYSIS_FROZEN,
    main: Path = MAIN,
) -> list[LabeledSolution]:
    """Locked labels for the given training problems, in problem then sample order."""

    assignments = load_assignments() if assignments is None else assignments
    wanted = set(problem_ids)
    for problem_id in wanted:
        if not is_training(problem_id, assignments):
            raise LeakageError(f"{problem_id} is not a training problem")
    found: list[LabeledSolution] = []
    for run_id in CONFIGURATIONS[configuration]:
        if not (labels / run_id).is_dir():
            continue
        entry = _checked_lock(run_id, labels, frozen)
        for name in entry["files"]:
            scores = [row for row in read_jsonl(labels / run_id / name) if row["problem_id"] in wanted]
            if not scores:
                continue
            samples = {
                row["solution_id"]: row["sample_index"]
                for row in read_jsonl(main / run_id / "model-run" / "raw" / name)
            }
            for row in scores:
                found.append(LabeledSolution(
                    row["solution_id"], row["problem_id"], run_id, samples[row["solution_id"]],
                    assignments[row["problem_id"]]["subject"], bool(row["correct"]),
                ))
    missing = wanted - {item.problem_id for item in found}
    if missing:
        raise LeakageError(f"{len(missing)} requested problems have no locked labels, e.g. {sorted(missing)[:3]}")
    return sorted(found, key=lambda s: (s.problem_id, s.sample_index))


SEALED_PIN = "sealed-labels.json"


def sealed_scores_path(frozen: Path = ANALYSIS_FROZEN, sealed: Path = SEALED) -> Path:
    """The sealed score folder, available only once the evaluation pin exists."""

    if not (frozen / SEALED_PIN).exists():
        raise LeakageError(f"sealed scores stay closed until {SEALED_PIN} pins the sealed manifest")
    return sealed


def allowed_sealed_manifest(frozen: Path = ANALYSIS_FROZEN) -> str:
    """SHA-256 of the one sealed manifest evaluation code may use, from ``sealed-labels.json``."""

    allowed = json.loads((frozen / SEALED_PIN).read_text()).get("sealed_manifest_sha256")
    if not allowed:
        raise LeakageError(f"{SEALED_PIN} pins no sealed manifest")
    return allowed


def pin_sealed_manifest(frozen: Path = ANALYSIS_FROZEN, sealed: Path = SEALED) -> dict:
    """Pin the current sealed manifest once tuning, fits, and settings are final.

    Until this record exists no code reads a sealed label. Writing it again is
    allowed only for the same manifest.
    """

    path = frozen / SEALED_PIN
    current = sha256_file(sealed / "manifest.json")
    if path.exists() and allowed_sealed_manifest(frozen) != current:
        raise LeakageError(f"{SEALED_PIN} already pins another sealed manifest")
    record = {"sealed_manifest_sha256": current}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def verified_sealed_root(frozen: Path = ANALYSIS_FROZEN, sealed: Path = SEALED) -> tuple[Path, dict]:
    """The sealed folder and its manifest entries, checked before any label is read.

    Requires the evaluation pin; a manifest equal to the pinned one; and shards
    on disk that are exactly the manifest's paths, with matching hashes. Raises
    ``LeakageError`` otherwise.
    """

    root = sealed_scores_path(frozen, sealed)
    manifest_path = root / "manifest.json"
    current, allowed = sha256_file(manifest_path), allowed_sealed_manifest(frozen)
    if current != allowed:
        raise LeakageError(f"the sealed manifest ({current[:12]}) is not the pinned one ({allowed[:12]})")
    files = json.loads(manifest_path.read_text())["files"]
    on_disk = {path.relative_to(root).as_posix() for path in root.glob("*/part-*.jsonl")}
    missing, extra = sorted(set(files) - on_disk), sorted(on_disk - set(files))
    if missing or extra:
        raise LeakageError(f"sealed shards differ from the manifest: missing {missing[:3]}, extra {extra[:3]}")
    changed = [rel for rel, info in sorted(files.items()) if sha256_file(root / rel) != info["sha256"]]
    if changed:
        raise LeakageError(f"{len(changed)} sealed shards differ from their manifest hashes, e.g. {changed[:3]}")
    return root, files


def diagnostic_training_rows(problem_ids: list[str], outer_fold: int, folds: dict[str, int]) -> list[str]:
    """Logic problems a diagnostic fit may train on: every problem outside its outer fold."""

    return [pid for pid in problem_ids if folds[pid] != outer_fold]


def check_diagnostic_rows(requested: list[str], outer_fold: int, folds: dict[str, int]) -> None:
    """Raise if a diagnostic fit's training rows include any problem from its own outer fold."""

    inside = [pid for pid in requested if folds[pid] == outer_fold]
    if inside:
        raise LeakageError(f"a diagnostic fit requested {len(inside)} rows from its own outer fold")
