"""Paths, frozen inputs, and the training-set rule shared by the analysis.

Only official MATH training problems are training data. Every other main-study
problem (MATH test, ZebraLogic, the panel, MathArena) is evaluation data, and
its scores stay sealed until ``artifacts/analysis/frozen/sealed-labels.json``
pins the sealed manifest. A problem missing from the frozen
assignments is treated as evaluation data, so an unexpected ID can never
enter fitting. The Modal MATH expansion follows the same rule: its training
blocks are training data and its test blocks are sealed evaluation data.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

MAIN = ROOT / "artifacts" / "main"
FROZEN = MAIN / "frozen"
FROZEN_MATHARENA = MAIN / "frozen-matharena"
# The Qwen3-4B non-thinking MATH expansion collected on Modal: three training
# blocks and three test blocks, each frozen with its own manifest by
# modal_runner/prepare_expansion.py. Training blocks are training data and test
# blocks evaluation data, by the same rule as the main study. Their sets are
# tagged math-train-N and math-test-N, so only the pooled configurations in
# analysis.splits train on them.
EXPANSION = ROOT / "artifacts" / "modal" / "math-expansion-v1"
EXPANSION_BLOCKS = tuple(EXPANSION / f"math-{split}-{block}" for split in ("train", "test") for block in (1, 2, 3))
# The scale and logic additions (modal_runner/prepare_scale_logic.py). Only the
# Qwen3-4B logic folder is registered: its 200 ZebraLogic puzzles are new
# evaluation data. The two Qwen3-1.7B MATH folders hold problems already
# registered above (the main study and the expansion blocks) with identical
# records, so they are not listed; load_assignments refuses a problem listed
# twice. The 1.7B runs are scored through the existing registrations.
SCALE_LOGIC = ROOT / "artifacts" / "modal" / "scale-logic-v1"
LOGIC_EXTENSION = SCALE_LOGIC / "large-logic"
FROZEN_DIRS = (FROZEN, FROZEN_MATHARENA, *EXPANSION_BLOCKS, LOGIC_EXTENSION)
ANALYSIS = ROOT / "artifacts" / "analysis"
TRAIN_LABELS = ANALYSIS / "labels" / "train"
SEALED = ANALYSIS / "sealed"
ANALYSIS_FROZEN = ANALYSIS / "frozen"
AUDIT = ROOT / "artifacts" / "audit"


DISK_RESERVE_BYTES = 18 * 1024**3


def check_disk_reserve(projected_bytes: int, path: Path = ROOT) -> None:
    """Refuse a step whose peak disk use would leave less than the 18 GiB reserve.

    The reserve covers the Kaggle driver's recovery download if Drive fails
    during a GPU session (``docs/analysis-plan.md``). Setting
    ``DLS_DISK_RESERVE_GIB`` changes it for one command, for example a smaller
    reserve when no GPU session is running.
    """

    import os
    import shutil

    reserve = float(os.environ.get("DLS_DISK_RESERVE_GIB", DISK_RESERVE_BYTES / 1024**3)) * 1024**3
    free = shutil.disk_usage(path).free
    if free - projected_bytes < reserve:
        raise RuntimeError(
            f"disk reserve: {free / 1024**3:.1f} GiB free, step needs up to "
            f"{projected_bytes / 1024**3:.2f} GiB, reserve is {reserve / 1024**3:.0f} GiB"
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    """Hash a JSON value independently of its original formatting and key order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(path)


def frozen_paths(name: str, dirs: Iterable[Path] = FROZEN_DIRS) -> list[Path]:
    """One frozen input file (``assignments.jsonl``, ``answer-key.jsonl``, or
    ``problem-list.jsonl``) from every frozen folder that has it. A folder
    with a manifest must still match it, so a changed file is never read."""

    paths = []
    for folder in dirs:
        path = folder / name
        if not path.exists():
            continue
        manifest = folder / "manifest.json"
        if manifest.exists():
            expected = json.loads(manifest.read_text()).get("files", {}).get(name)
            if expected is not None and sha256_file(path) != expected:
                raise ValueError(f"{path} differs from its frozen manifest")
        paths.append(path)
    return paths


def load_assignments(paths: Iterable[Path] | None = None) -> dict[str, dict[str, Any]]:
    """Frozen assignments by problem ID: the main study, MathArena, then the
    MATH expansion blocks."""

    if paths is None:
        paths = frozen_paths("assignments.jsonl")
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            if row["problem_id"] in rows:
                raise ValueError(f"problem assigned twice: {row['problem_id']}")
            rows[row["problem_id"]] = row
    return rows


def is_training(problem_id: str, assignments: dict[str, dict[str, Any]]) -> bool:
    """True only for an official MATH training problem in the frozen assignments."""

    row = assignments.get(problem_id)
    if row is None:
        return False
    return (
        row.get("domain") == "math"
        and row.get("official_split") == "train"
        and not row.get("evaluation_only", False)
    )
