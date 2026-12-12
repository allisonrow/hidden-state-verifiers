"""Stage the Qwen3-1.7B scale additions and the extra Qwen3-4B logic puzzles.

- Qwen3-1.7B non-thinking MATH training on the 630 problems of the Qwen3-4B
  expansion (Level 5 positions 30-119 per subject), so both sizes train on
  the same problems.
- Qwen3-1.7B non-thinking MATH test on the 651 Qwen3-4B test problems it
  lacks: the 70 original ones at positions 30-39 per subject and the 581 of
  the expansion at positions 40-122, so both sizes are tested on the same 861.
- Qwen3-4B non-thinking ZebraLogic test puzzles at positions 70-169 of the
  frozen three-house and four-house orders (100 each), continuing the
  original selection.

Every problem is re-derived from the pinned sources with the original
selection code, and the derivation must reproduce the original frozen order
and the Qwen3-4B expansion's problem records exactly. Selection uses IDs and
metadata only. All three jobs use N = 8 and their configuration's original
8,192-token cap. Answer keys are written here but never sent to Modal.

    .venv/bin/python -m modal_runner.prepare_scale_logic
"""

from __future__ import annotations

import argparse

import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dls_project.records import ProblemRecord, ReferenceRecord
from dls_project.run.preflight import prepare_smoke_manifest
from modal_runner.prepare_expansion import MAIN_FROZEN, SUBJECTS, ordered_pools
from modal_runner.prepare_expansion import OUTPUT as EXPANSION
from scripts.stage3.build_main_manifest import (
    PILOT, PROJECT_ROOT, SEED, ZEBRA_SOURCE, as_main, load_zebra_records, rank, related_groups, round_robin,
)

OUTPUT = PROJECT_ROOT / "artifacts/modal/scale-logic-v1"
SMALL = "qwen3-1.7b-nonthinking"
LARGE = "qwen3-4b-nonthinking"
MATH_POSITIONS = {"train": (30, 120), "test": (30, 123)}
LOGIC_HOUSES = (3, 4)
LOGIC_POSITIONS = (70, 170)
# The 1.7B jobs read states alongside generation (modal_runner.runner,
# collect_job_overlapped), so vLLM leaves room for the state pass. The 4B
# logic job keeps its original setting: its state pass would not fit.
OVERLAP_MEMORY_SHARE = 0.80


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_rows(name: str) -> list[dict]:
    return list(read_jsonl(MAIN_FROZEN / name))


def write_job(stage: Path, name: str, base_config: str, run_id: str, note: str, tag: str,
              selected: list[tuple[dict, ProblemRecord, ReferenceRecord]], sources: dict,
              memory_share: float | None) -> dict:
    """Write one job's frozen inputs and config. ``selected`` holds each
    problem's assignment row (without ``sets``), record, and reference."""

    directory = stage / name
    directory.mkdir()
    write_jsonl_atomic(directory / "problem-list.jsonl", (as_main(p).to_dict() for _, p, _ in selected))
    write_jsonl_atomic(directory / "answer-key.jsonl", (r.to_dict() for _, _, r in selected))
    write_jsonl_atomic(directory / "assignments.jsonl", (dict(row, sets=[tag]) for row, _, _ in selected))
    write_json_atomic(directory / "manifest.json", {
        "schema_version": 1,
        "status": "frozen",
        "selection_seed": SEED,
        "sources": sources,
        "set_counts": {tag: len(selected)},
        "source_manifest_sha256": sha256(MAIN_FROZEN / "manifest.json"),
        "files": {path.name: sha256(path) for path in sorted(directory.iterdir())},
    })
    config = yaml.safe_load((PROJECT_ROOT / "configs/main" / base_config).read_text())
    if config["generation"]["max_new_tokens"] != 8192:
        raise ValueError(f"{base_config} no longer has the original 8,192-token cap")
    config.update(run_id=run_id, note=note, frozen_inputs_dir=str((OUTPUT / name).relative_to(PROJECT_ROOT)),
                  assignment={"sets": [tag]})
    if memory_share is not None:
        config["capture"]["vllm"]["gpu_memory_utilization"] = memory_share
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, width=100))
    plan = prepare_smoke_manifest(directory / "config.yaml", directory / "problem-list.jsonl",
                                  directory / "manifest.json")
    if (
        [row["problem_id"] for row in plan["problems"]] != [p.problem_id for _, p, _ in selected]
        or len(plan["solutions"]) != 8 * len(selected)
        or len({row["seed"] for row in plan["solutions"]}) != len(plan["solutions"])
    ):
        raise ValueError(f"{name} has an unexpected problem order, candidate count, or seed count")
    return {"job": name, "run_id": run_id, "problems": len(selected)}


def math_selection(pools, split: str) -> list[tuple[dict, ProblemRecord, ReferenceRecord]]:
    start, stop = MATH_POSITIONS[split]
    selected = []
    for position in range(start, stop):
        for subject in SUBJECTS:
            problem, reference = pools[subject, split][position]
            selected.append(({
                "problem_id": problem.problem_id, "domain": problem.domain, "subject": subject,
                "official_split": split, "level": problem.difficulty, "order_position": position,
                "shared_panel": False, "thinking_block": None,
            }, problem, reference))
    return selected


def check_math(selected, split: str) -> None:
    """The 1.7B problems must be exactly the 4B problems it has not run, with
    identical records."""

    frozen = {row["problem_id"]: row for row in frozen_rows("problem-list.jsonl")}
    assignments = frozen_rows("assignments.jsonl")
    large = {row["problem_id"] for row in assignments if f"{LARGE}:math-{split}" in row["sets"]}
    small = {row["problem_id"] for row in assignments if f"{SMALL}:math-{split}" in row["sets"]}
    records = {}
    for path in sorted(EXPANSION.glob(f"math-{split}-*/problem-list.jsonl")):
        for row in read_jsonl(path):
            records[row["problem_id"]] = row
    for row_id in large - small:
        records[row_id] = frozen[row_id]
    ids = [p.problem_id for _, p, _ in selected]
    if set(ids) != set(records) or len(ids) != len(set(ids)):
        raise ValueError(f"1.7B {split} problems differ from the 4B problems it has not run")
    for _, problem, _ in selected:
        if as_main(problem).to_dict() != records[problem.problem_id]:
            raise ValueError(f"{problem.problem_id}: record differs from the 4B run's record")


def logic_selection() -> list[tuple[dict, ProblemRecord, ReferenceRecord]]:
    pilot_ids = {row["problem_id"] for row in read_jsonl(PILOT)}
    pairs = list(load_zebra_records(ZEBRA_SOURCE).pairs)
    references = {problem.problem_id: reference for problem, reference in pairs}
    groups, _ = related_groups(pairs)
    assignments = {row["problem_id"]: row for row in frozen_rows("assignments.jsonl")}
    pool: dict[int, dict[int, list[ProblemRecord]]] = defaultdict(lambda: defaultdict(list))
    for problem, _ in pairs:
        if problem.problem_id not in pilot_ids:
            pool[problem.num_houses][len(problem.answer_columns)].append(problem)
    selected = []
    for houses in LOGIC_HOUSES:
        for attributes in pool[houses]:
            pool[houses][attributes].sort(key=lambda p: rank("zebra", p.problem_id))
        order = round_robin(pool[houses])
        start, stop = LOGIC_POSITIONS
        original = sorted(
            (row["order_position"], row["problem_id"]) for row in assignments.values()
            if f"{LARGE}:logic-{houses}h" in row["sets"]
        )
        if [problem_id for _, problem_id in original] != [p.problem_id for p in order[:start]]:
            raise ValueError(f"Cannot reproduce the original {houses}-house order")
        if len(order) < stop:
            raise ValueError(f"only {len(order)} {houses}-house puzzles in the pool")
        for position in range(start, stop):
            problem = order[position]
            if problem.problem_id in assignments:
                raise ValueError(f"{problem.problem_id} is already assigned")
            selected.append(({
                "problem_id": problem.problem_id, "domain": problem.domain, "subject": None,
                "official_split": None, "level": problem.difficulty, "houses": problem.num_houses,
                "attributes": len(problem.answer_columns), "related_group": groups.get(problem.problem_id),
                "order_position": position, "shared_panel": False, "thinking_block": None,
            }, problem, references[problem.problem_id]))
    # Earlier puzzles keep the group the original selection gave them.
    for problem_id, row in assignments.items():
        if row["domain"] == "zebra" and row.get("related_group") != groups.get(problem_id):
            raise ValueError(f"{problem_id}: related group differs from the original freeze")
    return selected


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    pools = ordered_pools()
    train, test = math_selection(pools, "train"), math_selection(pools, "test")
    check_math(train, "train")
    check_math(test, "test")
    logic = logic_selection()
    from scripts.stage3.build_main_manifest import MATH_SOURCE

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scale-logic-", dir=OUTPUT.parent) as tmp:
        stage = Path(tmp)
        jobs = [
            write_job(stage, "small-math-train", f"{SMALL}-math.yaml", f"main-{SMALL}-math-train-extension-v1",
                      "MATH Level 5 training positions 30-119 per subject, the Qwen3-4B expansion's problems, N = 8.",
                      f"{SMALL}:math-train-extension", train, {"math": MATH_SOURCE}, OVERLAP_MEMORY_SHARE),
            write_job(stage, "small-math-test", f"{SMALL}-math.yaml", f"main-{SMALL}-math-test-extension-v1",
                      "MATH Level 5 test positions 30-122 per subject, the Qwen3-4B test problems this size lacked, N = 8.",
                      f"{SMALL}:math-test-extension", test, {"math": MATH_SOURCE}, OVERLAP_MEMORY_SHARE),
            write_job(stage, "large-logic", f"{LARGE}-logic.yaml", f"main-{LARGE}-logic-extension-v1",
                      "ZebraLogic test puzzles at frozen positions 70-169 for three and four houses, N = 8.",
                      f"{LARGE}:logic-extension", logic, {"zebra": ZEBRA_SOURCE}, None),
        ]
        write_json_atomic(stage / "jobs.json", jobs)
        if OUTPUT.exists():
            files = {path.relative_to(stage): sha256(path) for path in stage.rglob("*") if path.is_file()}
            existing = {path.relative_to(OUTPUT): sha256(path) for path in OUTPUT.rglob("*") if path.is_file()}
            if existing != files:
                raise ValueError(f"A different selection is already staged at {OUTPUT}")
        else:
            shutil.move(stage, OUTPUT)
    print(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    main()
