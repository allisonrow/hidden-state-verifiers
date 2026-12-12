"""Stage the additional 4B MATH problems using the original frozen order."""

from __future__ import annotations

import argparse

import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dls_project.records import ProblemRecord
from dls_project.run.preflight import prepare_smoke_manifest
from scripts.stage3.build_main_manifest import (
    MATH_SOURCE, PILOT, PROJECT_ROOT, SEED, as_main, load_math, normalized, parse_math_reference, rank,
)

OUTPUT = PROJECT_ROOT / "artifacts/modal/math-expansion-v1"
MAIN_FROZEN = PROJECT_ROOT / "artifacts/main/frozen"
ARM = "qwen3-4b-nonthinking"
SUBJECTS = MATH_SOURCE["configs"]
# Each range adds the same number from every subject, starting after the core set.
BOUNDARIES = {"train": (30, 60, 90, 120), "test": (40, 70, 100, 123)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_pools():
    frozen = json.loads((MAIN_FROZEN / "manifest.json").read_text())
    if frozen["sources"]["math"] != MATH_SOURCE or frozen["selection_seed"] != SEED:
        raise ValueError("MATH source or seed differs from the original freeze")
    if sha256(PILOT) != frozen["excluded"]["pilot_problem_list_sha256"]:
        raise ValueError("Pilot problem list differs from the original freeze")
    assignments = MAIN_FROZEN / "assignments.jsonl"
    if sha256(assignments) != frozen["files"][assignments.name]:
        raise ValueError("Original assignments differ from the frozen hash")

    pilot = [ProblemRecord.from_dict(row) for row in read_jsonl(PILOT)]
    pilot_ids = {problem.problem_id for problem in pilot}
    pilot_hashes = {problem.content_sha256 for problem in pilot}
    math_pairs = load_math()
    text_counts = Counter(normalized(problem.problem_text) for problem, _ in math_pairs)
    pools = defaultdict(list)
    for problem, reference in math_pairs:
        if problem.difficulty != 5:
            continue
        if problem.problem_id in pilot_ids or problem.content_sha256 in pilot_hashes:
            continue
        if text_counts[normalized(problem.problem_text)] > 1:
            continue
        if not parse_math_reference(reference.reference):
            continue
        pools[problem.source_config, problem.source_split].append((problem, reference))

    original = defaultdict(list)
    for row in read_jsonl(assignments):
        split = row["official_split"]
        if f"{ARM}:math-{split}" in row["sets"]:
            original[row["subject"], split].append((row["order_position"], row["problem_id"]))

    for (subject, split), pool in pools.items():
        pool.sort(key=lambda pair: rank("math", pair[0].problem_id))
        start, *_, stop = BOUNDARIES[split]
        expected = [problem_id for _, problem_id in sorted(original[subject, split])]
        if (
            len(pool) != frozen["eligible_math_level5"][f"{subject}:{split}"]
            or len(pool) < stop
            or len(expected) != start
            or [problem.problem_id for problem, _ in pool[:start]] != expected
        ):
            raise ValueError(f"Cannot reproduce the original MATH order for {subject}/{split}")
    if set(pools) != {(subject, split) for subject in SUBJECTS for split in BOUNDARIES}:
        raise ValueError("An original MATH subject or split is missing")
    return pools


def write_block(stage: Path, pools, split: str, block: int, start: int, stop: int) -> dict:
    config = yaml.safe_load((PROJECT_ROOT / f"configs/main/{ARM}-math-{split}.yaml").read_text())
    config["generation"]["max_new_tokens"] = 16384
    name = f"math-{split}-{block}"
    tag = f"{ARM}:{name}"
    directory = stage / name
    directory.mkdir()
    selected = [
        (position, *pools[subject, split][position])
        for position in range(start, stop)
        for subject in SUBJECTS
    ]
    write_jsonl_atomic(directory / "problem-list.jsonl", (as_main(p).to_dict() for _, p, _ in selected))
    write_jsonl_atomic(directory / "answer-key.jsonl", (r.to_dict() for _, _, r in selected))
    write_jsonl_atomic(directory / "assignments.jsonl", ({
        "problem_id": p.problem_id,
        "domain": p.domain,
        "subject": p.source_config,
        "official_split": split,
        "level": p.difficulty,
        "order_position": position,
        "sets": [tag],
        "shared_panel": False,
        "thinking_block": None,
    } for position, p, _ in selected))
    config.update(
        run_id=f"main-{ARM}-{name}-extension-v1",
        note=f"MATH Level 5 {split} expansion, positions {start}–{stop - 1} per subject, N = 8.",
        frozen_inputs_dir=str((OUTPUT / name).relative_to(PROJECT_ROOT)),
        assignment={"sets": [tag]},
    )
    write_json_atomic(directory / "manifest.json", {
        "schema_version": 1,
        "status": "frozen",
        "selection_seed": SEED,
        "sources": {"math": MATH_SOURCE},
        "set_counts": {tag: len(selected)},
        "source_manifest_sha256": sha256(MAIN_FROZEN / "manifest.json"),
        "files": {path.name: sha256(path) for path in sorted(directory.iterdir())},
    })
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    plan = prepare_smoke_manifest(directory / "config.yaml", directory / "problem-list.jsonl",
                                  directory / "manifest.json")
    if (
        len(plan["problems"]) != len(selected)
        or len(plan["solutions"]) != 8 * len(selected)
        or len({row["seed"] for row in plan["solutions"]}) != len(plan["solutions"])
    ):
        raise ValueError(f"{name} has an unexpected problem, candidate, or seed count")
    return {"job": name, "run_id": config["run_id"], "problems": len(selected)}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    pools = ordered_pools()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".math-expansion-", dir=OUTPUT.parent) as tmp:
        stage = Path(tmp)
        jobs = [
            write_block(stage, pools, split, block, start, stop)
            for split, boundaries in BOUNDARIES.items()
            for block, (start, stop) in enumerate(zip(boundaries, boundaries[1:]), 1)
        ]
        write_json_atomic(stage / "jobs.json", jobs)
        if OUTPUT.exists():
            files = {path.relative_to(stage): sha256(path) for path in stage.rglob("*") if path.is_file()}
            existing = {path.relative_to(OUTPUT): sha256(path) for path in OUTPUT.rglob("*") if path.is_file()}
            if existing != files:
                raise ValueError(f"A different expansion is already staged at {OUTPUT}")
        else:
            shutil.move(stage, OUTPUT)
    print(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    main()
