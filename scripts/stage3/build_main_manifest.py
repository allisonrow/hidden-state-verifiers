"""Build the frozen Stage 3 main-study problem manifest.

Selection uses only problem IDs and metadata: the official split, subject,
level, house count, and attribute count. Reference answers are read only to
check that they parse. Every order comes from a seeded hash of the problem ID,
so each smaller set is a prefix of a larger one:

- MATH Level 5, per subject and official split: the first 30 training and 40
  test problems go to Qwen3-4B non-thinking, the first 30 of each to Qwen3-1.7B
  non-thinking, and the first 10 of each to Qwen3-1.7B thinking. The first 10
  test problems per subject are the shared panel.
- ZebraLogic, per house count: puzzles are ordered round-robin over attribute
  counts. Qwen3-4B non-thinking takes the first 70 two-, three-, and four-house
  puzzles and the first 30 five-house puzzles; Qwen3-1.7B non-thinking takes
  all 190 unused two-house puzzles; the first 70 four-house puzzles are the
  shared panel.
- Qwen3-1.7B thinking runs in ten fixed blocks. Block b holds the b-th
  training and the b-th test problem of every subject and seven panel puzzles.

The 100 pilot problems are excluded. The MathArena list is built separately by
``build_matharena_manifest.py``. The script refuses to overwrite a different frozen manifest.

    .venv/bin/python scripts/stage3/build_main_manifest.py
"""

from __future__ import annotations

import argparse

import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from dls_project.data.sources import load_math_records, load_zebra_records  # noqa: E402
from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic  # noqa: E402
from dls_project.prompts import render_prompt  # noqa: E402
from dls_project.records import ProblemRecord, ReferenceRecord  # noqa: E402
from dls_project.score.math import parse_math_reference  # noqa: E402
from dls_project.score.zebra import reference_to_grid  # noqa: E402

SEED = 20261124
OUTPUT = Path(os.environ.get("DLS_MAIN_MANIFEST_DIR", PROJECT_ROOT / "artifacts/main/frozen"))
PILOT = PROJECT_ROOT / "artifacts/pilot/frozen/problem-list.jsonl"
MATH_SOURCE = {
    "repo_id": "EleutherAI/hendrycks_math",
    "revision": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "configs": [
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    ],
}
ZEBRA_SOURCE = {
    "repo_id": "WildEval/ZebraLogic",
    "revision": "0a473f5a0054835754ed156d5a79c6ce27178bb1",
    "config": "grid_mode",
    "split": "test",
}
NEAR_DUPLICATE_COSINE = 0.90
BLOCKS = 10

# configuration -> set name -> how many from each frozen order.
MATH_SETS = {
    ("qwen3-4b-nonthinking", "math-train"): ("train", 30),
    ("qwen3-4b-nonthinking", "math-test"): ("test", 40),
    ("qwen3-1.7b-nonthinking", "math-train"): ("train", 30),
    ("qwen3-1.7b-nonthinking", "math-test"): ("test", 30),
    ("qwen3-1.7b-thinking", "math-train"): ("train", 10),
    ("qwen3-1.7b-thinking", "math-test"): ("test", 10),
    ("qwen3-4b-thinking", "panel-math"): ("test", 10),
}
ZEBRA_SETS = {
    ("qwen3-4b-nonthinking", "logic-2h"): (2, 70),
    ("qwen3-4b-nonthinking", "logic-3h"): (3, 70),
    ("qwen3-4b-nonthinking", "logic-4h"): (4, 70),
    ("qwen3-4b-nonthinking", "logic-5h"): (5, 30),
    ("qwen3-1.7b-nonthinking", "logic-2h"): (2, 190),
    ("qwen3-1.7b-nonthinking", "logic-4h"): (4, 70),
    ("qwen3-1.7b-thinking", "logic-4h"): (4, 70),
    ("qwen3-4b-thinking", "panel-logic"): (4, 70),
}
PANEL_MATH_PER_SUBJECT = 10
PANEL_LOGIC = 70


def rank(*parts: object) -> str:
    return hashlib.sha256("|".join([str(SEED), *map(str, parts)]).encode()).hexdigest()


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_math() -> list[tuple[ProblemRecord, ReferenceRecord]]:
    pairs = []
    for split in ("train", "test"):
        result = load_math_records({**MATH_SOURCE, "split": split})
        pairs.extend(result.pairs)
    return pairs


def as_main(problem: ProblemRecord) -> ProblemRecord:
    data = problem.to_dict()
    data["pilot_only"] = False
    return ProblemRecord.from_dict(data)


def zebra_schema(reference: ReferenceRecord) -> tuple:
    header = reference.reference["header"]
    rows = reference.reference["rows"]
    columns = []
    for index, name in enumerate(header[1:], start=1):
        columns.append((name, tuple(sorted(str(row[index]) for row in rows))))
    return (len(rows), tuple(sorted(columns)))


def shingles(text: str) -> Counter:
    words = re.findall(r"[a-z0-9]+", text.lower())
    grams: Counter = Counter()
    for size in range(3, 6):
        for start in range(len(words) - size + 1):
            grams[" ".join(words[start : start + size])] += 1
    return grams


def cosine(a: Counter, b: Counter) -> float:
    if len(a) > len(b):
        a, b = b, a
    dot = sum(value * b.get(key, 0) for key, value in a.items())
    norm = (sum(v * v for v in a.values()) * sum(v * v for v in b.values())) ** 0.5
    return dot / norm if norm else 0.0


def related_groups(pairs: list[tuple[ProblemRecord, ReferenceRecord]]) -> tuple[dict[str, str], dict]:
    """Group puzzles that share a house count and an attribute/value schema,
    then merge exact or near-duplicate same-size texts into one group."""

    parent = {problem.problem_id: problem.problem_id for problem, _ in pairs}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_schema = defaultdict(list)
    for problem, reference in pairs:
        by_schema[zebra_schema(reference)].append(problem.problem_id)
    for members in by_schema.values():
        for other in members[1:]:
            union(members[0], other)

    by_size = defaultdict(list)
    for problem, _ in pairs:
        by_size[problem.puzzle_size].append(problem)
    exact = 0
    near = []
    texts = {}
    for problem, _ in pairs:
        texts[problem.problem_id] = normalized(problem.problem_text)
    for members in by_size.values():
        grams = {p.problem_id: shingles(p.problem_text) for p in members}
        for a, b in combinations(members, 2):
            if texts[a.problem_id] == texts[b.problem_id]:
                exact += 1
                union(a.problem_id, b.problem_id)
                continue
            value = cosine(grams[a.problem_id], grams[b.problem_id])
            if value >= NEAR_DUPLICATE_COSINE:
                near.append([a.problem_id, b.problem_id, round(value, 4)])
                union(a.problem_id, b.problem_id)

    roots = defaultdict(list)
    for problem, _ in pairs:
        roots[find(problem.problem_id)].append(problem.problem_id)
    names = {}
    for root, members in roots.items():
        name = "zg-" + hashlib.sha256("|".join(sorted(members)).encode()).hexdigest()[:12]
        for member in members:
            names[member] = name
    sizes = Counter(len(members) for members in roots.values())
    audit = {
        "puzzles": len(pairs),
        "exact_duplicate_pairs": exact,
        "near_duplicate_pairs": near,
        "near_duplicate_rule": f"same size, cosine of normalized word 3-5-gram counts >= {NEAR_DUPLICATE_COSINE}",
        "schema_rule": "same house count and the same unordered attribute names with the same allowed value lists",
        "repeated_groups": sum(count for size, count in sizes.items() if size > 1),
        "puzzles_in_repeated_groups": sum(size * count for size, count in sizes.items() if size > 1),
        "largest_group": max(sizes),
        "group_size_counts": {str(size): count for size, count in sorted(sizes.items())},
    }
    return names, audit


def round_robin(groups: dict[int, list[ProblemRecord]]) -> list[ProblemRecord]:
    order = []
    queues = {key: list(value) for key, value in sorted(groups.items())}
    while any(queues.values()):
        for key in sorted(queues):
            if queues[key]:
                order.append(queues[key].pop(0))
    return order


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    pilot = [ProblemRecord.from_dict(row) for row in read_jsonl(PILOT)]
    pilot_ids = {problem.problem_id for problem in pilot}
    pilot_hashes = {problem.content_sha256 for problem in pilot}

    math_pairs = load_math()
    zebra_pairs = list(load_zebra_records(ZEBRA_SOURCE).pairs)
    references = {problem.problem_id: reference for problem, reference in math_pairs + zebra_pairs}

    # MATH: Level 5, not in the pilot, text unique across both official splits,
    # and a reference that parses.
    text_counts = Counter(normalized(problem.problem_text) for problem, _ in math_pairs)
    exclusions = Counter()
    pools: dict[tuple[str, str], list[ProblemRecord]] = defaultdict(list)
    for problem, reference in math_pairs:
        if problem.difficulty != 5:
            continue
        if problem.problem_id in pilot_ids or problem.content_sha256 in pilot_hashes:
            exclusions["pilot"] += 1
            continue
        if text_counts[normalized(problem.problem_text)] > 1:
            exclusions["text repeated within or across official splits"] += 1
            continue
        if not parse_math_reference(reference.reference):
            exclusions["reference does not parse"] += 1
            continue
        pools[(problem.source_config, problem.source_split)].append(problem)
    math_order = {
        key: sorted(pool, key=lambda p: rank("math", p.problem_id)) for key, pool in pools.items()
    }

    groups, zebra_audit = related_groups(zebra_pairs)
    zebra_pool: dict[int, dict[int, list[ProblemRecord]]] = defaultdict(lambda: defaultdict(list))
    for problem, _ in zebra_pairs:
        if problem.problem_id in pilot_ids:
            continue
        zebra_pool[problem.num_houses][len(problem.answer_columns)].append(problem)
    zebra_order = {}
    for houses, by_attributes in zebra_pool.items():
        for attributes in by_attributes:
            by_attributes[attributes].sort(key=lambda p: rank("zebra", p.problem_id))
        zebra_order[houses] = round_robin(by_attributes)

    assignments: dict[str, dict] = {}

    def assign(problem: ProblemRecord, configuration: str, set_name: str, position: int) -> None:
        entry = assignments.setdefault(
            problem.problem_id,
            {
                "problem_id": problem.problem_id,
                "domain": problem.domain,
                "subject": problem.source_config if problem.domain == "math" else None,
                "official_split": problem.source_split if problem.domain == "math" else None,
                "level": problem.difficulty,
                "houses": problem.num_houses,
                "attributes": len(problem.answer_columns) if problem.domain == "zebra" else None,
                "related_group": groups.get(problem.problem_id),
                "order_position": position,
                "sets": [],
                "shared_panel": False,
                "thinking_block": None,
            },
        )
        entry["sets"].append(f"{configuration}:{set_name}")

    for (configuration, set_name), (split, count) in MATH_SETS.items():
        for subject in MATH_SOURCE["configs"]:
            order = math_order[(subject, split)]
            if len(order) < count:
                raise ValueError(f"{subject} {split} has only {len(order)} eligible Level 5 problems")
            for position, problem in enumerate(order[:count]):
                assign(problem, configuration, set_name, position)
    for (configuration, set_name), (houses, count) in ZEBRA_SETS.items():
        order = zebra_order[houses]
        if len(order) < count:
            raise ValueError(f"{houses} houses has only {len(order)} unused puzzles")
        for position, problem in enumerate(order[:count]):
            assign(problem, configuration, set_name, position)

    for subject in MATH_SOURCE["configs"]:
        for position, problem in enumerate(math_order[(subject, "test")][:PANEL_MATH_PER_SUBJECT]):
            assignments[problem.problem_id]["shared_panel"] = True
            assignments[problem.problem_id]["thinking_block"] = position
        for position, problem in enumerate(math_order[(subject, "train")][:BLOCKS]):
            assignments[problem.problem_id]["thinking_block"] = position
    panel_logic = zebra_order[4][:PANEL_LOGIC]
    per_block = PANEL_LOGIC // BLOCKS
    for position, problem in enumerate(panel_logic):
        assignments[problem.problem_id]["shared_panel"] = True
        assignments[problem.problem_id]["thinking_block"] = position // per_block

    # Every set is checked against its intended nesting and size.
    def members(tag: str) -> list[str]:
        return [pid for pid, entry in assignments.items() if tag in entry["sets"]]

    checks = {
        "1.7B non-thinking MATH training is a prefix of 4B": set(members("qwen3-1.7b-nonthinking:math-train"))
        == set(members("qwen3-4b-nonthinking:math-train")),
        "1.7B non-thinking MATH test is inside 4B": set(members("qwen3-1.7b-nonthinking:math-test"))
        <= set(members("qwen3-4b-nonthinking:math-test")),
        "1.7B thinking MATH test is the panel": set(members("qwen3-1.7b-thinking:math-test"))
        == set(members("qwen3-4b-thinking:panel-math")),
        "4B non-thinking 2-house is inside 1.7B": set(members("qwen3-4b-nonthinking:logic-2h"))
        <= set(members("qwen3-1.7b-nonthinking:logic-2h")),
        "four-house panel is shared by all four": len(
            {
                frozenset(members(tag))
                for tag in [
                    "qwen3-4b-nonthinking:logic-4h",
                    "qwen3-1.7b-nonthinking:logic-4h",
                    "qwen3-1.7b-thinking:logic-4h",
                    "qwen3-4b-thinking:panel-logic",
                ]
            }
        )
        == 1,
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    blocks = Counter(
        entry["thinking_block"]
        for entry in assignments.values()
        if any(tag.startswith("qwen3-1.7b-thinking:") for tag in entry["sets"])
    )
    if sorted(blocks.items()) != [(b, 21) for b in range(BLOCKS)]:
        raise AssertionError(f"thinking blocks are not 21 problems each: {blocks}")

    selected_ids = sorted(assignments)
    by_id = {problem.problem_id: problem for problem, _ in math_pairs + zebra_pairs}
    problems = [as_main(by_id[pid]) for pid in selected_ids]
    for problem in problems:
        if "<final_answer>" not in render_prompt(problem):
            raise ValueError(f"prompt lacks final-answer tags for {problem.problem_id}")
        if problem.domain == "zebra":
            grid = reference_to_grid(references[problem.problem_id].reference)
            if len(grid) != problem.num_houses:
                raise ValueError(f"house count differs for {problem.problem_id}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    staging = OUTPUT / "staging"
    staging.mkdir(exist_ok=True)
    write_jsonl_atomic(staging / "problem-list.jsonl", (p.to_dict() for p in problems))
    write_jsonl_atomic(staging / "answer-key.jsonl", (references[pid].to_dict() for pid in selected_ids))
    write_jsonl_atomic(staging / "assignments.jsonl", (assignments[pid] for pid in selected_ids))
    write_json_atomic(staging / "zebra-related-groups.json", {"audit": zebra_audit, "groups": groups})

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    files = {name: sha(staging / name) for name in [
        "problem-list.jsonl", "answer-key.jsonl", "assignments.jsonl", "zebra-related-groups.json"
    ]}
    set_counts = Counter(tag for entry in assignments.values() for tag in entry["sets"])
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "frozen_on": "2026-11-24",
        "purpose": "main study problem manifest; MathArena is frozen separately before its session",
        "selection_seed": SEED,
        "sources": {"math": MATH_SOURCE, "zebra": ZEBRA_SOURCE},
        "excluded": {"pilot_problem_list_sha256": sha(PILOT), **{k: v for k, v in exclusions.items()}},
        "eligible_math_level5": {f"{s}:{split}": len(pool) for (s, split), pool in sorted(pools.items())},
        "unused_zebra_by_houses": {str(h): len(order) for h, order in sorted(zebra_order.items())},
        "set_counts": dict(sorted(set_counts.items())),
        "unique_problems": {
            "math_train": sum(1 for e in assignments.values() if e["official_split"] == "train"),
            "math_test": sum(1 for e in assignments.values() if e["official_split"] == "test"),
            "zebra": sum(1 for e in assignments.values() if e["domain"] == "zebra"),
        },
        "shared_panel": sum(1 for e in assignments.values() if e["shared_panel"]),
        "thinking_blocks": {str(b): n for b, n in sorted(blocks.items())},
        "nesting_checks": checks,
        "zebra_related_groups": zebra_audit,
        "problem_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode()).hexdigest(),
        "files": files,
    }

    final = OUTPUT / "manifest.json"
    if final.exists():
        existing = json.loads(final.read_text())
        if existing.get("files") == files:
            print("Main manifest is already frozen and its hashes still match.")
            for name in files:
                (staging / name).unlink()
            staging.rmdir()
            return
        raise SystemExit("a different frozen main manifest already exists; do not overwrite it")
    for name in files:
        (staging / name).replace(OUTPUT / name)
    staging.rmdir()
    write_json_atomic(final, manifest)
    print(json.dumps({k: manifest[k] for k in [
        "excluded", "eligible_math_level5", "unused_zebra_by_houses", "set_counts",
        "unique_problems", "shared_panel", "thinking_blocks", "zebra_related_groups",
    ]}, indent=1))


if __name__ == "__main__":
    main()
