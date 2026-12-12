"""Assign the inner cross-validation folds from IDs and metadata only.

MATH training problems: within each subject, problems are ranked by their
position in the frozen seeded order, and the fold is that rank modulo 5. Every
configuration uses a prefix of that order (30, 30, or 10 per subject), and the
thinking blocks take one problem per subject each, so every prefix is spread
evenly over the folds.

ZebraLogic: the frozen order cycles through attribute counts within each house
count, so a plain rank modulo 5 would put each attribute count in one fold.
Instead, problems are ranked within each (house count, attribute count) cell
and the fold is ``(rank + attributes) % 5``. Each cell then rotates through
all five folds. Every member of a related-puzzle group takes the fold of its
earliest member, so a group is never split.

No label, score, or response is read. Usage, from the project root::

    .venv/bin/python -m analysis.folds

``--pooled`` writes ``folds-math-pooled.json`` for the pooled fits: the same
rule over every MATH training problem,
including the Modal expansion's training blocks. The expansion continues each
subject's frozen order, so every original problem keeps its fold; the command
checks this against ``folds-math.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from analysis.common import ANALYSIS_FROZEN, FROZEN, ROOT, frozen_paths, json_sha256, read_jsonl, sha256_file, write_json

FOLDS = 5


def math_folds(rows: list[dict[str, Any]]) -> dict[str, int]:
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["domain"] == "math" and row["official_split"] == "train":
            by_subject[row["subject"]].append(row)
    folds = {}
    for members in by_subject.values():
        for rank, row in enumerate(sorted(members, key=lambda r: r["order_position"])):
            folds[row["problem_id"]] = rank % FOLDS
    return folds


def logic_folds(rows: list[dict[str, Any]]) -> dict[str, int]:
    logic = [row for row in rows if row["domain"] == "zebra"]
    cells: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in logic:
        cells[(row["houses"], row["attributes"])].append(row)
    first: dict[str, int] = {}
    for (houses, attributes), members in cells.items():
        for rank, row in enumerate(sorted(members, key=lambda r: r["order_position"])):
            first[row["problem_id"]] = (rank + attributes) % FOLDS
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in logic:
        groups[row["related_group"]].append(row)
    folds = {}
    for members in groups.values():
        earliest = min(members, key=lambda r: (r["houses"], r["order_position"]))
        for row in members:
            folds[row["problem_id"]] = first[earliest["problem_id"]]
    return folds


def extend_logic_folds(rows: list[dict[str, Any]], original: dict[str, int]) -> tuple[dict[str, int], dict]:
    """Logic folds for every puzzle in ``rows`` that keep every ``original`` assignment.

    New puzzles get the same rule as ``logic_folds`` over all rows. A related
    group that already has an assigned member keeps that member's fold for every
    new member, so no group is split even if the rule would place it elsewhere.
    Raises if an original assignment would change or a group is already split.
    """

    computed = logic_folds(rows)
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["domain"] == "zebra":
            groups[row["related_group"]].append(row["problem_id"])
    folds: dict[str, int] = {}
    inherited = 0
    for group, members in groups.items():
        assigned = {original[pid] for pid in members if pid in original}
        if len(assigned) > 1:
            raise ValueError(f"related group {group} is already split across folds {sorted(assigned)}")
        has_assigned = bool(assigned)
        fold = assigned.pop() if has_assigned else computed[members[0]]
        for pid in members:
            if pid not in original and has_assigned:
                inherited += 1
            folds[pid] = original.get(pid, fold)
    changed = [pid for pid, fold in original.items() if folds.get(pid) != fold]
    if changed:
        raise ValueError(f"{len(changed)} original puzzles would change fold, e.g. {changed[:3]}")
    for group, members in groups.items():
        if len({folds[pid] for pid in members}) != 1:
            raise ValueError(f"related group {group} would be split")
    new = [pid for pid in folds if pid not in original]
    stats = {
        "original_puzzles": len(original),
        "new_puzzles": len(new),
        "new_puzzles_joining_an_assigned_group": inherited,
        "new_puzzles_where_group_rule_overrode_cell_rule": sum(
            1 for pid in new if folds[pid] != computed[pid]),
    }
    return folds, stats


def balance(rows: list[dict[str, Any]], folds: dict[str, int], key) -> dict[str, list[int]]:
    """Problems per fold for every configuration set and stratum, for the record."""

    counts: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        if row["problem_id"] not in folds:
            continue
        for name in row["sets"]:
            counts[f"{name} | {key(row)}"][folds[row["problem_id"]]] += 1
    return {name: [count[f] for f in range(FOLDS)] for name, count in sorted(counts.items())}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assignments", type=Path, default=FROZEN / "assignments.jsonl")
    parser.add_argument("--out", type=Path, default=ANALYSIS_FROZEN)
    parser.add_argument("--pooled", action="store_true", help="write folds-math-pooled.json with the expansion")
    parser.add_argument("--logic-extended", action="store_true",
                        help="write folds-logic-extended.json with the 200 added ZebraLogic puzzles")
    args = parser.parse_args(argv)
    if args.logic_extended:
        paths = frozen_paths("assignments.jsonl")
        rows = [row for path in paths for row in read_jsonl(path) if row["domain"] == "zebra"]
        original = json.loads((args.out / "folds-logic.json").read_text())["folds"]
        folds, stats = extend_logic_folds(rows, original)
        path = args.out / "folds-logic-extended.json"
        write_json(path, {
            "assignments_sha256": {p.relative_to(FROZEN.parents[2]).as_posix(): sha256_file(p) for p in paths},
            "rule": "rank by order_position within (houses, attributes) over every ZebraLogic puzzle, including "
                    "the December 3 extension; fold = (rank + attributes) % 5; related-group members take the "
                    "earliest member's fold, and a group with a puzzle in folds-logic.json keeps that fold. "
                    "Every puzzle in folds-logic.json keeps its fold.",
            "original_fold_assignments_sha256": json_sha256(original),
            "checks": stats,
            "folds": dict(sorted(folds.items())),
            "balance": balance(rows, folds, lambda r: f"{r['houses']}h {r['attributes']}a"),
        })
        print(f"{path}: {len(folds)} puzzles; {json.dumps(stats)}; sha256 {sha256_file(path)[:12]}")
        return
    if args.pooled:
        paths = frozen_paths("assignments.jsonl")
        rows = [row for path in paths for row in read_jsonl(path)]
        folds = math_folds(rows)
        original = json.loads((args.out / "folds-math.json").read_text())["folds"]
        changed = [pid for pid, fold in original.items() if folds.get(pid) != fold]
        if changed:
            raise ValueError(f"{len(changed)} original problems would change fold, e.g. {changed[:3]}")
        path = args.out / "folds-math-pooled.json"
        write_json(path, {
            "assignments_sha256": {p.relative_to(FROZEN.parents[2]).as_posix(): sha256_file(p) for p in paths},
            "rule": "rank by order_position within subject over every MATH training problem, including the "
                    "Modal expansion; fold = rank % 5. Every problem in folds-math.json keeps its fold.",
            "original_fold_assignments_sha256": json_sha256(original),
            "folds": dict(sorted(folds.items())),
            "balance": balance(rows, folds, lambda r: r["subject"]),
        })
        print(f"{path}: {len(folds)} problems ({len(original)} unchanged from folds-math.json); "
              f"sha256 {sha256_file(path)[:12]}")
        return
    rows = read_jsonl(args.assignments)
    assignment_path = args.assignments.resolve()
    source = {
        "assignments": assignment_path.relative_to(ROOT).as_posix() if assignment_path.is_relative_to(ROOT)
        else assignment_path.name,
        "assignments_sha256": sha256_file(assignment_path),
    }
    for name, folds, key, rule in (
        ("folds-math.json", math_folds(rows), lambda r: r["subject"],
         "rank by order_position within subject; fold = rank % 5"),
        ("folds-logic.json", logic_folds(rows), lambda r: f"{r['houses']}h {r['attributes']}a",
         "rank by order_position within (houses, attributes); fold = (rank + attributes) % 5; "
         "related-group members take the earliest member's fold"),
    ):
        path = args.out / name
        write_json(path, {**source, "rule": rule, "folds": dict(sorted(folds.items())),
                          "balance": balance(rows, folds, key)})
        print(f"{path}: {len(folds)} problems; sha256 {sha256_file(path)[:12]}")


if __name__ == "__main__":
    main()
