"""Nominate MATH training-test problem pairs for duplicate review.

Text similarity only nominates pairs. Two problems can share a template and
still ask different questions, so a person reviews each nominated pair, and only
a confirmed duplicate removes the training problem from fitting. The test set
never changes.

Similarity is the cosine of normalized word 3-5-gram counts, the rule the
frozen ZebraLogic audit used (``shingles`` and ``cosine`` in
``scripts/stage3/build_main_manifest.py``, copied here unchanged). Only problem
statements are read, never answers, scores, or responses.

The review file lists each pair with both statements and an empty verdict for
the reviewer to fill in (``duplicate`` or ``distinct``). Usage::

    .venv/bin/python -m analysis.near_duplicates

``--expansion`` repeats the audit over every frozen MATH problem, including the
Modal expansion's training and test blocks, and lists only pairs the
original review has not already decided. It writes separate
``-expansion`` files and leaves the frozen review untouched. A confirmed pair
removes its training problem from every fit, including the original ones.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from analysis.common import ANALYSIS_FROZEN, FROZEN, frozen_paths, read_jsonl, sha256_file, write_json

NOMINATE_AT = 0.50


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


def nominate(
    train: dict[str, str], test: dict[str, str], threshold: float
) -> tuple[list[dict], dict[str, int]]:
    """Pairs at or above ``threshold``, and a count of all pairs by tenth of cosine."""

    grams = {pid: shingles(text) for pid, text in {**train, **test}.items()}
    pairs = []
    histogram: Counter = Counter()
    for train_id in sorted(train):
        for test_id in sorted(test):
            value = cosine(grams[train_id], grams[test_id])
            histogram[f"{min(int(value * 10), 9) / 10:.1f}"] += 1
            if value >= threshold:
                pairs.append({"train_id": train_id, "test_id": test_id, "cosine": round(value, 4)})
    pairs.sort(key=lambda p: (-p["cosine"], p["train_id"], p["test_id"]))
    return pairs, dict(sorted(histogram.items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=float, default=NOMINATE_AT)
    parser.add_argument("--out", type=Path, default=ANALYSIS_FROZEN)
    parser.add_argument("--expansion", action="store_true",
                        help="include the Modal expansion blocks; list only pairs not yet reviewed")
    args = parser.parse_args(argv)
    if args.expansion:
        assignment_files, problem_files = frozen_paths("assignments.jsonl"), frozen_paths("problem-list.jsonl")
    else:
        assignment_files, problem_files = [FROZEN / "assignments.jsonl"], [FROZEN / "problem-list.jsonl"]
    assignments = [row for path in assignment_files for row in read_jsonl(path)]
    problems = {row["problem_id"]: row for path in problem_files for row in read_jsonl(path)}
    split = {row["problem_id"]: row.get("official_split") for row in assignments if row["domain"] == "math"}
    train = {pid: problems[pid]["problem_text"] for pid, s in split.items() if s == "train"}
    test = {pid: problems[pid]["problem_text"] for pid, s in split.items() if s == "test"}
    pairs, histogram = nominate(train, test, args.threshold)
    suffix, reviewed = "", set()
    if args.expansion:
        suffix = "-expansion"
        verdicts = json.loads((args.out / "math-near-duplicate-verdicts.json").read_text())
        reviewed = {(pair["train_id"], pair["test_id"]) for pair in verdicts["pairs"]}
        pairs = [pair for pair in pairs if (pair["train_id"], pair["test_id"]) not in reviewed]
    write_json(args.out / f"math-near-duplicate-nominations{suffix}.json", {
        "rule": f"cosine of normalized word 3-5-gram counts >= {args.threshold}",
        **({"problem_lists_sha256": {path.relative_to(FROZEN.parents[2]).as_posix(): sha256_file(path)
                                     for path in problem_files},
            "already_reviewed_pairs_left_out": len(reviewed)} if args.expansion
           else {"problem_list_sha256": sha256_file(FROZEN / "problem-list.jsonl")}),
        "train_problems": len(train), "test_problems": len(test),
        "all_pairs_by_cosine_tenth": histogram, "pairs": pairs,
    })
    lines = [
        f"# MATH training-test near-duplicate review{' (with the Modal expansion)' if args.expansion else ''}", "",
        f"{len(pairs)} pairs with cosine at least {args.threshold}, from {len(train)} training and {len(test)} test problems. "
        "Mark each verdict `duplicate` (the same question, so the training problem leaves fitting) or `distinct`.", "",
    ]
    for number, pair in enumerate(pairs, start=1):
        lines += [
            f"## Pair {number}: cosine {pair['cosine']}", "",
            f"Training `{pair['train_id']}`:", "", "> " + train[pair["train_id"]].replace("\n", "\n> "), "",
            f"Test `{pair['test_id']}`:", "", "> " + test[pair["test_id"]].replace("\n", "\n> "), "",
            "Verdict: ", "",
        ]
    review = args.out / f"math-near-duplicate-review{suffix}.md"
    review.write_text("\n".join(lines))
    print(f"{len(pairs)} nominated pairs; all pairs by cosine tenth {histogram}; review file {review}")


if __name__ == "__main__":
    main()
