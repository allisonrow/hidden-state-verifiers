"""Deterministic, metadata-only selection for the pilot problem list."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Iterable

from dls_project.records import ProblemRecord, ReferenceRecord


Pair = tuple[ProblemRecord, ReferenceRecord]


def _stable_number(seed: int, *parts: object) -> int:
    text = "|".join([str(seed), *(str(part) for part in parts)])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _balanced_quotas(values: list[object], total: int, seed: int, label: str):
    base, remainder = divmod(total, len(values))
    order = sorted(values, key=lambda value: _stable_number(seed, label, value))
    return {
        value: base + (1 if index < remainder else 0)
        for index, value in enumerate(order)
    }


def select_math_problems(pairs: Iterable[Pair], total: int, seed: int) -> list[Pair]:
    """Balance the sample across both MATH subject and difficulty.

    Selection uses only IDs and metadata. Reference answers never influence
    which problems enter the pilot.
    """

    groups: dict[tuple[str, int], list[Pair]] = defaultdict(list)
    for pair in pairs:
        problem = pair[0]
        if problem.domain != "math" or problem.subject is None or problem.difficulty is None:
            raise ValueError("select_math_problems received a non-MATH record")
        groups[(problem.subject, problem.difficulty)].append(pair)

    subjects = sorted({subject for subject, _ in groups})
    difficulties = sorted({difficulty for _, difficulty in groups})
    if not subjects or not difficulties:
        raise ValueError("no MATH records were provided")

    subject_quota = _balanced_quotas(subjects, total, seed, "subject")
    difficulty_quota = _balanced_quotas(
        difficulties, total, seed, "difficulty"
    )
    for group in groups.values():
        group.sort(key=lambda pair: _stable_number(seed, pair[0].problem_id))

    subject_count: Counter[str] = Counter()
    difficulty_count: Counter[int] = Counter()
    cell_count: Counter[tuple[str, int]] = Counter()
    selected: list[Pair] = []

    for step in range(total):
        candidates = [
            key
            for key, group in groups.items()
            if group
            and subject_count[key[0]] < subject_quota[key[0]]
            and difficulty_count[key[1]] < difficulty_quota[key[1]]
        ]
        if not candidates:
            raise ValueError(
                "cannot satisfy the requested subject and difficulty balance"
            )
        subject, difficulty = min(
            candidates,
            key=lambda key: (
                cell_count[key],
                -(subject_quota[key[0]] - subject_count[key[0]]),
                -(difficulty_quota[key[1]] - difficulty_count[key[1]]),
                _stable_number(seed, "cell", step, *key),
            ),
        )
        selected.append(groups[(subject, difficulty)].pop(0))
        subject_count[subject] += 1
        difficulty_count[difficulty] += 1
        cell_count[(subject, difficulty)] += 1

    return sorted(selected, key=lambda pair: pair[0].problem_id)


def select_zebra_problems(
    pairs: Iterable[Pair], per_size: int, seed: int
) -> list[Pair]:
    """Select the same number of ZebraLogic puzzles from every size."""

    groups: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        problem = pair[0]
        if problem.domain != "zebra" or problem.puzzle_size is None:
            raise ValueError("select_zebra_problems received a non-ZebraLogic record")
        groups[problem.puzzle_size].append(pair)

    selected: list[Pair] = []
    for size, group in sorted(groups.items()):
        if len(group) < per_size:
            raise ValueError(f"size {size} has only {len(group)} records")
        ordered = sorted(
            group,
            key=lambda pair: _stable_number(seed, "zebra", pair[0].problem_id),
        )
        selected.extend(ordered[:per_size])
    return sorted(selected, key=lambda pair: pair[0].problem_id)

