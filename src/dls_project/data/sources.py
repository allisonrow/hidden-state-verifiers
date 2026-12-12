"""Convert public dataset rows into the project's small common format."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from dls_project.records import ProblemRecord, ReferenceRecord, SCHEMA_VERSION


@dataclass(frozen=True)
class LoadResult:
    pairs: tuple[tuple[ProblemRecord, ReferenceRecord], ...]
    exclusions: tuple[dict[str, Any], ...] = ()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _parse_math_level(value: str) -> int:
    match = re.fullmatch(r"Level\s+([1-5])", value.strip())
    if not match:
        raise ValueError(f"unexpected MATH level: {value!r}")
    return int(match.group(1))


def math_row_to_records(
    raw: Mapping[str, Any],
    *,
    repo_id: str,
    revision: str,
    config: str,
    split: str,
    row_number: int,
) -> tuple[ProblemRecord, ReferenceRecord]:
    problem_text = str(raw["problem"]).strip()
    content_sha256 = _text_hash(problem_text)
    problem_id = (
        f"math:{config}:{split}:{row_number:05d}:{content_sha256[:12]}"
    )
    problem = ProblemRecord(
        schema_version=SCHEMA_VERSION,
        problem_id=problem_id,
        domain="math",
        source_dataset=repo_id,
        source_revision=revision,
        source_config=config,
        source_split=split,
        source_row=row_number,
        content_sha256=content_sha256,
        problem_text=problem_text,
        subject=str(raw["type"]).strip(),
        difficulty=_parse_math_level(str(raw["level"])),
        puzzle_size=None,
        num_houses=None,
        answer_columns=(),
        pilot_only=True,
    )
    reference = ReferenceRecord(
        schema_version=SCHEMA_VERSION,
        problem_id=problem_id,
        domain="math",
        reference=str(raw["solution"]),
    )
    return problem, reference


def zebra_row_to_records(
    raw: Mapping[str, Any],
    *,
    repo_id: str,
    revision: str,
    config: str,
    split: str,
    row_number: int,
) -> tuple[ProblemRecord, ReferenceRecord]:
    problem_text = str(raw["puzzle"]).strip()
    content_sha256 = _text_hash(problem_text)
    solution = raw["solution"]
    if not isinstance(solution, Mapping):
        raise ValueError("ZebraLogic solution is not a JSON object")
    header = list(solution.get("header", []))
    rows = list(solution.get("rows", []))
    if not header or header[0] != "House" or not rows:
        raise ValueError("ZebraLogic solution has an unexpected table format")
    if any(len(row) != len(header) for row in rows):
        raise ValueError("ZebraLogic solution contains a row with the wrong width")

    source_id = str(raw["id"]).strip()
    problem_id = f"zebra:{source_id}"
    problem = ProblemRecord(
        schema_version=SCHEMA_VERSION,
        problem_id=problem_id,
        domain="zebra",
        source_dataset=repo_id,
        source_revision=revision,
        source_config=config,
        source_split=split,
        source_row=row_number,
        content_sha256=content_sha256,
        problem_text=problem_text,
        subject=None,
        difficulty=None,
        puzzle_size=str(raw["size"]).strip(),
        num_houses=len(rows),
        answer_columns=tuple(str(column) for column in header[1:]),
        pilot_only=True,
    )
    reference = ReferenceRecord(
        schema_version=SCHEMA_VERSION,
        problem_id=problem_id,
        domain="zebra",
        reference={"header": header, "rows": rows},
    )
    return problem, reference


def load_math_records(
    source: Mapping[str, Any],
) -> LoadResult:
    from datasets import load_dataset

    records: list[tuple[ProblemRecord, ReferenceRecord]] = []
    exclusions: list[dict[str, Any]] = []
    for config in source["configs"]:
        dataset = load_dataset(
            source["repo_id"],
            config,
            split=source["split"],
            revision=source["revision"],
        )
        for row_number, raw in enumerate(dataset):
            try:
                records.append(
                    math_row_to_records(
                        raw,
                        repo_id=source["repo_id"],
                        revision=source["revision"],
                        config=config,
                        split=source["split"],
                        row_number=row_number,
                    )
                )
            except ValueError as error:
                if str(raw.get("level", "")).strip() != "Level ?":
                    raise
                exclusions.append(
                    {
                        "source_config": config,
                        "source_split": source["split"],
                        "source_row": row_number,
                        "reason": str(error),
                        "content_sha256": _text_hash(str(raw.get("problem", ""))),
                    }
                )
    return LoadResult(tuple(records), tuple(exclusions))


def load_zebra_records(
    source: Mapping[str, Any],
) -> LoadResult:
    from datasets import load_dataset

    dataset = load_dataset(
        source["repo_id"],
        source["config"],
        split=source["split"],
        revision=source["revision"],
    )
    return LoadResult(
        tuple(
            zebra_row_to_records(
                raw,
                repo_id=source["repo_id"],
                revision=source["revision"],
                config=source["config"],
                split=source["split"],
                row_number=row_number,
            )
            for row_number, raw in enumerate(dataset)
        )
    )


def split_pairs(
    pairs: Iterable[tuple[ProblemRecord, ReferenceRecord]],
) -> tuple[list[ProblemRecord], list[ReferenceRecord]]:
    problems: list[ProblemRecord] = []
    references: list[ReferenceRecord] = []
    for problem, reference in pairs:
        problems.append(problem)
        references.append(reference)
    return problems, references

