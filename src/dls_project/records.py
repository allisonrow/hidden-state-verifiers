"""Small, validated records used before model generation begins.

The problem list and answer key are deliberately separate. Generation code can
read the problem list without having access to reference answers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping


SCHEMA_VERSION = 1
DOMAINS = {"math", "zebra"}


class RecordValidationError(ValueError):
    """Raised when a saved record is incomplete or internally inconsistent."""


def _check_keys(data: Mapping[str, Any], record_type: type) -> None:
    expected = {field.name for field in fields(record_type)}
    actual = set(data)
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        pieces = []
        if missing:
            pieces.append(f"missing fields: {sorted(missing)}")
        if extra:
            pieces.append(f"unexpected fields: {sorted(extra)}")
        raise RecordValidationError("; ".join(pieces))


@dataclass(frozen=True)
class ProblemRecord:
    """One model input, without its answer."""

    schema_version: int
    problem_id: str
    domain: str
    source_dataset: str
    source_revision: str
    source_config: str
    source_split: str
    source_row: int
    content_sha256: str
    problem_text: str
    subject: str | None
    difficulty: int | None
    puzzle_size: str | None
    num_houses: int | None
    answer_columns: tuple[str, ...]
    pilot_only: bool

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordValidationError(
                f"unsupported schema_version {self.schema_version}"
            )
        if not self.problem_id or not self.problem_text:
            raise RecordValidationError("problem_id and problem_text cannot be empty")
        if self.domain not in DOMAINS:
            raise RecordValidationError(f"unknown domain: {self.domain}")
        if self.source_row < 0:
            raise RecordValidationError("source_row must be non-negative")
        if len(self.content_sha256) != 64:
            raise RecordValidationError("content_sha256 must contain 64 characters")
        if self.domain == "math":
            if self.subject is None or self.difficulty not in {1, 2, 3, 4, 5}:
                raise RecordValidationError(
                    "math records need a subject and difficulty from 1 through 5"
                )
            if self.puzzle_size is not None or self.num_houses is not None:
                raise RecordValidationError("math records cannot have puzzle dimensions")
        if self.domain == "zebra":
            if not self.puzzle_size or not self.num_houses or not self.answer_columns:
                raise RecordValidationError(
                    "zebra records need puzzle_size, num_houses, and answer_columns"
                )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["answer_columns"] = list(self.answer_columns)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProblemRecord":
        _check_keys(data, cls)
        converted = dict(data)
        converted["answer_columns"] = tuple(converted["answer_columns"])
        return cls(**converted)


@dataclass(frozen=True)
class ReferenceRecord:
    """The answer for one problem, stored outside the generation input list."""

    schema_version: int
    problem_id: str
    domain: str
    reference: str | dict[str, Any]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RecordValidationError(
                f"unsupported schema_version {self.schema_version}"
            )
        if not self.problem_id:
            raise RecordValidationError("problem_id cannot be empty")
        if self.domain not in DOMAINS:
            raise RecordValidationError(f"unknown domain: {self.domain}")
        if not isinstance(self.reference, (str, dict)):
            raise RecordValidationError("reference must be text or a JSON object")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReferenceRecord":
        _check_keys(data, cls)
        return cls(**dict(data))

