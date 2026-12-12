from pathlib import Path

import pytest

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.records import ProblemRecord, RecordValidationError


def _math_problem() -> ProblemRecord:
    return ProblemRecord(
        schema_version=1,
        problem_id="math:algebra:train:00000:123456789abc",
        domain="math",
        source_dataset="example/math",
        source_revision="a" * 40,
        source_config="algebra",
        source_split="train",
        source_row=0,
        content_sha256="b" * 64,
        problem_text="What is 1+1?",
        subject="Algebra",
        difficulty=1,
        puzzle_size=None,
        num_houses=None,
        answer_columns=(),
        pilot_only=True,
    )


def test_problem_round_trip_and_atomic_jsonl(tmp_path: Path) -> None:
    problem = _math_problem()
    path = tmp_path / "nested" / "problems.jsonl"
    write_jsonl_atomic(path, [problem.to_dict()])
    rows = list(read_jsonl(path))
    assert ProblemRecord.from_dict(rows[0]) == problem
    assert not list(path.parent.glob("*.tmp"))


def test_problem_record_rejects_unknown_fields() -> None:
    data = _math_problem().to_dict()
    data["surprise"] = True
    with pytest.raises(RecordValidationError, match="unexpected fields"):
        ProblemRecord.from_dict(data)

