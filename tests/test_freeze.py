import json

from dls_project.cli import _file_sha256, freeze_pilot_list
from dls_project.io import write_json_atomic, write_jsonl_atomic
from dls_project.records import ProblemRecord, ReferenceRecord


def test_freeze_is_hash_checked_and_idempotent(tmp_path) -> None:
    candidate_dir = tmp_path / "candidate"
    frozen_dir = tmp_path / "frozen"
    config_path = tmp_path / "pilot.yaml"
    config_path.write_text("schema_version: 1\n", encoding="utf-8")

    problem = ProblemRecord(
        schema_version=1,
        problem_id="zebra:test",
        domain="zebra",
        source_dataset="example/zebra",
        source_revision="a" * 40,
        source_config="grid_mode",
        source_split="test",
        source_row=0,
        content_sha256="b" * 64,
        problem_text="A two-house puzzle.",
        subject=None,
        difficulty=None,
        puzzle_size="2*2",
        num_houses=2,
        answer_columns=("Name", "Color"),
        pilot_only=True,
    )
    reference = ReferenceRecord(
        schema_version=1,
        problem_id="zebra:test",
        domain="zebra",
        reference={
            "header": ["House", "Name", "Color"],
            "rows": [["1", "Alice", "Blue"], ["2", "Bob", "Red"]],
        },
    )
    problem_path = candidate_dir / "problem-list.candidate.jsonl"
    answer_path = candidate_dir / "answer-key.candidate.jsonl"
    write_jsonl_atomic(problem_path, [problem.to_dict()])
    write_jsonl_atomic(answer_path, [reference.to_dict()])
    write_json_atomic(
        candidate_dir / "selection-summary.candidate.json",
        {
            "files": {
                problem_path.name: _file_sha256(problem_path),
                answer_path.name: _file_sha256(answer_path),
            }
        },
    )

    freeze_pilot_list(config_path, candidate_dir, frozen_dir)
    first_manifest = json.loads(
        (frozen_dir / "manifest.json").read_text(encoding="utf-8")
    )
    freeze_pilot_list(config_path, candidate_dir, frozen_dir)
    second_manifest = json.loads(
        (frozen_dir / "manifest.json").read_text(encoding="utf-8")
    )

    assert first_manifest == second_manifest
    assert first_manifest["status"] == "frozen"
    assert first_manifest["problem_count"] == 1
