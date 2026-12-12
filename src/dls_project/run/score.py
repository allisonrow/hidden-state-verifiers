"""Score saved raw generations without rerunning the model."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.records import ReferenceRecord
from dls_project.run.records import RawGenerationRecord, ScoreRecord, record_sha256
from dls_project.score.math import score_math
from dls_project.score.zebra import score_zebra


# Names the answer-selection and equivalence rules that produced a label.
# Rules "2026-11-24" add the refinements from the pilot scoring review (docs/pilot.md).
SCORING_RULES = "2026-11-24"


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _score_record(
    raw: RawGenerationRecord,
    reference: ReferenceRecord,
) -> ScoreRecord:
    if raw.problem_id != reference.problem_id or raw.domain != reference.domain:
        raise ValueError(f"raw/reference mismatch for {raw.solution_id}")
    if raw.domain == "math":
        if not isinstance(reference.reference, str):
            raise ValueError("MATH reference must be text")
        result = score_math(
            raw.generated_text,
            reference.reference,
            problem_text=raw.user_prompt,
            thinking=raw.thinking,
        )
        scorer_name = "math-verify"
        scorer_version = _version("math-verify")
    else:
        if not isinstance(reference.reference, dict):
            raise ValueError("ZebraLogic reference must be an object")
        result = score_zebra(raw.generated_text, reference.reference, thinking=raw.thinking)
        scorer_name = "dls-project-zebra-exact-grid"
        scorer_version = _version("dls-project")

    format_keys = {
        "payload_start_character",
        "payload_end_character",
        "final_answer_opening_tags",
        "final_answer_closing_tags",
        "text_after_final_answer",
        "format_compliant",
        "answer_recovery",
        "original_payload_status",
    }
    format_diagnostics = {
        key: result.details.get(key) for key in sorted(format_keys)
    }
    details: dict[str, Any] = {
        key: value for key, value in result.details.items() if key not in format_keys
    }
    details["scoring_rules"] = SCORING_RULES
    raw_dict = raw.to_dict()
    return ScoreRecord(
        schema_version=1,
        run_id=raw.run_id,
        solution_id=raw.solution_id,
        problem_id=raw.problem_id,
        domain=raw.domain,
        raw_record_sha256=record_sha256(raw_dict),
        extracted_payload=result.extracted_payload,
        payload_start_character=result.details.get("payload_start_character"),
        payload_end_character=result.details.get("payload_end_character"),
        payload_start_token=None,
        payload_end_token_exclusive=None,
        parse_status=result.parse_status,
        parsed_answer=result.parsed_answer,
        correct=result.correct,
        error=result.error,
        format_diagnostics=format_diagnostics,
        scorer_name=scorer_name,
        scorer_version=scorer_version,
        details=details,
    )


def score_stage1_raw(
    raw_dir: Path,
    answer_key_path: Path,
    output_dir: Path,
) -> None:
    """Write one replaceable score shard for every complete raw shard."""

    references = {
        reference.problem_id: reference
        for reference in (
            ReferenceRecord.from_dict(row) for row in read_jsonl(answer_key_path)
        )
    }
    paths = sorted(raw_dir.glob("part-*.jsonl"))
    if not paths:
        raise ValueError(f"no raw generation shards found in {raw_dir}")
    for raw_path in paths:
        records = [RawGenerationRecord.from_dict(row) for row in read_jsonl(raw_path)]
        scores = []
        for record in records:
            try:
                reference = references[record.problem_id]
            except KeyError as error:
                raise ValueError(
                    f"answer key has no reference for {record.problem_id}"
                ) from error
            scores.append(_score_record(record, reference))
        output_path = output_dir / raw_path.name
        write_jsonl_atomic(output_path, (score.to_dict() for score in scores))
        print(f"Wrote {len(scores)} score records: {output_path}")
