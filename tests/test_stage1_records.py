from pathlib import Path

import pytest

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.records import RecordValidationError
from dls_project.run.records import FeatureRecord, RawGenerationRecord


def _raw_record() -> RawGenerationRecord:
    return RawGenerationRecord(
        schema_version=1,
        run_id="smoke",
        solution_id="smoke:00:abc",
        problem_id="math:example",
        domain="math",
        model_id="Qwen/Qwen3-1.7B",
        model_revision="a" * 40,
        model_dtype="float16",
        thinking=False,
        sample_index=0,
        seed=123,
        generation_settings={"temperature": 0.7},
        user_prompt="Solve this.",
        formatted_prompt="<user>Solve this.</user><assistant>",
        prompt_token_ids=(1, 2, 3),
        generated_token_ids=(4, 5),
        generated_text="answer",
        generation_token_logprobs=(-0.1, -0.2),
        finish_reason="eos_token",
        truncated=False,
        generation_seconds=1.25,
        peak_gpu_memory_bytes=1024,
        environment={"torch": "test"},
    )


def test_raw_generation_record_round_trips_through_jsonl(tmp_path: Path) -> None:
    record = _raw_record()
    path = tmp_path / "raw.jsonl"
    write_jsonl_atomic(path, [record.to_dict()])

    loaded = RawGenerationRecord.from_dict(next(read_jsonl(path)))
    assert loaded == record


def test_raw_generation_requires_one_logprob_per_token() -> None:
    values = _raw_record().to_dict()
    values["generation_token_logprobs"] = [-0.1]

    with pytest.raises(RecordValidationError, match="each generated token"):
        RawGenerationRecord.from_dict(values)


def test_feature_shape_axes_must_match_metadata() -> None:
    values = {
        "schema_version": 1,
        "run_id": "smoke",
        "solution_id": "smoke:00:abc",
        "problem_id": "math:example",
        "raw_record_sha256": "a" * 64,
        "signal_names": ["block_output", "attention_output", "mlp_output"],
        "layer_numbers": [0, 1],
        "summary_names": ["reasoning_endpoint", "answer_endpoint"],
        "token_positions": {},
        "source_dtype": "float16",
        "saved_dtype": "float32",
        "array_shape": [3, 2, 3, 8],
        "shard_path": "features/problem-000.npz",
        "shard_key": "solution_0",
        "shard_sha256": "b" * 64,
    }

    with pytest.raises(RecordValidationError, match="array_shape"):
        FeatureRecord.from_dict(values)
