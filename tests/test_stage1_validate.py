import hashlib
from pathlib import Path

import numpy as np

from dls_project.io import write_json_atomic, write_jsonl_atomic
from dls_project.run.records import (
    FeatureRecord,
    RawGenerationRecord,
    ReplayRecord,
    ScoreRecord,
    record_sha256,
)
from dls_project.run.replay import _write_npz_atomic
from dls_project.run.validate import validate_stage1_smoke


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_completed_smoke_records_are_joined_and_validated(tmp_path: Path) -> None:
    run_dir = tmp_path / "model-run"
    solution_id = "smoke:00:abc"
    raw = RawGenerationRecord(
        schema_version=1,
        run_id="smoke",
        solution_id=solution_id,
        problem_id="math:example",
        domain="math",
        model_id="Qwen/Qwen3-1.7B",
        model_revision="a" * 40,
        model_dtype="float16",
        thinking=False,
        sample_index=0,
        seed=1,
        generation_settings={},
        user_prompt="question",
        formatted_prompt="prompt",
        prompt_token_ids=(1,),
        generated_token_ids=(2,),
        generated_text="<final_answer>1</final_answer>",
        generation_token_logprobs=(-0.5,),
        finish_reason="eos_token",
        truncated=False,
        generation_seconds=1.0,
        peak_gpu_memory_bytes=100,
        environment={},
    )
    raw_hash = record_sha256(raw.to_dict())
    score = ScoreRecord(
        schema_version=1,
        run_id="smoke",
        solution_id=solution_id,
        problem_id="math:example",
        domain="math",
        raw_record_sha256=raw_hash,
        extracted_payload="1",
        payload_start_character=14,
        payload_end_character=15,
        payload_start_token=None,
        payload_end_token_exclusive=None,
        parse_status="ok",
        parsed_answer=["1"],
        correct=True,
        error=None,
        format_diagnostics={"format_compliant": True},
        scorer_name="test",
        scorer_version="1",
        details={},
    )
    comparison = {
        "exact_all_layers": True,
        "max_absolute_error": 0.0,
        "max_relative_error": 0.0,
        "max_summary_absolute_error": 0.0,
        "layers": [],
    }
    replay = ReplayRecord(
        schema_version=1,
        run_id="smoke",
        solution_id=solution_id,
        problem_id="math:example",
        raw_record_sha256=raw_hash,
        replay_token_logprobs=(-0.5,),
        generation_logprob_comparison={
            "token_count": 1,
            "max_absolute_error": 0.0,
            "mean_absolute_error": 0.0,
        },
        block_hook_comparison=comparison,
        block_reconstruction_comparison=comparison,
        token_positions={},
        replay_seconds=2.0,
        peak_gpu_memory_bytes=200,
        environment={},
    )

    feature_path = run_dir / "features" / "part-0000.npz"
    array = np.zeros((3, 1, 4, 2), dtype=np.float32)
    _write_npz_atomic(feature_path, {"solution_0000": array})
    feature = FeatureRecord(
        schema_version=1,
        run_id="smoke",
        solution_id=solution_id,
        problem_id="math:example",
        raw_record_sha256=raw_hash,
        signal_names=("block_output", "attention_output", "mlp_output"),
        layer_numbers=(0,),
        summary_names=(
            "reasoning_endpoint",
            "answer_endpoint",
            "reasoning_mean",
            "prompt_to_reasoning_delta",
        ),
        token_positions={},
        source_dtype="float16",
        saved_dtype="float32",
        array_shape=array.shape,
        shard_path="features/part-0000.npz",
        shard_key="solution_0000",
        shard_sha256=_sha256(feature_path),
    )
    write_jsonl_atomic(run_dir / "raw" / "part-0000.jsonl", [raw.to_dict()])
    write_jsonl_atomic(run_dir / "scores" / "part-0000.jsonl", [score.to_dict()])
    write_jsonl_atomic(run_dir / "replay" / "part-0000.jsonl", [replay.to_dict()])
    write_jsonl_atomic(
        run_dir / "features" / "part-0000.jsonl", [feature.to_dict()]
    )
    manifest_path = tmp_path / "run-manifest.json"
    write_json_atomic(
        manifest_path,
        {
            "run_id": "smoke",
            "model": {
                "model_id": "Qwen/Qwen3-1.7B",
                "revision": "a" * 40,
                "torch_dtype": "float16",
                "thinking": False,
            },
            "solutions": [
                {
                    "solution_id": solution_id,
                    "problem_id": "math:example",
                    "sample_index": 0,
                    "seed": 1,
                }
            ],
            "replay": {
                "signal_names": [
                    "block_output",
                    "attention_output",
                    "mlp_output",
                ],
                "summary_names": [
                    "reasoning_endpoint",
                    "answer_endpoint",
                    "reasoning_mean",
                    "prompt_to_reasoning_delta",
                ],
            },
        },
    )

    report = validate_stage1_smoke(
        manifest_path, run_dir, run_dir / "validation-summary.json"
    )

    assert report["status"] == "ready_for_manual_review"
    assert report["traceability"] == "passed"
    assert report["counts"]["solutions"] == 1
    assert report["capture_checks"]["block_hooks_exact_for_all_solutions"] is True
