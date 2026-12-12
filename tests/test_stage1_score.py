from pathlib import Path

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.run.records import RawGenerationRecord, ScoreRecord
from dls_project.run.score import score_stage1_raw


def test_saved_zebra_generation_can_be_scored_without_model(tmp_path: Path) -> None:
    raw = RawGenerationRecord(
        schema_version=1,
        run_id="smoke",
        solution_id="smoke:00:abc",
        problem_id="zebra:example",
        domain="zebra",
        model_id="Qwen/Qwen3-1.7B",
        model_revision="a" * 40,
        model_dtype="float16",
        thinking=False,
        sample_index=0,
        seed=123,
        generation_settings={"temperature": 0.7},
        user_prompt="Solve this.",
        formatted_prompt="<user>Solve this.</user><assistant>",
        prompt_token_ids=(1, 2),
        generated_token_ids=(3,),
        generated_text=(
            '<final_answer>{"solution":{"House 1":{"Color":"Red"}}}'
            "</final_answer>"
        ),
        generation_token_logprobs=(-0.1,),
        finish_reason="eos_token",
        truncated=False,
        generation_seconds=1.0,
        peak_gpu_memory_bytes=1024,
        environment={},
    )
    raw_dir = tmp_path / "raw"
    write_jsonl_atomic(raw_dir / "part-0000.jsonl", [raw.to_dict()])
    answer_path = tmp_path / "answers.jsonl"
    write_jsonl_atomic(
        answer_path,
        [
            {
                "schema_version": 1,
                "problem_id": "zebra:example",
                "domain": "zebra",
                "reference": {
                    "header": ["House", "Color"],
                    "rows": [["1", "Red"]],
                },
            }
        ],
    )

    score_dir = tmp_path / "scores"
    score_stage1_raw(raw_dir, answer_path, score_dir)

    score = ScoreRecord.from_dict(next(read_jsonl(score_dir / "part-0000.jsonl")))
    assert score.correct is True
    assert score.parse_status == "ok"
    assert score.format_diagnostics["format_compliant"] is True
    assert score.format_diagnostics["answer_recovery"] == "tagged_final_answer"
    assert score.details == {
        "correct_cells": 1,
        "total_cells": 1,
        "abbreviations_accepted": [],
        "scoring_rules": "2026-11-24",
    }
