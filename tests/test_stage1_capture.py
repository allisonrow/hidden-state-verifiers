from pathlib import Path

import numpy as np
import pytest
import yaml

from dls_project.run.preflight import prepare_smoke_manifest
from dls_project.run.records import CaptureCheckRecord, CaptureRecord
from dls_project.run.token_positions import SummaryTokenPositions


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "artifacts/pilot/frozen"
CONFIG_PAIRS = [
    ("stage1-smoke.yaml", "stage1-capture-1.7b.yaml"),
    ("stage1-smoke-4b.yaml", "stage1-capture-4b.yaml"),
    ("stage1-smoke-thinking.yaml", "stage1-capture-1.7b-thinking.yaml"),
    ("stage1-smoke-4b-thinking.yaml", "stage1-capture-4b-thinking.yaml"),
]


def _manifest(name: str) -> dict:
    return prepare_smoke_manifest(
        ROOT / "configs" / "pilot" / name, FROZEN / "problem-list.jsonl", FROZEN / "manifest.json"
    )


@pytest.mark.parametrize(("replay_name", "capture_name"), CONFIG_PAIRS)
def test_capture_configs_repeat_the_original_smoke_settings(
    replay_name: str, capture_name: str
) -> None:
    replay = _manifest(replay_name)
    capture = _manifest(capture_name)

    assert "capture" in capture and "replay" not in capture
    assert capture["run_id"] != replay["run_id"]
    assert capture["model"] == replay["model"]
    assert capture["generation"] == replay["generation"]
    assert capture["problems"] == replay["problems"]
    assert [row["seed"] for row in capture["solutions"]] == [
        row["seed"] for row in replay["solutions"]
    ]
    assert capture["capture"]["verify_with_replay"] is True


@pytest.mark.parametrize("sections", [[], ["replay", "capture"]])
def test_config_must_choose_exactly_one_state_method(tmp_path: Path, sections: list[str]) -> None:
    config = yaml.safe_load((ROOT / "configs/pilot/stage1-capture-1.7b.yaml").read_text())
    settings = config.pop("capture")
    for name in sections:
        config[name] = settings
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError, match="exactly one"):
        prepare_smoke_manifest(path, FROZEN / "problem-list.jsonl", FROZEN / "manifest.json")


def test_capture_records_round_trip() -> None:
    digest = "a" * 64
    capture = CaptureRecord(
        schema_version=1,
        run_id="run",
        solution_id="solution",
        problem_id="problem",
        raw_record_sha256=digest,
        token_positions={"status": "ok"},
        captured_length=10,
        forward_calls=4,
        state_logprob_comparison={"token_count": 3, "exact": True, "max_absolute_error": 0.0},
        reconstruction_check=None,
        state_digests={"block_output": digest},
        summary_seconds=0.1,
        state_logprob_seconds=None,
        digest_seconds=0.2,
    )
    check = CaptureCheckRecord(
        schema_version=1,
        run_id="run",
        solution_id="solution",
        problem_id="problem",
        raw_record_sha256=digest,
        replay_logprob_comparison={"token_count": 3, "exact": True, "max_absolute_error": 0.0},
        block_hook_comparison={"exact_all_layers_and_tokens": True, "max_absolute_error": 0.0},
        state_digests_match={"block_output": True},
        features_equal=True,
        max_feature_absolute_error=0.0,
        replay_seconds=1.0,
        peak_gpu_memory_bytes=None,
        environment={},
    )

    assert CaptureRecord.from_dict(capture.to_dict()) == capture
    assert CaptureCheckRecord.from_dict(check.to_dict()) == check


# The remaining tests run a tiny randomly initialized Qwen3 on the CPU. They
# check the capture logic, not Qwen's weights, and skip when PyTorch is absent.


def _tiny_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )
    return torch, transformers, transformers.Qwen3ForCausalLM(config).eval()


GENERATION = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "max_new_tokens": 30,
}
PROMPT = tuple(range(5, 17))


@pytest.mark.parametrize("staging_tokens", [1, 4, 128])
def test_captured_states_match_one_token_replay_exactly(staging_tokens: int) -> None:
    torch, transformers, model = _tiny_model()
    from dls_project.run import capture

    recorder = capture.StateRecorder(
        torch, model, 64, staging_tokens=staging_tokens, check_reconstruction=True
    )
    generated = capture.generate_with_capture(
        torch, model, recorder, PROMPT, GENERATION, 123, transformers.set_seed
    )
    tokens = generated["generated_token_ids"]
    length = generated["captured_length"]
    assert length == len(PROMPT) + len(tokens)
    assert generated["forward_calls"] == len(tokens) + 1
    assert recorder.reconstruction_summary()["exact_all_layers_and_tokens"]

    positions = SummaryTokenPositions(
        status="ok",
        reasoning_endpoint=length - 2,
        answer_endpoint=length - 1,
        reasoning_tokens=tuple(range(len(PROMPT), length - 1)),
        prompt_last_token=len(PROMPT) - 1,
        answer_start_token=None,
        answer_end_token_exclusive=None,
        notes=(),
    )
    device = torch.device("cpu")
    captured_features = capture.summarize_buffer(torch, recorder.buffer, length, positions, device)
    captured_digests = capture.buffer_digests(torch, recorder.buffer, length)
    state_logprobs = capture.chosen_logprobs_from_states(
        torch, model, recorder.buffer, len(PROMPT), tokens, device
    )
    assert capture.logprob_comparison(
        generated["generation_token_logprobs"], state_logprobs
    )["exact"]

    replay = capture.replay_with_capture(torch, model, recorder, PROMPT, tokens)
    assert replay["captured_length"] == length
    assert replay["block_hook_comparison"]["exact_all_layers_and_tokens"]
    assert capture.buffer_digests(torch, recorder.buffer, length) == captured_digests
    assert np.array_equal(
        capture.summarize_buffer(torch, recorder.buffer, length, positions, device),
        captured_features,
    )
    assert capture.logprob_comparison(
        generated["generation_token_logprobs"], replay["replay_token_logprobs"]
    )["exact"]


def test_same_seed_reproduces_tokens_and_states() -> None:
    torch, transformers, model = _tiny_model()
    from dls_project.run import capture

    recorder = capture.StateRecorder(torch, model, 64, staging_tokens=4)
    first = capture.generate_with_capture(
        torch, model, recorder, PROMPT, GENERATION, 7, transformers.set_seed
    )
    first_digests = capture.buffer_digests(torch, recorder.buffer, first["captured_length"])
    second = capture.generate_with_capture(
        torch, model, recorder, PROMPT, GENERATION, 7, transformers.set_seed
    )

    assert second["generated_token_ids"] == first["generated_token_ids"]
    assert capture.buffer_digests(torch, recorder.buffer, second["captured_length"]) == first_digests


def test_recorder_refuses_to_overflow_its_buffer() -> None:
    torch, transformers, model = _tiny_model()
    from dls_project.run import capture

    recorder = capture.StateRecorder(torch, model, len(PROMPT) + 3)
    with pytest.raises(ValueError, match="capacity"):
        capture.generate_with_capture(
            torch, model, recorder, PROMPT, GENERATION, 1, transformers.set_seed
        )


@pytest.mark.parametrize(
    ("name", "thinking", "cap"),
    [
        ("stage2-1.7b.yaml", False, 4096),
        ("stage2-4b.yaml", False, 4096),
        ("stage2-1.7b-thinking.yaml", True, 8192),
        ("stage2-4b-thinking.yaml", True, 8192),
    ],
)
def test_stage2_manifests_cover_the_frozen_pilot(name: str, thinking: bool, cap: int) -> None:
    manifest = _manifest(name)
    frozen = [row for row in (FROZEN / "problem-list.jsonl").read_text().splitlines() if row]

    assert len(manifest["problems"]) == len(frozen) == 100
    assert [p["domain"] for p in manifest["problems"]].count("math") == 50
    assert len(manifest["solutions"]) == 400
    assert len({row["solution_id"] for row in manifest["solutions"]}) == 400
    assert len({row["seed"] for row in manifest["solutions"]}) == 400
    assert manifest["model"]["thinking"] is thinking
    assert manifest["generation"]["max_new_tokens"] == cap
    assert manifest["capture"]["check_state_logprobs"] is True


def test_stage2_seeds_repeat_the_smoke_seeds_for_shared_problems() -> None:
    smoke = _manifest("stage1-capture-1.7b.yaml")
    stage2 = _manifest("stage2-1.7b.yaml")
    stage2_seeds = {
        (row["problem_id"], row["sample_index"]): row["seed"] for row in stage2["solutions"]
    }
    for row in smoke["solutions"]:
        assert stage2_seeds[(row["problem_id"], row["sample_index"])] == row["seed"]


def test_stage2_requires_all_frozen_problems(tmp_path: Path) -> None:
    config = yaml.safe_load((ROOT / "configs/pilot/stage2-1.7b.yaml").read_text())
    config["problem_ids"] = ["zebra:lgp-test-2x2-1"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="all_frozen"):
        prepare_smoke_manifest(path, FROZEN / "problem-list.jsonl", FROZEN / "manifest.json")


def test_nonthinking_stage2_manifests_record_the_timing_subset() -> None:
    for name in ["stage2-1.7b.yaml", "stage2-4b.yaml"]:
        manifest = _manifest(name)
        subset = manifest["timing_subset_problem_ids"]
        assert len(subset) == 10
        assert sum(problem_id.startswith("math:") for problem_id in subset) == 5
    assert "timing_subset_problem_ids" not in _manifest("stage2-1.7b-thinking.yaml")
