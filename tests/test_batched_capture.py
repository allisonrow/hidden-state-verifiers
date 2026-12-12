"""Batched capture on a tiny randomly initialized Qwen3 on the CPU.

These tests check the batching logic, not Qwen's weights. Several token IDs
are treated as end-of-sequence so that rows finish at different lengths.
"""

import numpy as np
import pytest

from dls_project.run.token_positions import SummaryTokenPositions


EOS = {3, 11, 29, 41, 53, 67, 71, 89}
GENERATION = {
    "do_sample": True,
    "temperature": 1.5,
    "top_p": 0.95,
    "top_k": 40,
    "max_new_tokens": 40,
}
PROMPT = tuple(range(5, 17))
SEEDS = (101, 202, 303, 404)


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
        pad_token_id=3,
    )
    model = transformers.Qwen3ForCausalLM(config).eval()
    model.generation_config.pad_token_id = 3
    return torch, model


def _positions(length: int) -> SummaryTokenPositions:
    return SummaryTokenPositions(
        status="ok",
        reasoning_endpoint=length - 2,
        answer_endpoint=length - 1,
        reasoning_tokens=tuple(range(len(PROMPT), length - 1)),
        prompt_last_token=len(PROMPT) - 1,
        answer_start_token=None,
        answer_end_token_exclusive=None,
        notes=(),
    )


def _generate(torch, model, seeds, *, record=True, staging_tokens=4, keep=False):
    """Generate one batch. The recorder's hooks are removed unless ``keep``."""

    from dls_project.run import capture

    recorder = None
    if record:
        recorder = capture.StateRecorder(
            torch,
            model,
            len(PROMPT) + GENERATION["max_new_tokens"],
            staging_tokens=staging_tokens,
            check_reconstruction=True,
            batch_size=len(seeds),
        )
    result = capture.generate_batch_with_capture(
        torch, model, recorder, PROMPT, GENERATION, seeds, EOS
    )
    if recorder is not None and not keep:
        recorder.remove()
    return recorder, result


@pytest.mark.parametrize("staging_tokens", [1, 4, 128])
def test_batched_states_match_batched_replay_exactly(staging_tokens: int) -> None:
    torch, model = _tiny_model()
    from dls_project.run import capture

    recorder, result = _generate(torch, model, SEEDS, staging_tokens=staging_tokens, keep=True)
    rows = result["rows"]
    lengths = [len(row["generated_token_ids"]) for row in rows]
    assert len(set(lengths)) > 1, "test needs rows of different lengths"
    assert min(lengths) < result["batch_steps"]
    assert result["forward_calls"] == result["batch_steps"] + 1
    assert recorder.reconstruction_summary()["exact_all_layers_and_tokens"]
    for row, length in zip(rows, lengths):
        assert row["captured_length"] == len(PROMPT) + length
        if length < result["batch_steps"]:
            assert row["generated_token_ids"][-1] in EOS

    device = torch.device("cpu")
    state_logprobs = capture.chosen_logprobs_from_states_batch(
        torch, model, recorder.rows, len(PROMPT), result["padded_token_ids"], lengths, device
    )
    for row, values in zip(rows, state_logprobs):
        assert capture.logprob_comparison(row["generation_token_logprobs"], values)["exact"]

    features = [
        capture.summarize_buffer(
            torch, recorder.rows[index], row["captured_length"], _positions(row["captured_length"]), device
        )
        for index, row in enumerate(rows)
    ]
    digests = [
        capture.buffer_digests(torch, recorder.rows[index], row["captured_length"])
        for index, row in enumerate(rows)
    ]

    replay = capture.replay_batch_with_capture(
        torch, model, recorder, PROMPT, result["padded_token_ids"], lengths
    )
    assert replay["block_hook_comparison"]["exact_all_layers_and_tokens"]
    for index, row in enumerate(rows):
        length = row["captured_length"]
        assert capture.buffer_digests(torch, recorder.rows[index], length) == digests[index]
        assert np.array_equal(
            capture.summarize_buffer(torch, recorder.rows[index], length, _positions(length), device),
            features[index],
        )
        assert capture.logprob_comparison(
            row["generation_token_logprobs"], replay["replay_token_logprobs"][index]
        )["exact"]
    recorder.remove()


def test_each_solution_keeps_its_own_seed() -> None:
    torch, model = _tiny_model()
    _, first = _generate(torch, model, SEEDS)
    _, again = _generate(torch, model, SEEDS)
    _, changed = _generate(torch, model, (SEEDS[0], 7, 8, 9))

    assert [row["generated_token_ids"] for row in again["rows"]] == [
        row["generated_token_ids"] for row in first["rows"]
    ]
    # Row 0 has the same seed, and rows do not interact, so its tokens repeat
    # even though the other rows' seeds changed.
    assert changed["rows"][0]["generated_token_ids"] == first["rows"][0]["generated_token_ids"]
    assert changed["rows"][1]["generated_token_ids"] != first["rows"][1]["generated_token_ids"]


def test_generation_without_hooks_produces_the_same_tokens() -> None:
    torch, model = _tiny_model()
    _, captured = _generate(torch, model, SEEDS)
    _, plain = _generate(torch, model, SEEDS, record=False)

    assert plain["forward_calls"] is None
    for with_hooks, without in zip(captured["rows"], plain["rows"]):
        assert without["generated_token_ids"] == with_hooks["generated_token_ids"]
        assert without["generation_token_logprobs"] == with_hooks["generation_token_logprobs"]


def test_sampler_log_probabilities_use_raw_logits() -> None:
    torch, model = _tiny_model()
    _, result = _generate(torch, model, SEEDS, record=False)
    row = result["rows"][0]
    tokens = list(PROMPT) + list(row["generated_token_ids"])
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([tokens])).logits[0].float()
    expected = torch.log_softmax(logits, dim=-1)
    for offset, token in enumerate(row["generated_token_ids"]):
        value = float(expected[len(PROMPT) - 1 + offset, token])
        assert abs(value - row["generation_token_logprobs"][offset]) < 1e-4


class _CharacterTokenizer:
    """A stand-in tokenizer: token ``i`` is the character ``chr(0x4E00 + i)``.

    Generated tokens decode and re-encode exactly, which is all the position
    code needs. Prompt text maps to arbitrary in-vocabulary IDs.
    """

    def __init__(self, vocab_size: int, eos_ids: set[int]) -> None:
        self.vocab_size = vocab_size
        self.eos = set(eos_ids)
        self.eos_token_id = min(eos_ids)
        self.all_special_ids = sorted(self.eos)
        self.added_tokens_decoder = {}

    def convert_ids_to_tokens(self, token_id):
        from dls_project.run.token_positions import _byte_level_decoder

        encoder = {value: character for character, value in _byte_level_decoder().items()}
        return "".join(encoder[value] for value in chr(0x4E00 + int(token_id)).encode("utf-8"))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "user: " + messages[0]["content"][:40] + "\nassistant: "

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = []
        for character in text:
            value = ord(character) - 0x4E00
            ids.append(value if 0 <= value < self.vocab_size else ord(character) % self.vocab_size)
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(
            chr(0x4E00 + int(value))
            for value in ids
            if not (skip_special_tokens and int(value) in self.eos)
        )


def test_batched_capture_run_writes_records_that_replay_exactly(tmp_path, monkeypatch) -> None:
    """Run the whole batched capture command, its replay check, and the
    no-capture timing baseline on two pilot problems with the tiny model."""

    torch, model = _tiny_model()
    # A smaller stop set than the other tests, so no solution stops at its
    # first token. An empty output is a separate edge case.
    eos = {11, 29, 41, 53}
    model.generation_config.eos_token_id = sorted(eos)
    from pathlib import Path

    from dls_project.io import read_jsonl
    from dls_project.run import capture_run
    from dls_project.run.preflight import prepare_smoke_manifest
    from dls_project.run.records import CaptureCheckRecord, CaptureRecord, RawGenerationRecord

    root = Path(__file__).resolve().parents[1]
    frozen = root / "artifacts/pilot/frozen"
    manifest = prepare_smoke_manifest(
        root / "configs/pilot/stage2-4b-thinking.yaml", frozen / "problem-list.jsonl", frozen / "manifest.json"
    )
    kept = [manifest["problems"][0]["problem_id"], manifest["problems"][-1]["problem_id"]]
    manifest["problems"] = [row for row in manifest["problems"] if row["problem_id"] in kept]
    manifest["solutions"] = [row for row in manifest["solutions"] if row["problem_id"] in kept]
    manifest["generation"] = {**manifest["generation"], **GENERATION}
    manifest["model"] = {**manifest["model"], "expected_num_hidden_layers": 3, "expected_hidden_size": 32}
    manifest["capture"] = {
        **manifest["capture"],
        "batch_solutions": 4,
        "check_reconstruction": True,
        "record_state_digests": True,
        "verify_with_replay": True,
    }
    tokenizer = _CharacterTokenizer(97, eos)
    monkeypatch.setattr(capture_run, "validate_generation_gate", lambda *args: manifest)
    monkeypatch.setattr(capture_run, "_load_model", lambda _: (torch, tokenizer, model))
    monkeypatch.setattr(capture_run, "_environment", lambda _: {"device": "cpu"})

    args = (None, frozen / "problem-list.jsonl", None, None)
    run_dir = tmp_path / "model-run"
    status = capture_run.capture_stage1_run(*args, run_dir)
    assert status["completed_problems"] == 2 and status["remaining_problems"] == 0
    capture_run.check_stage1_capture(*args, run_dir)
    timing_dir = tmp_path / "timing"
    capture_run.generate_batches_without_capture(*args, timing_dir)

    stems = sorted(path.stem for path in (run_dir / "raw").glob("*.jsonl"))
    assert len(stems) == 2
    lengths = set()
    for stem in stems:
        raws = [RawGenerationRecord.from_dict(row) for row in read_jsonl(run_dir / "raw" / f"{stem}.jsonl")]
        captures = [CaptureRecord.from_dict(row) for row in read_jsonl(run_dir / "capture" / f"{stem}.jsonl")]
        checks = [
            CaptureCheckRecord.from_dict(row)
            for row in read_jsonl(run_dir / "capture-checks" / f"{stem}.jsonl")
        ]
        plain = [RawGenerationRecord.from_dict(row) for row in read_jsonl(timing_dir / "raw" / f"{stem}.jsonl")]
        assert [raw.seed for raw in raws] == [
            row["seed"] for row in manifest["solutions"] if row["problem_id"] == raws[0].problem_id
        ]
        for raw, capture, check, baseline in zip(raws, captures, checks, plain, strict=True):
            lengths.add(len(raw.generated_token_ids))
            assert capture.batch["batch_size"] == 4
            assert capture.state_logprob_comparison["exact"]
            assert capture.reconstruction_check["exact_all_layers_and_tokens"]
            assert check.replay_logprob_comparison["exact"]
            assert check.block_hook_comparison["exact_all_layers_and_tokens"]
            assert all(check.state_digests_match.values())
            assert check.features_equal
            assert baseline.generated_token_ids == raw.generated_token_ids
    assert len(lengths) > 1, "test needs rows of different lengths"


def test_disk_backed_batch_buffer_matches_replay(tmp_path) -> None:
    """The on-disk float16 buffer, which long batched runs need."""

    torch, model = _tiny_model()
    model = model.half()
    from dls_project.run import capture

    recorder = capture.StateRecorder(
        torch,
        model,
        len(PROMPT) + GENERATION["max_new_tokens"],
        staging_tokens=4,
        storage_path=tmp_path / "states.npy",
        batch_size=len(SEEDS),
    )
    result = capture.generate_batch_with_capture(torch, model, recorder, PROMPT, GENERATION, SEEDS, EOS)
    lengths = [len(row["generated_token_ids"]) for row in result["rows"]]
    device = torch.device("cpu")
    state_logprobs = capture.chosen_logprobs_from_states_batch(
        torch, model, recorder.rows, len(PROMPT), result["padded_token_ids"], lengths, device
    )
    digests = [
        capture.buffer_digests(torch, recorder.rows[index], row["captured_length"])
        for index, row in enumerate(result["rows"])
    ]
    replay = capture.replay_batch_with_capture(
        torch, model, recorder, PROMPT, result["padded_token_ids"], lengths
    )
    recorder.remove()
    assert replay["block_hook_comparison"]["exact_all_layers_and_tokens"]
    for index, row in enumerate(result["rows"]):
        assert capture.logprob_comparison(row["generation_token_logprobs"], state_logprobs[index])["exact"]
        assert capture.buffer_digests(torch, recorder.rows[index], row["captured_length"]) == digests[index]


def _manifest(name: str) -> dict:
    from pathlib import Path

    from dls_project.run.preflight import prepare_smoke_manifest

    root = Path(__file__).resolve().parents[1]
    frozen = root / "artifacts/pilot/frozen"
    return prepare_smoke_manifest(
        root / "configs" / "pilot" / name, frozen / "problem-list.jsonl", frozen / "manifest.json"
    )


def test_batched_smoke_uses_stage2_seeds_and_a_full_batch() -> None:
    smoke = _manifest("stage1-capture-4b-thinking-batched.yaml")
    stage2 = _manifest("stage2-4b-thinking.yaml")
    seeds = {(row["problem_id"], row["sample_index"]): row["seed"] for row in stage2["solutions"]}

    assert smoke["capture"]["batch_solutions"] == smoke["generation"]["samples_per_problem"] == 4
    assert smoke["capture"]["state_buffer"] == "disk"
    assert smoke["generation"]["max_new_tokens"] == stage2["generation"]["max_new_tokens"]
    assert len(smoke["solutions"]) == 16
    for row in smoke["solutions"]:
        assert seeds[(row["problem_id"], row["sample_index"])] == row["seed"]


def test_batch_size_must_divide_the_samples() -> None:
    from dls_project.run.capture_run import _capture_settings

    manifest = _manifest("stage1-capture-4b-thinking-batched.yaml")
    assert _capture_settings(manifest)["batch_solutions"] == 4
    manifest["capture"]["batch_solutions"] = 3
    with pytest.raises(ValueError, match="divisor"):
        _capture_settings(manifest)
