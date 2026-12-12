"""The vLLM generation command and the separate state pass, on the CPU.

vLLM itself needs a GPU, so a stand-in engine generates with the tiny Qwen3
from ``test_batched_capture``. The state pass then runs for real, and its
features are compared with the states captured during that generation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import test_batched_capture as tiny
from dls_project.io import read_jsonl
from dls_project.run.capture_run import _positions_from_dict


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "artifacts/pilot/frozen"
STOPS = {11, 29, 41, 53}


def _manifest():
    from dls_project.run.preflight import prepare_smoke_manifest

    manifest = prepare_smoke_manifest(
        ROOT / "configs/pilot/stage2-1.7b-thinking.yaml", FROZEN / "problem-list.jsonl", FROZEN / "manifest.json"
    )
    kept = [row["problem_id"] for row in manifest["problems"][:2] + manifest["problems"][-1:]]
    manifest["problems"] = [row for row in manifest["problems"] if row["problem_id"] in kept]
    manifest["solutions"] = [row for row in manifest["solutions"] if row["problem_id"] in kept]
    manifest["generation"] = {**manifest["generation"], **tiny.GENERATION}
    manifest["model"] = {**manifest["model"], "expected_num_hidden_layers": 3, "expected_hidden_size": 32}
    manifest["capture"] = {
        **manifest["capture"],
        "method": "separate_pass",
        "generator": "vllm",
        "vllm": {"first_chunk_problems": 1, "max_in_flight": 4},
    }
    return manifest


class _TinyEngine:
    """A stand-in for vLLM's step-by-step engine, generating with the tiny model.

    Each request returns its tokens in two deltas over two steps, so the
    test exercises accumulation and time attribution. It keeps each
    solution's captured states for comparison with the separate pass.
    """

    def __init__(self, torch, model):
        from dls_project.run import capture

        self.torch, self.model, self.capture = torch, model, capture
        self.captured = {}
        self.queue = []
        self.partial = {}
        self.added = []
        self.aborted = []

    def add_request(self, request_id, prompt, params):
        self.added.append(request_id)
        self.queue.append((request_id, tuple(prompt["prompt_token_ids"]), params["seed"]))

    def abort_request(self, request_ids):
        self.aborted.extend(request_ids)
        self.queue = [item for item in self.queue if item[0] not in request_ids]
        for request_id in request_ids:
            self.partial.pop(request_id, None)

    def _generate(self, prompt, seed):
        recorder = self.capture.StateRecorder(
            self.torch, self.model, len(prompt) + tiny.GENERATION["max_new_tokens"], batch_size=1
        )
        result = self.capture.generate_batch_with_capture(
            self.torch, self.model, recorder, prompt, tiny.GENERATION, [seed], STOPS
        )
        recorder.remove()
        row = result["rows"][0]
        tokens = row["generated_token_ids"]
        self.captured[(seed, tokens)] = recorder.buffer[:, :, : row["captured_length"]].clone()
        return list(tokens), list(row["generation_token_logprobs"])

    def _delta(self, request_id, tokens, logprobs, finished):
        entries = [{token: SimpleNamespace(logprob=value)} for token, value in zip(tokens, logprobs)]
        reason = None
        if finished:
            reason = "stop" if self.partial_done_tokens[request_id][-1] in STOPS else "length"
        return SimpleNamespace(
            request_id=request_id,
            finished=finished,
            outputs=[SimpleNamespace(token_ids=tokens, logprobs=entries, finish_reason=reason)],
        )

    def step(self):
        outputs = []
        if not hasattr(self, "partial_done_tokens"):
            self.partial_done_tokens = {}
        for request_id, (tokens, logprobs) in list(self.partial.items()):
            del self.partial[request_id]
            outputs.append(self._delta(request_id, tokens, logprobs, True))
        if self.queue:
            request_id, prompt, seed = self.queue.pop(0)
            tokens, logprobs = self._generate(prompt, seed)
            self.partial_done_tokens[request_id] = tokens
            half = max(1, len(tokens) // 2)
            if half < len(tokens):
                outputs.append(self._delta(request_id, tokens[:half], logprobs[:half], False))
                self.partial[request_id] = (tokens[half:], logprobs[half:])
            else:
                outputs.append(self._delta(request_id, tokens, logprobs, True))
        return outputs


@pytest.fixture
def setup(monkeypatch):
    torch, model = tiny._tiny_model()
    model.generation_config.eos_token_id = sorted(STOPS)
    from dls_project.run import vllm_run

    manifest = _manifest()
    tokenizer = tiny._CharacterTokenizer(97, STOPS)
    monkeypatch.setattr(vllm_run, "validate_generation_gate", lambda *args: manifest)
    monkeypatch.setattr(vllm_run, "_load_tokenizer_and_stops", lambda _: (tokenizer, set(STOPS)))
    return torch, model, tokenizer, manifest, vllm_run


def test_vllm_generation_then_state_pass(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    engine = _TinyEngine(torch, model)
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    status = vllm_run.vllm_generate_run(
        *args,
        engine_factory=lambda *a: engine,
        sampling_factory=lambda generation, seed, stops: {"seed": seed},
        environment={"device": "cpu"},
    )
    assert status["completed_problems"] == 3 and status["remaining_problems"] == 0
    summaries = sorted((tmp_path / "generation-summaries").glob("*.json"))
    assert [path.name for path in summaries] == ["group-0-of-1.json"]

    from dls_project.run.records import CaptureRecord, RawGenerationRecord

    for path in sorted((tmp_path / "raw").glob("*.jsonl")):
        raws = [RawGenerationRecord.from_dict(row) for row in read_jsonl(path)]
        assert [raw.seed for raw in raws] == [
            row["seed"] for row in manifest["solutions"] if row["problem_id"] == raws[0].problem_id
        ]

    result = vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    assert len(result["written_shards"]) == 3
    from dls_project.run import capture

    for path in sorted((tmp_path / "raw").glob("*.jsonl")):
        raws = [RawGenerationRecord.from_dict(row) for row in read_jsonl(path)]
        records = [CaptureRecord.from_dict(row) for row in read_jsonl(tmp_path / "capture" / path.name)]
        features = np.load(tmp_path / "features" / f"{path.stem}.npz")
        for index, (raw, record) in enumerate(zip(raws, records, strict=True)):
            assert record.forward_calls == 1 and record.state_pass_seconds >= 0
            assert record.state_logprob_comparison["max_absolute_error"] < 1e-4
            states = engine.captured[(raw.seed, raw.generated_token_ids)]
            expected = capture.summarize_buffer(
                torch, states, record.captured_length, _positions_from_dict(record.token_positions), torch.device("cpu")
            )
            np.testing.assert_allclose(features[f"solution_{index:04d}"], expected, rtol=1e-4, atol=1e-5)

    again = vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    assert again["written_shards"] == []


def test_generation_resumes_after_a_time_budget(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    engine = _TinyEngine(torch, model)
    kwargs = dict(
        engine_factory=lambda *a: engine,
        sampling_factory=lambda generation, seed, stops: {"seed": seed},
        environment={"device": "cpu"},
    )
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    first = vllm_run.vllm_generate_run(*args, time_budget_seconds=0.0, **kwargs)
    assert first["stopped_for_time_budget"] and first["completed_problems"] == 0
    second = vllm_run.vllm_generate_run(*args, skip_shards=frozenset({"part-0000"}), **kwargs)
    assert second["remaining_problems"] == 0
    assert "part-0000" not in second["written_shards"]


def test_capture_command_refuses_a_separate_pass_config(setup) -> None:
    _, _, _, manifest, _ = setup
    from dls_project.run import capture_run

    with pytest.raises(ValueError, match="separate pass"):
        original = capture_run.validate_generation_gate
        capture_run.validate_generation_gate = lambda *args: manifest
        try:
            capture_run.capture_stage1_run(None, FROZEN / "problem-list.jsonl", None, None, Path("unused"))
        finally:
            capture_run.validate_generation_gate = original


def test_state_pass_follow_mode_finishes_once_generation_is_done(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    engine = _TinyEngine(torch, model)
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    vllm_run.vllm_generate_run(
        *args,
        engine_factory=lambda *a: engine,
        sampling_factory=lambda generation, seed, stops: {"seed": seed},
        environment={"device": "cpu"},
    )
    marker = tmp_path / "generation-done"
    marker.write_text("0")
    result = vllm_run.state_pass_run(
        *args, follow_until=marker, poll_seconds=0.01, model_loader=lambda _: (torch, tokenizer, model)
    )
    assert len(result["written_shards"]) == 3


@pytest.mark.parametrize("check_reconstruction", [False, True])
def test_in_forward_summaries_equal_full_buffer_summaries(check_reconstruction) -> None:
    """The state pass's in-forward summaries must equal summaries computed
    from the full recorded states of the same forward pass, bit for bit."""

    torch, model = tiny._tiny_model()
    from dls_project.run import capture
    from dls_project.run.vllm_run import (
        chosen_logprobs_from_final_states,
        chosen_logprobs_from_states_chunked,
    )

    sequence = list(tiny.PROMPT) + [20, 31, 42, 7, 64, 13, 88, 5, 19, 70]
    positions = tiny._positions(len(sequence))
    generated = sequence[len(tiny.PROMPT):]
    device = torch.device("cpu")

    full = capture.StateRecorder(torch, model, len(sequence), check_reconstruction=check_reconstruction)
    with torch.inference_mode():
        model(input_ids=torch.tensor([sequence]), use_cache=False, logits_to_keep=1)
    full.finish()
    expected = capture.summarize_buffer(torch, full.buffer, len(sequence), positions, device)
    expected_logprobs = chosen_logprobs_from_states_chunked(
        torch, model, full.buffer, len(tiny.PROMPT), generated, device, chunk_tokens=4
    )
    full.remove()

    summary = capture.SummaryRecorder(torch, model, check_reconstruction=check_reconstruction)
    summary.prepare(positions, len(sequence), len(tiny.PROMPT) - 1, len(sequence) - 1)
    with torch.inference_mode():
        model(input_ids=torch.tensor([sequence]), use_cache=False, logits_to_keep=1)
    actual = summary.result()
    actual_logprobs = chosen_logprobs_from_final_states(
        torch, model, summary.final_states, generated, device, chunk_tokens=4
    )
    if check_reconstruction:
        assert summary.reconstruction_summary()["exact_all_layers_and_tokens"]
    summary.remove()

    assert np.array_equal(actual, expected)
    assert actual_logprobs == expected_logprobs


def test_state_pass_with_digests_uses_full_states(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    manifest["capture"]["record_state_digests"] = True
    engine = _TinyEngine(torch, model)
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    vllm_run.vllm_generate_run(
        *args,
        engine_factory=lambda *a: engine,
        sampling_factory=lambda generation, seed, stops: {"seed": seed},
        environment={"device": "cpu"},
    )
    vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    from dls_project.run.records import CaptureRecord

    records = [CaptureRecord.from_dict(row) for path in sorted((tmp_path / "capture").glob("*.jsonl")) for row in read_jsonl(path)]
    assert records and all(record.state_digests for record in records)
    assert all(record.state_logprob_comparison["max_absolute_error"] < 1e-4 for record in records)


def _generate_kwargs(engine):
    return dict(
        engine_factory=lambda *a: engine,
        sampling_factory=lambda generation, seed, stops: {"seed": seed},
        environment={"device": "cpu"},
    )


def test_first_chunk_then_two_groups_cover_every_problem_once(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    manifest["capture"]["vllm"] = {"first_chunk_problems": 1}
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    from dls_project.records import ProblemRecord

    problems = {
        row["problem_id"]: ProblemRecord.from_dict(row) for row in read_jsonl(FROZEN / "problem-list.jsonl")
    }
    order = vllm_run._work_order(manifest, problems)

    first = _TinyEngine(torch, model)
    status = vllm_run.vllm_generate_run(*args, first_chunk_only=True, **_generate_kwargs(first))
    shortest = f"part-{vllm_run._first_chunk(order, manifest, problems, 1)[0]:04d}"
    assert status["written_shards"] == [shortest]
    progress = __import__("json").loads((tmp_path / "generation-progress" / "first-chunk.json").read_text())
    assert progress["shards"] == [shortest] and progress["generated_tokens"] > 0

    engines = [_TinyEngine(torch, model), _TinyEngine(torch, model)]
    written = []
    for member, engine in enumerate(engines):
        result = vllm_run.vllm_generate_run(*args, group=(member, 2), **_generate_kwargs(engine))
        written += result["written_shards"]
    assert sorted(written + [shortest]) == sorted(f"part-{i:04d}" for i in range(3))
    assert len(set(written)) == len(written)
    # Outside the first chunk, the longest expected problem starts first.
    chunk = vllm_run._first_chunk(order, manifest, problems, 1)
    longest_rest = [index for index in order if index not in chunk][0]
    first_added = engines[0].added[0]
    assert any(first_added == row["solution_id"] for row in manifest["solutions"]
               if row["problem_id"] == manifest["problems"][longest_rest]["problem_id"])

    import json

    summaries = [json.loads(path.read_text()) for path in (tmp_path / "generation-summaries").glob("group-*.json")]
    raws = [row for path in sorted((tmp_path / "raw").glob("*.jsonl")) for row in read_jsonl(path)]
    engine_seconds = sum(summary["engine_seconds"] for summary in summaries) + json.loads(
        (tmp_path / "generation-summaries" / "first-chunk.json").read_text()
    )["engine_seconds"]
    assert abs(sum(raw["generation_seconds"] for raw in raws) - engine_seconds) < 1e-6

    passes = [
        vllm_run.state_pass_run(*args, group=(member, 2), model_loader=lambda _: (torch, tokenizer, model))
        for member in range(2)
    ]
    read = [name for result in passes for name in result["written_shards"]]
    assert sorted(read) == sorted(f"part-{i:04d}" for i in range(3))


def test_generation_past_the_grace_period_aborts_unfinished_solutions(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    manifest["capture"]["vllm"] = {"max_in_flight": 4, "finish_grace_seconds": 0}
    engine = _TinyEngine(torch, model)
    original_step = engine.step
    calls = {"count": 0}

    def slow_step():
        calls["count"] += 1
        __import__("time").sleep(0.6)
        return original_step()

    engine.step = slow_step
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    status = vllm_run.vllm_generate_run(*args, time_budget_seconds=1.0, **_generate_kwargs(engine))
    assert status["stopped_for_time_budget"]
    assert engine.aborted, "unfinished requests are aborted after the grace period"


def test_first_chunk_pairs_a_short_puzzle_with_the_hardest_math_problem(setup) -> None:
    _, _, _, manifest, vllm_run = setup
    from dls_project.records import ProblemRecord

    problems = {
        row["problem_id"]: ProblemRecord.from_dict(row) for row in read_jsonl(FROZEN / "problem-list.jsonl")
    }
    order = vllm_run._work_order(manifest, problems)
    picks = vllm_run._first_chunk(order, manifest, problems, 2)
    chosen = [problems[manifest["problems"][index]["problem_id"]] for index in picks]
    assert [problem.domain for problem in chosen] == ["zebra", "math"]
    math_levels = [
        problems[row["problem_id"]].difficulty for row in manifest["problems"] if row["domain"] == "math"
    ]
    assert chosen[1].difficulty == max(math_levels)


def test_balanced_share_splits_by_tokens_longest_first(tmp_path) -> None:
    from types import SimpleNamespace

    from dls_project.run.vllm_run import _balanced_share

    sizes = {"part-0000": 10, "part-0001": 100, "part-0002": 40, "part-0003": 60, "part-0004": 5}
    loaded = {
        tmp_path / f"{name}.jsonl": [SimpleNamespace(prompt_token_ids=(0,) * size, generated_token_ids=())]
        for name, size in sizes.items()
    }
    first = _balanced_share(loaded, (0, 2))
    second = _balanced_share(loaded, (1, 2))
    assert sorted(p.stem for p in first + second) == sorted(sizes)
    assert [p.stem for p in first][0] == "part-0001"  # the longest shard goes first
    assert abs(sum(sizes[p.stem] for p in first) - sum(sizes[p.stem] for p in second)) <= 20


class _StopTokenEngine(_TinyEngine):
    """Returns one solution with only an end token, and one whose end token
    is reported as the stop reason but left out of the returned tokens."""

    def step(self):
        outputs = []
        while self.queue:
            request_id, prompt, seed = self.queue.pop(0)
            if len(self.added) and request_id == self.added[0]:
                tokens, logprobs, reason, stop = [11], [-0.5], "stop", 11
            elif len(self.added) > 1 and request_id == self.added[1]:
                tokens, logprobs = self._generate(prompt, seed)
                if tokens[-1] in STOPS:
                    tokens, logprobs = tokens[:-1], logprobs[:-1]
                tokens = tokens or [20]
                logprobs = logprobs or [-1.0]
                reason, stop = "stop", 29
            else:
                tokens, logprobs = self._generate(prompt, seed)
                reason = "stop" if tokens[-1] in STOPS else "length"
                stop = tokens[-1] if reason == "stop" else None
            entries = [{token: SimpleNamespace(logprob=value)} for token, value in zip(tokens, logprobs)]
            outputs.append(
                SimpleNamespace(
                    request_id=request_id,
                    finished=True,
                    outputs=[SimpleNamespace(token_ids=tokens, logprobs=entries, finish_reason=reason, stop_reason=stop)],
                )
            )
        return outputs


def test_end_token_only_and_unreturned_stop_tokens_do_not_stop_a_run(setup, tmp_path) -> None:
    torch, model, tokenizer, manifest, vllm_run = setup
    engine = _StopTokenEngine(torch, model)
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    status = vllm_run.vllm_generate_run(*args, **_generate_kwargs(engine))
    assert status["remaining_problems"] == 0
    raws = {row["solution_id"]: row for path in sorted((tmp_path / "raw").glob("*.jsonl")) for row in read_jsonl(path)}
    only_end = raws[engine.added[0]]
    assert only_end["generated_token_ids"] == [11] and only_end["finish_reason"] == "eos_token"
    assert only_end["generated_text"] == ""
    unreturned = raws[engine.added[1]]
    assert unreturned["finish_reason"] == "eos_token"
    assert unreturned["generated_token_ids"][-1] not in STOPS
    import json

    summary = json.loads((tmp_path / "generation-summaries" / "group-0-of-1.json").read_text())
    assert summary["stop_token_not_returned"] == 1

    vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    from dls_project.run.records import CaptureRecord

    records = {
        row["solution_id"]: CaptureRecord.from_dict(row)
        for path in sorted((tmp_path / "capture").glob("*.jsonl"))
        for row in read_jsonl(path)
    }
    assert records[engine.added[0]].token_positions["status"] == "fallback_prompt_only"
    assert len(records) == len(raws)


def _local_driver():
    import importlib.util

    path = ROOT / "scripts/kaggle_driver.py"
    if not path.exists():
        pytest.skip("the Kaggle driver runs only locally and is not in the bundle")
    spec = importlib.util.spec_from_file_location("kaggle_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_driver_resume_plan_checks_shards_and_gates_the_first_chunk(setup, tmp_path, monkeypatch) -> None:
    """Uses real records from the CPU pipeline: completed shards must verify,
    raw-only shards are carried, and an unchecked first chunk is never skipped."""

    import json
    import zipfile

    torch, model, tokenizer, manifest, vllm_run = setup
    manifest["capture"]["vllm"] = {"first_chunk_problems": 1}
    driver = _local_driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    model_run = tmp_path / "artifacts/stage2/run-a/model-run"
    args = (None, FROZEN / "problem-list.jsonl", None, None, model_run)
    engine = _TinyEngine(torch, model)
    vllm_run.vllm_generate_run(*args, first_chunk_only=True, **_generate_kwargs(engine))
    vllm_run.vllm_generate_run(*args, **_generate_kwargs(engine))
    first = json.loads((model_run / "generation-progress" / "first-chunk-shards.json").read_text())["shards"]
    vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    stems = sorted(path.stem for path in (model_run / "raw").glob("*.jsonl"))
    assert driver._complete_shards(model_run) == stems

    # Without a passing marker, the first chunk is carried and not skipped.
    skip, carry, passed = driver._resume_plan(model_run)
    assert not passed and not set(first) & set(skip)
    assert sorted(path.stem for path in carry) == sorted(first)

    # With a passing marker, complete shards are skipped and nothing is carried.
    (model_run / "first-chunk-check.json").write_text(json.dumps({"passed": True}))
    skip, carry, passed = driver._resume_plan(model_run)
    assert passed and skip == stems and carry == []

    # A corrupted feature archive or a missing capture file is not complete,
    # so its raw shard is carried instead of skipped.
    victim, missing = stems[0], stems[1]
    (model_run / "features" / f"{victim}.npz").write_bytes(b"corrupted")
    (model_run / "capture" / f"{missing}.jsonl").unlink()
    skip, carry, _ = driver._resume_plan(model_run)
    assert victim not in skip and missing not in skip
    archive, digest = driver._build_carryover([{"run_id": "run-a"}])
    with zipfile.ZipFile(archive) as opened:
        assert sorted(opened.namelist()) == sorted(
            f"run-a/model-run/raw/{stem}.jsonl" for stem in (victim, missing)
        )

    # A recorded failure stops the driver.
    (model_run / "first-chunk-check.json").write_text(json.dumps({"passed": False, "reason": "test"}))
    with pytest.raises(RuntimeError, match="first-chunk check failed"):
        driver._resume_plan(model_run)


def test_linear_memory_attention_repeats_heads_only_on_cuda() -> None:
    """The state pass must not use the enable_gqa path on a GPU, which a T4
    serves only with the quadratic math kernel; off the GPU nothing changes."""

    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    import transformers.integrations.sdpa_attention as sdpa

    from dls_project.run.vllm_run import linear_memory_attention

    key = torch.zeros(1, 2, 4, 8)
    assert sdpa.use_gqa_in_sdpa(None, key, key) is True
    with linear_memory_attention(torch, torch.device("cpu")):
        assert sdpa.use_gqa_in_sdpa(None, key, key) is True
    original = sdpa.use_gqa_in_sdpa
    with linear_memory_attention(torch, SimpleNamespace(type="cuda")):
        assert sdpa.use_gqa_in_sdpa(None, key, key) is False
        from torch.backends.cuda import math_sdp_enabled, mem_efficient_sdp_enabled

        assert mem_efficient_sdp_enabled() and not math_sdp_enabled()
    assert sdpa.use_gqa_in_sdpa is original
    assert sdpa.use_gqa_in_sdpa(None, key, key) is True


class _PausingEngine(_TinyEngine):
    """Requests a session pause as soon as the first raw shard is written."""

    def __init__(self, torch, model, run_dir, pause):
        super().__init__(torch, model)
        self.run_dir, self.pause = run_dir, pause

    def step(self):
        if list((self.run_dir / "raw").glob("*.jsonl")):
            self.pause.write_text("test pause\n")
        return super().step()


def test_a_pause_finishes_work_in_progress_and_starts_nothing_new(setup, tmp_path) -> None:
    """A Drive failure mid-session pauses generation and the state pass at
    whole-shard boundaries; the next session finishes without regenerating."""

    torch, model, tokenizer, manifest, vllm_run = setup
    run_dir = tmp_path / "run"
    pause = tmp_path / "PAUSE-NEW-WORK"
    args = (None, FROZEN / "problem-list.jsonl", None, None, run_dir)
    engine = _PausingEngine(torch, model, run_dir, pause)
    first = vllm_run.vllm_generate_run(*args, pause_file=pause, **_generate_kwargs(engine))
    assert first["stopped_for_pause"]
    written = sorted(path.stem for path in (run_dir / "raw").glob("*.jsonl"))
    assert 1 <= len(written) < 3, "work in progress finished, later problems did not start"
    started = {row["problem_id"] for row in manifest["solutions"] if row["solution_id"] in engine.added}
    assert len(started) == len(written), "no problem was started and left unwritten"
    for path in (run_dir / "raw").glob("*.jsonl"):
        rows = list(read_jsonl(path))
        assert len(rows) == sum(
            1 for row in manifest["solutions"] if row["problem_id"] == rows[0]["problem_id"]
        ), "every written shard is whole"

    # While paused, the state pass reads nothing.
    paused = vllm_run.state_pass_run(*args, pause_file=pause, model_loader=lambda _: (torch, tokenizer, model))
    assert paused["written_shards"] == [] and not (run_dir / "capture").exists()

    # The next session: no pause; it generates only the missing problems and reads every shard.
    pause.unlink()
    before = {path.name: path.read_bytes() for path in (run_dir / "raw").glob("*.jsonl")}
    second = vllm_run.vllm_generate_run(
        *args, skip_shards=frozenset(p.removesuffix(".jsonl") for p in before), **_generate_kwargs(_TinyEngine(torch, model))
    )
    assert not set(second["written_shards"]) & {name.removesuffix(".jsonl") for name in before}
    assert all((run_dir / "raw" / name).read_bytes() == data for name, data in before.items())
    done = vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    assert len(done["written_shards"]) == 3


def test_driver_resumes_a_paused_session_without_regenerating(setup, tmp_path, monkeypatch) -> None:
    """After a pause: a shard whose archive was verified on Drive and deleted,
    a shard whose archive stayed local, and a raw-only shard. The first two are
    skipped; only the raw-only shard is carried for its state pass."""

    import hashlib
    import json

    torch, model, tokenizer, manifest, vllm_run = setup
    driver = _local_driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    model_run = tmp_path / "artifacts/main/run-a/model-run"
    args = (None, FROZEN / "problem-list.jsonl", None, None, model_run)
    vllm_run.vllm_generate_run(*args, **_generate_kwargs(_TinyEngine(torch, model)))
    vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    (model_run / "first-chunk-check.json").write_text(json.dumps({"passed": True}))
    verified, local, raw_only = sorted(path.stem for path in (model_run / "raw").glob("*.jsonl"))

    archive = model_run / "features" / f"{verified}.npz"
    receipt = model_run / "transfer-receipts" / "features" / f"{verified}.npz.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}))
    archive.unlink()
    for folder, suffix in [("features", ".npz"), ("features", ".jsonl"), ("capture", ".jsonl")]:
        (model_run / folder / f"{raw_only}{suffix}").unlink()

    skip, carry, passed = driver._resume_plan(model_run)
    assert passed and skip == [verified, local]
    assert [path.stem for path in carry] == [raw_only]
    # The state pass agrees: only the raw-only shard is read again.
    again = vllm_run.state_pass_run(*args, model_loader=lambda _: (torch, tokenizer, model))
    assert again["written_shards"] == [raw_only]

    # A receipt with the wrong hash does not stand in for the archive.
    receipt.write_text(json.dumps({"sha256": "0" * 64}))
    skip, _, _ = driver._resume_plan(model_run)
    assert verified not in skip


def test_generation_drops_unfinished_solutions_at_the_hard_stop_inside_the_grace_period(setup, tmp_path) -> None:
    """Thinking responses can outlive the generation budget, and a 30-minute
    grace can run past the session's deadline stop, which terminates the
    engines. A hard stop ends generation first, and the process returns
    normally with the shards it finished."""

    torch, model, tokenizer, manifest, vllm_run = setup
    manifest["capture"]["vllm"] = {"max_in_flight": 4, "finish_grace_seconds": 1800}
    engine = _TinyEngine(torch, model)
    original_step = engine.step

    def slow_step():
        __import__("time").sleep(0.6)
        return original_step()

    engine.step = slow_step
    args = (None, FROZEN / "problem-list.jsonl", None, None, tmp_path)
    status = vllm_run.vllm_generate_run(
        *args, time_budget_seconds=0.5, abort_after_seconds=1.0, **_generate_kwargs(engine)
    )
    assert status["stopped_for_time_budget"]
    assert engine.aborted, "unfinished requests are dropped at the hard stop, not after the grace"
    import json

    summary = json.loads((tmp_path / "generation-summaries" / "group-0-of-1.json").read_text())
    assert summary["stopped_for_time_budget"]


def _second_run(manifest):
    """The same problems as a second run, with its own ID, solution IDs, and seeds."""

    import copy

    other = copy.deepcopy(manifest)
    old, new = manifest["run_id"], "stream-second-run-v1"
    other["run_id"] = new
    other["generation"]["seed_base"] = manifest["generation"]["seed_base"] + 1000
    for row in other["solutions"]:
        row["solution_id"] = row["solution_id"].replace(old, new)
        row["seed"] = row["seed"] + 1000
    return other


def _stream_setup(setup, monkeypatch, tmp_path):
    torch, model, tokenizer, manifest, vllm_run = setup
    manifests = {"first.yaml": manifest, "second.yaml": _second_run(manifest)}
    monkeypatch.setattr(vllm_run, "validate_generation_gate", lambda config, *rest: manifests[config])
    jobs = [
        vllm_run.StreamJob(name, FROZEN / "problem-list.jsonl", None, None, tmp_path / name.split(".")[0])
        for name in manifests
    ]
    return torch, model, tokenizer, manifests, vllm_run, jobs


def test_a_stream_writes_each_run_as_separate_runs_would(setup, monkeypatch, tmp_path) -> None:
    """Blocks streamed through one engine: each run's shards land in its own
    folder with its own seeds and solution IDs, the first run's problems are
    queued before the second's, and the records match those of the runs
    generated one at a time."""

    torch, model, tokenizer, manifests, vllm_run, jobs = _stream_setup(setup, monkeypatch, tmp_path / "stream")
    engine = _TinyEngine(torch, model)
    result = vllm_run.vllm_generate_stream(jobs, **_generate_kwargs(engine))
    assert [run["run_id"] for run in result["runs"]] == ["stage2-qwen3-1.7b-thinking-v1", "stream-second-run-v1"]
    assert all(run["completed_problems"] == 3 and run["remaining_problems"] == 0 for run in result["runs"])
    first_ids = {row["solution_id"] for row in manifests["first.yaml"]["solutions"]}
    positions = [index for index, request in enumerate(engine.added) if request in first_ids]
    assert positions == list(range(len(first_ids))), "the first run is queued before the second"

    import json

    for job, manifest in zip(jobs, manifests.values()):
        seeds = {row["solution_id"]: row["seed"] for row in manifest["solutions"]}
        raws = [row for path in sorted((job.output_dir / "raw").glob("*.jsonl")) for row in read_jsonl(path)]
        assert {row["solution_id"] for row in raws} == set(seeds)
        assert all(row["run_id"] == manifest["run_id"] and row["seed"] == seeds[row["solution_id"]] for row in raws)
        summary = json.loads((job.output_dir / "generation-summaries" / "group-0-of-1.json").read_text())
        assert summary["run_id"] == manifest["run_id"] and summary["stream"]["runs"] == list(
            m["run_id"] for m in manifests.values())
    total = sum(json.loads((job.output_dir / "generation-summaries" / "group-0-of-1.json").read_text())
                ["generated_tokens"] for job in jobs)
    assert total == result["generated_tokens"]

    # The same runs generated one at a time give the same records.
    for job in jobs:
        alone = vllm_run.StreamJob(job.config_path, job.problem_path, None, None, tmp_path / "alone" / job.output_dir.name)
        vllm_run.vllm_generate_stream([alone], **_generate_kwargs(_TinyEngine(torch, model)))
        for path in sorted((job.output_dir / "raw").glob("*.jsonl")):
            streamed = [(r["solution_id"], r["generated_token_ids"]) for r in read_jsonl(path)]
            single = [(r["solution_id"], r["generated_token_ids"])
                      for r in read_jsonl(alone.output_dir / "raw" / path.name)]
            assert streamed == single

    # Nothing is generated twice: a second stream finds every shard done.
    again = _TinyEngine(torch, model)
    repeat = vllm_run.vllm_generate_stream(jobs, **_generate_kwargs(again))
    assert again.added == [] and repeat["generated_tokens"] == 0


def test_a_stream_splits_each_run_between_gpus_as_the_single_runs_do(setup, monkeypatch, tmp_path) -> None:
    torch, model, tokenizer, manifests, vllm_run, jobs = _stream_setup(setup, monkeypatch, tmp_path)
    shares = []
    for member in range(2):
        result = vllm_run.vllm_generate_stream(jobs, group=(member, 2), **_generate_kwargs(_TinyEngine(torch, model)))
        shares.append([set(run["written_shards"]) for run in result["runs"]])
    for number in range(2):
        assert not shares[0][number] & shares[1][number]
        assert len(shares[0][number] | shares[1][number]) == 3


def test_a_stream_refuses_runs_that_cannot_share_an_engine(setup, monkeypatch, tmp_path) -> None:
    torch, model, tokenizer, manifests, vllm_run, jobs = _stream_setup(setup, monkeypatch, tmp_path)
    manifests["second.yaml"]["generation"]["temperature"] = 1.0
    with pytest.raises(ValueError, match="cannot share an engine"):
        vllm_run.vllm_generate_stream(jobs, **_generate_kwargs(_TinyEngine(torch, model)))


def test_a_stream_stops_at_its_hard_stop_and_keeps_finished_shards(setup, monkeypatch, tmp_path) -> None:
    torch, model, tokenizer, manifests, vllm_run, jobs = _stream_setup(setup, monkeypatch, tmp_path)
    engine = _TinyEngine(torch, model)
    original_step = engine.step

    def slow_step():
        __import__("time").sleep(0.4)
        return original_step()

    engine.step = slow_step
    result = vllm_run.vllm_generate_stream(
        jobs, time_budget_seconds=0.5, abort_after_seconds=1.5, **_generate_kwargs(engine)
    )
    assert result["stopped_for_time_budget"] and engine.aborted
    for job, run in zip(jobs, result["runs"]):
        assert sorted(path.stem for path in (job.output_dir / "raw").glob("*.jsonl")) == sorted(run["written_shards"])
