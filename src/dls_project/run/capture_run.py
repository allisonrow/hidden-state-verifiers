"""Run generation with state capture, and check it against cached replay.

``capture_stage1_run`` replaces the separate generate and replay commands for
configs with a ``capture`` section. It writes, for each problem:

- ``raw/part-NNNN.jsonl``: the same raw generation records as the generate command;
- ``features/part-NNNN.npz`` and ``features/part-NNNN.jsonl``: summaries and
  their metadata, in the same format as the replay path; and
- ``capture/part-NNNN.jsonl``: capture diagnostics.

A config whose ``capture`` section sets ``batch_solutions`` generates that
many of a problem's solutions together, each from its own seeded generator.
Its checks replay and project states in the same batch shape. A raw record's
``generation_seconds`` is then its share of the batch time, so sums over
solutions still give total GPU time; the batch's own time is in the capture
record's ``batch`` field.

The raw shard is written last, so a problem counts as complete only when all
four files exist. An interrupted problem is generated again from its seed.

``check_stage1_capture`` replays the saved tokens one at a time and requires
the recorded states, summaries, and log probabilities to match.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.prompts import render_prompt
from dls_project.records import ProblemRecord
from dls_project.run.capture import (
    SIGNAL_NAMES,
    SUMMARY_NAMES,
    StateRecorder,
    buffer_digests,
    chosen_logprobs_from_states,
    chosen_logprobs_from_states_batch,
    generate_batch_with_capture,
    generate_with_capture,
    logprob_comparison,
    replay_batch_with_capture,
    replay_with_capture,
    summarize_buffer,
)
from dls_project.run.generate import _environment, _eos_ids, validate_generation_gate
from dls_project.run.records import (
    CaptureCheckRecord,
    CaptureRecord,
    FeatureRecord,
    RawGenerationRecord,
    record_sha256,
)
from dls_project.run.replay import _sha256, _token_positions, _write_npz_atomic
from dls_project.run.token_positions import SummaryTokenPositions


def _capture_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    settings = manifest.get("capture")
    if settings is None:
        raise ValueError("this command requires a config with a 'capture' section")
    if tuple(settings["signal_names"]) != SIGNAL_NAMES:
        raise ValueError("capture signal_names do not match the implemented hook order")
    if tuple(settings["summary_names"]) != SUMMARY_NAMES:
        raise ValueError("capture summary_names do not match the implemented summaries")
    if settings["saved_dtype"] != "float32":
        raise ValueError("capture summaries are saved as float32")
    if settings.get("verify_with_replay") and not settings.get("record_state_digests"):
        raise ValueError("verify_with_replay requires record_state_digests")
    method = settings.get("method", "during_generation")
    if method not in {"during_generation", "separate_pass"}:
        raise ValueError("capture.method must be during_generation or separate_pass")
    if "batch_solutions" in settings:
        batch = settings["batch_solutions"]
        samples = int(manifest["generation"]["samples_per_problem"])
        if not isinstance(batch, int) or batch < 1 or samples % batch:
            raise ValueError("batch_solutions must be a positive divisor of samples_per_problem")
    return dict(settings)


def _batch_size(settings: dict[str, Any]) -> int | None:
    """Return the batch size for batched configs, or None for one at a time."""

    return int(settings["batch_solutions"]) if "batch_solutions" in settings else None


def _load_model(manifest: dict[str, Any]) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("state capture requires a CUDA GPU")
    model_settings = manifest["model"]
    revision = str(model_settings["revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_settings["model_id"],
        revision=revision,
        trust_remote_code=False,
        use_fast=True,
    )
    dtype = getattr(torch, str(model_settings["torch_dtype"]))
    model = AutoModelForCausalLM.from_pretrained(
        model_settings["model_id"],
        revision=revision,
        trust_remote_code=False,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    if len(model.model.layers) != int(model_settings["expected_num_hidden_layers"]):
        raise ValueError("loaded model layer count differs from the run manifest")
    if int(model.config.hidden_size) != int(model_settings["expected_hidden_size"]):
        raise ValueError("loaded model hidden size differs from the run manifest")
    return torch, tokenizer, model


def _shard_paths(output_dir: Path, index: int) -> dict[str, Path]:
    stem = f"part-{index:04d}"
    return {
        "raw": output_dir / "raw" / f"{stem}.jsonl",
        "features": output_dir / "features" / f"{stem}.npz",
        "feature_metadata": output_dir / "features" / f"{stem}.jsonl",
        "capture": output_dir / "capture" / f"{stem}.jsonl",
    }


def _shard_complete(paths: dict[str, Path], expected_ids: list[str]) -> bool:
    if not all(path.exists() for path in paths.values()):
        return False
    raw_ids = [row["solution_id"] for row in read_jsonl(paths["raw"])]
    capture_ids = [row["solution_id"] for row in read_jsonl(paths["capture"])]
    metadata = [FeatureRecord.from_dict(row) for row in read_jsonl(paths["feature_metadata"])]
    shard_hash = _sha256(paths["features"])
    if raw_ids != expected_ids or capture_ids != expected_ids:
        raise ValueError(f"existing shard has unexpected solution IDs: {paths['raw']}")
    if [record.solution_id for record in metadata] != expected_ids or any(
        record.shard_sha256 != shard_hash for record in metadata
    ):
        raise ValueError(f"existing feature shard is inconsistent: {paths['features']}")
    return True


def _storage_path(settings: dict[str, Any]) -> Path | None:
    if settings.get("state_buffer", "memory") == "memory":
        return None
    if settings["state_buffer"] != "disk":
        raise ValueError("state_buffer must be 'memory' or 'disk'")
    return Path(tempfile.gettempdir()) / "dls-project-state-buffer.npy"


def _render_prompts(
    tokenizer: Any, manifest: dict[str, Any], problems: dict[str, ProblemRecord], thinking: bool
) -> dict[str, tuple[str, str, tuple[int, ...]]]:
    prompts: dict[str, tuple[str, str, tuple[int, ...]]] = {}
    for spec in manifest["problems"]:
        problem = problems[str(spec["problem_id"])]
        user_prompt = render_prompt(problem)
        formatted_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        encoded = tokenizer(formatted_prompt, add_special_tokens=False)
        prompts[problem.problem_id] = (
            user_prompt,
            formatted_prompt,
            tuple(int(value) for value in encoded["input_ids"]),
        )
    return prompts


def generate_batches_without_capture(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    output_dir: Path,
    *,
    only_problem_ids: frozenset[str] | None = None,
) -> None:
    """Generate a batched config's solutions with no hooks, for timing.

    Uses the same batches, seeds, and sampler as the capture run, so the
    tokens should match it exactly and the time difference is the capture
    overhead. Writes only ``raw/part-NNNN.jsonl``, keeping the capture run's
    shard indices.
    """

    manifest = validate_generation_gate(
        config_path, problem_path, frozen_manifest_path, preflight_dir
    )
    batch_size = _batch_size(_capture_settings(manifest))
    if batch_size is None:
        raise ValueError("this function is for configs that set capture.batch_solutions")
    torch, tokenizer, model = _load_model(manifest)
    environment = _environment(torch)
    eos_ids = _eos_ids(tokenizer, model)
    problems = {
        problem.problem_id: problem
        for problem in (ProblemRecord.from_dict(row) for row in read_jsonl(problem_path))
    }
    prompts = _render_prompts(tokenizer, manifest, problems, bool(manifest["model"]["thinking"]))
    for problem_index, problem_spec in enumerate(manifest["problems"]):
        problem_id = str(problem_spec["problem_id"])
        if only_problem_ids is not None and problem_id not in only_problem_ids:
            continue
        raw_path = output_dir / "raw" / f"part-{problem_index:04d}.jsonl"
        if raw_path.exists():
            print(f"Skipping complete raw shard: {raw_path.name}", flush=True)
            continue
        specs = [row for row in manifest["solutions"] if row["problem_id"] == problem_id]
        user_prompt, formatted_prompt, prompt_ids = prompts[problem_id]
        records = []
        for start in range(0, len(specs), batch_size):
            group = specs[start : start + batch_size]
            batch = generate_batch_with_capture(
                torch,
                model,
                None,
                prompt_ids,
                manifest["generation"],
                [int(spec["seed"]) for spec in group],
                eos_ids,
            )
            for spec, row in zip(group, batch["rows"], strict=True):
                result = {
                    **row,
                    "generation_seconds": batch["batch_generation_seconds"] / len(group),
                    "peak_gpu_memory_bytes": batch["peak_gpu_memory_bytes"],
                }
                raw, _ = _raw_record(
                    spec, result, manifest, problems[problem_id], user_prompt,
                    formatted_prompt, prompt_ids, eos_ids, environment, tokenizer,
                )
                records.append(raw)
            torch.cuda.empty_cache()
        write_jsonl_atomic(raw_path, (record.to_dict() for record in records))
        print(f"Wrote {len(records)} raw records without capture: {raw_path.name}", flush=True)


def capture_stage1_run(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    output_dir: Path,
    *,
    time_budget_seconds: float | None = None,
    skip_shards: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Generate every planned solution while recording and summarizing states.

    ``time_budget_seconds`` lets a time-limited session stop cleanly: after each
    completed problem, the run stops if the budget is spent. ``skip_shards``
    names shards (for example ``part-0003``) already completed and downloaded
    in an earlier session, so they need not be uploaded again. Returns counts
    of completed and remaining problems.
    """

    run_started = time.perf_counter()

    manifest = validate_generation_gate(
        config_path, problem_path, frozen_manifest_path, preflight_dir
    )
    settings = _capture_settings(manifest)
    if settings.get("method", "during_generation") != "during_generation":
        raise ValueError("this config reads states in a separate pass; use the vLLM commands")
    batch_size = _batch_size(settings)
    torch, tokenizer, model = _load_model(manifest)
    from transformers import set_seed

    model_settings = manifest["model"]
    generation = manifest["generation"]
    thinking = bool(model_settings["thinking"])
    environment = _environment(torch)
    eos_ids = _eos_ids(tokenizer, model)
    device = next(model.parameters()).device
    problems = {
        problem.problem_id: problem
        for problem in (ProblemRecord.from_dict(row) for row in read_jsonl(problem_path))
    }

    prompts = _render_prompts(tokenizer, manifest, problems, thinking)
    capacity = max(len(ids) for _, _, ids in prompts.values()) + int(
        generation["max_new_tokens"]
    )
    recorder = StateRecorder(
        torch,
        model,
        capacity,
        staging_tokens=int(settings.get("staging_tokens", 128)),
        check_reconstruction=bool(settings.get("check_reconstruction", False)),
        storage_path=_storage_path(settings),
        batch_size=batch_size or 1,
    )
    layer_count = recorder.layer_count
    source_dtype = str(recorder.dtype).removeprefix("torch.")

    total = len(manifest["problems"])
    completed: list[str] = []
    written: list[str] = []
    stopped_for_budget = False
    try:
        for problem_index, problem_spec in enumerate(manifest["problems"]):
            problem_id = str(problem_spec["problem_id"])
            specs = [row for row in manifest["solutions"] if row["problem_id"] == problem_id]
            expected_ids = [str(row["solution_id"]) for row in specs]
            paths = _shard_paths(output_dir, problem_index)
            if paths["raw"].stem in skip_shards:
                completed.append(paths["raw"].stem)
                continue
            if _shard_complete(paths, expected_ids):
                print(f"Skipping complete capture shard: {paths['raw'].name}", flush=True)
                completed.append(paths["raw"].stem)
                continue
            if (
                time_budget_seconds is not None
                and time.perf_counter() - run_started >= time_budget_seconds
            ):
                stopped_for_budget = True
                break

            problem = problems[problem_id]
            user_prompt, formatted_prompt, prompt_ids = prompts[problem_id]
            raw_records: list[RawGenerationRecord] = []
            capture_records: list[CaptureRecord] = []
            arrays: dict[str, np.ndarray] = {}
            pending: list[tuple[RawGenerationRecord, str, SummaryTokenPositions]] = []
            finish = {
                "torch": torch,
                "tokenizer": tokenizer,
                "manifest": manifest,
                "settings": settings,
                "problem": problem,
                "user_prompt": user_prompt,
                "formatted_prompt": formatted_prompt,
                "prompt_ids": prompt_ids,
                "eos_ids": eos_ids,
                "environment": environment,
                "device": device,
                "layer_count": layer_count,
                "reconstruction": recorder.reconstruction_summary,
                "raw_records": raw_records,
                "capture_records": capture_records,
                "arrays": arrays,
                "pending": pending,
            }

            # Each item: the manifest row, its generation result, its state
            # buffer, its state log probabilities, their share of check time,
            # and batch details (None when solutions run one at a time).
            generated_items: list[tuple[dict[str, Any], dict[str, Any], Any, Any, Any, Any]] = []
            if batch_size is None:
                for spec in specs:
                    result = generate_with_capture(
                        torch, model, recorder, prompt_ids, generation, int(spec["seed"]), set_seed
                    )
                    values = seconds = None
                    if settings.get("check_state_logprobs"):
                        started = time.perf_counter()
                        values = chosen_logprobs_from_states(
                            torch,
                            model,
                            recorder.buffer,
                            len(prompt_ids),
                            result["generated_token_ids"],
                            device,
                        )
                        seconds = time.perf_counter() - started
                    generated_items.append((spec, result, recorder.buffer, values, seconds, None))
                    _finish_items(generated_items[-1:], **finish)
            else:
                for group_start in range(0, len(specs), batch_size):
                    group = specs[group_start : group_start + batch_size]
                    batch = generate_batch_with_capture(
                        torch,
                        model,
                        recorder,
                        prompt_ids,
                        generation,
                        [int(spec["seed"]) for spec in group],
                        eos_ids,
                    )
                    lengths = [len(row["generated_token_ids"]) for row in batch["rows"]]
                    batch_values: list[Any] = [None] * len(group)
                    share = None
                    if settings.get("check_state_logprobs"):
                        started = time.perf_counter()
                        batch_values = chosen_logprobs_from_states_batch(
                            torch,
                            model,
                            recorder.rows,
                            len(prompt_ids),
                            batch["padded_token_ids"],
                            lengths,
                            device,
                        )
                        share = (time.perf_counter() - started) / len(group)
                    first_new = len(generated_items)
                    for row_index, (spec, row) in enumerate(zip(group, batch["rows"], strict=True)):
                        result = {
                            **row,
                            "forward_calls": batch["forward_calls"],
                            "generation_seconds": batch["batch_generation_seconds"] / len(group),
                            "peak_gpu_memory_bytes": batch["peak_gpu_memory_bytes"],
                        }
                        details = {
                            "batch_size": len(group),
                            "row": row_index,
                            "sampler": "per_solution_generator",
                            "batch_steps": batch["batch_steps"],
                            "batch_generation_seconds": batch["batch_generation_seconds"],
                            "pad_token_id": batch["pad_token_id"],
                        }
                        generated_items.append(
                            (spec, result, recorder.rows[row_index], batch_values[row_index], share, details)
                        )
                    _finish_items(generated_items[first_new:], **finish)

            _write_npz_atomic(paths["features"], arrays)
            shard_hash = _sha256(paths["features"])
            feature_records = [
                FeatureRecord(
                    schema_version=1,
                    run_id=raw.run_id,
                    solution_id=raw.solution_id,
                    problem_id=raw.problem_id,
                    raw_record_sha256=record_sha256(raw.to_dict()),
                    signal_names=SIGNAL_NAMES,
                    layer_numbers=tuple(range(layer_count)),
                    summary_names=SUMMARY_NAMES,
                    token_positions=positions.to_dict(),
                    source_dtype=source_dtype,
                    saved_dtype="float32",
                    array_shape=tuple(arrays[shard_key].shape),
                    shard_path=paths["features"].relative_to(output_dir).as_posix(),
                    shard_key=shard_key,
                    shard_sha256=shard_hash,
                )
                for raw, shard_key, positions in pending
            ]
            write_jsonl_atomic(
                paths["feature_metadata"], (record.to_dict() for record in feature_records)
            )
            write_jsonl_atomic(paths["capture"], (record.to_dict() for record in capture_records))
            write_jsonl_atomic(paths["raw"], (record.to_dict() for record in raw_records))
            print(f"Wrote capture shard for {len(raw_records)} solutions: {paths['raw'].name}", flush=True)
            completed.append(paths["raw"].stem)
            written.append(paths["raw"].stem)
    finally:
        recorder.remove()
    return {
        "run_id": manifest["run_id"],
        "total_problems": total,
        "completed_problems": len(completed),
        "remaining_problems": total - len(completed),
        "written_shards": written,
        "stopped_for_time_budget": stopped_for_budget,
    }


def _raw_record(
    spec: dict[str, Any],
    result: dict[str, Any],
    manifest: dict[str, Any],
    problem: ProblemRecord,
    user_prompt: str,
    formatted_prompt: str,
    prompt_ids: tuple[int, ...],
    eos_ids: set[int],
    environment: dict[str, Any],
    tokenizer: Any,
) -> tuple[RawGenerationRecord, str]:
    model_settings = manifest["model"]
    generation = manifest["generation"]
    generated = list(result["generated_token_ids"])
    text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if result.get("finish_reason") is not None:
        # The generator reported why it stopped, for example vLLM's stop
        # reason when it does not return the stop token itself.
        finish_reason = str(result["finish_reason"])
    elif generated and generated[-1] in eos_ids:
        finish_reason = "eos_token"
    elif len(generated) >= int(generation["max_new_tokens"]):
        finish_reason = "max_new_tokens"
    else:
        finish_reason = "stopped_other"
    raw = RawGenerationRecord(
        schema_version=1,
        run_id=str(manifest["run_id"]),
        solution_id=str(spec["solution_id"]),
        problem_id=problem.problem_id,
        domain=problem.domain,
        model_id=str(model_settings["model_id"]),
        model_revision=str(model_settings["revision"]),
        model_dtype=str(model_settings["torch_dtype"]),
        thinking=bool(model_settings["thinking"]),
        sample_index=int(spec["sample_index"]),
        seed=int(spec["seed"]),
        generation_settings={
            key: generation[key]
            for key in ["do_sample", "temperature", "top_p", "top_k", "max_new_tokens"]
        },
        user_prompt=user_prompt,
        formatted_prompt=formatted_prompt,
        prompt_token_ids=prompt_ids,
        generated_token_ids=tuple(generated),
        generated_text=text,
        generation_token_logprobs=tuple(result["generation_token_logprobs"]),
        finish_reason=finish_reason,
        truncated=finish_reason == "max_new_tokens",
        generation_seconds=float(result["generation_seconds"]),
        peak_gpu_memory_bytes=result["peak_gpu_memory_bytes"],
        environment=environment,
    )
    return raw, finish_reason


def _finish_items(
    items: list[tuple[dict[str, Any], dict[str, Any], Any, Any, Any, Any]],
    *,
    torch: Any,
    tokenizer: Any,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    problem: ProblemRecord,
    user_prompt: str,
    formatted_prompt: str,
    prompt_ids: tuple[int, ...],
    eos_ids: set[int],
    environment: dict[str, Any],
    device: Any,
    layer_count: int,
    reconstruction: Any,
    raw_records: list[RawGenerationRecord],
    capture_records: list[CaptureRecord],
    arrays: dict[str, np.ndarray],
    pending: list[tuple[RawGenerationRecord, str, SummaryTokenPositions]],
) -> None:
    """Build raw, feature, and capture records for freshly generated solutions.

    This must run before the next generation reuses the state buffers.
    """

    model_settings = manifest["model"]
    for spec, result, buffer, state_values, state_seconds, batch_details in items:
        raw, finish_reason = _raw_record(
            spec, result, manifest, problem, user_prompt, formatted_prompt,
            prompt_ids, eos_ids, environment, tokenizer,
        )
        generated = list(raw.generated_token_ids)
        length = int(result["captured_length"])
        positions = _token_positions(tokenizer, raw, eos_ids)

        started = time.perf_counter()
        features = summarize_buffer(torch, buffer, length, positions, device)
        summary_seconds = time.perf_counter() - started
        expected_shape = (
            len(SIGNAL_NAMES),
            layer_count,
            len(SUMMARY_NAMES),
            int(model_settings["expected_hidden_size"]),
        )
        if features.shape != expected_shape:
            raise ValueError(f"feature shape {features.shape} differs from {expected_shape}")

        state_logprobs = None
        if state_values is not None:
            state_logprobs = logprob_comparison(raw.generation_token_logprobs, state_values)

        digests = None
        digest_seconds = None
        if settings.get("record_state_digests"):
            started = time.perf_counter()
            digests = buffer_digests(torch, buffer, length)
            digest_seconds = time.perf_counter() - started

        shard_key = f"solution_{len(raw_records):04d}"
        arrays[shard_key] = features
        pending.append((raw, shard_key, positions))
        raw_records.append(raw)
        capture_records.append(
            CaptureRecord(
                schema_version=1,
                run_id=raw.run_id,
                solution_id=raw.solution_id,
                problem_id=problem.problem_id,
                raw_record_sha256=record_sha256(raw.to_dict()),
                token_positions=positions.to_dict(),
                captured_length=length,
                forward_calls=int(result["forward_calls"]),
                state_logprob_comparison=state_logprobs,
                reconstruction_check=reconstruction(),
                state_digests=digests,
                summary_seconds=summary_seconds,
                state_logprob_seconds=state_seconds,
                digest_seconds=digest_seconds,
                batch=batch_details,
            )
        )
        print(
            f"Captured {raw.solution_id}: {len(generated)} tokens in "
            f"{raw.generation_seconds:.1f} s ({finish_reason})",
            flush=True,
        )
    torch.cuda.empty_cache()


def _positions_from_dict(value: dict[str, Any]) -> SummaryTokenPositions:
    data = dict(value)
    data["reasoning_tokens"] = tuple(data["reasoning_tokens"])
    data["notes"] = tuple(data["notes"])
    return SummaryTokenPositions(**data)


def _replay_groups(
    torch: Any,
    model: Any,
    recorder: StateRecorder,
    raw_records: list[RawGenerationRecord],
    captures: dict[str, CaptureRecord],
    batch_size: int | None,
) -> Any:
    """Replay a shard's solutions in the groups they were generated in.

    Yields each group, its replay result with one log-probability sequence per
    row, and each row's state buffer. Groups replay one after another and
    share the recorder, so each group's buffers are valid only until the next
    group is yielded.
    """

    for raw in raw_records:
        if captures[raw.solution_id].state_digests is None:
            raise ValueError(f"capture record has no state digests: {raw.solution_id}")
    if batch_size is None:
        for raw in raw_records:
            replay = replay_with_capture(
                torch, model, recorder, raw.prompt_token_ids, raw.generated_token_ids
            )
            replay = {**replay, "replay_token_logprobs": [replay["replay_token_logprobs"]]}
            yield [raw], replay, [recorder.buffer]
        return
    for start in range(0, len(raw_records), batch_size):
        group = raw_records[start : start + batch_size]
        details = [captures[raw.solution_id].batch for raw in group]
        if any(item is None for item in details):
            raise ValueError("a batched run has a capture record without batch details")
        steps = {item["batch_steps"] for item in details}
        pads = {item["pad_token_id"] for item in details}
        if len(steps) != 1 or len(pads) != 1:
            raise ValueError("rows of one batch disagree on batch steps or pad token")
        if [item["row"] for item in details] != list(range(len(group))):
            raise ValueError("batch rows are out of order")
        if len({raw.prompt_token_ids for raw in group}) != 1:
            raise ValueError("rows of one batch have different prompts")
        step_count = steps.pop()
        pad = pads.pop()
        padded = []
        for raw in group:
            tokens = list(raw.generated_token_ids)
            if len(tokens) > step_count:
                raise ValueError(f"row is longer than its batch: {raw.solution_id}")
            padded.append(tokens + [pad] * (step_count - len(tokens)))
        replay = replay_batch_with_capture(
            torch,
            model,
            recorder,
            group[0].prompt_token_ids,
            padded,
            [len(raw.generated_token_ids) for raw in group],
        )
        yield group, replay, [recorder.rows[row] for row in range(len(group))]


def check_stage1_capture(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    run_dir: Path,
) -> None:
    """Replay saved tokens one at a time and compare with the captured states."""

    manifest = validate_generation_gate(
        config_path, problem_path, frozen_manifest_path, preflight_dir
    )
    batch_size = _batch_size(_capture_settings(manifest))
    torch, tokenizer, model = _load_model(manifest)
    environment = _environment(torch)
    device = next(model.parameters()).device

    raw_paths = sorted((run_dir / "raw").glob("part-*.jsonl"))
    if not raw_paths:
        raise ValueError(f"no raw shards found in {run_dir / 'raw'}")
    raw_by_path = {
        path: [RawGenerationRecord.from_dict(row) for row in read_jsonl(path)]
        for path in raw_paths
    }
    capacity = max(
        len(raw.prompt_token_ids) + len(raw.generated_token_ids)
        for records in raw_by_path.values()
        for raw in records
    )
    if batch_size is not None:
        # A batch is padded to its longest row, so size the buffer for the cap.
        capacity = max(len(raw.prompt_token_ids) for records in raw_by_path.values() for raw in records)
        capacity += int(manifest["generation"]["max_new_tokens"])
    recorder = StateRecorder(
        torch,
        model,
        capacity,
        storage_path=_storage_path(manifest["capture"]),
        batch_size=batch_size or 1,
    )
    try:
        for raw_path, raw_records in raw_by_path.items():
            check_path = run_dir / "capture-checks" / raw_path.name
            if check_path.exists():
                print(f"Skipping complete capture check: {raw_path.name}", flush=True)
                continue
            captures = {
                record.solution_id: record
                for record in (
                    CaptureRecord.from_dict(row)
                    for row in read_jsonl(run_dir / "capture" / raw_path.name)
                )
            }
            features = {
                record.solution_id: record
                for record in (
                    FeatureRecord.from_dict(row)
                    for row in read_jsonl(run_dir / "features" / raw_path.name)
                )
            }
            checks = []
            with np.load(run_dir / "features" / f"{raw_path.stem}.npz") as archive:
                for group, replay, buffers in _replay_groups(
                    torch, model, recorder, raw_records, captures, batch_size
                ):
                    for row_index, raw in enumerate(group):
                        capture = captures[raw.solution_id]
                        feature = features[raw.solution_id]
                        buffer = buffers[row_index]
                        length = capture.captured_length
                        if length != len(raw.prompt_token_ids) + len(raw.generated_token_ids):
                            raise ValueError(f"replay length differs for {raw.solution_id}")
                        positions = _positions_from_dict(capture.token_positions)
                        replayed = summarize_buffer(torch, buffer, length, positions, device)
                        saved = archive[feature.shard_key]
                        digests = buffer_digests(torch, buffer, length)
                        checks.append(
                            CaptureCheckRecord(
                                schema_version=1,
                                run_id=raw.run_id,
                                solution_id=raw.solution_id,
                                problem_id=raw.problem_id,
                                raw_record_sha256=record_sha256(raw.to_dict()),
                                replay_logprob_comparison=logprob_comparison(
                                    raw.generation_token_logprobs,
                                    replay["replay_token_logprobs"][row_index],
                                ),
                                block_hook_comparison=replay["block_hook_comparison"],
                                state_digests_match={
                                    name: digests[name] == capture.state_digests.get(name)
                                    for name in SIGNAL_NAMES
                                },
                                features_equal=bool(np.array_equal(replayed, saved)),
                                max_feature_absolute_error=float(np.abs(replayed - saved).max()),
                                replay_seconds=float(replay["replay_seconds"]) / len(group),
                                peak_gpu_memory_bytes=replay["peak_gpu_memory_bytes"],
                                environment=environment,
                            )
                        )
                        print(
                            f"Checked {raw.solution_id}: digests "
                            f"{all(checks[-1].state_digests_match.values())}, features "
                            f"{checks[-1].features_equal}",
                            flush=True,
                        )
                    torch.cuda.empty_cache()
            write_jsonl_atomic(check_path, (record.to_dict() for record in checks))
    finally:
        recorder.remove()
