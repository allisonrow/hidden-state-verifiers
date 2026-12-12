"""Teacher-forced replay, activation-hook validation, and feature sharding."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.run.generate import _environment, _eos_ids, validate_generation_gate
from dls_project.run.records import (
    FeatureRecord,
    RawGenerationRecord,
    ReplayRecord,
    record_sha256,
)
from dls_project.run.token_positions import (
    SummaryTokenPositions,
    choose_summary_token_positions,
    generated_token_offsets,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray], *, compress: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            (np.savez_compressed if compress else np.savez)(temporary, **arrays)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _summary_tensor(torch: Any, states: Any, positions: SummaryTokenPositions) -> Any:
    reasoning = states[:, positions.reasoning_endpoint, :].float()
    answer = states[:, positions.answer_endpoint, :].float()
    reasoning_mean = states[:, list(positions.reasoning_tokens), :].float().mean(dim=1)
    delta = reasoning - states[:, positions.prompt_last_token, :].float()
    return torch.stack([reasoning, answer, reasoning_mean, delta], dim=1)


def _tensor_difference(torch: Any, actual: Any, expected: Any) -> dict[str, Any]:
    difference = (actual.float() - expected.float()).abs()
    denominator = expected.float().abs().clamp_min(1e-8)
    return {
        "exact": bool(torch.equal(actual, expected)),
        "max_absolute_error": float(difference.max().item()),
        "max_relative_error": float((difference / denominator).max().item()),
    }


def _aggregate_layer_comparisons(layers: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "exact_all_layers": all(layer["exact"] for layer in layers),
        "max_absolute_error": max(layer["max_absolute_error"] for layer in layers),
        "max_relative_error": max(layer["max_relative_error"] for layer in layers),
        "max_summary_absolute_error": max(
            layer["max_summary_absolute_error"] for layer in layers
        ),
        "layers": layers,
    }


def _block_reference(
    index: int,
    layer_count: int,
    hidden_states: Sequence[Any],
    final_norm_input: Any,
) -> tuple[Any, str]:
    """Return the built-in reference corresponding to one complete block.

    Transformers stores each intermediate block output as the next layer's
    input. Its final hidden-state entry is after the model's terminal norm, so
    the last complete block must instead be checked against that norm's input.
    """

    if index < layer_count - 1:
        return hidden_states[index + 1], f"hidden_states[{index + 1}]"
    return final_norm_input, "final_norm_input"


def _replay_logprobs(
    torch: Any,
    model: Any,
    prompt_token_ids: Sequence[int],
    generated_token_ids: Sequence[int],
    chunk_tokens: int,
) -> tuple[float, ...]:
    """Recompute chosen-token log probabilities with a bounded logits tensor."""

    if not generated_token_ids:
        return ()
    if chunk_tokens <= 0:
        raise ValueError("logprob_chunk_tokens must be positive")

    prompt = torch.tensor([list(prompt_token_ids)], device="cuda", dtype=torch.long)
    with torch.inference_mode():
        output = model(
            input_ids=prompt,
            use_cache=True,
            output_hidden_states=False,
            logits_to_keep=1,
            return_dict=True,
        )
    first = float(
        torch.log_softmax(output.logits[0, -1].float(), dim=-1)[
            int(generated_token_ids[0])
        ].item()
    )
    values = [first]
    past_key_values = output.past_key_values
    del output

    replay_inputs = list(generated_token_ids[:-1])
    for start in range(0, len(replay_inputs), chunk_tokens):
        token_chunk = replay_inputs[start : start + chunk_tokens]
        inputs = torch.tensor([token_chunk], device="cuda", dtype=torch.long)
        with torch.inference_mode():
            output = model(
                input_ids=inputs,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=False,
                logits_to_keep=0,
                return_dict=True,
            )
        targets = torch.tensor(
            generated_token_ids[start + 1 : start + 1 + len(token_chunk)],
            device="cuda",
            dtype=torch.long,
        )
        rows = torch.log_softmax(output.logits[0].float(), dim=-1)
        chosen = rows.gather(1, targets[:, None]).squeeze(1)
        values.extend(float(value) for value in chosen.tolist())
        past_key_values = output.past_key_values
        del output

    if len(values) != len(generated_token_ids):
        raise AssertionError("replay log-probability alignment failed")
    del past_key_values
    return tuple(values)


def _register_hooks(layers: Sequence[Any]) -> tuple[dict[str, list[Any]], list[Any]]:
    captured: dict[str, list[Any]] = {
        "block_input": [None] * len(layers),
        "block_output": [None] * len(layers),
        "attention_output": [None] * len(layers),
        "mlp_output": [None] * len(layers),
    }
    handles = []

    for index, layer in enumerate(layers):
        def block_pre_hook(module: Any, args: tuple[Any, ...], *, layer_index: int = index) -> None:
            captured["block_input"][layer_index] = args[0].detach()

        def block_hook(
            module: Any,
            args: tuple[Any, ...],
            output: Any,
            *,
            layer_index: int = index,
        ) -> None:
            value = output[0] if isinstance(output, tuple) else output
            captured["block_output"][layer_index] = value.detach()

        def attention_hook(
            module: Any,
            args: tuple[Any, ...],
            output: Any,
            *,
            layer_index: int = index,
        ) -> None:
            value = output[0] if isinstance(output, tuple) else output
            captured["attention_output"][layer_index] = value.detach()

        def mlp_hook(
            module: Any,
            args: tuple[Any, ...],
            output: Any,
            *,
            layer_index: int = index,
        ) -> None:
            captured["mlp_output"][layer_index] = output.detach()

        handles.extend(
            [
                layer.register_forward_pre_hook(block_pre_hook),
                layer.register_forward_hook(block_hook),
                layer.self_attn.register_forward_hook(attention_hook),
                layer.mlp.register_forward_hook(mlp_hook),
            ]
        )
    return captured, handles


def _capture_and_validate(
    torch: Any,
    model: Any,
    combined_token_ids: Sequence[int],
    positions: SummaryTokenPositions,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any], str]:
    layers = list(model.model.layers)
    captured, handles = _register_hooks(layers)
    final_norm: dict[str, Any] = {"input": None, "output": None}

    def final_norm_pre_hook(module: Any, args: tuple[Any, ...]) -> None:
        final_norm["input"] = args[0].detach()

    def final_norm_hook(
        module: Any, args: tuple[Any, ...], output: Any
    ) -> None:
        final_norm["output"] = output.detach()

    handles.extend(
        [
            model.model.norm.register_forward_pre_hook(final_norm_pre_hook),
            model.model.norm.register_forward_hook(final_norm_hook),
        ]
    )
    input_ids = torch.tensor(
        [list(combined_token_ids)], device="cuda", dtype=torch.long
    )
    try:
        with torch.inference_mode():
            output = model(
                input_ids=input_ids,
                use_cache=False,
                output_hidden_states=True,
                logits_to_keep=1,
                return_dict=True,
            )
    finally:
        for handle in handles:
            handle.remove()

    hidden_states = output.hidden_states
    if hidden_states is None or len(hidden_states) != len(layers) + 1:
        raise ValueError("output_hidden_states did not return embedding plus every layer")
    if any(value is None for values in captured.values() for value in values):
        raise ValueError("one or more activation hooks did not run")
    if final_norm["input"] is None or final_norm["output"] is None:
        raise ValueError("the final normalization hooks did not run")

    block_summaries = []
    attention_summaries = []
    mlp_summaries = []
    block_layers = []
    reconstruction_layers = []
    source_dtype = str(captured["block_output"][0].dtype).removeprefix("torch.")

    for index in range(len(layers)):
        hooked = captured["block_output"][index]
        built_in, reference_name = _block_reference(
            index, len(layers), hidden_states, final_norm["input"]
        )
        block_difference = _tensor_difference(torch, hooked, built_in)
        hooked_summary = _summary_tensor(torch, hooked, positions)
        built_in_summary = _summary_tensor(torch, built_in, positions)
        block_difference.update(
            {
                "layer": index,
                "reference": reference_name,
                "max_summary_absolute_error": float(
                    (hooked_summary - built_in_summary).abs().max().item()
                ),
            }
        )
        block_layers.append(block_difference)

        reconstructed = (
            captured["block_input"][index]
            + captured["attention_output"][index]
        ) + captured["mlp_output"][index]
        reconstruction_difference = _tensor_difference(
            torch, reconstructed, hooked
        )
        reconstructed_summary = _summary_tensor(torch, reconstructed, positions)
        reconstruction_difference.update(
            {
                "layer": index,
                "max_summary_absolute_error": float(
                    (reconstructed_summary - hooked_summary).abs().max().item()
                ),
            }
        )
        reconstruction_layers.append(reconstruction_difference)

        block_summaries.append(hooked_summary[0].cpu().numpy())
        attention_summaries.append(
            _summary_tensor(torch, captured["attention_output"][index], positions)[0]
            .cpu()
            .numpy()
        )
        mlp_summaries.append(
            _summary_tensor(torch, captured["mlp_output"][index], positions)[0]
            .cpu()
            .numpy()
        )

    features = np.stack(
        [
            np.stack(block_summaries, axis=0),
            np.stack(attention_summaries, axis=0),
            np.stack(mlp_summaries, axis=0),
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise ValueError("captured feature summaries contain NaN or infinity")

    final_norm_difference = _tensor_difference(
        torch, final_norm["output"], hidden_states[-1]
    )
    final_norm_difference["max_summary_absolute_error"] = float(
        (
            _summary_tensor(torch, final_norm["output"], positions)
            - _summary_tensor(torch, hidden_states[-1], positions)
        )
        .abs()
        .max()
        .item()
    )
    block_comparison = _aggregate_layer_comparisons(block_layers)
    block_comparison["final_norm_comparison"] = final_norm_difference

    del output, hidden_states, captured, final_norm
    return (
        features,
        block_comparison,
        _aggregate_layer_comparisons(reconstruction_layers),
        source_dtype,
    )


def _token_positions(tokenizer: Any, raw: RawGenerationRecord, eos_ids: set[int]) -> SummaryTokenPositions:
    # Offsets come from the sampled token IDs themselves. Re-encoding the text
    # is not used because sampling can produce a valid but non-canonical split,
    # such as "(s" + "ons" where the tokenizer would write "(" + "sons".
    offsets = generated_token_offsets(tokenizer, raw.generated_token_ids, raw.generated_text)
    return choose_summary_token_positions(
        raw.generated_text,
        offsets,
        prompt_token_count=len(raw.prompt_token_ids),
        thinking=raw.thinking,
        domain=raw.domain,
    )


def _logprob_comparison(generation: Sequence[float], replay: Sequence[float]) -> dict[str, Any]:
    if len(generation) != len(replay):
        raise ValueError("generation and replay log-probability lengths differ")
    if not generation:
        return {"token_count": 0, "max_absolute_error": 0.0, "mean_absolute_error": 0.0}
    difference = np.abs(
        np.asarray(generation, dtype=np.float64)
        - np.asarray(replay, dtype=np.float64)
    )
    return {
        "token_count": len(generation),
        "max_absolute_error": float(difference.max()),
        "mean_absolute_error": float(difference.mean()),
    }


def replay_stage1_smoke(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    raw_dir: Path,
    output_dir: Path,
) -> None:
    """Replay raw shards and write one numeric feature shard per problem."""

    manifest = validate_generation_gate(
        config_path, problem_path, frozen_manifest_path, preflight_dir
    )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1 replay requires a CUDA GPU")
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
    environment = _environment(torch)
    eos_ids = _eos_ids(tokenizer, model)
    replay_settings = manifest["replay"]
    expected_signal_names = ["block_output", "attention_output", "mlp_output"]
    expected_summary_names = [
        "reasoning_endpoint",
        "answer_endpoint",
        "reasoning_mean",
        "prompt_to_reasoning_delta",
    ]
    if replay_settings["signal_names"] != expected_signal_names:
        raise ValueError("replay signal_names do not match the implemented hook order")
    if replay_settings["summary_names"] != expected_summary_names:
        raise ValueError("replay summary_names do not match the implemented summaries")
    if replay_settings["saved_dtype"] != "float32":
        raise ValueError("the first smoke extractor saves feature summaries as float32")
    expected_layers = int(model_settings["expected_num_hidden_layers"])
    expected_hidden = int(model_settings["expected_hidden_size"])
    if len(model.model.layers) != expected_layers:
        raise ValueError("loaded model layer count differs from the run manifest")

    raw_paths = sorted(raw_dir.glob("part-*.jsonl"))
    if not raw_paths:
        raise ValueError(f"no raw generation shards found in {raw_dir}")
    for raw_path in raw_paths:
        feature_path = output_dir / "features" / f"{raw_path.stem}.npz"
        feature_metadata_path = output_dir / "features" / raw_path.name
        replay_path = output_dir / "replay" / raw_path.name
        if feature_path.exists() and feature_metadata_path.exists() and replay_path.exists():
            metadata = [
                FeatureRecord.from_dict(row)
                for row in read_jsonl(feature_metadata_path)
            ]
            if metadata and all(
                record.shard_sha256 == _sha256(feature_path) for record in metadata
            ):
                print(f"Skipping complete replay shard: {raw_path.name}")
                continue
            raise ValueError(f"existing replay shard is incomplete or inconsistent: {raw_path.name}")

        raw_records = [
            RawGenerationRecord.from_dict(row) for row in read_jsonl(raw_path)
        ]
        arrays: dict[str, np.ndarray] = {}
        pending_metadata: list[tuple[RawGenerationRecord, str, SummaryTokenPositions, str]] = []
        replay_records = []

        for solution_index, raw in enumerate(raw_records):
            positions = _token_positions(tokenizer, raw, eos_ids)
            combined_ids = (*raw.prompt_token_ids, *raw.generated_token_ids)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            replay_logprobs = _replay_logprobs(
                torch,
                model,
                raw.prompt_token_ids,
                raw.generated_token_ids,
                int(replay_settings["logprob_chunk_tokens"]),
            )
            features, block_comparison, reconstruction_comparison, source_dtype = (
                _capture_and_validate(torch, model, combined_ids, positions)
            )
            torch.cuda.synchronize()
            replay_seconds = time.perf_counter() - started
            peak_memory = int(torch.cuda.max_memory_allocated())
            expected_shape = (
                len(replay_settings["signal_names"]),
                expected_layers,
                len(replay_settings["summary_names"]),
                expected_hidden,
            )
            if features.shape != expected_shape:
                raise ValueError(
                    f"feature shape {features.shape} differs from expected {expected_shape}"
                )
            shard_key = f"solution_{solution_index:04d}"
            arrays[shard_key] = features
            pending_metadata.append((raw, shard_key, positions, source_dtype))
            replay_records.append(
                ReplayRecord(
                    schema_version=1,
                    run_id=raw.run_id,
                    solution_id=raw.solution_id,
                    problem_id=raw.problem_id,
                    raw_record_sha256=record_sha256(raw.to_dict()),
                    replay_token_logprobs=replay_logprobs,
                    generation_logprob_comparison=_logprob_comparison(
                        raw.generation_token_logprobs, replay_logprobs
                    ),
                    block_hook_comparison=block_comparison,
                    block_reconstruction_comparison=reconstruction_comparison,
                    token_positions=positions.to_dict(),
                    replay_seconds=replay_seconds,
                    peak_gpu_memory_bytes=peak_memory,
                    environment=environment,
                )
            )
            torch.cuda.empty_cache()

        _write_npz_atomic(feature_path, arrays)
        shard_hash = _sha256(feature_path)
        feature_records = []
        for raw, shard_key, positions, source_dtype in pending_metadata:
            feature_records.append(
                FeatureRecord(
                    schema_version=1,
                    run_id=raw.run_id,
                    solution_id=raw.solution_id,
                    problem_id=raw.problem_id,
                    raw_record_sha256=record_sha256(raw.to_dict()),
                    signal_names=tuple(replay_settings["signal_names"]),
                    layer_numbers=tuple(range(expected_layers)),
                    summary_names=tuple(replay_settings["summary_names"]),
                    token_positions=positions.to_dict(),
                    source_dtype=source_dtype,
                    saved_dtype=str(replay_settings["saved_dtype"]),
                    array_shape=tuple(arrays[shard_key].shape),
                    shard_path=feature_path.relative_to(output_dir).as_posix(),
                    shard_key=shard_key,
                    shard_sha256=shard_hash,
                )
            )
        write_jsonl_atomic(
            feature_metadata_path,
            (record.to_dict() for record in feature_records),
        )
        write_jsonl_atomic(
            replay_path, (record.to_dict() for record in replay_records)
        )
        print(f"Wrote replay and feature shard for {len(raw_records)} solutions: {raw_path.name}")
