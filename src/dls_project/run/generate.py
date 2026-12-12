"""Generate the eight Stage 1 smoke-test responses on an NVIDIA GPU."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

from dls_project.io import read_jsonl, write_jsonl_atomic
from dls_project.prompts import render_prompt
from dls_project.records import ProblemRecord
from dls_project.run.preflight import (
    _nvidia_smi,
    _project_tree_sha256,
    prepare_smoke_manifest,
)
from dls_project.run.records import RawGenerationRecord


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def validate_generation_gate(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
) -> dict[str, Any]:
    """Require an accepted preflight for the exact code and run manifest."""

    expected_manifest = prepare_smoke_manifest(
        config_path, problem_path, frozen_manifest_path
    )
    saved_manifest = _load_json(preflight_dir / "run-manifest.json")
    report = _load_json(preflight_dir / "preflight.json")
    if saved_manifest != expected_manifest:
        raise ValueError("preflight run manifest does not match the current smoke config")
    if report.get("status") != "passed":
        raise ValueError("generation requires a preflight with status 'passed'")
    if report.get("errors") or report.get("warnings"):
        raise ValueError("generation requires a preflight without errors or warnings")
    if any(report.get("development_overrides", {}).values()):
        raise ValueError("generation does not permit preflight development overrides")
    if report.get("run_id") != expected_manifest["run_id"]:
        raise ValueError("preflight report belongs to a different run")
    model_metadata = report.get("model_metadata") or {}
    requested_revision = expected_manifest["model"]["revision"]
    for field in [
        "resolved_repository_revision",
        "resolved_config_revision",
        "resolved_tokenizer_revision",
    ]:
        if model_metadata.get(field) != requested_revision:
            raise ValueError(f"preflight {field} does not match the requested revision")
    project_root = config_path.resolve().parent.parent
    current_hash = _project_tree_sha256(project_root)
    if report.get("code_sha256") != current_hash:
        raise ValueError(
            "preflight code hash does not match the current implementation; "
            "rebuild the bundle and rerun preflight"
        )
    return expected_manifest


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment(torch: Any) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(0)
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": _package_version("torch"),
        "transformers": _package_version("transformers"),
        "accelerate": _package_version("accelerate"),
        "numpy": _package_version("numpy"),
        "cuda": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_total_memory_bytes": properties.total_memory,
        "compute_capability": [properties.major, properties.minor],
        "nvidia_smi": _nvidia_smi(),
    }


def _eos_ids(tokenizer: Any, model: Any) -> set[int]:
    values = [
        tokenizer.eos_token_id,
        getattr(model.generation_config, "eos_token_id", None),
    ]
    result: set[int] = set()
    for value in values:
        if isinstance(value, int):
            result.add(value)
        elif value is not None:
            result.update(int(item) for item in value)
    return result


def _chosen_logprobs(torch: Any, logits: tuple[Any, ...], token_ids: list[int]) -> tuple[float, ...]:
    if len(logits) != len(token_ids):
        raise ValueError("generation did not return one raw-logit tensor per token")
    values = []
    for step_logits, token_id in zip(logits, token_ids, strict=True):
        row = step_logits[0].float()
        values.append(float(torch.log_softmax(row, dim=-1)[token_id].item()))
    return tuple(values)


def _existing_shard_is_complete(path: Path, solution_ids: list[str]) -> bool:
    if not path.exists():
        return False
    records = [RawGenerationRecord.from_dict(row) for row in read_jsonl(path)]
    actual_ids = [record.solution_id for record in records]
    if actual_ids != solution_ids:
        raise ValueError(f"existing raw shard has unexpected solution IDs: {path}")
    return True


def generate_stage1_smoke(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    output_dir: Path,
    *,
    only_problem_ids: frozenset[str] | None = None,
) -> None:
    """Generate problem-sized raw shards, skipping complete existing shards.

    ``only_problem_ids`` restricts generation to named problems, keeping each
    shard's index from the full run so it pairs with the capture-run shard.
    No hooks are registered, so this is the no-capture timing baseline.
    """

    manifest = validate_generation_gate(
        config_path, problem_path, frozen_manifest_path, preflight_dir
    )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1 generation requires a CUDA GPU")

    model_settings = manifest["model"]
    revision = str(model_settings["revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_settings["model_id"],
        revision=revision,
        trust_remote_code=False,
        use_fast=True,
    )
    dtype_name = str(model_settings["torch_dtype"])
    if not hasattr(torch, dtype_name):
        raise ValueError(f"unknown PyTorch dtype: {dtype_name}")
    dtype = getattr(torch, dtype_name)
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

    problems = {
        problem.problem_id: problem
        for problem in (
            ProblemRecord.from_dict(row) for row in read_jsonl(problem_path)
        )
    }
    solution_specs = manifest["solutions"]
    generation = manifest["generation"]
    raw_dir = output_dir / "raw"

    for problem_index, problem_spec in enumerate(manifest["problems"]):
        problem_id = str(problem_spec["problem_id"])
        if only_problem_ids is not None and problem_id not in only_problem_ids:
            continue
        specs = [row for row in solution_specs if row["problem_id"] == problem_id]
        shard_path = raw_dir / f"part-{problem_index:04d}.jsonl"
        expected_ids = [str(row["solution_id"]) for row in specs]
        if _existing_shard_is_complete(shard_path, expected_ids):
            print(f"Skipping complete raw shard: {shard_path}")
            continue

        problem = problems[problem_id]
        user_prompt = render_prompt(problem)
        formatted_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(model_settings["thinking"]),
        )
        encoded = tokenizer(
            formatted_prompt,
            add_special_tokens=False,
            return_tensors="pt",
        )
        encoded = {name: value.to("cuda") for name, value in encoded.items()}
        prompt_token_ids = tuple(int(value) for value in encoded["input_ids"][0].tolist())
        records = []

        for spec in specs:
            seed = int(spec["seed"])
            set_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(
                    **encoded,
                    do_sample=bool(generation["do_sample"]),
                    temperature=float(generation["temperature"]),
                    top_p=float(generation["top_p"]),
                    top_k=int(generation["top_k"]),
                    max_new_tokens=int(generation["max_new_tokens"]),
                    return_dict_in_generate=True,
                    output_logits=True,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            generation_seconds = time.perf_counter() - started
            peak_memory = int(torch.cuda.max_memory_allocated())

            generated = output.sequences[0, len(prompt_token_ids) :].tolist()
            generated_token_ids = [int(value) for value in generated]
            token_logprobs = _chosen_logprobs(
                torch, tuple(output.logits), generated_token_ids
            )
            generated_text = tokenizer.decode(
                generated_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            if generated_token_ids and generated_token_ids[-1] in eos_ids:
                finish_reason = "eos_token"
            elif len(generated_token_ids) >= int(generation["max_new_tokens"]):
                finish_reason = "max_new_tokens"
            else:
                finish_reason = "stopped_other"

            record = RawGenerationRecord(
                schema_version=1,
                run_id=str(manifest["run_id"]),
                solution_id=str(spec["solution_id"]),
                problem_id=problem_id,
                domain=problem.domain,
                model_id=str(model_settings["model_id"]),
                model_revision=revision,
                model_dtype=dtype_name,
                thinking=bool(model_settings["thinking"]),
                sample_index=int(spec["sample_index"]),
                seed=seed,
                generation_settings={
                    key: generation[key]
                    for key in [
                        "do_sample",
                        "temperature",
                        "top_p",
                        "top_k",
                        "max_new_tokens",
                    ]
                },
                user_prompt=user_prompt,
                formatted_prompt=formatted_prompt,
                prompt_token_ids=prompt_token_ids,
                generated_token_ids=tuple(generated_token_ids),
                generated_text=generated_text,
                generation_token_logprobs=token_logprobs,
                finish_reason=finish_reason,
                truncated=finish_reason == "max_new_tokens",
                generation_seconds=generation_seconds,
                peak_gpu_memory_bytes=peak_memory,
                environment=environment,
            )
            records.append(record)
            del output
            torch.cuda.empty_cache()

        write_jsonl_atomic(shard_path, (record.to_dict() for record in records))
        print(f"Wrote {len(records)} raw records: {shard_path}")
