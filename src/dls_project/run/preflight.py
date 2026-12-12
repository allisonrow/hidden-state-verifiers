"""Prepare and check the GPU environment for a run.

This module deliberately does not load model weights. Its job is to fail early
when the uploaded code, frozen inputs, GPU, tokenizer, or model metadata are
not the versions the run expects.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

from dls_project.io import read_jsonl, write_json_atomic
from dls_project.prompts import render_prompt
from dls_project.records import ProblemRecord


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = yaml.safe_load(source)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML object")
    return value


def _stable_seed(base: int, problem_id: str, sample_index: int) -> int:
    payload = f"{base}|{problem_id}|{sample_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % (2**31)


def _solution_id(run_id: str, problem_id: str, sample_index: int) -> str:
    payload = f"{run_id}|{problem_id}|{sample_index}".encode("utf-8")
    suffix = hashlib.sha256(payload).hexdigest()[:16]
    return f"{run_id}:{sample_index:02d}:{suffix}"


def _project_tree_sha256(project_root: Path) -> str:
    """Hash the uploaded implementation files that can affect the run."""

    paths: list[Path] = []
    for relative in [
        Path("pyproject.toml"),
        Path("requirements-gpu.txt"),
    ]:
        path = project_root / relative
        if path.is_file():
            paths.append(path)
    for directory in ["src", "configs"]:
        root = project_root / directory
        if root.exists():
            paths.extend(
                path
                for path in root.rglob("*")
                if path.is_file()
                and "__pycache__" not in path.parts
                and not any(part.endswith(".egg-info") for part in path.parts)
                and path.suffix != ".pyc"
            )

    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(project_root).as_posix()):
        relative = path.relative_to(project_root).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


SMOKE_PURPOSE = "engineering_smoke_test_not_hypothesis_test"
STAGE2_PURPOSE = "stage2_difficulty_and_resource_pilot_not_hypothesis_test"
MAIN_PURPOSE = "main_study_verifier_data"


def select_main_assignment(
    problems: list[ProblemRecord], frozen_manifest_path: Path, selection: Any
) -> list[ProblemRecord]:
    """Select main-study problems from the frozen assignment file.

    ``selection`` is ``{sets: [...], blocks: [...], shared_panel_only: bool}``.
    A problem is selected when it belongs to any named set; ``blocks`` keeps
    only the named Qwen3-1.7B thinking blocks, and ``shared_panel_only`` keeps
    only shared-panel problems. The assignment file must match the frozen
    manifest's hash, and the result keeps the frozen problem-list order.
    """

    if not isinstance(selection, Mapping) or not selection.get("sets"):
        raise ValueError("main_assignment requires an assignment with at least one set")
    unknown = set(selection) - {"sets", "blocks", "shared_panel_only"}
    if unknown:
        raise ValueError(f"unknown assignment keys: {sorted(unknown)}")
    path = frozen_manifest_path.parent / "assignments.jsonl"
    expected = _load_json(frozen_manifest_path).get("files", {}).get(path.name)
    if expected is None or _sha256(path) != expected:
        raise ValueError("main-study assignment file hash does not match its manifest")
    entries = {row["problem_id"]: row for row in read_jsonl(path)}
    sets = set(selection["sets"])
    known_sets = {tag for entry in entries.values() for tag in entry["sets"]}
    if sets - known_sets:
        raise ValueError(f"unknown assignment sets: {sorted(sets - known_sets)}")
    blocks = selection.get("blocks")
    chosen = []
    for problem in problems:
        entry = entries.get(problem.problem_id)
        if entry is None or not sets & set(entry["sets"]):
            continue
        if blocks is not None and entry["thinking_block"] not in set(blocks):
            continue
        if selection.get("shared_panel_only") and not entry["shared_panel"]:
            continue
        chosen.append(problem)
    if not chosen:
        raise ValueError(f"the assignment selected no problems: {dict(selection)}")
    return chosen


def _attribute_count(problem: ProblemRecord) -> int:
    return len(problem.answer_columns)


def select_frozen_groups(problems: list[ProblemRecord], groups: Any) -> list[ProblemRecord]:
    """Select fixed groups of the frozen pilot list, keeping frozen order.

    A MATH group is ``{domain: math, level: L, count: C, skip: S}``: the
    problems at level L in frozen order, skipping the first S and taking C.
    A ZebraLogic group is ``{domain: zebra, houses: H, per_attribute: C, skip: S}``:
    for each attribute count, the puzzles with H houses in frozen order,
    skipping S and taking C. A group that has too few problems is an error.
    """

    if not isinstance(groups, list) or not groups:
        raise ValueError("frozen_groups requires a non-empty problem_groups list")
    chosen: set[str] = set()
    for group in groups:
        skip = int(group.get("skip", 0))
        if group.get("domain") == "math":
            pool = [p for p in problems if p.domain == "math" and p.difficulty == int(group["level"])]
            count = int(group["count"])
            picked = pool[skip : skip + count]
            if len(picked) != count:
                raise ValueError(f"MATH level {group['level']} has too few problems for {group}")
        elif group.get("domain") == "zebra":
            houses = int(group["houses"])
            count = int(group["per_attribute"])
            pool = [p for p in problems if p.domain == "zebra" and p.num_houses == houses]
            picked = []
            for attributes in sorted({_attribute_count(p) for p in pool}):
                matching = [p for p in pool if _attribute_count(p) == attributes]
                take = matching[skip : skip + count]
                if len(take) != count:
                    raise ValueError(f"ZebraLogic {houses}x{attributes} has too few puzzles for {group}")
                picked.extend(take)
        else:
            raise ValueError(f"unknown problem group: {group}")
        ids = {p.problem_id for p in picked}
        if ids & chosen:
            raise ValueError(f"problem groups overlap: {group}")
        chosen |= ids
    return [p for p in problems if p.problem_id in chosen]


def prepare_smoke_manifest(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
) -> dict[str, Any]:
    """Validate frozen inputs and expand the selected problems into solutions.

    Smoke configs name four problems with two samples each. Stage 2 configs use
    every frozen pilot problem in its frozen order.
    """

    config = _load_yaml(config_path)
    if config.get("schema_version") != 1:
        raise ValueError("Stage 1 config must use schema_version 1")
    for key in [
        "run_id",
        "purpose",
        "model",
        "generation",
        "problem_ids",
    ]:
        if key not in config:
            raise ValueError(f"Stage 1 config is missing {key!r}")
    # The original path replays saved tokens; the capture path records states
    # during generation. A run uses exactly one of them.
    state_methods = [key for key in ["replay", "capture"] if key in config]
    if len(state_methods) != 1:
        raise ValueError("Stage 1 config must contain exactly one of 'replay' or 'capture'")
    state_method = state_methods[0]

    frozen_manifest = _load_json(frozen_manifest_path)
    expected_problem_hash = frozen_manifest.get("files", {}).get(
        problem_path.name
    )
    actual_problem_hash = _sha256(problem_path)
    if expected_problem_hash != actual_problem_hash:
        raise ValueError("frozen problem list hash does not match its manifest")

    problems = [ProblemRecord.from_dict(row) for row in read_jsonl(problem_path)]
    by_id = {problem.problem_id: problem for problem in problems}
    generation = config["generation"]
    samples_per_problem = int(generation["samples_per_problem"])
    purpose = config["purpose"]
    if purpose == SMOKE_PURPOSE:
        selected_ids = list(config["problem_ids"])
        if len(selected_ids) != 4 or len(set(selected_ids)) != 4:
            raise ValueError("the Stage 1 smoke test requires four unique problem IDs")
        missing = sorted(set(selected_ids) - set(by_id))
        if missing:
            raise ValueError(f"smoke-test problem IDs are not frozen: {missing}")
        selected = [by_id[problem_id] for problem_id in selected_ids]
        domains = [problem.domain for problem in selected]
        if domains.count("math") != 2 or domains.count("zebra") != 2:
            raise ValueError("the smoke test requires two MATH and two ZebraLogic problems")
        # A batched smoke needs a full batch per problem; others use two.
        batch = (config.get("capture") or {}).get("batch_solutions")
        if samples_per_problem != (batch if batch is not None else 2):
            raise ValueError(
                "the Stage 1 smoke test requires two samples per problem, "
                "or one full batch per problem when capture.batch_solutions is set"
            )
    elif purpose == STAGE2_PURPOSE:
        # Stage 2 uses the whole frozen pilot list, or fixed groups of it, in
        # frozen order.
        if "capture" not in config:
            raise ValueError("Stage 2 configs must use the capture path")
        if config["problem_ids"] == "all_frozen":
            selected = problems
        elif config["problem_ids"] == "frozen_groups":
            selected = select_frozen_groups(problems, config.get("problem_groups"))
        else:
            raise ValueError("Stage 2 configs must set problem_ids to 'all_frozen' or 'frozen_groups'")
        if samples_per_problem < 1:
            raise ValueError("samples_per_problem must be positive")
    elif purpose == MAIN_PURPOSE:
        if "capture" not in config:
            raise ValueError("main-study configs must use the capture path")
        if config["problem_ids"] != "main_assignment":
            raise ValueError("main-study configs must set problem_ids to 'main_assignment'")
        if any(problem.pilot_only for problem in problems):
            raise ValueError("main-study configs cannot read the pilot problem list")
        selected = select_main_assignment(problems, frozen_manifest_path, config.get("assignment"))
        if samples_per_problem < 1:
            raise ValueError("samples_per_problem must be positive")
    else:
        raise ValueError(f"unknown run purpose: {purpose!r}")
    seed_base = int(generation["seed_base"])
    # A later run can add more solutions (sample_index_start). Seeds depend
    # only on the problem and sample index, so a later run never reuses a
    # seed. The same seed does not guarantee the same tokens, because vLLM's
    # batch composition can change rounding, so candidates are generated once.
    start = int(generation.get("sample_index_start", 0))
    if start < 0:
        raise ValueError("sample_index_start cannot be negative")

    solutions = []
    for problem in selected:
        for sample_index in range(start, start + samples_per_problem):
            solutions.append(
                {
                    "solution_id": _solution_id(
                        str(config["run_id"]), problem.problem_id, sample_index
                    ),
                    "problem_id": problem.problem_id,
                    "sample_index": sample_index,
                    "seed": _stable_seed(
                        seed_base, problem.problem_id, sample_index
                    ),
                }
            )

    if "problem_groups" in config and config["problem_ids"] != "frozen_groups":
        raise ValueError("problem_groups requires problem_ids: frozen_groups")
    timing_ids = config.get("timing_subset_problem_ids")
    if timing_ids is not None:
        selected_set = {problem.problem_id for problem in selected}
        if len(set(timing_ids)) != len(timing_ids) or not set(timing_ids) <= selected_set:
            raise ValueError("timing_subset_problem_ids must be unique selected problems")

    manifest = {
        "schema_version": 1,
        "run_id": config["run_id"],
        "purpose": config["purpose"],
        "model": dict(config["model"]),
        "generation": dict(generation),
        state_method: dict(config[state_method]),
        "frozen_inputs": {
            "problem_list_sha256": actual_problem_hash,
            "problem_ids_sha256": frozen_manifest.get("problem_ids_sha256"),
        },
        "problems": [
            {
                "problem_id": problem.problem_id,
                "domain": problem.domain,
                "group": (
                    problem.difficulty
                    if problem.domain == "math"
                    else problem.puzzle_size
                ),
                "content_sha256": problem.content_sha256,
            }
            for problem in selected
        ],
        "solutions": solutions,
    }
    if timing_ids is not None:
        manifest["timing_subset_problem_ids"] = list(timing_ids)
    if config["problem_ids"] == "frozen_groups":
        manifest["problem_groups"] = [dict(group) for group in config["problem_groups"]]
    if config["problem_ids"] == "main_assignment":
        manifest["assignment"] = dict(config["assignment"])
        manifest["frozen_inputs"]["assignments_sha256"] = frozen_manifest["files"]["assignments.jsonl"]
    return manifest


def frozen_inputs_for(config_path: Path) -> tuple[Path, Path, Path] | None:
    """The problem list, frozen manifest, and answer key a config names with
    ``frozen_inputs_dir``, relative to the project root, or None."""

    config = _load_yaml(config_path)
    directory = config.get("frozen_inputs_dir")
    if directory is None:
        return None
    root = Path(directory)
    if not root.is_absolute():
        # Configs live in configs/ or configs/<group>/ under the project root.
        project = next(
            (parent for parent in config_path.resolve().parents if (parent / "pyproject.toml").exists()),
            Path.cwd(),
        )
        root = project / root
    return root / "problem-list.jsonl", root / "manifest.json", root / "answer-key.jsonl"


def _memory_info() -> dict[str, int] | None:
    """Total and available RAM in bytes, from /proc/meminfo where present."""

    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    values = {}
    for line in path.read_text().splitlines():
        name, _, rest = line.partition(":")
        if name in {"MemTotal", "MemAvailable"}:
            values[name] = int(rest.split()[0]) * 1024
    return {"total_bytes": values.get("MemTotal"), "available_bytes": values.get("MemAvailable")}


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi() -> dict[str, str] | None:
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    first_line = result.stdout.strip().splitlines()[0]
    name, driver, memory_mib = [part.strip() for part in first_line.split(",", 2)]
    return {"name": name, "driver_version": driver, "memory_mib": memory_mib}


def _resolve_model_revision(model_id: str, requested_revision: str) -> str:
    """Resolve and verify the exact Hub commit before loading model metadata."""

    from huggingface_hub import resolve_revision

    if re.fullmatch(r"[0-9a-f]{40}", requested_revision) is None:
        raise ValueError("the model revision must be a full 40-character commit hash")
    resolved = str(
        resolve_revision(model_id, revision=requested_revision).resolved
    )
    if resolved != requested_revision:
        raise ValueError(
            "the Hugging Face Hub resolved the requested model revision "
            f"to {resolved}, not {requested_revision}"
        )
    return resolved


def _model_metadata_check(
    run_manifest: Mapping[str, Any], problems: Mapping[str, ProblemRecord]
) -> dict[str, Any]:
    from transformers import AutoConfig, AutoTokenizer

    model_settings = run_manifest["model"]
    model_id = str(model_settings["model_id"])
    revision = str(model_settings["revision"])
    resolved_revision = _resolve_model_revision(model_id, revision)
    model_config = AutoConfig.from_pretrained(
        model_id, revision=resolved_revision, trust_remote_code=False
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=resolved_revision,
        trust_remote_code=False,
        use_fast=True,
    )

    if model_config.model_type != "qwen3":
        raise ValueError(f"expected model_type 'qwen3', got {model_config.model_type!r}")
    if model_config.num_hidden_layers != int(
        model_settings["expected_num_hidden_layers"]
    ):
        raise ValueError("model layer count differs from the smoke-test config")
    if model_config.hidden_size != int(model_settings["expected_hidden_size"]):
        raise ValueError("model hidden size differs from the smoke-test config")

    prompt_token_counts: dict[str, int] = {}
    formatted_prompt_hashes: dict[str, str] = {}
    for problem_spec in run_manifest["problems"]:
        problem = problems[str(problem_spec["problem_id"])]
        user_message = render_prompt(problem)
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(model_settings["thinking"]),
        )
        token_ids = tokenizer(formatted, add_special_tokens=False)["input_ids"]
        prompt_token_counts[problem.problem_id] = len(token_ids)
        formatted_prompt_hashes[problem.problem_id] = hashlib.sha256(
            formatted.encode("utf-8")
        ).hexdigest()

    return {
        "model_type": model_config.model_type,
        "num_hidden_layers": model_config.num_hidden_layers,
        "hidden_size": model_config.hidden_size,
        "vocab_size": model_config.vocab_size,
        "requested_revision": revision,
        "resolved_repository_revision": resolved_revision,
        "resolved_config_revision": resolved_revision,
        "resolved_tokenizer_revision": resolved_revision,
        "prompt_token_counts": prompt_token_counts,
        "formatted_prompt_sha256": formatted_prompt_hashes,
    }


def collect_preflight(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    output_dir: Path,
    *,
    require_gpu: bool = True,
    check_model_metadata: bool = True,
) -> dict[str, Any]:
    """Write run and environment manifests, then fail if a required check fails."""

    run_manifest = prepare_smoke_manifest(
        config_path, problem_path, frozen_manifest_path
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "run-manifest.json", run_manifest)

    project_root = config_path.resolve().parent.parent
    disk = shutil.disk_usage(output_dir)
    report: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_manifest["run_id"],
        "status": "checking",
        "code_sha256": _project_tree_sha256(project_root),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: _package_version(name)
                for name in [
                    "dls-project",
                    "torch",
                    "transformers",
                    "huggingface-hub",
                    "accelerate",
                    "safetensors",
                    "datasets",
                    "math-verify",
                    "nvidia-ml-py",
                    "numpy",
                    "vllm",
                ]
            },
        },
        "memory": _memory_info(),
        "storage": {
            "output_directory": str(output_dir.resolve()),
            "free_bytes": disk.free,
            "total_bytes": disk.total,
        },
        "gpu": None,
        "model_metadata": None,
        "development_overrides": {
            "gpu_requirement_disabled": not require_gpu,
            "model_metadata_check_disabled": not check_model_metadata,
        },
        "warnings": [],
        "errors": [],
    }

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        report["environment"]["torch_cuda_version"] = torch.version.cuda
        report["gpu"] = {
            "cuda_available": cuda_available,
            "device_count": torch.cuda.device_count(),
            "nvidia_smi": _nvidia_smi(),
        }
        if cuda_available:
            properties = torch.cuda.get_device_properties(0)
            report["gpu"].update(
                {
                    "device_name": properties.name,
                    "total_memory_bytes": properties.total_memory,
                    "compute_capability": [properties.major, properties.minor],
                    "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                }
            )
        elif require_gpu:
            report["errors"].append("CUDA GPU is required but not available")
    except Exception as error:
        message = f"PyTorch/GPU check failed: {error}"
        if require_gpu:
            report["errors"].append(message)
        else:
            report["warnings"].append(message)

    if check_model_metadata:
        try:
            problem_records = {
                problem.problem_id: problem
                for problem in (
                    ProblemRecord.from_dict(row) for row in read_jsonl(problem_path)
                )
            }
            report["model_metadata"] = _model_metadata_check(
                run_manifest, problem_records
            )
        except Exception as error:
            report["errors"].append(
                f"model metadata/tokenizer check failed: {type(error).__name__}: {error}"
            )

    if report["errors"]:
        report["status"] = "failed"
    elif not require_gpu or not check_model_metadata:
        report["status"] = "passed_with_development_overrides"
    else:
        report["status"] = "passed"
    write_json_atomic(output_dir / "preflight.json", report)
    if report["errors"]:
        raise RuntimeError("; ".join(report["errors"]))
    return report
