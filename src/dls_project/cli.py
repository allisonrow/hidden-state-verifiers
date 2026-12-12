"""Command-line entry points for the study's stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from dls_project.data.selection import select_math_problems, select_zebra_problems
from dls_project.data.sources import load_math_records, load_zebra_records, split_pairs
from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dls_project.prompts import render_prompt
from dls_project.records import ProblemRecord, ReferenceRecord
from dls_project.run.bundle import build_bundle
from dls_project.run.capture_run import (
    capture_stage1_run,
    check_stage1_capture,
    generate_batches_without_capture,
)
from dls_project.run.generate import generate_stage1_smoke
from dls_project.run.preflight import collect_preflight, prepare_smoke_manifest
from dls_project.run.replay import replay_stage1_smoke
from dls_project.run.score import score_stage1_raw
from dls_project.run.validate import validate_stage1_capture, validate_stage1_smoke
from dls_project.run.vllm_run import (
    StreamJob,
    state_pass_run,
    stream_check,
    vllm_dry_run,
    vllm_generate_run,
    vllm_generate_stream,
)
from dls_project.score.math import parse_math_reference
from dls_project.score.zebra import reference_to_grid


DEFAULT_CONFIG = Path("configs/pilot/pilot.yaml")
DEFAULT_OUTPUT_DIR = Path("artifacts/pilot/candidate")
DEFAULT_FROZEN_DIR = Path("artifacts/pilot/frozen")
DEFAULT_CACHE_DIR = Path(".cache/huggingface")
DEFAULT_STAGE1_CONFIG = Path("configs/pilot/stage1-smoke.yaml")
DEFAULT_STAGE1_OUTPUT_DIR = Path("artifacts/stage1/smoke")
DEFAULT_STAGE1_RUN_DIR = DEFAULT_STAGE1_OUTPUT_DIR / "model-run"
DEFAULT_BUNDLE = Path("artifacts/bundle/dls-project.zip")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = yaml.safe_load(source)
    if not isinstance(value, dict):
        raise ValueError("pilot config must contain a YAML object")
    for required in ["schema_version", "seed", "sources", "selection"]:
        if required not in value:
            raise ValueError(f"pilot config is missing {required!r}")
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_records(
    problems: Iterable[ProblemRecord],
    references: Iterable[ReferenceRecord],
) -> tuple[list[ProblemRecord], list[ReferenceRecord]]:
    problem_list = list(problems)
    reference_list = list(references)
    problem_ids = [problem.problem_id for problem in problem_list]
    reference_ids = [reference.problem_id for reference in reference_list]
    if len(problem_ids) != len(set(problem_ids)):
        raise ValueError("problem list contains duplicate problem IDs")
    if len(reference_ids) != len(set(reference_ids)):
        raise ValueError("answer key contains duplicate problem IDs")
    if set(problem_ids) != set(reference_ids):
        raise ValueError("problem list and answer key do not contain the same IDs")
    if len({problem.content_sha256 for problem in problem_list}) != len(problem_list):
        raise ValueError("problem list contains duplicate problem text")
    reference_by_id = {reference.problem_id: reference for reference in reference_list}
    for problem in problem_list:
        reference = reference_by_id[problem.problem_id]
        if reference.domain != problem.domain:
            raise ValueError(f"domain mismatch for {problem.problem_id}")
        if not problem.pilot_only:
            raise ValueError(f"pilot record {problem.problem_id} is not marked pilot_only")
        prompt = render_prompt(problem)
        if "<final_answer>" not in prompt or "</final_answer>" not in prompt:
            raise ValueError(f"prompt lacks final-answer tags for {problem.problem_id}")
        if problem.domain == "math":
            if not isinstance(reference.reference, str) or not parse_math_reference(
                reference.reference
            ):
                raise ValueError(f"MATH reference did not parse for {problem.problem_id}")
        else:
            if not isinstance(reference.reference, dict):
                raise ValueError(f"ZebraLogic reference is not an object for {problem.problem_id}")
            grid = reference_to_grid(reference.reference)
            if len(grid) != problem.num_houses:
                raise ValueError(f"ZebraLogic house count differs for {problem.problem_id}")
            if any(tuple(row) != problem.answer_columns for row in grid.values()):
                raise ValueError(f"ZebraLogic columns differ for {problem.problem_id}")
    return problem_list, reference_list


def _selection_summary(
    config: Mapping[str, Any],
    problems: list[ProblemRecord],
    source_exclusions: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "selection_seed": config["seed"],
        "sources": config["sources"],
        "source_exclusions": source_exclusions,
        "math_input_representation": (
            "dataset problem text as stored, including Asymptote source"
        ),
        "total_problems": len(problems),
        "by_domain": dict(sorted(Counter(p.domain for p in problems).items())),
        "math_by_subject": dict(
            sorted(Counter(p.subject for p in problems if p.domain == "math").items())
        ),
        "math_by_difficulty": {
            str(key): value
            for key, value in sorted(
                Counter(p.difficulty for p in problems if p.domain == "math").items()
            )
        },
        "zebra_by_size": dict(
            sorted(
                Counter(p.puzzle_size for p in problems if p.domain == "zebra").items()
            )
        ),
    }


def build_pilot_list(config_path: Path, output_dir: Path, cache_dir: Path) -> None:
    os.environ.setdefault("HF_HOME", str(cache_dir.resolve()))
    config = _load_config(config_path)
    math_load = load_math_records(config["sources"]["math"])
    zebra_load = load_zebra_records(config["sources"]["zebra"])
    selected = [
        *select_math_problems(
            math_load.pairs,
            total=int(config["selection"]["math_total"]),
            seed=int(config["seed"]),
        ),
        *select_zebra_problems(
            zebra_load.pairs,
            per_size=int(config["selection"]["zebra_per_size"]),
            seed=int(config["seed"]),
        ),
    ]
    selected.sort(key=lambda pair: pair[0].problem_id)
    problems, references = split_pairs(selected)
    problems, references = _validate_records(problems, references)

    problem_path = output_dir / "problem-list.candidate.jsonl"
    reference_path = output_dir / "answer-key.candidate.jsonl"
    summary_path = output_dir / "selection-summary.candidate.json"
    write_jsonl_atomic(problem_path, (problem.to_dict() for problem in problems))
    write_jsonl_atomic(
        reference_path, (reference.to_dict() for reference in references)
    )
    summary = _selection_summary(
        config,
        problems,
        [*math_load.exclusions, *zebra_load.exclusions],
    )
    summary["files"] = {
        problem_path.name: _file_sha256(problem_path),
        reference_path.name: _file_sha256(reference_path),
    }
    write_json_atomic(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def validate_pilot_list(problem_path: Path, reference_path: Path) -> None:
    problems = [ProblemRecord.from_dict(row) for row in read_jsonl(problem_path)]
    references = [
        ReferenceRecord.from_dict(row) for row in read_jsonl(reference_path)
    ]
    problems, references = _validate_records(problems, references)
    print(
        f"Validated {len(problems)} problems and {len(references)} matching references."
    )


def freeze_pilot_list(
    config_path: Path, candidate_dir: Path, frozen_dir: Path
) -> None:
    """Copy reviewed candidate records to hash-checked canonical files.

    The manifest is written last. Repeating the command is safe when the
    frozen files still match; a later candidate change cannot silently replace
    the canonical pilot files.
    """

    candidate_problem_path = candidate_dir / "problem-list.candidate.jsonl"
    candidate_reference_path = candidate_dir / "answer-key.candidate.jsonl"
    candidate_summary_path = candidate_dir / "selection-summary.candidate.json"
    with candidate_summary_path.open(encoding="utf-8") as source:
        candidate_summary = json.load(source)
    if not isinstance(candidate_summary, dict):
        raise ValueError("candidate selection summary must be a JSON object")

    candidate_hashes = {
        candidate_problem_path.name: _file_sha256(candidate_problem_path),
        candidate_reference_path.name: _file_sha256(candidate_reference_path),
    }
    if candidate_summary.get("files") != candidate_hashes:
        raise ValueError(
            "candidate files do not match the hashes in the selection summary"
        )

    problems = [
        ProblemRecord.from_dict(row) for row in read_jsonl(candidate_problem_path)
    ]
    references = [
        ReferenceRecord.from_dict(row)
        for row in read_jsonl(candidate_reference_path)
    ]
    problems, references = _validate_records(problems, references)

    frozen_problem_path = frozen_dir / "problem-list.jsonl"
    frozen_reference_path = frozen_dir / "answer-key.jsonl"
    frozen_manifest_path = frozen_dir / "manifest.json"
    config_hash = _file_sha256(config_path)

    if frozen_manifest_path.exists():
        with frozen_manifest_path.open(encoding="utf-8") as source:
            existing_manifest = json.load(source)
        existing_files = existing_manifest.get("files", {})
        actual_frozen_hashes = {
            frozen_problem_path.name: _file_sha256(frozen_problem_path),
            frozen_reference_path.name: _file_sha256(frozen_reference_path),
        }
        if (
            existing_manifest.get("source_candidate_files") == candidate_hashes
            and existing_manifest.get("config_sha256") == config_hash
            and existing_files == actual_frozen_hashes
        ):
            print("Pilot list is already frozen and its hashes still match.")
            return
        raise ValueError(
            "a different or damaged frozen pilot already exists; do not overwrite it"
        )

    write_jsonl_atomic(
        frozen_problem_path, (problem.to_dict() for problem in problems)
    )
    write_jsonl_atomic(
        frozen_reference_path, (reference.to_dict() for reference in references)
    )
    problem_ids_text = "\n".join(problem.problem_id for problem in problems) + "\n"
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "problem_count": len(problems),
        "config_sha256": config_hash,
        "selection_summary_sha256": _file_sha256(candidate_summary_path),
        "problem_ids_sha256": hashlib.sha256(
            problem_ids_text.encode("utf-8")
        ).hexdigest(),
        "source_candidate_files": candidate_hashes,
        "files": {
            frozen_problem_path.name: _file_sha256(frozen_problem_path),
            frozen_reference_path.name: _file_sha256(frozen_reference_path),
        },
        "decisions": {
            "math_input": (
                "dataset problem text as stored, including Asymptote source"
            ),
            "format_violations": (
                "score the recovered answer and record compliance separately"
            ),
            "zebra_correctness": "exact complete grid",
        },
        "diagnostic_subsets": {
            "math_contains_asymptote": [
                problem.problem_id
                for problem in problems
                if problem.domain == "math"
                and "[asy]" in problem.problem_text.casefold()
            ]
        },
    }
    write_json_atomic(frozen_manifest_path, manifest)
    print(f"Frozen {len(problems)} pilot problems in {frozen_dir}.")


def show_prompt(problem_path: Path, problem_id: str) -> None:
    for row in read_jsonl(problem_path):
        problem = ProblemRecord.from_dict(row)
        if problem.problem_id == problem_id:
            print(render_prompt(problem))
            return
    raise ValueError(f"problem ID not found: {problem_id}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dls-project",
        description="Build inputs, generate candidates, read states, and score them for the Qwen3 study.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser(
        "build-pilot-list", help="download pinned datasets and select candidate problems"
    )
    build.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    build.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    build.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)

    validate = commands.add_parser(
        "validate-pilot-list", help="check a problem list and answer key"
    )
    validate.add_argument(
        "--problems",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "problem-list.candidate.jsonl",
    )
    validate.add_argument(
        "--answers",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "answer-key.candidate.jsonl",
    )

    freeze = commands.add_parser(
        "freeze-pilot-list",
        help="freeze reviewed candidate files and record their hashes",
    )
    freeze.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    freeze.add_argument("--candidate-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    freeze.add_argument("--output-dir", type=Path, default=DEFAULT_FROZEN_DIR)

    prompt = commands.add_parser(
        "show-prompt", help="render the exact user prompt for one selected problem"
    )
    prompt.add_argument("problem_id")
    prompt.add_argument(
        "--problems",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "problem-list.candidate.jsonl",
    )

    prepare_smoke = commands.add_parser(
        "prepare-stage1-smoke",
        help="validate and expand the frozen four-problem Stage 1 smoke test",
    )
    prepare_smoke.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    prepare_smoke.add_argument(
        "--problems",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "problem-list.jsonl",
    )
    prepare_smoke.add_argument(
        "--frozen-manifest",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "manifest.json",
    )
    prepare_smoke.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_STAGE1_OUTPUT_DIR / "prepared-run-manifest.json",
    )

    bundle = commands.add_parser(
        "build-bundle",
        help="create a minimal deterministic ZIP for upload to a GPU session",
    )
    bundle.add_argument("--project-root", type=Path, default=Path("."))
    bundle.add_argument("--output", type=Path, default=DEFAULT_BUNDLE)

    preflight = commands.add_parser(
        "stage1-preflight",
        help="check the GPU, packages, model metadata, tokenizer, and frozen inputs",
    )
    preflight.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    preflight.add_argument(
        "--problems",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "problem-list.jsonl",
    )
    preflight.add_argument(
        "--frozen-manifest",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "manifest.json",
    )
    preflight.add_argument(
        "--output-dir", type=Path, default=DEFAULT_STAGE1_OUTPUT_DIR
    )
    preflight.add_argument(
        "--allow-cpu",
        action="store_true",
        help="development only: do not fail when CUDA is unavailable",
    )
    preflight.add_argument(
        "--skip-model-metadata",
        action="store_true",
        help="development only: skip Hugging Face config and tokenizer checks",
    )

    generate = commands.add_parser(
        "stage1-generate",
        help="generate the eight raw Qwen3 smoke-test solutions on a CUDA GPU",
    )
    generate.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    generate.add_argument(
        "--problems",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "problem-list.jsonl",
    )
    generate.add_argument(
        "--frozen-manifest",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "manifest.json",
    )
    generate.add_argument(
        "--preflight-dir",
        type=Path,
        default=DEFAULT_STAGE1_OUTPUT_DIR,
    )
    generate.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR)
    generate.add_argument(
        "--timing-subset",
        action="store_true",
        help="generate only the run manifest's timing_subset_problem_ids, without hooks",
    )

    score = commands.add_parser(
        "stage1-score",
        help="score saved raw smoke-test generations without loading the model",
    )
    score.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR / "raw"
    )
    score.add_argument(
        "--answers",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "answer-key.jsonl",
    )
    score.add_argument(
        "--output-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR / "scores"
    )

    replay = commands.add_parser(
        "stage1-replay",
        help="replay raw solutions, validate hooks, and write feature shards",
    )
    replay.add_argument("--config", type=Path, default=DEFAULT_STAGE1_CONFIG)
    replay.add_argument(
        "--problems",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "problem-list.jsonl",
    )
    replay.add_argument(
        "--frozen-manifest",
        type=Path,
        default=DEFAULT_FROZEN_DIR / "manifest.json",
    )
    replay.add_argument(
        "--preflight-dir",
        type=Path,
        default=DEFAULT_STAGE1_OUTPUT_DIR,
    )
    replay.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR / "raw"
    )
    replay.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR)

    validate_smoke = commands.add_parser(
        "stage1-validate",
        help="validate completed smoke shards and write a manual-review summary",
    )
    validate_smoke.add_argument(
        "--run-manifest",
        type=Path,
        default=DEFAULT_STAGE1_OUTPUT_DIR / "run-manifest.json",
    )
    validate_smoke.add_argument(
        "--run-dir", type=Path, default=DEFAULT_STAGE1_RUN_DIR
    )
    validate_smoke.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_STAGE1_RUN_DIR / "validation-summary.json",
    )

    def add_gated_run_arguments(command: argparse.ArgumentParser) -> None:
        command.add_argument("--config", type=Path, required=True)
        command.add_argument(
            "--problems", type=Path, default=DEFAULT_FROZEN_DIR / "problem-list.jsonl"
        )
        command.add_argument(
            "--frozen-manifest", type=Path, default=DEFAULT_FROZEN_DIR / "manifest.json"
        )
        command.add_argument("--preflight-dir", type=Path, required=True)

    capture = commands.add_parser(
        "stage1-capture",
        help="generate solutions while recording and summarizing internal states",
    )
    add_gated_run_arguments(capture)
    capture.add_argument("--output-dir", type=Path, required=True)
    capture.add_argument(
        "--time-budget-seconds",
        type=float,
        default=None,
        help="stop after the problem that exhausts this budget",
    )
    capture.add_argument(
        "--skip-shards",
        type=Path,
        default=None,
        help="JSON list of shard names (such as part-0003) already completed elsewhere",
    )
    capture.add_argument(
        "--status-output",
        type=Path,
        default=None,
        help="write completed and remaining problem counts to this JSON file",
    )

    vllm_generate = commands.add_parser(
        "stage2-vllm-generate",
        help="generate solutions with vLLM in resumable chunks (separate-pass configs)",
    )
    add_gated_run_arguments(vllm_generate)
    vllm_generate.add_argument("--output-dir", type=Path, required=True)
    vllm_generate.add_argument("--time-budget-seconds", type=float, default=None)
    vllm_generate.add_argument("--abort-after-seconds", type=float, default=None,
                               help="drop unfinished solutions at this time, even inside the grace period")
    vllm_generate.add_argument("--skip-shards", type=Path, default=None)
    vllm_generate.add_argument("--status-output", type=Path, default=None)
    vllm_generate.add_argument("--pause-file", type=Path, default=None,
                               help="start no new problem once this file exists")
    vllm_generate.add_argument(
        "--first-chunk-only",
        action="store_true",
        help="generate only the first chunk, so it can be checked before the rest",
    )
    vllm_generate.add_argument(
        "--group",
        default="0/1",
        help="K/N: generate the K-th of N interleaved shares of the work, one per GPU",
    )

    vllm_stream = commands.add_parser(
        "stage3-vllm-stream",
        help="generate several runs in order on one vLLM engine, each into its own folder",
    )
    vllm_stream.add_argument(
        "--spec", type=Path, required=True,
        help="JSON list of runs in order, each with config, preflight_dir, output_dir, and skip_shards",
    )
    vllm_stream.add_argument("--time-budget-seconds", type=float, default=None)
    vllm_stream.add_argument("--abort-after-seconds", type=float, default=None,
                             help="drop unfinished solutions at this time, even inside the grace period")
    vllm_stream.add_argument("--status-output", type=Path, default=None)
    vllm_stream.add_argument("--pause-file", type=Path, default=None,
                             help="start no new problem once this file exists")
    vllm_stream.add_argument(
        "--group",
        default="0/1",
        help="K/N: generate the K-th of N interleaved shares of each run, one per GPU",
    )

    check_stream = commands.add_parser(
        "stage3-check-stream",
        help="check without a GPU that runs can share one engine in a stream",
    )
    check_stream.add_argument("--stream-config", type=Path, action="append", required=True)
    check_stream.add_argument("--output", type=Path, required=True)

    vllm_dry = commands.add_parser(
        "stage2-vllm-dry-run",
        help="check tokenizer, prompts, and vLLM settings for a run without a GPU",
    )
    vllm_dry.add_argument("--config", type=Path, required=True)
    vllm_dry.add_argument("--problems", type=Path, default=DEFAULT_FROZEN_DIR / "problem-list.jsonl")
    vllm_dry.add_argument("--frozen-manifest", type=Path, default=DEFAULT_FROZEN_DIR / "manifest.json")
    vllm_dry.add_argument("--output", type=Path, required=True)

    state_pass = commands.add_parser(
        "stage2-state-pass",
        help="read internal states in one hooked pass per generated solution",
    )
    add_gated_run_arguments(state_pass)
    state_pass.add_argument("--run-dir", type=Path, required=True)
    state_pass.add_argument("--time-budget-seconds", type=float, default=None)
    state_pass.add_argument("--status-output", type=Path, default=None)
    state_pass.add_argument("--pause-file", type=Path, default=None,
                            help="start no new shard once this file exists")
    state_pass.add_argument(
        "--group", default="0/1", help="K/N: read the K-th of N token-balanced shares of the shards"
    )
    state_pass.add_argument(
        "--only-shards", default=None, help="comma-separated shard names, such as part-0003,part-0010"
    )
    state_pass.add_argument(
        "--follow-until",
        type=Path,
        default=None,
        help="keep reading new raw shards until this file exists, then finish the rest",
    )

    check_features = commands.add_parser(
        "stage3-check-features",
        help="check saved feature shapes, values, and token positions for named shards",
    )
    check_features.add_argument("--config", type=Path, required=True)
    check_features.add_argument("--run-dir", type=Path, required=True)
    check_features.add_argument("--shards", required=True, help="comma-separated shard names")
    check_features.add_argument("--output", type=Path, required=True)

    check_capture = commands.add_parser(
        "stage1-check-capture",
        help="replay saved tokens one at a time and compare with captured states",
    )
    add_gated_run_arguments(check_capture)
    check_capture.add_argument("--run-dir", type=Path, required=True)

    validate_capture = commands.add_parser(
        "stage1-validate-capture",
        help="validate a capture-path run and write a manual-review summary",
    )
    validate_capture.add_argument("--run-manifest", type=Path, required=True)
    validate_capture.add_argument("--run-dir", type=Path, required=True)
    validate_capture.add_argument("--output", type=Path, required=True)
    return parser


def _parse_group(text: str) -> tuple[int, int]:
    member, _, members = text.partition("/")
    group = (int(member), int(members))
    if group[1] < 1 or not 0 <= group[0] < group[1]:
        raise ValueError(f"--group must be K/N with 0 <= K < N, got {text}")
    return group


def _use_config_frozen_inputs(args: argparse.Namespace) -> None:
    """Main-study configs name their own frozen inputs. Use them in place of
    the pilot defaults, and refuse an explicit path that disagrees."""

    from dls_project.run.preflight import frozen_inputs_for

    config = getattr(args, "config", None)
    if config is None or not Path(config).exists():
        return
    inputs = frozen_inputs_for(Path(config))
    if inputs is None:
        return
    problems, manifest, _ = inputs
    for name, value, default in [
        ("problems", problems, DEFAULT_FROZEN_DIR / "problem-list.jsonl"),
        ("frozen_manifest", manifest, DEFAULT_FROZEN_DIR / "manifest.json"),
    ]:
        if not hasattr(args, name):
            continue
        current = getattr(args, name)
        if current != default and Path(current).resolve() != value.resolve():
            raise ValueError(f"--{name.replace('_', '-')} disagrees with the config's frozen_inputs_dir")
        setattr(args, name, value)


def _stream_jobs(spec_path: Path) -> list[StreamJob]:
    """Read a stream's runs from its JSON spec. Each config names its frozen
    inputs; a config without them uses the pilot defaults."""

    from dls_project.run.preflight import frozen_inputs_for

    jobs = []
    for item in json.loads(Path(spec_path).read_text(encoding="utf-8")):
        config = Path(item["config"])
        inputs = frozen_inputs_for(config)
        problems, manifest = (inputs[0], inputs[1]) if inputs else (
            DEFAULT_FROZEN_DIR / "problem-list.jsonl", DEFAULT_FROZEN_DIR / "manifest.json")
        skip = frozenset()
        if item.get("skip_shards"):
            skip = frozenset(json.loads(Path(item["skip_shards"]).read_text(encoding="utf-8")))
        jobs.append(StreamJob(config, problems, manifest, Path(item["preflight_dir"]), Path(item["output_dir"]), skip))
    return jobs


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    _use_config_frozen_inputs(args)
    if args.command == "build-pilot-list":
        build_pilot_list(args.config, args.output_dir, args.cache_dir)
    elif args.command == "validate-pilot-list":
        validate_pilot_list(args.problems, args.answers)
    elif args.command == "freeze-pilot-list":
        freeze_pilot_list(args.config, args.candidate_dir, args.output_dir)
    elif args.command == "show-prompt":
        show_prompt(args.problems, args.problem_id)
    elif args.command == "prepare-stage1-smoke":
        manifest = prepare_smoke_manifest(
            args.config, args.problems, args.frozen_manifest
        )
        write_json_atomic(args.output, manifest)
        print(
            f"Prepared {len(manifest['solutions'])} smoke-test solutions in {args.output}."
        )
    elif args.command == "build-bundle":
        report = build_bundle(args.project_root, args.output)
        print(
            f"Built {report['archive']} with {report['file_count']} files; "
            f"SHA-256 {report['archive_sha256']}."
        )
    elif args.command == "stage1-preflight":
        report = collect_preflight(
            args.config,
            args.problems,
            args.frozen_manifest,
            args.output_dir,
            require_gpu=not args.allow_cpu,
            check_model_metadata=not args.skip_model_metadata,
        )
        print(
            f"Stage 1 preflight {report['status']}; details are in {args.output_dir}."
        )
    elif args.command == "stage1-generate":
        only = None
        manifest = prepare_smoke_manifest(args.config, args.problems, args.frozen_manifest)
        if args.timing_subset:
            if "timing_subset_problem_ids" not in manifest:
                raise ValueError("this config has no timing_subset_problem_ids")
            only = frozenset(manifest["timing_subset_problem_ids"])
        # A batched capture config's no-hook baseline must use the same
        # batches and sampler, or its timing would not be comparable.
        generate = (
            generate_batches_without_capture
            if "batch_solutions" in manifest.get("capture", {})
            else generate_stage1_smoke
        )
        generate(
            args.config,
            args.problems,
            args.frozen_manifest,
            args.preflight_dir,
            args.output_dir,
            only_problem_ids=only,
        )
    elif args.command == "stage1-score":
        score_stage1_raw(args.raw_dir, args.answers, args.output_dir)
    elif args.command == "stage1-replay":
        replay_stage1_smoke(
            args.config,
            args.problems,
            args.frozen_manifest,
            args.preflight_dir,
            args.raw_dir,
            args.output_dir,
        )
    elif args.command == "stage1-validate":
        report = validate_stage1_smoke(
            args.run_manifest, args.run_dir, args.output
        )
        print(
            f"Stage 1 records are {report['status']}; summary written to {args.output}."
        )
    elif args.command == "stage1-capture":
        skip = frozenset()
        if args.skip_shards is not None:
            skip = frozenset(json.loads(args.skip_shards.read_text(encoding="utf-8")))
        status = capture_stage1_run(
            args.config,
            args.problems,
            args.frozen_manifest,
            args.preflight_dir,
            args.output_dir,
            time_budget_seconds=args.time_budget_seconds,
            skip_shards=skip,
        )
        if args.status_output is not None:
            write_json_atomic(args.status_output, status)
        print(
            f"Capture run has {status['completed_problems']} of "
            f"{status['total_problems']} problems complete."
        )
    elif args.command == "stage2-vllm-generate":
        skip = frozenset()
        if args.skip_shards is not None:
            skip = frozenset(json.loads(args.skip_shards.read_text(encoding="utf-8")))
        status = vllm_generate_run(
            args.config,
            args.problems,
            args.frozen_manifest,
            args.preflight_dir,
            args.output_dir,
            time_budget_seconds=args.time_budget_seconds,
            abort_after_seconds=args.abort_after_seconds,
            skip_shards=skip,
            first_chunk_only=args.first_chunk_only,
            group=_parse_group(args.group),
            pause_file=args.pause_file,
        )
        if args.status_output is not None:
            write_json_atomic(args.status_output, status)
        print(f"vLLM run has {status['completed_problems']} of {status['total_problems']} problems generated.")
    elif args.command == "stage3-vllm-stream":
        result = vllm_generate_stream(
            _stream_jobs(args.spec),
            time_budget_seconds=args.time_budget_seconds,
            abort_after_seconds=args.abort_after_seconds,
            group=_parse_group(args.group),
            pause_file=args.pause_file,
        )
        if args.status_output is not None:
            write_json_atomic(args.status_output, result)
        print("vLLM stream: " + "; ".join(
            f"{run['run_id']} {run['completed_problems']} of {run['total_problems']}" for run in result["runs"]
        ) + " problems generated.")
    elif args.command == "stage3-check-stream":
        report = stream_check(args.stream_config)
        write_json_atomic(args.output, report)
        print(json.dumps(report["problems"] or "the runs can share one engine"))
        if not report["passed"]:
            raise SystemExit(1)
    elif args.command == "stage2-vllm-dry-run":
        report = vllm_dry_run(args.config, args.problems, args.frozen_manifest)
        write_json_atomic(args.output, report)
        print(json.dumps(report, indent=2))
    elif args.command == "stage2-state-pass":
        status = state_pass_run(
            args.config,
            args.problems,
            args.frozen_manifest,
            args.preflight_dir,
            args.run_dir,
            time_budget_seconds=args.time_budget_seconds,
            follow_until=args.follow_until,
            group=_parse_group(args.group),
            only_shards=frozenset(args.only_shards.split(",")) if args.only_shards else None,
            pause_file=args.pause_file,
        )
        if args.status_output is not None:
            write_json_atomic(args.status_output, status)
        print(f"State pass wrote {len(status['written_shards'])} shards.")
    elif args.command == "stage3-check-features":
        from dls_project.run.validate import check_feature_shards

        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        reason = check_feature_shards(
            args.run_dir,
            [name for name in args.shards.split(",") if name],
            int(config["model"]["expected_num_hidden_layers"]),
            int(config["model"]["expected_hidden_size"]),
            list(config["capture"]["signal_names"]),
            list(config["capture"]["summary_names"]),
        )
        write_json_atomic(args.output, {"passed": reason is None, "reason": reason})
        print("feature check passed" if reason is None else f"feature check failed: {reason}")
    elif args.command == "stage1-check-capture":
        check_stage1_capture(
            args.config, args.problems, args.frozen_manifest, args.preflight_dir, args.run_dir
        )
    elif args.command == "stage1-validate-capture":
        report = validate_stage1_capture(args.run_manifest, args.run_dir, args.output)
        print(f"Capture records are {report['status']}; summary written to {args.output}.")
    else:
        raise AssertionError(f"unhandled command: {args.command}")

