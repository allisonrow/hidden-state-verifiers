"""Structural validation and review summary for a completed Stage 1 smoke run."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from dls_project.io import read_jsonl, write_json_atomic
from dls_project.run.records import (
    CaptureCheckRecord,
    CaptureRecord,
    FeatureRecord,
    RawGenerationRecord,
    ReplayRecord,
    ScoreRecord,
    record_sha256,
)


RecordType = TypeVar("RecordType")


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


def _load_sharded_records(directory: Path, record_type: type[RecordType]) -> list[RecordType]:
    paths = sorted(directory.glob("part-*.jsonl"))
    if not paths:
        raise ValueError(f"no record shards found in {directory}")
    return [
        record_type.from_dict(row)  # type: ignore[attr-defined]
        for path in paths
        for row in read_jsonl(path)
    ]


def _by_solution(records: list[Any], name: str) -> dict[str, Any]:
    result = {record.solution_id: record for record in records}
    if len(result) != len(records):
        raise ValueError(f"{name} contains duplicate solution IDs")
    return result


def validate_stage1_smoke(
    run_manifest_path: Path,
    run_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Verify joins, hashes, shapes, and finite features before manual review."""

    manifest = _load_json(run_manifest_path)
    expected_ids = [str(row["solution_id"]) for row in manifest["solutions"]]
    expected_specs = {
        str(row["solution_id"]): row for row in manifest["solutions"]
    }
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("run manifest contains duplicate solution IDs")

    raw_records = _load_sharded_records(run_dir / "raw", RawGenerationRecord)
    score_records = _load_sharded_records(run_dir / "scores", ScoreRecord)
    replay_records = _load_sharded_records(run_dir / "replay", ReplayRecord)
    feature_records = _load_sharded_records(run_dir / "features", FeatureRecord)
    collections = {
        "raw": _by_solution(raw_records, "raw records"),
        "scores": _by_solution(score_records, "score records"),
        "replay": _by_solution(replay_records, "replay records"),
        "features": _by_solution(feature_records, "feature records"),
    }
    expected_set = set(expected_ids)
    for name, records in collections.items():
        if set(records) != expected_set:
            missing = sorted(expected_set - set(records))
            extra = sorted(set(records) - expected_set)
            raise ValueError(f"{name} solution IDs differ; missing={missing}, extra={extra}")

    archive_cache: dict[Path, Any] = {}
    try:
        for solution_id in expected_ids:
            raw = collections["raw"][solution_id]
            score = collections["scores"][solution_id]
            replay = collections["replay"][solution_id]
            feature = collections["features"][solution_id]
            spec = expected_specs[solution_id]
            if raw.run_id != manifest["run_id"]:
                raise ValueError(f"run ID mismatch for {solution_id}")
            if (
                raw.problem_id != spec["problem_id"]
                or raw.sample_index != int(spec["sample_index"])
                or raw.seed != int(spec["seed"])
            ):
                raise ValueError(f"raw record differs from its run-manifest row: {solution_id}")
            if (
                raw.model_id != manifest["model"]["model_id"]
                or raw.model_revision != manifest["model"]["revision"]
                or raw.model_dtype != manifest["model"]["torch_dtype"]
                or raw.thinking != bool(manifest["model"]["thinking"])
            ):
                raise ValueError(f"model settings differ for {solution_id}")
            if len({raw.problem_id, score.problem_id, replay.problem_id, feature.problem_id}) != 1:
                raise ValueError(f"problem ID mismatch for {solution_id}")
            if len({raw.run_id, score.run_id, replay.run_id, feature.run_id}) != 1:
                raise ValueError(f"derived run ID mismatch for {solution_id}")
            if score.domain != raw.domain:
                raise ValueError(f"score domain mismatch for {solution_id}")
            if len(replay.replay_token_logprobs) != len(raw.generated_token_ids):
                raise ValueError(f"replay token count differs for {solution_id}")
            if int(replay.generation_logprob_comparison["token_count"]) != len(
                raw.generated_token_ids
            ):
                raise ValueError(f"log-probability comparison count differs for {solution_id}")
            raw_hash = record_sha256(raw.to_dict())
            if any(
                value != raw_hash
                for value in [
                    score.raw_record_sha256,
                    replay.raw_record_sha256,
                    feature.raw_record_sha256,
                ]
            ):
                raise ValueError(f"derived record has the wrong raw hash for {solution_id}")
            if feature.signal_names != tuple(manifest["replay"]["signal_names"]):
                raise ValueError(f"signal names differ for {solution_id}")
            if feature.summary_names != tuple(manifest["replay"]["summary_names"]):
                raise ValueError(f"summary names differ for {solution_id}")
            archive_path = run_dir / feature.shard_path
            if _sha256(archive_path) != feature.shard_sha256:
                raise ValueError(f"feature archive hash differs for {solution_id}")
            if archive_path not in archive_cache:
                archive_cache[archive_path] = np.load(archive_path)
            archive = archive_cache[archive_path]
            if feature.shard_key not in archive:
                raise ValueError(f"feature key is missing for {solution_id}")
            array = archive[feature.shard_key]
            if tuple(array.shape) != feature.array_shape:
                raise ValueError(f"feature shape differs for {solution_id}")
            if str(array.dtype) != feature.saved_dtype:
                raise ValueError(f"feature dtype differs for {solution_id}")
            if not np.isfinite(array).all():
                raise ValueError(f"feature array is non-finite for {solution_id}")
    finally:
        for archive in archive_cache.values():
            archive.close()

    max_logprob_error = max(
        float(record.generation_logprob_comparison["max_absolute_error"])
        for record in replay_records
    )
    max_block_error = max(
        float(record.block_hook_comparison["max_absolute_error"])
        for record in replay_records
    )
    max_reconstruction_error = max(
        float(record.block_reconstruction_comparison["max_absolute_error"])
        for record in replay_records
    )
    exact_blocks = all(
        bool(record.block_hook_comparison["exact_all_layers"])
        for record in replay_records
    )
    exact_reconstruction = all(
        bool(record.block_reconstruction_comparison["exact_all_layers"])
        for record in replay_records
    )
    report = {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "status": "ready_for_manual_review",
        "traceability": "passed",
        "counts": {
            "solutions": len(raw_records),
            "problems": len({record.problem_id for record in raw_records}),
            "correct": sum(record.correct for record in score_records),
            "format_compliant": sum(
                bool(record.format_diagnostics.get("format_compliant"))
                for record in score_records
            ),
            "truncated": sum(record.truncated for record in raw_records),
            "parse_failures": sum(
                record.parse_status not in ("ok", "invalid_values") for record in score_records
            ),
            "invalid_value_grids": sum(
                record.parse_status == "invalid_values" for record in score_records
            ),
        },
        "capture_checks": {
            "block_hooks_exact_for_all_solutions": exact_blocks,
            "maximum_block_hook_absolute_error": max_block_error,
            "block_reconstruction_exact_for_all_solutions": exact_reconstruction,
            "maximum_block_reconstruction_absolute_error": max_reconstruction_error,
            "maximum_generation_replay_logprob_absolute_error": max_logprob_error,
        },
        "resource_totals": {
            "generated_tokens": sum(
                len(record.generated_token_ids) for record in raw_records
            ),
            "generation_seconds": sum(
                record.generation_seconds for record in raw_records
            ),
            "replay_seconds": sum(record.replay_seconds for record in replay_records),
            "maximum_generation_peak_gpu_memory_bytes": max(
                record.peak_gpu_memory_bytes or 0 for record in raw_records
            ),
            "maximum_replay_peak_gpu_memory_bytes": max(
                record.peak_gpu_memory_bytes or 0 for record in replay_records
            ),
        },
        "manual_review_required": True,
        "manual_review_items": [
            "inspect all eight raw answers and automated scores",
            "inspect every parse failure and a fixed random sample of scoring decisions (the pilot scoring audit; see docs/pilot.md)",
            "decide whether measured replay log-probability differences are acceptable",
            "investigate any nonzero hook or reconstruction difference before acceptance",
        ],
    }
    write_json_atomic(output_path, report)
    return report


def _check_feature_archive(
    run_dir: Path, feature: FeatureRecord, archive_cache: dict[Path, Any], solution_id: str
) -> None:
    archive_path = run_dir / feature.shard_path
    if archive_path not in archive_cache:
        if _sha256(archive_path) != feature.shard_sha256:
            raise ValueError(f"feature archive hash differs for {solution_id}")
        archive_cache[archive_path] = np.load(archive_path)
    archive = archive_cache[archive_path]
    if feature.shard_key not in archive:
        raise ValueError(f"feature key is missing for {solution_id}")
    array = archive[feature.shard_key]
    if tuple(array.shape) != feature.array_shape:
        raise ValueError(f"feature shape differs for {solution_id}")
    if str(array.dtype) != feature.saved_dtype:
        raise ValueError(f"feature dtype differs for {solution_id}")
    if not np.isfinite(array).all():
        raise ValueError(f"feature array is non-finite for {solution_id}")


def validate_stage1_capture(
    run_manifest_path: Path,
    run_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Verify a capture-path run, including its replay check when present."""

    manifest = _load_json(run_manifest_path)
    settings = manifest.get("capture")
    if settings is None:
        raise ValueError("run manifest does not use the capture path")
    expected_ids = [str(row["solution_id"]) for row in manifest["solutions"]]
    expected_specs = {str(row["solution_id"]): row for row in manifest["solutions"]}
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("run manifest contains duplicate solution IDs")

    raw_records = _load_sharded_records(run_dir / "raw", RawGenerationRecord)
    score_records = _load_sharded_records(run_dir / "scores", ScoreRecord)
    capture_records = _load_sharded_records(run_dir / "capture", CaptureRecord)
    feature_records = _load_sharded_records(run_dir / "features", FeatureRecord)
    collections = {
        "raw": _by_solution(raw_records, "raw records"),
        "scores": _by_solution(score_records, "score records"),
        "capture": _by_solution(capture_records, "capture records"),
        "features": _by_solution(feature_records, "feature records"),
    }
    check_records: list[CaptureCheckRecord] = []
    if settings.get("verify_with_replay"):
        check_records = _load_sharded_records(run_dir / "capture-checks", CaptureCheckRecord)
        collections["capture-checks"] = _by_solution(check_records, "capture checks")
    expected_set = set(expected_ids)
    for name, records in collections.items():
        if set(records) != expected_set:
            missing = sorted(expected_set - set(records))
            extra = sorted(set(records) - expected_set)
            raise ValueError(f"{name} solution IDs differ; missing={missing}, extra={extra}")

    archive_cache: dict[Path, Any] = {}
    try:
        for solution_id in expected_ids:
            raw = collections["raw"][solution_id]
            spec = expected_specs[solution_id]
            if raw.run_id != manifest["run_id"]:
                raise ValueError(f"run ID mismatch for {solution_id}")
            if (
                raw.problem_id != spec["problem_id"]
                or raw.sample_index != int(spec["sample_index"])
                or raw.seed != int(spec["seed"])
            ):
                raise ValueError(f"raw record differs from its run-manifest row: {solution_id}")
            if (
                raw.model_id != manifest["model"]["model_id"]
                or raw.model_revision != manifest["model"]["revision"]
                or raw.model_dtype != manifest["model"]["torch_dtype"]
                or raw.thinking != bool(manifest["model"]["thinking"])
            ):
                raise ValueError(f"model settings differ for {solution_id}")
            raw_hash = record_sha256(raw.to_dict())
            for name, records in collections.items():
                if name == "raw":
                    continue
                record = records[solution_id]
                if record.raw_record_sha256 != raw_hash:
                    raise ValueError(f"{name} record has the wrong raw hash for {solution_id}")
                if record.problem_id != raw.problem_id or record.run_id != raw.run_id:
                    raise ValueError(f"{name} record has the wrong problem or run for {solution_id}")
            capture = collections["capture"][solution_id]
            expected_length = len(raw.prompt_token_ids) + len(raw.generated_token_ids)
            if capture.captured_length != expected_length:
                raise ValueError(f"captured length differs for {solution_id}")
            feature = collections["features"][solution_id]
            if feature.token_positions != capture.token_positions:
                raise ValueError(f"token positions differ for {solution_id}")
            if feature.signal_names != tuple(settings["signal_names"]):
                raise ValueError(f"signal names differ for {solution_id}")
            if feature.summary_names != tuple(settings["summary_names"]):
                raise ValueError(f"summary names differ for {solution_id}")
            _check_feature_archive(run_dir, feature, archive_cache, solution_id)
    finally:
        for archive in archive_cache.values():
            archive.close()

    def _all(values: list[Any]) -> bool | None:
        present = [value for value in values if value is not None]
        return all(present) if present else None

    def _max(values: list[Any]) -> float | None:
        present = [float(value) for value in values if value is not None]
        return max(present) if present else None

    state_logprobs = [record.state_logprob_comparison for record in capture_records]
    reconstruction = [record.reconstruction_check for record in capture_records]
    capture_checks: dict[str, Any] = {
        "state_logprobs_exact_for_all_solutions": _all(
            [None if value is None else value["exact"] for value in state_logprobs]
        ),
        "maximum_state_logprob_absolute_error": _max(
            [None if value is None else value["max_absolute_error"] for value in state_logprobs]
        ),
        "maximum_state_logprob_mean_absolute_error": _max(
            [None if value is None else value.get("mean_absolute_error") for value in state_logprobs]
        ),
        "reconstruction_exact_for_all_solutions": _all(
            [None if value is None else value["exact_all_layers_and_tokens"] for value in reconstruction]
        ),
        "maximum_reconstruction_absolute_error": _max(
            [None if value is None else value["max_absolute_error"] for value in reconstruction]
        ),
    }
    if check_records:
        capture_checks.update(
            {
                "replay_state_digests_match_for_all_solutions": all(
                    all(record.state_digests_match.values()) for record in check_records
                ),
                "replay_features_equal_for_all_solutions": all(
                    record.features_equal for record in check_records
                ),
                "maximum_replay_feature_absolute_error": max(
                    record.max_feature_absolute_error for record in check_records
                ),
                "replay_logprobs_exact_for_all_solutions": all(
                    bool(record.replay_logprob_comparison["exact"]) for record in check_records
                ),
                "maximum_replay_logprob_absolute_error": max(
                    float(record.replay_logprob_comparison["max_absolute_error"])
                    for record in check_records
                ),
                "block_hooks_exact_for_all_solutions": all(
                    bool(record.block_hook_comparison["exact_all_layers_and_tokens"])
                    for record in check_records
                ),
                "maximum_block_hook_absolute_error": max(
                    float(record.block_hook_comparison["max_absolute_error"])
                    for record in check_records
                ),
            }
        )

    report = {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "state_method": (
            "separate_pass_after_vllm_generation"
            if settings.get("method") == "separate_pass"
            else "capture_during_generation"
        ),
        "status": "ready_for_manual_review",
        "traceability": "passed",
        "counts": {
            "solutions": len(raw_records),
            "problems": len({record.problem_id for record in raw_records}),
            "correct": sum(record.correct for record in score_records),
            "format_compliant": sum(
                bool(record.format_diagnostics.get("format_compliant"))
                for record in score_records
            ),
            "truncated": sum(record.truncated for record in raw_records),
            "parse_failures": sum(
                record.parse_status not in ("ok", "invalid_values") for record in score_records
            ),
            "invalid_value_grids": sum(
                record.parse_status == "invalid_values" for record in score_records
            ),
        },
        "capture_checks": capture_checks,
        "resource_totals": {
            "generated_tokens": sum(len(record.generated_token_ids) for record in raw_records),
            "generation_with_capture_seconds": sum(
                record.generation_seconds for record in raw_records
            ),
            "state_pass_seconds": sum(record.state_pass_seconds or 0.0 for record in capture_records),
            "summary_seconds": sum(record.summary_seconds for record in capture_records),
            "state_logprob_check_seconds": sum(
                record.state_logprob_seconds or 0.0 for record in capture_records
            ),
            "digest_seconds": sum(record.digest_seconds or 0.0 for record in capture_records),
            "check_replay_seconds": sum(record.replay_seconds for record in check_records),
            "maximum_generation_peak_gpu_memory_bytes": max(
                record.peak_gpu_memory_bytes or 0 for record in raw_records
            ),
            "maximum_check_replay_peak_gpu_memory_bytes": max(
                (record.peak_gpu_memory_bytes or 0 for record in check_records), default=0
            ),
        },
        "manual_review_required": True,
        "manual_review_items": [
            "inspect all raw answers and automated scores",
            "inspect every parse failure and a fixed random sample of scoring decisions (the pilot scoring audit; see docs/pilot.md)",
            "investigate any capture, replay, digest, or reconstruction difference before acceptance",
        ],
    }
    write_json_atomic(output_path, report)
    return report


POSITION_FIELDS = ("prompt_last_token", "reasoning_endpoint", "answer_start_token", "answer_endpoint")


def check_feature_shards(
    run_dir: Path, shard_names: list[str], expected_layers: int, expected_hidden: int,
    signal_names: list[str], summary_names: list[str],
) -> str | None:
    """Check the first chunk's saved features before a run continues.

    Returns a reason to stop, or None. Every solution must have a feature
    record and an archive entry of shape (signals, layers, summaries, hidden)
    in float32, all finite and not all zero; its token positions must match
    its capture record and lie inside the captured sequence; and two
    solutions with different text must not have identical features.
    """

    expected_shape = (len(signal_names), expected_layers, len(summary_names), expected_hidden)
    for name in shard_names:
        feature_path = run_dir / "features" / f"{name}.jsonl"
        archive_path = run_dir / "features" / f"{name}.npz"
        capture_path = run_dir / "capture" / f"{name}.jsonl"
        raw_path = run_dir / "raw" / f"{name}.jsonl"
        for path in (feature_path, archive_path, capture_path, raw_path):
            if not path.exists():
                return f"{name}: {path.parent.name}/{path.name} is missing"
        features = [FeatureRecord.from_dict(row) for row in read_jsonl(feature_path)]
        captures = {row["solution_id"]: CaptureRecord.from_dict(row) for row in read_jsonl(capture_path)}
        raws = {row["solution_id"]: RawGenerationRecord.from_dict(row) for row in read_jsonl(raw_path)}
        if set(captures) != set(raws) or {f.solution_id for f in features} != set(raws):
            return f"{name}: raw, capture, and feature solution IDs differ"
        if _sha256(archive_path) != features[0].shard_sha256:
            return f"{name}: feature archive hash differs from its records"
        seen: dict[bytes, str] = {}
        with np.load(archive_path) as archive:
            for feature in features:
                if feature.signal_names != tuple(signal_names) or feature.summary_names != tuple(summary_names):
                    return f"{feature.solution_id}: signal or summary names differ from the config"
                if feature.shard_key not in archive:
                    return f"{feature.solution_id}: archive entry {feature.shard_key} is missing"
                array = archive[feature.shard_key]
                if tuple(array.shape) != expected_shape or tuple(feature.array_shape) != expected_shape:
                    return f"{feature.solution_id}: feature shape {tuple(array.shape)} is not {expected_shape}"
                if str(array.dtype) != "float32":
                    return f"{feature.solution_id}: features are {array.dtype}, not float32"
                if not np.isfinite(array).all():
                    return f"{feature.solution_id}: features contain non-finite values"
                if not np.abs(array).reshape(len(signal_names), -1).max(axis=1).all():
                    return f"{feature.solution_id}: a feature family is all zero"
                capture = captures[feature.solution_id]
                raw = raws[feature.solution_id]
                if feature.token_positions != capture.token_positions:
                    return f"{feature.solution_id}: feature and capture token positions differ"
                length = len(raw.prompt_token_ids) + len(raw.generated_token_ids)
                if capture.captured_length != length:
                    return f"{feature.solution_id}: captured length {capture.captured_length} is not {length}"
                for field in POSITION_FIELDS:
                    value = capture.token_positions.get(field)
                    if value is not None and not 0 <= int(value) < length:
                        return f"{feature.solution_id}: {field} {value} is outside the sequence"
                prompt_end = capture.token_positions.get("prompt_last_token")
                if prompt_end is not None and prompt_end != len(raw.prompt_token_ids) - 1:
                    return f"{feature.solution_id}: prompt_last_token does not end the prompt"
                key = array.tobytes()
                other = seen.get(key)
                if other is not None and raws[other].generated_token_ids != raw.generated_token_ids:
                    return f"{feature.solution_id}: features are identical to {other} for different text"
                seen[key] = feature.solution_id
    return None
