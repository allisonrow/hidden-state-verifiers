"""Strict saved-record schemas for Stage 1 generation and replay.

Raw generation, scoring, and replay are separate on purpose. A later parser or
feature fix can replace derived records without changing what the model
actually generated.
"""

from __future__ import annotations

import math
import hashlib
import json
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any, Mapping

from dls_project.records import DOMAINS, RecordValidationError


STAGE1_SCHEMA_VERSION = 1


def record_sha256(value: Mapping[str, Any]) -> str:
    """Hash one record using a stable JSON representation."""

    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _check_keys(data: Mapping[str, Any], record_type: type) -> None:
    expected = {field.name for field in fields(record_type)}
    # Fields added later have defaults, so records written before them load.
    required = {
        field.name
        for field in fields(record_type)
        if field.default is MISSING and field.default_factory is MISSING
    }
    actual = set(data)
    missing = required - actual
    extra = actual - expected
    if missing or extra:
        pieces = []
        if missing:
            pieces.append(f"missing fields: {sorted(missing)}")
        if extra:
            pieces.append(f"unexpected fields: {sorted(extra)}")
        raise RecordValidationError("; ".join(pieces))


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise RecordValidationError(f"{name} cannot be empty")


def _require_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise RecordValidationError(f"{name} must be a lowercase SHA-256 digest")


def _require_finite(values: tuple[float, ...], name: str) -> None:
    if any(not math.isfinite(value) for value in values):
        raise RecordValidationError(f"{name} must contain only finite values")


@dataclass(frozen=True)
class RawGenerationRecord:
    """Immutable facts captured when one solution is generated."""

    schema_version: int
    run_id: str
    solution_id: str
    problem_id: str
    domain: str
    model_id: str
    model_revision: str
    model_dtype: str
    thinking: bool
    sample_index: int
    seed: int
    generation_settings: dict[str, Any]
    user_prompt: str
    formatted_prompt: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    generated_text: str
    generation_token_logprobs: tuple[float, ...]
    finish_reason: str
    truncated: bool
    generation_seconds: float
    peak_gpu_memory_bytes: int | None
    environment: dict[str, Any]

    def __post_init__(self) -> None:
        if self.schema_version != STAGE1_SCHEMA_VERSION:
            raise RecordValidationError("unsupported Stage 1 schema_version")
        for value, name in [
            (self.run_id, "run_id"),
            (self.solution_id, "solution_id"),
            (self.problem_id, "problem_id"),
            (self.model_id, "model_id"),
            (self.model_dtype, "model_dtype"),
            (self.formatted_prompt, "formatted_prompt"),
            (self.finish_reason, "finish_reason"),
        ]:
            _require_text(value, name)
        if self.domain not in DOMAINS:
            raise RecordValidationError(f"unknown domain: {self.domain}")
        if len(self.model_revision) != 40:
            raise RecordValidationError("model_revision must be a full commit hash")
        if self.sample_index < 0 or self.seed < 0:
            raise RecordValidationError("sample_index and seed must be non-negative")
        if not self.prompt_token_ids:
            raise RecordValidationError("prompt_token_ids cannot be empty")
        if len(self.generated_token_ids) != len(self.generation_token_logprobs):
            raise RecordValidationError(
                "each generated token must have one generation log probability"
            )
        _require_finite(self.generation_token_logprobs, "generation_token_logprobs")
        if not math.isfinite(self.generation_seconds) or self.generation_seconds < 0:
            raise RecordValidationError("generation_seconds must be finite and non-negative")
        if self.peak_gpu_memory_bytes is not None and self.peak_gpu_memory_bytes < 0:
            raise RecordValidationError("peak_gpu_memory_bytes cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["prompt_token_ids"] = list(self.prompt_token_ids)
        value["generated_token_ids"] = list(self.generated_token_ids)
        value["generation_token_logprobs"] = list(self.generation_token_logprobs)
        return value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RawGenerationRecord":
        _check_keys(data, cls)
        value = dict(data)
        for name in [
            "prompt_token_ids",
            "generated_token_ids",
            "generation_token_logprobs",
        ]:
            value[name] = tuple(value[name])
        return cls(**value)


@dataclass(frozen=True)
class ScoreRecord:
    """Replaceable correctness and format assessment for one raw response."""

    schema_version: int
    run_id: str
    solution_id: str
    problem_id: str
    domain: str
    raw_record_sha256: str
    extracted_payload: str | None
    payload_start_character: int | None
    payload_end_character: int | None
    payload_start_token: int | None
    payload_end_token_exclusive: int | None
    parse_status: str
    parsed_answer: Any | None
    correct: bool
    error: str | None
    format_diagnostics: dict[str, Any]
    scorer_name: str
    scorer_version: str
    details: dict[str, Any]

    def __post_init__(self) -> None:
        if self.schema_version != STAGE1_SCHEMA_VERSION:
            raise RecordValidationError("unsupported Stage 1 schema_version")
        for value, name in [
            (self.run_id, "run_id"),
            (self.solution_id, "solution_id"),
            (self.problem_id, "problem_id"),
            (self.parse_status, "parse_status"),
            (self.scorer_name, "scorer_name"),
            (self.scorer_version, "scorer_version"),
        ]:
            _require_text(value, name)
        if self.domain not in DOMAINS:
            raise RecordValidationError(f"unknown domain: {self.domain}")
        _require_sha256(self.raw_record_sha256, "raw_record_sha256")
        if (self.payload_start_character is None) != (self.payload_end_character is None):
            raise RecordValidationError("character span must have both bounds or neither")
        if self.payload_start_character is not None and (
            self.payload_start_character < 0
            or self.payload_end_character < self.payload_start_character
        ):
            raise RecordValidationError("character span must be ordered")
        if (self.payload_start_token is None) != (
            self.payload_end_token_exclusive is None
        ):
            raise RecordValidationError("token span must have both bounds or neither")
        if self.payload_start_token is not None and (
            self.payload_start_token < 0
            or self.payload_end_token_exclusive <= self.payload_start_token
        ):
            raise RecordValidationError("token span must be non-empty and ordered")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScoreRecord":
        _check_keys(data, cls)
        return cls(**dict(data))


@dataclass(frozen=True)
class FeatureRecord:
    """Metadata that locates one solution inside a numeric feature shard."""

    schema_version: int
    run_id: str
    solution_id: str
    problem_id: str
    raw_record_sha256: str
    signal_names: tuple[str, ...]
    layer_numbers: tuple[int, ...]
    summary_names: tuple[str, ...]
    token_positions: dict[str, Any]
    source_dtype: str
    saved_dtype: str
    array_shape: tuple[int, ...]
    shard_path: str
    shard_key: str
    shard_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != STAGE1_SCHEMA_VERSION:
            raise RecordValidationError("unsupported Stage 1 schema_version")
        for value, name in [
            (self.run_id, "run_id"),
            (self.solution_id, "solution_id"),
            (self.problem_id, "problem_id"),
            (self.source_dtype, "source_dtype"),
            (self.saved_dtype, "saved_dtype"),
            (self.shard_path, "shard_path"),
            (self.shard_key, "shard_key"),
        ]:
            _require_text(value, name)
        _require_sha256(self.raw_record_sha256, "raw_record_sha256")
        _require_sha256(self.shard_sha256, "shard_sha256")
        if not self.signal_names or not self.layer_numbers or not self.summary_names:
            raise RecordValidationError("feature axes cannot be empty")
        if len(self.array_shape) != 4 or any(size <= 0 for size in self.array_shape):
            raise RecordValidationError("array_shape dimensions must be positive")
        expected_prefix = (
            len(self.signal_names),
            len(self.layer_numbers),
            len(self.summary_names),
        )
        if self.array_shape[:3] != expected_prefix:
            raise RecordValidationError(
                "array_shape must begin with signal, layer, and summary dimensions"
            )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for name in ["signal_names", "layer_numbers", "summary_names", "array_shape"]:
            value[name] = list(value[name])
        return value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureRecord":
        _check_keys(data, cls)
        value = dict(data)
        for name in ["signal_names", "layer_numbers", "summary_names", "array_shape"]:
            value[name] = tuple(value[name])
        return cls(**value)


@dataclass(frozen=True)
class ReplayRecord:
    """Diagnostics from teacher-forced replay and hook validation."""

    schema_version: int
    run_id: str
    solution_id: str
    problem_id: str
    raw_record_sha256: str
    replay_token_logprobs: tuple[float, ...]
    generation_logprob_comparison: dict[str, Any]
    block_hook_comparison: dict[str, Any]
    block_reconstruction_comparison: dict[str, Any]
    token_positions: dict[str, Any]
    replay_seconds: float
    peak_gpu_memory_bytes: int | None
    environment: dict[str, Any]

    def __post_init__(self) -> None:
        if self.schema_version != STAGE1_SCHEMA_VERSION:
            raise RecordValidationError("unsupported Stage 1 schema_version")
        for value, name in [
            (self.run_id, "run_id"),
            (self.solution_id, "solution_id"),
            (self.problem_id, "problem_id"),
        ]:
            _require_text(value, name)
        _require_sha256(self.raw_record_sha256, "raw_record_sha256")
        _require_finite(self.replay_token_logprobs, "replay_token_logprobs")
        if not math.isfinite(self.replay_seconds) or self.replay_seconds < 0:
            raise RecordValidationError("replay_seconds must be finite and non-negative")
        if self.peak_gpu_memory_bytes is not None and self.peak_gpu_memory_bytes < 0:
            raise RecordValidationError("peak_gpu_memory_bytes cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["replay_token_logprobs"] = list(self.replay_token_logprobs)
        return value

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayRecord":
        _check_keys(data, cls)
        value = dict(data)
        value["replay_token_logprobs"] = tuple(value["replay_token_logprobs"])
        return cls(**value)


@dataclass(frozen=True)
class CaptureRecord:
    """Diagnostics from recording states during generation.

    ``state_logprob_comparison`` checks that the recorded final-block states
    reproduce the generation log probabilities. ``state_digests`` hash the
    exact bits of every recorded per-token state so that a later replay can be
    compared without saving the full states.
    """

    schema_version: int
    run_id: str
    solution_id: str
    problem_id: str
    raw_record_sha256: str
    token_positions: dict[str, Any]
    captured_length: int
    forward_calls: int
    state_logprob_comparison: dict[str, Any] | None
    reconstruction_check: dict[str, Any] | None
    state_digests: dict[str, str] | None
    summary_seconds: float
    state_logprob_seconds: float | None
    digest_seconds: float | None
    # Set when solutions were generated together: batch size, this solution's
    # row, sampler, batch steps, batch seconds, and the pad token fed to rows
    # that finished early. None for one-at-a-time generation.
    batch: dict[str, Any] | None = None
    # Forward-pass time when states are read in a separate pass after
    # generation. None when states are captured during generation.
    state_pass_seconds: float | None = None
    # Peak PyTorch GPU allocation during this solution's separate state pass.
    state_pass_peak_gpu_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.schema_version != STAGE1_SCHEMA_VERSION:
            raise RecordValidationError("unsupported Stage 1 schema_version")
        for value, name in [
            (self.run_id, "run_id"),
            (self.solution_id, "solution_id"),
            (self.problem_id, "problem_id"),
        ]:
            _require_text(value, name)
        _require_sha256(self.raw_record_sha256, "raw_record_sha256")
        if self.captured_length <= 0 or self.forward_calls <= 0:
            raise RecordValidationError("captured_length and forward_calls must be positive")
        if self.state_digests is not None:
            for name, digest in self.state_digests.items():
                _require_sha256(digest, f"state_digests[{name}]")
        for value, name in [
            (self.summary_seconds, "summary_seconds"),
            (self.state_logprob_seconds, "state_logprob_seconds"),
            (self.digest_seconds, "digest_seconds"),
            (self.state_pass_seconds, "state_pass_seconds"),
        ]:
            if value is not None and (not math.isfinite(value) or value < 0):
                raise RecordValidationError(f"{name} must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CaptureRecord":
        _check_keys(data, cls)
        return cls(**dict(data))


@dataclass(frozen=True)
class CaptureCheckRecord:
    """Comparison of captured states with a one-token cached replay."""

    schema_version: int
    run_id: str
    solution_id: str
    problem_id: str
    raw_record_sha256: str
    replay_logprob_comparison: dict[str, Any]
    block_hook_comparison: dict[str, Any]
    state_digests_match: dict[str, bool]
    features_equal: bool
    max_feature_absolute_error: float
    replay_seconds: float
    peak_gpu_memory_bytes: int | None
    environment: dict[str, Any]

    def __post_init__(self) -> None:
        if self.schema_version != STAGE1_SCHEMA_VERSION:
            raise RecordValidationError("unsupported Stage 1 schema_version")
        for value, name in [
            (self.run_id, "run_id"),
            (self.solution_id, "solution_id"),
            (self.problem_id, "problem_id"),
        ]:
            _require_text(value, name)
        _require_sha256(self.raw_record_sha256, "raw_record_sha256")
        if not math.isfinite(self.max_feature_absolute_error) or self.max_feature_absolute_error < 0:
            raise RecordValidationError("max_feature_absolute_error must be finite and non-negative")
        if not math.isfinite(self.replay_seconds) or self.replay_seconds < 0:
            raise RecordValidationError("replay_seconds must be finite and non-negative")
        if self.peak_gpu_memory_bytes is not None and self.peak_gpu_memory_bytes < 0:
            raise RecordValidationError("peak_gpu_memory_bytes cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CaptureCheckRecord":
        _check_keys(data, cls)
        return cls(**dict(data))
