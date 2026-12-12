"""Per-shard feature verdicts for streamed runs.

In a stream, a block's first chunk is not checked before its generation, so
every shard's saved features are checked after its state pass and the verdict
is written to ``feature-checks/<shard>.json``. A run that has ever been
streamed carries ``streamed.json``. For such a run, a shard counts as complete,
and its local feature archive may be deleted, only once its verdict passed.
A shard that the original first-chunk check covered counts through that
check's record.

The session, the local driver, and the recovery script all use these
functions, so they agree on which shards are finished. Verdicts are written
atomically, because the Drive mirror reads them while the checker writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from dls_project.io import write_json_atomic

STREAMED_MARKER = "streamed.json"
VERDICTS = "feature-checks"
FIRST_CHUNK_MARKER = "first-chunk-check.json"


def _read(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def is_streamed(model_run: Path) -> bool:
    return (model_run / STREAMED_MARKER).exists()


def mark_streamed(model_run: Path, session: str) -> None:
    """Record that a run is streamed, before any of its shards are written."""

    path = model_run / STREAMED_MARKER
    value = _read(path) or {"sessions": []}
    if session not in value.get("sessions", []):
        value["sessions"] = [*value.get("sessions", []), session]
        write_json_atomic(path, value)


def verdict_path(model_run: Path, stem: str) -> Path:
    return model_run / VERDICTS / f"{stem}.json"


def record_verdicts(model_run: Path, stems: Iterable[str], reason: str | None, how: str, session: str) -> None:
    for stem in stems:
        write_json_atomic(
            verdict_path(model_run, stem),
            {"shard": stem, "passed": reason is None, "reason": reason, "check": how, "session": session},
        )


def features_checked(model_run: Path, stem: str) -> bool:
    """Whether a shard's saved features passed a check: its own verdict, or,
    without one, the original first-chunk check's record listing it. A
    verdict that cannot be read counts as not passed."""

    verdict = _read(verdict_path(model_run, stem))
    if verdict is not None:
        return bool(verdict.get("passed"))
    if verdict_path(model_run, stem).exists():
        return False
    marker = _read(model_run / FIRST_CHUNK_MARKER)
    return bool(
        marker
        and marker.get("passed")
        and marker.get("kind") != "streamed"
        and stem in marker.get("shards", [])
    )


def adopt_first_chunk_marker(model_run: Path, marker: Path | None = None) -> list[str]:
    """Write a passing verdict for each shard that the original first-chunk
    check covered and that has no verdict yet, so the shard keeps counting
    after the marker is replaced. A streamed session writes its own marker,
    and a session's marker replaces the local one when the driver merges, so
    the verdicts, not the marker, must carry the original check. Returns the
    shards adopted."""

    value = _read(marker or model_run / FIRST_CHUNK_MARKER)
    if not value or not value.get("passed") or value.get("kind") == "streamed":
        return []
    adopted = [stem for stem in value.get("shards", []) if not verdict_path(model_run, stem).exists()]
    for stem in adopted:
        write_json_atomic(
            verdict_path(model_run, stem),
            {"shard": stem, "passed": True, "reason": None, "check": "first-chunk",
             "session": "original first-chunk check", "worst_mean_logprob_difference":
             value.get("worst_mean_logprob_difference")},
        )
    return adopted


def shard_released(model_run: Path, stem: str) -> bool:
    """Whether a shard may count as complete and its archive be deleted: any
    shard of a run never streamed, or a streamed run's shard whose features
    passed their check."""

    return not is_streamed(model_run) or features_checked(model_run, stem)
