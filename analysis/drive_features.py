"""Read main-study residual features from Google Drive, one archive at a time.

The feature archives live in ``dlsdrive:DLS-main-study`` and each has a local
receipt (``model-run/transfer-receipts/features/part-NNNN.npz.json``) with its
remote path and SHA-256. Every downloaded archive must match both its receipt
and its feature record before it is used, and it is deleted right after.

- ``stage_matrix`` writes the residual rows of named training solutions into a
  memory-mapped ``.npy`` file under ``artifacts/analysis/features/residual/``.
- ``stream_scores`` scores evaluation solutions with a folded verifier while
  streaming, so test, logic, panel, and MathArena matrices are never stored.

Each step checks the 18 GiB disk reserve first. On the local machine rclone
runs with the existing Drive config at a low request rate (``--tpslimit 2``,
one transfer), so it cannot crowd out a running GPU session's uploads. A Kaggle
session sets ``DLS_FETCH_WORKERS`` to download several archives at once: one at
a time, a 33 MB archive takes about 10 seconds there (3.4 MB/s), mostly per-file
overhead, so staging a 210-archive run takes about 34 minutes.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from analysis.common import ANALYSIS, MAIN, ROOT, check_disk_reserve, read_jsonl, sha256_file, write_json
from analysis.residual import RESIDUAL_FAMILY
from dls_project.run.transfer import Rclone

# On a Kaggle analysis session these point at the session's Linux rclone and
# its private copy of the Drive config (analysis/kaggle_session_template.py).
RCLONE = Path(os.environ.get("DLS_RCLONE_BINARY", ROOT / ".tools/rclone/rclone-v1.75.2-osx-arm64/rclone"))
CONFIG = Path(os.environ.get("DLS_RCLONE_CONFIG", Path.home() / ".config/dls-rclone/rclone.conf"))
STAGED = ANALYSIS / "features" / "residual"
ARCHIVE_BYTES = 64 * 1024**2  # larger than any feature archive; for the disk check
FETCH_WORKERS = int(os.environ.get("DLS_FETCH_WORKERS", "1"))


class ThrottledRclone(Rclone):
    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        self.run("copyto", remote, str(local), "--retries", str(self.retries),
                 "--tpslimit", "2", "--transfers", "1", timeout=3600)


def default_rclone() -> Rclone:
    return ThrottledRclone(str(RCLONE), str(CONFIG))


def _records(run_id: str, main: Path) -> dict[str, dict]:
    return {
        row["solution_id"]: row
        for path in sorted((main / run_id / "model-run" / "features").glob("part-*.jsonl"))
        for row in read_jsonl(path)
    }


def residual_width(run_id: str, main: Path = MAIN) -> int:
    """Columns of one run's residual block, from its feature records."""

    for path in sorted((main / run_id / "model-run" / "features").glob("part-*.jsonl")):
        for row in read_jsonl(path):
            return int(np.prod(row["array_shape"][1:]))
    raise FileNotFoundError(f"{run_id} has no feature records")


def _archives(run_id: str, solution_ids: list[str], main: Path) -> tuple[dict[str, list[int]], dict[str, dict]]:
    records = _records(run_id, main)
    missing = [sid for sid in solution_ids if sid not in records]
    if missing:
        raise KeyError(f"{run_id}: {len(missing)} solutions have no feature record, e.g. {missing[:2]}")
    by_archive: dict[str, list[int]] = defaultdict(list)
    for row, sid in enumerate(solution_ids):
        by_archive[records[sid]["shard_path"]].append(row)
    return dict(by_archive), records


def _fetch(run_id: str, shard_path: str, expected: str, rclone: Rclone, main: Path, scratch: Path) -> Path:
    receipt_path = main / run_id / "model-run" / "transfer-receipts" / f"{shard_path}.json"
    local_copy = main / run_id / "model-run" / shard_path
    if local_copy.exists():
        source = local_copy  # still on the local machine (never deleted, or recovered)
    else:
        receipt = json.loads(receipt_path.read_text())
        if receipt["sha256"] != expected:
            raise ValueError(f"{run_id}/{shard_path}: receipt and feature record disagree")
        source = scratch / f"{run_id}-{Path(shard_path).name}"
        rclone.download(receipt["remote"], source)
    if sha256_file(source) != expected:
        if source != local_copy:
            source.unlink(missing_ok=True)
        raise ValueError(f"{run_id}/{shard_path}: archive differs from its recorded hash")
    return source


def _rows_of(archive: Path, keys: list[str], family: int) -> np.ndarray:
    with np.load(archive) as data:
        return np.stack([data[key][family].reshape(-1) for key in keys]).astype(np.float32, copy=False)


def stage_matrix(
    name: str, run_id: str, solution_ids: list[str], rclone: Rclone | None = None,
    main: Path = MAIN, out: Path = STAGED,
) -> Path:
    """Write the residual rows of ``solution_ids`` (in that order) to ``<out>/<name>.npy``."""

    rclone = rclone or default_rclone()
    by_archive, records = _archives(run_id, solution_ids, main)
    first = records[solution_ids[0]]
    family = first["signal_names"].index(RESIDUAL_FAMILY)
    width = int(np.prod(first["array_shape"][1:]))
    check_disk_reserve(len(solution_ids) * width * 4 + ARCHIVE_BYTES)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{name}.npy.partial"
    matrix = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(solution_ids), width))
    sources = {}
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        def one(item):
            shard_path, rows = item
            expected = records[solution_ids[rows[0]]]["shard_sha256"]
            archive = _fetch(run_id, shard_path, expected, rclone, main, Path(scratch))
            matrix[rows] = _rows_of(archive, [records[solution_ids[r]]["shard_key"] for r in rows], family)
            if archive.parent == Path(scratch):
                archive.unlink()
            return shard_path, expected

        items = sorted(by_archive.items())
        if FETCH_WORKERS > 1:
            with ThreadPoolExecutor(FETCH_WORKERS) as pool:
                sources = dict(pool.map(one, items))
        else:
            sources = dict(map(one, items))
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name}: residual features contain NaN or infinity")
    matrix.flush()
    del matrix
    final = out / f"{name}.npy"
    os.replace(target, final)
    write_json(out / f"{name}.json", {
        "run_id": run_id, "solution_ids": solution_ids, "family": RESIDUAL_FAMILY,
        "width": width, "archives": sources, "matrix_sha256": sha256_file(final),
    })
    return final


def load_staged(name: str, out: Path = STAGED) -> tuple[np.ndarray, list[str]]:
    meta = json.loads((out / f"{name}.json").read_text())
    path = out / f"{name}.npy"
    if sha256_file(path) != meta["matrix_sha256"]:
        raise ValueError(f"{path} differs from its recorded hash")
    return np.load(path, mmap_mode="r"), meta["solution_ids"]


def stream_scores(
    run_id: str, solution_ids: list[str], score: Callable[[np.ndarray, list[int]], np.ndarray],
    rclone: Rclone | None = None, main: Path = MAIN, scratch_root: Path = STAGED, workers: int | None = None,
) -> np.ndarray:
    """Scores for ``solution_ids``; ``score(residual_rows, row_positions)`` sees one archive at a time.

    With ``workers`` above 1 (default ``DLS_FETCH_WORKERS``), that many archives
    download and load at once in threads; ``score`` still runs in this thread,
    one archive at a time, so results do not depend on the number of workers.
    """

    rclone = rclone or default_rclone()
    workers = FETCH_WORKERS if workers is None else workers
    check_disk_reserve(ARCHIVE_BYTES * max(1, workers))
    by_archive, records = _archives(run_id, solution_ids, main)
    family = records[solution_ids[0]]["signal_names"].index(RESIDUAL_FAMILY)
    result = np.full(len(solution_ids), np.nan)
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch_root) as scratch:
        def load(item):
            shard_path, rows = item
            expected = records[solution_ids[rows[0]]]["shard_sha256"]
            archive = _fetch(run_id, shard_path, expected, rclone, main, Path(scratch))
            block = _rows_of(archive, [records[solution_ids[r]]["shard_key"] for r in rows], family)
            if archive.parent == Path(scratch):
                archive.unlink()
            return rows, block

        items = sorted(by_archive.items())
        if workers > 1:
            with ThreadPoolExecutor(workers) as pool:
                for rows, block in pool.map(load, items):
                    result[rows] = score(block, rows)
        else:
            for item in items:
                rows, block = load(item)
                result[rows] = score(block, rows)
    if np.isnan(result).any():
        raise ValueError(f"{run_id}: some solutions were not scored")
    return result
