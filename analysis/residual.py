"""Residual-state feature matrices: the ``block_output`` family, all layers and
all four summaries, flattened per solution (``docs/analysis-plan.md``).

Each feature archive (``features/part-NNNN.npz``) stores one float32 array of
shape [3 families, layers, 4 summaries, hidden] per solution; family 0 is the
complete-block residual output. ``local_matrix`` reads archives already on
this machine and checks each archive against the hash in its feature record.
Staging main-study archives from Drive is a separate step, done one arm at a
time under the disk reserve.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.common import read_jsonl, sha256_file

RESIDUAL_FAMILY = "block_output"


def feature_index(run_dirs: list[Path]) -> dict[str, dict]:
    """Feature records by solution ID, with the run folder that holds them."""

    index = {}
    for run_dir in run_dirs:
        for path in sorted((run_dir / "model-run" / "features").glob("part-*.jsonl")):
            for row in read_jsonl(path):
                index[row["solution_id"]] = {**row, "_run_dir": run_dir}
    return index


def local_matrix(run_dirs: list[Path], solution_ids: list[str]) -> np.ndarray:
    """Rows of flattened residual summaries, in the order of ``solution_ids``."""

    index = feature_index(run_dirs)
    missing = [sid for sid in solution_ids if sid not in index]
    if missing:
        raise KeyError(f"{len(missing)} solutions have no feature record, e.g. {missing[:2]}")
    first = index[solution_ids[0]]
    family = first["signal_names"].index(RESIDUAL_FAMILY)
    width = int(np.prod(first["array_shape"][1:]))
    matrix = np.empty((len(solution_ids), width), dtype=np.float32)
    by_archive: dict[Path, list[tuple[int, str]]] = defaultdict(list)
    for row, sid in enumerate(solution_ids):
        record = index[sid]
        by_archive[record["_run_dir"] / "model-run" / record["shard_path"]].append((row, sid))
    for archive, members in by_archive.items():
        expected = index[members[0][1]]["shard_sha256"]
        if sha256_file(archive) != expected:
            raise ValueError(f"{archive} differs from its feature record's hash")
        with np.load(archive) as data:
            for row, sid in members:
                array = data[index[sid]["shard_key"]]
                if list(array.shape) != first["array_shape"] or array.dtype != np.float32:
                    raise ValueError(f"{sid} has shape {array.shape} and dtype {array.dtype}")
                matrix[row] = array[family].reshape(-1)
    if not np.isfinite(matrix).all():
        raise ValueError("residual features contain NaN or infinity")
    return matrix
