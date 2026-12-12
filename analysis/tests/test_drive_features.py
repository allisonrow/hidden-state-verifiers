"""Staging and streaming residual features through a stand-in for Drive."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import analysis.common  # noqa: E402
from analysis import drive_features  # noqa: E402


class FakeRclone:
    """Copies ``fake:<path>`` from a local folder, the way rclone copyto would."""

    def __init__(self, remote_root: Path) -> None:
        self.remote_root = remote_root
        self.downloads = 0

    def download(self, remote: str, local: Path) -> None:
        self.downloads += 1
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.remote_root / remote.removeprefix("fake:"), local)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def drive(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis.common, "DISK_RESERVE_BYTES", 0)
    rng = np.random.default_rng(0)
    main, remote = tmp_path / "main", tmp_path / "remote"
    run = "main-test-run-v1"
    arrays = {}
    for part in range(3):
        name = f"part-{part:04d}"
        payload = {f"solution_{i:04d}": rng.normal(size=(3, 2, 4, 5)).astype(np.float32) for i in range(2)}
        rel = f"{run}/model-run/features/{name}.npz"
        (remote / rel).parent.mkdir(parents=True, exist_ok=True)
        np.savez(remote / rel, **payload)
        digest = _sha(remote / rel)
        records = []
        for i, key in enumerate(payload):
            sid = f"{run}:{part}:{i}"
            arrays[sid] = payload[key][0].reshape(-1)
            records.append({"solution_id": sid, "shard_path": f"features/{name}.npz", "shard_key": key,
                            "shard_sha256": digest, "signal_names": ["block_output", "attention_output", "mlp_output"],
                            "array_shape": [3, 2, 4, 5]})
        features = main / run / "model-run" / "features"
        features.mkdir(parents=True, exist_ok=True)
        (features / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        receipt = main / run / "model-run" / "transfer-receipts" / "features" / f"{name}.npz.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({"remote": f"fake:{rel}", "sha256": digest}))
    return main, remote, run, arrays, tmp_path


def test_stage_matrix_matches_the_residual_family(drive):
    main, remote, run, arrays, tmp = drive
    ids = sorted(arrays)[::-1]
    fake = FakeRclone(remote)
    path = drive_features.stage_matrix("train", run, ids, fake, main=main, out=tmp / "staged")
    matrix, order = drive_features.load_staged("train", tmp / "staged")
    assert order == ids and fake.downloads == 3
    np.testing.assert_array_equal(matrix, np.stack([arrays[s] for s in ids]))
    assert not list((tmp / "staged").glob("*.npz")) and path.exists()


def test_stream_scores_never_store_a_matrix(drive):
    main, remote, run, arrays, tmp = drive
    ids = sorted(arrays)
    weights = np.arange(40, dtype=np.float64)
    scores = drive_features.stream_scores(run, ids, lambda block, rows: block @ weights, FakeRclone(remote),
                                          main=main, scratch_root=tmp / "scratch")
    np.testing.assert_allclose(scores, [arrays[s] @ weights for s in ids], rtol=1e-6)
    assert not any((tmp / "scratch").rglob("*.npz"))


def test_parallel_streaming_gives_the_same_scores(drive):
    main, remote, run, arrays, tmp = drive
    ids = sorted(arrays)
    weights = np.arange(40, dtype=np.float64)
    serial = drive_features.stream_scores(run, ids, lambda block, rows: block @ weights, FakeRclone(remote),
                                          main=main, scratch_root=tmp / "s1", workers=1)
    parallel = drive_features.stream_scores(run, ids, lambda block, rows: block @ weights, FakeRclone(remote),
                                            main=main, scratch_root=tmp / "s2", workers=3)
    np.testing.assert_array_equal(serial, parallel)
    assert not any((tmp / "s2").rglob("*.npz"))


def test_a_changed_archive_is_refused(drive):
    main, remote, run, arrays, tmp = drive
    archive = remote / run / "model-run" / "features" / "part-0001.npz"
    np.savez(archive, solution_0000=np.zeros((3, 2, 4, 5), np.float32), solution_0001=np.zeros((3, 2, 4, 5), np.float32))
    with pytest.raises(ValueError, match="differs from its recorded hash"):
        drive_features.stage_matrix("train", run, sorted(arrays), FakeRclone(remote), main=main, out=tmp / "staged")


def test_disk_reserve_blocks_staging(drive, monkeypatch):
    main, remote, run, arrays, tmp = drive
    monkeypatch.setattr(analysis.common, "DISK_RESERVE_BYTES", 10**18)
    with pytest.raises(RuntimeError, match="disk reserve"):
        drive_features.stage_matrix("train", run, sorted(arrays), FakeRclone(remote), main=main, out=tmp / "staged")
