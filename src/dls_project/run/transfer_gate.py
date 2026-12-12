"""The storage gate that must pass before main-study GPU generation.

It builds a small synthetic run with the main study's shard layout and all
three feature families, then proves that the transfer path can:

1. upload every shard and verify each remote file's size and MD5;
2. resume after an upload killed partway, and after a crash between the copy
   and its receipt, without duplicate or corrupt remote files;
3. list the remote tree and match it to the local receipts;
4. restore every shard and parse it; and
5. keep credentials out of every saved file.

The remote test folder is removed at the end; the report keeps its listing.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from dls_project.io import write_jsonl_atomic
from dls_project.run.records import FeatureRecord
from dls_project.run.transfer import RECEIPTS, Mirror, Rclone, file_hashes, mirror_run, scan_for_secrets

SIGNALS = ("block_output", "attention_output", "mlp_output")
SUMMARIES = ("reasoning_endpoint", "answer_endpoint", "reasoning_mean", "prompt_to_reasoning_delta")


def build_synthetic_run(model_run: Path, *, shards: int = 3, solutions: int = 8,
                        layers: int = 36, hidden: int = 2560) -> None:
    """Write raw, feature, and capture shards shaped like Qwen3-4B's."""

    rng = np.random.default_rng(20261124)
    for shard in range(shards):
        name = f"part-{shard:04d}"
        arrays = {
            f"solution_{index:04d}": rng.standard_normal((len(SIGNALS), layers, len(SUMMARIES), hidden),
                                                         dtype=np.float32)
            for index in range(solutions)
        }
        archive = model_run / "features" / f"{name}.npz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        np.savez(archive, **arrays)
        _, _, digest = file_hashes(archive)
        raws, features, captures = [], [], []
        for index, key in enumerate(arrays):
            solution_id = f"gate-synthetic-v1:{index:02d}:{shard:04d}{index:012d}"
            raw = {"solution_id": solution_id, "text": "synthetic " * 200, "tokens": list(range(500))}
            raws.append(raw)
            raw_hash = format(abs(hash((shard, index))), "x").rjust(64, "0")[:64]
            features.append(FeatureRecord(
                schema_version=1, run_id="gate-synthetic-v1", solution_id=solution_id,
                problem_id=f"synthetic:{shard}", raw_record_sha256=raw_hash, signal_names=SIGNALS,
                layer_numbers=tuple(range(layers)), summary_names=SUMMARIES,
                token_positions={"answer_endpoint": 10}, source_dtype="float16", saved_dtype="float32",
                array_shape=arrays[key].shape, shard_path=f"features/{name}.npz", shard_key=key,
                shard_sha256=digest,
            ).to_dict())
            captures.append({"solution_id": solution_id})
        write_jsonl_atomic(model_run / "raw" / f"{name}.jsonl", raws)
        write_jsonl_atomic(model_run / "features" / f"{name}.jsonl", features)
        write_jsonl_atomic(model_run / "capture" / f"{name}.jsonl", captures)


def _kill_partway(rclone: Rclone, local: Path, remote: str, seconds: float) -> dict[str, Any]:
    """Start a slow copy and kill it before it can finish."""

    process = subprocess.Popen(
        rclone.command("copyto", str(local), remote, "--bwlimit", "2M"),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    time.sleep(seconds)
    finished_early = process.poll() is not None
    if not finished_early:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    return {"killed": not finished_early, "exit_code": process.returncode}


def run_upload_speed_check(rclone: Rclone, remote_root: str, work: Path, *, archives: int = 8,
                           workers: int = 4) -> dict[str, Any]:
    """Copy real-size feature shards (35 MiB archives, as Qwen3-4B writes)
    twice: one file at a time, then ``workers`` at once, as a session does.
    Every copy is verified by size and MD5 and receipted before its local
    archive is deleted; the remote folder is removed afterwards."""

    if work.exists():
        shutil.rmtree(work)
    report: dict[str, Any] = {"remote_root": remote_root, "files": 2 * archives, "parallel_workers": workers}
    verified = 0
    duplicates = 0
    for label, count in (("serial", 1), ("parallel", workers)):
        base = work / label
        model_run = base / "speed-synthetic-v1" / "model-run"
        build_synthetic_run(model_run, shards=archives)
        archive_mib = sum(path.stat().st_size for path in (model_run / "features").glob("*.npz")) / 2**20
        total_mib = sum(path.stat().st_size for path in model_run.rglob("*") if path.is_file()) / 2**20
        mirror = Mirror(rclone, base, f"{remote_root}/{label}")
        started = time.time()
        mirror_run(mirror, model_run, delete_features=True, workers=count)
        seconds = time.time() - started
        receipts = list((model_run / RECEIPTS / "features").glob("*.npz.json"))
        left = list((model_run / "features").glob("*.npz"))
        verified += len(receipts) if not left else 0
        names = [item["Path"] for item in rclone.list_tree(f"{remote_root}/{label}")]
        duplicates += len(names) - len(set(names)) + len(rclone.duplicate_dirs(f"{remote_root}/{label}"))
        report[f"{label}_seconds"] = round(seconds, 1)
        report[f"{label}_mib_per_second"] = round(total_mib / max(seconds, 1e-6), 1)
        report["archive_mib"] = round(archive_mib / archives, 1)
    report["files_verified"] = verified
    report["duplicates"] = duplicates
    report["speedup"] = round(report["parallel_mib_per_second"] / max(report["serial_mib_per_second"], 1e-6), 2)
    report["remote_test_folder_removed"] = rclone.purge(remote_root)
    report["passed"] = verified == 2 * archives and duplicates == 0
    shutil.rmtree(work, ignore_errors=True)
    return report


def run_transfer_gate(rclone: Rclone, remote_root: str, work: Path, secrets: list[str],
                      *, large_file_mib: int = 64, saved_roots: list[Path] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {"remote_root": remote_root, "checks": {}}
    checks = report["checks"]
    if work.exists():
        shutil.rmtree(work)
    base = work / "outputs"
    model_run = base / "gate-synthetic-v1" / "model-run"
    build_synthetic_run(model_run)
    originals = {
        path.relative_to(base).as_posix(): file_hashes(path)
        for path in sorted(base.rglob("*")) if path.is_file()
    }
    mirror = Mirror(rclone, base, remote_root)
    report["rclone"] = rclone.version()

    # 1. Upload and verify every shard; archives are deleted only after verification.
    started = time.time()
    # Four copies at once, as in a session, so the measured rate is the session's.
    counts = mirror_run(mirror, model_run, delete_features=True, workers=4)
    seconds = time.time() - started
    archives_left = sorted(path.name for path in (model_run / "features").glob("*.npz"))
    receipts = {path: mirror.receipt(base / path) for path in originals}
    checks["upload_and_verify"] = {
        "passed": all(receipts.values()) and not archives_left,
        "files": len(originals), "uploaded": counts["uploaded"], "local_archives_deleted": counts["deleted"],
        "mib_per_second": round(sum(v[0] for v in originals.values()) / 2**20 / max(seconds, 1e-6), 1),
    }

    # 2a. Kill an upload partway, then resume.
    large = base / "gate-synthetic-v1" / "model-run" / "features" / "part-9000.npz"
    large.write_bytes(np.random.default_rng(1).bytes(large_file_mib * 2**20))
    interruption = _kill_partway(rclone, large, mirror.remote_for(large), seconds=4)
    remote_dir, _, name = mirror.remote_for(large).rpartition("/")
    after_kill = rclone.entries(remote_dir, name)
    resumed = mirror.upload(large)
    after_resume = rclone.entries(remote_dir, name)
    checks["resume_after_killed_upload"] = {
        "passed": interruption["killed"] and len(after_resume) == 1 and resumed["md5"] == file_hashes(large)[1],
        "upload_was_killed": interruption["killed"],
        "remote_copies_after_kill": len(after_kill),
        "remote_copies_after_resume": len(after_resume),
    }

    # 2b. A crash after the copy but before the receipt: the retry must not duplicate.
    target = model_run / "raw" / "part-0001.jsonl"
    receipt_path = mirror.receipt_for(target)
    receipt_path.unlink()
    rclone.copy_file(target, mirror.remote_for(target))
    retried = mirror.upload(target)
    remote_dir, _, name = mirror.remote_for(target).rpartition("/")
    checks["resume_after_missing_receipt"] = {
        "passed": len(rclone.entries(remote_dir, name)) == 1 and retried["sha256"] == originals[
            target.relative_to(base).as_posix()][2],
    }

    # 3. The remote tree matches the receipts: one copy per path, same size and MD5.
    tree = rclone.list_tree(remote_root)
    by_path = Counter(item["Path"] for item in tree)
    expected = {path: digest for path, digest in originals.items()}
    expected[large.relative_to(base).as_posix()] = file_hashes(large)
    remote_index = {item["Path"]: item for item in tree}
    mismatches = [
        path for path, (size, md5, _) in expected.items()
        if path not in remote_index
        or int(remote_index[path]["Size"]) != size
        or (remote_index[path].get("Hashes") or {}).get("md5", "").lower() != md5
    ]
    duplicate_dirs = rclone.duplicate_dirs(remote_root)
    checks["remote_listing_matches"] = {
        "passed": not mismatches and all(count == 1 for count in by_path.values()) and not duplicate_dirs,
        "remote_files": len(tree), "duplicates": sorted(p for p, c in by_path.items() if c > 1),
        "duplicate_dirs": duplicate_dirs, "mismatches": mismatches,
    }

    # 4. Restore every original file and parse it.
    restore = work / "restored"
    problems = []
    for relative, (size, md5, sha) in originals.items():
        restored = mirror.restore(relative, restore / relative)
        if file_hashes(restored) != (size, md5, sha):
            problems.append(relative)
    parsed = 0
    for features in sorted((restore / "gate-synthetic-v1" / "model-run" / "features").glob("*.jsonl")):
        records = [FeatureRecord.from_dict(json.loads(line)) for line in features.read_text().splitlines()]
        with np.load(features.with_suffix(".npz")) as archive:
            for record in records:
                array = archive[record.shard_key]
                if tuple(array.shape) != record.array_shape or not np.isfinite(array).all():
                    problems.append(record.solution_id)
                parsed += 1
    checks["restore_and_parse"] = {"passed": not problems and parsed == 24, "solutions_parsed": parsed,
                                   "problems": problems}

    # 5. No credential in any saved file.
    roots = [work, *(saved_roots or [])]
    leaks = [str(path) for root in roots for path in scan_for_secrets(root, secrets)]
    checks["no_credentials_saved"] = {"passed": not leaks,
                                      "secret_strings_checked": len(secrets), "files_with_secrets": len(leaks)}

    report["remote_listing"] = sorted(by_path)
    report["remote_test_folder_removed"] = rclone.purge(remote_root)
    report["passed"] = all(check["passed"] for check in checks.values())
    return report
