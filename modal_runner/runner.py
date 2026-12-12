"""Job inputs and the collection workflow, independent of the Modal SDK.

One Modal call runs a list of jobs in order on one GPU. Each job is one run
ID with its own Drive folder. For each job the worker:

1. restores the run from Drive without downloading feature archives. Raw,
   capture, and feature records are downloaded and checked against Drive's
   size and MD5. Each archive gets a receipt from Drive's own size, MD5, and
   SHA-256, and the state pass accepts that receipt when its SHA-256 matches
   the hash in the shard's feature records. A shard whose receipt is missing
   or does not match has its states read again; nothing else is redone;
2. for a job whose first batch has not passed, generates the first five
   problems, reads their states, runs the first-batch checks, and confirms
   that those files reach Drive before any other work;
3. generates everything else in one batch, then reads the remaining states.

Finished files upload in the background while the GPU works. When a job's
state pass ends, its remaining uploads continue while the next job
generates, so the GPU waits for Drive only after the last job.

A launch has two fixed clock times. After ``stop_at`` no new problem starts;
answers in progress get a short grace and are then dropped, and the state
pass and uploads use the rest of the reserve. Everything ends by
``hard_stop_at``. Both are absolute times, so a worker that Modal restarts
after a preemption keeps the same limits. A GPU step that writes no new
shard for ``STALL_SECONDS`` is stopped and the launch ends.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

from modal_runner import session as session_tools
from dls_project.io import write_json_atomic
from dls_project.run.preflight import frozen_inputs_for, prepare_smoke_manifest
from dls_project.run.transfer import (
    RECEIPTS, Mirror, Rclone, TransferError, _md5_of, file_hashes, mirror_run, scan_for_secrets, secret_strings,
)

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    # MathArena with a 16,384-token cap.
    "matharena": ROOT / "artifacts/modal/matharena-v2/config.yaml",
    **{
        f"math-{split}-{block}": ROOT / f"artifacts/modal/math-expansion-v1/math-{split}-{block}/config.yaml"
        for split in ("train", "test")
        for block in (1, 2, 3)
    },
    # Qwen3-1.7B non-thinking candidates 9-64 on the 140 panel problems.
    "small-panel": ROOT / "artifacts/modal/small-panel-extension-v1/config.yaml",
    # Additions staged by modal_runner/prepare_scale_logic.py: Qwen3-1.7B
    # non-thinking on the Qwen3-4B MATH problems it lacks, and 200 more
    # Qwen3-4B ZebraLogic test puzzles.
    **{
        job: ROOT / f"artifacts/modal/scale-logic-v1/{job}/config.yaml"
        for job in ("small-math-train", "small-math-test", "large-logic")
    },
}
DEFAULT_ORDER = ("matharena", "math-train-1", "math-train-2", "math-train-3", "math-test-1", "math-test-2",
                 "math-test-3", "small-panel", "large-logic", "small-math-train", "small-math-test")
# Jobs whose state pass runs alongside generation on the same GPU (see
# collect_job_overlapped). Their configs lower vLLM's memory share to leave
# room for it. A Qwen3-4B state pass would not fit, so 4B jobs run in order.
OVERLAPPED_JOBS = frozenset({"small-panel", "small-math-train", "small-math-test"})
INPUT_FILES = ("problem-list.jsonl", "manifest.json", "assignments.jsonl")
DRIVE_ROOT = "dlsdrive:DLS-main-study"
LOCKS = "_modal-locks"
SECRET_ENV = "DLS_RCLONE_CONFIG_B64"

FIRST_BATCH = 5
# After stop_at, answers in progress get this long before they are dropped.
# A lone 16,384-token answer takes about two minutes on an A100.
GENERATION_GRACE_SECONDS = 600
# The reserve between stop_at and hard_stop_at: generation grace, the state
# pass for what was generated, and the last uploads.
RESERVE_SECONDS = 1800
# The state pass starts no new shard this long before hard_stop_at, leaving
# that time for uploads. Shards without states are read on the next launch.
UPLOAD_RESERVE_SECONDS = 900
# rclone stops this long before hard_stop_at, so the worker returns in time.
EXIT_MARGIN_SECONDS = 60
# A GPU step that writes no new shard for this long is stopped. On an A100
# the first shard of a job appears about four minutes after the process
# starts, and later shards arrive seconds apart.
STALL_SECONDS = 1500
# A GPU step still running this long after its own time budget should have
# ended it is stopped, so the worker always returns by hard_stop_at.
KILL_SLACK_SECONDS = 300
# A run claim not refreshed for this long has expired; workers refresh theirs
# with each heartbeat and delete them when they finish.
CLAIM_SECONDS = 900
# Copies at once while the GPU works. Four copies reach 10 to 17 MiB/s; the
# 1.7B extension writes about 20 GiB of archives in about
# 40 minutes, so uploads must keep pace with the state pass.
UPLOAD_WORKERS = 8
# The last uploads hold the GPU idle, so they use more copies at once.
FINAL_UPLOAD_WORKERS = 16
# In an overlapped job, a state pass starts during generation once this many
# raw shards wait for states, so each model load reads a useful amount; after
# generation ends it reads whatever is left.
OVERLAP_MIN_SHARDS = 10
OVERLAP_POLL_SECONDS = 10.0
SWEEP_SECONDS = 30
HEARTBEAT_SECONDS = 300
RESTORED_FILE = re.compile(r"model-run/(first-chunk-check\.json|(raw|capture|features)/part-\d{4}\.jsonl)")
ARCHIVE_FILE = re.compile(r"model-run/features/part-\d{4}\.npz")


def say(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] {message}", flush=True)


# Job inputs ----------------------------------------------------------------

def load_job(job: str) -> tuple[dict, dict]:
    if job not in JOBS:
        raise ValueError(f"Choose a job from {', '.join(JOBS)}")
    config = JOBS[job]
    if not config.exists():
        raise FileNotFoundError(f"{config} is missing; see modal_runner/README.md")
    problems, manifest, _ = frozen_inputs_for(config)
    plan = prepare_smoke_manifest(config, problems, manifest)
    payload = {
        "job": job,
        "config": yaml.safe_load(config.read_text()),
        "inputs": {name: (manifest.parent / name).read_bytes() for name in INPUT_FILES},
    }
    return payload, plan


def stage_inputs(payload: dict, folder: Path) -> tuple[Path, dict]:
    """Write one job's config and frozen inputs. The preflight hashes the
    source tree at ``folder.parent``, so on Modal each job's folder sits
    directly under the runtime root that holds ``src``."""

    folder.mkdir(exist_ok=True)
    config = folder / "config.yaml"
    config.write_text(yaml.safe_dump(dict(payload["config"], frozen_inputs_dir=str(folder)), sort_keys=False))
    for name in INPUT_FILES:
        (folder / name).write_bytes(payload["inputs"][name])
    plan = prepare_smoke_manifest(config, folder / "problem-list.jsonl", folder / "manifest.json")
    return config, plan


def plan_schedule(budget_dollars: float, dollars_per_hour: float, now: float | None = None) -> dict[str, float]:
    """Clock times for a launch that may spend at most ``budget_dollars``,
    including the reserve."""

    now = time.time() if now is None else now
    seconds = budget_dollars / dollars_per_hour * 3600
    if seconds < RESERVE_SECONDS + 1800:
        raise ValueError(f"${budget_dollars:.2f} buys {seconds / 60:.0f} minutes, too little for one job and the "
                         f"{RESERVE_SECONDS // 60}-minute reserve")
    if seconds > 86400 - 900:
        raise ValueError("Modal runs a call for at most 24 hours; give a smaller budget")
    return {"launched_at": now, "stop_at": now + seconds - RESERVE_SECONDS, "hard_stop_at": now + seconds,
            "dollars_per_hour": dollars_per_hour}


# Drive tools -----------------------------------------------------------------

class ModalMirror(Mirror):
    """Remember verified feature archives for the lifetime of one worker, so
    repeated sweeps do not hash every archive again."""

    def __init__(self, rclone: Rclone, base: Path, remote_root: str) -> None:
        super().__init__(rclone, base, remote_root)
        self._verified_archives: dict[Path, tuple[tuple[int, ...], dict]] = {}

    def upload(self, path: Path, *, delete_after: bool = False, attempts: int = 3) -> dict:
        if path.suffix != ".npz" or delete_after:
            return super().upload(path, delete_after=delete_after, attempts=attempts)

        stat = path.stat()
        version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._verified_archives.get(path)
        if cached is not None and cached[0] == version:
            return cached[1]
        receipt = super().upload(path, attempts=attempts)
        self._verified_archives[path] = (version, receipt)
        return receipt


class ModalSession(session_tools.Session):
    """One job's view of its run. The credential scan covers only this run's
    files, and each sweep sets its own number of upload workers."""

    def secret_hits(self) -> list[Path]:
        return scan_for_secrets(self.model_run, self.secrets)

    def sweep(self, *, generation_only: bool = False, include_metadata: bool = False,
              workers: int = UPLOAD_WORKERS) -> dict[str, int]:
        if self.mirror is None:
            return {"uploaded": 0, "deleted": 0}
        with self._lock:
            hits = self.secret_hits()
            if hits:
                for path in hits:
                    path.unlink()
                self.stopped_for_secret = True
                self.pause_file.touch()
                # Names only; the secret itself is never written anywhere.
                self.log(f"CREDENTIAL_FOUND in {len(hits)} files, which were deleted and not uploaded; work stops")
                raise RuntimeError("a saved file contained a credential")
            return mirror_run(self.mirror, self.model_run, delete_features=False, generation_only=generation_only,
                              include_metadata=include_metadata, workers=workers)

    @contextmanager
    def background_mirror(self, *, generation_only: bool = True):
        """Upload finished files while a GPU step runs. Leaving the block does
        not wait for a sweep in progress, so the GPU never idles while
        archives upload. That sweep finishes in the background; every later
        sweep takes the same lock,
        so the next explicit sweep, the drainer, and the final check all
        start after it. A sweep that finds a credential still creates the
        pause file, which the next ``check_not_paused`` reads."""

        stop = threading.Event()
        failures: list[str] = []

        def loop() -> None:
            while not stop.wait(self.interval):
                try:
                    self.sweep(generation_only=generation_only)
                except Exception as error:  # a failed sweep keeps every local file
                    failures.append(f"{type(error).__name__}: {str(error)[-300:]}")
                    self.log(f"MIRROR_SWEEP_FAILED: {failures[-1]}")
                    if self.stopped_for_secret:
                        return

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield failures
        finally:
            stop.set()

    def unverified(self) -> list[str]:
        """Files in the run with no receipt, or whose content changed after
        their receipt. Archives never change after they are written."""

        found = []
        for path in sorted(self.model_run.rglob("*")):
            if not path.is_file() or RECEIPTS in path.relative_to(self.model_run).parts:
                continue
            receipt = self.mirror.receipt(path)
            if receipt is None or (path.suffix != ".npz" and receipt.get("sha256") != file_hashes(path)[2]):
                found.append(path.relative_to(self.model_run).as_posix())
        return found


def extract_rclone(archive: Path, destination: Path) -> Path:
    if session_tools.sha256_file(archive) != session_tools.RCLONE_SHA256:
        raise ValueError("rclone archive differs from the project's pinned SHA-256")
    with zipfile.ZipFile(archive) as package:
        name, = (name for name in package.namelist() if name.endswith("/rclone"))
        with package.open(name) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)
    destination.chmod(0o700)
    return destination


def drive_probe(mirror: Mirror, label: str, scratch: Path) -> None:
    original = mirror.base / "_modal-probes" / f"{label}.json"
    write_json_atomic(original, {"session": label})
    verified = mirror.upload(original)
    recovered = scratch / "recovered-probe.json"
    mirror.rclone.run("copyto", verified["remote"], str(recovered))
    size, md5, sha256 = file_hashes(recovered)
    if (size, md5, sha256) != (verified["size"], verified["md5"], verified["sha256"]):
        raise ValueError("Drive probe changed on download")


def publish_receipts(session: session_tools.Session) -> None:
    # Keep exported receipts outside the resume tree, which rebuilds its own receipts.
    source = session.model_run / RECEIPTS / "features"
    if not session.first_check_passed() or session.stopped_for_secret or not source.is_dir():
        return
    index = f"{session.mirror.remote_root}/_modal-index/{session.run_id}/features"
    session.mirror.rclone.run("copy", str(source), index, "--include", "*.npz.json")


def _claims_dir(mirror: Mirror) -> str:
    return f"{mirror.remote_root}/{LOCKS}"


def live_claims(mirror: Mirror, run_id: str) -> list[dict[str, Any]]:
    """Every unexpired claim on ``run_id``, from Drive."""

    found = []
    for item in mirror.rclone.list_tree(_claims_dir(mirror)):
        if item["Name"].startswith(f"{run_id}--") and item["Name"].endswith(".json"):
            held = json.loads(mirror.rclone.run("cat", f"{_claims_dir(mirror)}/{item['Path']}").stdout or "{}")
            if float(held.get("expires_at", 0)) > time.time():
                found.append(held)
    return found


def write_claims(mirror: Mirror, run_ids: list[str], launch_id: str) -> None:
    for run_id in run_ids:
        path = mirror.base / LOCKS / f"{run_id}--{launch_id}.json"
        write_json_atomic(path, {"run_id": run_id, "launch_id": launch_id,
                                 "expires_at": time.time() + CLAIM_SECONDS})
        mirror.upload(path)


def release_claims(mirror: Mirror, run_ids: list[str], launch_id: str) -> None:
    # After rclone's deadline this cannot run; the claims then expire on their own.
    for run_id in run_ids:
        try:
            mirror.rclone.run("deletefile", f"{_claims_dir(mirror)}/{run_id}--{launch_id}.json", check=False)
        except TransferError as error:
            say(f"CLAIM_NOT_RELEASED {run_id}: {error}; it expires within {CLAIM_SECONDS // 60} minutes")


def claim_runs(mirror: Mirror, run_ids: list[str], launch_id: str) -> None:
    """Hold these runs for this launch. Each launch writes its own claim file
    and then checks again, so two launches that claim a run at the same
    moment both stop rather than both proceed. A worker restarted for the
    same launch reuses its claim. A claim expires CLAIM_SECONDS after its last
    refresh, so a worker that dies blocks a new launch only briefly."""

    def others(run_id: str) -> list[dict[str, Any]]:
        return [held for held in live_claims(mirror, run_id) if held.get("launch_id") != launch_id]

    for run_id in run_ids:
        held = others(run_id)
        if held:
            raise RuntimeError(f"{run_id} is held by launch {held[0].get('launch_id')} until at least "
                               f"{time.strftime('%H:%M UTC', time.gmtime(held[0]['expires_at']))}")
    write_claims(mirror, run_ids, launch_id)
    for run_id in run_ids:
        held = others(run_id)
        if held:
            release_claims(mirror, run_ids, launch_id)
            raise RuntimeError(f"{run_id} was claimed at the same time by launch {held[0].get('launch_id')}; "
                               f"this launch stopped")


def restore_light(session: ModalSession) -> dict[str, Any]:
    """Rebuild a run's local state from Drive without its feature archives.

    Raw, capture, and feature records and the first-batch check are
    downloaded and must match Drive's size and MD5. Each archive gets a
    receipt from Drive's listing; the state pass accepts it only when its
    SHA-256 equals the hash in that shard's feature records."""

    rclone = session.mirror.rclone
    remote = session.remote_run()
    entries = rclone.list_tree(remote)
    paths = [item["Path"] for item in entries]
    duplicates = sorted({path for path in paths if paths.count(path) > 1})
    duplicate_dirs = rclone.duplicate_dirs(remote) if entries else []
    if duplicates or duplicate_dirs:
        raise TransferError(f"Drive holds duplicate files {duplicates[:5]} or folders {duplicate_dirs[:5]} "
                            f"for {session.run_id}")
    local_run = session.work / session.run_id
    wanted = [item for item in entries if RESTORED_FILE.fullmatch(item["Path"])]
    archives = [item for item in entries if ARCHIVE_FILE.fullmatch(item["Path"])]
    report: dict[str, Any] = {"remote": remote, "files_on_drive": len(entries), "downloaded": len(wanted),
                              "archive_receipts": 0, "archives_without_sha256": [], "mismatches": []}
    if wanted:
        # The file list lives outside the run, so it is never uploaded.
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as listing:
            listing.write("".join(f"{item['Path']}\n" for item in wanted))
            listing.flush()
            rclone.run("copy", remote, str(local_run), "--files-from-raw", listing.name, "--no-traverse",
                       "--retries", str(rclone.retries), "--transfers", "8", timeout=3600)
    restored_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for item in wanted:
        local = local_run / item["Path"]
        if not local.exists():
            report["mismatches"].append(f"{item['Path']} was not downloaded")
            continue
        size, md5, sha = file_hashes(local)
        drive_sha = (item.get("Hashes") or {}).get("sha256")
        if size != int(item.get("Size", -1)) or md5 != _md5_of(item) or (drive_sha and drive_sha.lower() != sha):
            report["mismatches"].append(f"{item['Path']} differs from Drive's listing")
            continue
        write_json_atomic(session.mirror.receipt_for(local), {
            "schema_version": 1, "local_path": session.mirror.relative(local).as_posix(),
            "remote": f"{remote}/{item['Path']}", "size": size, "md5": md5, "sha256": sha,
            "verified_at": restored_at, "restored_from_remote_listing": True,
        })
    for item in archives:
        sha = (item.get("Hashes") or {}).get("sha256")
        md5 = _md5_of(item)
        if not sha or not md5:
            # Without Drive's hashes the archive cannot stand in for a local
            # copy, so that shard's states are read again.
            report["archives_without_sha256"].append(item["Path"])
            continue
        local = local_run / item["Path"]
        write_json_atomic(session.mirror.receipt_for(local), {
            "schema_version": 1, "local_path": session.mirror.relative(local).as_posix(),
            "remote": f"{remote}/{item['Path']}", "size": int(item["Size"]), "md5": md5, "sha256": sha.lower(),
            "verified_at": restored_at, "restored_from_remote_listing": True, "downloaded": False,
        })
        report["archive_receipts"] += 1
    if report["mismatches"]:
        raise TransferError(f"restore from Drive failed: {report['mismatches'][:5]}")
    raw = sorted(path.stem for path in (session.model_run / "raw").glob("part-*.jsonl"))
    report["raw_shards"] = len(raw)
    report["needs_states"] = session.needs_states() if raw else []
    for name in report["needs_states"]:
        # Its states are read again. Drop the old records and every receipt
        # for the shard, so the new archive and records all upload and Drive
        # never pairs a new archive with old records.
        for relative in (f"features/{name}.jsonl", f"capture/{name}.jsonl", f"features/{name}.npz"):
            path = session.model_run / relative
            session.mirror.receipt_for(path).unlink(missing_ok=True)
            if path.suffix == ".jsonl":
                path.unlink(missing_ok=True)
    report["first_check_passed"] = session.first_check_passed()
    report["archives_downloaded"] = len(list((session.model_run / "features").glob("*.npz")))
    return report


def fetch_archives(session: ModalSession, names: list[str]) -> list[str]:
    """Download and verify the archives of shards whose states are complete
    only through Drive receipts. The first-batch feature check reads local
    archives, so a run interrupted after its first batch reached Drive but
    before the check was saved needs them back."""

    fetched = []
    for name in names:
        archive = session.model_run / "features" / f"{name}.npz"
        if not archive.exists() and session.mirror.receipt(archive) is not None:
            session.mirror.restore(session.mirror.relative(archive).as_posix(), archive)
            fetched.append(name)
    return fetched


class Drainer:
    """Finish each job's uploads in the background while later jobs run."""

    def __init__(self) -> None:
        self.workers = UPLOAD_WORKERS
        self.threads: list[tuple[ModalSession, threading.Thread]] = []
        self.results: dict[str, dict[str, Any]] = {}

    def start(self, session: ModalSession) -> None:
        thread = threading.Thread(target=self._drain, args=(session,), daemon=True)
        thread.start()
        self.threads.append((session, thread))

    def _drain(self, session: ModalSession) -> None:
        started = time.monotonic()
        failures = 0
        while True:
            try:
                session.sweep(include_metadata=True, workers=self.workers)
                left = session.unverified()
                if not left:
                    publish_receipts(session)
                    self.results[session.run_id] = {"verified": True, "seconds": round(time.monotonic() - started, 1),
                                                    "failed_sweeps": failures}
                    say(f"UPLOADS_VERIFIED {session.run_id} in {time.monotonic() - started:.0f} s")
                    return
            except Exception as error:  # a failed sweep keeps every local file
                failures += 1
                say(f"UPLOAD_SWEEP_FAILED {session.run_id}: {type(error).__name__}: {str(error)[-300:]}")
                if session.stopped_for_secret:
                    self.results[session.run_id] = {"verified": False, "error": "credential found"}
                    return
            left_seconds = session.mirror.rclone.seconds_left()
            if left_seconds is not None and left_seconds <= 0:
                self.results[session.run_id] = {"verified": False, "unverified": session.unverified()[:20]}
                return
            time.sleep(SWEEP_SECONDS)

    def finish(self) -> dict[str, dict[str, Any]]:
        """Wait for every job's uploads, with more copies at once, since the
        GPU has no more work. rclone's deadline bounds the wait."""

        self.workers = FINAL_UPLOAD_WORKERS
        for _, thread in self.threads:
            thread.join()
        return self.results


# GPU steps -------------------------------------------------------------------

class Stalled(RuntimeError):
    pass


def _stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_watched(command: list[str], progress: Callable[[], int], *, env: dict[str, str] | None = None,
                stall_seconds: float = STALL_SECONDS, poll: float = 15.0, kill_at: float | None = None) -> int:
    """Run a GPU step. Stop it if ``progress()`` does not change for
    ``stall_seconds``, or at the clock time ``kill_at`` whatever it is doing.
    The step's own time budget normally ends it well before ``kill_at``."""

    process = subprocess.Popen(command, env=env)
    last, changed = progress(), time.monotonic()
    step = command[3] if len(command) > 3 else command[0]
    while True:
        try:
            return process.wait(timeout=poll)
        except subprocess.TimeoutExpired:
            pass
        if kill_at is not None and time.time() >= kill_at:
            _stop(process)
            raise Stalled(f"{step} was still running at its hard stop time and was stopped")
        current = progress()
        if current != last:
            last, changed = current, time.monotonic()
        elif time.monotonic() - changed > stall_seconds:
            _stop(process)
            raise Stalled(f"{step} wrote nothing new for {stall_seconds:.0f} s and was stopped")


def count(folder: Path, pattern: str) -> int:
    return len(list(folder.glob(pattern)))


@dataclass
class Launch:
    """The worker's settings and shared state across jobs."""

    schedule: dict[str, float]
    pause_file: Path
    label: str
    drainer: Drainer = field(default_factory=Drainer)

    def seconds_until(self, key: str, margin: float = 0.0) -> float:
        return self.schedule[key] - margin - time.time()

    def check_not_paused(self) -> None:
        # A sweep that finds the credential in a saved file creates the pause file.
        if self.pause_file.exists():
            raise RuntimeError("work paused: a saved file contained the credential, or the launch was stopped")

    # Overridden in tests, which have no GPU.
    def preflight(self, session: ModalSession, config: Path) -> Path:
        preflight = session.session_dir / "preflight"
        subprocess.run(session_tools.project_command(
            "stage1-preflight", "--config", str(config), "--output-dir", str(preflight),
        ), env=session_tools.gpu_env(), check=True,
            timeout=max(60.0, min(1800.0, self.seconds_until("hard_stop_at", UPLOAD_RESERVE_SECONDS))))
        report = json.loads((preflight / "preflight.json").read_text())
        if report["status"] != "passed" or report.get("warnings"):
            raise RuntimeError(f"GPU preflight did not pass cleanly: {report.get('warnings')}")
        return preflight

    def generate(self, session: ModalSession, config: Path, preflight: Path, skip: list[str], tag: str) -> dict:
        budget = self.seconds_until("stop_at")
        if budget <= 0:
            return {"exit_code": 0, "skipped": "stop time reached"}
        skip_file = session.session_dir / f"skip-{tag}.json"
        skip_file.write_text(json.dumps(skip))
        abort_after = budget + GENERATION_GRACE_SECONDS
        started = time.time()
        with session_tools.Monitor() as monitor:
            code = run_watched(session_tools.project_command(
                "stage2-vllm-generate", "--config", str(config), "--preflight-dir", str(preflight),
                "--output-dir", str(session.model_run), "--skip-shards", str(skip_file), "--group", "0/1",
                "--status-output", str(session.session_dir / f"generation-status-{tag}.json"),
                "--pause-file", str(self.pause_file), "--time-budget-seconds", f"{budget:.0f}",
                "--abort-after-seconds", f"{abort_after:.0f}",
            ), lambda: count(session.model_run / "raw", "part-*.jsonl"), env=session_tools.gpu_env(),
                kill_at=self.schedule["stop_at"] + GENERATION_GRACE_SECONDS + KILL_SLACK_SECONDS)
        seconds = time.time() - started
        result: dict[str, Any] = {"exit_code": code, "process_seconds": round(seconds, 1),
                                  "gpu_peak_mib": monitor.report()["gpu_peak_mib"]}
        produced = session.model_run / "generation-summaries" / "group-0-of-1.json"
        if produced.exists():
            kept = produced.with_name(f"{tag}-{self.label}.json")
            produced.replace(kept)
            item = json.loads(kept.read_text())
            engine = float(item.get("engine_seconds") or 0)
            result.update(tokens=item.get("generated_tokens"), engine_seconds=round(engine, 1),
                          tokens_per_second=item.get("tokens_per_second"),
                          seconds_outside_engine=round(seconds - engine, 1))
        return result

    def read_states(self, session: ModalSession, config: Path, preflight: Path, shards: list[str],
                    tag: str) -> dict:
        budget = self.seconds_until("hard_stop_at", UPLOAD_RESERVE_SECONDS)
        if budget <= 0:
            return {"exit_code": 0, "skipped": "upload reserve reached"}
        started = time.time()
        with session_tools.Monitor() as monitor:
            code = run_watched(session_tools.project_command(
                "stage2-state-pass", "--config", str(config), "--preflight-dir", str(preflight),
                "--run-dir", str(session.model_run), "--group", "0/1", "--only-shards", ",".join(shards),
                "--status-output", str(session.session_dir / f"state-pass-status-{tag}.json"),
                "--pause-file", str(self.pause_file), "--time-budget-seconds", f"{budget:.0f}",
            ), lambda: count(session.model_run / "capture", "part-*.jsonl"), env=session_tools.gpu_env(),
                kill_at=self.schedule["hard_stop_at"] - UPLOAD_RESERVE_SECONDS + KILL_SLACK_SECONDS)
        return {"exit_code": code, "process_seconds": round(time.time() - started, 1),
                "gpu_peak_mib": monitor.report()["gpu_peak_mib"]}

    def check_first_batch(self, session: ModalSession, config: Path, preflight: Path,
                          shards: list[str]) -> dict:
        return session_tools.real_steps(session, config, preflight)["check_first_batch"](shards)


def collect_job(launch: Launch, session: ModalSession, config: Path, plan: dict) -> dict[str, Any]:
    """Collect one job. Raises on any failure that should stop the launch."""

    report: dict[str, Any] = {"run_id": plan["run_id"], "session": session.label, "steps": []}
    restored = restore_light(session)
    report["restored"] = {key: value if key != "needs_states" else len(value) for key, value in restored.items()}
    found = session_tools.check_raw_against_plan(session.model_run, plan)
    if found:
        raise RuntimeError(f"Saved raw shards disagree with the frozen plan: {found[:5]}")
    if (session.model_run / "first-chunk-check.json").exists() and not session.first_check_passed():
        raise RuntimeError(f"{plan['run_id']}: a saved first-batch check failed. Inspect it before resuming.")
    names = [session_tools.shard_name(index) for index in range(len(plan["problems"]))]
    missing = lambda: [name for name in names if not session.raw_exists(name)]
    say(f"JOB {plan['run_id']}: restored {restored['raw_shards']} raw shards "
        f"({restored['archive_receipts']} archives checked on Drive, {restored['archives_downloaded']} downloaded), "
        f"{len(restored['needs_states'])} need states, {len(missing())} to generate")
    if not missing() and not session.needs_states() and session.first_check_passed():
        report["status"] = "complete before this launch"
        return report
    if launch.seconds_until("stop_at") <= 0 and not session.needs_states():
        report["status"] = "not started: stop time reached"
        return report

    preflight = launch.preflight(session, config)
    if not session.first_check_passed():
        first = names[:FIRST_BATCH]
        if any(not session.raw_exists(name) for name in first):
            with session.background_mirror(generation_only=True):
                step = launch.generate(session, config, preflight, [n for n in names if n not in first], "first")
            report["steps"].append({"step": "generate first batch", **step})
            launch.check_not_paused()
            if step["exit_code"] != 0:
                raise RuntimeError(f"{plan['run_id']}: first-batch generation failed: {step}")
        if any(not session.raw_exists(name) for name in first):
            report["status"] = "stopped before the first batch finished"
            return report
        pending = [name for name in first if not session.states_complete(name)]
        if pending:
            with session.background_mirror(generation_only=False):
                step = launch.read_states(session, config, preflight, pending, "first")
            report["steps"].append({"step": "states first batch", **step})
            launch.check_not_paused()
            if step["exit_code"] != 0 or any(not session.states_complete(name) for name in first):
                raise RuntimeError(f"{plan['run_id']}: first-batch state pass failed: {step}")
        fetched = fetch_archives(session, first)
        if fetched:
            say(f"FETCHED {len(fetched)} first-batch archives from Drive for the check")
        verdict = launch.check_first_batch(session, config, preflight, first)
        write_json_atomic(session.model_run / "first-chunk-check.json", verdict)
        report["first_batch_check"] = {key: value for key, value in verdict.items() if key != "shards"}
        if not verdict.get("passed"):
            session.sweep(include_metadata=True)
            raise RuntimeError(f"{plan['run_id']}: first-batch check failed: {verdict.get('reason')}")
        # Confirm Drive storage for this run before the bulk of the work.
        started = time.monotonic()
        session.sweep(include_metadata=True)
        if session.unverified():
            raise RuntimeError(f"{plan['run_id']}: first-batch files did not verify on Drive")
        say(f"FIRST_BATCH_PASSED {plan['run_id']}: worst log-probability difference "
            f"{verdict.get('worst_mean_logprob_difference')}; on Drive in {time.monotonic() - started:.0f} s")

    to_generate = missing()
    if to_generate and launch.seconds_until("stop_at") > 0:
        say(f"GENERATING {len(to_generate)} problems for {plan['run_id']}")
        with session.background_mirror(generation_only=True):
            step = launch.generate(session, config, preflight, [n for n in names if n not in to_generate], "rest")
        report["steps"].append({"step": "generate rest", **step})
        launch.check_not_paused()
        if step["exit_code"] != 0:
            raise RuntimeError(f"{plan['run_id']}: generation failed: {step}")
    pending = session.needs_states()
    if pending:
        say(f"READING STATES for {len(pending)} shards of {plan['run_id']}")
        with session.background_mirror(generation_only=False):
            step = launch.read_states(session, config, preflight, pending, "rest")
        report["steps"].append({"step": "states rest", **step})
        launch.check_not_paused()
        if step["exit_code"] != 0:
            raise RuntimeError(f"{plan['run_id']}: state pass failed: {step}")
    left = missing()
    report["problems_without_raw"] = len(left)
    report["shards_without_states"] = len(session.needs_states())
    report["status"] = "complete" if not left and not report["shards_without_states"] else "stopped at time limit"
    return report


def unverified_among(session: ModalSession, names: list[str]) -> list[str]:
    """The files of these shards, and the first-batch verdict, that are not
    yet verified on Drive. Other shards keep arriving in an overlapped job,
    so the first-batch confirmation looks only at its own files."""

    wanted = {"first-chunk-check.json"} | {
        f"{folder}/{name}.{suffix}" for name in names
        for folder, suffix in (("raw", "jsonl"), ("capture", "jsonl"), ("features", "jsonl"), ("features", "npz"))
    }
    return [path for path in session.unverified() if path in wanted]


def collect_job_overlapped(launch: Launch, session: ModalSession, config: Path, plan: dict) -> dict[str, Any]:
    """Collect one job with a single generation process for all of it and the
    state pass running alongside on the same GPU. Raises on any failure that
    should stop the launch.

    ``collect_job`` generates the first batch, reads its states, checks it,
    confirms it on Drive, starts a second engine for the rest, and reads every
    remaining state after generation ends, so the GPU idles through two engine
    starts, the first batch's tail, the check, and the Drive confirmation, and
    a whole job's archives reach Drive only at the end. Here generation runs
    in a background thread from the start. The first batch still gets the
    same check, on the first five problems to finish (the lowest-numbered
    when several finish within one poll), because problem 0 can finish last
    and waiting for problems 0-4 would hold every state read until generation
    ends. Until the check passes no other shard's states are read. A failed
    check pauses generation (problems in flight finish, nothing new starts)
    and stops the launch, so at most a few minutes of generation run before
    the verdict. Once the check passes, states are read in batches of at
    least ``OVERLAP_MIN_SHARDS`` while generation continues, and whatever is
    left after it ends. Archives therefore upload throughout the job.

    The state pass and the generation engine share the GPU; the config's
    lower ``gpu_memory_utilization`` leaves room for the state pass, whose
    measured worst case for Qwen3-1.7B is 3.75 GiB. A state pass changes no generated
    token: the two run in separate processes, and each solution's sampling
    depends only on its own seed."""

    report: dict[str, Any] = {"run_id": plan["run_id"], "session": session.label, "steps": [], "overlapped": True}
    restored = restore_light(session)
    report["restored"] = {key: value if key != "needs_states" else len(value) for key, value in restored.items()}
    found = session_tools.check_raw_against_plan(session.model_run, plan)
    if found:
        raise RuntimeError(f"Saved raw shards disagree with the frozen plan: {found[:5]}")
    if (session.model_run / "first-chunk-check.json").exists() and not session.first_check_passed():
        raise RuntimeError(f"{plan['run_id']}: a saved first-batch check failed. Inspect it before resuming.")
    names = [session_tools.shard_name(index) for index in range(len(plan["problems"]))]
    missing = lambda: [name for name in names if not session.raw_exists(name)]
    say(f"JOB {plan['run_id']}: restored {restored['raw_shards']} raw shards "
        f"({restored['archive_receipts']} archives checked on Drive, {restored['archives_downloaded']} downloaded), "
        f"{len(restored['needs_states'])} need states, {len(missing())} to generate; states read during generation")
    if not missing() and not session.needs_states() and session.first_check_passed():
        report["status"] = "complete before this launch"
        return report
    if launch.seconds_until("stop_at") <= 0 and not session.needs_states():
        report["status"] = "not started: stop time reached"
        return report

    preflight = launch.preflight(session, config)
    generation: dict[str, Any] = {}
    thread = None
    to_generate = missing()
    if to_generate and launch.seconds_until("stop_at") > 0:
        def run_generation() -> None:
            try:
                generation.update(launch.generate(session, config, preflight,
                                                  [name for name in names if name not in to_generate], "all"))
            except Exception as error:  # reported after the state pass has read what exists
                generation["error"] = f"{type(error).__name__}: {str(error)[-500:]}"

        say(f"GENERATING {len(to_generate)} problems for {plan['run_id']}")
        thread = threading.Thread(target=run_generation, daemon=True)
        thread.start()

    passes = 0

    def read(shards: list[str], tag: str) -> None:
        nonlocal passes
        passes += 1
        step = launch.read_states(session, config, preflight, shards, f"{tag}-{passes:02d}")
        report["steps"].append({"step": f"states {tag}", "shards": len(shards), **step})
        launch.check_not_paused()
        if step["exit_code"] != 0:
            raise RuntimeError(f"{plan['run_id']}: state pass failed: {step}")

    with session.background_mirror(generation_only=False):
        # Pause generation before the mirror's exit waits for a sweep in
        # progress, so a failure stops new problems at once.
        try:
            while True:
                generating = thread is not None and thread.is_alive()
                launch.check_not_paused()
                if not session.first_check_passed():
                    finished = [name for name in names if session.raw_exists(name)]
                    need = min(FIRST_BATCH, len(names))
                    if len(finished) < need:
                        if not generating:
                            break
                        time.sleep(OVERLAP_POLL_SECONDS)
                        continue
                    first = finished[:need]
                    pending = [name for name in first if not session.states_complete(name)]
                    if pending:
                        read(pending, "first")
                        if any(not session.states_complete(name) for name in first):
                            raise RuntimeError(f"{plan['run_id']}: first-batch state pass left shards unread")
                    fetched = fetch_archives(session, first)
                    if fetched:
                        say(f"FETCHED {len(fetched)} first-batch archives from Drive for the check")
                    verdict = launch.check_first_batch(session, config, preflight, first)
                    write_json_atomic(session.model_run / "first-chunk-check.json", verdict)
                    report["first_batch_check"] = {key: value for key, value in verdict.items() if key != "shards"}
                    if not verdict.get("passed"):
                        raise RuntimeError(f"{plan['run_id']}: first-batch check failed: {verdict.get('reason')}")
                    started = time.monotonic()
                    session.sweep(include_metadata=True)
                    left = unverified_among(session, first)
                    if left:
                        raise RuntimeError(f"{plan['run_id']}: first-batch files did not verify on Drive: {left[:5]}")
                    say(f"FIRST_BATCH_PASSED {plan['run_id']}: worst log-probability difference "
                        f"{verdict.get('worst_mean_logprob_difference')}; on Drive in "
                        f"{time.monotonic() - started:.0f} s while generation continued")
                    continue
                pending = session.needs_states()
                if pending and (not generating or len(pending) >= OVERLAP_MIN_SHARDS):
                    if launch.seconds_until("hard_stop_at", UPLOAD_RESERVE_SECONDS) <= 0:
                        break
                    say(f"READING STATES for {len(pending)} shards of {plan['run_id']}"
                        f"{' while generation continues' if generating else ''}")
                    read(pending, "rest")
                    continue
                if not generating:
                    break
                time.sleep(OVERLAP_POLL_SECONDS)
        except BaseException:
            # Stop generation from starting new problems; those in flight finish
            # and are kept. The launch then stops.
            launch.pause_file.touch()
            if thread is not None:
                thread.join()
            raise
    if thread is not None:
        thread.join()
        report["steps"].insert(0, {"step": "generate all", **generation})
        if generation.get("error") or generation.get("exit_code", 0) != 0:
            raise RuntimeError(f"{plan['run_id']}: generation failed: {generation}")
    left = missing()
    report["problems_without_raw"] = len(left)
    report["shards_without_states"] = len(session.needs_states())
    if not session.first_check_passed():
        report["status"] = "stopped before the first batch finished"
    elif not left and not report["shards_without_states"]:
        report["status"] = "complete"
    else:
        report["status"] = "stopped at time limit"
    return report


@contextmanager
def heartbeat(launch: Launch, current: dict[str, Any]) -> Iterator[None]:
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                current["refresh_claims"]()
            except Exception as error:  # the next heartbeat tries again; claims last CLAIM_SECONDS
                say(f"CLAIM_REFRESH_FAILED: {type(error).__name__}: {str(error)[-200:]}")
            session = current.get("session")
            spent = (time.time() - current["started"]) / 3600 * launch.schedule["dollars_per_hour"]
            counts = ""
            if session is not None:
                counts = (f"{session.run_id}: {count(session.model_run / 'raw', 'part-*.jsonl')} raw, "
                          f"{count(session.model_run / 'capture', 'part-*.jsonl')} with states; ")
            say(f"HEARTBEAT {counts}about ${spent:.2f} spent by this worker; "
                f"{max(0.0, launch.seconds_until('stop_at')) / 60:.0f} min until no new problems start")

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()


def run_launch(payloads: list[dict], gpu: str, schedule: dict[str, Any]) -> dict:
    """The Modal function: a CPU dry run when ``gpu`` is empty, otherwise the
    whole job list on one GPU."""

    runtime = ROOT
    archive = runtime / session_tools.RCLONE_ZIP
    problems = session_tools.environment_problems()
    if problems:
        raise RuntimeError(f"Runtime version mismatch: {problems}")
    attempt = uuid.uuid4().hex[:6]
    label = f"modal-{gpu.lower() or 'cpu'}-{schedule.get('launch_id', 'dry-run')}-{attempt}"
    encoded = os.environ.pop(SECRET_ENV)
    try:
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="dls-modal-", dir=runtime)))
            drive_config = root / "rclone.conf"
            drive_config.touch(mode=0o600)
            drive_config.write_bytes(base64.b64decode(encoded, validate=True))
            secrets = [encoded, *secret_strings(drive_config)]
            rclone = Rclone(str(extract_rclone(archive, root / "rclone")), str(drive_config))
            mirror = ModalMirror(rclone, root / "work", DRIVE_ROOT)
            staged = []
            for payload in payloads:
                # One folder per job directly under the runtime root (see stage_inputs).
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"dls-{payload['job']}-",
                                                                             dir=runtime)))
                staged.append((payload["job"], *stage_inputs(payload, folder)))
            if not gpu:
                return dry_run(staged, mirror, secrets, root, label)
            rclone.deadline = schedule["hard_stop_at"] - EXIT_MARGIN_SECONDS
            launch = Launch(schedule, root / "PAUSE", label)
            return collect_all(launch, staged, mirror, secrets)
    finally:
        os.environ[SECRET_ENV] = encoded


def dry_run(staged: list, mirror: ModalMirror, secrets: list[str], root: Path, label: str) -> dict:
    from dls_project.run.vllm_run import vllm_dry_run

    drive_probe(mirror, label, root)
    report: dict[str, Any] = {"drive_round_trip": True, "jobs": {}}
    for job, config, plan in staged:
        problem_path, manifest_path, _ = frozen_inputs_for(config)
        check = vllm_dry_run(config, problem_path, manifest_path)
        session = ModalSession(mirror.base, mirror, label, secrets, root / "PAUSE", run_id=plan["run_id"])
        restored = restore_light(session)
        found = session_tools.check_raw_against_plan(session.model_run, plan)
        report["jobs"][job] = {
            "run_id": plan["run_id"], "problem_count": check["problems"], "solutions": check["solutions"],
            "unique_seeds": check["unique_seeds"], "max_new_tokens": plan["generation"]["max_new_tokens"],
            "max_model_len": check["max_model_len"], "prompt_tokens_max": check["prompt_tokens_max"],
            "raw_on_drive": restored["raw_shards"], "need_states": len(restored["needs_states"]),
            "archives_downloaded": restored["archives_downloaded"], "plan_problems": found,
            "first_check_passed": restored["first_check_passed"],
        }
        problems = list(found)
        if check["unique_seeds"] != check["solutions"] or check["solutions"] != len(plan["solutions"]):
            problems.append("seeds or solution count differ from the plan")
        if check["max_model_len"] != check["prompt_tokens_max"] + plan["generation"]["max_new_tokens"]:
            problems.append("max_model_len is not the longest prompt plus the cap")
        if restored["archives_downloaded"]:
            problems.append("the restore downloaded feature archives")
        if problems:
            report["jobs"][job]["failures"] = problems
    failed = {job: item["failures"] for job, item in report["jobs"].items() if item.get("failures")}
    if failed:
        raise RuntimeError(f"CPU dry run failed: {json.dumps(failed)}")
    report["passed"] = True
    return report


def collect_all(launch: Launch, staged: list, mirror: ModalMirror, secrets: list[str]) -> dict:
    current: dict[str, Any] = {"started": time.time()}
    say(f"LAUNCH {launch.label}: {len(staged)} jobs; no new problems after "
        f"{time.strftime('%H:%M UTC', time.gmtime(launch.schedule['stop_at']))}, everything ends by "
        f"{time.strftime('%H:%M UTC', time.gmtime(launch.schedule['hard_stop_at']))}")
    run_ids = [plan["run_id"] for _, _, plan in staged]
    claim_runs(mirror, run_ids, launch.schedule["launch_id"])
    current["refresh_claims"] = lambda: write_claims(mirror, run_ids, launch.schedule["launch_id"])
    reports: dict[str, Any] = {}
    error = None
    with heartbeat(launch, current):
        try:
            for job, config, plan in staged:
                session = ModalSession(mirror.base, mirror, launch.label, secrets, launch.pause_file,
                                       run_id=plan["run_id"], interval=SWEEP_SECONDS)
                current["session"] = session
                started = time.monotonic()
                try:
                    collect = collect_job_overlapped if job in OVERLAPPED_JOBS else collect_job
                    reports[job] = collect(launch, session, config, plan)
                finally:
                    reports.setdefault(job, {"run_id": plan["run_id"], "status": "failed"})
                    reports[job]["seconds"] = round(time.monotonic() - started, 1)
                    write_json_atomic(session.session_dir / "modal-job.json", reports[job])
                    launch.drainer.start(session)
                say(f"JOB_DONE {job}: {reports[job]['status']} in {reports[job]['seconds']:.0f} s")
                if reports[job]["status"].startswith(("stopped", "not started")):
                    break
        except Exception as caught:
            error = f"{type(caught).__name__}: {str(caught)[-1500:]}"
            say(f"LAUNCH_STOPPED {error}")
            launch.pause_file.touch()
        finally:
            gpu_seconds = time.time() - current["started"]
            uploads_started = time.monotonic()
            say("WAITING FOR THE LAST UPLOADS")
            uploads = launch.drainer.finish()
    release_claims(mirror, run_ids, launch.schedule["launch_id"])
    pending = {}
    for job, item in reports.items():
        result = uploads.get(item["run_id"], {"verified": False})
        if not result.get("verified"):
            item["status"] += "; uploads not verified on Drive"
            item["unverified"] = result.get("unverified", [])
            pending[job] = item["unverified"]
    if pending and not error:
        error = f"uploads not verified on Drive for {', '.join(pending)}: {json.dumps(pending)[:1000]}"
    seconds = time.time() - current["started"]
    summary = {
        "jobs": reports, "uploads": uploads, "error": error,
        "worker_seconds": round(seconds, 1), "final_upload_seconds": round(time.monotonic() - uploads_started, 1),
        "estimated_dollars": round(seconds / 3600 * launch.schedule["dollars_per_hour"], 2),
        "gpu_work_seconds": round(gpu_seconds, 1),
    }
    say(f"LAUNCH_DONE: {json.dumps({job: item['status'] for job, item in reports.items()})}; "
        f"about ${summary['estimated_dollars']:.2f} for this worker")
    if error:
        raise RuntimeError(f"Launch stopped: {error}. Summary: {json.dumps(summary)[-3000:]}")
    return summary


# Local checks (no Modal) ---------------------------------------------------------

def restore_check(jobs: list[str], drop_receipt: str | None) -> dict:
    """Restore runs from the real Drive into a temporary folder on this
    computer, read-only, and report what a worker would redo."""

    binary = next((ROOT / ".tools/rclone").glob("rclone-*-osx-*/rclone"), None) or shutil.which("rclone")
    rclone = Rclone(str(binary), str(Path.home() / ".config/dls-rclone/rclone.conf"))
    report = {}
    with tempfile.TemporaryDirectory(prefix="dls-restore-check-") as scratch:
        mirror = ModalMirror(rclone, Path(scratch) / "work", DRIVE_ROOT)
        for job in jobs:
            _, plan = load_job(job)
            session = ModalSession(mirror.base, mirror, "restore-check", [], Path(scratch) / "PAUSE",
                                   run_id=plan["run_id"])
            restored = restore_light(session)
            item = {key: value for key, value in restored.items() if key != "needs_states"}
            item["needs_states"] = restored["needs_states"]
            item["plan_problems"] = session_tools.check_raw_against_plan(session.model_run, plan)
            if drop_receipt:
                receipt = session.model_run / RECEIPTS / "features" / f"{drop_receipt}.npz.json"
                receipt.unlink()
                item["needs_states_after_dropping_" + drop_receipt] = session.needs_states()
            report[job] = item
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Local checks that use neither Modal nor GPU time")
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan", help="check one job's frozen inputs")
    plan_parser.add_argument("job", choices=JOBS)
    restore_parser = commands.add_parser("restore-check", help="read-only restore from Drive into a temporary folder")
    restore_parser.add_argument("jobs", nargs="+", choices=JOBS)
    restore_parser.add_argument("--drop-receipt", help="shard whose archive receipt to remove after the restore")
    args = parser.parse_args()
    if args.command == "plan":
        _, plan = load_job(args.job)
        print(f"{plan['run_id']}: {len(plan['problems'])} problems, {len(plan['solutions'])} candidates, "
              f"cap {plan['generation']['max_new_tokens']}")
    else:
        print(json.dumps(restore_check(args.jobs, args.drop_receipt), indent=2))


if __name__ == "__main__":
    main()
