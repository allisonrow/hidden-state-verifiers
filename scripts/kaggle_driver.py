"""Drive separate-pass Stage 2 jobs on Kaggle T4 x2 sessions from the local machine.

Each session is one private Kaggle notebook run that installs the environment
once and runs its jobs in order. The driver uploads the project bundle as a
private Kaggle dataset, fills in ``kaggle/stage2_kernel_template.py``, pushes
it, streams the live log to ``artifacts/kaggle/logs/``, downloads the outputs
when the session ends, and merges each job into ``artifacts/stage2/<run-id>/``.
The local directory is authoritative: the next session is told which shards
are complete and skips them, and finished jobs are dropped. The driver stops
when every job is complete, when a session makes no progress, or after
``--max-sessions``.

Example, two small screens in one session:

    .venv/bin/python scripts/kaggle_driver.py --name pilot-screens \\
        --job configs/pilot/stage2-screen-4b.yaml:stage2-qwen3-4b-nonthinking-screen-v1 \\
        --job configs/pilot/stage2-screen-1.7b-thinking.yaml:stage2-qwen3-1.7b-thinking-screen-v1

A config's ``capture.vllm.tensor_parallel_size`` decides whether vLLM uses
one GPU per engine (two engines split the work) or both GPUs for one
engine. Add ``--dry-run`` to run the same session on a free CPU machine instead: it
installs everything, runs the tests, and checks every job's config.

Without ``--account`` the driver uses the default Kaggle token,
``~/.kaggle/access_token``, and keeps its local files in ``artifacts/kaggle/``.
``--account NAME`` uses the token in ``~/.kaggle/accounts/NAME.token`` instead,
checks that it belongs to NAME, and keeps that account's uploads, notebooks,
logs, outputs, and dry-run records in ``artifacts/kaggle/accounts/NAME/``.
Merged results go to the same run folders either way. A run ID can be used by
only one driver at a time, whatever the account.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE = PROJECT_ROOT / ".tools/kaggle-cli/bin/kaggle"
TEMPLATE = PROJECT_ROOT / "kaggle/stage2_kernel_template.py"
WHEELS_TEMPLATE = PROJECT_ROOT / "kaggle/wheels_kernel_template.py"
DATASET = "dls-project-bundle"
# The pinned rclone build that main-study sessions use to mirror outputs to Drive.
RCLONE_ZIP = PROJECT_ROOT / ".tools/rclone/rclone-v1.75.2-linux-amd64.zip"
RCLONE_SHA256 = "349ac8fba6ff65d6247043f1750cdcb518ec5d500ef91463a10d37c0ccdf3702"
RCLONE_PACKAGE = RCLONE_ZIP.stem + ".rclonepkg"
MAIN_PURPOSE = "main_study_verifier_data"
# A private dataset holding only the rclone config, attached to
# main-study sessions. Kaggle Secrets are not delivered to API-pushed runs.
DRIVE_CONFIG_DATASET = "dls-drive-config"
DRIVE_CONFIG_FILE = "dls-rclone.conf"
# Tokens for Kaggle accounts other than the default, one file per account.
ACCOUNTS_DIR = Path.home() / ".kaggle/accounts"
ACCOUNT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
# The account chosen with --account, or "" for the default token.
ACCOUNT = ""
# Open lock files for the run IDs this driver works on, held until it exits.
_RUN_LOCKS: list = []


def _kaggle_dir() -> Path:
    """This account's local Kaggle folder: uploads, notebooks, logs,
    outputs, and dry-run records."""

    base = PROJECT_ROOT / "artifacts/kaggle"
    return base / "accounts" / ACCOUNT if ACCOUNT else base


def _use_account(name: str) -> Path:
    """Point every Kaggle call at NAME's token and this account's folder."""

    global ACCOUNT, DRY_RUN_RECORDS
    if not ACCOUNT_PATTERN.fullmatch(name):
        raise RuntimeError(f"{name!r} is not a Kaggle username")
    token = ACCOUNTS_DIR / f"{name}.token"
    if not token.is_file():
        raise RuntimeError(f"no token for {name}; save it to {token} and run chmod 600 on it")
    if token.stat().st_mode & 0o077:
        raise RuntimeError(f"{token} can be read by other users; run chmod 600 on it")
    # The Kaggle CLI reads a token file named in KAGGLE_API_TOKEN before the
    # default one, and every subprocess the driver starts inherits it.
    os.environ["KAGGLE_API_TOKEN"] = str(token)
    ACCOUNT = name
    DRY_RUN_RECORDS = _kaggle_dir() / "dry-run-passed"
    return token


def _check_account(name: str) -> None:
    """The chosen token must belong to NAME, and NAME must not be the
    default account, whose files stay in artifacts/kaggle/."""

    user = _username()
    if user != name:
        raise RuntimeError(f"the token in {ACCOUNTS_DIR / (name + '.token')} belongs to {user}, not {name}")
    env = {key: value for key, value in os.environ.items() if key != "KAGGLE_API_TOKEN"}
    result = subprocess.run([str(KAGGLE), "config", "view"], cwd=PROJECT_ROOT, text=True,
                            capture_output=True, env=env, timeout=120)
    default = [line.split(":", 1)[1].strip() for line in result.stdout.splitlines() if "username" in line]
    if default and default[0] == name:
        raise RuntimeError(f"{name} is the default account in ~/.kaggle/access_token; run without --account")
    _log(f"using Kaggle account {name}; local files in {_kaggle_dir().relative_to(PROJECT_ROOT)}")


def _lock_runs(jobs: list[dict]) -> None:
    """Hold a lock on each job's run ID until this driver exits, so two
    drivers, on any accounts, never generate or merge the same run at once.
    The operating system releases the locks if the driver dies."""

    folder = PROJECT_ROOT / "artifacts/kaggle/locks"
    folder.mkdir(parents=True, exist_ok=True)
    for run_id in sorted({job["run_id"] for job in jobs}):
        handle = (folder / f"{run_id}.lock").open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            holder = handle.read().strip() or "another driver"
            handle.close()
            raise RuntimeError(f"{run_id} is in use by {holder}; wait for it to finish") from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"driver pid {os.getpid()}, account {ACCOUNT or 'default'}\n")
        handle.flush()
        _RUN_LOCKS.append(handle)


def _run_root(job: dict) -> Path:
    """Main-study runs live in artifacts/main/, pilot runs in artifacts/stage2/."""

    return PROJECT_ROOT / ("artifacts/main" if job.get("main_study") else "artifacts/stage2") / job["run_id"]


def _log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def _kaggle(*args: str, check: bool = True, timeout: float | None = None) -> str:
    try:
        result = subprocess.run([str(KAGGLE), *args], cwd=PROJECT_ROOT, text=True, capture_output=True,
                                timeout=timeout)
    except subprocess.TimeoutExpired:
        if check:
            raise RuntimeError(f"kaggle {' '.join(args[:2])} did not answer within {timeout} s")
        return f"kaggle {' '.join(args[:2])} did not answer within {timeout} s"
    output = result.stdout + result.stderr
    if check and result.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} failed: {output}")
    return output


# Kaggle lists a session's output 20 files per request by default, so a
# 3,000-file output takes about 150 calls and hits rate limits (HTTP 429). 200 is the largest page Kaggle allows.
OUTPUT_PAGE_SIZE = "200"
RATE_LIMIT_WAITS = (60, 180, 420)


def _kaggle_output(kernel: str, folder: Path, *extra: str) -> str:
    """``kaggle kernels output`` with the largest page, waiting out rate limits."""

    args = ("kernels", "output", kernel, "-p", str(folder), "--page-size", OUTPUT_PAGE_SIZE, *extra)
    for wait in (*RATE_LIMIT_WAITS, None):
        output = _kaggle(*args, check=False)
        if "429" not in output and "rate limited" not in output.lower():
            return output
        if wait is None:
            raise RuntimeError(f"kaggle kernels output was still rate limited after retries: {output[-300:]}")
        _log(f"Kaggle rate limited the output listing; retrying in {wait} s")
        time.sleep(wait)
    return output


def _username() -> str:
    for line in _kaggle("config", "view").splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    raise RuntimeError("could not read the Kaggle username")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _upload_bundle(user: str, carryover: Path | None = None) -> str:
    """Build the bundle and make it, with any carryover archive, the latest
    version of the private dataset."""

    folder = _kaggle_dir() / "dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    if carryover is not None:
        shutil.copy2(carryover, folder / carryover.name)
    if RCLONE_ZIP.exists():
        if _sha256(RCLONE_ZIP) != RCLONE_SHA256:
            raise RuntimeError(f"{RCLONE_ZIP.name} does not match its pinned SHA-256")
        # Kaggle unpacks uploaded .zip files, so the archive travels under
        # another extension, as the bundle and carryover do.
        shutil.copy2(RCLONE_ZIP, folder / RCLONE_PACKAGE)
    staging = folder / "bundle.zip"
    subprocess.run(
        [str(PROJECT_ROOT / ".venv/bin/dls-project"), "build-bundle", "--output", str(staging)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    digest = _sha256(staging)
    # A .bundle extension keeps Kaggle from unpacking the archive.
    staging.rename(folder / f"dls-project-{digest[:12]}.bundle")
    (folder / "dataset-metadata.json").write_text(
        json.dumps({"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]})
    )
    exists = "ready" in _kaggle("datasets", "status", f"{user}/{DATASET}", check=False).lower()
    if exists:
        _kaggle("datasets", "version", "-p", str(folder), "-m", f"bundle {digest[:12]}")
    else:
        _kaggle("datasets", "create", "-p", str(folder))  # private by default
    # Wait until the new version lists every uploaded file, so a session never
    # starts while Kaggle still serves the previous version.
    expected = {path.name for path in folder.iterdir() if path.name != "dataset-metadata.json"}
    for _ in range(60):
        listed = _dataset_files(f"{user}/{DATASET}")
        ready = "ready" in _kaggle("datasets", "status", f"{user}/{DATASET}", check=False).lower()
        if ready and expected <= listed:
            break
        time.sleep(10)
    else:
        raise RuntimeError(f"the bundle dataset did not list {sorted(expected)} after 10 minutes")
    _log(f"bundle {digest[:12]} uploaded to private dataset {user}/{DATASET}")
    return digest


def _first_chunk_state(model_run: Path, generation_only: bool = False) -> tuple[bool, list[str]]:
    """Whether a job's first chunk has a recorded passing check, and its shards.

    A recorded failure stops the driver: the job must not continue until the
    failure is understood.
    """

    if generation_only:
        return True, []
    marker = model_run / "first-chunk-check.json"
    names_path = model_run / "generation-progress" / "first-chunk-shards.json"
    names = json.loads(names_path.read_text())["shards"] if names_path.exists() else []
    if marker.exists():
        verdict = json.loads(marker.read_text())
        if not verdict.get("passed"):
            raise RuntimeError(
                f"{model_run.parent.name}: its first-chunk check failed ({verdict.get('reason')}); "
                "resolve that before running the job again"
            )
        return True, names
    return False, names


def _resume_plan(model_run: Path, generation_only: bool = False) -> tuple[list[str], list[Path], bool]:
    """What the next session needs: shards to skip, raw shards to carry, and
    whether the first chunk already passed its check.

    Until the first chunk passes, its shards are never skipped: their raw
    files are carried so the next session checks them before anything else.
    """

    passed, first_chunk = _first_chunk_state(model_run, generation_only)
    complete = _complete_shards(model_run, generation_only)
    skip = [stem for stem in complete if passed or stem not in first_chunk]
    carry = [
        raw
        for raw in sorted((model_run / "raw").glob("part-*.jsonl"))
        if raw.stem not in skip
    ]
    return skip, carry, passed


def _build_carryover(jobs: list[dict]) -> tuple[Path | None, str]:
    """Zip every pending job's raw shards that still need states, so the next
    session reads them instead of generating them again.

    A raw shard already copied to Drive must match its receipt, and the
    receipt travels with it, so the session neither copies it again nor
    replaces the Drive copy."""

    from dls_project.run.transfer import RECEIPTS

    entries = []
    for job in jobs:
        model_run = _run_root(job) / "model-run"
        _, carry, _ = _resume_plan(model_run, bool(job.get("generation_only")))
        for raw in carry:
            entries.append((raw, f"{job['run_id']}/model-run/raw/{raw.name}"))
            receipt = model_run / RECEIPTS / "raw" / f"{raw.name}.json"
            if receipt.exists():
                if json.loads(receipt.read_text())["sha256"] != _sha256(raw):
                    raise RuntimeError(f"{raw} does not match its Drive receipt; it must not be carried")
                entries.append((receipt, f"{job['run_id']}/model-run/{RECEIPTS}/raw/{receipt.name}"))
    if not entries:
        return None, ""
    folder = _kaggle_dir() / "carryover"
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / "carryover.zip"
    with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in entries:
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    digest = _sha256(staging)
    # A .carry extension keeps Kaggle from unpacking the archive, which it
    # does to uploaded .zip files.
    final = folder / f"carryover-{digest[:12]}.carry"
    staging.replace(final)
    shards = sum(1 for _, name in entries if "/raw/" in name and RECEIPTS not in name)
    _log(f"carrying {shards} raw shards that still need states into the next session "
         f"({len(entries) - shards} Drive receipts with them), carryover {digest[:12]}")
    return final, digest


def _shard_is_complete(model_run: Path, stem: str, generation_only: bool = False) -> bool:
    """A shard counts as complete only if its four files parse and agree:
    the same solution IDs in the same order, capture and feature records that
    carry the raw record's hash, and a feature archive matching its hash. A
    main-study archive deleted after its Drive copy was verified counts when
    its receipt carries the same hash. A streamed run's shard also needs a
    passing feature verdict (``dls_project.run.feature_verdicts``); until then
    it is carried to the next session and its states are read again. A
    generation-only shard needs only its raw records."""

    from dls_project.io import read_jsonl
    from dls_project.run.records import (
        CaptureRecord,
        FeatureRecord,
        RawGenerationRecord,
        record_sha256,
    )

    from dls_project.run.transfer import RECEIPTS

    if generation_only:
        try:
            raws = [RawGenerationRecord.from_dict(row) for row in read_jsonl(model_run / "raw" / f"{stem}.jsonl")]
        except Exception:
            return False
        return bool(raws)
    receipt = model_run / RECEIPTS / "features" / f"{stem}.npz.json"
    paths = {
        "raw": model_run / "raw" / f"{stem}.jsonl",
        "npz": model_run / "features" / f"{stem}.npz",
        "features": model_run / "features" / f"{stem}.jsonl",
        "capture": model_run / "capture" / f"{stem}.jsonl",
    }
    archive_local = paths["npz"].exists()
    if not all(path.exists() for name, path in paths.items() if name != "npz"):
        return False
    if not archive_local and not receipt.exists():
        return False
    try:
        raws = [RawGenerationRecord.from_dict(row) for row in read_jsonl(paths["raw"])]
        features = [FeatureRecord.from_dict(row) for row in read_jsonl(paths["features"])]
        captures = [CaptureRecord.from_dict(row) for row in read_jsonl(paths["capture"])]
    except Exception:
        return False
    ids = [raw.solution_id for raw in raws]
    if not ids or [r.solution_id for r in features] != ids or [r.solution_id for r in captures] != ids:
        return False
    hashes = [record_sha256(raw.to_dict()) for raw in raws]
    if [r.raw_record_sha256 for r in features] != hashes or [r.raw_record_sha256 for r in captures] != hashes:
        return False
    archive_hash = _sha256(paths["npz"]) if archive_local else json.loads(receipt.read_text())["sha256"]
    if not all(record.shard_sha256 == archive_hash for record in features):
        return False
    from dls_project.run.feature_verdicts import shard_released

    return shard_released(model_run, stem)


def _dataset_files(dataset: str) -> set[str]:
    """Every file name in the dataset's current version, across all pages."""

    names: set[str] = set()
    token = None
    for _ in range(50):
        args = ["datasets", "files", dataset, "--csv", "--page-size", "200"]
        if token:
            args += ["--page-token", token]
        output = _kaggle(*args, check=False)
        token = None
        for line in output.splitlines():
            if line.startswith("Next Page Token"):
                token = line.split("=", 1)[1].strip()
            elif line and not line.startswith("name,"):
                names.add(line.split(",", 1)[0])
        if not token:
            break
    return names


def _complete_shards(model_run: Path, generation_only: bool = False) -> list[str]:
    return [
        raw.stem
        for raw in sorted((model_run / "raw").glob("part-*.jsonl"))
        if _shard_is_complete(model_run, raw.stem, generation_only)
    ]


def _session_jobs(jobs: list[dict]) -> list[dict]:
    """The job list a session receives, with each job's skip list and
    first-chunk state. Dry runs and GPU sessions both use it, so a dry run
    runs exactly the text a GPU session gets."""

    session_jobs = []
    for job in jobs:
        skip, _, passed = _resume_plan(_run_root(job) / "model-run", bool(job.get("generation_only")))
        session_jobs.append({**job, "skip_shards": skip, "first_chunk_passed": passed})
    return session_jobs


def _parse_job(text: str) -> dict:
    """Read CONFIG:RUN_ID. The GPU arrangement comes from the config alone."""

    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"--job must be CONFIG:RUN_ID, got {text}")
    config, run_id = parts
    manifest = _manifest(config)
    if manifest["run_id"] != run_id:
        raise ValueError(f"{config} has run_id {manifest['run_id']}, not {run_id}")
    tensor_parallel = int(manifest["capture"].get("vllm", {}).get("tensor_parallel_size", 1))
    if tensor_parallel not in (1, 2):
        raise ValueError("tensor_parallel_size must be 1 or 2 on a T4 x2 machine")
    import yaml

    raw_config = yaml.safe_load((PROJECT_ROOT / config).read_text())
    job = {
        "config": config,
        "run_id": run_id,
        "tensor_parallel": tensor_parallel,
        "problems": len(manifest["problems"]),
        "solutions": len(manifest["solutions"]),
    }
    if manifest["purpose"] == MAIN_PURPOSE:
        job["main_study"] = True
        job["generation_only"] = manifest["capture"].get("state_pass") is False
        job["state_pass_seconds_per_solution"] = float(
            raw_config.get("session_planning", {}).get("state_pass_seconds_per_solution", 6)
        )
    return job


def _mark_session_options(job: dict, args: argparse.Namespace) -> dict:
    """Add the session-wide options a job runs under."""

    if getattr(args, "stream", False):
        job["stream"] = True
    if getattr(args, "final_session", False):
        job["final_session"] = True
    return job


def _manifest(config: str) -> dict:
    from dls_project.run.preflight import frozen_inputs_for, prepare_smoke_manifest

    inputs = frozen_inputs_for(PROJECT_ROOT / config)
    if inputs is not None:
        return prepare_smoke_manifest(PROJECT_ROOT / config, inputs[0], inputs[1])
    frozen = PROJECT_ROOT / "artifacts/pilot/frozen"
    return prepare_smoke_manifest(PROJECT_ROOT / config, frozen / "problem-list.jsonl", frozen / "manifest.json")


def _wheels_kernel(user: str, version: str) -> str:
    return f"{user}/dls-vllm-wheels-{version.replace('.', '-')}"


def _ensure_wheels(args: argparse.Namespace, user: str, digest: str) -> str:
    """Build the wheel cache once on a free CPU session; reuse it after."""

    kernel = _wheels_kernel(user, args.vllm_version)
    if "COMPLETE" in _kaggle("kernels", "status", kernel, check=False):
        _log(f"using cached wheels from {kernel}")
        return kernel
    title = kernel.split("/", 1)[1]
    folder = _kaggle_dir() / "kernels" / title
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    script = WHEELS_TEMPLATE.read_text()
    script = script.replace("__BUNDLE_SHA256__", digest).replace("__VLLM_VERSION__", args.vllm_version)
    (folder / "wheels.py").write_text(script)
    (folder / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel,
                "title": title,
                "code_file": "wheels.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": False,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET}"],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
    )
    _kaggle("kernels", "push", "-p", str(folder), "--timeout", "3600")
    log_path = _kaggle_dir() / "logs" / f"{title}.log"
    _log(f"building the wheel cache on a CPU session; live log in {log_path.relative_to(PROJECT_ROOT)}")
    final = _wait(kernel, args.poll_seconds, log_path)
    if "COMPLETE" not in final:
        raise RuntimeError(f"the wheel cache did not build: {final}")
    _log(f"wheel cache ready in {kernel}")
    return kernel


def _kernel_folder(
    args: argparse.Namespace,
    user: str,
    digest: str,
    jobs: list[dict],
    wheels: str | None,
    carryover_digest: str = "",
    label: str = "dry-run",
) -> tuple[Path, str]:
    # A fixed title keeps one notebook across dry runs and GPU sessions.
    title = getattr(args, "kernel_title", "") or (f"dls-dry-{args.name}" if args.dry_run else f"dls-{args.name}")[:50]
    folder = _kaggle_dir() / "kernels" / title
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    script = TEMPLATE.read_text()
    for key, value in {
        "__JOBS__": json.dumps(jobs),
        "__BUNDLE_SHA256__": digest,
        "__CARRYOVER_SHA256__": carryover_digest,
        "__VLLM_VERSION__": args.vllm_version,
        "__SESSION_BUDGET_SECONDS__": str(args.session_seconds),
        "__DRY_RUN__": str(bool(args.dry_run)),
        "__DRIVE_REMOTE__": getattr(args, "drive_remote", ""),
        "__SESSION_LABEL__": f"{args.name}-{label}",
        "__RCLONE_ZIP__": RCLONE_PACKAGE,
        "__RCLONE_SHA256__": RCLONE_SHA256,
    }.items():
        script = script.replace(key, value)
    (folder / "session.py").write_text(script)
    (folder / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{user}/{title}",
                "title": title,
                "code_file": "session.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": not args.dry_run,
                "enable_internet": True,
                "dataset_sources": [f"{user}/{DATASET}"]
                + ([f"{user}/{DRIVE_CONFIG_DATASET}"] if getattr(args, "drive_remote", "") else []),
                "competition_sources": [],
                "kernel_sources": [wheels] if wheels else [],
            },
            indent=2,
        )
    )
    return folder, f"{user}/{title}"


FINISHED_STATUSES = ("COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED")
STATUS_TIMEOUT_SECONDS = 90


def _session_status(output: str) -> str | None:
    """The status word in ``kaggle kernels status`` output, or None when the
    output is not a status (no network, a server error)."""

    match = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"', output)
    return match.group(1) if match else None


def _wait(kernel: str, poll_seconds: int, log_path: Path) -> str:
    """Wait for a session to end, streaming its live log to ``log_path``.

    Only a finished status ends the wait. Output that is not a status, such
    as a network error while this computer is offline or asleep, is retried:
    treating it as the end would download the notebook's previous output."""

    follower = None
    handle = None
    unavailable = 0
    try:
        while True:
            # A connection lost mid-call can hang for hours without a timeout.
            output = _kaggle("kernels", "status", kernel, check=False, timeout=STATUS_TIMEOUT_SECONDS)
            status = _session_status(output)
            if status is None:
                unavailable += 1
                if unavailable == 1 or unavailable % 30 == 0:
                    _log(f"session status unavailable ({output.strip()[-200:]}); retrying every {poll_seconds} s")
                time.sleep(poll_seconds)
                continue
            if unavailable:
                _log(f"session status available again after {unavailable} failed checks: {status}")
                unavailable = 0
            if status in FINISHED_STATUSES:
                return output.strip()
            if status not in ("RUNNING", "QUEUED"):
                _log(f"session status {status}; still waiting")
            if status == "RUNNING" and (follower is None or follower.poll() is not None):
                # Restart the stream if it dropped; Kaggle resends the log from the start.
                log_path.parent.mkdir(parents=True, exist_ok=True)
                if handle is not None:
                    handle.close()
                handle = log_path.open("w")
                follower = subprocess.Popen(
                    [str(KAGGLE), "kernels", "logs", "-f", kernel],
                    cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT,
                )
            time.sleep(poll_seconds)
    finally:
        if follower is not None and follower.poll() is None:
            follower.terminate()
        if handle is not None:
            handle.close()


def _merge(downloaded: Path, job: dict, session: str) -> bool:
    """Copy one job's downloaded outputs into its local run directory."""

    run_id = job["run_id"]
    source = downloaded / run_id
    if not source.exists():
        return False
    local_root = _run_root(job)
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if relative.parts[0] == "preflight":
            target = local_root / "preflight-sessions" / session / relative
            first = local_root / relative
            if not first.exists():
                first.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, first)
        elif relative.parts[0] == "model-run":
            target = local_root / relative
            if relative == Path("model-run/first-chunk-check.json") and target.exists():
                # A session does not receive the local marker, so a streamed
                # session writes its own. The original check's shards keep
                # their own verdicts, and a passing local marker is kept
                # unless the session recorded a failure.
                from dls_project.run.feature_verdicts import adopt_first_chunk_marker

                adopt_first_chunk_marker(target.parent)
                try:
                    local = json.loads(target.read_text())
                    incoming = json.loads(path.read_text())
                except ValueError:
                    local, incoming = {}, {}
                if local.get("passed") and incoming.get("passed"):
                    continue
        else:
            target = local_root / "sessions" / session / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            # Feature archives are moved, not copied, so recovering a
            # session's unverified archives needs their size once, not twice.
            shutil.move(path, target)
        else:
            shutil.copy2(path, target)
    return True


def _stream_check_problems(jobs: list[dict], session_log: Path) -> list[str]:
    """After a streamed session's merge: a recorded failed check, a session
    that logged one, and every saved response without passing features.
    Lines starting with FAILED stop the driver."""

    lines = []
    text = session_log.read_text() if session_log.exists() else ""
    for marker in ("STATE_CHECK_FAILED", "STREAM_STOPPED", "FINAL_SESSION_INCOMPLETE"):
        for line in text.splitlines():
            if marker in line:
                lines.append(f"FAILED: the session logged {line.strip()}")
    for job in jobs:
        if not job.get("stream"):
            continue
        model_run = _run_root(job) / "model-run"
        marker = model_run / "first-chunk-check.json"
        if marker.exists() and not json.loads(marker.read_text()).get("passed"):
            lines.append(f"FAILED: {job['run_id']}: its recorded check failed "
                         f"({json.loads(marker.read_text()).get('reason')}); resolve that before running it again")
        raw = {path.stem for path in (model_run / "raw").glob("part-*.jsonl")}
        captured = {path.stem for path in (model_run / "capture").glob("part-*.jsonl")}
        from dls_project.run.feature_verdicts import shard_released

        unchecked = sorted(name for name in captured if not shard_released(model_run, name))
        if raw - captured:
            lines.append(f"{job['run_id']}: {len(raw - captured)} saved raw shards have no features yet; "
                         "they carry to the next session")
        if unchecked:
            lines.append(f"{job['run_id']}: {len(unchecked)} shards with states have no passing feature verdict "
                         f"({', '.join(unchecked[:5])}); they do not count as complete, their raw records carry to "
                         "the next session, and their states are read and checked again there")
    return lines


def _session_end_report(kernel: str, session: str) -> dict | None:
    """The session's own session-end.json, downloaded alone into
    artifacts/kaggle/session-end/<session>/, or None. Kaggle's file listing
    is not used for sizes: it can report 35 MiB archives as under 1 KB."""

    folder = _kaggle_dir() / "session-end" / session
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    try:
        _kaggle_output(kernel, folder, "--file-pattern", r"^session-end\.json$", "-q")
    except RuntimeError as error:
        _log(str(error))
        return None
    found = sorted(folder.rglob("session-end.json"))
    if not found:
        return None
    try:
        return json.loads(found[0].read_text())
    except json.JSONDecodeError:
        return None


def _download_room_gib(kernel: str, live_log: str, session: str) -> tuple[float, str]:
    """Free space the download needs, and where the figure came from: the
    session's session-end.json; else its RECOVERY_DISK log line; else
    DOWNLOAD_ROOM_GIB."""

    report = _session_end_report(kernel, session)
    if report and isinstance(report.get("download_needs_free_gib"), (int, float)):
        return float(report["download_needs_free_gib"]), "session-end.json"
    found = re.findall(r"RECOVERY_DISK:.*download needs ([0-9.]+) GiB free", live_log)
    if found:
        return float(found[-1]), "RECOVERY_DISK log line"
    return float(DOWNLOAD_ROOM_GIB), "default allowance"


def _download(kernel: str, folder: Path) -> None:
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    output = _kaggle_output(kernel, folder)
    if "error" in output.lower() and not any(folder.iterdir()):
        raise RuntimeError(f"kaggle kernels output failed: {output[-500:]}")


def _folder_gib(folder: Path) -> float:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file()) / 2**30


DRY_RUN_RECORDS = PROJECT_ROOT / "artifacts/kaggle/dry-run-passed"
# A paused session can leave up to about 16.5 GiB of output on Kaggle.
DOWNLOAD_ROOM_GIB = 18


def _launch_key(args: argparse.Namespace, digest: str, jobs: list[dict], carryover_digest: str = "") -> dict:
    """What a passing dry run vouches for: the bundle, the carried raw
    shards, the jobs, and the storage."""

    return {
        "bundle_sha256": digest,
        "carryover_sha256": carryover_digest,
        "jobs": sorted(f"{job['config']}:{job['run_id']}" for job in jobs),
        "drive_remote": getattr(args, "drive_remote", ""),
        "drive_config_dataset": DRIVE_CONFIG_DATASET if getattr(args, "drive_remote", "") else "",
        "kernel_title": getattr(args, "kernel_title", ""),
        "stream": bool(getattr(args, "stream", False)),
        "final_session": bool(getattr(args, "final_session", False)),
        # The session code is pushed beside the bundle, not inside it.
        "template_sha256": _sha256(TEMPLATE),
    }


def _check_drive_config_dataset(user: str) -> None:
    """The config dataset must exist, be private, and hold only the config
    file. Reads Kaggle's metadata and file names, never the file itself."""

    ref = f"{user}/{DRIVE_CONFIG_DATASET}"
    script = (
        "import json, sys\n"
        "from kaggle.api.kaggle_api_extended import KaggleApi\n"
        "api = KaggleApi(); api.authenticate()\n"
        "ref = sys.argv[1]\n"
        "found = [d for d in api.dataset_list(mine=True) if d.ref == ref]\n"
        "files = [f.name for f in api.dataset_list_files(ref).files] if found else []\n"
        "print(json.dumps({'exists': bool(found), 'private': bool(found and found[0].is_private), 'files': files}))\n"
    )
    result = subprocess.run(
        [str(KAGGLE.parent / "python"), "-c", script, ref], cwd=PROJECT_ROOT, text=True, capture_output=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"could not check {ref}: {result.stderr[-500:]}")
    status = json.loads(result.stdout.strip().splitlines()[-1])
    if not status["exists"]:
        raise RuntimeError(f"the Drive config dataset {ref} does not exist")
    if not status["private"]:
        raise RuntimeError(f"the Drive config dataset {ref} is not private; make it private before any session")
    if status["files"] != [DRIVE_CONFIG_FILE]:
        raise RuntimeError(f"{ref} should hold only {DRIVE_CONFIG_FILE}; it holds {status['files']}")
    _log(f"Drive config dataset {ref} is private and holds only {DRIVE_CONFIG_FILE}")


def _require_passing_dry_run(
    args: argparse.Namespace, digest: str, jobs: list[dict], carryover_digest: str = ""
) -> None:
    """Main-study GPU sessions run only a bundle, carryover, and job list
    whose CPU dry run passed, including the Drive gate."""

    if not any(job.get("main_study") for job in jobs):
        return
    key = _launch_key(args, digest, jobs, carryover_digest)
    record = DRY_RUN_RECORDS / f"{digest}.json"
    if not record.exists():
        raise RuntimeError(f"no passing dry run for bundle {digest[:12]}; run this job list with --dry-run first")
    passed = json.loads(record.read_text())
    if passed.get("key") != key:
        raise RuntimeError(
            f"the passing dry run for bundle {digest[:12]} covered a different job list, carryover, or storage: "
            f"{passed.get('key')}"
        )
    if key["drive_remote"] and not passed.get("drive_gate_passed"):
        raise RuntimeError(f"bundle {digest[:12]} passed its dry run without the Drive gate")
    if carryover_digest and not passed.get("carryover_passed"):
        raise RuntimeError(f"carryover {carryover_digest[:12]} was not checked in the dry run")
    if key["drive_remote"] and passed.get("session_end_source") != "session-end.json":
        raise RuntimeError("the dry run did not fetch session-end.json by itself")


def _dry_run(
    args: argparse.Namespace, user: str, digest: str, jobs: list[dict], wheels: str | None,
    carryover_digest: str = "",
) -> None:
    folder, kernel = _kernel_folder(args, user, digest, _session_jobs(jobs), wheels, carryover_digest)
    _kaggle("kernels", "push", "-p", str(folder), "--timeout", "5400")
    log_path = _kaggle_dir() / "logs" / f"dry-run-{args.name}.log"
    _log(f"dry run pushed to a CPU session; live log in {log_path.relative_to(PROJECT_ROOT)}")
    _log(_wait(kernel, args.poll_seconds, log_path))
    # The same sizing step a GPU session's download uses, so the dry run
    # proves session-end.json can be fetched alone and its figure used.
    live_log = log_path.read_text(errors="replace") if log_path.exists() else ""
    room, source = _download_room_gib(kernel, live_log, f"dry-run-{args.name}")
    free = shutil.disk_usage(PROJECT_ROOT).free / 2**30
    _log(f"download needs {room:.1f} GiB free, from {source}; {free:.1f} GiB is free here")
    if free < room:
        _log(f"FAILED: not enough free disk to download the dry run's output")
        sys.exit(1)
    downloaded = _kaggle_dir() / "output" / f"dry-run-{args.name}"
    _download(kernel, downloaded)
    downloaded_gib = _folder_gib(downloaded)
    _log(f"downloaded {downloaded_gib:.3f} GiB; session-end.json allowed {room:.1f} GiB")
    report_path = downloaded / "dry-run-report.json"
    if not report_path.exists():
        _log(f"FAILED: dry run wrote no report; see {log_path}")
        sys.exit(1)
    report = json.loads(report_path.read_text())
    _log(f"dry-run machine: {report.get('memory')}")
    for name, item in report["checks"].items():
        _log(f"{name}: exit code {item['exit_code']}")
    carryover = report.get("carryover") or {}
    carryover_passed = bool(carryover.get("passed"))
    if carryover_digest:
        _log(f"Carryover {carryover_digest[:12]}: {'passed' if carryover_passed else 'FAILED'}")
        for run_id, item in (carryover.get("jobs") or {}).items():
            _log(f"  {run_id}: {item.get('problems')} problems; {item.get('complete_before')} complete, "
                 f"{item.get('restored_needing_states')} restored needing states only, "
                 f"{item.get('unaccounted')} unaccounted; {item.get('new_responses_to_generate')} new "
                 f"responses to generate; {item.get('state_pass_would_read')} shards for the state pass; "
                 f"{item.get('receipts_restored')} Drive receipts; problems: {item.get('problems_found') or 'none'}")
    session_end_ok = source == "session-end.json" and downloaded_gib <= room
    if getattr(args, "drive_remote", ""):
        drive = report.get("transfer_gate_drive") or {}
        _log(f"Drive transfer gate: {'passed' if drive.get('passed') else 'FAILED'} {drive.get('error', '')}")
        if drive.get("checks"):
            for name, check in drive["checks"].items():
                rate = f" {check['mib_per_second']} MiB/s" if "mib_per_second" in check else ""
                _log(f"  {name}: {'passed' if check.get('passed') else 'FAILED'}{rate}")
        speed = report.get("upload_speed_drive") or {}
        _log(f"Drive upload speed: {'passed' if speed.get('passed') else 'FAILED'} "
             f"one copy at a time {speed.get('serial_mib_per_second')} MiB/s, "
             f"{speed.get('parallel_workers')} at once {speed.get('parallel_mib_per_second')} MiB/s, "
             f"{speed.get('files_verified')} of {speed.get('files')} archives verified {speed.get('error', '')}")
        for name, check in (report.get("end_of_session") or {}).items():
            detail = check.get("error", "")
            closing = check.get("closing") or {}
            if closing:
                storage = closing.get("storage_report") or {}
                detail = (f"closed {closing.get('seconds_past_deadline')} s after its deadline; "
                          f"{len(closing.get('archives_kept', []))} unverified archives kept intact: "
                          f"{closing.get('kept_archives_intact')}; reported download need "
                          f"{storage.get('download_needs_free_gib')} GiB; resumed cleanly: "
                          f"{(check.get('resume') or {}).get('passed')}")
            elif "seconds" in check:
                detail = f"stopped in {check['seconds']} s, exit codes {check.get('exit_codes')}"
            _log(f"End of session, {name}: {'passed' if check.get('passed') else 'FAILED'} {detail}")
    failed = not report["passed"] or (getattr(args, "drive_remote", "") and not report.get("drive_gate_passed"))
    if carryover_digest and not carryover_passed:
        failed = True
    if getattr(args, "drive_remote", "") and not session_end_ok:
        _log(f"FAILED: the download was sized from {source}, not from session-end.json alone, "
             f"or the output ({downloaded_gib:.3f} GiB) exceeded it ({room:.1f} GiB)")
        failed = True
    if failed:
        _log(f"FAILED: dry run did not pass; see {report_path}")
        sys.exit(1)
    DRY_RUN_RECORDS.mkdir(parents=True, exist_ok=True)
    (DRY_RUN_RECORDS / f"{digest}.json").write_text(json.dumps({
        "key": _launch_key(args, digest, jobs, carryover_digest),
        "drive_gate_passed": bool(report.get("drive_gate_passed")),
        "carryover_passed": carryover_passed,
        "session_end_source": source,
        "session_end_download_needs_gib": room,
        "downloaded_gib": round(downloaded_gib, 3),
        "passed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "report": str(report_path.relative_to(PROJECT_ROOT)),
    }, indent=2))
    _log("DRY_RUN_PASSED")


def _collect(args: argparse.Namespace, kernel: str, label: str, digest: str, pending: list[dict],
             before: dict, totals: dict, log_path: Path) -> None:
    """Wait for a pushed session to finish, then download its output, check it
    is this session's, merge it, and report. Exits on a failure."""

    _log(f"{label}: {_wait(kernel, args.poll_seconds, log_path)}")
    live_log = log_path.read_text(errors="replace") if log_path.exists() else ""
    # Feature archives not verified on Drive stay in Kaggle's output and
    # are downloaded here. Without room for them, stop before the next
    # session so this session's output is never replaced by a newer version.
    # Session names include --name, so a later driver run (main-s2) never
    # overwrites an earlier one's logs, outputs, or per-session records.
    session_name = f"{args.name}-{label}"
    room, source = _download_room_gib(kernel, live_log, session_name)
    free = shutil.disk_usage(PROJECT_ROOT).free / 2**30
    _log(f"{label}: download needs {room:.1f} GiB free, from {source}; {free:.1f} GiB is free here")
    if free < room:
        _log(f"FAILED: {label} left {room:.1f} GiB to download and only {free:.1f} GiB is free here; "
             f"free the space, then download with `kaggle kernels output {kernel}`")
        sys.exit(1)
    downloaded = _kaggle_dir() / "output" / args.name / label
    _download(kernel, downloaded)
    # The notebook keeps only its latest output, so check it is this
    # session's before merging anything.
    session_log = downloaded / "session-log.txt"
    if f"bundle {digest[:12]} extracted" not in (session_log.read_text(errors="replace")
                                                 if session_log.exists() else ""):
        _log(f"FAILED: the downloaded output in {downloaded} does not come from bundle {digest[:12]}; "
             "nothing was merged")
        sys.exit(1)
    progress = False
    for job in pending:
        run_id = job["run_id"]
        if not _merge(downloaded, job, session_name):
            _log(f"{label}: no output for {run_id}")
            continue
        after = _complete_shards(_run_root(job) / "model-run", bool(job.get("generation_only")))
        progress |= len(after) > len(before[run_id])
        _log(f"{label}: {run_id} has {len(after)} of {totals[run_id]} shards complete")
    session_log = downloaded / "session-log.txt"
    if "TRANSFER_PAUSED" in live_log + (session_log.read_text(errors="replace") if session_log.exists() else ""):
        _log(
            f"PAUSED: {label} stopped new work because Drive copies failed or output neared the limit. "
            "Completed shards are merged here and will not be regenerated. Fix Drive, copy unverified "
            "archives with scripts/stage3/sync_local_features.py, then rerun the driver."
        )
        sys.exit(1)
    if session_log.exists() and "FIRST_CHUNK_FAILED" in session_log.read_text():
        _log(f"FAILED: a first-chunk check failed; see {session_log}")
        sys.exit(1)
    problems = _stream_check_problems(pending, session_log)
    for line in problems:
        _log(line)
    if any(line.startswith("FAILED") for line in problems):
        sys.exit(1)
    if not progress:
        _log(f"FAILED: {label} made no progress; see {session_log}")
        sys.exit(1)


def _attached(args: argparse.Namespace, user: str, jobs: list[dict], totals: dict) -> None:
    """Collect a session an earlier driver run pushed, for when that run
    stopped before the session ended. The jobs must be the ones it pushed,
    and nothing may have been merged since, so the shards complete before
    the session are the ones complete now."""

    label = "session-01"
    before = {
        job["run_id"]: _complete_shards(_run_root(job) / "model-run", bool(job.get("generation_only")))
        for job in jobs
    }
    pending = _session_jobs([job for job in jobs if len(before[job["run_id"]]) < totals[job["run_id"]]])
    kernel = f"{user}/{args.kernel_title}"
    log_path = _kaggle_dir() / "logs" / f"{args.name}-{label}.log"
    _log(f"{label}: attached to {kernel} (bundle {args.attach}) for "
         f"{', '.join(job['run_id'] for job in pending)}; live log in {log_path.relative_to(PROJECT_ROOT)}")
    _collect(args, kernel, label, args.attach, pending, before, totals, log_path)
    _log("attached session collected; rerun the driver to continue")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="short session name, used for the notebook title")
    parser.add_argument("--job", action="append", required=True, help="CONFIG:RUN_ID or CONFIG:RUN_ID:TP")
    parser.add_argument("--vllm-version", default="0.29.0")
    parser.add_argument("--session-seconds", type=int, default=39600)
    parser.add_argument("--max-sessions", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--drive-remote", default="", help="rclone remote path for main-study outputs")
    parser.add_argument("--kernel-title", default="", help="fixed notebook title for dry runs and sessions")
    parser.add_argument(
        "--no-wheel-cache", action="store_true", help="install from the network instead of the cached wheels"
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="run consecutive one-GPU jobs through one engine per GPU, in order, instead of one at a time",
    )
    parser.add_argument(
        "--final-session", action="store_true",
        help="the study's last session: leave time to read the states of everything generated",
    )
    parser.add_argument(
        "--attach", default="", metavar="BUNDLE",
        help="wait for the session already running in --kernel-title from this bundle (its first 12 digest "
             "characters), then download and merge it as if this run had pushed it; nothing is uploaded or pushed",
    )
    parser.add_argument(
        "--account", default="", metavar="NAME",
        help="run on the Kaggle account whose token is ~/.kaggle/accounts/NAME.token instead of the default",
    )
    args = parser.parse_args()
    if args.attach and (args.dry_run or args.max_sessions != 1 or not args.kernel_title
                        or not re.fullmatch(r"[0-9a-f]{12}", args.attach)):
        parser.error("--attach needs --kernel-title, --max-sessions 1, no --dry-run, and a 12-character bundle digest")
    if not args.account and os.environ.get("KAGGLE_API_TOKEN"):
        # A token from the shell would run on another account with the
        # default account's local files.
        parser.error("KAGGLE_API_TOKEN is set in the shell; unset it, or choose the account with --account")

    jobs = [_mark_session_options(_parse_job(text), args) for text in args.job]
    totals = {job["run_id"]: job["problems"] for job in jobs}
    if args.account:
        _use_account(args.account)
        _check_account(args.account)
    _lock_runs(jobs)
    user = _username()
    if args.attach:
        # The session was pushed by an earlier driver run, after its dry run
        # passed; this run only waits for it and brings its output home.
        _attached(args, user, jobs, totals)
        return
    if args.drive_remote:
        _check_drive_config_dataset(user)
    # Dry runs carry the same raw shards as the GPU session, so the dry run
    # checks the exact carryover the session will restore.
    carryover, carryover_digest = _build_carryover(jobs)
    digest = _upload_bundle(user, carryover)
    wheels = None if args.no_wheel_cache else _ensure_wheels(args, user, digest)
    if args.dry_run:
        _dry_run(args, user, digest, jobs, wheels, carryover_digest)
        return

    for session in range(1, args.max_sessions + 1):
        label = f"session-{session:02d}"
        before = {
            job["run_id"]: _complete_shards(_run_root(job) / "model-run", bool(job.get("generation_only")))
            for job in jobs
        }
        pending = _session_jobs(
            [job for job in jobs if len(before[job["run_id"]]) < totals[job["run_id"]]]
        )
        if not pending:
            _log("all jobs complete")
            return
        if session > 1:
            # Later sessions carry over whatever the last one left without states.
            carryover, carryover_digest = _build_carryover(pending)
            if carryover is not None:
                digest = _upload_bundle(user, carryover)
            else:
                carryover_digest = ""
        _require_passing_dry_run(args, digest, jobs, carryover_digest)
        folder, kernel = _kernel_folder(args, user, digest, pending, wheels, carryover_digest, label)
        _kaggle(
            "kernels", "push", "-p", str(folder),
            "--accelerator", "NvidiaTeslaT4",
            "--timeout", str(args.session_seconds + 1800),
        )
        log_path = _kaggle_dir() / "logs" / f"{args.name}-{label}.log"
        _log(
            f"{label}: pushed {', '.join(job['run_id'] for job in pending)}; "
            f"live log in {log_path.relative_to(PROJECT_ROOT)}"
        )
        _collect(args, kernel, label, digest, pending, before, totals, log_path)
    _log("stopped after --max-sessions; rerun the driver to continue")


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    try:
        main()
    except Exception as error:  # report clearly to the background log
        _log(f"FAILED: {type(error).__name__}: {error}")
        sys.exit(1)
