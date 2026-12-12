"""Verified copies of run outputs to a remote store through rclone.

The main study writes more feature data than a Kaggle session can keep, so
each session copies finished files to the study's Google Drive folder while
it runs. A file counts as stored only after the remote listing shows exactly
one copy with the same size and MD5 hash as the local file. Only then is a
receipt written beside the run, and only then may a large local file be
deleted.

Rclone does the copying; any rclone remote works, so tests and the transfer
gate can use a local directory remote with the same code path as Drive.
Credentials stay in the rclone config file, which callers keep outside every
saved output directory. Nothing here prints or records the config.
"""

from __future__ import annotations

import configparser
import hashlib
from collections import Counter
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from dls_project.io import write_json_atomic

RECEIPTS = "transfer-receipts"


class TransferError(RuntimeError):
    """A copy could not be verified."""


def file_hashes(path: Path) -> tuple[int, str, str]:
    """Size, MD5, and SHA-256 of a local file."""

    md5 = hashlib.md5()
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    return size, md5.hexdigest(), sha.hexdigest()


@dataclass
class Rclone:
    binary: str
    config: str | None = None
    retries: int = 5
    # Wall-clock time (time.time()) after which no rclone process may run.
    # A session sets it for its closing steps; a copy still running then is
    # killed and counts as failed, so its local file is kept.
    deadline: float | None = None
    # Drive uploads in chunks of this size; with rclone's default of 8 MiB a
    # copy runs at about 1.6 MiB/s. Other backends ignore the flag.
    upload_chunk: str = "64M"

    def command(self, *args: str) -> list[str]:
        base = [self.binary]
        if self.config:
            base += ["--config", self.config]
        return [*base, *args]

    def seconds_left(self) -> float | None:
        return None if self.deadline is None else self.deadline - time.time()

    def run(self, *args: str, timeout: float = 300, check: bool = True) -> subprocess.CompletedProcess:
        left = self.seconds_left()
        if left is not None and left <= 0:
            raise TransferError(f"rclone {args[0]} not started: the session deadline has passed")
        started = time.monotonic()
        process = subprocess.Popen(
            self.command(*args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        while True:
            try:
                stdout, stderr = process.communicate(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                left = self.seconds_left()
                over_time = time.monotonic() - started >= timeout
                if over_time or (left is not None and left <= 0):
                    process.kill()
                    process.communicate()
                    # A hung or cut-off copy is a failed copy: the caller keeps the local file.
                    reason = f"timed out after {timeout:.0f} s" if over_time else "stopped at the session deadline"
                    raise TransferError(f"rclone {args[0]} {reason}") from None
        result = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
        if check and result.returncode != 0:
            # rclone's own messages name paths and HTTP errors, not secrets.
            raise TransferError(f"rclone {args[0]} failed ({result.returncode}): {result.stderr[-1500:]}")
        return result

    def copy_file(self, local: Path, remote: str) -> None:
        # Ten minutes plus one minute per 100 MiB covers a slow link; a
        # 34 MiB feature archive normally takes a few seconds.
        timeout = 600 + 60 * local.stat().st_size / (100 * 2**20)
        self.run("copyto", str(local), remote, "--retries", str(self.retries), "--low-level-retries", "20",
                 "--drive-chunk-size", self.upload_chunk, timeout=timeout)

    def entries(self, remote_dir: str, name: str) -> list[dict[str, Any]]:
        """Every remote object called ``name`` directly inside ``remote_dir``."""

        result = self.run(
            "lsjson", "--hash", "--files-only", "--no-mimetype", "--max-depth", "1",
            "--include", "/" + _escape_filter(name), remote_dir, check=False,
        )
        if result.returncode != 0:
            if "directory not found" in result.stderr.lower():
                return []
            raise TransferError(f"rclone lsjson failed ({result.returncode}): {result.stderr[-1500:]}")
        return [item for item in json.loads(result.stdout or "[]") if item.get("Name") == name]

    def list_tree(self, remote_dir: str) -> list[dict[str, Any]]:
        result = self.run("lsjson", "--hash", "--files-only", "--no-mimetype", "-R", remote_dir, check=False)
        if result.returncode != 0:
            if "directory not found" in result.stderr.lower():
                return []
            raise TransferError(f"rclone lsjson failed ({result.returncode}): {result.stderr[-1500:]}")
        return json.loads(result.stdout or "[]")

    def make_dir(self, remote_dir: str) -> None:
        self.run("mkdir", remote_dir)

    def duplicate_dirs(self, remote_dir: str) -> list[str]:
        """Folder paths that occur more than once. Drive allows two folders
        of the same name side by side; separate rclone processes copying at
        once into a missing folder each create one."""

        result = self.run("lsjson", "--dirs-only", "--no-mimetype", "-R", remote_dir, check=False)
        if result.returncode != 0:
            if "directory not found" in result.stderr.lower():
                return []
            raise TransferError(f"rclone lsjson failed ({result.returncode}): {result.stderr[-1500:]}")
        counts = Counter(item["Path"] for item in json.loads(result.stdout or "[]"))
        return sorted(path for path, count in counts.items() if count > 1)

    def purge(self, remote_dir: str, attempts: int = 4) -> bool:
        """Remove a test folder, repeating while any copy of it remains."""

        for _ in range(attempts):
            self.run("purge", remote_dir, check=False)
            # Gone only once listing the folder itself fails.
            if self.run("lsjson", "--max-depth", "1", remote_dir, check=False).returncode != 0:
                return True
        return False

    def delete_named(self, remote_dir: str, name: str) -> None:
        self.run("delete", "--max-depth", "1", "--include", "/" + _escape_filter(name), remote_dir)

    def download(self, remote: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        self.run("copyto", remote, str(local), "--retries", str(self.retries), timeout=3600)

    def version(self) -> str:
        return self.run("version", timeout=60).stdout.splitlines()[0].strip()


def _escape_filter(name: str) -> str:
    return "".join("\\" + char if char in "*?[]{}\\" else char for char in name)


def _md5_of(entry: dict[str, Any]) -> str | None:
    hashes = entry.get("Hashes") or {}
    value = hashes.get("md5") or hashes.get("MD5")
    return value.lower() if isinstance(value, str) else None


class Mirror:
    """Copies files under ``base`` to the same relative paths under ``remote_root``.

    A receipt for ``<run>/model-run/<rest>`` is written to
    ``<run>/model-run/transfer-receipts/<rest>.json``, so receipts travel with
    the run they describe.
    """

    def __init__(self, rclone: Rclone, base: Path, remote_root: str, retry_seconds: float = 5.0) -> None:
        self.rclone = rclone
        self.base = base
        self.remote_root = remote_root.rstrip("/")
        self.retry_seconds = retry_seconds
        self._made_dirs: set[str] = set()

    def ensure_dirs(self, paths: Iterable[Path]) -> None:
        """Create each remote folder these files go to, one at a time, before
        parallel copies start. Separate rclone processes copying at once into
        a missing Drive folder each create it, leaving duplicate folders."""

        for remote_dir in sorted({self.remote_for(path).rpartition("/")[0] for path in paths}):
            if remote_dir not in self._made_dirs:
                self.rclone.make_dir(remote_dir)
                self._made_dirs.add(remote_dir)

    def relative(self, path: Path) -> Path:
        return path.resolve().relative_to(self.base.resolve())

    def remote_for(self, path: Path) -> str:
        return f"{self.remote_root}/{self.relative(path).as_posix()}"

    def receipt_for(self, path: Path) -> Path:
        parts = self.relative(path).parts
        if "model-run" in parts[:-1]:
            # Receipts sit inside the run directory they describe, where the
            # state pass and the local driver look for them.
            index = parts.index("model-run")
            return self.base.joinpath(*parts[: index + 1], RECEIPTS, *parts[index + 1 : -1], parts[-1] + ".json")
        if len(parts) < 2:
            return self.base / RECEIPTS / f"{parts[0]}.json"
        return self.base / parts[0] / RECEIPTS / Path(*parts[1:]).with_name(parts[-1] + ".json")

    def receipt(self, path: Path) -> dict[str, Any] | None:
        receipt = self.receipt_for(path)
        if not receipt.exists():
            return None
        return json.loads(receipt.read_text())

    def upload(self, path: Path, *, delete_after: bool = False, attempts: int = 3) -> dict[str, Any]:
        """Copy one file, verify the remote copy, write its receipt, and
        optionally delete the local file. Raises TransferError if the remote
        copy cannot be verified; the local file is then always kept."""

        size, md5, sha = file_hashes(path)
        existing = self.receipt(path)
        if existing and existing["sha256"] == sha and existing["md5"] == md5:
            if delete_after:
                path.unlink()
            return existing
        remote = self.remote_for(path)
        remote_dir, _, name = remote.rpartition("/")
        problem = "not attempted"
        for attempt in range(1, attempts + 1):
            try:
                self.rclone.copy_file(path, remote)
                entries = self.rclone.entries(remote_dir, name)
                if len(entries) > 1:
                    # Drive allows two files with one name. Remove every copy
                    # and upload once more rather than guess which is right.
                    self.rclone.delete_named(remote_dir, name)
                    self.rclone.copy_file(path, remote)
                    entries = self.rclone.entries(remote_dir, name)
                if len(entries) != 1:
                    problem = f"{len(entries)} remote copies"
                elif int(entries[0].get("Size", -1)) != size:
                    problem = f"remote size {entries[0].get('Size')} differs from {size}"
                elif _md5_of(entries[0]) != md5:
                    problem = f"remote MD5 {_md5_of(entries[0])} differs from {md5}"
                else:
                    record = {
                        "schema_version": 1,
                        "local_path": self.relative(path).as_posix(),
                        "remote": remote,
                        "size": size,
                        "md5": md5,
                        "sha256": sha,
                        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    write_json_atomic(self.receipt_for(path), record)
                    if delete_after:
                        path.unlink()
                    return record
            except TransferError as error:
                problem = str(error)
            left = self.rclone.seconds_left()
            if left is not None and left <= 0:
                break
            time.sleep(max(0.0, min(30, self.retry_seconds * attempt, left if left is not None else 30)))
        raise TransferError(f"could not verify {self.relative(path)}: {problem}")

    def restore(self, relative: str, target: Path) -> Path:
        """Download one mirrored file to ``target`` and check it against its receipt."""

        receipt_path = self.receipt_for(self.base / relative)
        receipt = json.loads(receipt_path.read_text())
        self.rclone.download(receipt["remote"], target)
        size, md5, sha = file_hashes(target)
        if (size, md5, sha) != (receipt["size"], receipt["md5"], receipt["sha256"]):
            raise TransferError(f"restored {relative} does not match its receipt")
        return target


def shard_is_ready(model_run: Path, name: str) -> bool:
    """A shard's state pass is finished: capture is the last file it writes."""

    return (model_run / "capture" / f"{name}.jsonl").exists()


def mirror_run(
    mirror: Mirror,
    model_run: Path,
    *,
    delete_features: bool,
    generation_only: bool = False,
    include_metadata: bool = False,
    workers: int = 1,
    keep_archive: Callable[[str], bool] | None = None,
) -> dict[str, int]:
    """Copy a run's finished files. Raw shards are copied as soon as they
    exist; a shard's feature archive, feature records, and capture records
    are copied once its state pass is finished, and the archive is then
    deleted locally if ``delete_features``. ``include_metadata`` also copies
    every other small file, for the final sweep of a session. An archive for
    which ``keep_archive(shard name)`` is true is copied but kept locally, for
    example until its features have been checked.

    Up to ``workers`` files are copied at once. Each file is verified and
    receipted on its own, so parallel copies never change which files are
    deleted. After a failure no further copy starts, and the first error is
    raised once the copies in flight have finished."""

    tasks: list[tuple[Path, bool]] = []
    for raw in sorted((model_run / "raw").glob("part-*.jsonl")):
        if mirror.receipt(raw) is None or include_metadata:
            tasks.append((raw, False))
        if generation_only:
            continue
        name = raw.stem
        if not shard_is_ready(model_run, name):
            continue
        archive = model_run / "features" / f"{name}.npz"
        for path in [model_run / "features" / f"{name}.jsonl", model_run / "capture" / f"{name}.jsonl"]:
            if mirror.receipt(path) is None:
                tasks.append((path, False))
        if archive.exists():
            tasks.append((archive, delete_features and not (keep_archive is not None and keep_archive(name))))
    if include_metadata:
        skip = {"raw", "features", "capture", RECEIPTS}
        for path in sorted(model_run.rglob("*")):
            relative = path.relative_to(model_run)
            if path.is_file() and relative.parts[0] not in skip:
                tasks.append((path, False))

    counts = {"uploaded": 0, "deleted": 0}
    errors: list[TransferError] = []
    lock = threading.Lock()

    def copy(task: tuple[Path, bool]) -> None:
        path, delete_after = task
        with lock:
            if errors:
                return
        try:
            mirror.upload(path, delete_after=delete_after)
        except TransferError as error:
            with lock:
                errors.append(error)
            return
        with lock:
            counts["uploaded"] += 1
            counts["deleted"] += int(delete_after)

    if workers <= 1:
        for task in tasks:
            copy(task)
            if errors:
                break
    elif tasks:
        # A failure here is a failed sweep, like a failed copy: nothing is deleted.
        mirror.ensure_dirs(path for path, _ in tasks)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(copy, tasks))
    if errors:
        raise errors[0]
    return counts


def verified_archive(model_run: Path, name: str, expected_sha256: str) -> bool:
    """Whether a shard's feature archive is present locally or was verified
    on the remote before its local copy was deleted."""

    archive = model_run / "features" / f"{name}.npz"
    if archive.exists():
        return True
    receipt = model_run / RECEIPTS / "features" / f"{name}.npz.json"
    if not receipt.exists():
        return False
    return json.loads(receipt.read_text()).get("sha256") == expected_sha256


def secret_strings(config_path: Path) -> list[str]:
    """Values in an rclone config that must never appear in saved output."""

    parser = configparser.RawConfigParser()
    parser.read(config_path)
    values: list[str] = []
    for section in parser.sections():
        for key, value in parser.items(section):
            if key == "token":
                try:
                    token = json.loads(value)
                except json.JSONDecodeError:
                    values.append(value)
                    continue
                values += [str(token.get(k, "")) for k in ("access_token", "refresh_token")]
            elif key in {"client_secret", "password", "service_account_credentials"}:
                values.append(value)
    return [value for value in values if len(value) >= 12]


def scan_for_secrets(root: Path, secrets: Iterable[str], skip_suffixes: tuple[str, ...] = (".npz",)) -> list[Path]:
    """Files under ``root`` that contain any secret string."""

    needles = [value.encode() for value in secrets if value]
    found = []
    if not needles:
        return found
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix in skip_suffixes or path.is_symlink():
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if any(needle in data for needle in needles):
            found.append(path)
    return found
