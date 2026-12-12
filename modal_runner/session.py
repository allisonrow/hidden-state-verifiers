"""Session helpers shared by the Modal worker.

A ``Session`` holds one run's folders, its log, its Drive mirror, and the
secret strings its uploads must never contain. ``real_steps`` wraps the
package commands for generation (``stage2-vllm-generate``), the state pass
(``stage2-state-pass``), and the first-batch check, and ``Monitor`` samples
peak GPU memory and available RAM while they run. ``check_raw_against_plan``
and ``environment_problems`` are the checks a restore and a dry run use.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

RCLONE_ZIP = "rclone-v1.75.2-linux-amd64.zip"
RCLONE_SHA256 = "349ac8fba6ff65d6247043f1750cdcb518ec5d500ef91463a10d37c0ccdf3702"

# The software stack of the main-study runs. torch, vLLM, and Transformers must
# match exactly. Python must be 3.13; the patch release depends on the image
# and is recorded rather than required.
EXPECTED_ENVIRONMENT = {"python": "3.13", "torch": "2.13.0", "vllm": "0.29.0", "transformers": "5.22.1"}
FIRST_CHUNK_MEAN_LOGPROB_LIMIT = 0.1  # the same limits as the Kaggle first-chunk check
FIRST_CHUNK_STATE_PEAK_LIMIT_GIB = 13.5
MIRROR_INTERVAL_SECONDS = 30


def shard_name(index: int) -> str:
    return f"part-{index:04d}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Session:
    """One session's view of a run: its folders, log, Drive mirror, and the
    secret strings its uploads must never contain. The worker subclass
    supplies the credential scan and the upload sweeps."""

    def __init__(self, work: Path, mirror: Any | None, label: str, secrets: list[str], pause_file: Path,
                 run_id: str, interval: float = MIRROR_INTERVAL_SECONDS) -> None:
        self.work = work
        self.mirror = mirror
        self.label = label
        self.secrets = secrets
        self.pause_file = pause_file
        self.run_id = run_id
        self.interval = interval
        self.model_run = work / run_id / "model-run"
        # Existing runs keep their session logs under this folder name.
        self.session_dir = self.model_run / "colab-sessions" / label
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.session_dir / "session-log.txt"
        self._lock = threading.Lock()
        self.stopped_for_secret = False

    # Logging -------------------------------------------------------------
    def log(self, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.log_path.open("a") as handle:
            handle.write(line + "\n")

    # Drive ---------------------------------------------------------------
    def remote_run(self) -> str:
        return f"{self.mirror.remote_root}/{self.run_id}"

    # State of the run ----------------------------------------------------
    def raw_exists(self, name: str) -> bool:
        return (self.model_run / "raw" / f"{name}.jsonl").exists()

    def states_complete(self, name: str) -> bool:
        from dls_project.run.vllm_run import _state_pass_complete

        raw = self.model_run / "raw" / f"{name}.jsonl"
        ids = [json.loads(line)["solution_id"] for line in raw.read_text().splitlines() if line.strip()]
        return _state_pass_complete(self.model_run, name, ids)

    def needs_states(self) -> list[str]:
        names = sorted(path.stem for path in (self.model_run / "raw").glob("part-*.jsonl"))
        return [name for name in names if not self.states_complete(name)]

    def first_check_passed(self) -> bool:
        path = self.model_run / "first-chunk-check.json"
        return path.exists() and bool(json.loads(path.read_text()).get("passed"))


# Checks on a restored run ----------------------------------------------


def check_raw_against_plan(model_run: Path, manifest: dict[str, Any]) -> list[str]:
    """Each raw shard must hold exactly its problem's planned solutions, in
    order, from this run. Returns the problems found."""

    planned: dict[str, list[str]] = {}
    for row in manifest["solutions"]:
        planned.setdefault(row["problem_id"], []).append(row["solution_id"])
    found = []
    for path in sorted((model_run / "raw").glob("part-*.jsonl")):
        index = int(path.stem.split("-")[1])
        if index >= len(manifest["problems"]):
            found.append(f"{path.stem} is outside the run")
            continue
        problem_id = manifest["problems"][index]["problem_id"]
        try:
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        except json.JSONDecodeError:
            found.append(f"{path.stem} does not parse")
            continue
        if [row.get("solution_id") for row in rows] != planned.get(problem_id):
            found.append(f"{path.stem} does not hold problem {problem_id}'s planned solutions")
        if any(row.get("run_id") != manifest["run_id"] or row.get("problem_id") != problem_id for row in rows):
            found.append(f"{path.stem} names another run or problem")
    return found


# Real generation, state pass, and checks (GPU) ---------------------------

class Monitor:
    """Peak GPU memory (nvidia-smi) and lowest available RAM, sampled every few seconds."""

    def __init__(self, interval: float = 5.0) -> None:
        self.interval = interval
        self.gpu_peak_mib = 0
        self.ram_min_available_gib: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=10).stdout.split()
                if used:
                    self.gpu_peak_mib = max(self.gpu_peak_mib, max(int(value) for value in used))
            except Exception:
                pass
            try:
                for line in Path("/proc/meminfo").read_text().splitlines():
                    if line.startswith("MemAvailable:"):
                        gib = int(line.split()[1]) / 2**20
                        low = self.ram_min_available_gib
                        self.ram_min_available_gib = gib if low is None else min(low, gib)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "Monitor":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=15)

    def report(self) -> dict[str, Any]:
        low = self.ram_min_available_gib
        return {"gpu_peak_mib": self.gpu_peak_mib, "ram_min_available_gib": None if low is None else round(low, 2)}


def project_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "dls_project", *args]


def gpu_env() -> dict[str, str]:
    return dict(os.environ, CUDA_VISIBLE_DEVICES="0", VLLM_USE_FLASHINFER_SAMPLER="0")


def real_steps(session: Session, config: Path, preflight: Path) -> dict[str, Callable]:
    model_run = session.model_run

    def generate(to_generate: list[str], skip: list[str], number: int) -> dict[str, Any]:
        skip_file = session.session_dir / f"skip-batch-{number:02d}.json"
        skip_file.write_text(json.dumps(skip))
        status = session.session_dir / f"generation-status-batch-{number:02d}.json"
        started = time.time()
        with Monitor() as monitor:
            code = subprocess.run(project_command(
                "stage2-vllm-generate", "--config", str(config), "--preflight-dir", str(preflight),
                "--output-dir", str(model_run), "--skip-shards", str(skip_file), "--group", "0/1",
                "--status-output", str(status), "--pause-file", str(session.pause_file),
            ), env=gpu_env()).returncode
        seconds = time.time() - started
        produced = model_run / "generation-summaries" / "group-0-of-1.json"
        result: dict[str, Any] = {"exit_code": code, "process_seconds": round(seconds, 1), **monitor.report()}
        if produced.exists():
            kept = produced.with_name(f"batch-{number:02d}-{session.label}.json")
            produced.replace(kept)
            item = json.loads(kept.read_text())
            engine = float(item.get("engine_seconds") or 0)
            result.update(tokens=item.get("generated_tokens"), engine_seconds=round(engine, 1),
                          tokens_per_second=item.get("tokens_per_second"),
                          # Engine start-up, including the model load, is the
                          # process time the engine was not stepping.
                          seconds_outside_engine=round(seconds - engine, 1))
        return result

    def read_states(shards: list[str], number: int) -> dict[str, Any]:
        status = session.session_dir / f"state-pass-status-batch-{number:02d}.json"
        started = time.time()
        with Monitor() as monitor:
            code = subprocess.run(project_command(
                "stage2-state-pass", "--config", str(config), "--preflight-dir", str(preflight),
                "--run-dir", str(model_run), "--group", "0/1", "--only-shards", ",".join(shards),
                "--status-output", str(status), "--pause-file", str(session.pause_file),
            ), env=gpu_env()).returncode
        seconds = time.time() - started
        per_solution = 0.0
        for name in shards:
            path = model_run / "capture" / f"{name}.jsonl"
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.strip():
                        per_solution += float(json.loads(line).get("state_pass_seconds") or 0)
        return {"exit_code": code, "process_seconds": round(seconds, 1),
                "solution_seconds": round(per_solution, 1),
                # Model load and set-up: process time not spent on solutions.
                "seconds_outside_solutions": round(seconds - per_solution, 1), **monitor.report()}

    def check_first_batch(shards: list[str]) -> dict[str, Any]:
        """The first-chunk checks of the Kaggle session, applied to the first batch."""

        verdict: dict[str, Any] = {"passed": False, "shards": shards}
        records = []
        # Each shard must have states for every solution its raw shard holds;
        # the count comes from the raw shards, so it holds for any N.
        expected = 0
        for name in shards:
            path = model_run / "capture" / f"{name}.jsonl"
            if not path.exists():
                verdict["reason"] = f"no states for {name}"
                return verdict
            records.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
            raw = model_run / "raw" / f"{name}.jsonl"
            expected += sum(1 for line in raw.read_text().splitlines() if line.strip())
        if len(records) != expected:
            verdict["reason"] = f"expected {expected} solutions with states, found {len(records)}"
            return verdict
        worst = 0.0
        for record in records:
            error = (record.get("state_logprob_comparison") or {}).get("mean_absolute_error")
            if not isinstance(error, (int, float)) or error != error or error in (float("inf"), float("-inf")):
                verdict["reason"] = f"{record.get('solution_id')}: no finite log-probability comparison"
                return verdict
            worst = max(worst, error)
        if worst > FIRST_CHUNK_MEAN_LOGPROB_LIMIT:
            verdict["reason"] = f"mean log-probability difference {worst:.4f} exceeds {FIRST_CHUNK_MEAN_LOGPROB_LIMIT}"
            return verdict
        output = session.session_dir / "first-batch-features.json"
        subprocess.run(project_command("stage3-check-features", "--config", str(config), "--run-dir", str(model_run),
                                       "--shards", ",".join(shards), "--output", str(output)),
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if not output.exists():
            verdict["reason"] = "the feature check did not run"
            return verdict
        reason = json.loads(output.read_text()).get("reason")
        if reason:
            verdict["reason"] = reason
            return verdict
        peak = max((record.get("state_pass_peak_gpu_memory_bytes") or 0) for record in records)
        if peak / 2**30 > FIRST_CHUNK_STATE_PEAK_LIMIT_GIB:
            verdict["reason"] = f"state-pass peak {peak / 2**30:.2f} GiB exceeds {FIRST_CHUNK_STATE_PEAK_LIMIT_GIB} GiB"
            return verdict
        verdict.update(passed=True, solutions=len(records), worst_mean_logprob_difference=worst,
                       state_pass_peak_gpu_memory_bytes=peak)
        return verdict

    return {"generate": generate, "read_states": read_states, "check_first_batch": check_first_batch}


# Environment ---------------------------------------------------------------


def environment() -> dict[str, str | None]:
    import importlib.metadata as metadata

    found: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in ("torch", "vllm", "transformers"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def environment_problems(found: dict[str, str | None] | None = None) -> list[str]:
    found = environment() if found is None else found
    problems = []
    for name, value in EXPECTED_ENVIRONMENT.items():
        actual = found.get(name)
        matches = (actual or "").split(".")[:2] == value.split(".") if name == "python" else actual == value
        if not matches:
            problems.append(f"{name} is {actual}, expected {value}{'.x' if name == 'python' else ''}")
    return problems
