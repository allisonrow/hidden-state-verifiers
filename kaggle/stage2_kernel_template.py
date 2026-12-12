"""Run Stage 2 separate-pass jobs in one Kaggle T4 x2 session.

The local driver ``scripts/kaggle_driver.py`` fills in the settings below and
pushes this file as a private Kaggle notebook. The project bundle arrives as a
private Kaggle dataset, and a cached set of package wheels arrives as the
output of a separate wheel notebook. This file contains orchestration only;
generation, state reading, and records stay in the installed ``dls_project``
package.

The session installs the environment once, restores any raw shards carried
over from an earlier session, and runs its jobs in order. With one vLLM GPU
per engine, a job runs like this:

1. GPU 0 generates the first chunk, a short ZebraLogic problem and the
   hardest MATH problem, while GPU 1 already generates its half of the rest;
2. GPU 0 reads the first chunk's states and checks them. A disagreement
   stops GPU 1 and the session. A crash of the state pass itself lets
   generation finish, skips the state passes, and stops the session after
   this job, so the raw shards can be read in a later session;
3. GPU 0 generates its half of the rest;
4. both GPUs read the remaining states, longest shards first, split by tokens.

When the config sets tensor_parallel_size 2, one engine uses both GPUs, so
the first chunk and its check run before the rest starts. A background
monitor records each GPU's peak memory use during each job.

Everything is written under /kaggle/working, which the driver downloads when
the session ends. Main-study sessions also mirror finished files to Google
Drive through rclone while they run (``dls_project.run.transfer``): raw shards
as soon as they exist, and a shard's features once its state pass is done. A
feature archive is deleted locally only after its remote copy's size and MD5
are verified, so the session stays under Kaggle's output limit. The rclone
config comes from the file ``dls-rclone.conf`` in a private dataset,
``dls-drive-config``, attached only to main-study sessions, because Kaggle
Secrets are not delivered to notebook versions pushed through the API. The
config is copied outside /kaggle/working, and every saved file is
scanned for its secret values before the session ends.

The session ends inside its budget even if Drive stalls. Jobs plan to finish
12 minutes before the end. At 9 minutes before, the deadline stop pauses new
work and ends any GPU process still running a minute later. The last Drive
sweep must finish 2 minutes before the end; a copy still running then is
killed and its local file kept. The session then writes session-end.json and
logs RECOVERY_DISK with the saved size, the feature archives not verified on
Drive, and the free space the download needs, runs the credential scan, and
copies its log to Drive.
"""

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

# Each job: {"config": ..., "run_id": ..., "skip_shards": [...], "tensor_parallel": 1 or 2, "solutions": n}
# Filled in as JSON text and parsed, so JSON values such as true and false
# can never be read as Python source.
JOBS = json.loads(r"""__JOBS__""")
BUNDLE_SHA256 = "__BUNDLE_SHA256__"
# Raw shards from earlier sessions that still need states, or "" for none.
CARRYOVER_SHA256 = "__CARRYOVER_SHA256__"
VLLM_VERSION = "__VLLM_VERSION__"
SESSION_BUDGET_SECONDS = __SESSION_BUDGET_SECONDS__
# A dry run runs on a free CPU session: it installs everything, runs the test
# suite on these package versions, and checks each job's tokenizer, prompts,
# vLLM settings, and engine API. It never loads a model onto a GPU.
DRY_RUN = __DRY_RUN__
# Main-study storage: an rclone remote path such as "dlsdrive:DLS-main-study",
# or "" for pilot sessions that keep everything in /kaggle/working.
DRIVE_REMOTE = "__DRIVE_REMOTE__"
SESSION_LABEL = "__SESSION_LABEL__"
RCLONE_ZIP = "__RCLONE_ZIP__"
RCLONE_SHA256 = "__RCLONE_SHA256__"
# The rclone config file in the private dataset attached for main-study sessions.
DRIVE_CONFIG_FILE = "dls-rclone.conf"

# The first-chunk check stops a job if the separate pass disagrees with vLLM
# by more than this mean absolute log-probability difference, in nats.
# Kernel-level differences are expected to be far smaller; a misaligned token
# position or a wrong log-probability mode gives errors of several nats.
FIRST_CHUNK_MEAN_LOGPROB_LIMIT = 0.1
# Jobs plan to finish this long before the end of the budget, leaving the
# closing steps their time: the deadline stop at FINAL_SWEEP_SECONDS +
# FINAL_STEPS_SECONDS before the end, then the last Drive sweep, then the
# storage report, credential scan, and log copy.
RESERVE_SECONDS = 720
# Planning allowance for the closing state pass, per solution, split over two
# GPUs, when a job does not set its own from its config.
STATE_PASS_SECONDS_PER_SOLUTION = 6
# The first chunk's state pass must leave this much of a T4's memory unused.
FIRST_CHUNK_STATE_PEAK_LIMIT_GIB = 13.5
# Kaggle keeps at most 20 GB (18.6 GiB) of output. Work pauses well before
# that, leaving room for the problems and shard already in progress.
OUTPUT_LIMIT_GIB = 16.5
MIRROR_INTERVAL_SECONDS = 60
# Drive copies in flight at once. One copy at a time runs at about 1.6 MiB/s,
# too slow for the features a job's state pass writes at its end.
UPLOAD_WORKERS = 4
# Consecutive failed mirror sweeps, each with three verified-copy attempts per
# file and rclone's own retries, before the session pauses new work.
FAILED_SWEEPS_BEFORE_PAUSE = 2
# A job is not started with less than this left, so no job runs into
# Kaggle's 12-hour limit; its work carries over to the next session.
MIN_JOB_START_SECONDS = 2700
# The closing steps after the last Drive sweep (storage report, credential
# scan, log copy) get this long; the final sweep stops this far before the
# end of the budget, so the session exits inside it even if Drive stalls.
FINAL_STEPS_SECONDS = 120
# GPU work is stopped this long before the final sweep's deadline, so the
# sweep always has its window: pause first, then terminate what still runs.
FINAL_SWEEP_SECONDS = 420
DEADLINE_STOP_GRACE_SECONDS = 60
# Generation drops its unfinished solutions this long before the deadline stop
# and exits normally. Thinking responses can still be running long after the
# generation budget; without this margin the deadline stop terminates both
# engines and the job is marked failed. Solutions in flight are lost either
# way; the time left goes to generation, since completing one more problem is
# worth more than reading states that a later session reads cheaply.
GENERATION_ABORT_MARGIN_SECONDS = 60
# The closing state pass is skipped, and its shards carried over, with less
# than this left before the reserve: loading the model alone takes about a
# minute.
MIN_STATE_PASS_SECONDS = 180
# In the study's last session a stream stops generating early enough to read
# the states of everything it generated: each run still to read gets this
# long for loading the model, on top of its per-solution allowance and the
# minimum pass time; the closing CPU checks get CLOSING_CHECK_SECONDS; and no
# new problem starts in the FINAL_DRAIN_SECONDS before generation stops, so
# solutions in flight can finish.
STATE_PASS_LOAD_SECONDS = 120
CLOSING_CHECK_SECONDS = 120
FINAL_DRAIN_SECONDS = 1800
# A sweep running longer than this is logged as slow; work continues.
SLOW_SWEEP_SECONDS = 900
# Room asked for on the local machine beyond the saved output.
DOWNLOAD_MARGIN_GIB = 1.0

STARTED = time.time()
OUTPUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
# The working copy of the rclone config; never under /kaggle/working.
CONFIG_DIR = Path("/kaggle/temp/rclone-config")
LOG = OUTPUT / "session-log.txt"


def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a") as handle:
        handle.write(line + "\n")


def run(*args, env=None):
    subprocess.run(list(args), check=True, env=env)


def project_command(*args):
    return [sys.executable, "-m", "dls_project", *args]


def remaining_seconds():
    return SESSION_BUDGET_SECONDS - (time.time() - STARTED)


def find_bundle():
    candidates = sorted(INPUT.rglob("dls-project-*.bundle"))
    for path in candidates:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == BUNDLE_SHA256:
            return path
    raise FileNotFoundError(f"no input bundle with SHA-256 {BUNDLE_SHA256}: {candidates}")


def restore_carryover():
    """Unpack raw shards carried over from earlier sessions, if any."""

    if not CARRYOVER_SHA256:
        return
    for path in sorted(INPUT.rglob("carryover-*.carry")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == CARRYOVER_SHA256:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                archive.extractall(OUTPUT)
            receipts = sum(1 for name in names if "/transfer-receipts/" in name)
            log(f"restored {len(names) - receipts} carried-over raw shards and {receipts} Drive receipts")
            return
    raise FileNotFoundError(f"no carryover archive with SHA-256 {CARRYOVER_SHA256}")


class GpuMemoryMonitor:
    """Samples each GPU's used memory with nvidia-smi and keeps the peak."""

    def __init__(self, interval=5.0):
        self.interval = interval
        self.peaks = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                output = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10,
                ).stdout
                for line in output.strip().splitlines():
                    index, used, total = (int(part.strip()) for part in line.split(","))
                    peak = self.peaks.get(index, {"peak_used_mib": 0, "total_mib": total})
                    peak["peak_used_mib"] = max(peak["peak_used_mib"], used)
                    self.peaks[index] = peak
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)


def memory_note():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, rest = line.partition(":")
        if name in {"MemTotal", "MemAvailable"}:
            values[name] = round(int(rest.split()[0]) / 1024 / 1024, 1)
    return f"RAM total {values.get('MemTotal')} GiB, available {values.get('MemAvailable')} GiB"


def install(project):
    """Install from the cached wheels when present, otherwise from the network."""

    targets = [f"vllm=={VLLM_VERSION}", "-r", str(project / "requirements-gpu.txt")]
    wheels = sorted(INPUT.rglob(f"wheels-vllm-{VLLM_VERSION}"))
    started = time.time()
    if wheels:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels[0]), *targets]
        )
        if result.returncode == 0:
            run(sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels[0]),
                "-e", str(project))
            log(f"installed from cached wheels in {time.time() - started:.0f} s")
            return
        log("cached wheels did not install; falling back to the network")
    run(sys.executable, "-m", "pip", "install", "-q", *targets)
    run(sys.executable, "-m", "pip", "install", "-q", "-e", str(project))
    log(f"installed from the network in {time.time() - started:.0f} s")


def output_gib(root=None):
    root = OUTPUT if root is None else root
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) / 2**30


def setup_rclone():
    """Unpack the pinned rclone build from the bundle dataset."""

    archives = [path for path in INPUT.rglob(RCLONE_ZIP)]
    for path in archives:
        if hashlib.sha256(path.read_bytes()).hexdigest() == RCLONE_SHA256:
            target = Path("/kaggle/temp/rclone")
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path) as archive:
                archive.extractall(target)
            binary = next(target.rglob("rclone"))
            binary.chmod(0o755)
            return str(binary)
    raise FileNotFoundError(f"no {RCLONE_ZIP} with the pinned SHA-256 in the inputs")


def drive_config():
    """Copy the rclone config from the private config dataset outside
    /kaggle/working, where rclone may also write refreshed tokens.
    Returns its path, or None with a reason. Reasons never include the
    file's contents."""

    found = sorted(INPUT.rglob(DRIVE_CONFIG_FILE))
    if len(found) != 1:
        return None, f"expected one {DRIVE_CONFIG_FILE} in the inputs, found {len(found)}"
    text = found[0].read_text(errors="replace")
    lines = [line.strip() for line in text.splitlines()]
    if "[dlsdrive]" not in lines or "type = drive" not in lines or not any(line.startswith("token =") for line in lines):
        return None, f"{DRIVE_CONFIG_FILE} is not an rclone config with a [dlsdrive] Drive remote and a token, one setting per line"
    folder = CONFIG_DIR
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    path = folder / "rclone.conf"
    path.write_text(text)
    path.chmod(0o600)
    return path, None


# GPU processes started by jobs, so the deadline stop can end them.
CHILDREN = []
HARD_STOPPED = threading.Event()
GUARD_CANCELLED = threading.Event()


class NotStarted:
    """Stands in for a process that the deadline stop did not let start."""

    returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        pass

    def kill(self):
        pass


def start_process(command, env):
    if HARD_STOPPED.is_set():
        log(f"NOT_STARTED after the deadline stop: {' '.join(command[3:5])}")
        return NotStarted()
    process = subprocess.Popen(command, env=env)
    CHILDREN.append(process)
    return process


def generation_exited_cleanly(run_id, codes):
    """Log generation engines that did not exit cleanly. Engines the deadline
    stop terminated are not failures: their written shards are whole and the
    rest carry over."""

    if all(code == 0 for code in codes):
        return True
    if HARD_STOPPED.is_set():
        log(f"GENERATION_STOPPED_AT_DEADLINE {run_id}: exit codes {codes}; written shards are kept "
            "and unfinished problems carry over")
    else:
        log(f"GENERATION_FAILED {run_id}: exit codes {codes}")
    return False


def deadline_stop():
    """Stop GPU work at the deadline: no new problem or shard starts, work in
    progress gets DEADLINE_STOP_GRACE_SECONDS, then what still runs is
    terminated. Written raw shards are whole; a shard whose states were cut
    off has no capture record, so a later session reads it again."""

    HARD_STOPPED.set()
    if not PAUSE.exists():
        PAUSE.write_text("session deadline\n")
    running = [process for process in CHILDREN if process.poll() is None]
    log(f"DEADLINE_STOP: {remaining_seconds():.0f} s left; nothing new starts; {len(running)} processes running")
    waited = time.time()
    while any(process.poll() is None for process in running) and time.time() - waited < DEADLINE_STOP_GRACE_SECONDS:
        time.sleep(1)
    for process in running:
        if process.poll() is None:
            process.terminate()
    waited = time.time()
    while any(process.poll() is None for process in running) and time.time() - waited < DEADLINE_STOP_GRACE_SECONDS:
        time.sleep(1)
    for process in running:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)
    stopped = sum(1 for process in running if process.returncode not in (0, None))
    log(f"DEADLINE_STOP: done; {stopped} processes were stopped before finishing")


def start_deadline_guard(stop_at):
    def guard():
        if not GUARD_CANCELLED.wait(max(0.0, stop_at - time.time())):
            deadline_stop()

    thread = threading.Thread(target=guard, daemon=True)
    thread.start()
    return thread


class DriveMirror:
    """Mirrors each job's finished files to Drive in the background.

    One thread sweeps finished files to Drive. A second, independent thread
    watches saved output every minute, so a stalled copy can never stop the
    16.5 GiB guard from pausing new work."""

    def __init__(self, mirror, jobs, interval=None):
        self.mirror = mirror
        self.jobs = jobs
        self.interval = MIRROR_INTERVAL_SECONDS if interval is None else interval
        self.failures = 0
        self.uploaded = 0
        self.last_error = None
        self.sweep_started = None
        self._slow_logged = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._watcher = threading.Thread(target=self._watch, daemon=True)

    def _ready(self, job):
        model_run = self.mirror.base / job["run_id"] / "model-run"
        if not model_run.exists():
            return None
        if job.get("stream"):
            # A streamed run is mirrored from the start; each archive is kept
            # until its shard's features pass their check (see _sweep_jobs).
            return model_run
        # Keep the first chunk's archives until its checks have read them.
        if not job.get("generation_only") and not job.get("first_chunk_passed") and not (
            model_run / "first-chunk-check.json"
        ).exists():
            return None
        return model_run

    def sweep(self, include_metadata=False):
        from dls_project.run.transfer import TransferError, mirror_run

        failures_before = self.failures
        self.sweep_started = time.time()
        try:
            self._sweep_jobs(include_metadata, TransferError, mirror_run)
        finally:
            self.sweep_started = None
            self._slow_logged = False
        if self.failures == failures_before:
            self.failures = 0

    def _sweep_jobs(self, include_metadata, TransferError, mirror_run):
        for job in self.jobs:
            model_run = self._ready(job)
            if model_run is None:
                continue
            try:
                keep = None
                if job.get("stream"):
                    def keep(name, model_run=model_run):
                        return not feature_check_passed(model_run, name)
                counts = mirror_run(
                    self.mirror, model_run, delete_features=True,
                    generation_only=bool(job.get("generation_only")), include_metadata=include_metadata,
                    workers=UPLOAD_WORKERS, keep_archive=keep,
                )
                self.uploaded += counts["uploaded"]
            except (TransferError, OSError) as error:
                self.failures += 1
                self.last_error = str(error)[-500:]
                log(f"TRANSFER_RETRY {job['run_id']}: {self.last_error}")
                break

    def check(self):
        if self.failures >= FAILED_SWEEPS_BEFORE_PAUSE:
            request_pause(f"Drive copies failed in {self.failures} consecutive sweeps")
        self.check_output()

    def check_output(self):
        used = output_gib(self.mirror.base)
        if used >= OUTPUT_LIMIT_GIB:
            request_pause(f"{used:.1f} GiB saved under /kaggle/working")
        started = self.sweep_started
        if started is not None and time.time() - started > SLOW_SWEEP_SECONDS and not self._slow_logged:
            self._slow_logged = True
            log(f"TRANSFER_SLOW: a Drive sweep has run {time.time() - started:.0f} s; work continues, "
                f"{used:.1f} GiB saved, pause at {OUTPUT_LIMIT_GIB} GiB")

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sweep()
            self.check()

    def _watch(self):
        while not self._stop.wait(self.interval):
            self.check_output()

    def start(self):
        self._thread.start()
        self._watcher.start()

    def finish(self, deadline):
        """Stop the background sweeps and make one last sweep, all before
        ``deadline`` (time.time()). Any copy still running then is killed;
        its local file and every other unverified file stay in place."""

        self.mirror.rclone.deadline = deadline
        self._stop.set()
        self._thread.join(timeout=max(0.0, deadline - time.time()) + 5)
        if self._thread.is_alive():
            log("TRANSFER_CUT: the background sweep did not stop by the deadline; no final sweep")
            return
        if deadline - time.time() < 5:
            log("TRANSFER_CUT: no time left for a final sweep")
            return
        self.sweep(include_metadata=True)


def storage_report(jobs, mirror, root=None):
    """Write session-end.json and log how much disk the download needs.

    Unverified files are every run file with no Drive receipt. They are
    never deleted, so they are in Kaggle's saved output; the driver checks
    this report's figure against free disk before downloading."""

    root = OUTPUT if root is None else root
    unverified = []
    for job in jobs:
        model_run = root / job["run_id"] / "model-run"
        if not model_run.exists():
            continue
        for path in sorted(model_run.rglob("*")):
            if path.is_file() and "transfer-receipts" not in path.parts and (
                mirror is None or mirror.receipt(path) is None
            ):
                unverified.append(path)
    saved = output_gib(root)
    archives = [path for path in unverified if path.suffix == ".npz"]
    report = {
        "saved_output_gib": round(saved, 3),
        "unverified_files": len(unverified),
        "unverified_gib": round(sum(path.stat().st_size for path in unverified) / 2**30, 3),
        "unverified_feature_archives": len(archives),
        "unverified_feature_archive_gib": round(sum(path.stat().st_size for path in archives) / 2**30, 3),
        "download_needs_free_gib": round(saved + DOWNLOAD_MARGIN_GIB, 1),
        "seconds_since_start": round(time.time() - STARTED, 1),
    }
    (root / "session-end.json").write_text(json.dumps(report, indent=2))
    log(
        f"RECOVERY_DISK: saved output {report['saved_output_gib']:.2f} GiB; "
        f"{report['unverified_feature_archives']} feature archives not verified on Drive "
        f"({report['unverified_feature_archive_gib']:.2f} GiB) stay in it; "
        f"download needs {report['download_needs_free_gib']} GiB free"
    )
    return report


def close_session(mirror, jobs, config_path, end_at):
    """The closing steps, all finished by ``end_at`` (time.time()): the
    last Drive sweep stops FINAL_STEPS_SECONDS before it, then the storage
    report, the credential scan, and the session log's copy to Drive."""

    if mirror is not None:
        mirror.finish(end_at - FINAL_STEPS_SECONDS)
        log(f"TRANSFER_DONE: {mirror.uploaded} files verified on Drive this session; "
            f"{'last error: ' + mirror.last_error if mirror.failures else 'no outstanding errors'}")
    report = storage_report(jobs, mirror.mirror if mirror is not None else None)
    if config_path is not None:
        from dls_project.run.transfer import scan_for_secrets, secret_strings

        leaks = scan_for_secrets(OUTPUT, secret_strings(config_path))
        for path in leaks:
            path.unlink()
        log(f"CREDENTIAL_SCAN: {len(leaks)} saved files contained a secret and were removed")
    log(f"SESSION_DONE after {time.time() - STARTED:.0f} s of a {SESSION_BUDGET_SECONDS} s budget")
    if mirror is not None:
        mirror.mirror.rclone.deadline = end_at - 5
        try:
            mirror.mirror.rclone.copy_file(LOG, f"{DRIVE_REMOTE}/sessions/{SESSION_LABEL}/session-log.txt")
        except Exception:
            pass
    return report


MIRROR = None
# While this file exists, generation starts no new problem and the state pass
# no new shard; work in progress finishes, so every saved shard is whole.
PAUSE = OUTPUT / "PAUSE-NEW-WORK"


def request_pause(reason):
    if not PAUSE.exists():
        PAUSE.write_text(reason + "\n")
        log(f"TRANSFER_PAUSED: {reason}; work in progress finishes, nothing new starts, "
            "completed shards stay in /kaggle/working for the next session")


def paused():
    return PAUSE.exists()


def output_full():
    """Whether saved output is too close to Kaggle's limit to start more work."""

    used = output_gib()
    if used >= OUTPUT_LIMIT_GIB:
        request_pause(f"{used:.1f} GiB saved under /kaggle/working")
        return True
    return False


def first_chunk_problem(records, expected_solutions):
    """Return a reason to stop the job, or None if the checks pass.

    Every expected first-chunk solution must be present with a finite
    log-probability comparison within the limit; a missing record or a
    missing comparison fails the check.
    """

    if len(records) != expected_solutions:
        return f"expected {expected_solutions} first-chunk solutions with states, found {len(records)}"
    for record in records:
        comparison = record.get("state_logprob_comparison")
        if not comparison or "mean_absolute_error" not in comparison:
            return f"{record.get('solution_id')}: no log-probability comparison"
        error = comparison["mean_absolute_error"]
        if not isinstance(error, (int, float)) or error != error or error in (float("inf"), float("-inf")):
            return f"{record['solution_id']}: log-probability difference is not a finite number"
        if error > FIRST_CHUNK_MEAN_LOGPROB_LIMIT:
            return (
                f"{record['solution_id']}: mean log-probability difference "
                f"{error:.4f} exceeds {FIRST_CHUNK_MEAN_LOGPROB_LIMIT}"
            )
    return None


def gpu_env(devices):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=devices, VLLM_USE_FLASHINFER_SAMPLER="0")


def prepare_job(job):
    """Preflight one job and build the commands it runs. Returns None if the
    preflight fails."""

    run_id = job["run_id"]
    work = OUTPUT / run_id
    run_dir = work / "model-run"
    preflight = work / "preflight"
    run_dir.mkdir(parents=True, exist_ok=True)

    run(*project_command("stage1-preflight", "--config", job["config"], "--output-dir", str(preflight)))
    report = json.loads((preflight / "preflight.json").read_text())
    manifest = json.loads((preflight / "run-manifest.json").read_text())
    if report["status"] != "passed" or report["warnings"] or manifest["run_id"] != run_id:
        log(f"PREFLIGHT_FAILED {run_id}: {report['status']} {report['warnings']} {report['errors']}")
        return None
    log(f"{run_id}: preflight passed on {report['gpu']['device_name']} x{report['gpu']['device_count']}")

    gated = ["--config", job["config"], "--preflight-dir", str(preflight)]
    skip_file = work / "skip-shards.json"
    skip_file.write_text(json.dumps(job.get("skip_shards", [])))

    def generate(group, devices, extra=()):
        per_solution = job.get("state_pass_seconds_per_solution", STATE_PASS_SECONDS_PER_SOLUTION)
        budget = remaining_seconds() - RESERVE_SECONDS - per_solution * job["solutions"] / 2
        abort_after = (remaining_seconds() - FINAL_SWEEP_SECONDS - FINAL_STEPS_SECONDS
                       - GENERATION_ABORT_MARGIN_SECONDS)
        return start_process(
            project_command(
                "stage2-vllm-generate", *gated,
                "--output-dir", str(run_dir),
                "--time-budget-seconds", str(max(budget, 60)),
                "--abort-after-seconds", str(max(abort_after, 60)),
                "--skip-shards", str(skip_file),
                "--group", group,
                "--status-output", str(work / f"generation-status-{group.replace('/', '-of-')}.json"),
                "--pause-file", str(PAUSE),
                *extra,
            ),
            gpu_env(devices),
        )

    def read_states(group, devices, only=None):
        extra = ["--only-shards", ",".join(only)] if only else []
        return start_process(
            project_command(
                "stage2-state-pass", *gated,
                "--run-dir", str(run_dir),
                "--group", group,
                "--time-budget-seconds", str(max(remaining_seconds() - RESERVE_SECONDS, 60)),
                "--status-output", str(work / f"state-pass-status-{group.replace('/', '-of-')}.json"),
                "--pause-file", str(PAUSE),
                *extra,
            ),
            gpu_env(devices),
        )

    def stop_all(processes):
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()

    def check_first_chunk():
        """Read the first chunk's states on GPU 0, check them, and record the
        verdict in first-chunk-check.json. Returns "passed", "disagreement"
        (something cannot be trusted, so everything stops), or
        "state_pass_failed" (the state pass itself crashed, which says nothing
        about the generated text, so generation continues). A check passed in
        an earlier session counts only if that session's marker says so."""

        if job.get("first_chunk_passed"):
            log(f"{run_id}: first chunk passed its check in an earlier session")
            return "passed"
        names = run_dir / "generation-progress" / "first-chunk-shards.json"
        if not names.exists():
            log(f"FIRST_CHUNK_FAILED {run_id}: the first chunk's shard list is missing")
            return "disagreement"
        info = json.loads(names.read_text())
        verdict = {"passed": False, "shards": info["shards"], "expected_solutions": info["solutions"]}
        if paused():
            # No verdict is recorded, so the next session checks this chunk.
            log(f"FIRST_CHUNK_DEFERRED {run_id}: work is paused; the next session checks the first chunk")
            return "paused"
        reader = read_states("0/1", "0", only=info["shards"])
        code = reader.wait()
        if paused() and not all((run_dir / "capture" / f"{name}.jsonl").exists() for name in info["shards"]):
            log(f"FIRST_CHUNK_DEFERRED {run_id}: work paused during the check; the next session checks it")
            return "paused"
        if code != 0:
            verdict["kind"] = "state_pass_failed"
            verdict["reason"] = "the state pass on the first chunk failed"
        else:
            records = []
            missing = []
            for name in info["shards"]:
                path = run_dir / "capture" / f"{name}.jsonl"
                if not path.exists():
                    missing.append(name)
                    continue
                records.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
            reason = f"no states for {missing}" if missing else first_chunk_problem(records, info["solutions"])
            if reason is None:
                # Feature shapes, values, and token positions for every
                # first-chunk solution, then the state pass's memory headroom.
                feature_report = work / "first-chunk-features.json"
                subprocess.run(
                    project_command(
                        "stage3-check-features", "--config", job["config"], "--run-dir", str(run_dir),
                        "--shards", ",".join(info["shards"]), "--output", str(feature_report),
                    ),
                    env=gpu_env(""),
                )
                if not feature_report.exists():
                    reason = "the feature check did not run"
                else:
                    reason = json.loads(feature_report.read_text())["reason"]
            if reason is None:
                peak = max((r.get("state_pass_peak_gpu_memory_bytes") or 0 for r in records), default=0)
                if peak / 2**30 > FIRST_CHUNK_STATE_PEAK_LIMIT_GIB:
                    reason = (
                        f"state-pass peak {peak / 2**30:.2f} GiB exceeds "
                        f"{FIRST_CHUNK_STATE_PEAK_LIMIT_GIB} GiB"
                    )
            if reason is not None:
                verdict["kind"] = "disagreement"
                verdict["reason"] = reason
            else:
                verdict.update(
                    passed=True,
                    worst_mean_logprob_difference=max(
                        r["state_logprob_comparison"]["mean_absolute_error"] for r in records
                    ),
                    state_pass_peak_gpu_memory_bytes=max(
                        (r.get("state_pass_peak_gpu_memory_bytes") or 0 for r in records), default=0
                    ),
                )
        from dls_project.io import write_json_atomic

        write_json_atomic(run_dir / "first-chunk-check.json", verdict)
        if not verdict["passed"]:
            log(f"FIRST_CHUNK_FAILED {run_id}: {verdict['reason']}")
            return verdict["kind"]
        speed = ""
        progress = run_dir / "generation-progress" / "first-chunk.json"
        if progress.exists():
            first = json.loads(progress.read_text())
            speed = f"{first['generated_tokens']} tokens at {first['tokens_per_second']:.1f} tokens/s; "
        log(
            f"FIRST_CHUNK_PASSED {run_id}: {info['solutions']} solutions, {speed}"
            f"worst mean log-probability difference {verdict['worst_mean_logprob_difference']:.4f}; "
            f"state-pass peak {verdict['state_pass_peak_gpu_memory_bytes'] / 2**30:.2f} GiB; {memory_note()}"
        )
        return "passed"

    return SimpleNamespace(
        job=job, run_id=run_id, work=work, run_dir=run_dir, preflight=preflight, skip_file=skip_file,
        generate=generate, read_states=read_states, stop_all=stop_all, check_first_chunk=check_first_chunk,
    )


def run_job(job):
    """Run one job. Returns False if the session should stop."""

    tools = prepare_job(job)
    if tools is None:
        return False
    run_id, work, run_dir = tools.run_id, tools.work, tools.run_dir
    generate, read_states, stop_all = tools.generate, tools.read_states, tools.stop_all
    check_first_chunk = tools.check_first_chunk
    tensor_parallel = int(job.get("tensor_parallel", 1))

    if job.get("generation_only"):
        # A baseline with no verifier features: generation on both GPUs, no
        # state pass, so there is no state check to make first.
        with GpuMemoryMonitor() as monitor:
            codes = [engine.wait() for engine in [generate("0/2", "0"), generate("1/2", "1")]]
        (work / "gpu-memory.json").write_text(json.dumps(monitor.peaks, indent=2))
        summaries = {
            path.stem: json.loads(path.read_text())
            for path in sorted((run_dir / "generation-summaries").glob("*.json"))
        }
        log(
            f"JOB_DONE {run_id}: {len(list((run_dir / 'raw').glob('*.jsonl')))} raw shards, generation only; "
            + "; ".join(f"{name} {item['tokens_per_second'] or 0:.1f} tokens/s" for name, item in summaries.items())
            + f"; GPU peak memory {json.dumps(monitor.peaks)}"
        )
        return generation_exited_cleanly(run_id, codes)

    healthy = True
    # After a disagreement nothing is trusted. After a state-pass crash the
    # generated text is still valid, so generation finishes and the raw
    # shards are carried to a later session; only the state passes are skipped.
    read_remaining_states = True
    with GpuMemoryMonitor() as monitor:
        if tensor_parallel == 1:
            # GPU 1 starts its half at once, so it is not idle during the check.
            other = generate("1/2", "1")
            first_code = generate("0/1", "0", ["--first-chunk-only"]).wait()
            verdict = "disagreement" if first_code != 0 else check_first_chunk()
            if first_code != 0:
                log(f"FIRST_CHUNK_FAILED {run_id}: generation of the first chunk failed")
            if verdict == "disagreement":
                stop_all([other])
                healthy = False
                read_remaining_states = False
            elif verdict == "paused":
                # GPU 1 sees the pause, finishes its problems in progress, and stops.
                other.wait()
                healthy = False
                read_remaining_states = False
            else:
                if verdict == "state_pass_failed":
                    log(f"GENERATION_CONTINUES {run_id}: the state pass failed, so generation finishes "
                        "and states are read in a later session")
                    healthy = False
                    read_remaining_states = False
                engines = [generate("0/2", "0"), other] if not paused() else [other]
                codes = [engine.wait() for engine in engines]
                if not generation_exited_cleanly(run_id, codes):
                    healthy = False
        else:
            first_code = generate("0/1", "0,1", ["--first-chunk-only"]).wait()
            verdict = "disagreement" if first_code != 0 else check_first_chunk()
            if first_code != 0:
                log(f"FIRST_CHUNK_FAILED {run_id}: generation of the first chunk failed")
            if verdict in ("disagreement", "paused"):
                healthy = False
                read_remaining_states = False
            else:
                if verdict == "state_pass_failed":
                    log(f"GENERATION_CONTINUES {run_id}: the state pass failed, so generation finishes "
                        "and states are read in a later session")
                    healthy = False
                    read_remaining_states = False
                code = generate("0/1", "0,1").wait()
                if not generation_exited_cleanly(run_id, [code]):
                    healthy = False

        # Read the remaining states on both GPUs, even after a generation
        # failure, so finished raw shards are kept with their features.
        if read_remaining_states and paused():
            log(f"STATES_DEFERRED {run_id}: work is paused; raw shards without states carry to the next session")
            healthy = False
        elif read_remaining_states and remaining_seconds() - RESERVE_SECONDS < MIN_STATE_PASS_SECONDS:
            log(f"STATES_DEFERRED {run_id}: {remaining_seconds():.0f} s left is too little for the state pass; "
                "raw shards without states carry to the next session")
        elif read_remaining_states:
            readers = [read_states("0/2", "0"), read_states("1/2", "1")]
            reader_codes = [reader.wait() for reader in readers]
            if any(code != 0 for code in reader_codes):
                log(f"STATE_PASS_FAILED {run_id}: exit codes {reader_codes}")
                healthy = False
    (work / "gpu-memory.json").write_text(json.dumps(monitor.peaks, indent=2))

    summaries = {
        path.stem: json.loads(path.read_text())
        for path in sorted((run_dir / "generation-summaries").glob("*.json"))
    }
    tokens = sum(item["generated_tokens"] for item in summaries.values())
    log(
        f"JOB_DONE {run_id}: {len(list((run_dir / 'raw').glob('*.jsonl')))} raw shards, "
        f"{len(list((run_dir / 'capture').glob('*.jsonl')))} with states, {tokens} tokens; "
        + "; ".join(
            f"{name} {item['tokens_per_second'] or 0:.1f} tokens/s" for name, item in summaries.items()
        )
        + f"; GPU peak memory {json.dumps(monitor.peaks)}"
    )
    return healthy


def session_units(jobs):
    """The session's work in order: consecutive jobs marked ``stream`` that
    can share an engine (one GPU each, with a state pass) form one stream;
    every other job runs on its own."""

    units, current = [], []
    for job in jobs:
        streamable = job.get("stream") and int(job.get("tensor_parallel", 1)) == 1 and not job.get("generation_only")
        if streamable:
            current.append(job)
            continue
        if current:
            units.append(current)
            current = []
        units.append(job)
    if current:
        units.append(current)
    return units


def shards_without_states(run_dir):
    """Raw shards with no capture record yet. The state pass writes capture
    records last, so these are the shards it would still read."""

    raw = {path.stem for path in (run_dir / "raw").glob("part-*.jsonl")}
    captured = {path.stem for path in (run_dir / "capture").glob("part-*.jsonl")}
    return sorted(raw - captured)


def captured_shards(run_dir):
    return {path.stem for path in (run_dir / "capture").glob("part-*.jsonl")}


def feature_check_passed(run_dir, name):
    """Whether a shard's saved features passed their check. Until they have,
    the Drive mirror copies the shard's archive but keeps it on this disk. A
    verdict that cannot be read counts as not passed."""

    from dls_project.run.feature_verdicts import features_checked

    return features_checked(run_dir, name)


def record_feature_checks(run_dir, shards, reason, how):
    """Write each shard's verdict atomically: the mirror reads verdicts while
    the checker writes them."""

    from dls_project.run.feature_verdicts import record_verdicts

    record_verdicts(run_dir, shards, reason, how, SESSION_LABEL)


def write_marker(path, value):
    from dls_project.io import write_json_atomic

    write_json_atomic(path, value)


def read_all_states(stream, checked):
    """Read every unread shard of each run in order, on both GPUs, and check
    each run's newly read solutions right after its pass, while their feature
    archives are still on this disk (the mirror keeps an archive until its
    check has passed). ``checked`` maps each run ID to the shards already
    checked and is updated. Stops early when the session pauses or too little
    time is left; unread shards carry to the next session.

    Returns ``(state_pass_ok, check_ok)``: whether every state pass ran, and
    whether every check passed."""

    state_pass_ok, check_ok = True, True
    for tools in stream:
        if not shards_without_states(tools.run_dir):
            continue
        if paused():
            log(f"STATES_DEFERRED {tools.run_id}: work is paused; raw shards without states carry to the next session")
            break
        if remaining_seconds() - RESERVE_SECONDS < MIN_STATE_PASS_SECONDS:
            log(f"STATES_DEFERRED {tools.run_id}: {remaining_seconds():.0f} s left is too little for the state "
                "pass; raw shards without states carry to the next session")
            break
        readers = [tools.read_states("0/2", "0"), tools.read_states("1/2", "1")]
        codes = [reader.wait() for reader in readers]
        new = sorted(captured_shards(tools.run_dir) - checked[tools.run_id])
        checked[tools.run_id].update(new)
        reason = check_streamed_states(tools, new)
        record_streamed_check(tools, new, reason)
        if reason is not None:
            log(f"STATE_CHECK_FAILED {tools.run_id}: {reason}")
            check_ok = False
            break
        if any(code != 0 for code in codes):
            if HARD_STOPPED.is_set():
                log(f"STATES_DEFERRED {tools.run_id}: the deadline stop ended the state pass; "
                    "unread shards carry to the next session")
                break
            log(f"STATE_PASS_FAILED {tools.run_id}: exit codes {codes}")
            state_pass_ok = False
            break
    return state_pass_ok, check_ok


def read_marker(run_dir):
    marker = run_dir / "first-chunk-check.json"
    if not marker.exists():
        return None
    try:
        return json.loads(marker.read_text())
    except ValueError:
        # Markers are written atomically, so an unreadable one is a fault:
        # treat it as a failure rather than as a pass.
        return {"passed": False, "reason": "first-chunk-check.json cannot be read"}


def first_chunk_marker_passed(run_dir):
    marker = read_marker(run_dir)
    return marker is not None and bool(marker.get("passed"))


def first_chunk_marker_failed(run_dir):
    marker = read_marker(run_dir)
    return marker is not None and not marker.get("passed")


def record_streamed_check(tools, shards, reason):
    """Record a streamed run's verdict where the driver looks for the
    first-chunk verdict. The first verdict is kept: a pass is never written
    over an earlier verdict, so a later session does not check a first chunk
    whose shards may already be finished and left out of the bundle, and a
    recorded failure is never replaced by a later pass. A failure is written
    over an earlier pass; the driver then refuses to continue the run until
    the failure is understood."""

    if not shards:
        return
    marker = tools.run_dir / "first-chunk-check.json"
    if reason is None:
        if marker.exists():
            return
        verdict = {"passed": True, "kind": "streamed", "shards": shards,
                   "note": "checked after the state pass, on every solution read, because the run was streamed"}
    else:
        if first_chunk_marker_failed(tools.run_dir):
            return
        verdict = {"passed": False, "kind": "disagreement", "shards": shards, "reason": reason}
    write_marker(marker, verdict)


def check_streamed_states(tools, shards):
    """The first-chunk criteria applied to solutions whose states were just
    read: a finite log-probability difference within the limit for every
    solution, the state pass's memory headroom, and the saved features'
    shapes, values, and token positions. In a stream only the first run's
    first chunk is checked before generation, so every run is checked here.
    Each shard's verdict is recorded in ``feature-checks/``; the mirror deletes
    an archive only after its shard passed. Returns a reason to stop, or None."""

    if not shards:
        return None
    records = []
    for name in shards:
        path = tools.run_dir / "capture" / f"{name}.jsonl"
        records.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    reason = first_chunk_problem(records, len(records))
    if reason is None:
        peak = max((r.get("state_pass_peak_gpu_memory_bytes") or 0 for r in records), default=0)
        if peak / 2**30 > FIRST_CHUNK_STATE_PEAK_LIMIT_GIB:
            reason = f"state-pass peak {peak / 2**30:.2f} GiB exceeds {FIRST_CHUNK_STATE_PEAK_LIMIT_GIB} GiB"
    missing = [name for name in shards
               if not (tools.run_dir / "features" / f"{name}.npz").exists()
               and not feature_check_passed(tools.run_dir, name)]
    if reason is None and missing:
        # The mirror keeps every archive until its check passes, so an archive
        # missing here was never written or was removed by something else.
        reason = f"feature archives missing before their check: {', '.join(missing[:5])}"
    local = [name for name in shards if (tools.run_dir / "features" / f"{name}.npz").exists()]
    if reason is None and local:
        report = tools.work / "streamed-features.json"
        report.unlink(missing_ok=True)
        subprocess.run(
            project_command(
                "stage3-check-features", "--config", tools.job["config"], "--run-dir", str(tools.run_dir),
                "--shards", ",".join(local), "--output", str(report),
            ),
            env=gpu_env(""),
        )
        reason = json.loads(report.read_text())["reason"] if report.exists() else "the feature check did not run"
    record_feature_checks(tools.run_dir, local, reason, "streamed state check")
    if reason is None:
        log(f"STATES_CHECKED {tools.run_id}: {len(records)} solutions in {len(shards)} shards; worst mean "
            f"log-probability difference "
            f"{max(r['state_logprob_comparison']['mean_absolute_error'] for r in records):.4f}; "
            f"features checked in {len(local)} shards")
    return reason


def report_missing_states(stream, final):
    """Name every saved response still without features. In the final session
    there is no later session to read them, so that is a failure."""

    complete = True
    for tools in stream:
        unread = shards_without_states(tools.run_dir)
        unchecked = sorted(name for name in captured_shards(tools.run_dir)
                           if (tools.run_dir / "features" / f"{name}.npz").exists()
                           and not feature_check_passed(tools.run_dir, name))
        if unread:
            kind = "FINAL_SESSION_INCOMPLETE" if final else "STATES_CARRIED"
            log(f"{kind} {tools.run_id}: {len(unread)} saved raw shards have no features yet: "
                + ", ".join(unread[:10]) + (" ..." if len(unread) > 10 else ""))
            complete = complete and not final
        if unchecked:
            log(f"FEATURES_UNCHECKED {tools.run_id}: {len(unchecked)} archives were not checked and stay on "
                "this disk: " + ", ".join(unchecked[:10]))
            complete = complete and not final
    return complete


def run_stream(jobs):
    """Run consecutive blocks as one stream: each GPU runs one engine through
    its share of every block in order, so a block's last long responses run
    beside the next block's first ones instead of alone, and the engine starts
    once per session instead of once per block. Each block keeps its own run
    ID, seeds, folders, receipts, and skip list.

    States carried from an earlier session are read and checked first; if
    that check fails, nothing is generated. The first block that still needs
    generating has its first chunk checked before the stream starts, unless an
    earlier session passed it. Every solution read in the session is checked
    after its block's state pass, and archives stay on this disk until their
    shard passes. Returns False if the session should stop."""

    stream = []
    for job in jobs:
        tools = prepare_job(job)
        if tools is None:
            return False
        stream.append(tools)
    labels = ", ".join(tools.run_id for tools in stream)
    failed = [tools.run_id for tools in stream if first_chunk_marker_failed(tools.run_dir)]
    if failed:
        log(f"STREAM_STOPPED: {', '.join(failed)} has a recorded failed check; nothing runs until it is understood")
        return False
    from dls_project.run.feature_verdicts import mark_streamed

    for tools in stream:
        # Before any shard is written, so every streamed shard needs a
        # passing feature verdict before it counts as complete.
        mark_streamed(tools.run_dir, SESSION_LABEL)
    log(f"STREAM_STARTED: {labels}")
    final = any(tools.job.get("final_session") for tools in stream)
    healthy = True
    checked = {tools.run_id: captured_shards(tools.run_dir) for tools in stream}

    with GpuMemoryMonitor() as monitor:
        # 1. States carried from earlier sessions, so they never pile up. A
        # failed check stops the stream before any generation.
        state_pass_ok, check_ok = read_all_states(stream, checked)
        if not check_ok:
            log("STREAM_STOPPED: carried states failed their check; nothing is generated")
            healthy = False
        read_remaining_states = state_pass_ok
        if not state_pass_ok:
            healthy = False
            log("GENERATION_CONTINUES stream: the state pass on carried shards failed, so generation runs "
                "and states are read in a later session")

        # 2. Generation. A shard is done if its raw file is here or an
        # earlier session finished it (the skip list).
        def done_shards(tools):
            return {path.stem for path in (tools.run_dir / "raw").glob("part-*.jsonl")} | set(
                tools.job.get("skip_shards", []))

        generating = [tools for tools in stream if len(done_shards(tools)) < tools.job["problems"]]
        if check_ok and generating and not paused() and not HARD_STOPPED.is_set():
            per_solution = stream[0].job.get("state_pass_seconds_per_solution", STATE_PASS_SECONDS_PER_SOLUTION)

            def stream_engine(group, devices):
                spec = OUTPUT / "stream" / f"stream-{SESSION_LABEL}-{group.replace('/', '-of-')}.json"
                spec.parent.mkdir(parents=True, exist_ok=True)
                spec.write_text(json.dumps([
                    {"config": tools.job["config"], "preflight_dir": str(tools.preflight),
                     "output_dir": str(tools.run_dir), "skip_shards": str(tools.skip_file)}
                    for tools in generating
                ]))
                if final:
                    budget, abort_after = final_session_timing(stream, per_solution)
                else:
                    # Unread states carry to the next session, so generation
                    # runs until just before the deadline stop.
                    budget = remaining_seconds() - RESERVE_SECONDS
                    abort_after = (remaining_seconds() - FINAL_SWEEP_SECONDS - FINAL_STEPS_SECONDS
                                   - GENERATION_ABORT_MARGIN_SECONDS)
                return start_process(
                    project_command(
                        "stage3-vllm-stream", "--spec", str(spec),
                        "--time-budget-seconds", str(max(budget, 60)),
                        "--abort-after-seconds", str(max(abort_after, 60)),
                        "--group", group,
                        "--status-output", str(OUTPUT / "stream" / f"status-{SESSION_LABEL}-{group.replace('/', '-of-')}.json"),
                        "--pause-file", str(PAUSE),
                    ),
                    gpu_env(devices),
                )

            other = stream_engine("1/2", "1")
            first = generating[0]
            if first.job.get("first_chunk_passed"):
                log(f"{first.run_id}: first chunk passed its check in an earlier session")
                verdict = "passed"
            elif first_chunk_marker_passed(first.run_dir):
                # The bundle carries no markers, so this one was written by
                # this session's check of the run's carried shards.
                log(f"{first.run_id}: its carried shards passed their check earlier in this session, "
                    "so no separate first-chunk check is needed")
                verdict = "passed"
            else:
                code = first.generate("0/1", "0", ["--first-chunk-only"]).wait()
                verdict = "disagreement" if code != 0 else first.check_first_chunk()
                if code != 0:
                    log(f"FIRST_CHUNK_FAILED {first.run_id}: generation of the first chunk failed")
                if verdict == "passed":
                    names = json.loads((first.run_dir / "generation-progress" / "first-chunk-shards.json")
                                       .read_text())["shards"]
                    record_feature_checks(first.run_dir, names, None, "first-chunk check")
                    checked[first.run_id].update(names)
            if verdict == "disagreement":
                first.stop_all([other])
                healthy = False
                read_remaining_states = False
            elif verdict == "paused":
                other.wait()
                healthy = False
                read_remaining_states = False
            else:
                if verdict == "state_pass_failed":
                    log(f"GENERATION_CONTINUES {first.run_id}: the state pass failed, so generation finishes "
                        "and states are read in a later session")
                    healthy = False
                    read_remaining_states = False
                engines = [stream_engine("0/2", "0"), other] if not paused() else [other]
                codes = [engine.wait() for engine in engines]
                if not generation_exited_cleanly("stream", codes):
                    healthy = False

        # 3. States for what this session generated.
        if check_ok and read_remaining_states:
            state_pass_ok, check_ok = read_all_states(stream, checked)
            healthy = healthy and state_pass_ok and check_ok

        # 4. Any archive read but not yet checked (a pass cut short) is checked
        # now, on the CPU, so the mirror can release it.
        if check_ok:
            for tools in stream:
                unchecked = sorted(name for name in captured_shards(tools.run_dir) - checked[tools.run_id]
                                   if (tools.run_dir / "features" / f"{name}.npz").exists())
                if unchecked:
                    checked[tools.run_id].update(unchecked)
                    reason = check_streamed_states(tools, unchecked)
                    record_streamed_check(tools, unchecked, reason)
                    if reason is not None:
                        log(f"STATE_CHECK_FAILED {tools.run_id}: {reason}")
                        healthy = False
                        break
    (OUTPUT / "stream" / f"gpu-memory-{SESSION_LABEL}.json").parent.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "stream" / f"gpu-memory-{SESSION_LABEL}.json").write_text(json.dumps(monitor.peaks, indent=2))

    for tools in stream:
        summaries = {
            path.stem: json.loads(path.read_text())
            for path in sorted((tools.run_dir / "generation-summaries").glob("*.json"))
        }
        tokens = sum(item.get("generated_tokens") or 0 for item in summaries.values())
        log(
            f"JOB_DONE {tools.run_id}: {len(list((tools.run_dir / 'raw').glob('*.jsonl')))} of "
            f"{tools.job['problems']} raw shards here, {len(captured_shards(tools.run_dir))} with "
            f"states, {tokens} tokens; "
            + "; ".join(f"{name} {item.get('tokens_per_second') or 0:.1f} tokens/s" for name, item in summaries.items())
        )
    if not report_missing_states(stream, final):
        healthy = False
    rates = []
    for gpu, group in (("GPU 0", "0-of-2"), ("GPU 1", "1-of-2")):
        path = OUTPUT / "stream" / f"status-{SESSION_LABEL}-{group}.json"
        if path.exists():
            item = json.loads(path.read_text())
            rates.append(f"{gpu} {item.get('generated_tokens', 0)} tokens, "
                         f"{(item.get('tokens_per_second') or 0):.1f} tokens/s over "
                         f"{(item.get('engine_seconds') or 0):.0f} engine s of {(item.get('wall_seconds') or 0):.0f} s")
    log(f"STREAM_DONE: {labels}; " + "; ".join(rates) + f"; GPU peak memory {json.dumps(monitor.peaks)}")
    return healthy


def final_session_timing(stream, per_solution):
    """Generation's budget and hard stop in the study's last session, which
    must read the states of everything it generates. The state passes get
    the allowance for every unread solution, plus model loading and the
    minimum pass time for every run that may still need reading, plus the
    closing CPU checks; generation stops at that point. No new problem starts
    in the drain window before it, so solutions in flight can finish."""

    unread_solutions = 0.0
    runs = 0
    for tools in stream:
        done = captured_shards(tools.run_dir) | set(tools.job.get("skip_shards", []))
        left = tools.job["problems"] - len(done)
        if left > 0:
            unread_solutions += tools.job["solutions"] / max(tools.job["problems"], 1) * left
            runs += 1
    states = per_solution * unread_solutions / 2 + runs * (STATE_PASS_LOAD_SECONDS + MIN_STATE_PASS_SECONDS)
    abort_after = remaining_seconds() - RESERVE_SECONDS - states - CLOSING_CHECK_SECONDS
    budget = abort_after - FINAL_DRAIN_SECONDS
    return budget, abort_after


def transfer_gate(rclone_binary, config_path, remote_root, label):
    """Run the storage gate against one remote; returns its report."""

    from dls_project.run.transfer import Rclone, secret_strings
    from dls_project.run.transfer_gate import run_transfer_gate

    secrets = secret_strings(config_path) if config_path else []
    rclone = Rclone(rclone_binary, str(config_path) if config_path else None)
    report = run_transfer_gate(
        rclone, remote_root, Path("/kaggle/temp/transfer-gate") / label, secrets,
        saved_roots=[OUTPUT],
    )
    report["secret_strings_checked"] = len(secrets)
    return report


def end_of_session_check(rclone_binary, config_path, remote_root, label, window_seconds=60,
                         warmup_seconds=8, work_root=Path("/kaggle/temp/end-of-session")):
    """Drive slows to a crawl in the last minutes of a session.

    A synthetic four-shard run has its first shard verified normally; then
    every copy is limited to 32 KiB/s, so a 35 MiB feature archive would
    take about 18 minutes. The session's own closing code (DriveMirror.finish
    with a deadline, then storage_report) must return by the deadline, kill
    the slow copy, keep every unverified archive, and report the disk the
    download needs. A later, normal sweep then verifies the kept shards as
    they are, as the next session or sync_local_features.py would."""

    from dls_project.run.transfer import Mirror, Rclone, file_hashes, mirror_run
    from dls_project.run.transfer_gate import build_synthetic_run

    work = work_root / label
    if work.exists():
        import shutil

        shutil.rmtree(work)
    base = work / "outputs"
    run_id = "end-synthetic-v1"
    model_run = base / run_id / "model-run"
    build_synthetic_run(model_run, shards=4)
    hashes = {path.name: file_hashes(path) for path in (model_run / "features").glob("*.npz")}
    report = {"remote_root": remote_root, "window_seconds": window_seconds}
    config = str(config_path) if config_path else None
    fast = Mirror(Rclone(rclone_binary, config), base, remote_root)
    for path in [model_run / "raw/part-0000.jsonl", model_run / "features/part-0000.jsonl",
                 model_run / "capture/part-0000.jsonl"]:
        fast.upload(path)
    fast.upload(model_run / "features/part-0000.npz", delete_after=True)

    wrapper = work / "slow-rclone"
    wrapper.write_text(f'#!/bin/sh\nexec "{rclone_binary}" --bwlimit 32k "$@"\n')
    wrapper.chmod(0o755)
    slow = Mirror(Rclone(str(wrapper), config, retries=1), base, remote_root, retry_seconds=1)
    drive = DriveMirror(slow, [{"run_id": run_id, "first_chunk_passed": True}], interval=2)
    drive.start()
    time.sleep(warmup_seconds)  # the first background sweep is now inside a slow copy
    deadline = time.time() + window_seconds
    drive.finish(deadline)
    returned = time.time()
    storage = storage_report([{"run_id": run_id}], slow, root=base)
    time.sleep(2)
    stray = subprocess.run(["pgrep", "-f", str(wrapper)], capture_output=True, text=True).stdout.split()
    stray += subprocess.run(["pgrep", "-f", "bwlimit 32k"], capture_output=True, text=True).stdout.split()
    kept = sorted(path.name for path in (model_run / "features").glob("*.npz"))
    receipts = sorted(path.name for path in (model_run / "transfer-receipts" / "features").glob("*.npz.json"))
    intact = all(file_hashes(model_run / "features" / name) == hashes[name] for name in kept)
    report["closing"] = {
        "passed": returned <= deadline + 6 and kept == ["part-0001.npz", "part-0002.npz", "part-0003.npz"]
        and receipts == ["part-0000.npz.json"] and intact and not stray
        and storage["unverified_feature_archives"] == 3,
        "seconds_past_deadline": round(returned - deadline, 1),
        "archives_kept": kept, "archive_receipts": receipts, "kept_archives_intact": intact,
        "stray_rclone_processes": len(set(stray)), "storage_report": storage,
    }

    counts = mirror_run(fast, model_run, delete_features=True, include_metadata=True, workers=UPLOAD_WORKERS)
    tree = fast.rclone.list_tree(remote_root)
    names = [item["Path"] for item in tree]
    archives_on_remote = sorted(name for name in names if name.endswith(".npz"))
    report["resume"] = {
        "passed": not list((model_run / "features").glob("*.npz"))
        and archives_on_remote == [f"{run_id}/model-run/features/part-{i:04d}.npz" for i in range(4)]
        and len(names) == len(set(names)),
        "uploaded": counts["uploaded"], "remote_archives": len(archives_on_remote),
        "duplicates": len(names) - len(set(names)),
    }
    report["resume"]["duplicate_dirs"] = fast.rclone.duplicate_dirs(remote_root)
    report["resume"]["passed"] = report["resume"]["passed"] and not report["resume"]["duplicate_dirs"]
    report["remote_test_folder_removed"] = fast.rclone.purge(remote_root)
    report["passed"] = report["closing"]["passed"] and report["resume"]["passed"]
    return report


def deadline_stop_check():
    """The deadline stop ends GPU work: one process that exits on SIGTERM,
    one that ignores it, and nothing may start afterwards."""

    global DEADLINE_STOP_GRACE_SECONDS
    saved_grace = DEADLINE_STOP_GRACE_SECONDS
    DEADLINE_STOP_GRACE_SECONDS = 3
    try:
        polite = start_process([sys.executable, "-c", "import time; time.sleep(3600)"], dict(os.environ))
        stubborn = start_process(
            [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(3600)"],
            dict(os.environ),
        )
        time.sleep(1)
        started = time.time()
        deadline_stop()
        seconds = time.time() - started
        after = start_process([sys.executable, "-c", "print('should not run')"], dict(os.environ))
        report = {
            "passed": polite.poll() is not None and stubborn.poll() is not None
            and isinstance(after, NotStarted) and PAUSE.exists() and seconds < 3 * 2 + 5,
            "seconds": round(seconds, 1), "exit_codes": [polite.returncode, stubborn.returncode],
        }
    finally:
        DEADLINE_STOP_GRACE_SECONDS = saved_grace
        HARD_STOPPED.clear()
        CHILDREN.clear()
        if PAUSE.exists():
            PAUSE.unlink()
    return report


def carryover_check():
    """Each job as the session will see it after restore_carryover(): every
    problem is complete before the session (in skip_shards) or restored here
    needing states only, or still to generate. Restored shards must match the
    archive, the frozen manifest, and their Drive receipts; generation's own
    rule (shards_to_generate) says what it would write, and the state pass's
    own rules (_state_pass_complete, _balanced_share) say what it would read."""

    from dls_project.io import read_jsonl
    from dls_project.run.preflight import frozen_inputs_for, prepare_smoke_manifest
    from dls_project.run.records import RawGenerationRecord
    from dls_project.run.transfer import RECEIPTS, file_hashes
    from dls_project.run.vllm_run import _balanced_share, _state_pass_complete, shards_to_generate

    archived = set()
    if CARRYOVER_SHA256:
        for path in sorted(INPUT.rglob("carryover-*.carry")):
            if hashlib.sha256(path.read_bytes()).hexdigest() == CARRYOVER_SHA256:
                with zipfile.ZipFile(path) as archive:
                    archived = set(archive.namelist())
    report = {"carryover_sha256": CARRYOVER_SHA256, "archive_entries": len(archived), "jobs": {}}
    for job in JOBS:
        run_id = job["run_id"]
        run_dir = OUTPUT / run_id / "model-run"
        config = Path(job["config"])
        inputs = frozen_inputs_for(config)
        manifest = prepare_smoke_manifest(config, inputs[0], inputs[1])
        problems = manifest["problems"]
        per_problem = {}
        for row in manifest["solutions"]:
            per_problem.setdefault(row["problem_id"], []).append(row["solution_id"])
        skip = set(job.get("skip_shards", []))
        restored = sorted((run_dir / "raw").glob("part-*.jsonl"))
        expected = sorted(name.rsplit("/", 1)[1] for name in archived
                          if name.startswith(f"{run_id}/model-run/raw/"))
        found = []
        if [path.name for path in restored] != expected:
            found.append(f"restored raw shards {len(restored)} differ from the archive's {len(expected)}")
        loaded = {}
        receipts = 0
        for path in restored:
            name = path.stem
            if name in skip:
                found.append(f"{name} is both complete and restored")
            index = int(name.split("-")[1])
            try:
                records = [RawGenerationRecord.from_dict(row) for row in read_jsonl(path)]
            except Exception as error:
                found.append(f"{name} does not parse: {type(error).__name__}")
                continue
            loaded[path] = records
            problem_id = problems[index]["problem_id"] if index < len(problems) else None
            if [r.solution_id for r in records] != per_problem.get(problem_id) or any(
                r.problem_id != problem_id for r in records
            ):
                found.append(f"{name} does not hold problem {problem_id}'s planned solutions")
            if any(r.run_id != run_id for r in records):
                found.append(f"{name} belongs to another run")
            receipt = run_dir / RECEIPTS / "raw" / f"{path.name}.json"
            if receipt.exists():
                saved = json.loads(receipt.read_text())
                size, md5, sha = file_hashes(path)
                if saved.get("sha256") != sha or saved.get("md5") != md5:
                    found.append(f"{name} does not match its Drive receipt")
                receipts += 1
        needs_states = [
            path for path, records in loaded.items()
            if not _state_pass_complete(run_dir, path.stem, [r.solution_id for r in records])
        ]
        if len(needs_states) != len(loaded):
            found.append(f"{len(loaded) - len(needs_states)} restored shards already have states")
        shares = [_balanced_share(loaded, (member, 2)) for member in range(2)] if loaded else [[], []]
        read = [path for share in shares for path in share if path in needs_states]
        if len(read) != len(set(read)) or set(read) != set(needs_states):
            found.append("the two state-pass workers would not read each restored shard exactly once")
        pending = shards_to_generate(run_dir, len(problems), skip)
        pending_solutions = sum(len(per_problem.get(problems[int(n.split("-")[1])]["problem_id"], []))
                                for n in pending)
        accounted = len(skip) + len(loaded) + len(pending)
        if accounted != len(problems):
            found.append(f"{accounted} of {len(problems)} problems accounted for")
        if job.get("generation_only") and loaded:
            found.append("a generation-only job should carry nothing")
        report["jobs"][run_id] = {
            "problems": len(problems),
            "complete_before": len(skip),
            "restored_needing_states": len(needs_states),
            "receipts_restored": receipts,
            "to_generate": len(pending),
            "new_responses_to_generate": pending_solutions,
            "unaccounted": len(problems) - accounted,
            "state_pass_would_read": len(read),
            "state_pass_tokens_per_worker": [
                sum(len(r.prompt_token_ids) + len(r.generated_token_ids) for p in share for r in loaded[p])
                for share in shares
            ],
            "first_chunk_passed": bool(job.get("first_chunk_passed")),
            "problems_found": found,
            "passed": not found,
        }
    report["passed"] = all(item["passed"] for item in report["jobs"].values())
    return report


def upload_speed_check(rclone_binary, config_path, remote_root, label):
    from dls_project.run.transfer import Rclone
    from dls_project.run.transfer_gate import run_upload_speed_check

    rclone = Rclone(rclone_binary, str(config_path))
    return run_upload_speed_check(rclone, remote_root, Path("/kaggle/temp/upload-speed") / label,
                                  workers=UPLOAD_WORKERS)


def dry_run(project):
    report = {"memory": memory_note(), "checks": {}}
    try:
        report["carryover"] = carryover_check()
    except Exception as error:
        report["carryover"] = {"passed": False, "error": f"{type(error).__name__}: {str(error)[-1500:]}"}
    carry = report["carryover"]
    log(f"CARRYOVER_CHECK {'PASSED' if carry.get('passed') else 'FAILED'}: " + "; ".join(
        f"{run_id} {item['complete_before']} complete, {item['restored_needing_states']} restored needing states, "
        f"{item['new_responses_to_generate']} new responses to generate"
        for run_id, item in (carry.get("jobs") or {}).items()
    ) + (f" {carry['error']}" if carry.get("error") else ""))
    cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    rclone_binary = setup_rclone() if DRIVE_REMOTE else None
    if rclone_binary:
        cpu_env["RCLONE_BINARY"] = rclone_binary
    run(sys.executable, "-m", "pip", "install", "-q", "pytest")
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(project / "tests")],
        capture_output=True, text=True, env=cpu_env,
    )
    report["checks"]["tests"] = {"exit_code": tests.returncode, "tail": tests.stdout[-3000:] + tests.stderr[-2000:]}
    for job in JOBS:
        output = OUTPUT / "dry-run" / f"{job['run_id']}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        check = subprocess.run(
            project_command("stage2-vllm-dry-run", "--config", job["config"], "--output", str(output)),
            capture_output=True, text=True, env=cpu_env,
        )
        report["checks"][job["config"]] = {
            "exit_code": check.returncode,
            "result": json.loads(output.read_text()) if output.exists() else None,
            "tail": (check.stdout + check.stderr)[-3000:],
        }
        preflight = subprocess.run(
            project_command(
                "stage1-preflight", "--config", job["config"], "--allow-cpu",
                "--output-dir", str(OUTPUT / "dry-run" / f"{job['run_id']}-preflight"),
            ),
            capture_output=True, text=True, env=cpu_env,
        )
        report["checks"][f"{job['config']} preflight without GPU"] = {
            "exit_code": preflight.returncode,
            "tail": (preflight.stdout + preflight.stderr)[-3000:],
        }
    for unit in session_units(JOBS):
        if not isinstance(unit, list):
            continue
        output = OUTPUT / "dry-run" / f"stream-{unit[0]['run_id']}.json"
        configs = [arg for job in unit for arg in ("--stream-config", job["config"])]
        check = subprocess.run(
            project_command("stage3-check-stream", *configs, "--output", str(output)),
            capture_output=True, text=True, env=cpu_env,
        )
        report["checks"][f"stream of {len(unit)} runs from {unit[0]['run_id']}"] = {
            "exit_code": check.returncode,
            "result": json.loads(output.read_text()) if output.exists() else None,
            "tail": (check.stdout + check.stderr)[-3000:],
        }
    passed = all(item["exit_code"] == 0 for item in report["checks"].values()) and bool(carry.get("passed"))
    if DRIVE_REMOTE:
        # The same gate twice: a local rclone remote proves the code path on
        # this machine, and the real Drive remote proves storage itself.
        local_conf = Path("/kaggle/temp/rclone-local/rclone.conf")
        local_conf.parent.mkdir(parents=True, exist_ok=True)
        local_conf.write_text("[gatelocal]\ntype = local\n")
        try:
            local = transfer_gate(rclone_binary, local_conf, "gatelocal:/kaggle/temp/gate-remote", "local")
        except Exception as error:
            local = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        report["transfer_gate_local"] = local
        log(f"TRANSFER_GATE_LOCAL {'PASSED' if local.get('passed') else 'FAILED'}")
        config_path, reason = drive_config()
        if config_path is None:
            drive = {"passed": False, "error": f"Drive config unavailable: {reason}"}
        else:
            try:
                drive = transfer_gate(
                    rclone_binary, config_path, f"{DRIVE_REMOTE}/_transfer-gate/{SESSION_LABEL}", "drive"
                )
            except Exception as error:
                drive = {"passed": False, "error": f"{type(error).__name__}: {str(error)[-1500:]}"}
        report["transfer_gate_drive"] = drive
        log(f"TRANSFER_GATE_DRIVE {'PASSED' if drive.get('passed') else 'FAILED'}: "
            f"{drive.get('error', '')}")
        if config_path is None:
            speed = {"passed": False, "error": f"Drive config unavailable: {reason}"}
        else:
            try:
                speed = upload_speed_check(
                    rclone_binary, config_path, f"{DRIVE_REMOTE}/_upload-speed/{SESSION_LABEL}", "drive"
                )
            except Exception as error:
                speed = {"passed": False, "error": f"{type(error).__name__}: {str(error)[-1500:]}"}
        report["upload_speed_drive"] = speed
        log(f"UPLOAD_SPEED_DRIVE {'PASSED' if speed.get('passed') else 'FAILED'}: one at a time "
            f"{speed.get('serial_mib_per_second')} MiB/s, {UPLOAD_WORKERS} at once "
            f"{speed.get('parallel_mib_per_second')} MiB/s {speed.get('error', '')}")
        # Drive stalling at the end of a session, against both remotes, and
        # the deadline stop for GPU processes.
        closing = {}
        for name, conf, remote in [
            ("local", local_conf, "gatelocal:/kaggle/temp/end-remote"),
            ("drive", config_path, f"{DRIVE_REMOTE}/_end-of-session/{SESSION_LABEL}"),
        ]:
            if conf is None:
                closing[name] = {"passed": False, "error": f"Drive config unavailable: {reason}"}
                continue
            try:
                closing[name] = end_of_session_check(rclone_binary, conf, remote, name)
            except Exception as error:
                closing[name] = {"passed": False, "error": f"{type(error).__name__}: {str(error)[-1500:]}"}
            log(f"END_OF_SESSION_{name.upper()} {'PASSED' if closing[name].get('passed') else 'FAILED'}")
        try:
            closing["deadline_stop"] = deadline_stop_check()
        except Exception as error:
            closing["deadline_stop"] = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        log(f"DEADLINE_STOP_CHECK {'PASSED' if closing['deadline_stop'].get('passed') else 'FAILED'}")
        report["end_of_session"] = closing
        report["end_of_session_passed"] = all(item.get("passed") for item in closing.values())
        report["drive_gate_passed"] = bool(drive.get("passed"))
        # A main-study bundle passes only if both gates pass: without verified
        # Drive storage a GPU session would stop at its probe or fill Kaggle's disk.
        passed = (passed and bool(local.get("passed")) and report["drive_gate_passed"]
                  and report["end_of_session_passed"] and bool(speed.get("passed")))
        if config_path is not None:
            from dls_project.run.transfer import scan_for_secrets, secret_strings

            (OUTPUT / "dry-run-report.json").write_text(json.dumps(report, indent=2))
            leaks = scan_for_secrets(OUTPUT, secret_strings(config_path))
            for path in leaks:
                path.unlink()
            report["credential_scan_removed_files"] = len(leaks)
            if leaks:
                passed = False
    report["passed"] = passed
    (OUTPUT / "dry-run-report.json").write_text(json.dumps(report, indent=2))
    # The session's own closing report, so the driver fetches it alone and
    # sizes the download from it, as after a GPU session.
    report["session_end"] = storage_report(JOBS, None)
    (OUTPUT / "dry-run-report.json").write_text(json.dumps(report, indent=2))
    log("DRY_RUN_PASSED" if passed else "DRY_RUN_FAILED")


def main():
    bundle = find_bundle()
    extract = Path("/kaggle/temp/dls-project")
    extract.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(extract)
    project = extract / "DLS_Project"
    log(f"bundle {BUNDLE_SHA256[:12]} extracted; {memory_note()}")
    restore_carryover()
    install(project)
    os.chdir(project)
    # The package was installed after this process started, so its source
    # directory is added here for the session's own imports (Drive mirror).
    sys.path.insert(0, str(project / "src"))
    if DRY_RUN:
        dry_run(project)
        return
    global MIRROR
    config_path = None
    if DRIVE_REMOTE:
        from dls_project.run.transfer import Mirror, Rclone, TransferError

        config_path, reason = drive_config()
        if config_path is None:
            log(f"DRIVE_UNAVAILABLE: {reason}; no GPU work starts")
            return
        rclone = Rclone(setup_rclone(), str(config_path))
        mirror = Mirror(rclone, OUTPUT, DRIVE_REMOTE)
        probe = OUTPUT / "drive-probe" / f"{SESSION_LABEL}.json"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(json.dumps({"session": SESSION_LABEL, "started": STARTED}))
        try:
            mirror.upload(probe)
        except TransferError as error:
            log(f"DRIVE_UNAVAILABLE: the probe upload failed ({str(error)[-300:]}); no GPU work starts")
            return
        log(f"DRIVE_READY {DRIVE_REMOTE}: probe verified")
        MIRROR = DriveMirror(mirror, JOBS)
        MIRROR.start()
    end_at = STARTED + SESSION_BUDGET_SECONDS
    start_deadline_guard(end_at - FINAL_STEPS_SECONDS - FINAL_SWEEP_SECONDS)
    try:
        for job in session_units(JOBS):
            if output_full():
                log("SESSION_STOPPED: saved output is near the limit; later jobs were not started")
                break
            if paused():
                log("SESSION_STOPPED: work is paused; later jobs were not started")
                break
            names = ", ".join(item["run_id"] for item in job) if isinstance(job, list) else job["run_id"]
            if remaining_seconds() < MIN_JOB_START_SECONDS:
                log(f"SESSION_STOPPED: {remaining_seconds():.0f} s left is too little to start {names}")
                break
            if not (run_stream(job) if isinstance(job, list) else run_job(job)):
                if HARD_STOPPED.is_set():
                    log("SESSION_STOPPED: the session deadline was reached; unfinished work carries over")
                else:
                    log("SESSION_STOPPED: a job failed its checks; later jobs were not started")
                break
    finally:
        GUARD_CANCELLED.set()
        close_session(MIRROR, JOBS, config_path, end_at)

if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        main()
    except Exception as error:  # keep the downloaded outputs readable
        log(f"SESSION_FAILED: {type(error).__name__}: {error}")
        raise
