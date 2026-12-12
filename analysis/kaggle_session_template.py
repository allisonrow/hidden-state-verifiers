"""One Kaggle CPU analysis session: control features, cross-validation, and fits.

``analysis/kaggle_analysis.py`` fills in the plan below and pushes this file as a
private notebook. The project's analysis code, locked training labels, and the
training shards' records arrive in the private ``dls-analysis-bundle`` dataset;
the rclone config arrives in the private ``dls-drive-config`` dataset. The
bundle holds no answer key and no sealed score, so nothing here can read a
test, logic, panel, or MathArena label.

Steps, all inside a copy of the project tree under /kaggle/temp:

1. install the analysis packages at the versions used on the local machine;
2. restore the outputs of the earlier sessions the plan names as inputs
   (staged residual matrices, fold caches, scored grid points, control
   features, results), so no finished work is repeated;
3. compute control features for the plan's runs (``analysis.text_features``),
   in the background if the steps do not need them;
4. run each planned command (``analysis.train_cv``, ``analysis.fit_math``).
   Residual features are staged from Drive by ``analysis.drive_features``,
   which checks every archive against its receipt and feature record;
5. copy new results, control features, fold caches, scored points, and (if
   the plan says so) the staged residual matrices to /kaggle/working/out after
   every step and at the end, scan everything saved for the config's secret
   values, and delete the private config.

Kaggle ends a session at 12 hours without running any cleanup, so a step still
running at STEP_DEADLINE_SECONDS is stopped and the session ends normally;
every finished part of ``analysis.train_cv`` and every scored grid point is
already in its own file. The numerical libraries run at the plan's thread
count (default 4), each logistic fit at ``fit_threads`` (default 1), with
``fit_workers`` fits in parallel (default 1), and ``fetch_workers`` archive
downloads at once (default 8).

The log prints SESSION_DONE or SESSION_FAILED at the end.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

PLAN = json.loads(r"""__PLAN__""")
BUNDLE_SHA256 = "__BUNDLE_SHA256__"
RCLONE_PACKAGE = "__RCLONE_PACKAGE__"
RCLONE_SHA256 = "__RCLONE_SHA256__"
PACKAGES = json.loads(r"""__PACKAGES__""")

INPUT = Path("/kaggle/input")
TREE = Path("/kaggle/temp/dls/DLS_Project")
PRIVATE = Path("/kaggle/temp/private")
OUTPUT = Path("/kaggle/working/out")
HEARTBEAT_SECONDS = 600
STEP_DEADLINE_SECONDS = 11 * 3600  # from session start; leaves time to copy and scan
STARTED = time.time()


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] {message}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find(name_suffix, expected=None):
    for path in sorted(INPUT.rglob(f"*{name_suffix}")):
        if expected is None or sha256(path) == expected:
            return path
    raise FileNotFoundError(f"no input file *{name_suffix}" + (f" with SHA-256 {expected[:12]}" if expected else ""))


def heartbeat(stop):
    while not stop.wait(HEARTBEAT_SECONDS):
        try:
            meminfo = {line.split(":")[0]: int(line.split()[1]) for line in open("/proc/meminfo")}
            free_disk = shutil.disk_usage("/kaggle/temp").free / 2**30
            log(f"HEARTBEAT available RAM {meminfo['MemAvailable'] / 2**20:.1f} GiB, "
                f"free scratch {free_disk:.0f} GiB")
        except Exception:
            pass


def start(args, env):
    log("RUN " + " ".join(args))
    return subprocess.Popen(args, cwd=TREE, env=env), time.time()


def finish(args, process, started):
    try:
        returncode = process.wait(timeout=max(1, STARTED + STEP_DEADLINE_SECONDS - time.time()))
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise RuntimeError(f"{' '.join(args[:4])} stopped at the session deadline after {time.time() - started:.0f} s")
    log(f"EXIT {returncode} after {time.time() - started:.0f} s: {' '.join(args[2:4])}")
    if returncode != 0:
        raise RuntimeError(f"{' '.join(args[:4])} failed with exit code {returncode}")


def run(args, env):
    finish(args, *start(args, env))


RESTORED = set()  # files copied or linked from earlier sessions' outputs; not saved again


def restore_inputs():
    """Bring earlier sessions' outputs (mounted read-only) into the project tree.

    A file present in two inputs must be identical; large staged matrices are
    linked, not copied.
    """

    analysis = TREE / "artifacts/analysis"
    for plan in sorted(INPUT.rglob("out/plan.json")):
        source = plan.parent
        count = 0
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if not path.is_file() or relative.parts[0] not in ("training-cv", "math-fits", "features"):
                continue
            target = analysis / relative
            if target.exists():
                if target.stat().st_size != path.stat().st_size or sha256(target) != sha256(path):
                    raise RuntimeError(f"inputs disagree on {relative}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".npy" and relative.parts[:2] == ("features", "residual"):
                target.symlink_to(path)
            else:
                shutil.copy2(path, target)
            RESTORED.add(target)
            count += 1
        log(f"RESTORED {count} files from {source.parent.name}")


def sync_tree(source, target):
    """Copy files that are new or changed since the last save; restored files are skipped."""

    if not source.exists():
        return
    for path in source.rglob("*"):
        if not path.is_file() or path in RESTORED or path.name.endswith(".partial"):
            continue
        destination = target / path.relative_to(source)
        if destination.exists() and destination.stat().st_size == path.stat().st_size \
                and destination.stat().st_mtime >= path.stat().st_mtime:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def save_outputs():
    analysis = TREE / "artifacts/analysis"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sync_tree(analysis / "training-cv", OUTPUT / "training-cv")
    sync_tree(analysis / "math-fits", OUTPUT / "math-fits")
    sync_tree(analysis / "features/text", OUTPUT / "features/text")
    residual = analysis / "features/residual"
    if residual.exists():
        for path in residual.iterdir():
            if path.is_file() and path not in RESTORED and (path.suffix == ".json" or (
                    path.suffix == ".npy" and PLAN.get("save_staged"))):
                destination = OUTPUT / "features/residual" / path.name
                if not destination.exists() or destination.stat().st_size != path.stat().st_size:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
    (OUTPUT / "plan.json").write_text(json.dumps({**PLAN, "bundle_sha256": BUNDLE_SHA256}, indent=2))


def thread_report():
    cpus = len(os.sched_getaffinity(0))
    quota = Path("/sys/fs/cgroup/cpu.max")
    model = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "?")
    memory = next((int(line.split()[1]) / 2**20 for line in open("/proc/meminfo") if line.startswith("MemTotal")), 0)
    return (f"CPUS affinity {cpus}, os.cpu_count {os.cpu_count()}, cgroup "
            f"{quota.read_text().strip() if quota.exists() else 'none'}, {model}, memory {memory:.0f} GiB")


def main():
    log(f"SESSION {PLAN['label']} on Python {sys.version.split()[0]}")
    stop = threading.Event()
    threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
    secrets = []
    background = None
    try:
        bundle = find(".bundle", BUNDLE_SHA256)
        TREE.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(TREE.parent)
        log(f"bundle {BUNDLE_SHA256[:12]} extracted")

        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
        import importlib.metadata as metadata
        versions = {name.split("==")[0]: metadata.version(name.split("==")[0]) for name in PACKAGES}
        versions["torch"] = metadata.version("torch")
        log(f"PACKAGES {json.dumps(versions)}")

        PRIVATE.mkdir(parents=True, exist_ok=True)
        os.chmod(PRIVATE, 0o700)
        package = find(RCLONE_PACKAGE, RCLONE_SHA256)
        with zipfile.ZipFile(package) as archive:
            member = next(name for name in archive.namelist() if name.endswith("/rclone"))
            with archive.open(member) as source, open(PRIVATE / "rclone", "wb") as target:
                shutil.copyfileobj(source, target)
        os.chmod(PRIVATE / "rclone", 0o700)
        config = PRIVATE / "rclone.conf"
        shutil.copy(find("dls-rclone.conf"), config)
        os.chmod(config, 0o600)
        sys.path.insert(0, str(TREE / "src"))
        from dls_project.run.transfer import scan_for_secrets, secret_strings
        secrets = secret_strings(config)

        restore_inputs()
        threads, fit_threads = str(PLAN.get("threads", 4)), str(PLAN.get("fit_threads", 1))
        log(thread_report() + f"; numerical libraries at {threads} threads, each logistic fit at {fit_threads}")
        env = dict(os.environ, PYTHONPATH=f"{TREE}:{TREE / 'src'}", PYTHONDONTWRITEBYTECODE="1",
                   DLS_RCLONE_BINARY=str(PRIVATE / "rclone"), DLS_RCLONE_CONFIG=str(config),
                   HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                   MKL_NUM_THREADS=threads, DLS_FIT_THREADS=fit_threads,
                   DLS_N_JOBS=str(PLAN.get("fit_workers", 1)), DLS_BACKEND=PLAN.get("fit_backend", "loky"),
                   DLS_FETCH_WORKERS=str(PLAN.get("fetch_workers", 8)), **PLAN.get("env", {}))
        if PLAN.get("text_runs"):
            text = [sys.executable, "-u", "-m", "analysis.text_features", "--runs", *PLAN["text_runs"]]
            if PLAN.get("text_background"):
                background = (text, *start(text, env))
            else:
                run(text, env)
                save_outputs()
        for module, args in PLAN["steps"]:
            run([sys.executable, "-u", "-m", f"analysis.{module}", *args], env)
            save_outputs()
        if background:
            finish(*background)
        outcome = "SESSION_DONE"
    except Exception as error:
        log(f"FAILED: {type(error).__name__}: {str(error)[-1500:]}")
        outcome = "SESSION_FAILED"
    finally:
        stop.set()
        if background and background[1].poll() is None:
            background[1].kill()
            log("background text features stopped")
        try:
            save_outputs()
        except Exception as error:
            log(f"SAVE_FAILED: {type(error).__name__}: {error}")
            outcome = "SESSION_FAILED"
        if secrets:
            from dls_project.run.transfer import scan_for_secrets
            # Numeric arrays (.npy, .npz) are skipped: they are written by numpy from
            # hash-checked feature archives and hold no text.
            hits = scan_for_secrets(Path("/kaggle/working"), secrets, skip_suffixes=(".npz", ".npy"))
            for path in hits:
                path.unlink()
            log(f"CREDENTIAL_SCAN {len(hits)} files removed")
            if hits:
                outcome = "SESSION_FAILED"
        shutil.rmtree(PRIVATE, ignore_errors=True)
        log(outcome)


if __name__ == "__main__":
    main()
