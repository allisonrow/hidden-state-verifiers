"""Run the training cross-validation and fits on free Kaggle CPU sessions.

Every configuration, original pool or pooled, runs on Kaggle CPU from one
setup, and each session's results are saved separately. The pooled Qwen3-4B
matrix (6,712 x 368,640) needs more memory and disk than the local machine
has (24 GiB of memory); a Kaggle CPU session has about 31 GiB of memory and
ample scratch.

- ``bundle`` packs the analysis code, the locked training labels, the frozen
  training inputs (no answer keys), and the training shards' raw records,
  feature records, and archive receipts into a deterministic zip, and makes it
  the latest version of the private dataset ``dls-analysis-bundle``. No
  sealed score and no test shard is included.
- ``push SESSION`` writes ``analysis/kaggle_session_template.py`` with that
  session's plan and pushes it as a private CPU notebook with internet on and
  the bundle and ``dls-drive-config`` attached. ``push-steps NAME --step ...``
  pushes a session built from the command line, for split tuning.
- A plan's ``inputs`` are earlier sessions whose outputs are attached and
  restored before the steps run, so later sessions reuse the staged residual
  matrices, fold caches, and scored grid points instead of recomputing them.
- ``status SESSION`` and ``download SESSION`` follow and fetch one session;
  outputs land in ``artifacts/kaggle/analysis/output/<session>/``.

The pooled pipeline (``prep-4b-pooled`` and ``prep-17b-pooled``): prep stages
the residual features once (several archives at a time), computes and saves
the fold PCA scores, and saves the staged matrices as its output; tuning
sessions attach it and each score some PCA sizes (``train_cv --ks``); a
finishing session attaches all of them, completes the tuning (only C
extensions remain), and runs ``fit_math`` and the learning curve.

Everything uses the default Kaggle account. Usage, from the project root::

    .venv/bin/python -m analysis.kaggle_analysis bundle
    .venv/bin/python -m analysis.kaggle_analysis push cv-thinking
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from analysis.common import ANALYSIS_FROZEN, FROZEN_DIRS, MAIN, ROOT, TRAIN_LABELS
from analysis.splits import CONFIGURATIONS

KAGGLE = ROOT / ".tools/kaggle-cli/bin/kaggle"
WORK = ROOT / "artifacts/kaggle/analysis"
DATASET = "dls-analysis-bundle"
DRIVE_CONFIG_DATASET = "dls-drive-config"
TEMPLATE = Path(__file__).with_name("kaggle_session_template.py")
RCLONE_ZIP = ROOT / ".tools/rclone/rclone-v1.75.2-linux-amd64.zip"
RCLONE_SHA256 = "349ac8fba6ff65d6247043f1750cdcb518ec5d500ef91463a10d37c0ccdf3702"
RCLONE_PACKAGE = RCLONE_ZIP.stem + ".rclonepkg"  # Kaggle unpacks uploaded .zip files
# The versions in the local .venv; torch comes from the Kaggle image.
PACKAGES = ["numpy==2.5.4", "scipy==1.18.1", "scikit-learn==1.9.1", "joblib==1.6.0", "threadpoolctl==3.8.0",
            "transformers==5.22.1", "tokenizers==0.23.3", "safetensors==0.8.0", "huggingface-hub==1.33.0",
            "PyYAML==6.0.3"]
FROZEN_ANALYSIS_FILES = ("train-labels.json", "folds-math.json", "folds-math-pooled.json",
                         "math-near-duplicate-verdicts.json", "math-near-duplicate-verdicts-expansion.json")
FROZEN_INPUT_FILES = ("assignments.jsonl", "problem-list.jsonl", "manifest.json")
THINKING = "qwen3-1.7b-thinking"
POOLED = "qwen3-4b-nonthinking-pooled"
POOLED_17B = "qwen3-1.7b-nonthinking-pooled"


def _shuffle_session(first: int, count: int) -> dict:
    return {"text_runs": list(CONFIGURATIONS[POOLED]),
            "steps": [["train_cv", ["--configs", POOLED, "--parts", "shuffles", "--shuffles", str(count),
                                    "--first-shuffle", str(first)]]]}


def _original(configuration: str, *extra_fits: list[str]) -> dict:
    # Tuning first, so fit_math can run even if a later step stops at the deadline.
    return {"text_runs": list(CONFIGURATIONS[configuration]), "steps": [
        ["train_cv", ["--configs", configuration, "--parts", "tuning", "curve"]],
        ["fit_math", ["--configs", configuration]],
        *[["fit_math", ["--configs", configuration, *fit]] for fit in extra_fits],
        ["train_cv", ["--configs", configuration, "--parts", "shuffles", "--shuffles", "5"]],
    ]}


# The original pools can also run on the local machine, where these fits were
# about 23 times faster than on Kaggle's CPU; their sessions are kept as an
# alternative.
SESSIONS = {
    # Text features run alongside staging, which needs only the residual features.
    "prep-4b-pooled": {"text_runs": list(CONFIGURATIONS[POOLED]), "text_background": True, "save_staged": True,
                       "steps": [["train_cv", ["--configs", POOLED, "--parts", "prepare"]]]},
    "prep-17b-pooled": {"text_runs": list(CONFIGURATIONS[POOLED_17B]), "text_background": True, "save_staged": True,
                        "steps": [["train_cv", ["--configs", POOLED_17B, "--parts", "prepare"]]]},
    "cv-thinking": _original(THINKING, ["--held-out", "algebra"]),
    "cv-17b-nonthinking": _original("qwen3-1.7b-nonthinking"),
    "cv-4b-original": _original("qwen3-4b-nonthinking"),
    "cv-4b-pooled": {"text_runs": list(CONFIGURATIONS[POOLED]), "steps": [
        ["train_cv", ["--configs", POOLED, "--parts", "tuning"]],
        ["fit_math", ["--configs", POOLED]],
        ["train_cv", ["--configs", POOLED, "--parts", "curve"]],
    ]},
}


def _title(session: str) -> str:
    return f"dls-analysis-{session}"[:50]


def _kaggle(*args: str, check: bool = True) -> str:
    env = {key: value for key, value in os.environ.items() if key != "KAGGLE_API_TOKEN"}  # default account
    result = subprocess.run([str(KAGGLE), *args], cwd=ROOT, text=True, capture_output=True, env=env, timeout=900)
    output = result.stdout + result.stderr
    if check and result.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} failed: {output[-1500:]}")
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


def bundle_files() -> list[Path]:
    """Every file the sessions need, as paths relative to the project root."""

    files: list[Path] = []
    files += sorted(p for p in (ROOT / "analysis").glob("*.py"))
    files.append(ROOT / "analysis/requirements.txt")
    files += sorted(p for p in (ROOT / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts
                    and not any(part.endswith(".egg-info") for part in p.parts))
    files.append(ROOT / "pyproject.toml")
    files += sorted(p for p in TRAIN_LABELS.rglob("*") if p.is_file())
    files += [ANALYSIS_FROZEN / name for name in FROZEN_ANALYSIS_FILES]
    for folder in FROZEN_DIRS:
        files += [folder / name for name in FROZEN_INPUT_FILES if (folder / name).exists()]
    lock = json.loads((ANALYSIS_FROZEN / "train-labels.json").read_text())["runs"]
    for run_id, entry in sorted(lock.items()):
        base = MAIN / run_id / "model-run"
        for name in sorted(entry["files"]):
            stem = name.removesuffix(".jsonl")
            files += [base / "raw" / name, base / "features" / name,
                      base / "transfer-receipts" / "features" / f"{stem}.npz.json"]
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} bundle files are missing, e.g. {missing[:3]}")
    leaked = [p for p in files if "sealed" in p.parts or p.name == "answer-key.jsonl"]
    if leaked:
        raise ValueError(f"the bundle would include sealed or answer-key files: {leaked[:3]}")
    return [p.relative_to(ROOT) for p in files]


def build_bundle(target: Path) -> str:
    """A deterministic zip (fixed timestamps, sorted names) with a hash manifest."""

    files = bundle_files()
    manifest = {path.as_posix(): _sha256(ROOT / path) for path in files}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            info = zipfile.ZipInfo(f"DLS_Project/{path.as_posix()}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / path).read_bytes())
        info = zipfile.ZipInfo("DLS_Project/bundle-manifest.json", date_time=(2026, 1, 1, 0, 0, 0))
        archive.writestr(info, json.dumps(manifest, indent=1, sort_keys=True))
    return _sha256(target)


def upload_bundle() -> str:
    if _sha256(RCLONE_ZIP) != RCLONE_SHA256:
        raise RuntimeError(f"{RCLONE_ZIP.name} does not match its pinned SHA-256")
    user = _username()
    folder = WORK / "dataset"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    staging = folder / "bundle.zip"
    digest = build_bundle(staging)
    staging.rename(folder / f"dls-analysis-{digest[:12]}.bundle")  # Kaggle leaves .bundle files packed
    shutil.copy2(RCLONE_ZIP, folder / RCLONE_PACKAGE)
    (folder / "dataset-metadata.json").write_text(
        json.dumps({"title": DATASET, "id": f"{user}/{DATASET}", "licenses": [{"name": "other"}]}))
    exists = "ready" in _kaggle("datasets", "status", f"{user}/{DATASET}", check=False).lower()
    if exists:
        _kaggle("datasets", "version", "-p", str(folder), "-m", f"analysis bundle {digest[:12]}")
    else:
        _kaggle("datasets", "create", "-p", str(folder))  # private by default
    for _ in range(90):
        listed = _kaggle("datasets", "files", f"{user}/{DATASET}", check=False)
        if f"dls-analysis-{digest[:12]}.bundle" in listed and "ready" in _kaggle(
                "datasets", "status", f"{user}/{DATASET}", check=False).lower():
            break
        time.sleep(10)
    else:
        raise RuntimeError("the bundle dataset did not list the new bundle after 15 minutes")
    (WORK / "bundle.json").write_text(json.dumps({"sha256": digest, "uploaded": time.time()}))
    print(f"bundle {digest[:12]} is the latest version of private dataset {user}/{DATASET}")
    return digest


def push(session: str, plan: dict) -> str:
    user = _username()
    missing = [name for name in plan.get("inputs", []) if not _kaggle(
        "kernels", "status", f"{user}/{_title(name)}", check=False).strip().endswith('"KernelWorkerStatus.COMPLETE"')]
    if missing:
        raise RuntimeError(f"input sessions not complete: {', '.join(missing)}")
    digest = json.loads((WORK / "bundle.json").read_text())["sha256"]
    title = _title(session)
    folder = WORK / "kernels" / title
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    script = TEMPLATE.read_text()
    for key, value in {"__PLAN__": json.dumps({"label": session, **plan}), "__BUNDLE_SHA256__": digest,
                       "__RCLONE_PACKAGE__": RCLONE_PACKAGE, "__RCLONE_SHA256__": RCLONE_SHA256,
                       "__PACKAGES__": json.dumps(PACKAGES)}.items():
        script = script.replace(key, value)
    (folder / "session.py").write_text(script)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{title}", "title": title, "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True,
        "enable_gpu": str(plan.get("accelerator", "")).startswith("Nvidia"), "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}", f"{user}/{DRIVE_CONFIG_DATASET}"],
        "competition_sources": [], "kernel_sources": [f"{user}/{_title(name)}" for name in plan.get("inputs", [])],
    }, indent=2))
    (WORK / "plans").mkdir(parents=True, exist_ok=True)
    (WORK / "plans" / f"{session}.json").write_text(json.dumps(plan, indent=2))
    accelerator = ["--accelerator", plan["accelerator"]] if plan.get("accelerator") else []
    output = _kaggle("kernels", "push", "-p", str(folder), *accelerator)
    print(output)
    if "error" in output.lower():  # the CLI exits 0 when Kaggle refuses a push
        raise RuntimeError(f"push of {session} refused: {output.strip()[-300:]}")
    return f"{user}/{title}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bundle")
    commands.add_parser("list-files", help="print the bundle's files without uploading")
    for name in ("push", "status", "download"):
        sub = commands.add_parser(name)
        sub.add_argument("session")
        sub.add_argument("--first-shuffle", type=int, default=0)
        sub.add_argument("--shuffles", type=int, default=0)
    custom = commands.add_parser("push-steps", help="push a session built from the command line")
    custom.add_argument("session")
    custom.add_argument("--step", action="append", required=True,
                        help='one analysis module and its arguments, e.g. "train_cv --configs X --parts tuning"')
    custom.add_argument("--inputs", nargs="*", default=[], help="earlier sessions whose outputs to restore")
    custom.add_argument("--text-runs", nargs="*", default=[])
    custom.add_argument("--fit-workers", type=int, default=1)
    custom.add_argument("--fit-backend", default="loky")
    custom.add_argument("--save-staged", action="store_true")
    custom.add_argument("--require-caches", action="store_true", help="fail instead of recomputing fold caches")
    args = parser.parse_args(argv)
    if args.command == "bundle":
        upload_bundle()
        return
    if args.command == "list-files":
        files = bundle_files()
        print(f"{len(files)} files, {sum((ROOT / p).stat().st_size for p in files) / 2**20:.0f} MiB")
        return
    session = args.session
    if args.command == "push-steps":
        steps = [[step.split()[0], step.split()[1:]] for step in args.step]
        plan = {"inputs": args.inputs, "text_runs": args.text_runs, "fit_workers": args.fit_workers,
                "fit_backend": args.fit_backend, "save_staged": args.save_staged, "steps": steps,
                "env": {"DLS_REQUIRE_CACHES": "1"} if args.require_caches else {}}
        print(f"pushed {push(session, plan)}")
        return
    if args.command == "push" and session == "cv-4b-pooled-shuffles":
        if args.shuffles < 1:
            raise ValueError("give --first-shuffle and --shuffles for a pooled shuffle session")
        session = f"cv-4b-pooled-shuffles-{args.first_shuffle}-{args.first_shuffle + args.shuffles - 1}"
        plan = _shuffle_session(args.first_shuffle, args.shuffles)
    elif args.command == "push":
        if session not in SESSIONS:
            raise ValueError(f"choose a session from {', '.join(SESSIONS)}, or use push-steps")
        plan = SESSIONS[session]
    kernel = f"{_username()}/{_title(session)}"
    if args.command == "push":
        print(f"pushed {push(session, plan)}")
    elif args.command == "status":
        print(_kaggle("kernels", "status", kernel, check=False))
    else:
        target = WORK / "output" / session
        target.mkdir(parents=True, exist_ok=True)
        print(_kaggle("kernels", "output", kernel, "-p", str(target), "--page-size", "200", check=False)[-2000:])


if __name__ == "__main__":
    main()
