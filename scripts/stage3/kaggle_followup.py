"""Prepare and launch the follow-ups as private Kaggle jobs: fits, shuffle and scoring on CPU.

Use `prepare` for an offline bundle. Run `launch` yourself to upload it and
start the fits and shuffle. `score` starts label-free scoring after the fits
complete. `collect` downloads the fits and scores and evaluates them locally.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from analysis import kaggle_analysis as kaggle, main_eval, splits
from analysis.common import MAIN, ROOT, TRAIN_LABELS, sha256_file, write_json
from scripts.stage3.followup_fit import CONFIGURATION, ORDERED_TEXT, OUT

WORK = OUT / "kaggle"
DATASET = "dls-followup-bundle"
PREP = "prep-4b-pooled"
# The fits use the torch solver. Kaggle T4 jobs can stay queued for hours, so the fits run on Kaggle
# CPU with the same solver the CPU dry run tests, in five sessions (Kaggle's limit), with the slowest
# partition alone. GPU_GROUPS keeps the T4 layout for a GPU run.
GPU_GROUPS = (
    ("all-subjects", "algebra", "counting_and_probability", "geometry"),
    ("intermediate_algebra", "number_theory", "prealgebra", "precalculus"),
)
CPU_GROUPS = (
    ("all-subjects",),
    ("algebra", "counting_and_probability"),
    ("geometry", "intermediate_algebra"),
    ("number_theory", "prealgebra"),
    ("precalculus",),
)
ACCELERATOR = None  # "NvidiaTeslaT4" with GPU_GROUPS
GROUPS = CPU_GROUPS if ACCELERATOR is None else GPU_GROUPS
FIT_NAMES = tuple(f"followup-4b-ordered-{'cpu' if ACCELERATOR is None else 'gpu'}-{i}"
                  for i in range(1, len(GROUPS) + 1))
SHUFFLE = "followup-4b-global-shuffle"
SCORE = "followup-4b-scores"
# CPU dry run on the same bundle: the GPU jobs' steps with --dry-run (one PCA size, two C values) and
# the shuffle with one seed. dry-collect then scores a few problems per run locally from Drive with the
# dry-run fits. Scoring and the shuffle run on CPU in the real launch, so they need no Kaggle rehearsal.
# The real jobs refuse a bundle without a passing dry run.
DRY_GROUPS = (("all-subjects",), ("geometry",))
DRY_FITS = tuple(f"followup-4b-dry-fit-{i}" for i in range(1, len(DRY_GROUPS) + 1))
DRY_SHUFFLE = "followup-4b-dry-shuffle"
DRY_JOBS = (*DRY_FITS, DRY_SHUFFLE)
DRY_PASSED = WORK / "dry-run-passed.json"
# followup_fit and the scorer import analysis.main_eval, which loads the answer scorer. These match
# pyproject.toml (math-verify[antlr4_13_2]==0.9.0), written without the extra so the session can read
# each version by name. The CPU session fails without them.
SCORER_PACKAGES = ["math-verify==0.9.0", "latex2sympy2_extended==1.11.0", "antlr4-python3-runtime==4.13.2",
                   "sympy==1.14.0"]
FIT_MODULE = "scripts.stage3.followup_fit"
SCORE_MODULE = "scripts.stage3.followup_ordered_eval"


def inputs() -> list[Path]:
    train_runs = set(splits.CONFIGURATIONS[CONFIGURATION])
    arm = main_eval.ARMS[0]
    evaluation_runs = (*arm.math_runs, *arm.logic_runs)
    files = set()
    for relative in kaggle.bundle_files():
        p = ROOT / relative
        if p.is_relative_to(MAIN):
            folder = p.relative_to(MAIN).parts[0]
            if folder.startswith("main-") and folder not in train_runs:
                continue
        if p.is_relative_to(TRAIN_LABELS) and p.relative_to(TRAIN_LABELS).parts[0] not in train_runs:
            continue
        files.add(p)
    files.update(Path(__file__).with_name(f"{module}.py") for module in
                 ("followup_fit", "followup_ordered_eval", "followup_saved", "ordered_text"))
    files.update((main_eval.FITS / CONFIGURATION).glob("*.npz"))
    files.update(ORDERED_TEXT / f"{run}.npz" for run in train_runs | set(evaluation_runs))
    for run in evaluation_runs:
        files.add(main_eval.TEXT / f"{run}.npz")
        directory = MAIN / run / "model-run"
        for path in (directory / "features").glob("part-*.jsonl"):
            files.add(path)
            files.add(directory / "transfer-receipts" / "features" / f"{path.stem}.npz.json")
    missing = [str(p.relative_to(ROOT)) for p in sorted(files) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} bundle inputs are missing, e.g. {missing[:4]}")
    if any("sealed" in p.parts or p.name in ("answer-key.jsonl", "eval-labels.json", "predictions.jsonl") for p in files):
        raise ValueError("the bundle would include evaluation labels or frozen predictions")
    return sorted(files)


def prepare() -> str:
    files = inputs()
    if sha256_file(kaggle.RCLONE_ZIP) != kaggle.RCLONE_SHA256:
        raise ValueError("rclone package hash disagrees with the existing Kaggle setup")
    folder = WORK / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    temporary = WORK / "bundle.tmp"
    manifest = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            member = zipfile.ZipInfo(f"DLS_Project/{p.relative_to(ROOT).as_posix()}", (2026, 1, 1, 0, 0, 0))
            archive.writestr(member, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("DLS_Project/bundle-manifest.json", json.dumps(manifest, sort_keys=True))
    digest = sha256_file(temporary)
    built = folder / f"{DATASET}-{digest[:12]}.bundle"
    temporary.replace(built)
    for superseded in folder.glob(f"{DATASET}-*.bundle"):
        if superseded != built:
            superseded.unlink()
    shutil.copy2(kaggle.RCLONE_ZIP, folder / kaggle.RCLONE_PACKAGE)
    write_json(WORK / "bundle.json", {"sha256": digest, "path": built.name, "members": len(manifest)})
    print(f"Prepared {built} ({built.stat().st_size / 2**20:.0f} MiB)", flush=True)
    return digest


def render_session(label: str, plan: dict, digest: str) -> str:
    script = kaggle.TEMPLATE.read_text()
    modifications = (
        ('("training-cv", "math-fits", "features")', '("training-cv", "math-fits", "features", "followup")'),
        ('            target = analysis / relative',
         '            if path.name == "cv-checkpoints.zip":\n                continue\n'
         '            target = analysis / relative'),
        ('    (OUTPUT / "plan.json").write_text',
         '    fits = analysis / "followup" / "ordered-fits"\n'
         '    for source in fits.glob("*.npz"):\n'
         '        if source not in RESTORED:\n'
         '            destination = OUTPUT / "followup" / "ordered-fits" / source.name\n'
         '            destination.parent.mkdir(parents=True, exist_ok=True)\n'
         '            shutil.copy2(source, destination)\n'
         '    if (fits / "cv").is_dir():\n'
         '        (OUTPUT / "followup").mkdir(parents=True, exist_ok=True)\n'
         '        shutil.make_archive(str(OUTPUT / "followup" / "cv-checkpoints"), "zip", fits, "cv")\n'
         '    for name in ("global-shuffle.json", "ordered-text-scores.json"):\n'
         '        source = analysis / "followup" / name\n'
         '        if source.is_file() and source not in RESTORED:\n'
         '            destination = OUTPUT / "followup" / name\n'
         '            destination.parent.mkdir(parents=True, exist_ok=True)\n'
         '            shutil.copy2(source, destination)\n'
         '    (OUTPUT / "plan.json").write_text'),
        ('        restore_inputs()',
         '        for dirname in ("math-fits", "features/text"):\n'
         '            RESTORED.update(p for p in (TREE / "artifacts/analysis" / dirname).rglob("*.npz"))\n'
         '        restore_inputs()'),
        ('f"analysis.{module}"', 'module'),
    )
    for old, new in modifications:
        if script.count(old) != 1:
            raise ValueError(f"Kaggle session template no longer matches {old!r}")
        script = script.replace(old, new, 1)
    for old, new in {"__PLAN__": json.dumps({"label": label, **plan}), "__BUNDLE_SHA256__": digest,
                     "__PACKAGES__": json.dumps(kaggle.PACKAGES + SCORER_PACKAGES), "__RCLONE_PACKAGE__": kaggle.RCLONE_PACKAGE,
                     "__RCLONE_SHA256__": kaggle.RCLONE_SHA256}.items():
        script = script.replace(old, new)
    compile(script, f"{label}.py", "exec")
    return script


def plan_for(label):
    if label in DRY_FITS:  # the GPU jobs' solver, on the CPU
        return {"inputs": [PREP], "env": {"DLS_SOLVER": "torch"},
                "steps": [[FIT_MODULE, ["ordered", "--subjects", subject, "--dry-run"]]
                          for subject in DRY_GROUPS[DRY_FITS.index(label)]]}
    if label == DRY_SHUFFLE:
        plan = plan_for(SHUFFLE)
        plan["steps"][0][1].append("--dry-run")
        return plan
    if label == SCORE:
        return {"inputs": list(FIT_NAMES), "steps": [[SCORE_MODULE, ["--write-scores"]]]}
    if label == SHUFFLE:
        cache = f"artifacts/analysis/training-cv/caches/{CONFIGURATION}"
        return {"inputs": [PREP], "fit_workers": 4, "fit_backend": "threading",
                "steps": [[FIT_MODULE, ["global-shuffle", "--fold-cache", cache]]]}
    plan = {"inputs": [PREP], "env": {"DLS_SOLVER": "torch"},
            "steps": [[FIT_MODULE, ["ordered", "--subjects", subject]] for subject in GROUPS[FIT_NAMES.index(label)]]}
    if ACCELERATOR:
        plan["accelerator"] = ACCELERATOR
    return plan


def kernel_directory(user, label, plan, digest):
    title = kaggle._title(label)
    folder = WORK / "kernels" / title
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session.py").write_text(render_session(label, plan, digest))
    write_json(folder / "kernel-metadata.json", {
        "id": f"{user}/{title}", "title": title, "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": "accelerator" in plan, "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}", f"{user}/{kaggle.DRIVE_CONFIG_DATASET}"],
        "competition_sources": [], "kernel_sources": [f"{user}/{kaggle._title(name)}" for name in plan["inputs"]],
    })
    return folder


def digest_on_disk():
    record = json.loads((WORK / "bundle.json").read_text())
    if sha256_file(WORK / "dataset" / record["path"]) != record["sha256"]:
        raise ValueError("the prepared bundle changed on disk; rerun prepare")
    return record


def upload(user, record):
    folder = WORK / "dataset"
    dataset = f"{user}/{DATASET}"
    write_json(folder / "dataset-metadata.json", {"title": DATASET, "id": dataset, "licenses": [{"name": "other"}]})
    if record["path"] in kaggle._kaggle("datasets", "files", dataset, check=False):
        return
    status = kaggle._kaggle("datasets", "status", dataset, check=False).lower()
    if "ready" in status:
        kaggle._kaggle("datasets", "version", "-p", str(folder), "-m", f"follow-up {record['sha256'][:12]}")
    else:
        kaggle._kaggle("datasets", "create", "-p", str(folder))  # private by default
    for _ in range(90):
        if record["path"] in kaggle._kaggle("datasets", "files", dataset, check=False):
            return
        time.sleep(10)
    raise RuntimeError(f"{dataset} did not list the prepared bundle after 15 minutes")


def status(user, label):
    return kaggle._kaggle("kernels", "status", f"{user}/{kaggle._title(label)}", check=False).strip()


def push(user, label, digest, *, restart=False):
    if label not in DRY_JOBS:
        passed = json.loads(DRY_PASSED.read_text()) if DRY_PASSED.exists() else {}
        if passed.get("sha256") != digest:
            raise RuntimeError("No passing CPU dry run for this bundle. Run dry-run, then dry-collect, first.")
    plan = plan_for(label)
    pending = [name for name in plan["inputs"] if "COMPLETE" not in status(user, name)]
    if pending:
        raise RuntimeError(f"Waiting for private input jobs {', '.join(pending)}")
    launch_log = WORK / "launches.json"
    previous = json.loads(launch_log.read_text()) if launch_log.exists() else {}
    key = f"{user}/{label}"
    if previous.get(key) == digest and not restart:
        current = status(user, label)
        if any(state in current for state in ("RUNNING", "QUEUED", "PENDING", "COMPLETE")):
            print(f"{label} already submitted for this bundle ({current})", flush=True)
            return
    folder = kernel_directory(user, label, plan, digest)
    accelerator = ["--accelerator", plan["accelerator"]] if "accelerator" in plan else []
    submission = kaggle._kaggle("kernels", "push", "-p", str(folder), *accelerator)
    if "error" in submission.lower():
        raise RuntimeError(submission)
    previous[key] = digest
    write_json(launch_log, previous)
    print(submission, flush=True)


def fetch(user, label, destination):
    if "COMPLETE" not in status(user, label):
        raise RuntimeError(f"{label} has not completed: {status(user, label)}")
    destination.mkdir(parents=True, exist_ok=True)
    names = "(ordered-fits/[^/]+[.]npz|global-shuffle[.]json|ordered-text-scores[.]json)$"
    kaggle._kaggle("kernels", "output", f"{user}/{kaggle._title(label)}", "-p", str(destination),
                   "--file-pattern", names, "--page-size", "200")


def dry_collect(user, digest):
    """Download the dry run, check its outputs, and score a sample locally from Drive with its fits."""

    from analysis import fit_math
    from scripts.stage3 import followup_ordered_eval as scoring

    root = WORK / "dry-run"
    if root.exists():
        shutil.rmtree(root)  # only this command's earlier downloads
    for label in DRY_JOBS:
        fetch(user, label, root / label)
    code = sha256_file(Path(__file__).with_name("followup_fit.py"))
    models = {}
    for label, subjects in zip(DRY_FITS, DRY_GROUPS):
        for subject in subjects:
            found = list((root / label).rglob(fit_name(subject)))
            if len(found) != 1:
                raise RuntimeError(f"{label}: expected one {fit_name(subject)}, found {len(found)}")
            pair, provenance = fit_math.load_pair(found[0])
            inputs_ = provenance["inputs"]
            if not inputs_["dry_run"] or inputs_["solver"] != "torch" or inputs_["code"] != code:
                raise RuntimeError(f"{found[0]}: unexpected provenance {inputs_['dry_run'], inputs_['solver']}")
            models[found[0].stem] = pair
            print(f"{label}: {found[0].name} cv {provenance['cv']} settings {provenance['settings']}", flush=True)
    shuffle, = (root / DRY_SHUFFLE).rglob("global-shuffle.json")
    shuffle = json.loads(shuffle.read_text())
    values = [shuffle["repeats"][0][name] for name in ("control", "residual")]
    if not shuffle["dry_run"] or len(shuffle["repeats"]) != 1 or not all(0 < v < 1 for v in values):
        raise RuntimeError(f"unexpected dry-run shuffle record {shuffle}")
    print(f"{DRY_SHUFFLE}: {shuffle['repeats'][0]} (solver {shuffle['solver']})", flush=True)
    env = main_eval.Env()
    arm = main_eval.ARMS[0]
    for domain, runs in (("math", arm.math_runs), ("zebra", arm.logic_runs)):
        rows = scoring.dry_run_sample(list(scoring.unlabeled_rows(env, runs, domain)), env, models)
        scores = scoring.fitted_scores(rows, env, models, ORDERED_TEXT)
        for name, table in scores.items():
            values = np.array(list(table.values()))
            if len(table) != len(rows) or not np.isfinite(values).all() or values.std() == 0:
                raise RuntimeError(f"{domain} {name}: dry-run scores are missing, not finite, or constant")
            print(f"{domain} {name}: {len(table)} candidates scored, range {values.min():.2f} to {values.max():.2f}",
                  flush=True)
    write_json(DRY_PASSED, {"sha256": digest, "checked": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    print(f"Dry run passed for bundle {digest[:12]}", flush=True)


def download(user, label):
    destination = WORK / "downloads" / label
    fetch(user, label, destination)
    for p in destination.rglob("*.npz"):
        target = OUT / "ordered-fits" / p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    for name in ("global-shuffle.json", "ordered-text-scores.json"):
        for p in destination.rglob(name):
            shutil.copy2(p, OUT / name)
    if label in FIT_NAMES:
        subjects = GROUPS[FIT_NAMES.index(label)]
        absent = [subject for subject in subjects if not (OUT / "ordered-fits" / fit_name(subject)).is_file()]
        if absent:
            raise RuntimeError(f"{label} ended without fits for {', '.join(absent)}. Check its Kaggle log.")
    elif not (OUT / ("global-shuffle.json" if label == SHUFFLE else "ordered-text-scores.json")).is_file():
        raise RuntimeError(f"{label} ended without the expected result. Check its Kaggle log.")


def fit_name(subject):
    return "all-subjects.npz" if subject == "all-subjects" else f"held-out-{subject}.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "dry-run", "dry-collect",
                                            "launch", "status", "score", "collect"))
    parser.add_argument("jobs", nargs="*", choices=(*FIT_NAMES, SHUFFLE, SCORE, *DRY_JOBS))
    parser.add_argument("--restart", action="store_true", help="Submit a selected job again")
    args = parser.parse_args()
    if args.command == "prepare":
        digest = prepare()
        for label in (*FIT_NAMES, SHUFFLE, SCORE, *DRY_JOBS):
            kernel_directory("offline-preview", label, plan_for(label), digest)
        return
    user = kaggle._username()
    if args.command == "status":
        for label in args.jobs or (*DRY_JOBS, *FIT_NAMES, SHUFFLE, SCORE):
            print(label, status(user, label))
        return
    if args.command == "dry-collect":
        dry_collect(user, digest_on_disk()["sha256"])
        return
    if args.command == "collect":
        for label in args.jobs or (*FIT_NAMES, SHUFFLE, SCORE):
            download(user, label)
        if (OUT / "ordered-text-scores.json").exists() and all(
                (OUT / "ordered-fits" / fit_name(subject)).exists()
                for group in GROUPS for subject in group):
            import subprocess

            subprocess.run([sys.executable, "-B", "-m", SCORE_MODULE, "--read-scores",
                            str(OUT / "ordered-text-scores.json")], cwd=ROOT, check=True)
        return
    record = digest_on_disk()
    upload(user, record)
    default = {"dry-run": (*DRY_FITS, DRY_SHUFFLE), "score": (SCORE,),
               "launch": (*FIT_NAMES, SHUFFLE)}[args.command]
    for label in args.jobs or default:
        push(user, label, record["sha256"], restart=args.restart)


if __name__ == "__main__":
    main()
