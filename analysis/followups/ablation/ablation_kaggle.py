"""Prepare, dry-run, launch, and collect the layer and summary ablation as private Kaggle CPU sessions.

Every session is CPU only: the kernel metadata sets
enable_gpu false, no --accelerator flag is ever passed, and `check_cpu_only`
refuses to push otherwise. The bundle holds no answer key, sealed score,
evaluation label, or frozen prediction. Sessions attach the existing private
`prep-4b-pooled` output (staged residual matrices, text features, fold caches).

  python -m analysis.followups.ablation.ablation_kaggle prepare
  python -m analysis.followups.ablation.ablation_kaggle dry-run
  python -m analysis.followups.ablation.ablation_kaggle dry-collect
  python -m analysis.followups.ablation.ablation_kaggle launch
  python -m analysis.followups.ablation.ablation_kaggle status
  python -m analysis.followups.ablation.ablation_kaggle collect
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path


from analysis import kaggle_analysis as kaggle, splits  # noqa: E402
from analysis.common import ANALYSIS, MAIN, ROOT, TRAIN_LABELS, sha256_file, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = ROOT / "artifacts/kaggle/ablation"
RESULTS = ANALYSIS / "followup/ablation"
DATASET = "dls-ablation-bundle"
PREP = "prep-4b-pooled"
CONFIGURATION = "qwen3-4b-nonthinking-pooled"
MODULE = "followup_ablation.ablation_fit"
REMOTE_OUT = "artifacts/analysis/followup/ablation"
REMOTE_SCRATCH = "/kaggle/temp/ablation-scratch"
SCORER_PACKAGES = ["math-verify==0.9.0", "latex2sympy2_extended==1.11.0", "antlr4-python3-runtime==4.13.2",
                   "sympy==1.14.0"]
GROUPS = (
    ("all", "top-4-layers", "layer-35"),
    ("summary-0", "layer-3", "layer-7"),
    ("summary-1", "layer-11", "layer-15"),
    ("summary-2", "layer-19", "layer-23"),
    ("summary-3", "layer-27", "layer-31"),
)
JOBS = tuple(f"ablation-4b-{i}" for i in range(1, len(GROUPS) + 1))
DRY = "ablation-4b-dry"
DRY_VARIANTS = ("layer-35", "summary-0")
DRY_PASSED = WORK / "dry-run-passed.json"
OWN_FILES = {"followup_ablation/__init__.py": HERE / "__init__.py",
             "followup_ablation/ablation_fit.py": HERE / "ablation_fit.py"}


def inputs() -> list[Path]:
    train_runs = set(splits.CONFIGURATIONS[CONFIGURATION])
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
    files.update(ROOT / "scripts/stage3" / name for name in ("followup_fit.py", "ordered_text.py"))
    if any("sealed" in p.parts or p.name in ("answer-key.jsonl", "eval-labels.json", "predictions.jsonl")
           for p in files):
        raise ValueError("the bundle would include evaluation labels or frozen predictions")
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing bundle inputs, e.g. {missing[:3]}")
    return sorted(files)


def prepare() -> str:
    files = inputs()
    if sha256_file(kaggle.RCLONE_ZIP) != kaggle.RCLONE_SHA256:
        raise ValueError("rclone package hash disagrees with the existing Kaggle setup")
    folder = WORK / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    temporary = WORK / "bundle.tmp"
    members = {p.relative_to(ROOT).as_posix(): p for p in files}
    members.update(OWN_FILES)
    manifest = {name: sha256_file(p) for name, p in sorted(members.items())}
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, p in sorted(members.items()):
            archive.writestr(zipfile.ZipInfo(f"DLS_Project/{name}", (2026, 1, 1, 0, 0, 0)), p.read_bytes(),
                             compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("DLS_Project/bundle-manifest.json", json.dumps(manifest, sort_keys=True))
    digest = sha256_file(temporary)
    built = folder / f"{DATASET}-{digest[:12]}.bundle"
    temporary.replace(built)
    for old in folder.glob(f"{DATASET}-*.bundle"):
        if old != built:
            old.unlink()
    shutil.copy2(kaggle.RCLONE_ZIP, folder / kaggle.RCLONE_PACKAGE)
    write_json(WORK / "bundle.json", {"sha256": digest, "path": built.name, "members": len(manifest)})
    print(f"Prepared {built} ({built.stat().st_size / 2**20:.0f} MiB, {len(manifest)} files)", flush=True)
    return digest


def render_session(label: str, plan: dict, digest: str) -> str:
    script = kaggle.TEMPLATE.read_text()
    modifications = (
        ('    (OUTPUT / "plan.json").write_text',
         '    ablation = analysis / "followup" / "ablation"\n'
         '    for source in ablation.glob("*.json"):\n'
         '        destination = OUTPUT / "followup" / "ablation" / source.name\n'
         '        destination.parent.mkdir(parents=True, exist_ok=True)\n'
         '        shutil.copy2(source, destination)\n'
         '    (OUTPUT / "plan.json").write_text'),
        ('f"analysis.{module}"', 'module'),
    )
    for old, new in modifications:
        if script.count(old) != 1:
            raise ValueError(f"Kaggle session template no longer matches {old!r}")
        script = script.replace(old, new, 1)
    for old, new in {"__PLAN__": json.dumps({"label": label, **plan}), "__BUNDLE_SHA256__": digest,
                     "__PACKAGES__": json.dumps(kaggle.PACKAGES + SCORER_PACKAGES),
                     "__RCLONE_PACKAGE__": kaggle.RCLONE_PACKAGE, "__RCLONE_SHA256__": kaggle.RCLONE_SHA256}.items():
        script = script.replace(old, new)
    compile(script, f"{label}.py", "exec")
    return script


def plan_for(label: str) -> dict:
    if label == DRY:
        variants, extra = DRY_VARIANTS, ["--dry-run"]
    else:
        variants, extra = GROUPS[JOBS.index(label)], []
    return {"inputs": [PREP], "fit_workers": 4, "fit_backend": "threading",
            "env": {"DLS_SOLVER": "batched"},
            "steps": [[MODULE, ["--out", REMOTE_OUT, "--scratch", REMOTE_SCRATCH, "--variants", *variants, *extra]]]}


def kernel_directory(user: str, label: str, plan: dict, digest: str) -> Path:
    title = kaggle._title(label)
    folder = WORK / "kernels" / title
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session.py").write_text(render_session(label, plan, digest))
    write_json(folder / "kernel-metadata.json", {
        "id": f"{user}/{title}", "title": title, "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}", f"{user}/{kaggle.DRIVE_CONFIG_DATASET}"],
        "competition_sources": [], "kernel_sources": [f"{user}/{kaggle._title(name)}" for name in plan["inputs"]],
    })
    return folder


def check_cpu_only(folder: Path, plan: dict) -> None:
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    if meta.get("enable_gpu") is not False or any("tpu" in k.lower() or "accelerator" in k.lower() for k in meta):
        raise RuntimeError(f"{folder.name}: kernel metadata would request an accelerator")
    if "accelerator" in plan or "accelerator" in json.dumps(plan).lower():
        raise RuntimeError(f"{folder.name}: plan names an accelerator")
    if not meta.get("is_private"):
        raise RuntimeError(f"{folder.name}: kernel is not private")


def digest_on_disk() -> dict:
    record = json.loads((WORK / "bundle.json").read_text())
    if sha256_file(WORK / "dataset" / record["path"]) != record["sha256"]:
        raise ValueError("the prepared bundle changed on disk; rerun prepare")
    return record


def upload(user: str, record: dict) -> None:
    folder = WORK / "dataset"
    dataset = f"{user}/{DATASET}"
    write_json(folder / "dataset-metadata.json", {"title": DATASET, "id": dataset, "licenses": [{"name": "other"}]})
    if record["path"] in kaggle._kaggle("datasets", "files", dataset, check=False):
        return
    status = kaggle._kaggle("datasets", "status", dataset, check=False).lower()
    if "ready" in status:
        kaggle._kaggle("datasets", "version", "-p", str(folder), "-m", f"ablation {record['sha256'][:12]}")
    else:
        kaggle._kaggle("datasets", "create", "-p", str(folder))  # private by default
    for _ in range(90):
        if record["path"] in kaggle._kaggle("datasets", "files", dataset, check=False):
            return
        time.sleep(10)
    raise RuntimeError(f"{dataset} did not list the prepared bundle after 15 minutes")


def status(user: str, label: str) -> str:
    return kaggle._kaggle("kernels", "status", f"{user}/{kaggle._title(label)}", check=False).strip()


def push(user: str, label: str, digest: str) -> None:
    if label != DRY:
        passed = json.loads(DRY_PASSED.read_text()) if DRY_PASSED.exists() else {}
        if passed.get("sha256") != digest:
            raise RuntimeError("No passing CPU dry run for this bundle. Run dry-run, then dry-collect, first.")
    plan = plan_for(label)
    pending = [name for name in plan["inputs"] if "COMPLETE" not in status(user, name)]
    if pending:
        raise RuntimeError(f"Input job not complete: {', '.join(pending)}")
    launches_path = WORK / "launches.json"
    launches = json.loads(launches_path.read_text()) if launches_path.exists() else {}
    key = f"{user}/{label}"
    if launches.get(key, {}).get("sha256") == digest:
        print(f"{label} already submitted for this bundle ({status(user, label)})", flush=True)
        return
    folder = kernel_directory(user, label, plan, digest)
    check_cpu_only(folder, plan)
    submission = kaggle._kaggle("kernels", "push", "-p", str(folder))
    if "error" in submission.lower():
        raise RuntimeError(submission)
    launches[key] = {"sha256": digest, "pushed": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                     "variants": plan["steps"][0][1][plan["steps"][0][1].index("--variants") + 1:]}
    write_json(launches_path, launches)
    print(submission, flush=True)


def fetch(user: str, label: str, destination: Path) -> None:
    if "COMPLETE" not in status(user, label):
        raise RuntimeError(f"{label} has not completed: {status(user, label)}")
    if destination.exists():
        shutil.rmtree(destination)  # only this script's earlier download
    destination.mkdir(parents=True)
    kaggle._kaggle("kernels", "output", f"{user}/{kaggle._title(label)}", "-p", str(destination),
                   "--file-pattern", r"(followup/ablation/[^/]+[.]json|plan[.]json|[^/]+[.]log)$", "--page-size", "200")


def dry_collect(user: str, digest: str) -> None:
    destination = WORK / "downloads" / DRY
    fetch(user, DRY, destination)
    code = sha256_file(HERE / "ablation_fit.py")
    timings = {}
    for variant in DRY_VARIANTS:
        found = list(destination.rglob(f"followup/ablation/{variant}.json"))
        if len(found) != 1:
            raise RuntimeError(f"dry run: expected one {variant}.json, found {len(found)}")
        record = json.loads(found[0].read_text())
        p = record["provenance"]
        if not p["dry_run"] or p["code"] != code or p["configuration"] != CONFIGURATION:
            raise RuntimeError(f"{variant}: unexpected provenance {p}")
        if not (0 < record["cv"] < 1) or record["k"] != min(512, record["fold_rank_min"]):
            raise RuntimeError(f"{variant}: unexpected record {record}")
        timings[variant] = {"seconds": record["seconds"], "pca_seconds": record["pca_seconds"],
                            "columns": record["columns"], "c_values": len(record["grid_scores"])}
        print(variant, timings[variant], flush=True)
    write_json(DRY_PASSED, {"sha256": digest, "checked": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "timings": timings})
    print(f"Dry run passed for bundle {digest[:12]}", flush=True)


def collect(user: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for label, variants in zip(JOBS, GROUPS):
        destination = WORK / "downloads" / label
        fetch(user, label, destination)
        for variant in variants:
            found = list(destination.rglob(f"followup/ablation/{variant}.json"))
            if len(found) != 1:
                raise RuntimeError(f"{label}: no result for {variant}; check its Kaggle log")
            record = json.loads(found[0].read_text())
            if record["provenance"]["dry_run"]:
                raise RuntimeError(f"{variant}: dry-run record in a real job")
            shutil.copy2(found[0], RESULTS / found[0].name)
    print(f"Collected {len(list(RESULTS.glob('*.json')))} variant records into {RESULTS}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "dry-run", "dry-collect", "launch", "status", "collect"))
    parser.add_argument("jobs", nargs="*", choices=(*JOBS, DRY))
    args = parser.parse_args()
    if args.command == "prepare":
        digest = prepare()
        for label in (DRY, *JOBS):
            folder = kernel_directory("offline-preview", label, plan_for(label), digest)
            check_cpu_only(folder, plan_for(label))
        return
    user = kaggle._username()
    if args.command == "status":
        for label in args.jobs or (DRY, *JOBS):
            print(label, status(user, label), flush=True)
        return
    if args.command == "dry-collect":
        dry_collect(user, digest_on_disk()["sha256"])
        return
    if args.command == "collect":
        collect(user)
        return
    record = digest_on_disk()
    upload(user, record)
    for label in args.jobs or ((DRY,) if args.command == "dry-run" else JOBS):
        push(user, label, record["sha256"])


if __name__ == "__main__":
    main()
