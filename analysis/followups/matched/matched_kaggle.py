"""Prepare, dry-run, launch, and collect the matched refit as private Kaggle CPU sessions.

Same pattern as ../ablation/ablation_kaggle.py. Every session is CPU only
(kernel metadata enable_gpu false, no accelerator flag; `check_cpu_only`
refuses anything else) and private. The bundle holds no answer key, sealed
score, evaluation label, or frozen prediction: only code, locked training
labels, frozen inputs, training records, the evaluation runs' feature records
and archive receipts (for label-free streaming), the evaluation runs' text
features, the token log-probability statistics, and the frozen PCA sizes.

Fit sessions attach the existing private outputs of `prep-*-pooled` (staged
residual matrices, text features, all-subject fold caches) and of the frozen
held-out-subject sessions (their fold caches). Scoring sessions attach the fit
sessions and stream evaluation archives from Drive.

  python -m analysis.followups.matched.matched_kaggle prepare
  python -m analysis.followups.matched.matched_kaggle dry-run
  python -m analysis.followups.matched.matched_kaggle dry-collect
  python -m analysis.followups.matched.matched_kaggle launch 4b
  python -m analysis.followups.matched.matched_kaggle score 4b
  python -m analysis.followups.matched.matched_kaggle status
  python -m analysis.followups.matched.matched_kaggle collect 4b
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path


from analysis import kaggle_analysis as kaggle, main_eval, splits  # noqa: E402
from analysis.common import ANALYSIS, MAIN, ROOT, TRAIN_LABELS, sha256_file, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = ROOT / "artifacts/kaggle/matched"
RESULTS = ANALYSIS / "followup/matched"
STATS = ANALYSIS / "followup/text-control/logprob-stats"
DATASET = "dls-matched-bundle"
FIT_MODULE = "followup_matched.matched_fit"
SCORE_MODULE = "followup_matched.matched_score"
REMOTE = "artifacts/analysis/followup/matched"
SCRATCH = "/kaggle/temp/matched-scratch"
SCORER_PACKAGES = ["math-verify==0.9.0", "latex2sympy2_extended==1.11.0", "antlr4-python3-runtime==4.13.2",
                   "sympy==1.14.0"]
SHORT = {"algebra": "alg", "counting_and_probability": "cnt", "geometry": "geo", "intermediate_algebra": "ialg",
         "number_theory": "nt", "prealgebra": "pre", "precalculus": "pcalc"}
MODELS = {
    "4b": {"config": "qwen3-4b-nonthinking-pooled", "arm": 0, "prep": "prep-4b-pooled", "holdout": "holdout-4b-pooled"},
    "17b": {"config": "qwen3-1.7b-nonthinking-pooled", "arm": 1, "prep": "prep-17b-pooled",
            "holdout": "holdout-17b-pooled"},
}
GROUPS = (
    ("all-subjects", "held-out-precalculus"),
    ("held-out-algebra", "held-out-prealgebra"),
    ("held-out-counting_and_probability", "held-out-geometry"),
    ("held-out-intermediate_algebra", "held-out-number_theory"),
)
# The reported refit uses Qwen3-4B.
LAUNCHABLE = ("4b",)
DRY = "matched-4b-dry"
DRY_PARTITIONS = ("all-subjects", "held-out-precalculus")
# The scoring check can reuse the dry-run fits after a failed storage check.
DRY_SCORE = "matched-4b-dry-score"
DRY_PASSED = WORK / "dry-run-passed.json"


def fit_jobs(model: str) -> tuple[str, ...]:
    return tuple(f"matched-{model}-{i}" for i in range(1, len(GROUPS) + 1))


def score_job(model: str) -> str:
    return f"matched-{model}-score"


def all_jobs() -> tuple[str, ...]:
    return (DRY, DRY_SCORE, *(j for m in MODELS for j in (*fit_jobs(m), score_job(m))))


def own_files() -> dict[str, Path]:
    files = {f"followup_matched/{name}": HERE / name
             for name in ("__init__.py", "matched_fit.py", "matched_score.py", "frozen-settings.json")}
    runs = set()
    for spec in MODELS.values():
        arm = main_eval.ARMS[spec["arm"]]
        runs |= set(splits.CONFIGURATIONS[spec["config"]]) | set(arm.math_runs) | set(arm.logic_runs)
        for run in (*arm.math_runs, *arm.logic_runs):
            files[f"followup_matched/eval-text/{run}.npz"] = main_eval.TEXT / f"{run}.npz"
    for run in sorted(runs):
        files[f"followup_matched/stats/{run}.npz"] = STATS / f"{run}.npz"
    return files


def inputs() -> list[Path]:
    train_runs, eval_runs = set(), set()
    for spec in MODELS.values():
        arm = main_eval.ARMS[spec["arm"]]
        train_runs |= set(splits.CONFIGURATIONS[spec["config"]])
        eval_runs |= set(arm.math_runs) | set(arm.logic_runs)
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
    for run in sorted(eval_runs):  # label-free records for streaming the evaluation archives
        directory = MAIN / run / "model-run"
        for path in (directory / "features").glob("part-*.jsonl"):
            files.add(path)
            files.add(directory / "transfer-receipts" / "features" / f"{path.stem}.npz.json")
    files.update(ROOT / "scripts/stage3" / name for name in ("followup_fit.py", "ordered_text.py"))
    every = [*files, *own_files().values()]
    if any("sealed" in p.parts or p.name in ("answer-key.jsonl", "eval-labels.json", "predictions.jsonl")
           or p.is_relative_to(ROOT / "artifacts/analysis/labels/eval") for p in every):
        raise ValueError("the bundle would include evaluation labels or frozen predictions")
    missing = [p for p in every if not p.is_file()]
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
    members.update(own_files())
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
        ('relative.parts[0] not in ("training-cv", "math-fits", "features")',
         'relative.parts[0] not in ("training-cv", "math-fits", "features", "followup")'),
        ('    (OUTPUT / "plan.json").write_text',
         '    matched = analysis / "followup" / "matched"\n'
         '    for source in matched.rglob("*"):\n'
         '        if source.is_file() and source.suffix in (".npz", ".json") and source not in RESTORED \\\n'
         '                and "scratch" not in source.parts and "no-extra-text" not in source.parts:\n'
         '            destination = OUTPUT / "followup" / "matched" / source.relative_to(matched)\n'
         '            destination.parent.mkdir(parents=True, exist_ok=True)\n'
         '            shutil.copy2(source, destination)\n'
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


def fit_step(config: str, partitions, dry: bool) -> list:
    return [FIT_MODULE, ["--config", config, "--partitions", *partitions, "--out", f"{REMOTE}/{config}/fits",
                         "--scratch", SCRATCH, *(["--dry-run"] if dry else [])]]


def score_step(config: str, dry: bool) -> list:
    return [SCORE_MODULE, ["--config", config, "--fits", f"{REMOTE}/{config}/fits",
                           "--out", f"{REMOTE}/{config}/scores{'-dry' if dry else ''}.json",
                           *(["--dry-run"] if dry else [])]]


def holdouts(model: str, partitions) -> list[str]:
    return [f"{MODELS[model]['holdout']}-{SHORT[p.removeprefix('held-out-')]}" for p in partitions
            if p.startswith("held-out-")]


def plan_for(label: str) -> dict:
    base = {"fit_workers": 4, "fit_backend": "threading", "env": {"DLS_SOLVER": "batched"}}
    if label == DRY:
        config = MODELS["4b"]["config"]
        return {**base, "inputs": [MODELS["4b"]["prep"], *holdouts("4b", DRY_PARTITIONS), "holdout-4b-pooled-pre"],
                "steps": [fit_step(config, DRY_PARTITIONS, True), score_step(config, True)]}
    if label == DRY_SCORE:
        return {**base, "inputs": [DRY], "steps": [score_step(MODELS["4b"]["config"], True)]}
    for model, spec in MODELS.items():
        if label in fit_jobs(model):
            partitions = GROUPS[fit_jobs(model).index(label)]
            return {**base, "inputs": [spec["prep"], *holdouts(model, partitions)],
                    "steps": [fit_step(spec["config"], partitions, False)]}
        if label == score_job(model):
            return {**base, "inputs": list(fit_jobs(model)), "steps": [score_step(spec["config"], False)]}
    raise ValueError(label)


def kernel_directory(user: str, label: str, plan: dict, digest: str) -> Path:
    title = kaggle._title(label)
    folder = WORK / "kernels" / title
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session.py").write_text(render_session(label, plan, digest))
    write_json(folder / "kernel-metadata.json", {
        "id": f"{user}/{title}", "title": title, "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}", f"{user}/{kaggle.DRIVE_CONFIG_DATASET}"],
        "competition_sources": [], "kernel_sources": [f"{user}/{kaggle._title(name)}" for name in plan["inputs"]],
    })
    return folder


def check_cpu_only(folder: Path, plan: dict) -> None:
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    if meta.get("enable_gpu") is not False or any("tpu" in k.lower() or "accelerator" in k.lower() for k in meta):
        raise RuntimeError(f"{folder.name}: kernel metadata would request an accelerator")
    if "accelerator" in json.dumps(plan).lower():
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
        kaggle._kaggle("datasets", "version", "-p", str(folder), "-m", f"matched {record['sha256'][:12]}")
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
    if not any(label.startswith(f"matched-{m}-") for m in LAUNCHABLE):
        raise RuntimeError(f"{label}: only {', '.join(LAUNCHABLE)} sessions may be pushed")
    if label not in (DRY, DRY_SCORE):
        passed = json.loads(DRY_PASSED.read_text()) if DRY_PASSED.exists() else {}
        part = "scoring" if label.endswith("-score") else "fits"
        same_bundle = passed.get("sha256") == digest
        # December 11: the scorer was fixed after the fits ran; a fit pass carries over only while the bundle's
        # matched_fit.py is byte-identical to the one the fit dry run tested.
        same_fit_code = part == "fits" and passed.get("fit_code") == bundle_member_hash("followup_matched/matched_fit.py")
        if passed.get(part) != "passed" or not (same_bundle or same_fit_code):
            raise RuntimeError(f"No passing CPU dry run of the {part} for this bundle "
                               f"(record: {passed.get(part, 'none')}, bundle {passed.get('sha256', '')[:12]}).")
    plan = plan_for(label)
    pending = [name for name in plan["inputs"] if "COMPLETE" not in status(user, name)]
    if pending:
        raise RuntimeError(f"Input jobs not complete: {', '.join(pending)}")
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
    launches[key] = {"sha256": digest, "pushed": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "steps": plan["steps"]}
    write_json(launches_path, launches)
    print(submission, flush=True)


def fetch(user: str, label: str, destination: Path, require_complete: bool = True) -> None:
    if require_complete and "COMPLETE" not in status(user, label):
        raise RuntimeError(f"{label} has not completed: {status(user, label)}")
    if destination.exists():
        shutil.rmtree(destination)  # only this script's earlier download
    destination.mkdir(parents=True)
    kaggle._kaggle("kernels", "output", f"{user}/{kaggle._title(label)}", "-p", str(destination),
                   "--file-pattern", r"(followup/matched/.+[.](npz|json)|plan[.]json|[^/]+[.]log)$",
                   "--page-size", "200")


def bundle_member_hash(name: str) -> str:
    record = digest_on_disk()
    with zipfile.ZipFile(WORK / "dataset" / record["path"]) as archive:
        return json.loads(archive.read("DLS_Project/bundle-manifest.json"))[name]


def require_session_done(destination: Path) -> None:
    """Kaggle reports COMPLETE even when the session script logged SESSION_FAILED; trust the log."""
    import re
    logs = list(destination.glob("*.log"))
    markers = re.findall(r"SESSION_(DONE|FAILED)", logs[0].read_text()) if len(logs) == 1 else []
    if not markers or markers[-1] != "DONE":
        raise RuntimeError(f"{destination.name}: session log does not end in SESSION_DONE ({markers[-1:] or 'no log'})")


def _record() -> dict:
    return json.loads(DRY_PASSED.read_text()) if DRY_PASSED.exists() else {}


def check_dry_scores(destination: Path) -> str:
    import numpy as np
    found = list(destination.rglob("scores-dry.json"))
    if len(found) != 1:
        return "failed: no scores-dry.json (see the session log)"
    saved = json.loads(found[0].read_text())
    for domain, kinds in (("math", ("held_out", "all")), ("zebra", ("all",))):
        for kind in kinds:
            values = np.array(list(saved["scores"].get(domain, {}).get(kind, {}).values()))
            if not len(values) or not np.isfinite(values).all() or values.std() == 0:
                return f"failed: {domain} {kind} dry scores missing, non-finite, or constant"
            print(f"{domain} {kind}: {len(values)} scored, range {values.min():.2f} to {values.max():.2f}", flush=True)
    return "passed"


def dry_collect(user: str, digest: str) -> None:
    from analysis.followups.matched.matched_fit import load_matched

    destination = WORK / "downloads" / DRY
    fetch(user, DRY, destination, require_complete=False)
    code = sha256_file(HERE / "matched_fit.py")
    timings = {}
    for partition in DRY_PARTITIONS:
        found = list(destination.rglob(f"fits/{partition}.npz"))
        if len(found) != 1:
            raise RuntimeError(f"dry run: expected one {partition}.npz, found {len(found)}")
        model, meta = load_matched(found[0])
        if not meta["dry_run"] or meta["code"] != code or not meta["used_frozen_fold_caches"]:
            raise RuntimeError(f"{partition}: unexpected metadata (dry {meta['dry_run']}, "
                               f"cached {meta['used_frozen_fold_caches']})")
        if not (0 < meta["cv"] < 1):
            raise RuntimeError(f"{partition}: training CV {meta['cv']}")
        timings[partition] = {**meta["seconds"], "k": meta["settings"]["matched"]["k"],
                              "c_values": len(meta["grid_scores"])}
        print(partition, timings[partition], flush=True)
    scoring = check_dry_scores(destination)
    record = {**_record(), "sha256": digest, "fits": "passed", "fit_timings": timings,
              "checked": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    if record.get("scoring") != "passed":
        record["scoring"] = scoring
    write_json(DRY_PASSED, record)
    print(f"Dry run for bundle {digest[:12]}: fits passed; scoring {record['scoring']}", flush=True)


def dry_score_collect(user: str, digest: str) -> None:
    destination = WORK / "downloads" / DRY_SCORE
    fetch(user, DRY_SCORE, destination, require_complete=False)
    require_session_done(destination)
    plans = list(destination.rglob("plan.json"))
    ran_on = json.loads(plans[0].read_text()).get("bundle_sha256") if len(plans) == 1 else None
    if ran_on != digest:
        raise RuntimeError(f"the downloaded dry scoring ran on bundle {str(ran_on)[:12]}, not {digest[:12]}; "
                           "wait for the new version to finish")
    record = _record()
    if record.get("fits") != "passed" or record.get("fit_code") != bundle_member_hash("followup_matched/matched_fit.py"):
        raise RuntimeError("no passed fit dry run for this bundle's matched_fit.py")
    if record.get("sha256") != digest:
        record["scoring_history"] = [*record.get("scoring_history", []),
                                     {"bundle": record.get("sha256"), "scoring": record.get("scoring")}]
        record["sha256"] = digest
    record["scoring"] = check_dry_scores(destination)
    record["scoring_checked"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    write_json(DRY_PASSED, record)
    print(f"Dry scoring for bundle {digest[:12]}: {record['scoring']}", flush=True)


def collect(user: str, model: str) -> None:
    out = RESULTS / MODELS[model]["config"]
    out.mkdir(parents=True, exist_ok=True)
    for label in (*fit_jobs(model), score_job(model)):
        destination = WORK / "downloads" / label
        fetch(user, label, destination)
        require_session_done(destination)
        for p in destination.rglob("followup/matched/*/fits/*.npz"):
            shutil.copy2(p, out / p.name)
        for p in destination.rglob("followup/matched/*/scores.json"):
            shutil.copy2(p, out / "scores.json")
    print(f"Collected into {out}: {sorted(p.name for p in out.iterdir())}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "dry-run", "dry-collect", "dry-score", "dry-score-collect",
                                            "launch", "score", "status", "collect"))
    parser.add_argument("model", nargs="?", choices=sorted(MODELS))
    args = parser.parse_args()
    if args.command == "prepare":
        digest = prepare()
        for label in all_jobs():
            folder = kernel_directory("offline-preview", label, plan_for(label), digest)
            check_cpu_only(folder, plan_for(label))
        return
    if args.command in ("launch", "score", "collect") and not args.model:
        parser.error(f"{args.command} needs a model: {', '.join(LAUNCHABLE)}")
    if args.command in ("launch", "score") and args.model not in LAUNCHABLE:
        parser.error(f"only {', '.join(LAUNCHABLE)} may be launched")
    user = kaggle._username()
    if args.command == "status":
        for label in all_jobs():
            print(label, status(user, label), flush=True)
        return
    if args.command == "dry-collect":
        dry_collect(user, digest_on_disk()["sha256"])
        return
    if args.command == "dry-score-collect":
        dry_score_collect(user, digest_on_disk()["sha256"])
        return
    if args.command == "collect":
        collect(user, args.model)
        return
    record = digest_on_disk()
    upload(user, record)
    labels = {"dry-run": (DRY,), "dry-score": (DRY_SCORE,), "launch": fit_jobs(args.model) if args.model else (),
              "score": (score_job(args.model),) if args.model else ()}[args.command]
    for label in labels:
        push(user, label, record["sha256"])


if __name__ == "__main__":
    main()
