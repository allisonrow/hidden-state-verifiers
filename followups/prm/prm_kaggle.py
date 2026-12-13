"""Prepare, dry-run, launch, and collect the process-reward-model scoring on Kaggle.

Exploratory follow-up (December 12, 2026), run on Kaggle only; a CPU dry run had to pass before any GPU session. The bundle holds only the scoring script, the label-free
candidate texts, and the dry-run ID list. The dry run is a CPU session (bf16) on a few candidates;
`launch` refuses to push a GPU session unless `dry-collect` has recorded a passing dry run for
this exact bundle. GPU sessions score the dry-run candidates first and stop if any reward is not
finite or differs from the CPU dry run by more than 0.05.

  .venv/bin/python -B <this file> prepare
  .venv/bin/python -B <this file> dry-run          # CPU session
  .venv/bin/python -B <this file> dry-collect      # checks it and records the pass
  .venv/bin/python -B <this file> launch           # GPU session 1 (2x T4)
  .venv/bin/python -B <this file> launch --session 2   # continues from session 1's output
  .venv/bin/python -B <this file> status
  .venv/bin/python -B <this file> collect --session N
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[2]  # the release root
sys.path.insert(0, str(RELEASE))

from analysis import kaggle_analysis as kaggle  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = HERE / "kaggle"
RESULTS = HERE / "outputs"
DATASET = "dls-prm-bundle"
MODEL = "Qwen/Qwen2.5-Math-PRM-7B"
REVISION = "0610740060112df12585d00a1c5f4624d2f59051"
INPUTS = HERE / "data" / "prm-inputs.jsonl.gz"
DRY_IDS = HERE / "data" / "dry-ids.txt"
DRY_PASSED = WORK / "dry-run-passed.json"
LAUNCHES = WORK / "launches.json"
# Kaggle unpacks some archive types, so the gzip file travels under a neutral suffix.
BUNDLE_FILES = {"prm_score.py": HERE / "prm_score.py", "prm-inputs.gzdata": INPUTS, "dry-ids.txt": DRY_IDS}

SESSION = r'''
import glob, json, os, shutil, subprocess, sys, time
PLAN = json.loads(r"""__PLAN__""")
started = time.time()
def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"missing input {name}")
    return hits
work = "/kaggle/working"
out = os.path.join(work, "out")
os.makedirs(out, exist_ok=True)
script = find("prm_score.py")[0]
args = [sys.executable, "-u", script, "--inputs", find("prm-inputs.gzdata")[0], "--out", out,
        "--model", PLAN["model"], "--revision", PLAN["revision"], *PLAN["args"]]
if PLAN.get("only"):
    args += ["--only", find("dry-ids.txt")[0]]
if PLAN.get("reference"):
    ref = os.path.join(work, "check-reference.jsonl")
    open(ref, "w").write("".join(json.dumps(r) + "\n" for r in PLAN["reference"]))
    args += ["--check-ids", find("dry-ids.txt")[0], "--check-reference", ref]
if PLAN.get("resume_from"):
    previous = [p for p in glob.glob("/kaggle/input/**/out/prm-scores.jsonl", recursive=True)]
    if not previous:
        raise SystemExit("resume requested but no earlier prm-scores.jsonl is attached")
    args += ["--resume", *previous]
if PLAN.get("packages"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PLAN["packages"]], check=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi"], check=False)
print("RUN", " ".join(args), flush=True)
with open(os.path.join(work, "run.log"), "w") as log:
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="", flush=True)
        log.write(line)
    code = process.wait()
json.dump({**{k: v for k, v in PLAN.items() if k != "reference"}, "exit_code": code,
           "session_seconds": round(time.time() - started)}, open(os.path.join(work, "plan.json"), "w"), indent=2)
print("EXIT", code, flush=True)
sys.exit(code)
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def choose_dry_ids() -> list[str]:
    """Six fixed candidates: one long enough to be trimmed, both benchmarks, both models."""

    rows = [json.loads(line) for line in gzip.open(INPUTS, "rt")]
    by_id = sorted(rows, key=lambda r: r["solution_id"])

    def first(pred):
        return next(r["solution_id"] for r in by_id if pred(r))

    return [
        first(lambda r: "4b" in r["run_id"] and r["domain"] == "math" and r["generated_tokens"] > 5000),
        first(lambda r: "4b" in r["run_id"] and r["domain"] == "math" and 400 < r["generated_tokens"] < 900),
        first(lambda r: "4b" in r["run_id"] and r["domain"] == "zebra" and 600 < r["generated_tokens"] < 1500),
        first(lambda r: "1.7b" in r["run_id"] and r["domain"] == "math" and 400 < r["generated_tokens"] < 900),
        first(lambda r: "1.7b" in r["run_id"] and r["domain"] == "zebra"),
        first(lambda r: "1.7b" in r["run_id"] and r["domain"] == "math" and r["generated_tokens"] < 300),
    ]


def prepare() -> str:
    DRY_IDS.write_text("\n".join(choose_dry_ids()) + "\n")
    folder = WORK / "dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name, source in BUNDLE_FILES.items():
        shutil.copy2(source, folder / name)
    manifest = {name: sha256(folder / name) for name in sorted(BUNDLE_FILES)}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    write_json(WORK / "bundle.json", {"sha256": digest, "files": manifest})
    for label in ("prm-dry", "prm-1", "prm-2"):  # render offline to catch template errors early
        compile(render(label, digest, reference=[] if label != "prm-dry" else None), label, "exec")
    print(f"Prepared bundle {digest[:12]}: {manifest}", flush=True)
    return digest


def plan_for(label: str, digest: str, reference) -> dict:
    plan = {"label": label, "bundle_sha256": digest, "model": MODEL, "revision": REVISION,
            "packages": ["transformers>=4.51,<5"]}  # the model's remote code needs Transformers 4.x
    if label == "prm-dry":
        plan.update(only=True, args=["--device-map", "cpu", "--dtype", "bfloat16", "--token-budget", "4096",
                                     "--deadline-seconds", "39600"])
    else:
        session = int(label.split("-")[1])
        plan.update(args=["--device-map", "auto", "--dtype", "float16", "--token-budget", "16384",
                          "--deadline-seconds", str(11 * 3600)],
                    reference=reference, resume_from=(f"prm-{session - 1}" if session > 1 else None))
    return plan


def render(label: str, digest: str, reference=None) -> str:
    return SESSION.replace("__PLAN__", json.dumps(plan_for(label, digest, reference)))


def title(label: str) -> str:
    return f"dls-{label}"


def kernel_folder(user: str, label: str, digest: str, reference) -> Path:
    folder = WORK / "kernels" / title(label)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session.py").write_text(render(label, digest, reference))
    gpu = label != "prm-dry"
    plan = plan_for(label, digest, reference)
    sources = [f"{user}/{title(plan['resume_from'])}"] if plan.get("resume_from") else []
    write_json(folder / "kernel-metadata.json", {
        "id": f"{user}/{title(label)}", "title": title(label), "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}"], "competition_sources": [], "kernel_sources": sources})
    return folder


def bundle_record() -> dict:
    record = json.loads((WORK / "bundle.json").read_text())
    for name, digest in record["files"].items():
        if sha256(WORK / "dataset" / name) != digest:
            raise RuntimeError(f"{name} changed since prepare; rerun prepare")
    return record


def upload(user: str, record: dict) -> None:
    folder = WORK / "dataset"
    dataset = f"{user}/{DATASET}"
    write_json(folder / "dataset-metadata.json", {"title": DATASET, "id": dataset, "licenses": [{"name": "other"}]})
    marker = f"bundle {record['sha256'][:12]}"
    status = kaggle._kaggle("datasets", "status", dataset, check=False).lower()
    if "ready" in status:
        versions = kaggle._kaggle("datasets", "files", dataset, check=False)
        if all(name in versions for name in record["files"]) and (WORK / "uploaded.txt").exists() \
                and (WORK / "uploaded.txt").read_text().strip() == record["sha256"]:
            return
        kaggle._kaggle("datasets", "version", "-p", str(folder), "-m", marker)
    else:
        kaggle._kaggle("datasets", "create", "-p", str(folder))  # private by default
    for _ in range(90):
        if "ready" in kaggle._kaggle("datasets", "status", dataset, check=False).lower():
            (WORK / "uploaded.txt").write_text(record["sha256"] + "\n")
            return
        time.sleep(10)
    raise RuntimeError(f"{dataset} was not ready after 15 minutes")


def status(user: str, label: str) -> str:
    return kaggle._kaggle("kernels", "status", f"{user}/{title(label)}", check=False).strip()


def push(user: str, label: str, record: dict) -> None:
    digest = record["sha256"]
    reference = None
    if label != "prm-dry":
        passed = json.loads(DRY_PASSED.read_text()) if DRY_PASSED.exists() else {}
        if passed.get("sha256") != digest:
            raise RuntimeError("No passing CPU dry run for this bundle: run dry-run, then dry-collect.")
        reference = passed["reference"]
        plan = plan_for(label, digest, reference)
        if plan["resume_from"] and "COMPLETE" not in status(user, plan["resume_from"]):
            raise RuntimeError(f"{plan['resume_from']} has not completed")
    launches = json.loads(LAUNCHES.read_text()) if LAUNCHES.exists() else {}
    if launches.get(label, {}).get("sha256") == digest:
        print(f"{label} was already pushed for this bundle: {status(user, label)}", flush=True)
        return
    folder = kernel_folder(user, label, digest, reference)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    if not meta["is_private"] or meta["enable_gpu"] != (label != "prm-dry"):
        raise RuntimeError("kernel metadata is not as intended")
    command = ["kernels", "push", "-p", str(folder)]
    if label != "prm-dry":
        command += ["--accelerator", "NvidiaTeslaT4"]
    result = kaggle._kaggle(*command)
    if "error" in result.lower():
        raise RuntimeError(result)
    launches[label] = {"sha256": digest, "pushed": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "gpu": label != "prm-dry"}
    write_json(LAUNCHES, launches)
    print(result, flush=True)


def fetch(user: str, label: str) -> Path:
    state = status(user, label)
    if "COMPLETE" not in state and "ERROR" not in state:
        raise RuntimeError(f"{label} is not finished: {state}")
    destination = WORK / "downloads" / label
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    kaggle._kaggle("kernels", "output", f"{user}/{title(label)}", "-p", str(destination), "--page-size", "200")
    return destination


def dry_collect(user: str, record: dict) -> None:
    destination = fetch(user, "prm-dry")
    status_file = next(destination.rglob("out/status.json"))
    state = json.loads(status_file.read_text())
    scores = [json.loads(line) for line in next(destination.rglob("out/prm-scores.jsonl")).open()]
    wanted = DRY_IDS.read_text().split()
    problems = []
    if not state.get("complete"):
        problems.append(f"status not complete: {state}")
    if state.get("code_sha256") != record["files"]["prm_score.py"]:
        problems.append("code hash differs from the bundle")
    if state.get("inputs_sha256") != record["files"]["prm-inputs.gzdata"]:
        problems.append("inputs hash differs from the bundle")
    if state.get("revision") != REVISION:
        problems.append(f"revision {state.get('revision')} is not the pinned one")
    if sorted(s["solution_id"] for s in scores) != sorted(wanted):
        problems.append("dry run did not score exactly the dry-run IDs")
    for s in scores:
        if len(s["step_rewards"]) != s["steps"] - s["dropped_steps"] or not all(0 <= x <= 1 for x in s["step_rewards"]):
            problems.append(f"{s['solution_id']}: bad rewards")
    if not any(s["dropped_steps"] for s in scores):
        problems.append("no dry-run candidate exercised the trimming path")
    if problems:
        raise RuntimeError("Dry run failed:\n" + "\n".join(problems))
    reference = [{"solution_id": s["solution_id"], "min_reward": s["min_reward"]} for s in scores]
    write_json(DRY_PASSED, {"sha256": record["sha256"], "checked": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                            "reference": reference, "environment": {k: state.get(k) for k in
                                                                     ("python", "torch", "transformers", "max_length",
                                                                      "step_token_id", "seconds", "tokens_this_session")}})
    for s in scores:
        print(s["solution_id"], s["tokens"], s["steps"], s["dropped_steps"], s["min_reward"], flush=True)
    print(f"Dry run passed for bundle {record['sha256'][:12]}", flush=True)


def collect(user: str, label: str) -> None:
    destination = fetch(user, label)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ("prm-scores.jsonl", "status.json"):
        found = list(destination.rglob(f"out/{name}"))
        if found:
            shutil.copy2(found[0], RESULTS / f"{label}-{name}")
    state = json.loads((RESULTS / f"{label}-status.json").read_text()) if (RESULTS / f"{label}-status.json").exists() else {}
    print(json.dumps({k: state.get(k) for k in ("complete", "scored_total", "of", "stopped_for_deadline", "error",
                                                 "seconds", "dtype", "transformers")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "dry-run", "dry-collect", "launch", "status", "collect"))
    parser.add_argument("--session", type=int, default=1)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
        return
    user = kaggle._username()
    label = "prm-dry" if args.command in ("dry-run", "dry-collect") else f"prm-{args.session}"
    if args.command == "status":
        for name in ("prm-dry", "prm-1", "prm-2", "prm-3"):
            print(name, status(user, name), flush=True)
        return
    record = bundle_record()
    if args.command == "dry-collect":
        dry_collect(user, record)
    elif args.command == "collect":
        collect(user, label)
    else:
        upload(user, record)
        push(user, label, record)


if __name__ == "__main__":
    main()
