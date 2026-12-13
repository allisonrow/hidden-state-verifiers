"""Prepare, dry-run, launch, and collect the T4 systems benchmark on Kaggle.

Exploratory follow-up (December 12, 2026), run on Kaggle only; a CPU dry run had to pass before any GPU session. The bundle holds bench.py and the label-free request file.
The dry run is a CPU session that installs vLLM 0.29.0 from the study's cached wheels, runs the vLLM
stage with a stand-in engine, and runs one real hidden-state forward pass on a short candidate.
`launch` refuses to push the GPU session unless `dry-collect` recorded a pass for this bundle.

  .venv/bin/python -B <this file> prepare
  .venv/bin/python -B <this file> dry-run
  .venv/bin/python -B <this file> dry-collect
  .venv/bin/python -B <this file> launch
  .venv/bin/python -B <this file> status
  .venv/bin/python -B <this file> collect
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
DATASET = "dls-bench-bundle"
WHEELS_KERNEL = "dls-vllm-wheels-0-29-0"
INPUTS = HERE / "data" / "bench-inputs.json.gz"
DRY_PASSED = WORK / "dry-run-passed.json"
LAUNCHES = WORK / "launches.json"
# Kaggle unpacks some archive types, so the gzip file travels under a neutral suffix.
BUNDLE_FILES = {"bench.py": HERE / "bench.py", "bench-inputs.gzdata": INPUTS}

SESSION = r'''
import glob, json, os, shutil, subprocess, sys, time
PLAN = json.loads(r"""__PLAN__""")
started = time.time()
def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise SystemExit(f"missing input {name}")
    return hits[0]
work = "/kaggle/working"
out = os.path.join(work, "out")
os.makedirs(out, exist_ok=True)
wheels = sorted(glob.glob("/kaggle/input/**/wheels-vllm-0.29.0", recursive=True))
t = time.time()
how = "network"
if wheels and subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", wheels[0],
                              "vllm==0.29.0"]).returncode == 0:
    how = "cached wheels"
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==0.29.0"], check=True)
print(f"INSTALLED vllm from {how} in {time.time() - t:.0f} s", flush=True)
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi"], check=False)
codes = {}
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
with open(os.path.join(work, "run.log"), "w") as log:
    for stage in PLAN["stages"]:
        if time.time() - started > PLAN["deadline_seconds"]:
            codes[stage] = "skipped for deadline"
            continue
        args = [sys.executable, "-u", find("bench.py"), stage, "--inputs", find("bench-inputs.gzdata"), "--out", out,
                *(["--dry-run"] if PLAN["dry_run"] else [])]
        print("RUN", " ".join(args), flush=True)
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        codes[stage] = process.wait()
json.dump({**PLAN, "install": how, "exit_codes": codes, "session_seconds": round(time.time() - started)},
          open(os.path.join(work, "plan.json"), "w"), indent=2)
print("EXIT", codes, flush=True)
sys.exit(0 if all(c == 0 for c in codes.values()) else 1)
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


def prepare() -> str:
    folder = WORK / "dataset"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name, source in BUNDLE_FILES.items():
        shutil.copy2(source, folder / name)
    manifest = {name: sha256(folder / name) for name in sorted(BUNDLE_FILES)}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    write_json(WORK / "bundle.json", {"sha256": digest, "files": manifest})
    for label in ("bench-dry", "bench-1"):  # render offline to catch template errors early
        compile(render(label, digest), label, "exec")
    print(f"Prepared bundle {digest[:12]}: {manifest}", flush=True)
    return digest


def plan_for(label: str, digest: str, reference=None) -> dict:
    return {"label": label, "bundle_sha256": digest, "dry_run": label == "bench-dry",
            "stages": ["vllm", "hidden"], "deadline_seconds": 11 * 3600}


def render(label: str, digest: str, reference=None) -> str:
    return SESSION.replace("__PLAN__", json.dumps(plan_for(label, digest)))


def title(label: str) -> str:
    return f"dls-{label}"


def kernel_folder(user: str, label: str, digest: str, reference) -> Path:
    folder = WORK / "kernels" / title(label)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "session.py").write_text(render(label, digest, reference))
    gpu = label != "bench-dry"
    sources = [f"{user}/{WHEELS_KERNEL}"]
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
    if label != "bench-dry":
        passed = json.loads(DRY_PASSED.read_text()) if DRY_PASSED.exists() else {}
        if passed.get("sha256") != digest:
            raise RuntimeError("No passing CPU dry run for this bundle: run dry-run, then dry-collect.")
    if "COMPLETE" not in kaggle._kaggle("kernels", "status", f"{user}/{WHEELS_KERNEL}", check=False):
        raise RuntimeError(f"the wheel cache {WHEELS_KERNEL} is not complete")
    launches = json.loads(LAUNCHES.read_text()) if LAUNCHES.exists() else {}
    if launches.get(label, {}).get("sha256") == digest:
        print(f"{label} was already pushed for this bundle: {status(user, label)}", flush=True)
        return
    folder = kernel_folder(user, label, digest, None)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    if not meta["is_private"] or meta["enable_gpu"] != (label != "bench-dry"):
        raise RuntimeError("kernel metadata is not as intended")
    command = ["kernels", "push", "-p", str(folder)]
    if label != "bench-dry":
        command += ["--accelerator", "NvidiaTeslaT4"]
    result = kaggle._kaggle(*command)
    if "error" in result.lower():
        raise RuntimeError(result)
    launches[label] = {"sha256": digest, "pushed": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "gpu": label != "bench-dry"}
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
    destination = fetch(user, "bench-dry")
    plan = json.loads(next(destination.rglob("plan.json")).read_text())
    rows = [json.loads(line) for line in next(destination.rglob("out/bench-results.jsonl")).open()]
    measures = [r["measure"] for r in rows]
    problems = []
    if plan.get("exit_codes") != {"vllm": 0, "hidden": 0}:
        problems.append(f"exit codes {plan.get('exit_codes')}")
    if plan.get("bundle_sha256") != record["sha256"]:
        problems.append("dry run used another bundle")
    for needed in ("engine_start", "warmup", "latency_thinking_single", "latency_nonthinking_eight",
                   "throughput_nonthinking_all", "throughput_thinking_all", "vllm_stage_done", "hidden_load",
                   "hidden_pass_eight"):
        if needed not in measures:
            problems.append(f"missing measure {needed}")
    hidden = [r for r in rows if r["measure"] == "hidden_pass_eight"]
    if hidden and not all(x["finite"] and x["layers"] == 37 for x in hidden[0]["per_request"]):
        problems.append("hidden pass did not return 37 finite hidden-state layers")
    if any(r.get("vllm") not in (None, "0.29.0") for r in rows):
        problems.append("wrong vLLM version")
    if problems:
        raise RuntimeError("Dry run failed:\n" + "\n".join(problems))
    write_json(DRY_PASSED, {"sha256": record["sha256"], "checked": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                            "install": plan.get("install"), "session_seconds": plan.get("session_seconds")})
    print(f"Dry run passed for bundle {record['sha256'][:12]} (vLLM from {plan.get('install')})", flush=True)


def collect(user: str, label: str) -> None:
    destination = fetch(user, label)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ("out/bench-results.jsonl", "plan.json"):
        found = list(destination.rglob(name))
        if found:
            shutil.copy2(found[0], RESULTS / f"{label}-{Path(name).name}")
    print(json.loads((RESULTS / f"{label}-plan.json").read_text()).get("exit_codes"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "dry-run", "dry-collect", "launch", "status", "collect"))
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
        return
    user = kaggle._username()
    label = "bench-dry" if args.command in ("dry-run", "dry-collect") else "bench-1"
    if args.command == "status":
        for name in ("bench-dry", "bench-1"):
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
