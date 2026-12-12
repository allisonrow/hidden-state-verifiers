"""Modal entry point for the frozen collection jobs (Qwen3-4B and Qwen3-1.7B non-thinking).

One call runs a list of jobs in order on one GPU (see ``runner.py``). The
launch may spend at most ``--budget-dollars``: the entry point turns that
into a fixed time after which no new problem starts and a hard stop for
everything, priced at Modal's list rates plus a margin.
"""

import json
import time
import uuid
from pathlib import Path

import modal

from modal_runner.runner import DEFAULT_ORDER, JOBS, load_job, plan_schedule, run_launch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path("/opt/dls")
RCLONE = "rclone-v1.75.2-linux-amd64.zip"
# Overlapped jobs run the generation engine, a state pass, hashing, and eight
# Drive copies at once, so the worker reserves 8 cores and 32 GiB instead of
# 4 cores and 16 GiB. The extra costs about $0.30 an hour.
CPU_CORES = 8.0
MEMORY_MIB = 32768
# Downloaded into the image at build time, before any GPU is attached, so no
# GPU process waits on Hugging Face for these weights.
BAKED_MODELS = (("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
                ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"))
# Modal list prices used for the budget, per hour (https://modal.com/pricing).
GPU_DOLLARS_PER_HOUR = {"A100": 2.19, "A100-80GB": 2.69, "L4": 0.74, "H100": 4.29}
CPU_CORE_DOLLARS_PER_HOUR = 0.0472
MEMORY_GIB_DOLLARS_PER_HOUR = 0.0080
# Covers CPU use above the reservation and rounding in Modal's billing.
PRICE_MARGIN = 1.10

app = modal.App("dls-4b-collection")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1", "libglib2.0-0")
    .add_local_file(ROOT / "requirements-gpu.txt", f"{RUNTIME}/requirements-gpu.txt", copy=True)
    .run_commands(f"python -m pip install vllm==0.29.0 -r {RUNTIME}/requirements-gpu.txt")
    .run_commands(*(f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{model}', revision='{revision}')\"" for model, revision in BAKED_MODELS))
    .add_local_file(ROOT / "pyproject.toml", f"{RUNTIME}/pyproject.toml", copy=True)
    .add_local_dir(ROOT / "src", f"{RUNTIME}/src", copy=True,
                   ignore=["**/__pycache__/**", "**/*.pyc", "**/*.egg-info/**"])
    .run_commands(f"python -m pip install -e {RUNTIME}")
    .env({"PYTHONPATH": str(RUNTIME)})
    .add_local_file(ROOT / "modal_runner/runner.py", f"{RUNTIME}/modal_runner/runner.py")
    .add_local_file(ROOT / "modal_runner/__init__.py", f"{RUNTIME}/modal_runner/__init__.py")
    .add_local_file(ROOT / "modal_runner/session.py", f"{RUNTIME}/modal_runner/session.py")
    .add_local_file(ROOT / ".tools/rclone" / RCLONE, f"{RUNTIME}/{RCLONE}")
)


collect = app.function(
    name="collect",
    image=image,
    include_source=False,
    secrets=[modal.Secret.from_name("dls-project-drive", required_keys=["DLS_RCLONE_CONFIG_B64"])],
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    timeout=1800,
    scaledown_window=5,
)(run_launch)


def dollars_per_hour(gpu: str) -> float:
    list_price = (GPU_DOLLARS_PER_HOUR[gpu] + CPU_CORES * CPU_CORE_DOLLARS_PER_HOUR
                  + MEMORY_MIB / 1024 * MEMORY_GIB_DOLLARS_PER_HOUR)
    return list_price * PRICE_MARGIN


@app.local_entrypoint()
def main(jobs: str = ",".join(DEFAULT_ORDER), gpu: str = "A100", dry_run: bool = False,
         budget_dollars: float = 0.0):
    names = [name.strip() for name in jobs.split(",") if name.strip()]
    unknown = [name for name in names if name not in JOBS]
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"Give distinct jobs from {', '.join(JOBS)}")
    if gpu not in GPU_DOLLARS_PER_HOUR:
        raise ValueError(f"Choose a GPU from {', '.join(GPU_DOLLARS_PER_HOUR)}")
    payloads = []
    for name in names:
        payload, plan = load_job(name)
        payloads.append(payload)
        print(f"{name}: {plan['run_id']}, {len(plan['problems'])} problems, cap "
              f"{plan['generation']['max_new_tokens']}")
    if dry_run:
        report = collect.with_options(cpu=(1.0, 2.0), memory=(4096, 6144), timeout=900).remote(payloads, "", {})
        print(json.dumps(report, indent=2))
        return
    rate = dollars_per_hour(gpu)
    schedule = dict(plan_schedule(budget_dollars, rate), launch_id=uuid.uuid4().hex[:8])
    # A backstop only: the worker stops itself at hard_stop_at, also after a restart.
    timeout = int(schedule["hard_stop_at"] - time.time()) + 600
    print(f"Launch {schedule['launch_id']} on {gpu} at ${rate:.2f}/hour including a {PRICE_MARGIN - 1:.0%} margin: "
          f"no new problems after {time.strftime('%H:%M UTC', time.gmtime(schedule['stop_at']))}, "
          f"everything ends by {time.strftime('%H:%M UTC', time.gmtime(schedule['hard_stop_at']))}")
    report = collect.with_options(gpu=gpu, timeout=timeout).remote(payloads, gpu, schedule)
    print(json.dumps(report, indent=2))
