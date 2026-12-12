"""Combine archived session accounting into the manuscript's compute totals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.common import ANALYSIS, write_json

INPUTS = ANALYSIS / "followup/compute"


def totals(base: dict, late: dict) -> dict:
    pilot = base["pilot_colab_t4"]
    cost = base["modal"]
    followup_hours = {name: sum(sessions.values()) / 3600 for name, sessions in late.items()}
    kaggle_cpu = sum(base[group]["session_wall_h"] for group in (
        "verifier_kaggle_cpu", "followup_kaggle_cpu", "dry_runs_kaggle_cpu",
    ))
    t4 = sum(base[group]["allocated_t4_gpu_h"] for group in (
        "main_kaggle_t4", "pilot_kaggle_t4", "verifier_kaggle_t4",
    ))
    t4 += (pilot["stage2_1.7b_session_wall_h"] + pilot["per_solution_stage1"]["generation_h"]
           + sum(base["colab_matharena_v1_excluded"]["t4_session_s"]) / 3600
           + 2 * base["main_kaggle_t4"]["cancelled_s4_first_attempt_wall_h"])
    return {
        "main_study_kaggle_t4_gpu_hours": base["main_kaggle_t4"]["allocated_t4_gpu_h"],
        "t4_gpu_hours_approx": t4,
        "modal_a100_gpu_hours": cost["a100_worker_h"],
        "modal_l4_gpu_hours": cost["l4_worker_h"],
        "modal_estimated_usd": cost["usd_est_total"],
        "kaggle_cpu_session_hours": kaggle_cpu + followup_hours["ablation"] + followup_hours["matched"],
        "local_logged_hours_lower_bound": base["mac"]["logged_total_h"] + followup_hours["local_text_controls"],
        "late_followup_hours": followup_hours,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads((INPUTS / "compute-totals.json").read_text())
    late = json.loads((INPUTS / "late-session-seconds.json").read_text())
    write_json(args.out, totals(base, late))


if __name__ == "__main__":
    main()
