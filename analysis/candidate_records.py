"""Export compact evaluation inputs from the archived run records.

The export contains extracted answers, audited labels, and candidate timings.
The original generation shards and hidden-state archives are needed to refit.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analysis import main_eval, splits, voting
from analysis.common import ANALYSIS, read_jsonl

RECORDS = ANALYSIS / "evaluation/candidates.json.gz"


def export(env: main_eval.Env) -> dict:
    run_ids = dict.fromkeys(
        run for arm in main_eval.ARMS
        for run in (*arm.math_runs, *arm.logic_runs, *arm.matharena_runs, *arm.panel_runs, *arm.thinking_comparator)
    )
    records = {}
    for run_id in run_ids:
        labels = main_eval._sealed_rows(env, run_id)
        capture = main_eval._capture_rows(env, run_id)
        selected = []
        for path in sorted((env.main / run_id / "model-run/raw").glob("part-*.jsonl")):
            for row in read_jsonl(path):
                pid = row["problem_id"]
                if splits.is_training(pid, env.assignments):
                    continue
                sid = row["solution_id"]
                domain = row["domain"]
                cap = capture.get(sid, {})
                selected.append({
                    "solution_id": sid, "problem_id": pid, "sample_index": row["sample_index"],
                    "domain": domain, "source": "matharena" if pid.startswith("matharena:") else domain,
                    "mean_logprob": float(np.mean(row["generation_token_logprobs"])),
                    "generated_tokens": len(row["generated_token_ids"]),
                    "generation_seconds": float(row.get("generation_seconds") or 0.0),
                    "gpu": (row.get("environment") or {}).get("gpu_name", ""),
                    "truncated": bool(row["truncated"]),
                    "payload": voting.final_answer_payload(row["generated_text"], domain, row["thinking"]),
                    "state_pass_seconds": cap.get("state_pass_seconds"),
                    "state_pass_peak_bytes": cap.get("state_pass_peak_gpu_memory_bytes"),
                    "correct": bool(labels[sid]["correct"]), "unparsable": labels[sid]["parse_status"] != "ok",
                })
        if {row["solution_id"] for row in selected} != labels.keys():
            raise ValueError(f"{run_id}: evaluation records differ from the audited labels")
        records[run_id] = selected
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = export(main_eval.Env())
    content = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    main()
