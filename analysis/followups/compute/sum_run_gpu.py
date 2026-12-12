"""Sum measured GPU time per collection run from the saved records.

Read-only. Reads raw and capture JSONL and generation summaries under
artifacts/{main,stage1,stage2}; reads no label or score file. Writes
run-gpu-totals.json next to this script.

Per run it reports, by GPU name:
  - solutions, generated tokens, prompt tokens
  - sum of per-solution generation_seconds (engine time split by tokens)
  - sum of per-solution state_pass_seconds from the capture records
and, where present, the engine_seconds and wall_seconds of the
generation summaries (one per GPU group).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from analysis.common import ANALYSIS, ROOT as PROJECT

ROOT = PROJECT / "artifacts"
OUT = ANALYSIS / "followup/compute" / "run-gpu-totals.json"


def rows(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def run_dirs():
    for stage in ("stage1", "stage2", "main"):
        for d in sorted((ROOT / stage).iterdir()):
            mr = d / "model-run"
            if (mr / "raw").is_dir():
                yield stage, d.name, mr


def summarize(mr: Path) -> dict:
    by_gpu = defaultdict(lambda: defaultdict(float))
    gpu_of = {}
    for p in sorted((mr / "raw").glob("part-*.jsonl")):
        for r in rows(p):
            gpu = (r.get("environment") or {}).get("gpu_name") or "unknown"
            g = by_gpu[gpu]
            g["solutions"] += 1
            g["generated_tokens"] += len(r.get("generated_token_ids") or [])
            g["prompt_tokens"] += len(r.get("prompt_token_ids") or [])
            g["generation_seconds"] += float(r.get("generation_seconds") or 0.0)
            if r.get("generation_seconds") is None:
                g["missing_generation_seconds"] += 1
            g["truncated"] += bool(r.get("truncated"))
            g["thinking"] += bool(r.get("thinking"))
            gpu_of[r["solution_id"]] = gpu
            g.setdefault("_models", set()).add(r.get("model_id"))
    cap = mr / "capture"
    if cap.is_dir():
        for p in sorted(cap.glob("part-*.jsonl")):
            for r in rows(p):
                gpu = gpu_of.get(r["solution_id"], "unknown")
                g = by_gpu[gpu]
                s = r.get("state_pass_seconds")
                if s is None:
                    g["missing_state_pass_seconds"] += 1
                else:
                    g["state_pass_seconds"] += float(s)
                    g["captured_solutions"] += 1
                peak = r.get("state_pass_peak_gpu_memory_bytes")
                if peak:
                    g["peak_state_pass_bytes"] = max(g.get("peak_state_pass_bytes", 0), peak)
    out = {}
    for gpu, g in by_gpu.items():
        models = sorted(m for m in g.pop("_models", set()) if m)
        out[gpu] = {k: (int(v) if float(v).is_integer() else v) for k, v in g.items()}
        out[gpu]["models"] = models
    summaries = []
    gs = mr / "generation-summaries"
    if gs.is_dir():
        for p in sorted(gs.glob("*.json")):
            d = json.loads(p.read_text())
            summaries.append({
                "file": str(p.relative_to(ROOT)),
                "first_chunk_only": d.get("first_chunk_only"),
                "engine_seconds": d.get("engine_seconds"),
                "wall_seconds": d.get("wall_seconds"),
                "generated_tokens": d.get("generated_tokens"),
                "gpu": (d.get("environment") or {}).get("gpu_name"),
            })
    return {"by_gpu": out, "generation_summaries": summaries}


def main():
    result = {}
    for stage, name, mr in run_dirs():
        print(stage, name, file=sys.stderr, flush=True)
        result[f"{stage}/{name}"] = summarize(mr)
    OUT.write_text(json.dumps(result, indent=1, sort_keys=True))
    print("wrote", OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
