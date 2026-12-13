"""Build the systems-benchmark input from saved generation records (no labels).

Exploratory follow-up (December 12, 2026). Takes the first six MATH and first six ZebraLogic
problems of the 70-problem equal-budget panel (by frozen order position) and, for each, the
Qwen3-4B thinking-mode request (prompt token IDs, seed, sampling settings) and the first eight
non-thinking requests, with the saved candidates' generated token IDs for timing the
hidden-state pass. The benchmark regenerates with the same prompts, seeds, and settings.

  .venv/bin/python -B <this file>
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[2]  # the release root
HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "bench-inputs.json.gz"
PER_BENCHMARK = 6
THINKING_RUN = "main-qwen3-4b-thinking-panel-v1"
NONTHINKING_RUNS = ("main-qwen3-4b-nonthinking-math-test-v1", "main-qwen3-4b-nonthinking-math-test-1-extension-v1",
                    "main-qwen3-4b-nonthinking-math-test-2-extension-v1",
                    "main-qwen3-4b-nonthinking-math-test-3-extension-v1", "main-qwen3-4b-nonthinking-logic-v1",
                    "main-qwen3-4b-nonthinking-logic-extension-v1")


def records(run: str):
    for path in sorted(glob.glob(str(RELEASE / "artifacts/main" / run / "model-run/raw/part-*.jsonl"))):
        for line in open(path):
            yield json.loads(line)


def request(r: dict, keep_generated: bool) -> dict:
    s = r["generation_settings"]
    out = {"solution_id": r["solution_id"], "sample_index": r["sample_index"], "seed": r["seed"],
           "prompt_token_ids": r["prompt_token_ids"], "temperature": s["temperature"], "top_p": s["top_p"],
           "top_k": s["top_k"], "max_tokens": s["max_new_tokens"], "saved_generated_tokens": len(r["generated_token_ids"])}
    if keep_generated:
        out["generated_token_ids"] = r["generated_token_ids"]
    return out


def main() -> None:
    assignments = [json.loads(line) for line in open(RELEASE / "artifacts/main/frozen/assignments.jsonl")]
    panel = sorted((a for a in assignments if a.get("shared_panel")), key=lambda a: (a["domain"], a["order_position"]))
    chosen = [a["problem_id"] for d in ("math", "zebra") for a in [x for x in panel if x["domain"] == d][:PER_BENCHMARK]]
    thinking = {r["problem_id"]: r for r in records(THINKING_RUN) if r["problem_id"] in chosen}
    nonthinking: dict[str, list] = {p: [] for p in chosen}
    model = None
    for run in NONTHINKING_RUNS:
        for r in records(run):
            if r["problem_id"] in nonthinking and r["sample_index"] < 8:
                nonthinking[r["problem_id"]].append(r)
                model = model or (r["model_id"], r["model_revision"], r["model_dtype"])
    problems = []
    for p in chosen:
        cands = sorted(nonthinking[p], key=lambda r: r["sample_index"])
        if len(cands) != 8 or p not in thinking or not thinking[p]["thinking"] or any(c["thinking"] for c in cands):
            raise ValueError(f"{p}: expected one thinking record and eight non-thinking candidates")
        problems.append({"problem_id": p, "domain": cands[0]["domain"], "thinking": request(thinking[p], False),
                         "nonthinking": [request(c, True) for c in cands]})
    value = {"model_id": model[0], "model_revision": model[1], "dtype": model[2],
             "thinking_revision": thinking[chosen[0]]["model_revision"], "problems": problems}
    if value["thinking_revision"] != value["model_revision"]:
        raise ValueError("thinking and non-thinking records used different model revisions")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(OUT, "wb", mtime=0) as handle:
        handle.write(json.dumps(value, sort_keys=True).encode())
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"Wrote {len(problems)} problems to {OUT} (sha256 {digest[:12]}); model {model}")
    for pr in problems:
        print(pr["problem_id"], "thinking tokens", pr["thinking"]["saved_generated_tokens"],
              "candidate tokens", sum(c["saved_generated_tokens"] for c in pr["nonthinking"]))


if __name__ == "__main__":
    main()
