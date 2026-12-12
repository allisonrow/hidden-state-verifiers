"""Build the Stage 2 pilot scoring audit set.

Every parse failure, every truncated response, and every response labeled
incorrect is included. Responses labeled correct are sampled with a fixed seed,
stratified by configuration, domain, and scoring path, with a larger share for
answers recovered without the requested tags. The sample is drawn before any
response is read.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 20261124
TAGGED_PER_CELL = 5
RECOVERED_PER_CELL = 12
ROOT = Path("artifacts/stage2")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/audit/stage2-pilot-scoring")
CONFIGS = {
    "1.7B non-thinking": ["stage2-qwen3-1.7b-nonthinking-v1"],
    "4B non-thinking": [
        "stage2-qwen3-4b-nonthinking-screen-v1",
        "stage2-qwen3-4b-nonthinking-expansion-v1",
        "stage2-qwen3-4b-nonthinking-screen-4houses-v1",
        "stage2-qwen3-4b-nonthinking-expansion-4houses-v1",
    ],
    "1.7B thinking": ["stage2-qwen3-1.7b-thinking-screen-v1", "stage2-qwen3-1.7b-thinking-expansion-v1"],
    "4B thinking": ["stage2-qwen3-4b-thinking-screen-v1"],
}

problems = {json.loads(l)["problem_id"]: json.loads(l) for l in open("artifacts/pilot/frozen/problem-list.jsonl")}
answers = {json.loads(l)["problem_id"]: json.loads(l) for l in open("artifacts/pilot/frozen/answer-key.jsonl")}


def path_of(score):
    if score["parse_status"] != "ok":
        return "parse_failure"
    diagnostics = score["format_diagnostics"]
    recovery = diagnostics.get("answer_recovery")
    if recovery in ("untagged_boxed_math_response", "untagged_json_response"):
        return recovery
    return "tagged_compliant" if diagnostics["format_compliant"] else "tagged_noncompliant"


records = []
for config, runs in CONFIGS.items():
    for run in runs:
        scores = {}
        for f in sorted((ROOT / run / "model-run" / "scores").glob("*.jsonl")):
            for line in open(f):
                s = json.loads(line)
                scores[s["solution_id"]] = s
        for f in sorted((ROOT / run / "model-run" / "raw").glob("*.jsonl")):
            for line in open(f):
                raw = json.loads(line)
                records.append((config, run, raw, scores[raw["solution_id"]]))

included = {}
for config, run, raw, score in records:
    reasons = []
    if score["parse_status"] != "ok":
        reasons.append("parse_failure")
    if raw["truncated"]:
        reasons.append("truncated")
    if not score["correct"]:
        reasons.append("labeled_incorrect")
    if reasons:
        included[raw["solution_id"]] = (config, run, raw, score, reasons)

cells = defaultdict(list)
for config, run, raw, score in records:
    if score["correct"] and raw["solution_id"] not in included:
        cells[(config, raw["domain"], path_of(score))].append((config, run, raw, score))
rng = random.Random(SEED)
sample_plan = {}
for key in sorted(cells):
    items = sorted(cells[key], key=lambda item: item[2]["solution_id"])
    size = TAGGED_PER_CELL if key[2].startswith("tagged") else RECOVERED_PER_CELL
    chosen = rng.sample(items, min(size, len(items)))
    sample_plan[" | ".join(key)] = {"available": len(items), "sampled": len(chosen)}
    for config, run, raw, score in chosen:
        included[raw["solution_id"]] = (config, run, raw, score, ["correct_sample"])

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "cases").mkdir(exist_ok=True)
index = []
for number, (solution_id, (config, run, raw, score, reasons)) in enumerate(sorted(included.items(), key=lambda kv: (kv[1][0], kv[1][2]["domain"], kv[0]))):
    case_id = f"case-{number:04d}"
    problem = problems[raw["problem_id"]]
    group = f"MATH level {problem['difficulty']}" if raw["domain"] == "math" else f"ZebraLogic {problem['puzzle_size']} ({problem['num_houses']} houses)"
    text = raw["generated_text"]
    think_close = text.rfind("</think>")
    summary = {
        "case_id": case_id, "configuration": config, "run_id": run, "solution_id": solution_id,
        "problem_id": raw["problem_id"], "domain": raw["domain"], "group": group, "thinking": raw["thinking"],
        "reasons_included": reasons, "scoring_path": path_of(score),
        "automated_label_correct": score["correct"], "parse_status": score["parse_status"], "scorer_error": score["error"],
        "extracted_payload": score["extracted_payload"], "parsed_answer": score["parsed_answer"],
        "scorer_details": score["details"], "format_diagnostics": score["format_diagnostics"],
        "truncated": raw["truncated"], "finish_reason": raw["finish_reason"],
        "generated_tokens": len(raw["generated_token_ids"]),
        "thinking_closed": think_close >= 0 if raw["thinking"] else None,
        "think_close_character": think_close if think_close >= 0 else None,
    }
    # The scorer's output comes last, so an auditor judges the response
    # before seeing the automated label.
    body = [
        f"# {case_id}", "", f"Configuration: {config}; domain: {raw['domain']}; group: {group}; thinking mode: {raw['thinking']}; "
        f"truncated at the token cap: {raw['truncated']}; generated tokens: {len(raw['generated_token_ids'])}", "",
        "## Problem", problem["problem_text"], "",
        "## Reference answer",
        answers[raw["problem_id"]]["reference"] if raw["domain"] == "math" else "```json\n" + json.dumps(answers[raw["problem_id"]]["reference"], indent=2) + "\n```",
        "", f"## Full response ({len(text)} characters)", "<<<RESPONSE", text, "RESPONSE>>>", "",
        "## Automated scorer output (read only after forming your own judgment)", "```json",
        json.dumps(summary, indent=2, ensure_ascii=False), "```", "",
    ]
    (OUT / "cases" / f"{case_id}.md").write_text("\n".join(body))
    index.append({k: summary[k] for k in ("case_id", "configuration", "domain", "group", "reasons_included", "scoring_path", "automated_label_correct", "truncated", "generated_tokens")} | {"characters": len(text)})

with open(OUT / "index.jsonl", "w") as f:
    for row in index:
        f.write(json.dumps(row) + "\n")
(OUT / "sample-plan.json").write_text(json.dumps({"seed": SEED, "tagged_per_cell": TAGGED_PER_CELL, "recovered_per_cell": RECOVERED_PER_CELL, "correct_cells": sample_plan, "total_cases": len(index), "total_solutions": len(records)}, indent=2))
print(len(records), "solutions;", len(index), "cases")
