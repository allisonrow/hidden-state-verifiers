"""Build the training-label audit checklist (``docs/analysis-plan.md``).

By default it covers official MATH training labels only. With
``--evaluation`` it builds the same checklist for the sealed test, logic,
panel, and MathArena scores. It reads them only after the sealed manifest is
pinned and the sealed folder matches it, shard by shard
(``analysis.splits.verified_sealed_root``). The checklist records that
manifest's hash, and no verifier score is shown.

Included: every parse failure, every ``invalid_values`` answer, every
response truncated at the token cap, and every non-thinking response that
ended on its own after 8,192 tokens (possible only under the Modal expansion's
16,384-token cap), plus a fixed sample of the remaining
responses, correct and incorrect alike. The sample takes the responses with
the smallest ``sha256("20261129|<solution_id>")``: 40 per non-thinking run and
4 per Qwen3-1.7B thinking block, so a block added later never changes the
cases already drawn. The sample depends only on solution IDs, not on labels or
text.

Each case file shows the problem, the reference, the full response, and the
scorer's output last, so an auditor judges the response first, as in the pilot
audit (``scripts/audit/build_scoring_audit.py``). Usage::

    .venv/bin/python -m analysis.audit_train
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from analysis.common import (
    ANALYSIS_FROZEN, AUDIT, MAIN, SEALED, TRAIN_LABELS, frozen_paths, read_jsonl, sha256_file, write_json,
)

SEED = 20261129
SAMPLE_PER_RUN = 40
SAMPLE_PER_THINKING_BLOCK = 4
LONG_NONTHINKING_TOKENS = 8192


def sample_rank(solution_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{solution_id}".encode()).hexdigest()


def sample_size(run_id: str) -> int:
    return SAMPLE_PER_THINKING_BLOCK if "-thinking-block-" in run_id else SAMPLE_PER_RUN


def reasons_for(raw: dict[str, Any], score: dict[str, Any]) -> list[str]:
    reasons = []
    if score["parse_status"] == "invalid_values":
        reasons.append("invalid_values")
    elif score["parse_status"] != "ok":
        reasons.append("parse_failure")
    if raw["truncated"]:
        reasons.append("truncated")
    elif not raw.get("thinking", False) and len(raw.get("generated_token_ids", ())) > LONG_NONTHINKING_TOKENS:
        # Only the Modal expansion (16,384-token cap) allows a non-thinking
        # response to end on its own past 8,192 tokens, so no other run has one.
        # The scorer was never audited on responses this long, so all are audited.
        reasons.append("ended_after_8192_tokens")
    return reasons


BLOCK_PROBLEMS = 21


def block_complete(main_root: Path, run_id: str) -> bool:
    """A thinking block enters the audit only once all 21 of its problems have merged."""

    if "-thinking-block-" not in run_id:
        return True
    raw = main_root / run_id / "model-run" / "raw"
    return raw.is_dir() and len(list(raw.glob("part-*.jsonl"))) == BLOCK_PROBLEMS


def collect(train_root: Path, main_root: Path) -> dict[str, list[tuple[dict, dict]]]:
    """Scores with their raw records, by run; incomplete thinking blocks wait."""

    runs: dict[str, list[tuple[dict, dict]]] = {}
    for run_dir in sorted(path for path in train_root.iterdir() if path.is_dir()):
        if not block_complete(main_root, run_dir.name):
            continue
        pairs = []
        for score_path in sorted(run_dir.glob("part-*.jsonl")):
            raws = {
                row["solution_id"]: row
                for row in read_jsonl(main_root / run_dir.name / "model-run" / "raw" / score_path.name)
            }
            for score in read_jsonl(score_path):
                pairs.append((raws[score["solution_id"]], score))
        runs[run_dir.name] = pairs
    return runs


def choose(runs: dict[str, list[tuple[dict, dict]]]) -> tuple[list[tuple[str, dict, dict, list[str]]], dict]:
    cases = []
    plan = {}
    for run_id, pairs in runs.items():
        flagged, rest = [], []
        for raw, score in pairs:
            reasons = reasons_for(raw, score)
            (flagged if reasons else rest).append((raw, score, reasons))
        rest.sort(key=lambda item: sample_rank(item[0]["solution_id"]))
        sampled = [(raw, score, ["fixed_sample"]) for raw, score, _ in rest[: sample_size(run_id)]]
        plan[run_id] = {"solutions": len(pairs), "flagged": len(flagged), "sampled": len(sampled)}
        cases.extend((run_id, raw, score, reasons) for raw, score, reasons in flagged + sampled)
    return cases, plan


def _reference_text(reference) -> str:
    """MATH references are text; a ZebraLogic reference is a grid, shown as JSON."""

    return reference if isinstance(reference, str) else json.dumps(reference, indent=2, ensure_ascii=False)


def case_name(solution_id: str) -> str:
    return solution_id.replace(":", "_").replace("/", "_")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--main", type=Path, default=MAIN)
    parser.add_argument("--evaluation", action="store_true",
                        help="audit the sealed evaluation labels; refused until the sealed manifest is pinned")
    parser.add_argument("--frozen", type=Path, default=ANALYSIS_FROZEN, help="where sealed-labels.json is (evaluation)")
    parser.add_argument("--problems", type=Path, nargs="*", help="problem lists; default the frozen ones")
    parser.add_argument("--references", type=Path, nargs="*", help="answer keys; default the frozen ones")
    args = parser.parse_args(argv)
    if args.evaluation:
        from analysis import splits

        # Same case rule as the training audit. The sealed folder must match the pinned manifest,
        # path by path and hash by hash, before any label is read.
        labels, _ = splits.verified_sealed_root(args.frozen, args.labels or SEALED)
        manifest_sha256 = sha256_file(labels / "manifest.json")
        out = args.out or AUDIT / "main-eval-labels"
    else:
        labels, out = args.labels or TRAIN_LABELS, args.out or AUDIT / "main-train-labels"
        manifest_sha256 = None
    args.labels, args.out = labels, out
    problem_paths = args.problems or frozen_paths("problem-list.jsonl")
    reference_paths = args.references or frozen_paths("answer-key.jsonl")
    problems = {row["problem_id"]: row for path in problem_paths for row in read_jsonl(path)}
    references = {row["problem_id"]: row for path in reference_paths for row in read_jsonl(path)}
    cases, plan = choose(collect(args.labels, args.main))

    (args.out / "cases").mkdir(parents=True, exist_ok=True)
    index = []
    for run_id, raw, score, reasons in sorted(cases, key=lambda c: (c[0], c[1]["solution_id"])):
        name = case_name(raw["solution_id"])
        problem = problems[raw["problem_id"]]
        text = raw["generated_text"]
        summary = {
            "case": name, "run_id": run_id, "solution_id": raw["solution_id"],
            "problem_id": raw["problem_id"], "subject": problem["subject"], "thinking": raw["thinking"],
            "reasons_included": reasons, "automated_label_correct": score["correct"],
            "parse_status": score["parse_status"], "scorer_error": score["error"],
            "extracted_payload": score["extracted_payload"], "parsed_answer": score["parsed_answer"],
            "scorer_details": score["details"], "format_diagnostics": score["format_diagnostics"],
            "truncated": raw["truncated"], "finish_reason": raw["finish_reason"],
            "generated_tokens": len(raw["generated_token_ids"]),
        }
        body = [
            f"# {name}", "",
            f"Run: {run_id}; subject: {problem['subject']}; thinking mode: {raw['thinking']}; "
            f"truncated at the token cap: {raw['truncated']}; generated tokens: {len(raw['generated_token_ids'])}", "",
            "## Problem", problem["problem_text"], "",
            "## Reference solution", _reference_text(references[raw["problem_id"]]["reference"]), "",
            f"## Full response ({len(text)} characters)", "<<<RESPONSE", text, "RESPONSE>>>", "",
            "## Automated scorer output (read only after forming your own judgment)", "```json",
            json.dumps(summary, indent=2, ensure_ascii=False), "```", "",
        ]
        (args.out / "cases" / f"{name}.md").write_text("\n".join(body))
        index.append({key: summary[key] for key in (
            "case", "run_id", "solution_id", "subject", "reasons_included", "automated_label_correct",
            "truncated", "generated_tokens")})
    with (args.out / "index.jsonl").open("w") as handle:
        for row in index:
            handle.write(json.dumps(row) + "\n")
    write_json(args.out / "sample-plan.json", {
        "seed": SEED, "sample_per_run": SAMPLE_PER_RUN,
        "sample_per_thinking_block": SAMPLE_PER_THINKING_BLOCK, "runs": plan, "cases": len(index),
        **({"sealed_manifest_sha256": manifest_sha256} if manifest_sha256 else {}),
    })
    print(json.dumps(plan, indent=2))
    print(f"{len(index)} cases in {args.out}")


if __name__ == "__main__":
    main()
