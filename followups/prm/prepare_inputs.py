"""Build the reward-model scoring input: one line per evaluation candidate, with no label.

Exploratory follow-up (December 12, 2026, after the paper's submission). Each line has the
solution ID, run, problem ID, the problem statement, and the generated solution text, for the
19,376 test candidates (first eight per problem) of the two non-thinking settings on MATH and
ZebraLogic. Correctness labels, answer keys, and verifier scores are not included.

  python -B followups/prm/prepare_inputs.py   # needs the run records under artifacts/main/<run>/model-run/raw/
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[2]  # the release root
HERE = Path(__file__).resolve().parent
CANDIDATES = RELEASE / "artifacts/analysis/evaluation/candidates.json.gz"
OUT = HERE / "data" / "prm-inputs.jsonl.gz"
RUNS = (
    "main-qwen3-4b-nonthinking-math-test-v1",
    "main-qwen3-4b-nonthinking-math-test-1-extension-v1",
    "main-qwen3-4b-nonthinking-math-test-2-extension-v1",
    "main-qwen3-4b-nonthinking-math-test-3-extension-v1",
    "main-qwen3-4b-nonthinking-logic-v1",
    "main-qwen3-4b-nonthinking-logic-extension-v1",
    "main-qwen3-1.7b-nonthinking-math-v1",
    "main-qwen3-1.7b-nonthinking-math-test-extension-v1",
    "main-qwen3-1.7b-nonthinking-logic-v1",
)
PRIMARY_N = 8


def problem_texts() -> dict[str, str]:
    texts: dict[str, str] = {}
    lists = [RELEASE / "artifacts/main/frozen/problem-list.jsonl", *sorted((RELEASE / "artifacts/modal").glob("*/*/problem-list.jsonl"))]
    for path in lists:
        for line in path.open():
            row = json.loads(line)
            old = texts.setdefault(row["problem_id"], row["problem_text"])
            if old != row["problem_text"]:
                raise ValueError(f"{row['problem_id']}: problem text differs between problem lists")
    return texts


def main() -> None:
    evaluation = json.load(gzip.open(CANDIDATES, "rt"))
    wanted = {c["solution_id"]: (run, c) for run in RUNS for c in evaluation[run] if c["sample_index"] < PRIMARY_N}
    texts = problem_texts()
    rows = []
    for run in RUNS:
        for shard in sorted((RELEASE / "artifacts/main" / run / "model-run/raw").glob("part-*.jsonl")):
            for line in shard.open():
                record = json.loads(line)
                if record["solution_id"] not in wanted:
                    continue
                expected_run, compact = wanted[record["solution_id"]]
                if record["run_id"] != run or expected_run != run or record["problem_id"] != compact["problem_id"]:
                    raise ValueError(f"{record['solution_id']}: run or problem disagrees with the evaluation records")
                if record["thinking"]:
                    raise ValueError(f"{record['solution_id']}: thinking-mode record in a non-thinking run")
                rows.append({"solution_id": record["solution_id"], "run_id": run, "problem_id": record["problem_id"],
                             "domain": record["domain"], "sample_index": record["sample_index"],
                             "problem": texts[record["problem_id"]], "solution": record["generated_text"],
                             "generated_tokens": len(record["generated_token_ids"])})
    found = {r["solution_id"] for r in rows}
    if found != set(wanted) or len(found) != len(rows):
        raise ValueError(f"found {len(found)} unique of {len(wanted)} wanted candidates ({len(rows)} rows)")
    rows.sort(key=lambda r: r["solution_id"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()
    with gzip.GzipFile(OUT, "wb", mtime=0) as handle:  # deterministic bytes
        handle.write(payload)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (OUT.parent / "prm-inputs.json").write_text(json.dumps(
        {"rows": len(rows), "sha256": digest, "runs": list(RUNS), "primary_n": PRIMARY_N,
         "fields": sorted(rows[0])}, indent=2) + "\n")
    print(f"Wrote {len(rows)} candidates to {OUT} ({OUT.stat().st_size / 2**20:.1f} MiB, sha256 {digest[:12]})")


if __name__ == "__main__":
    main()
