"""Compare majority vote with the hidden-state verifier on the MATH training folds."""

import argparse
from pathlib import Path

import numpy as np

from analysis import evaluate, metrics, splits, train_cv, verifier, voting
from analysis.common import MAIN, frozen_paths, read_jsonl, write_json

CONFIGURATIONS = ("qwen3-4b-nonthinking-pooled", "qwen3-1.7b-nonthinking-pooled")


def compare(config, problems):
    data, folds, provenance = train_cv.load(config, residual=False)
    caches = train_cv.caches_for(config, data, folds, provenance)
    tuning = train_cv._saved(train_cv.result_path(config, "tuning"), provenance)["tuning"]["residual"]
    point = tuning["k"], tuning["c"]
    values = verifier._evaluate_points(data, caches, [point], data.labels, {})[point]
    if values is None or not np.isfinite(values).all():
        raise ValueError(f"{config}: the tuned verifier has incomplete out-of-fold scores")
    rows = splits.training_labels(config, splits.training_problems(config))
    wanted = {row.solution_id for row in rows}
    raw = {}
    for run in sorted({row.run_id for row in rows}):
        for path in (MAIN / run / "model-run/raw").glob("part-*.jsonl"):
            raw.update({row["solution_id"]: row for row in read_jsonl(path) if row["solution_id"] in wanted})
    solutions = []
    for row in rows:
        record = raw[row.solution_id]
        answer = voting.math_answer(record["generated_text"], record["thinking"], problems[row.problem_id])
        solutions.append(evaluate.Solution(
            row.solution_id, row.problem_id, row.sample_index, row.subject, row.problem_id, row.correct,
            float(np.mean(record["generation_token_logprobs"])), answer, "math",
        ))
    scores = dict(zip((row.solution_id for row in rows), values, strict=True))
    choices = evaluate.selections(solutions, {"residual": scores}, 8)
    strata = {row.problem_id: row.subject for row in rows}
    return {method: metrics.ranking_summary({p: row[method] for p, row in choices.items()}, strata)["value"]
            for method in ("majority", "residual")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    problems = {row["problem_id"]: row["problem_text"] for path in frozen_paths("problem-list.jsonl")
                for row in read_jsonl(path)}
    write_json(args.out, {config: compare(config, problems) for config in CONFIGURATIONS})


if __name__ == "__main__":
    main()
