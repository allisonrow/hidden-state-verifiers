"""Label-free scores of the matched fits on the evaluation candidates (exploratory, post hoc).

Reads no label: the evaluation candidates come from the text-feature files of
the frozen evaluation runs (first eight candidates, training problems
skipped), and the residual summaries stream from Drive one archive at a time
through analysis.drive_features, which checks every archive's hash. MATH
candidates are scored with the held-out-subject fit of their subject and with
the all-subject fit; ZebraLogic candidates with the all-subject fit. Scores
are keyed by solution ID; correctness is joined only on the Mac.

  python -m followup_matched.matched_score --config CONFIG --fits DIR --out FILE [--dry-run]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np  # noqa: E402

from analysis import main_eval, splits  # noqa: E402
from analysis.common import sha256_file, write_json  # noqa: E402
from analysis.text_features import control_matrix  # noqa: E402

HERE = Path(__file__).resolve().parent
EVAL_TEXT = HERE / "eval-text"
ARM_OF = {"qwen3-4b-nonthinking-pooled": 0, "qwen3-1.7b-nonthinking-pooled": 1, "qwen3-4b-nonthinking": 3}  # the last for the local test only


def candidates(env, runs, domain, text_dir):
    """(solution_id, run, problem_id) of the evaluation candidates, without labels."""

    out = []
    for run in runs:
        with np.load(text_dir / f"{run}.npz") as features:
            for sid, pid, index in zip(features["solution_ids"], features["problem_ids"], features["sample_index"]):
                pid = str(pid)
                if index >= 8 or splits.is_training(pid, env.assignments):
                    continue
                if env.problems[pid]["domain"] != domain:
                    continue
                out.append((str(sid), run, pid))
    return out


def expected_partitions(config: str) -> set[str]:
    from .matched_fit import FROZEN_SETTINGS
    return set(json.loads(FROZEN_SETTINGS.read_text())[config])


def dry_sample(rows, group, per_group=3):
    """The first few problems of each (run, fitted partition); ``group`` returns None for rows no fit can score."""

    kept, seen = [], defaultdict(list)
    for row in rows:
        key = group(row)
        if key is None:
            continue
        problems = seen[(row[1], key)]
        if row[2] not in problems:
            if len(problems) == per_group:
                continue
            problems.append(row[2])
        kept.append(row)
    return kept


def main(argv=None, env=None) -> None:
    from .matched_fit import load_matched, stats_matrix

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=sorted(ARM_OF))
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text", type=Path, default=EVAL_TEXT)
    parser.add_argument("--stats", type=Path, default=HERE / "stats")
    parser.add_argument("--dry-run", action="store_true", help="a few problems per run, with whichever fits exist")
    args = parser.parse_args(argv)
    arm = main_eval.ARMS[ARM_OF[args.config]]
    env = env or main_eval.Env()
    models, hashes = {}, {}
    for path in sorted(args.fits.glob("*.npz")):
        model, meta = load_matched(path)
        if meta["dry_run"] != args.dry_run or meta["configuration"] != args.config:
            raise ValueError(f"{path}: dry-run flag or configuration does not match")
        models[path.stem], hashes[path.stem] = model, sha256_file(path)
    if not args.dry_run:
        # Only the MATH training subjects define fit partitions.
        expected = expected_partitions(args.config)
        if set(models) != expected:
            raise RuntimeError(f"fits missing: {sorted(expected - set(models))}; extra: {sorted(set(models) - expected)}")
    result = {"config": args.config, "fit_hashes": hashes, "dry_run": args.dry_run, "scores": {}}
    for domain, runs in (("math", arm.math_runs), ("zebra", arm.logic_runs)):
        rows = candidates(env, runs, domain, args.text)
        if args.dry_run:
            def group(row, domain=domain):
                if domain == "math" and f"held-out-{env.assignments[row[2]]['subject']}" in models:
                    return env.assignments[row[2]]["subject"]
                return "all" if "all-subjects" in models else None
            rows = dry_sample(rows, group)
        tables = {"held_out": {}, "all": {}}
        for run in runs:
            members = [r for r in rows if r[1] == run]
            if not members:
                continue
            ids = [m[0] for m in members]
            features = np.column_stack((control_matrix(args.text / f"{run}.npz", ids),
                                        stats_matrix(ids, [run] * len(ids), args.stats)))
            wanted = {"all": ["all-subjects"] * len(ids)}
            if domain == "math":
                wanted["held_out"] = [f"held-out-{env.assignments[m[2]]['subject']}" for m in members]
            base, values = {}, {}
            for kind, parts in wanted.items():
                parts = np.array(parts)
                usable = np.array([p in models for p in parts])
                base[kind] = np.full(len(ids), np.nan)
                for part in set(parts[usable].tolist()):
                    sel = np.flatnonzero(parts == part)
                    m = models[part]
                    base[kind][sel] = m.intercept + (features[sel] - m.control_mean) @ m.control_weights
                values[kind] = (parts, usable)

            def add(block, positions):
                block = block.astype(np.float64)
                for kind, (parts, usable) in values.items():
                    sub_parts = parts[positions]
                    for part in set(sub_parts[usable[positions]].tolist()):
                        mask = sub_parts == part
                        m = models[part]
                        idx = np.asarray(positions)[mask]
                        base[kind][idx] = base[kind][idx] + (block[mask] - m.residual_mean) @ m.residual_weights
                return np.zeros(len(positions))

            env.stream(run, ids, add)
            for kind in wanted:
                for i, sid in enumerate(ids):
                    if np.isfinite(base[kind][i]):
                        tables[kind][sid] = float(base[kind][i])
            print(json.dumps({"scored": run, "domain": domain, "candidates": len(ids),
                              **{k: int(np.isfinite(v).sum()) for k, v in base.items()}}), flush=True)
        result["scores"][domain] = {k: v for k, v in tables.items() if v}
    write_json(args.out, result)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
