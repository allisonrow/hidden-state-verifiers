"""Summarize the layer and summary ablation on the MATH training folds."""

import argparse
import csv
import json
from pathlib import Path

from analysis.common import ANALYSIS
RESULTS = ANALYSIS / "followup/ablation"
FROZEN_ALL_CV = 0.7044211411631408  # artifacts/analysis/math-fits/qwen3-4b-nonthinking-pooled/all-subjects.npz, 512|0.0316228
FROZEN_CONTROL_CV = 0.6235490455327799  # same file, control None|0.1
SUMMARIES = ("reasoning endpoint", "answer endpoint", "reasoning mean", "prompt-to-reasoning delta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    records = {p.stem: json.loads(p.read_text()) for p in sorted(args.records.glob("*.json")) if p.stem != "summary"}
    expected = {"all", "top-4-layers", *(f"summary-{s}" for s in range(4)), *(f"layer-{l}" for l in range(3, 36, 4))}
    missing = sorted(expected - set(records))
    if missing:
        raise SystemExit(f"missing variants: {missing}")
    provenance = {json.dumps(r["provenance"], sort_keys=True) for r in records.values()}
    if len(provenance) != 1 or json.loads(provenance.pop())["dry_run"]:
        raise SystemExit("records come from different code or settings, or from a dry run")
    rows = []
    for name, r in records.items():
        rows.append({"variant": name, "columns": r["columns"], "pca_k": r["k"], "c": r["c"], "cv": r["cv"],
                     "minus_frozen_control": r["cv"] - FROZEN_CONTROL_CV,
                     "minus_all": r["cv"] - records["all"]["cv"], "extensions": r["extensions"],
                     "seconds": r["seconds"]})
    order = ["all", "top-4-layers", *(f"layer-{l}" for l in range(3, 36, 4)), *(f"summary-{s}" for s in range(4))]
    rows.sort(key=lambda row: order.index(row["variant"]))
    summary = {
        "status": "Exploratory, post hoc (approved December 10, 2026). Training folds only: out-of-fold within-problem "
                  "ranking score on the frozen pooled Qwen3-4B MATH folds; no evaluation label read.",
        "frozen_check": {"all_variant_cv": records["all"]["cv"], "frozen_tuning_cv": FROZEN_ALL_CV,
                         "difference": records["all"]["cv"] - FROZEN_ALL_CV, "all_variant_c": records["all"]["c"],
                         "used_frozen_fold_caches": records["all"].get("used_frozen_fold_caches")},
        "frozen_control_cv": FROZEN_CONTROL_CV, "rows": rows,
        "session_seconds_in_fits": sum(r["seconds"] for r in records.values()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with (out / "by-layer.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer_index_0_based", "variant", "cv", "c"])
        for l in range(3, 36, 4):
            r = records[f"layer-{l}"]
            w.writerow([l, f"layer-{l}", r["cv"], r["c"]])
        w.writerow(["32-35", "top-4-layers", records["top-4-layers"]["cv"], records["top-4-layers"]["c"]])
        w.writerow(["all", "all", records["all"]["cv"], records["all"]["c"]])
    with (out / "by-summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["summary_index", "summary", "cv", "c"])
        for s in range(4):
            r = records[f"summary-{s}"]
            w.writerow([s, SUMMARIES[s], r["cv"], r["c"]])
    for row in rows:
        print(f"{row['variant']:14s} cols {row['columns']:7d} k {row['pca_k']:4d} C {row['c']:.4g} "
              f"cv {row['cv']:.4f} vs control {row['minus_frozen_control']:+.4f} vs all {row['minus_all']:+.4f}")
    print(json.dumps(summary["frozen_check"]))


if __name__ == "__main__":
    main()
