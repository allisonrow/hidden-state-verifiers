"""Offline test of the layer and summary ablation refit, on synthetic rows, folds, and features.

It runs `ablation_fit.main` end to end with the data-loading helpers replaced, so it checks the
fold-map handling, the column maps, and that variants holding a planted signal score above those
that do not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import verifier  # noqa: E402
from analysis.followups.ablation import ablation_fit as ab  # noqa: E402
import scripts.stage3.followup_fit as followup_fit  # noqa: E402

LAYOUT = (8, 4, 3)  # layers, summaries, hidden


def synthetic_pool(n_problems=60, per_problem=4, seed=0):
    rng = np.random.default_rng(seed)
    rows, fold_map = [], {}
    for p in range(n_problems):
        pid = f"math:train:{p:04d}"
        fold_map[pid] = p % 5
        correct = [1, 0] + list(rng.integers(0, 2, per_problem - 2))  # every problem is mixed
        for i, c in enumerate(correct):
            rows.append(SimpleNamespace(correct=bool(c), problem_id=pid, subject=("algebra", "geometry")[p % 2],
                                        run_id="synthetic-run", solution_id=f"{pid}:{i}"))
    return rows, fold_map


def test_ablation_refit_runs_with_fold_map(tmp_path, monkeypatch):
    rows, fold_map = synthetic_pool()
    labels = np.array([int(r.correct) for r in rows], dtype=float)
    rng = np.random.default_rng(1)
    layers, summaries, hidden = LAYOUT
    source = rng.normal(size=(len(rows), layers * summaries * hidden))
    planted = [c for c in ab.columns("layer-7", *LAYOUT) if (c // hidden) % summaries == 1]
    source[:, planted] += (2 * labels[:, None] - 1) * 1.5
    control = rng.normal(size=(len(rows), 4))

    fold_file = tmp_path / "folds.json"
    fold_file.write_text(json.dumps({"folds": fold_map}))
    monkeypatch.setattr(followup_fit, "training_rows", lambda configuration: (rows, fold_map))
    monkeypatch.setattr(followup_fit, "read_matrices", lambda rows, out, extra: (control, None))
    monkeypatch.setattr(ab.train_cv, "fold_file", lambda configuration: fold_file)
    monkeypatch.setattr(ab.train_cv, "_lock_digest", lambda runs: "synthetic")
    monkeypatch.setattr(verifier, "C_GRID", verifier.C_GRID)
    monkeypatch.setattr(verifier, "MAX_C_EXTENSIONS", verifier.MAX_C_EXTENSIONS)

    s1 = set(ab.columns("summary-1", *LAYOUT).tolist())
    l7 = set(ab.columns("layer-7", *LAYOUT).tolist())
    assert s1 & l7 == set(planted)
    assert len(ab.columns("top-4-layers", *LAYOUT)) == 4 * summaries * hidden

    variants = ["summary-0", "summary-1", "layer-3", "layer-7"]
    out = tmp_path / "ablation"
    ab.main(["--out", str(out), "--variants", *variants, "--configuration", "synthetic", "--dry-run"],
            source_override=(source, LAYOUT))
    records = {v: json.loads((out / f"{v}.json").read_text()) for v in variants}
    for record in records.values():
        assert np.isfinite(record["cv"]) and record["k"] == min(ab.FROZEN_K, record["fold_rank_min"])
    with_signal = min(records[v]["cv"] for v in ("summary-1", "layer-7"))
    without = max(records[v]["cv"] for v in ("summary-0", "layer-3"))
    assert with_signal > without + 0.05, {v: r["cv"] for v, r in records.items()}
