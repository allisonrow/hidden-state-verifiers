"""Stronger text controls for the pooled MATH verifiers (exploratory, post hoc).

This analysis was specified after the main evaluation. Each verifier is tuned only on the frozen MATH training
folds of its training partition, fitted once, and then scores the evaluation
candidates once.

Two new text-only verifiers, for one pooled configuration at a time:

  logprob  the frozen control's columns plus nine statistics of the sampled
           tokens' log probabilities, regularized logistic regression with the
           spec's C grid, edge rule, tuning score, and solver
  boosted  gradient-boosted trees (scikit-learn HistGradientBoostingClassifier)
           on length, mean log probability, and a 64-component PCA of the
           standardized embedding columns of the same control, the PCA fitted
           on training rows only; a fixed nine-point grid chosen by the same
           out-of-fold tuning score

Partitions match the frozen evaluation: seven held-out-subject fits score the
MATH test problems of their held-out subject, and the all-subject fit scores
ZebraLogic (and MATH for the familiar-subject check). The comparisons use the
frozen predictions and the existing paired bootstrap.

  python -m analysis.followups.text_control fit --config qwen3-1.7b-nonthinking-pooled
  python -m analysis.followups.text_control evaluate --config qwen3-1.7b-nonthinking-pooled
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path


import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from analysis import evaluate, main_eval, metrics, splits, train_cv, verifier  # noqa: E402
from analysis.common import ANALYSIS, MAIN, read_jsonl, sha256_file, write_json  # noqa: E402
from analysis.pca import Standardizer  # noqa: E402
from analysis.text_features import OUT as BASE_TEXT, control_matrix  # noqa: E402

WORK = ANALYSIS / "followup" / "text-control"
EXTRA_TEXT = WORK / "base-text"
ARM_OF = {"qwen3-4b-nonthinking-pooled": main_eval.ARMS[0], "qwen3-1.7b-nonthinking-pooled": main_eval.ARMS[1]}
STAT_NAMES = ("min", "p01", "p05", "p10", "p25", "p50", "std", "last64_mean", "worst32_window_mean")
EMBED_FROM = 2  # control columns after length and mean log probability are embeddings
BOOST_GRID = tuple((lr, leaves) for lr in (0.03, 0.1, 0.3) for leaves in (7, 15, 31))
BOOST_ITER = 200
PCA_COMPONENTS = 64
SEED = 20261210


# Features -------------------------------------------------------------------------------------------

def logprob_stats(lp) -> list[float]:
    lp = np.asarray(lp, dtype=np.float64)
    if lp.size == 0:
        return [0.0] * len(STAT_NAMES)
    q = np.quantile(lp, [0.01, 0.05, 0.10, 0.25, 0.50])
    window = np.convolve(lp, np.ones(32) / 32, mode="valid").min() if lp.size >= 32 else lp.mean()
    return [lp.min(), *q, lp.std(), lp[-64:].mean(), window]


def stats_for_run(run: str) -> dict[str, np.ndarray]:
    """Log-probability statistics for every solution of a run, cached by raw-record hashes."""

    cache = WORK / "logprob-stats" / f"{run}.npz"
    raw = sorted((MAIN / run / "model-run" / "raw").glob("part-*.jsonl"))
    digest = sha256_file_list(raw)
    if cache.exists():
        with np.load(cache) as data:
            if str(data["raw_digest"]) == digest:
                return dict(zip(data["solution_ids"].tolist(), data["stats"]))
    ids, values = [], []
    for path in raw:
        for row in read_jsonl(path):
            ids.append(row["solution_id"])
            values.append(logprob_stats(row["generation_token_logprobs"]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, solution_ids=np.array(ids), stats=np.array(values), raw_digest=np.array(digest))
    return dict(zip(ids, np.array(values)))


def sha256_file_list(paths) -> str:
    import hashlib
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def text_path(run: str) -> Path:
    existing = BASE_TEXT / f"{run}.npz"
    return existing if existing.exists() else EXTRA_TEXT / existing.name


def features(run_ids: list[str], solution_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Frozen control columns and log-probability statistics, in the given order."""

    by_run = defaultdict(list)
    for i, run in enumerate(run_ids):
        by_run[run].append(i)
    control = stats = None
    for run, positions in by_run.items():
        ids = [solution_ids[i] for i in positions]
        block = control_matrix(text_path(run), ids)
        table = stats_for_run(run)
        extra = np.stack([table[s] for s in ids])
        if control is None:
            control = np.empty((len(solution_ids), block.shape[1]))
            stats = np.empty((len(solution_ids), extra.shape[1]))
        control[positions], stats[positions] = block, extra
    return control, stats


# Boosted trees ---------------------------------------------------------------------------------------

class Boosted:
    """Standardize, PCA the embedding columns, then gradient-boosted trees."""

    def __init__(self, lr: float, leaves: int):
        self.lr, self.leaves = lr, leaves

    def _design(self, control, fit=False):
        if fit:
            self.scale = Standardizer().fit(control)
        z = self.scale.transform(control)
        scalars, embeds = z[:, :EMBED_FROM], z[:, EMBED_FROM:]
        if fit:
            self.pca = PCA(PCA_COMPONENTS, random_state=SEED).fit(embeds)
        return np.column_stack((scalars, self.pca.transform(embeds)))

    def fit(self, control, labels):
        self.model = HistGradientBoostingClassifier(
            learning_rate=self.lr, max_leaf_nodes=self.leaves, max_iter=BOOST_ITER, early_stopping=False,
            random_state=SEED).fit(self._design(control, fit=True), labels)
        return self

    def score(self, control):
        p = self.model.predict_proba(self._design(control))[:, 1]
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return np.log(p) - np.log1p(-p)  # log-odds, like a logistic verifier's decision value


def tune_boosted(data: verifier.Data, folds: np.ndarray) -> dict:
    rows = np.arange(len(data.labels))
    table = {}
    for lr, leaves in BOOST_GRID:
        out = np.full(len(rows), np.nan)
        for fold in sorted(set(folds.tolist())):
            train, val = folds != fold, folds == fold
            out[val] = Boosted(lr, leaves).fit(data.control[train], data.labels[train]).score(data.control[val])
        table[(lr, leaves)] = verifier.tuning_score(out, data, rows, data.labels)
    # Ties go to the earlier grid point: the smaller learning rate, then fewer leaves.
    best = max(BOOST_GRID, key=lambda p: (round(table[p], 12), -BOOST_GRID.index(p)))
    return {"lr": best[0], "leaves": best[1], "score": table[best],
            "grid_scores": {f"{lr}|{leaves}": v for (lr, leaves), v in table.items()}}


# Fitting ---------------------------------------------------------------------------------------------

def partitions(config: str):
    rows = splits.training_labels(config, splits.training_problems(config))
    return ["all-subjects", *[f"held-out-{s}" for s in sorted({r.subject for r in rows})]]


def training_data(config: str, partition: str):
    held_out = None if partition == "all-subjects" else partition.removeprefix("held-out-")
    problems = splits.training_problems(config, held_out_subject=held_out)
    rows = splits.training_labels(config, problems)
    control, stats = features([r.run_id for r in rows], [r.solution_id for r in rows])
    fold_map = json.loads(train_cv.fold_file(config).read_text())["folds"]
    folds = np.array([fold_map[r.problem_id] for r in rows])
    labels = np.array([int(r.correct) for r in rows])
    problems_ = np.array([r.problem_id for r in rows])
    strata = np.array([r.subject for r in rows], dtype=object)
    return rows, folds, labels, problems_, strata, control, stats


def fit(config: str) -> None:
    out = WORK / config
    out.mkdir(parents=True, exist_ok=True)
    record_path = out / "fits.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    for partition in partitions(config):
        if partition in record and (out / f"{partition}.pkl").is_file():
            continue
        started = time.perf_counter()
        rows, folds, labels, problems, strata, control, stats = training_data(config, partition)
        lp = verifier.Data(labels, problems, strata, np.column_stack((control, stats)))
        tuned = verifier.tune(lp, folds, False, (None, 0.01))
        if tuned.used_fallback:
            raise RuntimeError(f"{partition}: logprob control had no valid training CV result")
        lp_model = verifier.fit_final(lp, None, tuned.c)
        lp_seconds = time.perf_counter() - started
        base = verifier.Data(labels, problems, strata, control)
        boost = tune_boosted(base, folds)
        boost_model = Boosted(boost["lr"], boost["leaves"]).fit(control, labels)
        with (out / f"{partition}.pkl").open("wb") as handle:
            pickle.dump({"logprob": lp_model, "boosted": boost_model}, handle)
        record[partition] = {
            "training_problems": len(set(problems.tolist())), "training_solutions": len(rows),
            "mixed_training_problems": int(sum(0 < labels[problems == p].sum() < (problems == p).sum()
                                                for p in set(problems.tolist()))),
            "logprob": {"c": tuned.c, "cv": tuned.score, "extensions": tuned.extensions,
                        "excluded_points": [list(p) for p in tuned.excluded_points], "solver": verifier.SOLVER,
                        "seconds": round(lp_seconds, 1)},
            "boosted": {**boost, "seconds": round(time.perf_counter() - started - lp_seconds, 1)},
            "inputs": {"folds": sha256_file(train_cv.fold_file(config)),
                       "text": {run: sha256_file(text_path(run)) for run in sorted({r.run_id for r in rows})}},
        }
        write_json(record_path, record)
        print(json.dumps({"partition": partition, **{k: record[partition][k] for k in ("logprob", "boosted")}},
                         default=str), flush=True)


# Evaluation ------------------------------------------------------------------------------------------

def score_candidates(models, candidates, assignments, fit_kind):
    control, stats = features([c.run_id for c in candidates], [c.solution_id for c in candidates])
    if fit_kind == "held_out":
        parts = [f"held-out-{assignments[c.problem_id]['subject']}" for c in candidates]
    else:
        parts = ["all-subjects"] * len(candidates)
    scores = {"logprob": {}, "boosted": {}}
    for part in sorted(set(parts)):
        idx = np.flatnonzero(np.asarray(parts) == part)
        ids = [candidates[i].solution_id for i in idx]
        scores["logprob"].update(zip(ids, models[part]["logprob"].score(
            np.column_stack((control[idx], stats[idx]))).tolist()))
        scores["boosted"].update(zip(ids, models[part]["boosted"].score(control[idx]).tolist()))
    return scores


def evaluate_config(config: str) -> None:
    arm = ARM_OF[config]
    out = WORK / config
    models = {}
    for path in out.glob("*.pkl"):
        with path.open("rb") as handle:
            models[path.stem] = pickle.load(handle)
    if set(models) != set(partitions(config)):
        raise RuntimeError(f"missing fits: {sorted(set(partitions(config)) - set(models))}")
    env = main_eval.Env(stream=lambda *a: None, residual_matrix=lambda *a: None)
    from scripts.stage3.followup_saved import load_scores
    frozen = load_scores()[arm.name]
    result = {"status": "Exploratory, post hoc (labels unsealed December 5, 2026). Tuned on frozen MATH training "
                        "folds only; evaluation labels read once, after every fit was saved.",
              "configuration": config, "arm": arm.name,
              "inputs": {"frozen_predictions": sha256_file(main_eval.OUT / "predictions.jsonl"),
                         "fits": {p: sha256_file(out / f"{p}.pkl") for p in sorted(models)}}}
    evaluations = (("math_held_out", "math", arm.math_runs, "held_out"),
                   ("math_familiar", "math", arm.math_runs, "all"),
                   ("zebra_math_trained", "zebra", arm.logic_runs, "all"))
    saved_scores = {}
    for name, domain, runs, fit_kind in evaluations:
        candidates = [c for run in runs for c in main_eval.load_candidates(
            env, run, lambda problem, assignment: problem["domain"] == domain) if c.sample_index < 8]
        new = score_candidates(models, candidates, env.assignments, fit_kind)
        saved_scores[name] = new
        methods = {"frozen_control": frozen[fit_kind]["control"], "frozen_residual": frozen[fit_kind]["residual"],
                   **new}
        ids = {c.solution_id for c in candidates}
        for m, table in methods.items():
            if not ids <= set(table):
                raise ValueError(f"{name} {m}: scores missing for some candidates")
        result[name] = summarize(candidates, env, methods)
        print(name, json.dumps({k: result[name][k] for k in ("problems", "mixed", "ranking", "selection")}),
              flush=True)
    write_json(out / "evaluation.json", result)
    write_json(out / "scores.json", {"configuration": config, "fits": result["inputs"]["fits"],
                                     "scores": saved_scores})


def summarize(candidates, env, methods):
    solutions = [main_eval.to_solution(c, env.assignments) for c in candidates]
    strata = {s.problem_id: s.stratum for s in solutions}
    units = {s.problem_id: s.unit for s in solutions}
    table = evaluate.selections(solutions, methods, 8)
    ranking = {m: evaluate.ranking_aucs(solutions, scores) for m, scores in methods.items()}
    selection = {m: {p: row[m] for p, row in table.items()} for m in (*methods, "majority")}
    rank_pairs = (("logprob", "frozen_control"), ("boosted", "frozen_control"),
                  ("frozen_residual", "logprob"), ("frozen_residual", "boosted"),
                  ("frozen_residual", "frozen_control"))
    select_pairs = (*rank_pairs, ("logprob", "majority"), ("boosted", "majority"), ("frozen_residual", "majority"))

    def paired(tables, pairs):
        out = {}
        for a, b in pairs:
            interval = metrics.paired_bootstrap({p: v - tables[b][p] for p, v in tables[a].items()}, strata, units)
            out[f"{a}_minus_{b}"] = {**interval, "verdict": evaluate.verdict(interval)}
        return out

    return {"problems": len(table), "mixed": len(ranking["frozen_control"]),
            "ranking": {m: metrics.ranking_summary(t, strata)["value"] for m, t in ranking.items()},
            "selection": {m: metrics.ranking_summary(t, strata)["value"] for m, t in selection.items()},
            "ranking_differences": paired(ranking, rank_pairs),
            "selection_differences": paired(selection, select_pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--config", required=True, choices=sorted(ARM_OF))
    args = parser.parse_args()
    started = time.perf_counter()
    (fit if args.stage == "fit" else evaluate_config)(args.config)
    print(json.dumps({"stage": args.stage, "config": args.config, "solver": verifier.SOLVER,
                      "seconds": round(time.perf_counter() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
