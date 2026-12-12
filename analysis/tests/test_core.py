"""Tests for exact PCA, the verifier fit and tuning rules, and the metrics, on
synthetic data only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import metrics, verifier  # noqa: E402
from analysis.pca import ExactPCA, Standardizer  # noqa: E402


def test_exact_pca_matches_direct_svd():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 300)) @ np.diag(np.linspace(3, 0.1, 300))
    x[:, 7] = 2.5  # a zero-variance column is dropped
    rows = np.arange(40)
    pca = ExactPCA(10).fit(x, rows)
    standardized = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    standardized[:, 7] = 0
    _, s, vt = np.linalg.svd(standardized, full_matrices=False)
    for j in range(10):
        assert abs(abs(pca.components[:, j] @ vt[j]) - 1) < 1e-8
    direct = standardized @ vt[:10].T / (s[:10] / np.sqrt(40))
    np.testing.assert_allclose(np.abs(pca.transform(x, rows)), np.abs(direct), atol=1e-8)
    np.testing.assert_allclose(np.abs(pca.train_scores), np.abs(direct), atol=1e-8)
    np.testing.assert_allclose(pca.train_scores.std(0), 1, atol=1e-10)
    assert pca.rank == 39  # centered rows lose one dimension


def test_pca_rank_cap_on_duplicated_rows():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(5, 50))
    x = np.vstack([base, base])  # rank 4 after centering
    pca = ExactPCA(16).fit(x, np.arange(10))
    assert pca.rank == 4 and pca.components.shape[1] == 4


def _synthetic(signal_in_residual: bool, problems=60, per=8, width=400, seed=0):
    rng = np.random.default_rng(seed)
    n = problems * per
    problem_ids = np.repeat([f"p{i}" for i in range(problems)], per)
    strata = np.repeat([f"s{i % 3}" for i in range(problems)], per)
    difficulty = np.repeat(rng.normal(size=problems), per)
    latent = rng.normal(size=n)
    labels = (difficulty + (2.0 * latent if signal_in_residual else 0) + rng.normal(size=n) > 0).astype(int)
    control = rng.normal(size=(n, 5))
    residual = rng.normal(size=(n, width)).astype(np.float32)
    if signal_in_residual:
        direction = rng.normal(size=width)
        residual += (latent[:, None] * direction[None, :] * 0.3).astype(np.float32)
    folds = np.repeat(np.arange(problems) % 5, per)
    return verifier.Data(labels, problem_ids, strata, control, residual), folds


def test_folded_weights_reproduce_the_pipeline():
    data, _ = _synthetic(True, problems=20)
    fitted = verifier.fit_final(data, 16, 1.0)
    scaler = Standardizer().fit(data.control)
    pca = ExactPCA(16).fit(data.residual, np.arange(len(data.labels)))
    design = np.hstack([scaler.transform(data.control), pca.train_scores])
    model = verifier.fit_logistic(design, data.labels, 1.0)
    np.testing.assert_allclose(
        fitted.score(data.control, data.residual), model.decision_function(design), atol=1e-6
    )


def test_planted_residual_signal_is_found_and_absent_signal_is_not():
    for planted in (True, False):
        data, folds = _synthetic(planted, seed=3)
        control = verifier.tune(data, folds, residual=False, fallback=(None, 1.0))
        residual = verifier.tune(data, folds, residual=True, fallback=(16, 1.0))
        assert not control.used_fallback and not residual.used_fallback
        if planted:
            assert residual.score > control.score + 0.1
            assert residual.k is not None
        else:
            assert abs(residual.score - 0.5) < 0.1 and abs(control.score - 0.5) < 0.1


def test_shuffled_labels_keep_problem_accuracy_and_remove_signal():
    data, folds = _synthetic(True, seed=4)
    shuffled = verifier.shuffle_within_problems(data.labels, data.problems, seed=7)
    for problem in set(data.problems.tolist()):
        members = data.problems == problem
        assert shuffled[members].sum() == data.labels[members].sum()
    result = verifier.tune(data, folds, residual=True, fallback=(16, 1.0), labels=shuffled)
    assert abs(result.score - 0.5) < 0.1


def test_fallback_when_no_validation_problem_is_mixed():
    data, folds = _synthetic(False, problems=10, width=40)
    data.labels = np.repeat(np.arange(10) % 2, 8)  # every problem all-correct or all-wrong
    result = verifier.tune(data, folds, residual=True, fallback=(16, 0.1))
    assert result.used_fallback and (result.k, result.c) == (16, 0.1)


def test_one_class_outer_training_set_is_an_explicit_failure():
    data, _ = _synthetic(False, problems=5, width=20)
    data.labels = np.zeros_like(data.labels)
    with pytest.raises(ValueError, match="one class"):
        verifier.fit_final(data, None, 1.0)


def test_a_plateau_tie_at_the_edge_does_not_extend_the_grid():
    """The grid extends only when the edge winner beats its inside neighbor."""

    data, folds = _synthetic(True, seed=5)
    # One informative control column: every C gives the same ranking.
    data.control = data.labels[:, None] + np.random.default_rng(2).normal(size=(len(data.labels), 1))
    result = verifier.tune(data, folds, residual=False, fallback=(None, 1.0))
    assert result.c == min(verifier.C_GRID) and result.extensions == []


def test_within_problem_auc_ties_and_eligibility():
    assert metrics.within_problem_auc([1, 1, 0], [1, 0, 0]) == pytest.approx(0.75)
    assert metrics.within_problem_auc([3, 2], [1, 1]) is None


def test_ranking_summary_weights_subjects_equally_and_names_coverage():
    values = {"a": 1.0, "b": 1.0, "c": 0.0}
    summary = metrics.ranking_summary(values, {"a": "x", "b": "x", "c": "y"})
    assert summary["value"] == pytest.approx(0.5)
    assert summary["problems_per_stratum"] == {"x": 2, "y": 1}
    logic = metrics.ranking_summary(values, {"a": None, "b": None, "c": None})
    assert logic["value"] == pytest.approx(2 / 3)


def test_bootstrap_constant_difference_is_exact_and_paired():
    diff = {f"p{i}": 0.05 for i in range(30)}
    strata = {p: f"s{i % 3}" for i, p in enumerate(diff)}
    result = metrics.paired_bootstrap(diff, strata, {p: p for p in diff}, resamples=500)
    assert result["low"] == pytest.approx(0.05) and result["high"] == pytest.approx(0.05)
    assert result["statistical_improvement"] and result["practical_improvement"]


def test_bootstrap_matches_enumeration_on_a_tiny_case():
    # Two problems in one stratum: resamples are {a,a}, {a,b}, {b,a}, {b,b}.
    diff, strata = {"a": 0.0, "b": 1.0}, {"a": None, "b": None}
    result = metrics.paired_bootstrap(diff, strata, {"a": "a", "b": "b"}, resamples=20_000)
    assert result["estimate"] == pytest.approx(0.5)
    assert result["low"] == pytest.approx(0.0) and result["high"] == pytest.approx(1.0)


def test_bootstrap_keeps_groups_whole():
    diff = {"a1": 1.0, "a2": 1.0, "b1": 0.0}
    strata = dict.fromkeys(diff)
    units = {"a1": "A", "a2": "A", "b1": "B"}
    result = metrics.paired_bootstrap(diff, strata, units, resamples=2_000)
    # Possible means: AA=1, AB or BA=2/3, BB=0. Nothing else can occur.
    assert result["low"] == pytest.approx(0.0) and result["high"] == pytest.approx(1.0)


def test_select_top_breaks_ties_by_sample_index():
    assert verifier.select_top([0.2, 0.9, 0.9], [0, 2, 1]) == 2


def test_rounding_noise_columns_are_dropped_and_scores_stay_exact():
    """Columns constant up to ~1e-33 noise, as some MiniLM dimensions are, are dropped."""

    data, _ = _synthetic(True, problems=20, width=60, seed=8)
    rng = np.random.default_rng(9)
    noise = 0.25 + rng.normal(scale=1e-33, size=(len(data.labels), 1))
    offset = 1e6 + rng.normal(scale=10.0, size=(len(data.labels), 1))
    data.control = np.hstack([data.control, noise, offset])
    scaler = Standardizer().fit(data.control)
    assert not scaler.kept[-2] and scaler.kept[-1]
    fitted = verifier.fit_final(data, 16, 1.0)
    assert np.abs(fitted.control_weights).max() < 1e4
    design = np.hstack([scaler.transform(data.control),
                        ExactPCA(16).fit(data.residual, np.arange(len(data.labels))).train_scores])
    model = verifier.fit_logistic(design, data.labels, 1.0)
    np.testing.assert_allclose(fitted.score(data.control, data.residual), model.decision_function(design), atol=1e-6)


def test_learning_curve_subsamples_only_outer_training_problems():
    """Learning-curve subsamples come only from the outer training folds, per stratum."""

    from analysis import learning_curve

    data, folds = _synthetic(True, problems=40, width=120, seed=11)
    strata = dict(zip(data.problems.tolist(), data.strata.tolist()))
    outer = sorted(set(data.problems[folds != 0].tolist()))
    chosen = learning_curve.subsample(outer, strata, 0.5, np.random.default_rng(0))
    assert chosen <= set(outer)
    for stratum in set(strata.values()):
        members = [p for p in outer if strata[p] == stratum]
        assert len([p for p in chosen if strata[p] == stratum]) == -(-len(members) // 2)

    result = learning_curve.learning_curve(data, folds, (None, 1.0), (16, 1.0), fractions=(0.5, 1.0), repeats=2)
    again = learning_curve.learning_curve(data, folds, (None, 1.0), (16, 1.0), fractions=(0.5, 1.0), repeats=2)
    assert result == again
    full = [p for p in result["points"] if p["fraction"] == 1.0]
    assert len(full) == 1 and full[0]["training_problems_per_fold"] == 32  # four of five folds
    assert full[0]["difference"] > 0.05  # the planted residual signal
    assert [s["subsamples"] for s in result["summary"]] == [2, 1]


def test_nested_learning_curve_tunes_without_the_held_out_fold():
    from analysis import learning_curve

    data, folds = _synthetic(True, problems=30, width=60, seed=12)
    result = learning_curve.learning_curve(data, folds, (None, 1.0), (16, 1.0), fractions=(1.0,), nested=True)
    point = result["points"][0]
    assert result["nested"] and len(point["nested_settings"]) == 10  # five folds, two verifiers
    assert point["difference"] > 0.05


def test_full_pca_sizes_stop_below_the_rank_cap():
    assert verifier.full_pca_sizes(1338) == [16, 32, 64, 128, 256, 512, 1024]
    assert verifier.full_pca_sizes(1024) == [16, 32, 64, 128, 256, 512]
    assert verifier.full_pca_sizes(16) == [] and verifier.full_pca_sizes(17) == [16]


def test_full_search_matches_the_edge_rule_when_both_cover_the_same_sizes():
    """The full search scores every size from the start and agrees with the edge rule."""

    data, folds = _synthetic(True, seed=3)  # rank about 383, so both search 16 to 256
    full = verifier.tune(data, folds, residual=True, fallback=(32, 1.0), pca_search="full")
    edge = verifier.tune(data, folds, residual=True, fallback=(32, 1.0), pca_search="edge")
    assert (full.k, full.c, full.score) == (edge.k, edge.c, edge.score)
    assert not any(step.startswith("pca:") for step in full.extensions)
    assert {int(key.split("|")[0]) for key in full.grid_scores} == {16, 32, 64, 128, 256}


def test_full_search_scores_sizes_above_256_when_the_rank_allows():
    data, folds = _synthetic(True, problems=100, width=1200, seed=4)  # rank about 639
    full = verifier.tune(data, folds, residual=True, fallback=(32, 1.0), pca_search="full")
    assert {int(key.split("|")[0]) for key in full.grid_scores} == {16, 32, 64, 128, 256, 512}
    with pytest.raises(ValueError, match="unknown PCA search"):
        verifier.tune(data, folds, residual=True, fallback=(32, 1.0), pca_search="widest")


def test_train_cv_saves_each_part_and_resumes(tmp_path, monkeypatch):
    from analysis import train_cv

    data, folds = _synthetic(True, problems=20, width=60)
    meta = {"pool": "synthetic"}
    monkeypatch.setattr(train_cv, "OUT", tmp_path)
    monkeypatch.setattr(train_cv, "load", lambda configuration, **kwargs: (data, folds, dict(meta)))
    monkeypatch.setattr(verifier, "PCA_GRID", (16,))
    calls = []
    real_tune = verifier.tune
    monkeypatch.setattr(verifier, "tune", lambda *a, **k: calls.append(1) or real_tune(*a, **k))

    train_cv.run("toy", ("tuning",))
    tuning = tmp_path / "toy.json"
    assert set(json.loads(tuning.read_text())) >= {"configuration", "data", "tuning"} and len(calls) == 2
    first = tuning.read_bytes()

    # A later call runs only the missing parts and never rewrites the tuning file.
    train_cv.run("toy", ("tuning", "curve", "shuffles"), shuffles=2, first_shuffle=3)
    assert tuning.read_bytes() == first and len(calls) == 6
    assert (tmp_path / "toy-learning-curve.json").exists()
    assert [json.loads((tmp_path / f"toy-shuffle-{r}.json").read_text())["shuffled"]["repeat"] for r in (3, 4)] == [3, 4]
    train_cv.run("toy", ("tuning", "curve", "shuffles"), shuffles=2, first_shuffle=3)
    assert len(calls) == 6

    meta["pool"] = "different"
    with pytest.raises(ValueError, match="different training pool"):
        train_cv.run("toy", ("tuning",))


def test_saved_tuning_checks_assignments_and_shards_independently_of_metadata(tmp_path, monkeypatch):
    from analysis import splits, train_cv
    from analysis.common import sha256_file, write_json

    monkeypatch.setattr(train_cv, "ANALYSIS_FROZEN", tmp_path)
    monkeypatch.setattr(splits, "training_problems", lambda *args, **kwargs: ["p0"])
    monkeypatch.setattr(splits, "training_labels", lambda *args: [
        splits.LabeledSolution("s0", "p0", "run", 0, "algebra", True),
    ])
    monkeypatch.setattr(train_cv.drive_features, "residual_width", lambda run: 16)
    fold_file = train_cv.fold_file("toy")
    fold_record = {"assignments": "path/to/assignments.jsonl", "folds": {"p0": 0}}
    lock_path = tmp_path / "train-labels.json"
    shard = {"sha256": "a" * 64, "records": 1}
    lock = {"runs": {"run": {"files": {"part-0.jsonl": shard}}},
            "duplicate_verdicts": "duplicate-verdicts.json"}
    write_json(fold_file, fold_record)
    write_json(lock_path, lock)

    def provenance():
        return train_cv.load("toy", residual=False, control=False)[2]

    current = provenance()
    legacy = {key: value for key, value in current.items()
              if key not in {"fold_assignments_sha256", "label_shards_sha256"}}
    legacy["folds_sha256"] = sha256_file(fold_file)
    legacy["label_lock_sha256"] = train_cv._lock_digest(["run"], legacy=True)
    assert train_cv.same_training_pool(legacy, current)

    tuning = tmp_path / "toy.json"
    write_json(tuning, {"data": current})
    fold_record["assignments"] = "assignments.jsonl"
    lock["duplicate_verdicts"] = "renamed-verdicts.json"
    write_json(fold_file, fold_record)
    write_json(lock_path, lock)
    assert train_cv._saved(tuning, provenance()) is not None
    assert not train_cv.same_training_pool(legacy, provenance())

    fold_record["folds"]["p0"] = 1
    write_json(fold_file, fold_record)
    with pytest.raises(ValueError, match="different training pool"):
        train_cv._saved(tuning, provenance())

    fold_record["folds"]["p0"] = 0
    write_json(fold_file, fold_record)
    shard["sha256"] = "b" * 64
    write_json(lock_path, lock)
    with pytest.raises(ValueError, match="different training pool"):
        train_cv._saved(tuning, provenance())


def test_fold_scores_match_exact_pca_and_streamed_weights_match():
    from analysis.pca import fold_scores

    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 300)) @ rng.normal(size=(300, 300)) * 0.1 + 2.0
    x[:, 7] = 5.0  # a constant column is dropped by both
    train, validation = np.arange(10, 50), np.arange(10)
    pca = ExactPCA(12).fit(x, train)
    train_scores, validation_scores, rank = fold_scores(x, train, validation, 12)
    assert rank == pca.rank
    assert np.allclose(train_scores, pca.train_scores, atol=1e-9)
    assert np.allclose(validation_scores, pca.transform(x, validation), atol=1e-8)
    full_train, full_validation, _ = fold_scores(x, train, validation)
    assert np.allclose(full_validation[:, :12], validation_scores, atol=1e-9)
    weights = rng.normal(size=12)
    streamed = ExactPCA(12, keep_components=False).fit(x, train)
    assert np.allclose(streamed.raw_weights(weights), pca.raw_weights(weights), atol=1e-10)


def test_split_tuning_matches_one_run_and_reuses_every_point(tmp_path, monkeypatch):
    data, folds = _synthetic(True, problems=30, width=200)
    caches = verifier.prepare_folds(data, folds, "full")
    whole = verifier.tune(data, folds, residual=True, fallback=(16, 1.0), caches=caches)

    # Saved caches reload with the same scores; a different key refuses to load.
    verifier.save_caches(tmp_path / "caches", caches, {"pool": "toy"})
    loaded = verifier.load_caches(tmp_path / "caches", data, folds, {"pool": "toy"})
    assert all(np.array_equal(a.residual_validation, b.residual_validation) for a, b in zip(caches, loaded))
    with pytest.raises(ValueError, match="different training pool"):
        verifier.load_caches(tmp_path / "caches", data, folds, {"pool": "other"})

    key = {"pool": "toy", "labels": "real"}
    sizes = verifier.grid_sizes(loaded, data.labels, residual=True)
    verifier.score_grid_part(data, loaded, sizes[:2], data.labels, verifier.PointStore(tmp_path / "pts", key))
    verifier.score_grid_part(data, loaded, sizes[2:], data.labels, verifier.PointStore(tmp_path / "pts", key))
    fits = []
    real = verifier._fit_and_decide
    monkeypatch.setattr(verifier, "_fit_and_decide", lambda *a: fits.append(1) or real(*a))
    merged = verifier.tune(data, folds, residual=True, fallback=(16, 1.0), caches=loaded,
                           store=verifier.PointStore(tmp_path / "pts", key))
    assert (merged.k, merged.c, merged.grid_scores, merged.extensions) == (whole.k, whole.c, whole.grid_scores,
                                                                          whole.extensions)
    starting_grid = len(sizes) * len(verifier.C_GRID)
    assert len(fits) == (len(merged.grid_scores) - starting_grid) * len(caches)  # only extension points are new
    with pytest.raises(ValueError, match="different pool"):
        verifier.PointStore(tmp_path / "pts", {"pool": "toy", "labels": "shuffle-0"}).load()


def test_batched_solver_matches_sklearn_where_the_fit_is_well_determined():
    from analysis import batched_lbfgs

    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 120))
    x = (x - x.mean(0)) / x.std(0)
    y = (x @ rng.normal(size=120) / 6 + rng.logistic(size=300) > 0).astype(int)
    cs = [1e-3, 1e-2, 1e-1, 1.0]
    fits = batched_lbfgs.fit_many(x, y, cs)
    for c, fit in zip(cs, fits):
        reference = verifier._fit_logistic(x, y, c)
        gap = np.max(np.abs(fit.decision_function(x) - reference.decision_function(x)))
        assert gap < 1e-4 * max(1.0, np.max(np.abs(reference.decision_function(x)))), (c, gap)
    # A fit that cannot converge in the allowed iterations is reported as failed.
    assert batched_lbfgs.fit_many(x, y, [100.0], max_iter=3)[0] is None
