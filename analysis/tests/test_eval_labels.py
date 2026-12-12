"""The evaluation-label gate: pinned-manifest checks, audit completeness, and re-pinning after rescoring.

Everything here is synthetic and lives in a temporary folder; no main-study label is read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import lock_labels, main_eval, splits  # noqa: E402
from analysis.common import sha256_file, write_json  # noqa: E402
from analysis.lock_labels import UnresolvedAudit, lock_evaluation  # noqa: E402
from analysis.score_main import SCORING_RULES, write_manifest  # noqa: E402

RUN = "main-synthetic-run-v1"
LABELS = {"s0": True, "s1": False, "s2": True, "s3": False}


def _row(sid, correct):
    return {"solution_id": sid, "problem_id": f"p-{sid}", "correct": correct, "parse_status": "ok",
            "details": {"scoring_rules": SCORING_RULES}}


def _write_shards(sealed: Path, labels: dict) -> None:
    (sealed / RUN).mkdir(parents=True, exist_ok=True)
    items = sorted(labels.items())
    for part, chunk in enumerate((items[:2], items[2:])):
        (sealed / RUN / f"part-{part:04d}.jsonl").write_text("".join(json.dumps(_row(s, c)) + "\n" for s, c in chunk))


@pytest.fixture
def gate(tmp_path):
    frozen, sealed, audit = tmp_path / "frozen", tmp_path / "sealed", tmp_path / "audit"
    frozen.mkdir()
    _write_shards(sealed, LABELS)
    write_manifest(sealed)
    pinned = splits.pin_sealed_manifest(frozen, sealed)["sealed_manifest_sha256"]
    audit.mkdir()
    write_json(audit / "sample-plan.json", {"runs": {RUN: {"solutions": 4}}, "sealed_manifest_sha256": pinned,
                                            "cases": 2})
    (audit / "index.jsonl").write_text("".join(
        json.dumps({"case": f"case-{s}", "run_id": RUN, "solution_id": s}) + "\n" for s in ("s0", "s1")))
    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_text("".join(json.dumps({"case": f"case-{s}", "rule_label_correct": LABELS[s],
                                            "agrees_with_automated_label": True}) + "\n" for s in ("s0", "s1")))
    return frozen, sealed, audit, verdicts


def _env(frozen, sealed):
    return main_eval.Env(frozen=frozen, sealed=sealed, assignments={}, problems={}, stream=lambda *a: None,
                         residual_matrix=lambda *a: None)


def test_resolved_audit_locks_and_the_evaluation_reads_the_locked_labels(gate):
    frozen, sealed, audit, verdicts = gate
    lock = lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    assert lock["sealed_manifest_sha256"] == sha256_file(sealed / "manifest.json")
    rows = main_eval._sealed_rows(_env(frozen, sealed), RUN)
    assert {s: r["correct"] for s, r in rows.items()} == LABELS


def test_a_shard_changed_before_locking_is_refused(gate):
    frozen, sealed, audit, verdicts = gate
    shard = sealed / RUN / "part-0000.jsonl"
    rows = [json.loads(line) for line in shard.read_text().splitlines()]
    rows[0]["correct"] = not rows[0]["correct"]  # a label edited after the pin, manifest untouched
    shard.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(splits.LeakageError, match="differ from their manifest hashes"):
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    assert not (frozen / "eval-labels.json").exists()
    with pytest.raises(splits.LeakageError):
        main_eval._sealed_rows(_env(frozen, sealed), RUN)


def test_a_missing_or_extra_shard_is_refused(gate):
    frozen, sealed, audit, verdicts = gate
    extra = sealed / RUN / "part-0009.jsonl"
    extra.write_text(json.dumps(_row("s9", True)) + "\n")
    with pytest.raises(splits.LeakageError, match="extra"):
        splits.verified_sealed_root(frozen, sealed)
    extra.unlink()
    (sealed / RUN / "part-0001.jsonl").unlink()
    with pytest.raises(splits.LeakageError, match="missing"):
        splits.verified_sealed_root(frozen, sealed)


def test_missing_verdicts_block_the_lock(gate):
    frozen, sealed, audit, verdicts = gate
    verdicts.write_text(verdicts.read_text().splitlines()[0] + "\n")  # only case-s0 has a verdict
    with pytest.raises(UnresolvedAudit, match="1 of 2 audit cases have no verdict"):
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    assert not (frozen / "eval-labels.json").exists()
    with pytest.raises(UnresolvedAudit, match="no verdict"):
        lock_evaluation([RUN], [], audit, frozen, sealed)


def test_malformed_unresolved_and_conflicting_verdicts_block_the_lock(gate):
    frozen, sealed, audit, verdicts = gate
    rows = [json.loads(line) for line in verdicts.read_text().splitlines()]
    malformed = [dict(rows[0], rule_label_correct="yes"), rows[1]]
    verdicts.write_text("".join(json.dumps(r) + "\n" for r in malformed))
    with pytest.raises(UnresolvedAudit, match="lack boolean"):
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    disagrees = [dict(rows[0], rule_label_correct=not LABELS["s0"], agrees_with_automated_label=False), rows[1]]
    verdicts.write_text("".join(json.dumps(r) + "\n" for r in disagrees))
    with pytest.raises(UnresolvedAudit, match="differs from the verdict's rule label"):
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    other = verdicts.parent / "other.jsonl"
    other.write_text(json.dumps(dict(rows[0], note="second opinion")) + "\n")
    verdicts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(UnresolvedAudit, match="conflicting verdicts"):
        lock_evaluation([RUN], [verdicts, other], audit, frozen, sealed)
    assert not (frozen / "eval-labels.json").exists()


def test_a_rescored_manifest_needs_a_new_pin_and_a_rebuilt_checklist(gate):
    frozen, sealed, audit, verdicts = gate
    lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    # A scorer rule change flips s0, and rescoring rewrites the shard and the manifest.
    _write_shards(sealed, {**LABELS, "s0": False})
    write_manifest(sealed)
    with pytest.raises(splits.LeakageError, match="not the pinned one"):
        splits.verified_sealed_root(frozen, sealed)
    with pytest.raises(splits.LeakageError, match="already pins another"):  # no silent re-pin
        splits.pin_sealed_manifest(frozen, sealed)
    (frozen / splits.SEALED_PIN).unlink()
    splits.pin_sealed_manifest(frozen, sealed)
    splits.verified_sealed_root(frozen, sealed)  # accepted now
    with pytest.raises(splits.LeakageError, match="different sealed manifest"):  # the old lock no longer counts
        main_eval._sealed_rows(_env(frozen, sealed), RUN)
    with pytest.raises(UnresolvedAudit, match="rebuild it"):  # checklist from the old manifest
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    plan = json.loads((audit / "sample-plan.json").read_text())
    write_json(audit / "sample-plan.json", {**plan, "sealed_manifest_sha256": sha256_file(sealed / "manifest.json")})
    with pytest.raises(UnresolvedAudit, match="differs from the verdict's rule label"):  # verdict says True
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    rows = [json.loads(line) for line in verdicts.read_text().splitlines()]
    rows[0].update(rule_label_correct=False)
    verdicts.write_text("".join(json.dumps(r) + "\n" for r in rows))
    lock = lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    assert lock["superseded"] and main_eval._sealed_rows(_env(frozen, sealed), RUN)["s0"]["correct"] is False


def test_nothing_is_read_without_a_pinned_manifest(gate):
    frozen, sealed, audit, verdicts = gate
    (frozen / splits.SEALED_PIN).unlink()
    with pytest.raises(splits.LeakageError, match="stay closed"):
        lock_evaluation([RUN], [verdicts], audit, frozen, sealed)
    write_json(frozen / splits.SEALED_PIN, {})
    with pytest.raises(splits.LeakageError, match="pins no sealed manifest"):
        splits.verified_sealed_root(frozen, sealed)
    assert lock_labels.EVAL_LOCK_NAME == "eval-labels.json"
