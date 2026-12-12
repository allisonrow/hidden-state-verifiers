"""Lock audited labels by hash (``docs/analysis-plan.md``).

Training labels: each locked run records the hash and record count of every
training score shard, the scoring rules version, and the audit verdict files
that cover it. Locking a run again must reproduce the same hashes, so a locked
label can never change silently. Fitting reads training labels only through
``analysis.splits``, which refuses any run that is not locked.

Evaluation labels (``--evaluation``, only after the sealed manifest is pinned):

- The sealed folder must pass ``splits.verified_sealed_root``: its manifest is
  the pinned one, and every shard path and hash matches it, checked before any
  label is read.
- The audit checklist (``analysis.audit_train --evaluation``) must have been
  built from that same manifest.
- Every audit case of the locked runs needs a resolved verdict: a verdict row
  with boolean ``rule_label_correct`` and ``agrees_with_automated_label``, and
  a current label equal to ``rule_label_correct``. A disagreement is resolved
  only by a scorer rule change, rescoring, a new pin, and a rebuilt checklist,
  never by locking over it.

``--pin-sealed`` writes ``artifacts/analysis/frozen/sealed-labels.json`` for the
current sealed manifest. Run it once tuning, fits, and settings are final.

Usage::

    .venv/bin/python -m analysis.lock_labels --runs <run-id> ... --verdicts <file> ...
    .venv/bin/python -m analysis.lock_labels --evaluation --runs <run-id> ... --verdicts <file> ...
    .venv/bin/python -m analysis.lock_labels --pin-sealed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.common import (
    ANALYSIS_FROZEN,
    AUDIT,
    ROOT,
    SEALED,
    TRAIN_LABELS,
    read_jsonl,
    sha256_file,
    write_json,
)
from analysis.score_main import SCORING_RULES, TRAINING_SCORING_RULES

LOCK = ANALYSIS_FROZEN / "train-labels.json"
EVAL_LOCK_NAME = "eval-labels.json"
EVAL_LOCK = ANALYSIS_FROZEN / EVAL_LOCK_NAME
EVAL_AUDIT = AUDIT / "main-eval-labels"
VERDICT_FIELDS = ("rule_label_correct", "agrees_with_automated_label")


class UnresolvedAudit(RuntimeError):
    """The evaluation labels cannot be locked until every audit case is resolved."""


def run_entry(run_dir: Path, *, scoring_rules: str = SCORING_RULES) -> dict:
    files = {}
    correct = records = 0
    for path in sorted(run_dir.glob("part-*.jsonl")):
        rows = read_jsonl(path)
        rules = {row["details"]["scoring_rules"] for row in rows}
        if rules != {scoring_rules}:
            raise ValueError(f"{path} was scored under {rules}, expected {scoring_rules}")
        files[path.name] = {"sha256": sha256_file(path), "records": len(rows)}
        records += len(rows)
        correct += sum(bool(row["correct"]) for row in rows)
    if not files:
        raise ValueError(f"no labels in {run_dir}")
    return {"scoring_rules": scoring_rules, "files": files, "records": records, "correct": correct}


def lock(runs: list[str], verdicts: list[Path], labels: Path = TRAIN_LABELS, path: Path = LOCK,
         record: str = "docs/main-training-label-audit.md") -> dict:
    current = json.loads(path.read_text()) if path.exists() else {"runs": {}, "audit_verdicts": {}}
    for run in runs:
        entry = run_entry(labels / run, scoring_rules=TRAINING_SCORING_RULES)
        previous = current["runs"].get(run)
        if previous is not None and previous["files"] != entry["files"]:
            raise ValueError(f"{run} is already locked with different labels")
        current["runs"][run] = entry
    for verdict in verdicts:
        key = verdict.resolve().relative_to(ROOT).as_posix()
        current["audit_verdicts"][key] = sha256_file(verdict)
    current["audit_record"] = record
    current["duplicate_verdicts"] = "artifacts/analysis/frozen/math-near-duplicate-verdicts.json"
    write_json(path, current)
    return current


# Evaluation labels ------------------------------------------------------------------------------------


def _key(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:  # a temporary folder in tests and the rehearsal
        return str(path.resolve())


def load_verdicts(paths: list[Path]) -> dict[str, dict]:
    """Verdict rows by case; two different rows for one case are an error."""

    verdicts: dict[str, dict] = {}
    for path in paths:
        for row in read_jsonl(path):
            previous = verdicts.get(row["case"])
            if previous is not None and previous != row:
                raise UnresolvedAudit(f"conflicting verdicts for case {row['case']}")
            verdicts[row["case"]] = row
    return verdicts


def audit_problems(runs: list[str], audit_dir: Path, verdict_paths: list[Path], root: Path,
                   manifest_sha256: str) -> list[str]:
    """Every reason the audit of ``runs`` is not yet resolved; empty when it is."""

    plan_path = audit_dir / "sample-plan.json"
    if not plan_path.exists():
        return [f"no audit checklist in {audit_dir}; run `python -m analysis.audit_train --evaluation`"]
    plan = json.loads(plan_path.read_text())
    if plan.get("sealed_manifest_sha256") != manifest_sha256:
        return ["the audit checklist was built from a different sealed manifest; rebuild it with "
                "`python -m analysis.audit_train --evaluation` (verdicts carry over by case)"]
    problems = [f"{run}: not in the audit checklist" for run in runs if run not in plan["runs"]]
    cases = [row for row in read_jsonl(audit_dir / "index.jsonl") if row["run_id"] in set(runs)]
    verdicts = load_verdicts(verdict_paths)
    labels: dict[str, bool] = {}
    for run in sorted({row["run_id"] for row in cases}):
        for path in sorted((root / run).glob("part-*.jsonl")):
            labels.update({row["solution_id"]: bool(row["correct"]) for row in read_jsonl(path)})
    missing, malformed, unresolved = [], [], []
    for case in cases:
        verdict = verdicts.get(case["case"])
        if verdict is None:
            missing.append(case["case"])
        elif not all(isinstance(verdict.get(field), bool) for field in VERDICT_FIELDS):
            malformed.append(case["case"])
        elif verdict["rule_label_correct"] != labels[case["solution_id"]]:
            unresolved.append(case["case"])
    if missing:
        problems.append(f"{len(missing)} of {len(cases)} audit cases have no verdict, e.g. {missing[:3]}")
    if malformed:
        problems.append(f"{len(malformed)} verdicts lack boolean {' and '.join(VERDICT_FIELDS)}, "
                        f"e.g. {malformed[:3]}")
    if unresolved:
        problems.append(f"{len(unresolved)} cases have a label that differs from the verdict's rule label, "
                        f"e.g. {unresolved[:3]}; change the scorer rules, rescore, pin the new manifest, "
                        "then rebuild the checklist")
    return problems


def lock_evaluation(runs: list[str], verdict_paths: list[Path], audit_dir: Path = EVAL_AUDIT,
                    frozen: Path = ANALYSIS_FROZEN, sealed: Path = SEALED) -> dict:
    """Write ``eval-labels.json`` for ``runs`` once the manifest checks and the audit are resolved."""

    from analysis import splits

    root, manifest = splits.verified_sealed_root(frozen, sealed)  # before any label is read
    manifest_sha256 = sha256_file(root / "manifest.json")
    problems = audit_problems(runs, audit_dir, verdict_paths, root, manifest_sha256)
    if problems:
        raise UnresolvedAudit("; ".join(problems))
    path = frozen / EVAL_LOCK_NAME
    current = json.loads(path.read_text()) if path.exists() else {}
    if current.get("sealed_manifest_sha256") != manifest_sha256:
        # A lock made under a replaced manifest is kept for the record and the lock starts again.
        superseded = current.get("superseded", []) + ([{k: v for k, v in current.items() if k != "superseded"}]
                                                       if current else [])
        current = {"runs": {}, "audit_verdicts": {}, "superseded": superseded}
    for run in runs:
        entry = run_entry(root / run)
        listed = {rel.split("/", 1)[1]: info["sha256"] for rel, info in manifest.items() if rel.startswith(run + "/")}
        if {name: info["sha256"] for name, info in entry["files"].items()} != listed:
            raise splits.LeakageError(f"{run}: shards changed after the manifest check")
        previous = current["runs"].get(run)
        if previous is not None and previous["files"] != entry["files"]:
            raise ValueError(f"{run} is already locked with different labels")
        current["runs"][run] = entry
    current["audit_verdicts"].update({_key(p): sha256_file(p) for p in verdict_paths})
    current.update({
        "sealed_manifest_sha256": manifest_sha256,
        "audit_plan_sha256": sha256_file(audit_dir / "sample-plan.json"),
        "audit_index_sha256": sha256_file(audit_dir / "index.jsonl"),
        "audit_record": "docs/main-evaluation-label-audit.md",
    })
    write_json(path, current)
    return current


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--verdicts", nargs="*", type=Path, default=[])
    parser.add_argument("--evaluation", action="store_true",
                        help="lock audited evaluation labels in eval-labels.json (after --pin-sealed)")
    parser.add_argument("--audit", type=Path, default=EVAL_AUDIT, help="evaluation audit folder")
    parser.add_argument("--pin-sealed", action="store_true",
                        help="pin the current sealed manifest; sealed labels stay closed until then")
    args = parser.parse_args(argv)
    if args.pin_sealed:
        from analysis import splits

        print(json.dumps(splits.pin_sealed_manifest(), indent=2))
        return
    if not args.runs:
        parser.error("--runs is required")
    if args.evaluation:
        lock_evaluation(args.runs, args.verdicts, args.audit)
        print(f"lock file: {EVAL_LOCK}")
        return
    result = lock(args.runs, args.verdicts)
    for run in args.runs:
        entry = result["runs"][run]
        print(f"locked {run}: {entry['records']} labels, {entry['correct']} correct, {len(entry['files'])} shards")
    print(f"lock file: {LOCK}")


if __name__ == "__main__":
    main()
