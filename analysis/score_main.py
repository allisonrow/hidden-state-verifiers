"""Score every merged main-study run and seal the evaluation scores.

Each raw shard is scored against the frozen answer keys. The main scorer adds
MATH answer handling and ZebraLogic value normalization to the scorer in
``src/dls_project/run/score.py``. Scores for official MATH training problems go to
``artifacts/analysis/labels/train/<run-id>/``. Every other score goes to
``artifacts/analysis/sealed/<run-id>/``, and this command prints only record
counts for those, never correctness.

A shard that was already scored must score identically; a different result
stops the command instead of replacing the file. Re-running after new shards
merge scores only what is new, so the thinking blocks can be scored as they
arrive. Each destination keeps a manifest of file hashes.

Usage, from the project root::

    .venv/bin/python -m analysis.score_main
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from analysis.common import (
    MAIN,
    SEALED,
    TRAIN_LABELS,
    frozen_paths,
    is_training,
    load_assignments,
    read_jsonl,
    sha256_file,
    write_json,
)
from dls_project.io import write_jsonl_atomic
from dls_project.records import ReferenceRecord
from dls_project.run.records import RawGenerationRecord, ScoreRecord
from dls_project.run.score import _score_record
from dls_project.score.math import _as_letter, _boxed_content, _choice_options, _equivalent
from dls_project.score.zebra import (
    ABBREVIATION_MINIMUM, _normalize, _value_error, reference_to_grid,
)

# Training is exclusively MATH. The evaluation version adds ZebraLogic normalization.
TRAINING_SCORING_RULES = "2026-12-03"
SCORING_RULES = "2026-12-05"

# Listed ZebraLogic nationality -> other words for it (adjective or person noun). The listed values
# are brit, dane, german, norwegian, and swede; "germans" and "norwegians" already pass step 1.
NATIONALITY_ALIASES = {
    "brit": {"british", "briton", "britisher"},
    "dane": {"danish"},
    "swede": {"swedish"},
}
NAME_COLUMNS = {"Name", "Children", "Mother"}

# Problem-ID prefix -> the reference's boxed answer, restated.
REFERENCE_ERRATA = {
    "math:algebra:train:00409": "6, 8, 10",           # 6, 8\text{, and }10
    "math:algebra:train:01556": "8.24",               # \approx 8.24 \text{ mph}
    "math:algebra:train:01591": "6.17",               # \boxed{6.17} percent: the word outside the box gave 0.0617
    "math:number_theory:train:00663": "0",            # empty box; the solution concludes no term is prime, option (A) 0
    "math:counting_and_probability:test:00411": "\\frac{12}{5525}",  # \frac{12}{5,\!525}
    "math:geometry:test:00053": "\\frac{\\pi}{4}+2-\\sqrt{2}",       # \frac \pi4+2-\sqrt2
    "math:geometry:test:00330": "8\\sqrt{3}",         # 8\sqrt{3} \text { square inches}
}

_CHOICE_MARK = re.compile(
    r"\s*(?:\\textbf\{\s*\(?([A-E])\)?\s*\}|\\text\{\s*\(?([A-E])\)?\s*\}|\(([A-E])\))"
    r"(?:\s|\\\s|\\,|\\;|\\quad|\\qquad|~)*(.*)$",
    re.S,
)


def respace_boxed(text: str) -> str:
    """Remove whitespace around + and - inside every \\boxed{...}."""

    pieces, cursor = [], 0
    while True:
        start = text.find("\\boxed{", cursor)
        if start < 0:
            pieces.append(text[cursor:])
            return "".join(pieces)
        inner = start + len("\\boxed{")
        depth, index = 1, inner
        while index < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            index += 1
        end = index - 1 if depth == 0 else len(text)
        pieces.append(text[cursor:inner])
        pieces.append(re.sub(r"\s*([+\-])\s*", r"\1", text[inner:end]))
        cursor = end


def reference_erratum(problem_id: str) -> str | None:
    for prefix, box in REFERENCE_ERRATA.items():
        if problem_id.startswith(prefix + ":"):
            return box
    return None


def choice_options(problem_text: str | None) -> dict[str, str]:
    """The frozen scorer's ``\\textbf{(A)}`` options, or options written one
    per line as ``A. value`` or ``(A) value``, letters in order from A."""

    found = _choice_options(problem_text)
    if found:
        return found
    marks = list(re.finditer(r"(?m)^\s*\(?([A-E])[.)]\s+(.+?)\s*$", problem_text or ""))
    letters = [match.group(1) for match in marks]
    if len(letters) >= 2 and letters == list("ABCDE")[: len(letters)]:
        return {match.group(1): match.group(2).strip().strip("$").strip() for match in marks}
    return {}


def choice_accepts(answer: str, reference_answer: str | None, problem_text: str | None) -> dict | None:
    """The 2026-12-03 letter rule: the answer's letter, alone or followed by
    content, maps to exactly one option equal to the reference, and any content
    equals that same option."""

    options = choice_options(problem_text)
    if not options or not answer or not reference_answer:
        return None
    match = _CHOICE_MARK.match(answer)
    if match:
        letter, rest = next(group for group in match.groups()[:3] if group), match.group(4).strip()
    else:
        letter, rest = _as_letter(answer), ""
    if letter is None:
        return None
    if [key for key, body in options.items() if _equivalent(body, reference_answer)] != [letter]:
        return None
    if rest and not _equivalent(rest, options[letter]):
        return None
    return {"choice_letter": letter, "choice_option": options[letter], "choice_with_content": bool(rest)}


def _one_edit(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` differ by exactly one inserted, deleted, or substituted character."""

    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    return any(short == long[:i] + long[i + 1:] for i in range(len(long)))


def equivalent_listed_value(written: str, listed: set[str], column: str) -> str | None:
    """The listed value a written ZebraLogic value stands for under rules 2026-12-05, if exactly one."""

    def bare(text: str) -> str:
        return re.sub(r"[^0-9a-z]", "", text)

    steps = (
        lambda option: len(option) >= 3 and written.startswith(option),
        lambda option: bare(option) == bare(written) and bare(written) != "",
        lambda option: column == "Nationality" and written in NATIONALITY_ALIASES.get(option, ()),
        lambda option: column in NAME_COLUMNS and _one_edit(written, option),
    )
    for step in steps:
        matches = [option for option in sorted(listed) if step(option)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return None  # ambiguous: leave the value as written
    return None


def canonical_zebra_value(written: str, listed: set[str], column: str) -> str:
    """The one value normalization for ZebraLogic, shared by scoring and by both votes.

    ``written`` is already normalized (whitespace collapsed, case folded). A listed value
    is returned as is. Otherwise the frozen rule comes first (a written abbreviation of at
    least ``ABBREVIATION_MINIMUM`` characters of exactly one listed value), then the
    2026-12-05 steps of ``equivalent_listed_value``. Anything else is returned as written,
    so it can never equal a listed value.
    """

    frozen = _frozen_zebra_value(written, listed)
    if frozen in listed:
        return frozen
    return equivalent_listed_value(written, listed, column) or written


def _frozen_zebra_value(written: str, listed: set[str]) -> str:
    """The frozen 2026-11-24 rule alone: a listed value, or an abbreviation of exactly one."""

    if written in listed:
        return written
    if len(written) >= ABBREVIATION_MINIMUM:
        matches = [option for option in listed if option.startswith(written)]
        if len(matches) == 1:
            return matches[0]
    return written


def zebra_equivalent_forms(score: ScoreRecord, reference: ReferenceRecord) -> ScoreRecord:
    """Re-read an invalid_values grid under rules 2026-12-05; any other score is returned unchanged."""

    if score.parse_status != "invalid_values" or not isinstance(score.parsed_answer, dict):
        return score
    truth = reference_to_grid(reference.reference)
    listed: dict[str, set[str]] = {}
    for row in truth.values():
        for column, value in row.items():
            listed.setdefault(column, set()).add(_normalize(value))
    solution = score.parsed_answer["solution"]
    canonical: dict[str, dict[str, str]] = {}
    accepted = []
    for house, row in truth.items():
        canonical[house] = {}
        for column in row:
            written = _normalize(solution[house][column])
            value = canonical_zebra_value(written, listed[column], column)
            canonical[house][column] = value
            if value != _frozen_zebra_value(written, listed[column]):  # accepted only by the 2026-12-05 steps
                accepted.append({"house": house, "column": column, "written": written, "listed": value})
    if not accepted:
        return score
    # Every cell must equal the answer key after normalization; a repeated or unlisted value is invalid.
    value_error = _value_error(canonical, truth)
    correct_cells = sum(canonical[h][c] == _normalize(v) for h, row in truth.items() for c, v in row.items())
    total_cells = sum(map(len, truth.values()))
    return replace(
        score,
        correct=value_error is None and correct_cells == total_cells,
        parse_status="invalid_values" if value_error else "ok",
        error=value_error,
        details={**score.details, "correct_cells": correct_cells,
                 "equivalent_forms_accepted_2026_12_05": accepted,
                 "parse_status_before_equivalent_forms": "invalid_values"},
    )


def score_solution(
    raw: RawGenerationRecord, reference: ReferenceRecord, *, scoring_rules: str = SCORING_RULES,
) -> ScoreRecord:
    """Apply the main scorer and record the rule version for this split."""

    if raw.domain != "math":
        score = zebra_equivalent_forms(_score_record(raw, reference), reference)
    else:
        erratum = reference_erratum(raw.problem_id)
        if erratum is not None:
            reference = replace(reference, reference=f"\\boxed{{{erratum}}}")
        reference = replace(reference, reference=respace_boxed(reference.reference))
        score = _score_record(raw, reference)
        if score.parse_status == "answer_parse_failure":
            retry = _score_record(replace(raw, generated_text=respace_boxed(raw.generated_text)), reference)
            if retry.parse_status != "answer_parse_failure":
                score = replace(
                    score,
                    parse_status=retry.parse_status,
                    parsed_answer=retry.parsed_answer,
                    correct=retry.correct,
                    error=retry.error,
                    details={**retry.details, "respaced_retry": True},
                )
        if erratum is not None:
            score = replace(score, details={**score.details, "reference_erratum": erratum})
        if not score.correct and score.parse_status in ("ok", "answer_parse_failure"):
            answer = _boxed_content(score.extracted_payload or "") or (score.extracted_payload or "")
            choice = choice_accepts(answer, _boxed_content(reference.reference), raw.user_prompt)
            if choice is not None:
                score = replace(score, correct=True, parse_status="ok", error=None, details={
                    **score.details, **choice, "accepted_by": "choice_letter_2026_12_03",
                    "parse_status_before_choice": score.parse_status,
                })
    return replace(score, details={**score.details, "scoring_rules": scoring_rules})


def load_references(paths: list[Path]) -> dict[str, ReferenceRecord]:
    references: dict[str, ReferenceRecord] = {}
    for path in paths:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            record = ReferenceRecord.from_dict(row)
            if record.problem_id in references:
                raise ValueError(f"two references for {record.problem_id}")
            references[record.problem_id] = record
    return references


def _lines(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)


def _write_or_match(path: Path, rows: list[dict[str, Any]]) -> bool:
    """Write a new score shard, or confirm an existing one is identical."""

    if path.exists():
        existing = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if _lines(existing) != _lines(rows):
            raise ValueError(f"re-scoring changed an existing score shard: {path}")
        return False
    write_jsonl_atomic(path, rows)
    return True


def score_run(
    run_dir: Path,
    references: dict[str, ReferenceRecord],
    assignments: dict[str, dict[str, Any]],
    train_root: Path,
    sealed_root: Path,
) -> dict[str, Any]:
    raw_dir = run_dir / "model-run" / "raw"
    run_id = run_dir.name
    counts: Counter = Counter()
    train_correct = 0
    for raw_path in sorted(raw_dir.glob("part-*.jsonl")):
        routed: dict[str, list[dict[str, Any]]] = {"train": [], "sealed": []}
        for row in read_jsonl(raw_path):
            raw = RawGenerationRecord.from_dict(row)
            if raw.run_id != run_id:
                raise ValueError(f"{raw_path} holds run {raw.run_id}, not {run_id}")
            reference = references.get(raw.problem_id)
            if reference is None:
                raise ValueError(f"no frozen reference for {raw.problem_id}")
            training = is_training(raw.problem_id, assignments)
            destination = "train" if training else "sealed"
            rules = TRAINING_SCORING_RULES if training else SCORING_RULES
            score = score_solution(raw, reference, scoring_rules=rules).to_dict()
            routed[destination].append(score)
            if destination == "train" and score["correct"]:
                train_correct += 1
        for destination, rows in routed.items():
            if not rows:
                continue
            root = train_root if destination == "train" else sealed_root
            if _write_or_match(root / run_id / raw_path.name, rows):
                counts[f"{destination}_shards_written"] += 1
            else:
                counts[f"{destination}_shards_unchanged"] += 1
            counts[f"{destination}_solutions"] += len(rows)
    summary: dict[str, Any] = {"run_id": run_id, **counts}
    if counts["train_solutions"]:
        summary["train_correct"] = train_correct
    return summary


def write_manifest(root: Path, *, scoring_rules: str = SCORING_RULES) -> Path:
    """Record the hash and record count of every score shard under ``root``."""

    files = {}
    for path in sorted(root.glob("*/part-*.jsonl")):
        files[path.relative_to(root).as_posix()] = {
            "sha256": sha256_file(path),
            "records": sum(1 for line in path.read_text().splitlines() if line.strip()),
        }
    manifest = root / "manifest.json"
    write_json(manifest, {"scoring_rules": scoring_rules, "files": files})
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", type=Path, default=MAIN)
    parser.add_argument("--train-out", type=Path, default=TRAIN_LABELS)
    parser.add_argument("--sealed-out", type=Path, default=SEALED)
    parser.add_argument("--runs", nargs="*", help="run IDs to score; default every main run")
    args = parser.parse_args(argv)

    references = load_references(frozen_paths("answer-key.jsonl"))
    assignments = load_assignments()
    run_dirs = sorted(
        path for path in args.main.glob("main-*") if (path / "model-run" / "raw").is_dir()
    )
    if args.runs:
        run_dirs = [path for path in run_dirs if path.name in set(args.runs)]
    for run_dir in run_dirs:
        summary = score_run(run_dir, references, assignments, args.train_out, args.sealed_out)
        # Correctness is printed for training labels only; sealed scores show counts.
        print(json.dumps(summary, sort_keys=True))
    for root, rules in ((args.train_out, TRAINING_SCORING_RULES), (args.sealed_out, SCORING_RULES)):
        if root.exists():
            print(f"manifest: {write_manifest(root, scoring_rules=rules)}")


if __name__ == "__main__":
    main()
