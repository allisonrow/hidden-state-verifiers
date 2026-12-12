"""Strict full-grid scoring for ZebraLogic."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Mapping

from dls_project.score.payload import (
    extraction_diagnostics,
    select_final_answer,
)
from dls_project.score.types import ScoreResult


# Shortest prefix accepted as an abbreviation of a listed value.
ABBREVIATION_MINIMUM = 3


def _normalize(value: str) -> str:
    return " ".join(value.split()).casefold()


def reference_to_grid(reference: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    header = list(reference.get("header", []))
    rows = list(reference.get("rows", []))
    if not header or header[0] != "House" or not rows:
        raise ValueError("reference is not a valid ZebraLogic table")
    if any(len(row) != len(header) for row in rows):
        raise ValueError("reference contains a row with the wrong width")
    return {
        f"House {index}": {
            str(header[column]): str(row[column])
            for column in range(1, len(header))
        }
        for index, row in enumerate(rows, start=1)
    }


def _structure_error(
    prediction: object, truth: dict[str, dict[str, str]]
) -> str | None:
    """Shape problems: the grid cannot be read as the requested table."""

    if not isinstance(prediction, dict):
        return "final JSON must be an object"
    if set(prediction) != {"solution"}:
        return "top-level JSON must contain only the 'solution' field"
    solution = prediction["solution"]
    if not isinstance(solution, dict):
        return "'solution' must be an object"
    if set(solution) != set(truth):
        missing = sorted(set(truth) - set(solution))
        extra = sorted(set(solution) - set(truth))
        return f"house fields differ; missing={missing}, extra={extra}"

    for house, expected_row in truth.items():
        predicted_row = solution[house]
        if not isinstance(predicted_row, dict):
            return f"{house} must contain an object"
        if set(predicted_row) != set(expected_row):
            missing = sorted(set(expected_row) - set(predicted_row))
            extra = sorted(set(predicted_row) - set(expected_row))
            return f"{house} columns differ; missing={missing}, extra={extra}"
        if any(not isinstance(value, str) or not value.strip() for value in predicted_row.values()):
            return f"{house} contains a non-text or empty value"
    return None


def _canonical_values(
    solution: Mapping[str, Mapping[str, str]], truth: dict[str, dict[str, str]]
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    """Map each predicted value to a listed value of its column.

    A value counts as a listed value when it equals one after collapsing
    whitespace and ignoring case, or when it is a prefix of at least
    ``ABBREVIATION_MINIMUM`` characters of exactly one listed value in that
    column (rules 2026-11-24; for example ``apr`` for a listed ``april``).
    Anything else is kept as written.
    """

    listed: dict[str, set[str]] = defaultdict(set)
    for row in truth.values():
        for column, value in row.items():
            listed[column].add(_normalize(value))
    canonical: dict[str, dict[str, str]] = {}
    accepted: list[dict[str, str]] = []
    for house in truth:
        canonical[house] = {}
        for column in truth[house]:
            written = _normalize(solution[house][column])
            value = written
            if written not in listed[column] and len(written) >= ABBREVIATION_MINIMUM:
                matches = [option for option in listed[column] if option.startswith(written)]
                if len(matches) == 1:
                    value = matches[0]
                    accepted.append(
                        {"house": house, "column": column, "written": written, "listed": value}
                    )
            canonical[house][column] = value
    return canonical, accepted


def _value_error(
    canonical: dict[str, dict[str, str]], truth: dict[str, dict[str, str]]
) -> str | None:
    """Value problems: a column repeats a value or uses one the puzzle does
    not list. The grid is still a parsed answer."""

    expected_values: dict[str, set[str]] = defaultdict(set)
    predicted_values: dict[str, list[str]] = defaultdict(list)
    for house in truth:
        for column, value in truth[house].items():
            expected_values[column].add(_normalize(value))
            predicted_values[column].append(canonical[house][column])
    for column, values in predicted_values.items():
        if len(set(values)) != len(values):
            return f"column {column!r} contains a duplicate value"
        if set(values) != expected_values[column]:
            return f"column {column!r} contains an unknown or missing value"
    return None


def score_zebra(
    generated_text: str, reference: Mapping[str, Any], *, thinking: bool = False
) -> ScoreResult:
    """Score one ZebraLogic response as an exact, complete grid.

    The answer is chosen by ``select_final_answer``. A grid with the right
    houses and columns but a repeated or unlisted value is a parsed wrong
    answer with status ``invalid_values`` and real cell counts, not a missing
    answer (rules 2026-11-24).
    """

    extraction, recovery_method = select_final_answer(generated_text, "zebra", thinking)
    if recovery_method == "none":
        return ScoreResult(
            correct=False,
            parse_status=extraction.status,
            extracted_payload=extraction.payload,
            parsed_answer=None,
            error=extraction.error,
            details={
                **extraction_diagnostics(extraction),
                "answer_recovery": "none",
                "original_payload_status": extraction.status,
            },
        )

    diagnostics = {
        **extraction_diagnostics(extraction),
        "answer_recovery": recovery_method,
        "original_payload_status": (
            "ok" if recovery_method == "tagged_final_answer" else "missing_final_answer"
        ),
    }
    try:
        prediction = json.loads(extraction.payload)
    except json.JSONDecodeError as error:
        return ScoreResult(
            correct=False,
            parse_status="invalid_json",
            extracted_payload=extraction.payload,
            parsed_answer=None,
            error=str(error),
            details=diagnostics,
        )

    try:
        truth = reference_to_grid(reference)
    except ValueError as error:
        return ScoreResult(
            correct=False,
            parse_status="reference_error",
            extracted_payload=extraction.payload,
            parsed_answer=prediction,
            error=str(error),
            details=diagnostics,
        )
    total_cells = sum(map(len, truth.values()))
    structure_error = _structure_error(prediction, truth)
    if structure_error:
        return ScoreResult(
            correct=False,
            parse_status="invalid_structure",
            extracted_payload=extraction.payload,
            parsed_answer=prediction,
            error=structure_error,
            details={**diagnostics, "correct_cells": None, "total_cells": total_cells},
        )

    solution = prediction["solution"]
    canonical, abbreviations = _canonical_values(solution, truth)
    correct_cells = sum(
        canonical[house][column] == _normalize(expected)
        for house, row in truth.items()
        for column, expected in row.items()
    )
    value_error = _value_error(canonical, truth)
    return ScoreResult(
        correct=value_error is None and correct_cells == total_cells,
        parse_status="invalid_values" if value_error else "ok",
        extracted_payload=extraction.payload,
        parsed_answer=prediction,
        error=value_error,
        details={
            **diagnostics,
            "correct_cells": correct_cells,
            "total_cells": total_cells,
            "abbreviations_accepted": abbreviations,
        },
    )
