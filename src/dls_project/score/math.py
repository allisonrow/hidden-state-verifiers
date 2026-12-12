"""Score a MATH response by symbolic equivalence of its final answer."""

from __future__ import annotations

import re

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

from dls_project.score.payload import (
    extraction_diagnostics,
    recover_boxed_math_payload,
    select_final_answer,
)
from dls_project.score.types import PayloadExtraction
from dls_project.score.types import ScoreResult


def _display_parsed(values: list[object]) -> list[str]:
    return [str(value) for value in values]


def parse_math_reference(reference_solution: str) -> list[object]:
    """Extract the boxed answer from an official MATH solution."""

    return parse(
        reference_solution,
        extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
        fallback_mode="no_fallback",
    )


def score_math(
    generated_text: str,
    reference_solution: str,
    *,
    problem_text: str | None = None,
    thinking: bool = False,
) -> ScoreResult:
    """Score one MATH response.

    Under rules 2026-11-24, the answer is chosen by ``select_final_answer``;
    a multiple-choice letter counts when it maps to exactly one listed option
    and that option equals the reference (or, when the reference is a letter,
    the answer equals that option); and a column or row vector written as a
    tuple counts as the same vector.
    """

    extraction, recovery_method = select_final_answer(generated_text, "math", thinking)
    original = extraction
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
                "original_payload_status": original.status,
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
        gold = parse_math_reference(reference_solution)
        prediction = parse(
            extraction.payload,
            extraction_config=[
                LatexExtractionConfig(boxed_match_priority=0),
                ExprExtractionConfig(),
            ],
            fallback_mode="no_fallback",
        )
    except Exception as error:
        return ScoreResult(
            correct=False,
            parse_status="verification_error",
            extracted_payload=extraction.payload,
            parsed_answer=None,
            error=f"Math-Verify raised {type(error).__name__}: {error}",
            details=diagnostics,
        )

    if not gold:
        return ScoreResult(
            correct=False,
            parse_status="reference_parse_failure",
            extracted_payload=extraction.payload,
            parsed_answer=_display_parsed(prediction),
            error="Math-Verify could not parse the dataset reference answer",
            details=diagnostics,
        )
    if not prediction:
        return ScoreResult(
            correct=False,
            parse_status="answer_parse_failure",
            extracted_payload=extraction.payload,
            parsed_answer=None,
            error="Math-Verify could not parse the generated final answer",
            details=diagnostics,
        )

    try:
        correct = bool(verify(gold, prediction))
    except Exception as error:
        return ScoreResult(
            correct=False,
            parse_status="verification_error",
            extracted_payload=extraction.payload,
            parsed_answer=_display_parsed(prediction),
            error=f"Math-Verify raised {type(error).__name__}: {error}",
            details=diagnostics,
        )
    accepted_by = "math_verify" if correct else None
    extra: dict[str, object] = {}
    if not correct:
        reference_answer = _boxed_content(reference_solution)
        answer = _boxed_content(extraction.payload) or extraction.payload
        choice = _choice_match(answer, reference_answer, problem_text)
        if choice is not None:
            correct, accepted_by = True, "choice_letter"
            extra = choice
        elif _vectors_equal(answer, reference_answer):
            correct, accepted_by = True, "vector_form"
    return ScoreResult(
        correct=correct,
        parse_status="ok",
        extracted_payload=extraction.payload,
        parsed_answer=_display_parsed(prediction),
        details={
            **diagnostics,
            "parsed_reference": _display_parsed(gold),
            "accepted_by": accepted_by,
            **extra,
        },
    )


def _boxed_content(text: str | None) -> str | None:
    if not text:
        return None
    empty = PayloadExtraction(status="missing_final_answer", payload=None, start_character=None, end_character=None)
    boxed = recover_boxed_math_payload(text, empty)
    if boxed is None or boxed.payload is None:
        return None
    inner = boxed.payload
    return inner[inner.index("{") + 1 : -1].strip()


def _equivalent(left: str, right: str) -> bool:
    try:
        config = [LatexExtractionConfig(), ExprExtractionConfig()]
        a = parse(f"${left}$", extraction_config=config, fallback_mode="no_fallback")
        b = parse(f"${right}$", extraction_config=config, fallback_mode="no_fallback")
        return bool(a and b and verify(a, b))
    except Exception:
        return False


def _choice_options(problem_text: str | None) -> dict[str, str]:
    """Options written as ``\\textbf{(A)} ...`` in a MATH problem, when the
    letters appear in order starting from A."""

    if not problem_text:
        return {}
    marks = [
        (match.group(1), match.start(), match.end())
        for match in re.finditer(r"\\(?:textbf|mathrm)\{\(([A-E])\)\s*\}", problem_text)
    ]
    letters = [letter for letter, _, _ in marks]
    if letters != list("ABCDE")[: len(letters)] or len(letters) < 2:
        return {}
    options = {}
    for index, (letter, _, end) in enumerate(marks):
        stop = marks[index + 1][1] if index + 1 < len(marks) else len(problem_text)
        body = problem_text[end:stop]
        body = re.split(r"\$\s*$|\n", body.strip())[0]
        body = re.sub(r"\\qquad|\\quad|\\\s|\$", " ", body).strip()
        options[letter] = body
    return options


def _as_letter(answer: str | None) -> str | None:
    if not answer:
        return None
    text = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}", r"\1", answer)
    text = text.replace("(", "").replace(")", "").replace(" ", "").strip()
    return text.upper() if re.fullmatch(r"[A-Ea-e]", text) else None


def _choice_match(answer: str | None, reference: str | None, problem_text: str | None) -> dict[str, object] | None:
    """Accept a choice letter only when it maps to exactly one option that
    equals the reference, or, when the reference is the letter, an answer that
    equals that option and no other."""

    options = _choice_options(problem_text)
    if not options or not answer or not reference:
        return None
    letter, reference_letter = _as_letter(answer), _as_letter(reference)
    if letter is not None and reference_letter is None:
        matching = [key for key, body in options.items() if _equivalent(body, reference)]
        if matching == [letter]:
            return {"choice_letter": letter, "choice_option": options[letter]}
    if letter is None and reference_letter is not None and reference_letter in options:
        matching = [key for key, body in options.items() if _equivalent(answer, body)]
        if matching == [reference_letter]:
            return {"choice_letter": reference_letter, "choice_option": options[reference_letter]}
    return None


def _vector_entries(text: str | None) -> list[str] | None:
    """Entries of a one-column or one-row matrix, or of a parenthesized tuple."""

    if not text:
        return None
    body = text.strip()
    body = re.sub(r"\\left|\\right", "", body)
    matrix = re.fullmatch(r"\\begin\{([pbv]?matrix)\}(.*)\\end\{\1\}", body, re.S)
    if matrix:
        rows = [row.strip() for row in matrix.group(2).split("\\\\") if row.strip()]
        cells = [cell.strip() for row in rows for cell in row.split("&")]
        if len(rows) == 1 or all("&" not in row for row in rows):
            return cells if len(cells) >= 2 else None
        return None
    if body.startswith("(") and body.endswith(")"):
        cells = [cell.strip() for cell in body[1:-1].split(",")]
        return cells if len(cells) >= 2 and all(cells) else None
    return None


def _vectors_equal(answer: str | None, reference: str | None) -> bool:
    """A vector written as a tuple equals the same vector written as a matrix.
    Applies only when at least one side is a matrix, so intervals are never
    compared this way."""

    if not answer or not reference or ("matrix" not in answer and "matrix" not in reference):
        return False
    left, right = _vector_entries(answer), _vector_entries(reference)
    if not left or not right or len(left) != len(right):
        return False
    return all(_equivalent(a, b) for a, b in zip(left, right))
