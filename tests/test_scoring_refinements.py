"""Scoring refinements of rules 2026-11-24, found in the Stage 2 pilot."""

import json

from dls_project.score.math import score_math
from dls_project.score.payload import select_final_answer
from dls_project.score.zebra import score_zebra


CHOICE_PROBLEM = (
    "The ratio is\n$\\textbf{(A)}\\ \\cos\\ \\alpha\\qquad \\textbf{(B)}\\ \\sin\\ \\alpha\\qquad "
    "\\textbf{(C)}\\ \\cos^2\\alpha\\qquad \\textbf{(D)}\\ \\sin^2\\alpha\\qquad \\textbf{(E)}\\ 1-\\sin\\ \\alpha$"
)
CHOICE_REFERENCE = "So the ratio is $\\boxed{\\cos^2\\alpha}$."
VECTOR_REFERENCE = "The projection is $\\boxed{\\begin{pmatrix} 33/10 \\\\ -11/10 \\end{pmatrix}}$."


def test_thinking_prefers_the_answer_after_think_over_a_quoted_template() -> None:
    text = (
        "<think>The format is <final_answer>\\boxed{your answer}</final_answer>. "
        "Compute.</think>\nSo the answer is $\\boxed{7}$."
    )
    extraction, method = select_final_answer(text, "math", thinking=True)
    assert method == "untagged_boxed_math_response"
    assert extraction.payload == "\\boxed{7}"
    assert score_math(text, "$\\boxed{7}$", thinking=True).correct is True


def test_thinking_falls_back_to_closed_thinking_only_when_no_answer_follows() -> None:
    closed = "<think>Work. So \\boxed{351}.</think>\nCounting the cases: first we"
    extraction, method = select_final_answer(closed, "math", thinking=True)
    assert method == "closed_thinking_fallback"
    assert extraction.payload == "\\boxed{351}"
    assert extraction.format_compliant is False
    assert score_math(closed, "$\\boxed{351}$", thinking=True).correct is True

    unfinished = "<think>Work. So \\boxed{351} maybe, but check"
    result = score_math(unfinished, "$\\boxed{351}$", thinking=True)
    assert result.correct is False
    assert result.details["answer_recovery"] == "none"


def test_non_thinking_selection_is_unchanged() -> None:
    text = "Work \\boxed{3} then \\boxed{4}"
    extraction, method = select_final_answer(text, "math", thinking=False)
    assert (extraction.payload, method) == ("\\boxed{4}", "untagged_boxed_math_response")


def test_choice_letter_counts_when_it_maps_to_the_reference_option() -> None:
    result = score_math("\\boxed{C}", CHOICE_REFERENCE, problem_text=CHOICE_PROBLEM)
    assert result.correct is True
    assert result.details["accepted_by"] == "choice_letter"
    assert result.details["choice_letter"] == "C"

    assert score_math("\\boxed{\\textbf{(C)}}", CHOICE_REFERENCE, problem_text=CHOICE_PROBLEM).correct is True
    assert score_math("\\boxed{D}", CHOICE_REFERENCE, problem_text=CHOICE_PROBLEM).correct is False
    # Without the listed options a bare letter cannot be mapped.
    assert score_math("\\boxed{C}", CHOICE_REFERENCE).correct is False


def test_option_content_counts_when_the_reference_is_a_letter() -> None:
    reference = "The answer is $\\boxed{\\textbf{(C)}}$."
    assert score_math("\\boxed{\\cos^2\\alpha}", reference, problem_text=CHOICE_PROBLEM).correct is True
    assert score_math("\\boxed{\\sin^2\\alpha}", reference, problem_text=CHOICE_PROBLEM).correct is False


def test_choice_letter_is_rejected_when_two_options_match() -> None:
    problem = "Pick $\\textbf{(A)}\\ 2\\qquad \\textbf{(B)}\\ 4/2\\qquad \\textbf{(C)}\\ 3$"
    assert score_math("\\boxed{A}", "$\\boxed{2}$", problem_text=problem).correct is False


def test_tuple_equals_the_same_column_vector() -> None:
    result = score_math("\\boxed{\\left( \\dfrac{33}{10}, -\\dfrac{11}{10} \\right)}", VECTOR_REFERENCE)
    assert result.correct is True
    assert result.details["accepted_by"] == "vector_form"
    assert score_math("\\boxed{(33/10, 11/10)}", VECTOR_REFERENCE).correct is False
    assert score_math("\\boxed{(33/10, -11/10, 0)}", VECTOR_REFERENCE).correct is False


def test_intervals_are_not_compared_as_vectors() -> None:
    assert score_math("\\boxed{[5, \\infty)}", "$\\boxed{(5,\\infty)}$").correct is False


ZEBRA_REFERENCE = {
    "header": ["House", "Name", "Birthday"],
    "rows": [["1", "Eric", "april"], ["2", "Arnold", "sept"], ["3", "Peter", "may"]],
}


def _grid(rows: dict) -> str:
    return "<final_answer>" + json.dumps({"solution": rows}) + "</final_answer>"


def test_unambiguous_abbreviation_of_a_listed_value_counts() -> None:
    result = score_zebra(_grid({
        "House 1": {"Name": "Eric", "Birthday": "apr"},
        "House 2": {"Name": "Arnold", "Birthday": "sep"},
        "House 3": {"Name": "Peter", "Birthday": "may"},
    }), ZEBRA_REFERENCE)
    assert result.correct is True
    assert [item["listed"] for item in result.details["abbreviations_accepted"]] == ["april", "sept"]


def test_short_or_unlisted_values_are_still_wrong() -> None:
    short = score_zebra(_grid({
        "House 1": {"Name": "Eric", "Birthday": "ap"},
        "House 2": {"Name": "Arnold", "Birthday": "sept"},
        "House 3": {"Name": "Peter", "Birthday": "may"},
    }), ZEBRA_REFERENCE)
    assert short.correct is False
    assert short.parse_status == "invalid_values"
    assert short.details["correct_cells"] == 5


def test_ambiguous_abbreviation_is_not_accepted() -> None:
    reference = {"header": ["House", "Month"], "rows": [["1", "march"], ["2", "marchtwo"]]}
    result = score_zebra(_grid({"House 1": {"Month": "mar"}, "House 2": {"Month": "marchtwo"}}), reference)
    assert result.correct is False
    assert result.details["abbreviations_accepted"] == []


def test_zebra_thinking_uses_the_answer_after_think_then_closed_thinking() -> None:
    right = json.dumps({"solution": {
        "House 1": {"Name": "Eric", "Birthday": "april"},
        "House 2": {"Name": "Arnold", "Birthday": "sept"},
        "House 3": {"Name": "Peter", "Birthday": "may"},
    }})
    fenced = "<think>Draft:\n```json\n" + right + "\n```\n</think>\nCut off before the answ"
    result = score_zebra(fenced, ZEBRA_REFERENCE, thinking=True)
    assert result.correct is True
    assert result.details["answer_recovery"] == "closed_thinking_fallback"
    unfinished = "<think>Draft:\n```json\n" + right + "\n```\nstill checking"
    assert score_zebra(unfinished, ZEBRA_REFERENCE, thinking=True).correct is False
