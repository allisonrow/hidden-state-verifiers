from dls_project.score.math import score_math


REFERENCE = r"A calculation gives the final value $\boxed{\frac{1}{2}}$."


def test_accepts_symbolically_equivalent_math_answer() -> None:
    result = score_math(
        r"The ratio simplifies. <final_answer>\boxed{2/4}</final_answer>",
        REFERENCE,
    )
    assert result.parse_status == "ok"
    assert result.correct is True


def test_rejects_incorrect_math_answer() -> None:
    result = score_math(
        r"<final_answer>\boxed{3/4}</final_answer>",
        REFERENCE,
    )
    assert result.parse_status == "ok"
    assert result.correct is False


def test_marks_missing_math_payload_as_parse_failure() -> None:
    result = score_math("The answer is one half.", REFERENCE)
    assert result.correct is False
    assert result.parse_status == "missing_final_answer"


def test_recovers_untagged_boxed_math_answer_but_marks_format_failure() -> None:
    result = score_math(
        r"The ratio simplifies, so the final answer is $\boxed{2/4}$.",
        REFERENCE,
    )

    assert result.parse_status == "ok"
    assert result.correct is True
    assert result.details["format_compliant"] is False
    assert result.details["answer_recovery"] == "untagged_boxed_math_response"
    assert result.details["original_payload_status"] == "missing_final_answer"

