import json

from dls_project.score.zebra import score_zebra


REFERENCE = {
    "header": ["House", "Name", "Color"],
    "rows": [["1", "Alice", "Blue"], ["2", "Bob", "Red"]],
}


def _response(solution: dict, **extra: object) -> str:
    payload = {"solution": solution, **extra}
    return f"Reasoning. <final_answer>{json.dumps(payload)}</final_answer>"


def test_accepts_complete_grid_with_case_and_space_differences() -> None:
    result = score_zebra(
        _response(
            {
                "House 1": {"Name": " alice ", "Color": "blue"},
                "House 2": {"Name": "BOB", "Color": "Red"},
            }
        ),
        REFERENCE,
    )
    assert result.parse_status == "ok"
    assert result.correct is True
    assert result.details["correct_cells"] == 4
    assert result.details["total_cells"] == 4
    assert result.details["format_compliant"] is True


def test_valid_but_wrong_grid_is_not_a_parse_failure() -> None:
    result = score_zebra(
        _response(
            {
                "House 1": {"Name": "Bob", "Color": "Red"},
                "House 2": {"Name": "Alice", "Color": "Blue"},
            }
        ),
        REFERENCE,
    )
    assert result.parse_status == "ok"
    assert result.correct is False
    assert result.details["correct_cells"] == 0


def test_rejects_missing_column_duplicate_value_and_extra_field() -> None:
    missing = score_zebra(
        _response(
            {
                "House 1": {"Name": "Alice"},
                "House 2": {"Name": "Bob", "Color": "Red"},
            }
        ),
        REFERENCE,
    )
    assert missing.parse_status == "invalid_structure"
    assert "columns differ" in missing.error

    duplicate = score_zebra(
        _response(
            {
                "House 1": {"Name": "Alice", "Color": "Blue"},
                "House 2": {"Name": "Alice", "Color": "Red"},
            }
        ),
        REFERENCE,
    )
    # Under rules 2026-11-24 a repeated value is a parsed wrong grid, not a
    # missing answer, and its cells are still counted.
    assert duplicate.parse_status == "invalid_values"
    assert duplicate.correct is False
    assert "duplicate" in duplicate.error
    assert duplicate.details["correct_cells"] == 3

    extra = score_zebra(
        _response(
            {
                "House 1": {"Name": "Alice", "Color": "Blue"},
                "House 2": {"Name": "Bob", "Color": "Red"},
            },
            reasoning="not allowed inside the final payload",
        ),
        REFERENCE,
    )
    assert extra.parse_status == "invalid_structure"
    assert "top-level" in extra.error


def test_rejects_invalid_json() -> None:
    result = score_zebra(
        "<final_answer>{not valid JSON}</final_answer>", REFERENCE
    )
    assert result.correct is False
    assert result.parse_status == "invalid_json"


def test_recovers_untagged_fenced_json_but_marks_format_failure() -> None:
    payload = {
        "solution": {
            "House 1": {"Name": "Alice", "Color": "Blue"},
            "House 2": {"Name": "Bob", "Color": "Red"},
        }
    }
    result = score_zebra(
        f"Here is the grid:\n```json\n{json.dumps(payload)}\n```",
        REFERENCE,
    )

    assert result.parse_status == "ok"
    assert result.correct is True
    assert result.details["format_compliant"] is False
    assert result.details["answer_recovery"] == "untagged_json_response"
    assert result.details["original_payload_status"] == "missing_final_answer"

