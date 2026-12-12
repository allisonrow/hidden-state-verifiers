from dls_project.score.payload import extract_final_payload


def test_extracts_last_complete_final_answer() -> None:
    text = (
        "Example <final_answer>old</final_answer> then final "
        "<final_answer>new</final_answer>"
    )
    result = extract_final_payload(text)
    assert result.status == "ok"
    assert result.payload == "new"
    assert result.format_compliant is False
    assert result.opening_tag_count == 2
    assert text[result.start_character : result.end_character].strip() == "new"


def test_reports_missing_and_empty_payloads() -> None:
    assert extract_final_payload("no tag").status == "missing_final_answer"
    empty = extract_final_payload("<final_answer> </final_answer>")
    assert empty.status == "empty_final_answer"
    assert empty.format_compliant is False


def test_reports_exact_format_and_trailing_text_separately() -> None:
    exact = extract_final_payload("Reasoning <final_answer>42</final_answer>")
    assert exact.status == "ok"
    assert exact.format_compliant is True
    assert exact.trailing_text is False

    trailing = extract_final_payload(
        "<final_answer>42</final_answer> extra explanation"
    )
    assert trailing.status == "ok"
    assert trailing.payload == "42"
    assert trailing.format_compliant is False
    assert trailing.trailing_text is True



def _recover(text: str):
    from dls_project.score.payload import recover_json_payload

    return recover_json_payload(text, extract_final_payload(text))


def test_thinking_response_recovers_bare_json_after_think() -> None:
    answer = '{"solution": {"House 1": {"Name": "Eric"}}}'
    text = "<think>\nEric is in House 1.\n</think>\n\n" + answer
    result = _recover(text)
    assert result is not None
    assert result.payload == answer
    assert text[result.start_character : result.end_character] == answer
    assert result.format_compliant is False


def test_thinking_response_ignores_json_drafts_inside_think() -> None:
    draft = '```json\n{"solution": "draft"}\n```'
    final = '```json\n{"solution": "final"}\n```'
    assert _recover(f"<think>{draft}</think>\nNo answer.") is None
    result = _recover(f"<think>{draft}</think>\n{final}")
    assert result is not None and result.payload == '{"solution": "final"}'


def test_unfinished_thinking_recovers_nothing() -> None:
    assert _recover('<think>\nMaybe ```json\n{"solution": {}}\n``` works') is None


def test_non_thinking_response_wide_json_is_unchanged() -> None:
    answer = '{"solution": {}}'
    result = _recover("  " + answer + "\n")
    assert result is not None and result.payload == answer
