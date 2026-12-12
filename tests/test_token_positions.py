import re

import pytest

from dls_project.run.token_positions import (
    _byte_level_decoder,
    choose_summary_token_positions,
    generated_token_offsets,
    validate_decoded_alignment,
)


class _AddedToken:
    def __init__(self, content: str, special: bool) -> None:
        self.content = content
        self.special = special


class _ByteLevelTokenizer:
    """A tiny byte-level vocabulary with Qwen-style added tokens."""

    def __init__(self, pieces: list[bytes]) -> None:
        encoder = {value: character for character, value in _byte_level_decoder().items()}
        self.vocabulary = ["".join(encoder[value] for value in piece) for piece in pieces]
        self.added_tokens_decoder = {
            100: _AddedToken("<think>", False),
            101: _AddedToken("<|im_end|>", True),
        }
        self.all_special_ids = [101]

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self.vocabulary[token_id]


def _offsets(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in re.finditer(r"\S+", text)]


def test_nonthinking_positions_use_reasoning_and_answer_content() -> None:
    text = "Work carefully <final_answer> 42 </final_answer>"
    positions = choose_summary_token_positions(
        text, _offsets(text), prompt_token_count=10, thinking=False
    )

    assert positions.status == "ok"
    assert positions.reasoning_tokens == (10, 11)
    assert positions.reasoning_endpoint == 11
    assert positions.answer_endpoint == 13
    assert positions.answer_start_token == 13
    assert positions.answer_end_token_exclusive == 14
    assert positions.prompt_last_token == 9


def test_thinking_positions_stop_before_closing_think_tag() -> None:
    text = "<think> first second </think> <final_answer> yes </final_answer>"
    positions = choose_summary_token_positions(
        text, _offsets(text), prompt_token_count=4, thinking=True
    )

    assert positions.status == "ok"
    assert positions.reasoning_tokens == (5, 6)
    assert positions.reasoning_endpoint == 6
    assert positions.answer_endpoint == 9


def test_missing_markup_falls_back_and_is_flagged() -> None:
    text = "unfinished answer"
    positions = choose_summary_token_positions(
        text, _offsets(text), prompt_token_count=3, thinking=False
    )

    assert positions.status == "fallback_final_generated_token"
    assert positions.reasoning_endpoint == 4
    assert positions.answer_endpoint == 4
    assert "missing <final_answer>" in positions.notes


def test_untagged_boxed_answer_uses_recovered_reasoning_and_answer_spans() -> None:
    text = r"Work carefully. Final answer: \boxed{42}."
    positions = choose_summary_token_positions(
        text, _offsets(text), prompt_token_count=3, thinking=False
    )

    assert positions.status == "recovered_untagged_answer"
    assert positions.reasoning_tokens == (3, 4, 5, 6)
    assert positions.reasoning_endpoint == 6
    assert positions.answer_endpoint == 7
    assert "recovered untagged boxed MATH answer" in positions.notes


def test_untagged_json_fence_uses_recovered_answer_span() -> None:
    text = 'Reasoning. ```json\n{"solution": {}}\n```'
    positions = choose_summary_token_positions(
        text, _offsets(text), prompt_token_count=2, thinking=False
    )

    assert positions.status == "recovered_untagged_answer"
    assert positions.reasoning_endpoint == 3
    assert positions.answer_start_token is not None
    assert "recovered untagged JSON answer" in positions.notes


def test_incomplete_later_opening_tag_does_not_change_selected_complete_block() -> None:
    text = "reason <final_answer> 7 </final_answer> stray <final_answer>"
    positions = choose_summary_token_positions(
        text, _offsets(text), prompt_token_count=2, thinking=False
    )

    assert positions.status == "ok"
    assert positions.reasoning_tokens == (2,)
    assert positions.reasoning_endpoint == 2
    assert positions.answer_endpoint == 4


def test_decoded_alignment_allows_only_trailing_special_tokens() -> None:
    validate_decoded_alignment([10, 11, 99], [10, 11], {99})

    with pytest.raises(ValueError, match="prefix"):
        validate_decoded_alignment([10, 12, 99], [10, 11], {99})
    with pytest.raises(ValueError, match="non-special"):
        validate_decoded_alignment([10, 11, 12], [10, 11], {99})


def test_empty_decoded_output_falls_back_to_the_prompt() -> None:
    """A solution whose only token is end-of-sequence decodes to nothing."""

    for thinking in (False, True):
        positions = choose_summary_token_positions("", [], prompt_token_count=12, thinking=thinking)
        assert positions.status == "fallback_prompt_only"
        assert positions.reasoning_endpoint == positions.answer_endpoint == 11
        assert positions.reasoning_tokens == (11,)
        assert positions.notes == ("decoded output is empty",)


def test_offsets_follow_a_noncanonical_sampled_split() -> None:
    # The model can sample "(s" + "ons", while re-encoding the text gives
    # "(" + "sons". Offsets must follow the sampled tokens.
    tokenizer = _ByteLevelTokenizer([b" P", b"(s", b"ons", b" >"])
    text = " P(sons >"
    offsets = generated_token_offsets(tokenizer, [0, 1, 2, 3, 101], text)

    assert offsets == [(0, 2), (2, 4), (4, 7), (7, 9), (9, 9)]


def test_offsets_give_split_characters_to_each_partial_token() -> None:
    snowman = "\u2603".encode("utf-8")
    tokenizer = _ByteLevelTokenizer([b"a", snowman[:1], snowman[1:], b"b"])
    text = "<think>a\u2603b"
    offsets = generated_token_offsets(tokenizer, [100, 0, 1, 2, 3], text)

    assert offsets == [(0, 7), (7, 8), (8, 9), (8, 9), (9, 10)]


def test_offsets_handle_text_cut_inside_a_character() -> None:
    snowman = "\u2603".encode("utf-8")
    tokenizer = _ByteLevelTokenizer([b"a", snowman[:2]])
    text = "a\ufffd"
    offsets = generated_token_offsets(tokenizer, [0, 1], text)

    assert offsets == [(0, 1), (1, 2)]


def test_offsets_reject_tokens_that_do_not_decode_to_the_text() -> None:
    tokenizer = _ByteLevelTokenizer([b"a", b"b"])
    with pytest.raises(ValueError, match="do not decode"):
        generated_token_offsets(tokenizer, [0, 1], "ab c")
