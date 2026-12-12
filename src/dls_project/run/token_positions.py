"""Map character spans in decoded output back to saved token positions."""

from __future__ import annotations

import codecs
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

from dls_project.prompts import FINAL_ANSWER_OPEN
from dls_project.score.payload import (
    extract_final_payload,
    recover_boxed_math_payload,
    recover_json_payload,
    select_final_answer,
)


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class SummaryTokenPositions:
    """Combined-sequence positions used by the four activation summaries."""

    status: str
    reasoning_endpoint: int
    answer_endpoint: int
    reasoning_tokens: tuple[int, ...]
    prompt_last_token: int
    answer_start_token: int | None
    answer_end_token_exclusive: int | None
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["reasoning_tokens"] = list(self.reasoning_tokens)
        value["notes"] = list(self.notes)
        return value


def validate_decoded_alignment(
    generated_token_ids: Sequence[int],
    decoded_token_ids: Sequence[int],
    terminal_special_token_ids: Iterable[int],
) -> None:
    """Require decoded text to represent a prefix of the exact generated IDs.

    A tokenizer normally omits a final EOS token when decoding with special
    tokens skipped. Only trailing special tokens are allowed to explain that
    difference; an internal mismatch is an error rather than a guessed map.
    """

    generated = list(generated_token_ids)
    decoded = list(decoded_token_ids)
    special = set(terminal_special_token_ids)
    if generated[: len(decoded)] != decoded:
        raise ValueError("decoded text token IDs do not match the generated-token prefix")
    trailing = generated[len(decoded) :]
    if any(token_id not in special for token_id in trailing):
        raise ValueError("non-special generated tokens are missing from decoded text")


def _byte_level_decoder() -> dict[str, int]:
    """Invert the GPT-2 byte-to-character table that Qwen's tokenizer uses."""

    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    characters = printable[:]
    extra = 0
    for value in range(256):
        if value not in printable:
            printable.append(value)
            characters.append(256 + extra)
            extra += 1
    return {chr(character): value for value, character in zip(printable, characters)}


def generated_token_offsets(
    tokenizer: Any,
    generated_token_ids: Sequence[int],
    text: str,
) -> list[tuple[int, int]]:
    """Return each sampled token's character span in its decoded text.

    The spans come from the token IDs themselves, so a non-canonical sampled
    split is handled exactly. A token holding part of a multi-byte character
    spans that whole character, as the tokenizer's own offsets do. Special
    tokens that decoding skips get an empty span. The tokens must decode to
    exactly ``text``; any difference is an error rather than a guessed map.
    """

    decoder = _byte_level_decoder()
    special = {int(value) for value in tokenizer.all_special_ids}
    added = {
        int(token_id): token
        for token_id, token in getattr(tokenizer, "added_tokens_decoder", {}).items()
    }
    pieces: list[bytes] = []
    for token_id in (int(value) for value in generated_token_ids):
        token = added.get(token_id)
        if token_id in special or (token is not None and getattr(token, "special", False)):
            pieces.append(b"")
        elif token is not None:
            pieces.append(str(getattr(token, "content", token)).encode("utf-8"))
        else:
            pieces.append(bytes(decoder[character] for character in tokenizer.convert_ids_to_tokens(token_id)))

    # Decode one byte at a time so the character index of every byte is
    # known even when the text ends in an incomplete character.
    incremental = codecs.getincrementaldecoder("utf-8")(errors="replace")
    character_of_byte: list[int] = []
    decoded_parts: list[str] = []
    emitted = 0
    for value in b"".join(pieces):
        character_of_byte.append(emitted)
        part = incremental.decode(bytes([value]))
        decoded_parts.append(part)
        emitted += len(part)
    decoded_parts.append(incremental.decode(b"", final=True))
    if "".join(decoded_parts) != text:
        raise ValueError("generated token IDs do not decode to the saved text")

    offsets: list[tuple[int, int]] = []
    position = 0
    for piece in pieces:
        if piece:
            start = character_of_byte[position]
            end = character_of_byte[position + len(piece) - 1] + 1
            offsets.append((start, min(end, len(text))))
        else:
            boundary = character_of_byte[position] if position < len(character_of_byte) else len(text)
            offsets.append((boundary, boundary))
        position += len(piece)
    return offsets


def _content_token_indices(text: str, offsets: Sequence[tuple[int, int]]) -> list[int]:
    return [
        index
        for index, (start, end) in enumerate(offsets)
        if end > start and text[start:end].strip()
    ]


def _tokens_overlapping(
    text: str,
    offsets: Sequence[tuple[int, int]],
    start_character: int,
    end_character: int,
) -> list[int]:
    return [
        index
        for index, (start, end) in enumerate(offsets)
        if end > start
        and end > start_character
        and start < end_character
        and text[max(start, start_character) : min(end, end_character)].strip()
    ]


def choose_summary_token_positions(
    text: str,
    offsets: Sequence[tuple[int, int]],
    *,
    prompt_token_count: int,
    thinking: bool,
    domain: str | None = None,
) -> SummaryTokenPositions:
    """Choose the four summary locations from decoded generated text.

    With ``domain`` given, the answer span is the one the scorer uses
    (``select_final_answer``, rules 2026-11-24). Without it, an older span
    rule applies. The Stage 2 pilot features use that rule, which differs for
    2 of 860 pilot solutions (docs/pilot.md).

    Returned positions index the combined prompt-plus-output replay sequence.
    If the expected answer markup cannot be used, both endpoints fall back to
    the final decoded content token and the status records that fallback.
    """

    if prompt_token_count <= 0:
        raise ValueError("prompt_token_count must be positive")
    if any(start < 0 or end < start or end > len(text) for start, end in offsets):
        raise ValueError("token offsets are outside the decoded text")

    content = _content_token_indices(text, offsets)
    prompt_last = prompt_token_count - 1
    if not content:
        # This includes an output that decodes to nothing, such as a solution
        # whose only token is an end-of-sequence token.
        return SummaryTokenPositions(
            status="fallback_prompt_only",
            reasoning_endpoint=prompt_last,
            answer_endpoint=prompt_last,
            reasoning_tokens=(prompt_last,),
            prompt_last_token=prompt_last,
            answer_start_token=None,
            answer_end_token_exclusive=None,
            notes=(
                "decoded output is empty"
                if not offsets
                else "decoded output contains no non-whitespace content token",
            ),
        )

    notes: list[str] = []
    if domain is not None:
        extraction, method = select_final_answer(text, domain, thinking)
        recovered_untagged = method in (
            "untagged_boxed_math_response", "untagged_json_response", "closed_thinking_fallback"
        )
        if recovered_untagged:
            notes.append(f"answer selected by {method}")
    else:
        extraction = extract_final_payload(text)
        recovered_untagged = False
    if domain is None and extraction.status != "ok":
        original = extraction
        recovered = recover_boxed_math_payload(text, original)
        recovery_note = "recovered untagged boxed MATH answer"
        if recovered is None:
            recovered = recover_json_payload(text, original)
            recovery_note = "recovered untagged JSON answer"
        if recovered is not None:
            extraction = recovered
            recovered_untagged = True
            notes.append(recovery_note)

    if thinking:
        close_start = text.find(THINK_CLOSE)
        if close_start < 0:
            reasoning_start = 0
            reasoning_end = -1
            notes.append("missing </think>")
        else:
            open_start = text.find(THINK_OPEN)
            reasoning_start = (
                open_start + len(THINK_OPEN) if 0 <= open_start < close_start else 0
            )
            reasoning_end = close_start
    else:
        reasoning_start = 0
        if extraction.start_character is None:
            reasoning_end = -1
        elif recovered_untagged:
            reasoning_end = extraction.start_character
        else:
            reasoning_end = extraction.start_character - len(FINAL_ANSWER_OPEN)
        if reasoning_end < 0:
            notes.append("missing <final_answer>")

    answer_tokens: list[int] = []
    if extraction.start_character is not None and extraction.end_character is not None:
        answer_tokens = _tokens_overlapping(
            text,
            offsets,
            extraction.start_character,
            extraction.end_character,
        )
        if not answer_tokens:
            notes.append("final-answer character span contains no content token")
    else:
        notes.append(extraction.status)

    reasoning_tokens: list[int] = []
    if reasoning_end >= reasoning_start:
        reasoning_tokens = _tokens_overlapping(
            text, offsets, reasoning_start, reasoning_end
        )
        if not reasoning_tokens:
            notes.append("reasoning span contains no content token")

    if not reasoning_tokens or not answer_tokens:
        fallback = prompt_token_count + content[-1]
        return SummaryTokenPositions(
            status="fallback_final_generated_token",
            reasoning_endpoint=fallback,
            answer_endpoint=fallback,
            reasoning_tokens=(fallback,),
            prompt_last_token=prompt_last,
            answer_start_token=None,
            answer_end_token_exclusive=None,
            notes=tuple(notes),
        )

    combined_reasoning = tuple(prompt_token_count + index for index in reasoning_tokens)
    combined_answer = [prompt_token_count + index for index in answer_tokens]
    return SummaryTokenPositions(
        status=("recovered_untagged_answer" if recovered_untagged else "ok"),
        reasoning_endpoint=combined_reasoning[-1],
        answer_endpoint=combined_answer[-1],
        reasoning_tokens=combined_reasoning,
        prompt_last_token=prompt_last,
        answer_start_token=combined_answer[0],
        answer_end_token_exclusive=combined_answer[-1] + 1,
        notes=tuple(notes),
    )
