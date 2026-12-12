"""Extract the final machine-readable answer from otherwise free-form text."""

from __future__ import annotations

import re

from dls_project.prompts import FINAL_ANSWER_CLOSE, FINAL_ANSWER_OPEN
from dls_project.score.types import PayloadExtraction


JSON_FENCE_PATTERN = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL
)


def extract_final_payload(text: str) -> PayloadExtraction:
    """Return the last complete final-answer block.

    Choosing the last complete block is deterministic and protects against a
    model mentioning the requested format earlier in its explanation.
    """

    opening_tag_count = text.count(FINAL_ANSWER_OPEN)
    closing_tag_count = text.count(FINAL_ANSWER_CLOSE)
    close_start = text.rfind(FINAL_ANSWER_CLOSE)
    if close_start < 0:
        return PayloadExtraction(
            status="missing_final_answer",
            payload=None,
            start_character=None,
            end_character=None,
            error=f"missing {FINAL_ANSWER_CLOSE}",
            opening_tag_count=opening_tag_count,
            closing_tag_count=closing_tag_count,
        )
    open_start = text.rfind(FINAL_ANSWER_OPEN, 0, close_start)
    if open_start < 0:
        return PayloadExtraction(
            status="missing_final_answer",
            payload=None,
            start_character=None,
            end_character=None,
            error=f"missing {FINAL_ANSWER_OPEN}",
            opening_tag_count=opening_tag_count,
            closing_tag_count=closing_tag_count,
        )

    content_start = open_start + len(FINAL_ANSWER_OPEN)
    trailing_text = bool(
        text[close_start + len(FINAL_ANSWER_CLOSE) :].strip()
    )
    payload = text[content_start:close_start].strip()
    format_compliant = (
        opening_tag_count == 1
        and closing_tag_count == 1
        and not trailing_text
        and bool(payload)
    )
    if not payload:
        return PayloadExtraction(
            status="empty_final_answer",
            payload="",
            start_character=content_start,
            end_character=close_start,
            error="final-answer block is empty",
            opening_tag_count=opening_tag_count,
            closing_tag_count=closing_tag_count,
            trailing_text=trailing_text,
            format_compliant=format_compliant,
        )
    return PayloadExtraction(
        status="ok",
        payload=payload,
        start_character=content_start,
        end_character=close_start,
        opening_tag_count=opening_tag_count,
        closing_tag_count=closing_tag_count,
        trailing_text=trailing_text,
        format_compliant=format_compliant,
    )


def extraction_diagnostics(extraction: PayloadExtraction) -> dict[str, object]:
    """Small, JSON-safe measurements of prompt-format adherence."""

    return {
        "payload_start_character": extraction.start_character,
        "payload_end_character": extraction.end_character,
        "final_answer_opening_tags": extraction.opening_tag_count,
        "final_answer_closing_tags": extraction.closing_tag_count,
        "text_after_final_answer": extraction.trailing_text,
        "format_compliant": extraction.format_compliant,
    }


def recover_boxed_math_payload(
    text: str, original: PayloadExtraction
) -> PayloadExtraction | None:
    """Recover an untagged MATH response only when it contains a boxed answer."""

    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    match = matches[-1]
    brace_start = text.find("{", match.start(), match.end())
    depth = 0
    end = None
    for index in range(brace_start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                end = index + 1
                break
    if end is None:
        return None
    return PayloadExtraction(
        status="ok",
        payload=text[match.start() : end],
        start_character=match.start(),
        end_character=end,
        opening_tag_count=original.opening_tag_count,
        closing_tag_count=original.closing_tag_count,
        trailing_text=original.trailing_text,
        format_compliant=False,
    )


def recover_json_payload(
    text: str, original: PayloadExtraction
) -> PayloadExtraction | None:
    """Recover the last fenced or response-wide JSON object without repairing it.

    In thinking mode the response is the text after the last ``</think>``, so
    both rules apply only there. If thinking never closed, the output has no
    response and nothing is recovered; a JSON block inside unfinished
    reasoning is a draft, not an answer.
    """

    think_close = text.rfind("</think>")
    if think_close >= 0:
        offset = think_close + len("</think>")
    elif "<think>" in text:
        return None
    else:
        offset = 0
    response = text[offset:]

    matches = list(JSON_FENCE_PATTERN.finditer(response))
    if matches:
        match = matches[-1]
        return PayloadExtraction(
            status="ok",
            payload=match.group(1).strip(),
            start_character=offset + match.start(1),
            end_character=offset + match.end(1),
            opening_tag_count=original.opening_tag_count,
            closing_tag_count=original.closing_tag_count,
            trailing_text=original.trailing_text,
            format_compliant=False,
        )

    stripped = response.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    start = offset + response.index(stripped)
    return PayloadExtraction(
        status="ok",
        payload=stripped,
        start_character=start,
        end_character=start + len(stripped),
        opening_tag_count=original.opening_tag_count,
        closing_tag_count=original.closing_tag_count,
        trailing_text=original.trailing_text,
        format_compliant=False,
    )



THINK_CLOSE_TAG = "</think>"


def _shifted(extraction: PayloadExtraction, offset: int, whole: PayloadExtraction) -> PayloadExtraction:
    """Move a section-relative extraction into whole-text coordinates and
    carry the whole response's tag counts for format diagnostics."""

    return PayloadExtraction(
        status=extraction.status,
        payload=extraction.payload,
        start_character=None if extraction.start_character is None else extraction.start_character + offset,
        end_character=None if extraction.end_character is None else extraction.end_character + offset,
        error=extraction.error,
        opening_tag_count=whole.opening_tag_count,
        closing_tag_count=whole.closing_tag_count,
        trailing_text=whole.trailing_text,
        format_compliant=whole.format_compliant and extraction.format_compliant,
    )


def _recover_untagged(section: str, domain: str, whole: PayloadExtraction) -> PayloadExtraction | None:
    if domain == "math":
        return recover_boxed_math_payload(section, whole)
    # The section never contains </think>, so this applies the fenced and
    # response-wide JSON rules to the section alone.
    return recover_json_payload(section, whole)


def _last_answer_in_thinking(thinking_text: str, domain: str, whole: PayloadExtraction) -> PayloadExtraction | None:
    """The last answer written inside closed thinking: the later of the last
    complete final-answer block and the last boxed answer (MATH) or fenced
    JSON object (ZebraLogic). A bare JSON object is not looked for, since it
    cannot be told apart from reasoning text."""

    candidates = []
    tagged = extract_final_payload(thinking_text)
    if tagged.status == "ok":
        candidates.append(tagged)
    if domain == "math":
        boxed = recover_boxed_math_payload(thinking_text, whole)
        if boxed is not None:
            candidates.append(boxed)
    else:
        fences = list(JSON_FENCE_PATTERN.finditer(thinking_text))
        if fences:
            match = fences[-1]
            candidates.append(PayloadExtraction(
                status="ok",
                payload=match.group(1).strip(),
                start_character=match.start(1),
                end_character=match.end(1),
            ))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.end_character or -1)


def select_final_answer(text: str, domain: str, thinking: bool) -> tuple[PayloadExtraction, str]:
    """Choose the answer to score (rules 2026-11-24).

    Non-thinking mode: the last complete final-answer block, otherwise the
    untagged recovery rule for the domain (last boxed answer for MATH; last
    fenced or response-wide JSON object for ZebraLogic).

    Thinking mode: the answer section after the last ``</think>`` is used
    first, with the same rules applied to that section alone. If it holds no
    answer, the last answer inside the closed thinking is used. If thinking
    never closed, there is no answer: unfinished reasoning is a draft.

    Returns the extraction in whole-text coordinates and the method name:
    ``tagged_final_answer``, ``untagged_boxed_math_response``,
    ``untagged_json_response``, ``closed_thinking_fallback``, or ``none``.
    """

    whole = extract_final_payload(text)
    untagged_method = "untagged_boxed_math_response" if domain == "math" else "untagged_json_response"
    if not thinking:
        if whole.status == "ok":
            return whole, "tagged_final_answer"
        recovered = _recover_untagged(text, domain, whole)
        return (recovered, untagged_method) if recovered is not None else (whole, "none")

    close = text.rfind(THINK_CLOSE_TAG)
    if close < 0:
        missing = PayloadExtraction(
            status="missing_final_answer",
            payload=None,
            start_character=None,
            end_character=None,
            error="thinking never closed",
            opening_tag_count=whole.opening_tag_count,
            closing_tag_count=whole.closing_tag_count,
            trailing_text=whole.trailing_text,
        )
        return missing, "none"
    offset = close + len(THINK_CLOSE_TAG)
    section = text[offset:]
    tagged = extract_final_payload(section)
    if tagged.status == "ok":
        return _shifted(tagged, offset, whole), "tagged_final_answer"
    recovered = _recover_untagged(section, domain, whole)
    if recovered is not None:
        return _shifted(recovered, offset, whole), untagged_method
    fallback = _last_answer_in_thinking(text[:close], domain, whole)
    if fallback is not None:
        # An answer inside the thinking never meets the requested format.
        moved = _shifted(fallback, 0, whole)
        return (
            PayloadExtraction(**{**moved.__dict__, "format_compliant": False}),
            "closed_thinking_fallback",
        )
    return (
        PayloadExtraction(
            status="missing_final_answer",
            payload=None,
            start_character=None,
            end_character=None,
            error="no answer after </think> or inside the closed thinking",
            opening_tag_count=whole.opening_tag_count,
            closing_tag_count=whole.closing_tag_count,
            trailing_text=whole.trailing_text,
        ),
        "none",
    )
