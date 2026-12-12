"""JSON-friendly scoring results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PayloadExtraction:
    status: str
    payload: str | None
    start_character: int | None
    end_character: int | None
    error: str | None = None
    opening_tag_count: int = 0
    closing_tag_count: int = 0
    trailing_text: bool | None = None
    format_compliant: bool = False


@dataclass(frozen=True)
class ScoreResult:
    correct: bool
    parse_status: str
    extracted_payload: str | None
    parsed_answer: Any | None
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

