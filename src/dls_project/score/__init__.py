"""Strict final-answer parsing and domain-specific scoring."""

from .math import score_math
from .types import PayloadExtraction, ScoreResult
from .zebra import score_zebra

__all__ = ["PayloadExtraction", "ScoreResult", "score_math", "score_zebra"]

