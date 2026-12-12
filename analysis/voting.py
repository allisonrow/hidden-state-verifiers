"""Majority vote that never reads the answer key (``docs/analysis-plan.md``).

Each candidate's answer is extracted with the frozen scorer's answer
selection (``select_final_answer``), using only the problem and the response:

- MATH: the extracted answer is parsed by Math-Verify with the scorer's
  settings, retrying once with spaces around + and - removed inside
  ``\\boxed{}`` (rules ``2026-11-30``). A multiple-choice letter that names an
  option listed in the problem stands for that option's content. Candidates are
  taken in sample order, and each joins the first group whose first member it
  is equivalent to (Math-Verify ``verify``), so ``1/2`` and ``0.5`` are one vote.
- ZebraLogic: the JSON grid must have the requested houses and columns; each
  value is normalized against the allowed values printed in the puzzle text
  with the scorer's own function (``analysis.score_main.canonical_zebra_value``,
  rules 2026-12-05: whitespace and case, abbreviations, and the equivalent forms).
  A grid with a repeated or unlisted value is invalid and abstains.

Unreadable or invalid answers abstain. The largest group wins; a tie goes to
the group with the higher average mean token log probability, then to the
group whose earliest member has the lower sample index. Within the winning
group, the candidate with the highest mean log probability is selected (then
the lower sample index). If every candidate abstains, the candidate with the
highest mean log probability is selected. The answer key is used only later,
to score the selected candidate.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Hashable, Sequence

from analysis.common import ROOT  # noqa: F401  (puts src/ on the path)
from analysis.score_main import canonical_zebra_value, respace_boxed
from dls_project.score.math import _as_letter, _boxed_content, _choice_options
from dls_project.score.payload import select_final_answer
from dls_project.score.zebra import _normalize, _structure_error
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

ANSWER_CONFIG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
OPTION_CONFIG = [LatexExtractionConfig(), ExprExtractionConfig()]
VALUE_LINE = re.compile(r"^\s*-\s+[^:\n]*:\s*((?:`[^`]*`\s*,?\s*)+)$", re.M)


@dataclass(frozen=True)
class Candidate:
    sample_index: int
    mean_logprob: float
    answer: Any  # parsed MATH answer, canonical grid tuple, or None to abstain


def _safe_parse(text: str, config) -> list:
    try:
        return parse(text, extraction_config=config, fallback_mode="no_fallback")
    except Exception:
        return []


def final_answer_payload(text: str, domain: str, thinking: bool) -> str | None:
    extraction, method = select_final_answer(text, domain, thinking)
    return extraction.payload or None if method != "none" else None


def math_answer(text: str, thinking: bool, problem_text: str) -> list | None:
    """Parsed answer of one MATH response, or ``None`` to abstain."""
    return math_payload_answer(final_answer_payload(text, "math", thinking), problem_text)


def math_payload_answer(payload: str | None, problem_text: str) -> list | None:
    if not payload:
        return None
    options = _choice_options(problem_text)
    letter = _as_letter(_boxed_content(payload) or payload)
    if options and letter in options:
        parsed = _safe_parse(f"${options[letter]}$", OPTION_CONFIG)
        return parsed or None
    parsed = _safe_parse(payload, ANSWER_CONFIG) or _safe_parse(respace_boxed(payload), ANSWER_CONFIG)
    return parsed or None


def puzzle_schema(problem_text: str, columns: Sequence[str]) -> dict[str, set[str]]:
    """Allowed values per answer column, read from the puzzle's value lists in order."""

    lists = [re.findall(r"`([^`]*)`", match.group(1)) for match in VALUE_LINE.finditer(problem_text)]
    if len(lists) != len(columns):
        raise ValueError(f"found {len(lists)} value lists for {len(columns)} columns")
    return {column: {_normalize(v) for v in values} for column, values in zip(columns, lists)}


def zebra_answer(text: str, thinking: bool, schema: dict[str, set[str]], houses: int) -> tuple | None:
    """Canonical grid of one ZebraLogic response, or ``None`` to abstain."""
    return zebra_payload_answer(final_answer_payload(text, "zebra", thinking), schema, houses)


def zebra_payload_answer(payload: str | None, schema: dict[str, set[str]], houses: int) -> tuple | None:
    if not payload:
        return None
    try:
        prediction = json.loads(payload)
    except json.JSONDecodeError:
        return None
    shape = {f"House {i}": dict.fromkeys(schema, "") for i in range(1, houses + 1)}
    if _structure_error(prediction, shape):
        return None
    cells = []
    for house in shape:
        for column, listed in schema.items():
            # The same normalization as the scorer (rules 2026-12-05), for plain and weighted votes alike.
            written = _normalize(prediction["solution"][house][column])
            cells.append((house, column, canonical_zebra_value(written, listed, column)))
    for column, listed in schema.items():
        values = [value for _, c, value in cells if c == column]
        if len(set(values)) != len(values) or set(values) != listed:
            return None
    return tuple(cells)


def _math_equivalent(left: list, right: list) -> bool:
    try:
        return bool(verify(left, right))
    except Exception:
        return False


def answer_groups(candidates: Sequence[Candidate], domain: str) -> list[list[int]]:
    """Positions of the non-abstaining candidates, grouped by equivalent answer.

    Candidates are taken in sample order, and each joins the first group whose
    first member it matches.
    """

    voters = [i for i in sorted(range(len(candidates)), key=lambda i: candidates[i].sample_index)
              if candidates[i].answer is not None]
    groups: list[list[int]] = []
    for i in voters:
        for group in groups:
            first = candidates[group[0]].answer
            same = (_math_equivalent(first, candidates[i].answer) if domain == "math"
                    else first == candidates[i].answer)
            if same:
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def contested(candidates: Sequence[Candidate], domain: str) -> bool:
    """Whether the candidates disagree, judged without the answer key.

    Contested means at least two answer groups, or one group plus at least one
    abstaining candidate. Unanimous answers are not contested, and neither is a
    problem where every candidate abstains, since no selector can tell them apart.
    """

    groups = answer_groups(candidates, domain)
    voters = sum(len(group) for group in groups)
    return len(groups) > 1 or (len(groups) == 1 and voters < len(candidates))


def majority_vote(candidates: Sequence[Candidate], domain: str) -> int:
    """Position in ``candidates`` of the majority-vote selection."""

    def by_confidence(positions: list[int]) -> int:
        return min(positions, key=lambda i: (-candidates[i].mean_logprob, candidates[i].sample_index))

    groups = answer_groups(candidates, domain)
    if not groups:
        return by_confidence(list(range(len(candidates))))

    def rank(group: list[int]) -> tuple:
        average = sum(candidates[i].mean_logprob for i in group) / len(group)
        return (-len(group), -average, candidates[group[0]].sample_index)

    winner = min(groups, key=rank)
    return by_confidence(winner)


def sigmoid(value: float) -> float:
    """Numerically stable logistic function of a verifier's decision value."""

    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    z = math.exp(value)
    return z / (1.0 + z)


def weighted_vote(candidates: Sequence[Candidate], scores: Sequence[float], domain: str) -> int:
    """Position in ``candidates`` of the verifier-weighted vote (a secondary analysis).

    Uses exactly the answer groups of ``majority_vote``. Each group's weight is
    the sum of sigmoid(verifier decision value) over its members; abstaining
    candidates belong to no group. The heaviest group wins. A tie in weight
    goes to the larger group, then the higher average mean log probability,
    then the group whose earliest member has the lower sample index, the same
    order majority vote uses after its count. Within the winning group the
    candidate with the highest verifier score is chosen, then the lower sample
    index. If every candidate abstains, the highest verifier score is chosen,
    then the lower sample index.
    """

    def by_score(positions: Sequence[int]) -> int:
        return min(positions, key=lambda i: (-scores[i], candidates[i].sample_index))

    groups = answer_groups(candidates, domain)
    if not groups:
        return by_score(range(len(candidates)))

    def rank(group: list[int]) -> tuple:
        weight = math.fsum(sigmoid(float(scores[i])) for i in group)
        average = sum(candidates[i].mean_logprob for i in group) / len(group)
        return (-weight, -len(group), -average, candidates[group[0]].sample_index)

    return by_score(min(groups, key=rank))


def group_key(answer: Any) -> Hashable:
    """For tests and logs: a readable form of a parsed answer."""

    return str(answer[0]) if isinstance(answer, list) and answer else answer
