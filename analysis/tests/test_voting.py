"""Answer-key-free majority vote."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.voting import Candidate, contested, majority_vote, math_answer, puzzle_schema, zebra_answer  # noqa: E402


def _math(texts, logprobs=None):
    logprobs = logprobs or [-0.1] * len(texts)
    return [Candidate(i, lp, math_answer(t, False, "")) for i, (t, lp) in enumerate(zip(texts, logprobs))]


def test_equivalent_forms_share_one_vote():
    candidates = _math([r"\boxed{3}", r"\boxed{\frac{1}{2}}", r"\boxed{0.5}", r"\boxed{3.0}", r"\boxed{1/2}"])
    # 1/2 has three votes (positions 1, 2, 4), 3 has two.
    assert majority_vote(candidates, "math") in (1, 2, 4)


def test_unreadable_answers_abstain_and_all_abstaining_falls_back_to_confidence():
    candidates = _math(["no answer here", r"\boxed{7}", "still nothing"])
    assert majority_vote(candidates, "math") == 1
    silent = _math(["nothing", "nothing either", "none"], logprobs=[-0.5, -0.2, -0.2])
    assert majority_vote(silent, "math") == 1  # highest confidence, then lower sample index


def test_ties_go_to_group_confidence_then_sample_index():
    candidates = _math([r"\boxed{4}", r"\boxed{9}", r"\boxed{4}", r"\boxed{9}"], [-0.9, -0.1, -0.9, -0.2])
    assert majority_vote(candidates, "math") == 1  # group 9 is more confident; its best member is position 1
    even = _math([r"\boxed{4}", r"\boxed{9}"], [-0.3, -0.3])
    assert majority_vote(even, "math") == 0


def test_multiple_choice_letter_stands_for_its_option():
    problem = r"Which is largest? $\textbf{(A)}\ 2 \qquad \textbf{(B)}\ 5 \qquad \textbf{(C)}\ 7$"
    letter = math_answer(r"\boxed{\text{(B)}}", False, problem)
    value = math_answer(r"\boxed{5}", False, problem)
    assert letter is not None and value is not None
    candidates = [Candidate(0, -0.1, math_answer(r"\boxed{7}", False, problem)), Candidate(1, -0.1, letter),
                  Candidate(2, -0.1, value)]
    assert majority_vote(candidates, "math") in (1, 2)


PUZZLE = """There are 2 houses, numbered 1 to 2 from left to right.
 - Each person has a unique name: `Arnold`, `Eric`
 - People have unique favorite music genres: `pop`, `rock`

## Clues:
1. Eric is not in the first house."""
COLUMNS = ["Name", "MusicGenre"]


def _grid(h1, h2):
    body = {"solution": {"House 1": dict(zip(COLUMNS, h1)), "House 2": dict(zip(COLUMNS, h2))}}
    return "<final_answer>" + json.dumps(body) + "</final_answer>"


def test_puzzle_schema_reads_value_lists_in_column_order():
    assert puzzle_schema(PUZZLE, COLUMNS) == {"Name": {"arnold", "eric"}, "MusicGenre": {"pop", "rock"}}


def test_zebra_grids_normalize_case_whitespace_and_abbreviation():
    schema = puzzle_schema(PUZZLE, COLUMNS)
    a = zebra_answer(_grid(["Arnold", "pop"], ["Eric", "rock"]), False, schema, 2)
    b = zebra_answer(_grid(["arnold ", "POP"], ["Eri", "rock"]), False, schema, 2)
    assert a is not None and a == b


def test_invalid_grids_abstain():
    schema = puzzle_schema(PUZZLE, COLUMNS)
    assert zebra_answer(_grid(["Arnold", "pop"], ["Arnold", "rock"]), False, schema, 2) is None  # repeated
    assert zebra_answer(_grid(["Arnold", "jazz"], ["Eric", "rock"]), False, schema, 2) is None  # unlisted
    assert zebra_answer("<final_answer>{not json</final_answer>", False, schema, 2) is None
    grids = [zebra_answer(_grid(["Arnold", "pop"], ["Eric", "rock"]), False, schema, 2),
             zebra_answer(_grid(["Eric", "pop"], ["Arnold", "rock"]), False, schema, 2),
             zebra_answer(_grid(["Eric", "pop"], ["Arnold", "rock"]), False, schema, 2)]
    candidates = [Candidate(i, -0.1, g) for i, g in enumerate(grids)]
    assert majority_vote(candidates, "zebra") == 1


def test_contested_problems_are_judged_without_the_key():
    """A problem is contested when its candidates disagree, judged without the answer key."""

    assert not contested(_math([r"\boxed{\frac{1}{2}}", r"\boxed{0.5}", r"\boxed{1/2}"]), "math")
    assert contested(_math([r"\boxed{4}", r"\boxed{9}", r"\boxed{4}"]), "math")
    assert contested(_math([r"\boxed{4}", "no answer", r"\boxed{4}"]), "math")  # an abstention disagrees
    assert not contested(_math(["nothing", "none"]), "math")  # nothing to choose between
    grid = (("Alice", "red"), ("Bob", "blue"))
    other = (("Bob", "red"), ("Alice", "blue"))
    assert not contested([Candidate(0, -0.1, grid), Candidate(1, -0.2, grid)], "logic")
    assert contested([Candidate(0, -0.1, grid), Candidate(1, -0.2, other)], "logic")


def test_weighted_vote_sums_sigmoid_scores_within_groups():
    from analysis.voting import weighted_vote

    # Two votes for 1 with low scores, one vote for 2 with a high score.
    candidates = _math([r"\boxed{1}", r"\boxed{1}", r"\boxed{2}"])
    assert majority_vote(candidates, "math") in (0, 1)
    assert weighted_vote(candidates, [-3.0, -3.0, 4.0], "math") == 2  # 0.047 * 2 < 0.982
    assert weighted_vote(candidates, [0.0, 0.0, 0.5], "math") in (0, 1)  # 1.0 > 0.62
    # Within the winning group the higher verifier score is chosen.
    assert weighted_vote(candidates, [0.1, 0.3, -5.0], "math") == 1


def test_weighted_vote_ties_and_all_abstain_fallback():
    from analysis.voting import weighted_vote

    half = 0.0  # sigmoid(0) = 0.5, so both single-member groups weigh the same
    candidates = _math([r"\boxed{1}", r"\boxed{2}"], logprobs=[-0.2, -0.1])
    # Equal weight and size: the higher average log probability wins (group of candidate 1).
    assert weighted_vote(candidates, [half, half], "math") == 1
    candidates = _math([r"\boxed{1}", r"\boxed{2}"], logprobs=[-0.1, -0.1])
    # Equal on everything: the group whose earliest member has the lower sample index.
    assert weighted_vote(candidates, [half, half], "math") == 0
    # Every candidate abstains: the highest verifier score, then the lower sample index.
    abstain = _math(["no answer", "still none", "nothing"])
    assert weighted_vote(abstain, [0.2, 0.9, 0.9], "math") == 1
    # An abstaining candidate is never chosen while a group exists, even with the top score.
    mixed = _math(["no answer", r"\boxed{3}"])
    assert weighted_vote(mixed, [9.0, -9.0], "math") == 1
