"""ZebraLogic equivalent forms under rules 2026-12-05 (synthetic puzzles only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.score_main import equivalent_listed_value, zebra_equivalent_forms  # noqa: E402
from dls_project.score.zebra import score_zebra  # noqa: E402

REFERENCE = {"header": ["House", "Name", "Mother", "Nationality", "Birthday", "CarModel"],
             "rows": [["1", "Eric", "Aniya", "swede", "sept", "ford f150"],
                      ["2", "Arnold", "Janelle", "brit", "april", "tesla model 3"],
                      ["3", "Peter", "Holly", "dane", "jan", "bmw 3 series"]]}


def _score(rows):
    grid = {"solution": {f"House {i}": dict(zip(REFERENCE["header"][1:], row)) for i, row in enumerate(rows, 1)}}
    text = "```json\n" + json.dumps(grid) + "\n```"
    return zebra_equivalent_forms(score_zebra(text, REFERENCE), SimpleNamespace(reference=REFERENCE))


def test_each_equivalent_form_counts_when_exactly_one_listed_value_matches():
    listed = {"aniya", "janelle", "holly"}
    assert equivalent_listed_value("ania", listed, "Mother") == "aniya"  # one deleted character
    assert equivalent_listed_value("holy", listed, "Mother") == "holly"
    assert equivalent_listed_value("ania", listed, "Pet") is None  # typos only in proper-name columns
    assert equivalent_listed_value("september", {"sept", "april"}, "Birthday") == "sept"
    assert equivalent_listed_value("master's degree", {"master", "bachelor"}, "Education") == "master"
    assert equivalent_listed_value("ford f-150", {"ford f150", "bmw 3 series"}, "CarModel") == "ford f150"
    assert equivalent_listed_value("swedish", {"swede", "brit"}, "Nationality") == "swede"
    assert equivalent_listed_value("british", {"swede", "brit"}, "Nationality") == "brit"
    assert equivalent_listed_value("swedish", {"swede", "brit"}, "Pet") is None  # aliases only for nationality


def test_ambiguous_or_distant_values_stay_unlisted():
    assert equivalent_listed_value("bo", {"bob", "boa"}, "Name") is None  # one edit from two names
    assert equivalent_listed_value("alicia", {"alice", "bob"}, "Name") is None  # two edits
    assert equivalent_listed_value("horse", {"fish", "cat"}, "Animal") is None
    assert equivalent_listed_value("tea time", {"tea", "teal"}, "Drink") == "tea"  # only "tea" begins it
    assert equivalent_listed_value("red wine glass", {"red", "red wine"}, "Drink") is None  # two prefixes: stop


def test_a_correct_grid_in_equivalent_forms_is_correct_and_a_wrong_one_stays_wrong():
    right = [["Eric", "Ania", "Swedish", "September", "Ford F-150"],
             ["Arnold", "Janelle", "British", "April", "tesla model 3"],
             ["Peter", "Holly", "Danish", "Jan", "BMW 3 Series"]]
    score = _score(right)
    assert score.correct and score.parse_status == "ok"
    assert len(score.details["equivalent_forms_accepted_2026_12_05"]) == 6  # Ania, Swedish, September, F-150, British, Danish
    wrong = [r[:] for r in right]
    wrong[0][1], wrong[1][1] = "Janelle", "Ania"  # mothers swapped
    score = _score(wrong)
    assert not score.correct and score.parse_status == "ok" and score.details["correct_cells"] == 13
    duplicate = [r[:] for r in right]
    duplicate[2][3] = "September"  # two houses with sept
    assert _score(duplicate).parse_status == "invalid_values"


def test_valid_grids_are_untouched():
    exact = [row[1:] for row in REFERENCE["rows"]]
    base = score_zebra("```json\n" + json.dumps({"solution": {f"House {i}": dict(zip(REFERENCE["header"][1:], r))
                                                              for i, r in enumerate(exact, 1)}}) + "\n```", REFERENCE)
    assert zebra_equivalent_forms(base, SimpleNamespace(reference=REFERENCE)) is base


PUZZLE = """There are 3 houses.
 - Each person has a unique name: `Eric`, `Arnold`, `Peter`
 - Each mother has a unique name: `Aniya`, `Janelle`, `Holly`
 - Each person has a unique nationality: `swede`, `brit`, `dane`
 - Each person has a unique birthday month: `sept`, `april`, `jan`
 - People own unique car models: `ford f150`, `tesla model 3`, `bmw 3 series`
"""
COLUMNS = ["Name", "Mother", "Nationality", "Birthday", "CarModel"]
RIGHT = [["Eric", "Ania", "Swedish", "September", "Ford F-150"],
         ["Arnold", "Janelle", "British", "April", "tesla model 3"],
         ["Peter", "Holly", "Danish", "Jan", "BMW 3 Series"]]


def _text(rows):
    grid = {"solution": {f"House {i}": dict(zip(COLUMNS, row)) for i, row in enumerate(rows, 1)}}
    return "```json\n" + json.dumps(grid) + "\n```"


def test_scoring_and_both_votes_share_one_normalization():
    from analysis import voting

    schema = voting.puzzle_schema(PUZZLE, COLUMNS)
    listed_spelling = [row[1:] for row in REFERENCE["rows"]]
    one_wrong = [r[:] for r in RIGHT]
    one_wrong[0][3], one_wrong[2][3] = "Jan", "September"  # two birthdays swapped
    duplicate = [r[:] for r in RIGHT]
    duplicate[1][2] = "Swedish"  # two swedes
    texts = [_text(RIGHT), _text(listed_spelling), _text(one_wrong), _text(duplicate)]
    answers = [voting.zebra_answer(t, False, schema, 3) for t in texts]
    scores = [zebra_equivalent_forms(score_zebra(t, REFERENCE), SimpleNamespace(reference=REFERENCE)) for t in texts]
    # Equivalent forms vote with the listed spelling; one wrong cell is another answer; a duplicate abstains.
    assert answers[0] == answers[1] and answers[2] != answers[0] and answers[3] is None
    assert [s.correct for s in scores] == [True, True, False, False]
    assert [s.parse_status for s in scores] == ["ok", "ok", "ok", "invalid_values"]
    # Plain and weighted votes group the same candidates.
    candidates = [voting.Candidate(i, -0.1, a) for i, a in enumerate(answers)]
    assert voting.answer_groups(candidates, "zebra") == [[0, 1], [2]]
    assert voting.majority_vote(candidates, "zebra") in (0, 1)
    assert voting.weighted_vote(candidates, [-2.0, -2.0, 3.0, 9.0], "zebra") == 2  # 0.95 > 0.12 + 0.12
    assert voting.weighted_vote(candidates, [1.0, 1.0, 0.5, 9.0], "zebra") == 0  # abstainer never chosen
