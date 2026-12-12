from collections import Counter

from dls_project.data.selection import select_math_problems, select_zebra_problems
from dls_project.records import ProblemRecord, ReferenceRecord


def _pair(
    problem_id: str,
    *,
    domain: str,
    subject: str | None = None,
    difficulty: int | None = None,
    size: str | None = None,
) -> tuple[ProblemRecord, ReferenceRecord]:
    number = int(problem_id.rsplit("-", 1)[-1])
    problem = ProblemRecord(
        schema_version=1,
        problem_id=problem_id,
        domain=domain,
        source_dataset="example/source",
        source_revision="a" * 40,
        source_config="example",
        source_split="train" if domain == "math" else "test",
        source_row=number,
        content_sha256=f"{number:064x}",
        problem_text=f"Problem {problem_id}",
        subject=subject,
        difficulty=difficulty,
        puzzle_size=size,
        num_houses=2 if domain == "zebra" else None,
        answer_columns=("Name", "Color") if domain == "zebra" else (),
        pilot_only=True,
    )
    reference = ReferenceRecord(
        schema_version=1,
        problem_id=problem_id,
        domain=domain,
        reference="answer" if domain == "math" else {"header": [], "rows": []},
    )
    return problem, reference


def test_math_selection_is_deterministic_and_balanced() -> None:
    pairs = []
    index = 1
    for subject in ["Algebra", "Geometry"]:
        for difficulty in range(1, 6):
            for _ in range(3):
                pairs.append(
                    _pair(
                        f"math-{index}",
                        domain="math",
                        subject=subject,
                        difficulty=difficulty,
                    )
                )
                index += 1
    first = select_math_problems(pairs, total=10, seed=35200)
    second = select_math_problems(pairs, total=10, seed=35200)
    assert [pair[0].problem_id for pair in first] == [
        pair[0].problem_id for pair in second
    ]
    assert Counter(pair[0].subject for pair in first) == {
        "Algebra": 5,
        "Geometry": 5,
    }
    assert Counter(pair[0].difficulty for pair in first) == {
        1: 2,
        2: 2,
        3: 2,
        4: 2,
        5: 2,
    }


def test_zebra_selection_takes_same_count_per_size() -> None:
    pairs = []
    index = 100
    for size in ["2*2", "2*3", "3*3"]:
        for _ in range(4):
            pairs.append(_pair(f"zebra-{index}", domain="zebra", size=size))
            index += 1
    selected = select_zebra_problems(pairs, per_size=2, seed=35200)
    assert Counter(pair[0].puzzle_size for pair in selected) == {
        "2*2": 2,
        "2*3": 2,
        "3*3": 2,
    }

