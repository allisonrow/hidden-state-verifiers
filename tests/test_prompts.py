from dls_project.prompts import render_prompt
from dls_project.records import ProblemRecord


def test_zebra_prompt_names_exact_required_houses_and_columns() -> None:
    problem = ProblemRecord(
        schema_version=1,
        problem_id="zebra:test",
        domain="zebra",
        source_dataset="example/zebra",
        source_revision="a" * 40,
        source_config="grid_mode",
        source_split="test",
        source_row=0,
        content_sha256="b" * 64,
        problem_text="A small logic puzzle.",
        subject=None,
        difficulty=None,
        puzzle_size="2*2",
        num_houses=2,
        answer_columns=("Name", "Color"),
        pilot_only=True,
    )
    prompt = render_prompt(problem)
    assert '"House 1"' in prompt
    assert '"House 2"' in prompt
    assert '"Name"' in prompt
    assert '"Color"' in prompt
    assert "<final_answer>" in prompt

