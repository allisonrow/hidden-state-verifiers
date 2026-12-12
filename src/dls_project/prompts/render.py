"""Initial pilot prompts.

These functions create the user message. Qwen's tokenizer will add its own chat
template later, including the switch between thinking and non-thinking modes.
"""

from __future__ import annotations

import json

from dls_project.records import ProblemRecord


FINAL_ANSWER_OPEN = "<final_answer>"
FINAL_ANSWER_CLOSE = "</final_answer>"


def _render_math(problem: ProblemRecord) -> str:
    return f"""Solve the following mathematics problem. Explain your reasoning clearly.

Problem:
{problem.problem_text}

End your response with exactly one final-answer block in this form:
{FINAL_ANSWER_OPEN}\\boxed{{your answer}}{FINAL_ANSWER_CLOSE}

Put only the final mathematical answer inside the box. Do not put explanation after the closing tag."""


def _render_zebra(problem: ProblemRecord) -> str:
    assert problem.num_houses is not None
    example = {
        "solution": {
            f"House {house}": {
                column: "VALUE" for column in problem.answer_columns
            }
            for house in range(1, problem.num_houses + 1)
        }
    }
    example_json = json.dumps(example, indent=2, ensure_ascii=False)
    return f"""Solve the following logic-grid puzzle. Explain your reasoning clearly.

Puzzle:
{problem.problem_text}

End your response with exactly one final-answer block. Inside it, return valid JSON with every house and every requested column. Use this structure, replacing each VALUE:
{FINAL_ANSWER_OPEN}
{example_json}
{FINAL_ANSWER_CLOSE}

Do not add or omit houses, columns, or JSON fields. Do not put explanation after the closing tag."""


def render_prompt(problem: ProblemRecord) -> str:
    if problem.domain == "math":
        return _render_math(problem)
    if problem.domain == "zebra":
        return _render_zebra(problem)
    raise ValueError(f"unsupported domain: {problem.domain}")

