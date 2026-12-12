"""Check the frozen MathArena answer keys under scoring rules 2026-11-24.

Reads only the frozen files (no model output). For every frozen problem:

1. the file hashes match the frozen manifest;
2. the key, written as the prompt asks (tagged and boxed), scores correct when
   scored as the pipeline scores it, with the rendered prompt as problem text;
3. the key as an untagged boxed answer is recovered and scores correct;
4. a wrong answer (the key plus one) scores incorrect;
5. for non-integer keys, equivalent forms written by hand from the keys alone
   score correct.

    .venv/bin/python scripts/stage3/check_matharena_keys.py
"""

from __future__ import annotations

import argparse

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dls_project.io import read_jsonl  # noqa: E402
from dls_project.prompts import render_prompt  # noqa: E402
from dls_project.records import ProblemRecord  # noqa: E402
from dls_project.run.score import SCORING_RULES  # noqa: E402
from dls_project.score.math import score_math  # noqa: E402

FROZEN = PROJECT_ROOT / "artifacts/main/frozen-matharena"

# Written from the keys alone, before any model output.
EQUIVALENT_FORMS = {
    "1/91": ["\\frac{1}{91}", "\\dfrac{1}{91}"],
    "8.5": ["\\frac{17}{2}", "17/2"],
    "91/6": ["\\frac{91}{6}"],
    "199/8": ["\\frac{199}{8}", "24.875"],
    "5\\pi + 6\\sqrt{3}": ["6\\sqrt{3}+5\\pi", "6\\sqrt3 + 5\\pi"],
    "\\frac{\\sqrt{7} + 1}{2}": ["\\frac{1+\\sqrt{7}}{2}", "\\frac{1}{2}+\\frac{\\sqrt{7}}{2}"],
    "\\sqrt{3} - 1": ["-1+\\sqrt{3}"],
    "96-10\\sqrt{21}": ["-10\\sqrt{21}+96", "2(48-5\\sqrt{21})"],
    "\\frac{3\\sqrt{5}}{7}": ["\\frac{3}{7}\\sqrt{5}", "\\frac{\\sqrt{45}}{7}"],
    "-\\frac{1}{21}": ["\\frac{-1}{21}", "-1/21"],
    "\\frac{7}{2}": ["3.5", "7/2"],
    "(3+\\sqrt{6})^{-1/3}": ["\\frac{1}{\\sqrt[3]{3+\\sqrt{6}}}"],
    "50(1 - \\frac{1}{2^{101} - 1})": ["\\frac{50(2^{101}-2)}{2^{101}-1}", "50-\\frac{50}{2^{101}-1}"],
    "\\frac{2}{5}": ["0.4", "2/5"],
    "\\frac{875}{128}": ["875/128"],
    "\\frac{63}{256}": ["63/256"],
    "2 - \\frac{\\pi}{2}": ["\\frac{4-\\pi}{2}"],
    "5\\sqrt{5}": ["\\sqrt{125}"],
    "\\frac{7}{3}\\sqrt{3}": ["\\frac{7\\sqrt{3}}{3}", "\\frac{7}{\\sqrt{3}}"],
    "8\\sqrt{6}": ["\\sqrt{384}"],
    "\\sqrt{17} - 1": ["-1+\\sqrt{17}"],
    "74^\\circ": ["74", "74^{\\circ}"],
    "\\sqrt{69}": ["69^{1/2}"],
    "3 + \\sqrt{11}": ["\\sqrt{11}+3"],
    "\\frac{\\sqrt{1740}}{3}": ["\\frac{2\\sqrt{435}}{3}", "\\frac{\\sqrt{580}}{\\sqrt{3}}"],
}


def tagged(answer: str) -> str:
    return f"Reasoning omitted.\n<final_answer>\\boxed{{{answer}}}</final_answer>"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    manifest = json.loads((FROZEN / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        actual = hashlib.sha256((FROZEN / name).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"{name} does not match the frozen manifest")
    problems = [ProblemRecord.from_dict(row) for row in read_jsonl(FROZEN / "problem-list.jsonl")]
    keys = {row["problem_id"]: row["reference"] for row in read_jsonl(FROZEN / "answer-key.jsonl")}
    failures, equivalents_checked = [], 0
    for problem in problems:
        reference = keys[problem.problem_id]
        key = reference[len("\\boxed{"):-1]
        prompt = render_prompt(problem)
        checks = {
            "tagged key": (score_math(tagged(key), reference, problem_text=prompt), True),
            "untagged boxed key": (score_math(f"So the answer is $\\boxed{{{key}}}$.", reference, problem_text=prompt), True),
            "wrong answer": (score_math(tagged(f"({key})+1"), reference, problem_text=prompt), False),
        }
        for form in EQUIVALENT_FORMS.get(key, []):
            checks[f"equivalent {form}"] = (score_math(tagged(form), reference, problem_text=prompt), True)
            equivalents_checked += 1
        if not key.lstrip("-").isdigit() and key not in EQUIVALENT_FORMS:
            failures.append((problem.problem_id, "non-integer key without hand-written equivalent forms", key))
        for name, (result, expected) in checks.items():
            if result.correct != expected or (expected and result.parse_status != "ok"):
                failures.append((problem.problem_id, name, key, result.parse_status, result.correct))
    report = {
        "scoring_rules": SCORING_RULES,
        "problems": len(problems),
        "integer_keys": sum(1 for p in problems if keys[p.problem_id][7:-1].lstrip("-").isdigit()),
        "equivalent_forms_checked": equivalents_checked,
        "failures": failures,
    }
    print(json.dumps(report, indent=1))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
