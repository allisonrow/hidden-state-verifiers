"""Tests for answer respacing, the frozen folds, the duplicate nominations,
the training-label audit sample, and the pooled configurations. None needs
features or a GPU."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import audit_train, folds, near_duplicates  # noqa: E402
from analysis.common import FROZEN, is_training, load_assignments, read_jsonl  # noqa: E402

ASSIGNMENTS = read_jsonl(FROZEN / "assignments.jsonl")


def test_only_official_math_training_is_training():
    assignments = load_assignments()
    kinds = Counter(
        (row["domain"], row.get("official_split"), is_training(pid, assignments))
        for pid, row in assignments.items()
    )
    # 210 main-study training problems plus the 630 in the Modal expansion's training blocks.
    assert kinds[("math", "train", True)] == 210 + 630
    assert kinds[("math", "test", False)] == 280 + 581
    assert all(not flag for (domain, split, flag) in kinds if (domain, split) != ("math", "train"))
    expansion_test = [pid for pid, row in assignments.items()
                      if any(tag.startswith("qwen3-4b-nonthinking:math-test-") for tag in row["sets"])]
    assert len(expansion_test) == 581 and not any(is_training(pid, assignments) for pid in expansion_test)
    assert not is_training("math:not-a-real-problem", assignments)
    matharena = [pid for pid in assignments if pid.startswith("matharena:")]
    assert matharena and not any(is_training(pid, assignments) for pid in matharena)




def test_respacing_handles_nested_and_unclosed_boxes():
    from analysis.score_main import respace_boxed

    text = r"x \boxed{a + b + c} y \boxed{\frac{1}{2} - x} \boxed{3"
    assert respace_boxed(text) == r"x \boxed{a+b+c} y \boxed{\frac{1}{2}-x} \boxed{3"
    assert respace_boxed("no box + here") == "no box + here"


def test_math_folds_balance_every_prefix():
    assignment = folds.math_folds(ASSIGNMENTS)
    assert len(assignment) == 210
    order = defaultdict(list)
    for row in ASSIGNMENTS:
        if row["problem_id"] in assignment:
            order[row["subject"]].append(row)
    for members in order.values():
        members.sort(key=lambda r: r["order_position"])
        for prefix in (10, 30):
            counts = Counter(assignment[r["problem_id"]] for r in members[:prefix])
            assert sorted(counts.values()) == [prefix // 5] * 5


def test_logic_folds_spread_cells_and_keep_groups_together():
    assignment = folds.logic_folds(ASSIGNMENTS)
    logic = [row for row in ASSIGNMENTS if row["domain"] == "zebra"]
    assert len(assignment) == len(logic) == 360
    by_group = defaultdict(set)
    for row in logic:
        by_group[row["related_group"]].add(assignment[row["problem_id"]])
    assert all(len(values) == 1 for values in by_group.values())
    for name in ("qwen3-4b-nonthinking:logic-2h", "qwen3-1.7b-thinking:logic-4h"):
        counts = Counter(assignment[row["problem_id"]] for row in logic if name in row["sets"])
        assert max(counts.values()) - min(counts.values()) <= 3, (name, counts)
        attributes = Counter(
            (row["attributes"], assignment[row["problem_id"]]) for row in logic if name in row["sets"]
        )
        assert all(attributes[(a, f)] > 0 for a in range(2, 7) for f in range(5)), name


def test_near_duplicate_nomination_finds_a_planted_pair():
    train = {"t1": "What is the sum of the first ten positive integers today", "t2": "Find x."}
    test = {"s1": "What is the sum of the first ten positive integers today", "s2": "Compute y squared."}
    pairs, histogram = near_duplicates.nominate(train, test, 0.5)
    assert [(p["train_id"], p["test_id"]) for p in pairs] == [("t1", "s1")]
    assert sum(histogram.values()) == 4


def _fake_runs(blocks: int, flip: bool = False) -> dict:
    def pair(run, index, truncated=False):
        raw = {"solution_id": f"{run}:{index}", "truncated": truncated}
        score = {"parse_status": "ok", "correct": (index % 2 == 0) != flip}
        return raw, score
    runs = {"main-qwen3-4b-nonthinking-math-train-v1": [pair("a", i, truncated=(i == 3)) for i in range(200)]}
    for block in range(blocks):
        name = f"main-qwen3-1.7b-thinking-block-{block:02d}-v1"
        runs[name] = [pair(name, i) for i in range(56)]
    return runs


def test_audit_sample_is_stable_and_label_blind():
    def chosen(runs):
        cases, plan = audit_train.choose(runs)
        return {raw["solution_id"] for _, raw, _, _ in cases}, plan

    two, plan_two = chosen(_fake_runs(2))
    three, _ = chosen(_fake_runs(3))
    assert two <= three
    flipped, _ = chosen(_fake_runs(2, flip=True))
    assert flipped == two
    assert plan_two["main-qwen3-4b-nonthinking-math-train-v1"] == {"solutions": 200, "flagged": 1, "sampled": 40}
    assert plan_two["main-qwen3-1.7b-thinking-block-00-v1"]["sampled"] == 4


def test_long_nonthinking_responses_are_audited():
    ok = {"parse_status": "ok"}
    long_ended = {"truncated": False, "thinking": False, "generated_token_ids": [0] * 9000}
    assert audit_train.reasons_for(long_ended, ok) == ["ended_after_8192_tokens"]
    # The original non-thinking cap stops at exactly 8,192 tokens; thinking runs are excluded.
    assert audit_train.reasons_for(dict(long_ended, generated_token_ids=[0] * 8192), ok) == []
    assert audit_train.reasons_for(dict(long_ended, thinking=True), ok) == []
    assert audit_train.reasons_for(dict(long_ended, truncated=True), ok) == ["truncated"]


def test_choice_letter_rule_2026_12_03():
    from analysis.score_main import choice_accepts

    lines = "Which is closest?\n\nA. 0.10\n\nB. 0.15\n\nC. 0.20\n\nD. 0.25\n\nE. 0.30\n"
    assert choice_accepts("C", "0.20", lines)["choice_letter"] == "C"
    assert choice_accepts("B", "0.20", lines) is None
    bold = r"$\textbf{(A)}\ 1\qquad \textbf{(B)}\ 3\qquad \textbf{(C)}\ 12\qquad \textbf{(D)}\ 1239\qquad \textbf{(E)}\ 1265$"
    assert choice_accepts(r"\textbf{(D)}\ 1239", "1239", bold)["choice_with_content"] is True
    assert choice_accepts(r"\textbf{(D)}\ 1265", "1239", bold) is None  # letter right, content wrong
    assert choice_accepts(r"\textbf{(E)}\ 1265", "1239", bold) is None  # letter wrong
    assert choice_accepts("D", "1239", "no options here") is None


def test_pooled_configuration_keeps_original_folds_and_problems():
    from analysis import splits

    frozen = ROOT / "artifacts/analysis/frozen"
    original = json.loads((frozen / "folds-math.json").read_text())["folds"]
    pooled = json.loads((frozen / "folds-math-pooled.json").read_text())["folds"]
    assert len(pooled) == 840 and all(pooled[pid] == fold for pid, fold in original.items())
    four_b = splits.training_problems("qwen3-4b-nonthinking")
    both = splits.training_problems("qwen3-4b-nonthinking-pooled")
    assert len(both) == 839 and set(four_b) < set(both) and all(pid in pooled for pid in both)


