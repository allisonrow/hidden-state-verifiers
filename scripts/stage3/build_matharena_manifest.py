"""Build the frozen 70-problem MathArena problem list for Stage 3.

The selection rule, fixed before any model output on these problems:

- Pool: MathArena's final-answer competitions held after Qwen3's weights were
  fixed (first upload of Qwen/Qwen3-4B, April 28, 2025): HMMT November 2025,
  AIME 2026 (I and II), and HMMT February 2026, each at a pinned dataset
  revision.
- Exclusions, from statements and answer keys only: a statement that asks for
  a proof; a figure that is not given in the text; an answer key that does not
  parse or does not score correct against itself under scoring rules
  2026-11-24; an exact duplicate within the pool or of a MATH, pilot, or main
  problem.
- Order: within each competition, by sha256 of "20261124|matharena|<problem
  ID>"; then round-robin across the competitions in date order. The first 70
  are selected (24, 23, 23). Every shorter list is a prefix of a longer one,
  and the run generates problems in this order.

Problem text and answers are kept exactly as MathArena distributes them at the
pinned revisions, including three documented contest variants (AIME items 13,
16, and 25). Analysis selects these problems by their assignment, never by
problem-list fields (ANALYSIS_NOTE). The source check against the official materials is recorded in the
manifest and in docs/analysis-plan.md.

The output folder is outside the paths the Kaggle bundle includes, so the
Kaggle bundle does not change. The script refuses to overwrite a different
frozen manifest.

    .venv/bin/python scripts/stage3/build_matharena_manifest.py
"""

from __future__ import annotations

import argparse

import hashlib
import json
import os
import re
import sys
from collections import Counter
from math import sqrt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts/stage3"))

from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic  # noqa: E402
from dls_project.records import ProblemRecord, ReferenceRecord  # noqa: E402
from dls_project.run.score import SCORING_RULES  # noqa: E402
from dls_project.score.math import parse_math_reference, score_math  # noqa: E402

SEED = 20261124
TARGET = 70
SET_NAME = "qwen3-4b-nonthinking:matharena"
OUTPUT = Path(os.environ.get("DLS_MATHARENA_MANIFEST_DIR", PROJECT_ROOT / "artifacts/main/frozen-matharena"))
PARQUET = "data/train-00000-of-00001.parquet"
NEAR_DUPLICATE_COSINE = 0.90
# MathArena problems have no MATH level, but the shared record schema requires
# one for every math record. 5 is a placeholder; assignments.jsonl records
# level null. Only the Kaggle runner's length-based work order reads it.
LEVEL_PLACEHOLDER = 5

QWEN3_CUTOFF = {
    "date": "2025-04-28",
    "evidence": (
        "Qwen/Qwen3-4B weight files were first uploaded in commit 3101254bbe41 "
        "(2025-04-28T06:32:33Z); the pinned revision 1cfa9a720891 has byte-identical "
        "weight files (same LFS object IDs). The Qwen3 blog post is dated April 29, 2025."
    ),
}

# Date order. Every date is confirmed by the organiser's own material.
SOURCES = [
    {
        "competition": "hmmt_nov_2025",
        "name": "HMMT November 2025",
        "repo_id": "MathArena/hmmt_nov_2025",
        "revision": "118dbfb45c4c9467c672268ed55166642897aa46",
        "revision_note": (
            "README commit of 2026-05-15; the data file is from the 2026-01-30 upload (661a048094c6)"
        ),
        "held": "2025-11-08",
        "date_evidence": "HMMT's official problem PDFs print 'November 08, 2025'; HMMT's tournament history agrees.",
    },
    {
        "competition": "aime_2026",
        "name": "AIME 2026 I and II",
        "repo_id": "MathArena/aime_2026",
        "revision": "d61f486805306e6e6b5913504c07763a99e1b112",
        "revision_note": "data upload of 2026-10-19",
        "held": "2026-02-05 (I) and 2026-02-11 (II)",
        "date_evidence": (
            "MAA's announcement (checked by hand; maa.org refused automated fetches)."
        ),
    },
    {
        "competition": "hmmt_feb_2026",
        "name": "HMMT February 2026",
        "repo_id": "MathArena/hmmt_feb_2026",
        "revision": "589a53fe152febc0f4f99f3e561007bf8da8e664",
        "revision_note": "data upload of 2026-10-19",
        "held": "2026-02-14",
        "date_evidence": "HMMT's official problem sheets print 'February 14, 2026'.",
    },
]
# The selection rule as recorded in the frozen manifest (the same text as the docstring above).
SELECTION_RULE = (
    "- Pool: MathArena's final-answer competitions held after Qwen3's weights were\n"
    "  fixed (first upload of Qwen/Qwen3-4B, April 28, 2025): HMMT November 2025,\n"
    "  AIME 2026 (I and II), and HMMT February 2026, each at a pinned dataset\n"
    "  revision.\n"
    "- Exclusions, from statements and answer keys only: a statement that asks for\n"
    "  a proof; a figure that is not given in the text; an answer key that does not\n"
    "  parse or does not score correct against itself under scoring rules\n"
    "  2026-11-24; an exact duplicate within the pool or of a MATH, pilot, or main\n"
    "  problem.\n"
    "- Order: within each competition, by sha256 of \"20261124|matharena|<problem\n"
    "  ID>\"; then round-robin across the competitions in date order. The first 70\n"
    "  are selected (24, 23, 23). Every shorter list is a prefix of a longer one,\n"
    "  and the run generates problems in this order."
)
LICENSE = (
    "MathArena datasets: CC BY-NC-SA 4.0 (dataset cards). The original problems belong to "
    "HMMT and the MAA. Use is private and non-commercial; attribute MathArena and the contests."
)

# Statements that mention a figure or a layout, each compared with the
# official materials. All give the figure in the text.
FIGURE_REVIEW = {
    "hmmt_nov_2025:3": "example grid as a LaTeX array; matches HMMT's General #3 figure; the example is not needed to solve",
    "hmmt_nov_2025:14": "addition layout as a LaTeX array; matches HMMT's Theme #4 (HATER + HEART = EARTH)",
    "hmmt_nov_2025:28": "3 x 10 grid as a LaTeX array; A and B in the same cells as HMMT's Team #8 figure",
    "aime_2026:15": "ASCII partition of a 6 x 6 grid; same loops as the figure in LIVE's MAA-licensed copy",
    "aime_2026:17": "Asymptote source; same row of ten squares and diagonals as LIVE's copy; the highlighted path is only an example",
    "hmmt_feb_2026:25": (
        "the official statement says 'In the diagram below'; the pinned revision replaces the diagram "
        "with a written rule (each chord's line separates O from its two circles), which matches HMMT's Geometry #5 figure"
    ),
}

# Differences between MathArena's text and other copies of the contest,
# documented rather than repaired. Problem text stays as distributed.
VARIANTS = {
    "aime_2026:25": (
        "AIME II #10. MathArena: 'Find the sum of all possible values of BC', key 850. The U.S. version "
        "(AoPS wiki, LIVE's copy) asks for the greatest possible BC, 340. The maintainer confirmed in "
        "huggingface.co/datasets/MathArena/aime_2026/discussions/2 that the key matches the version they "
        "collected; BC can be 85, 170, 255, or 340, which sum to 850. Kept with 850."
    ),
    "aime_2026:16": (
        "AIME II #1. MathArena: 'Find the sum of the 10th terms ...', key 178, which matches LIVE's copy "
        "and its worked solution (differences 1, 2, 5, 10 give 13 + 22 + 49 + 94). The same discussion "
        "reports 196 for the AoPS wiki version; that wording was not reachable. 196 is what the 11th terms "
        "would give (an inference, not checked against the AoPS text). Kept with 178."
    ),
    "aime_2026:13": (
        "AIME I #13. MathArena says 'For each positive integer r less than 502'; LIVE's copy says "
        "'nonnegative'. The question lists S_0 to S_501 explicitly and the statement's 'That is' sentence "
        "defines S_0, so the answer is 39 under either wording, and both keys are 39. Kept as distributed."
    ),
}
REVISION_NOTES = (
    "The pinned AIME 2026 and HMMT February 2026 revisions are MathArena's October 19, 2026 data uploads. "
    "Against the February 2026 uploads, answers are unchanged; AIME item 10 now reads A'C' (was AC) and "
    "item 13 reads 502m+r (was 502n+r), both matching LIVE's copy; HMMT February 2026 item 25 now states "
    "which tangent chords are meant. The pinned HMMT November 2025 revision is a May 15, 2026 README commit; "
    "its data file is the January 30, 2026 upload, which corrected item 20's key from "
    "\\frac{sqrt{7} + 1}{2} to \\frac{\\sqrt{7} + 1}{2}, matching HMMT's answer."
)
ANALYSIS_NOTE = (
    "Select MathArena data for analysis by its assignment (set qwen3-4b-nonthinking:matharena, "
    "evaluation_only true), never by problem-list fields. All 70 problems are test-only and have no "
    "difficulty level. The problem list's source_split 'train' is only the name of Hugging Face's single "
    "split, and its difficulty 5 is a placeholder the shared record schema requires."
)
AMENDMENTS = [
    {
        "date": "2026-11-26",
        "change": (
            "Before any generation: added evaluation_only true to every assignment and corrected the source "
            "notes. Problem IDs, order, problem text, and answer keys are unchanged."
        ),
    },
]
KEY_REVIEW = (
    "All 60 HMMT keys in the pool match HMMT's official solution PDFs, including every non-integer key. "
    "For AIME, maa.org and the AoPS wiki refused automated fetches; 29 of 30 keys match LIVE by Po-Shen "
    "Loh's MAA-licensed solutions, and item 25 is the documented variant."
)


def rank(*parts: object) -> str:
    return hashlib.sha256("|".join([str(SEED), *map(str, parts)]).encode()).hexdigest()


def text_hash(text: str) -> str:
    # Same as dls_project.data.sources._text_hash.
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise(text: str) -> str:
    text = re.sub(r"\\[()\[\]]|\$", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def grams(text: str) -> Counter:
    words = re.findall(r"[a-z0-9]+", normalise(text))
    out: Counter = Counter()
    for n in (3, 4, 5):
        out.update(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
    return out


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na, nb = sqrt(sum(v * v for v in a.values())), sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def load_rows(source: dict) -> tuple[list[dict], str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(source["repo_id"], PARQUET, repo_type="dataset", revision=source["revision"]))
    return pq.read_table(path).to_pylist(), sha_file(path)


def reference_texts() -> list[tuple[str, str]]:
    """Every MATH problem (both official splits, all levels), the pilot list,
    and the main list, for the overlap check."""

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from build_main_manifest import MATH_SOURCE

    from dls_project.data.sources import load_math_records

    texts = []
    for split in ("train", "test"):
        for problem, _ in load_math_records({**MATH_SOURCE, "split": split}).pairs:
            texts.append((problem.problem_id, problem.problem_text))
    for name in ("artifacts/pilot/frozen/problem-list.jsonl", "artifacts/main/frozen/problem-list.jsonl"):
        texts += [(row["problem_id"], row["problem_text"]) for row in read_jsonl(PROJECT_ROOT / name) if row["domain"] == "math"]
    return texts


def key_scores_itself(answer: str, problem: str) -> bool:
    reference = f"\\boxed{{{answer}}}"
    if not parse_math_reference(reference):
        return False
    return score_math(f"<final_answer>\\boxed{{{answer}}}</final_answer>", reference, problem_text=problem).correct


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    pool: dict[str, list[dict]] = {}
    source_records = []
    exclusions: list[dict] = []
    seen_text: dict[str, str] = {}
    for source in SOURCES:
        rows, parquet_sha = load_rows(source)
        source_records.append({**source, "parquet": PARQUET, "parquet_sha256": parquet_sha, "rows": len(rows)})
        kept = []
        for row_number, row in enumerate(rows):
            text, answer = row["problem"], str(row["answer"])
            label = f"{source['competition']}:{row['problem_idx']}"
            reason = None
            if re.search(r"with proof", text, re.IGNORECASE):
                reason = "statement asks for a proof"
            elif not key_scores_itself(answer, text):
                reason = f"answer key does not parse or score against itself under {SCORING_RULES}"
            elif normalise(text) in seen_text:
                reason = f"exact duplicate of {seen_text[normalise(text)]}"
            if reason:
                exclusions.append({"item": label, "reason": reason})
                continue
            seen_text[normalise(text)] = label
            content = text_hash(text)
            kept.append({
                "label": label,
                "competition": source["competition"],
                "problem_idx": int(row["problem_idx"]),
                "row_number": row_number,
                "problem_id": f"matharena:{source['competition']}:{int(row['problem_idx']):02d}:{content[:12]}",
                "content_sha256": content,
                "text": text,
                "answer": answer,
                "source": source,
            })
        pool[source["competition"]] = kept

    # Overlap with MATH, the pilot list, and the main list.
    references = reference_texts()
    exact = {normalise(text): pid for pid, text in references}
    reference_grams = [(pid, grams(text)) for pid, text in references]
    closest = []
    for competition in list(pool):
        survivors = []
        for item in pool[competition]:
            match = exact.get(normalise(item["text"]))
            item_grams = grams(item["text"])
            best = max((cosine(item_grams, g), pid) for pid, g in reference_grams)
            closest.append((round(best[0], 3), item["label"], best[1]))
            if match or best[0] >= NEAR_DUPLICATE_COSINE:
                exclusions.append({"item": item["label"], "reason": f"overlaps {match or best[1]}"})
                continue
            survivors.append(item)
        pool[competition] = survivors
    closest.sort(reverse=True)

    unreviewed = sorted(
        item["label"]
        for items in pool.values()
        for item in items
        if re.search(r"figure|diagram|shown|below|pictur|\[asy\]|\\begin\{array\}", item["text"], re.IGNORECASE)
        and item["label"] not in FIGURE_REVIEW
    )
    if unreviewed:
        raise SystemExit(f"statements mention a figure but were not reviewed: {unreviewed}")

    queues = {c: sorted(items, key=lambda item: rank("matharena", item["problem_id"])) for c, items in pool.items()}
    for competition, items in queues.items():
        for position, item in enumerate(items, 1):
            item["position_in_competition"] = position
    order = []
    while any(queues.values()):
        for source in SOURCES:
            queue = queues[source["competition"]]
            if queue:
                order.append(queue.pop(0))
    selected = order[:TARGET]
    if len(selected) != TARGET:
        raise SystemExit(f"only {len(selected)} eligible problems")

    problems, answers, assignments = [], [], []
    for position, item in enumerate(selected, 1):
        source = item["source"]
        # source_split is Hugging Face's name for MathArena's only split, and
        # difficulty is a schema placeholder. Neither says how a problem is
        # used: every MathArena problem is test-only, and analysis selects
        # these problems by assignment (ANALYSIS_NOTE).
        problems.append(ProblemRecord(
            schema_version=1,
            problem_id=item["problem_id"],
            domain="math",
            source_dataset=source["repo_id"],
            source_revision=source["revision"],
            source_config=source["competition"],
            source_split="train",
            source_row=item["row_number"],
            content_sha256=item["content_sha256"],
            problem_text=item["text"],
            subject=source["competition"],
            difficulty=LEVEL_PLACEHOLDER,
            puzzle_size=None,
            num_houses=None,
            answer_columns=(),
            pilot_only=False,
        ))
        answers.append(ReferenceRecord(
            schema_version=1, problem_id=item["problem_id"], domain="math", reference=f"\\boxed{{{item['answer']}}}"
        ))
        assignments.append({
            "problem_id": item["problem_id"],
            "domain": "math",
            "competition": source["competition"],
            "source_problem_idx": item["problem_idx"],
            "order_position": position,
            "position_in_competition": item["position_in_competition"],
            "sets": [SET_NAME],
            "evaluation_only": True,
            "subject": source["competition"],
            "level": None,
            "official_split": None,
            "houses": None,
            "attributes": None,
            "related_group": None,
            "shared_panel": False,
            "thinking_block": None,
            "variant_note": VARIANTS.get(item["label"]),
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)
    staging = OUTPUT / "staging"
    staging.mkdir(exist_ok=True)
    write_jsonl_atomic(staging / "problem-list.jsonl", (p.to_dict() for p in problems))
    write_jsonl_atomic(staging / "answer-key.jsonl", (a.to_dict() for a in answers))
    write_jsonl_atomic(staging / "assignments.jsonl", assignments)
    files = {name: sha_file(staging / name) for name in ("problem-list.jsonl", "answer-key.jsonl", "assignments.jsonl")}
    selected_ids = [item["problem_id"] for item in selected]
    labels = {item["label"] for item in selected}
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "frozen_on": "2026-11-26",
        "purpose": "MathArena temporal-generalization check for Qwen3-4B non-thinking; no verifier is fitted or tuned on it",
        "selection_rule": SELECTION_RULE,
        "selection_seed": SEED,
        "qwen3_cutoff": QWEN3_CUTOFF,
        "sources": source_records,
        "license": LICENSE,
        "excluded": exclusions,
        "eligible_by_competition": {c: len(items) for c, items in pool.items()},
        "selected_by_competition": dict(Counter(item["competition"] for item in selected)),
        "level_placeholder": f"problem-list difficulty is {LEVEL_PLACEHOLDER} only because the record schema requires a level; MathArena has none",
        "analysis_selection": ANALYSIS_NOTE,
        "amendments": AMENDMENTS,
        "source_review": {
            "answer_keys": KEY_REVIEW,
            "figures": FIGURE_REVIEW,
            "variants": {label: note for label, note in VARIANTS.items()},
            "variants_selected": sorted(label for label in VARIANTS if label in labels),
            "revision_notes": REVISION_NOTES,
        },
        "overlap_check": {
            "against": "all 12,500 MATH problems (both official splits, all levels), the pilot list, and the main list",
            "exact_matches": 0,
            "near_duplicate_threshold": NEAR_DUPLICATE_COSINE,
            "closest": [{"cosine": c, "item": label, "reference": ref} for c, label, ref in closest[:3]],
        },
        "scoring_rules": SCORING_RULES,
        "set_counts": {SET_NAME: len(selected)},
        "problem_ids_sha256": hashlib.sha256("\n".join(selected_ids).encode()).hexdigest(),
        "files": files,
    }

    final = OUTPUT / "manifest.json"
    if final.exists():
        existing = json.loads(final.read_text())
        if existing.get("files") == files and existing == json.loads(json.dumps(manifest)):
            print("MathArena manifest is already frozen and its hashes still match.")
            for name in files:
                (staging / name).unlink()
            staging.rmdir()
            return
        # A recorded amendment may change assignment metadata and notes, never
        # the problems, their order, their text, or their keys.
        unchanged = (
            existing.get("problem_ids_sha256") == manifest["problem_ids_sha256"]
            and all(existing["files"].get(name) == files[name] for name in ("problem-list.jsonl", "answer-key.jsonl"))
        )
        if not (unchanged and "--amend-metadata" in sys.argv and len(manifest["amendments"]) > len(existing.get("amendments", []))):
            raise SystemExit(
                "a different frozen MathArena manifest already exists; do not overwrite it "
                "(only a recorded metadata amendment with --amend-metadata may replace it)"
            )
        print("Amending metadata; problems, order, text, and keys are unchanged.")
    for name in files:
        (staging / name).replace(OUTPUT / name)
    staging.rmdir()
    write_json_atomic(final, manifest)
    print(json.dumps({k: manifest[k] for k in (
        "excluded", "eligible_by_competition", "selected_by_competition", "overlap_check", "problem_ids_sha256",
    )}, indent=1))
    print("variants selected:", manifest["source_review"]["variants_selected"])


if __name__ == "__main__":
    main()
