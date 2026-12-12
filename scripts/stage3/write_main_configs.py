"""Write the frozen main-study job configs into configs/main/ (Stage 3).

Each run reads the frozen manifest in artifacts/main/frozen and selects its
problems from the frozen assignments. Seeds depend only on the configuration's
seed base, the problem, and the sample index, so the panel extension's
candidates 9-16 (sample indices 8-15) never reuse a seed from candidates 1-8.
All eight candidates of a problem are submitted to vLLM together; sample
indices 0-3 are labeled candidate batch 1 and 4-7 batch 2 for the nested
analyses.

The script refuses to change an existing config file.

    .venv/bin/python scripts/stage3/write_main_configs.py
"""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_ROOT / "configs/main"

MODELS = {
    "qwen3-4b": {
        "model_id": "Qwen/Qwen3-4B",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "expected_num_hidden_layers": 36,
        "expected_hidden_size": 2560,
    },
    "qwen3-1.7b": {
        "model_id": "Qwen/Qwen3-1.7B",
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "expected_num_hidden_layers": 28,
        "expected_hidden_size": 2048,
    },
}
# Qwen3's recommended sampling for each mode; caps from the Stage 3 design.
SAMPLING = {
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 8192},
    True: {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 16384},
}
SEED_BASE = {
    "qwen3-4b-nonthinking": 41000,
    "qwen3-1.7b-nonthinking": 42000,
    "qwen3-1.7b-thinking": 43000,
    "qwen3-4b-thinking": 44000,
}
# Planning allowance for the closing state pass, seconds per solution on one
# GPU. The pilot measured about 0.5 s per 1,000 tokens for Qwen3-4B and 0.28
# for Qwen3-1.7B; these allow about 1.5 times the expected main-study mean.
STATE_PASS_SECONDS = {
    "qwen3-4b-nonthinking": 2.0,
    "qwen3-1.7b-nonthinking": 1.0,
    "qwen3-1.7b-thinking": 4.0,
    "qwen3-4b-thinking": 0.0,
}


def config(run: str, configuration: str, assignment: dict, *, samples: int = 8, start: int = 0,
           generation_only: bool = False, note: str) -> dict:
    model_key, mode = configuration.rsplit("-", 1)
    thinking = mode == "thinking"
    capture = {
        "method": "separate_pass",
        "generator": "vllm",
        "vllm": {
            "gpu_memory_utilization": 0.92,
            "tensor_parallel_size": 1,
            "first_chunk_problems": 2,
        },
        "signal_names": ["block_output", "attention_output", "mlp_output"],
        "summary_names": ["reasoning_endpoint", "answer_endpoint", "reasoning_mean", "prompt_to_reasoning_delta"],
        "saved_dtype": "float32",
        "staging_tokens": 128,
        "check_reconstruction": False,
        "check_state_logprobs": True,
        "record_state_digests": False,
        "verify_with_replay": False,
    }
    if generation_only:
        capture["state_pass"] = False
    generation = {"do_sample": True, **SAMPLING[thinking], "samples_per_problem": samples,
                  "seed_base": SEED_BASE[configuration]}
    if start:
        generation["sample_index_start"] = start
    return {
        "schema_version": 1,
        "run_id": run,
        "purpose": "main_study_verifier_data",
        "note": note,
        "frozen_inputs_dir": "artifacts/main/frozen",
        "model": {**{k: v for k, v in MODELS[model_key].items() if k in ("model_id", "revision")},
                  "thinking": thinking, "torch_dtype": "float16",
                  **{k: v for k, v in MODELS[model_key].items() if k.startswith("expected_")}},
        "generation": generation,
        "capture": capture,
        "session_planning": {"state_pass_seconds_per_solution": 0.0 if generation_only
                             else STATE_PASS_SECONDS[configuration]},
        "problem_ids": "main_assignment",
        "assignment": assignment,
    }


def runs() -> dict[str, dict]:
    out = {}
    c = "qwen3-4b-nonthinking"
    out["qwen3-4b-nonthinking-math-train"] = config(
        "main-qwen3-4b-nonthinking-math-train-v1", c, {"sets": [f"{c}:math-train"]},
        note="Core configuration. Official MATH Level 5 training problems, 30 per subject, N = 8.")
    out["qwen3-4b-nonthinking-math-test"] = config(
        "main-qwen3-4b-nonthinking-math-test-v1", c, {"sets": [f"{c}:math-test"]},
        note="Core configuration. Official MATH Level 5 test problems, 40 per subject, N = 8.")
    out["qwen3-4b-nonthinking-logic"] = config(
        "main-qwen3-4b-nonthinking-logic-v1", c,
        {"sets": [f"{c}:logic-2h", f"{c}:logic-3h", f"{c}:logic-4h", f"{c}:logic-5h"]},
        note="Core configuration. ZebraLogic 2, 3, 4 houses (70 each) and the 5-house stratum (30), N = 8.")
    out["qwen3-4b-nonthinking-panel-extension"] = config(
        "main-qwen3-4b-nonthinking-panel-extension-v1", c,
        {"sets": [f"{c}:math-test", f"{c}:logic-4h"], "shared_panel_only": True}, start=8,
        note="Candidates 9-16 (sample indices 8-15) on the 140 shared-panel problems, for the equal-compute curve only.")
    c = "qwen3-1.7b-nonthinking"
    out["qwen3-1.7b-nonthinking-math"] = config(
        "main-qwen3-1.7b-nonthinking-math-v1", c, {"sets": [f"{c}:math-train", f"{c}:math-test"]},
        note="Official MATH Level 5 training and test problems, 30 per subject each, N = 8.")
    out["qwen3-1.7b-nonthinking-logic"] = config(
        "main-qwen3-1.7b-nonthinking-logic-v1", c, {"sets": [f"{c}:logic-2h", f"{c}:logic-4h"]},
        note="All 190 unused 2-house puzzles and the 70 shared-panel 4-house puzzles, N = 8.")
    out["qwen3-1.7b-nonthinking-panel-extension"] = config(
        "main-qwen3-1.7b-nonthinking-panel-extension-v1", c,
        {"sets": [f"{c}:math-test", f"{c}:logic-4h"], "shared_panel_only": True}, start=8,
        note="Optional. Candidates 9-16 on the shared panel; deferred first if compute is tight.")
    c = "qwen3-1.7b-thinking"
    for block in range(10):
        out[f"qwen3-1.7b-thinking-block-{block:02d}"] = config(
            f"main-qwen3-1.7b-thinking-block-{block:02d}-v1", c,
            {"sets": [f"{c}:math-train", f"{c}:math-test", f"{c}:logic-4h"], "blocks": [block]},
            note=f"Fixed block {block} of 10: one training and one test MATH problem per subject "
                 "and seven shared-panel 4-house puzzles, N = 8. Blocks run in order and only whole blocks are analyzed.")
    c = "qwen3-4b-thinking"
    out["qwen3-4b-thinking-panel"] = config(
        "main-qwen3-4b-thinking-panel-v1", c, {"sets": [f"{c}:panel-math", f"{c}:panel-logic"]},
        samples=1, generation_only=True,
        note="Single-response baseline on the 140 shared-panel problems. Generation only; no verifier features.")
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    changed = []
    for name, value in runs().items():
        path = OUTPUT / f"{name}.yaml"
        text = yaml.safe_dump(value, sort_keys=False, width=100)
        if path.exists():
            if path.read_text() != text:
                changed.append(path.name)
            continue
        path.write_text(text)
    if changed:
        sys.exit(f"refusing to change existing configs: {changed}")
    print(f"{len(runs())} configs in {OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
