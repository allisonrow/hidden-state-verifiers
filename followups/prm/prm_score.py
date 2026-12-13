"""Score candidate solutions with a process reward model (default Qwen/Qwen2.5-Math-PRM-7B).

Exploratory follow-up (December 12, 2026). Runs in a Kaggle session (2x T4, fp16) or on a CPU for
the dry run (bf16). Reads the label-free input built by prepare_inputs.py and writes one JSON line
per candidate with every step reward. The primary aggregate, fixed before any score was seen, is
the minimum step reward; others are computed later from the saved step rewards.

Input format, following the model card: system prompt, the problem as the user turn, and the
solution as the assistant turn with "<extra_0>" after each step. Steps are the solution split on
blank lines, dropping empty pieces and divider lines such as "---". A candidate longer than the
model's context keeps the system and user turns and drops its earliest steps until it fits; the
number dropped is recorded.

Safety for GPU time: the longest candidates go first, so a memory error shows at once; the
check candidates (the dry run's) are scored first and the run stops if any reward is not finite
or differs from the dry run's by more than --check-tolerance; output is appended after every
batch, so a session that reaches --deadline-seconds can be resumed with --resume.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
STEP_TOKEN = "<extra_0>"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_steps(solution: str) -> list[str]:
    steps = [piece.strip() for piece in solution.split("\n\n")]
    steps = [s for s in steps if s and set(s) - set("-*_= \n")]
    return steps or [solution.strip() or "(empty)"]


def build(tokenizer, problem: str, steps: list[str], max_length: int) -> tuple[list[int], int]:
    """Token IDs for the conversation and the number of earliest steps dropped to fit."""

    def encode(kept):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": problem},
                    {"role": "assistant", "content": STEP_TOKEN.join(kept) + STEP_TOKEN}]
        return tokenizer.encode(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))

    dropped = 0
    while True:
        kept = steps[dropped:]
        ids = encode(kept)
        if len(ids) <= max_length:
            return ids, dropped
        if dropped == len(steps) - 1:
            # one step left and still too long: keep the end of that step, where the answer is
            text = kept[0]
            while len(ids) > max_length and len(text) > 1:
                text = text[max(1, (len(ids) - max_length) * 2):]
                ids = encode([text])
            if len(ids) > max_length:
                raise ValueError("the problem alone exceeds the model's context")
            return ids, dropped
        # drop enough steps at once to make progress on very long candidates
        over = len(ids) - max_length
        step_lengths = [len(tokenizer.encode(s)) + 1 for s in kept]
        cut, removed = 0, 0
        while removed < over and cut < len(kept) - 1:
            removed += step_lengths[cut]
            cut += 1
        dropped += max(cut, 1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Math-PRM-7B")
    parser.add_argument("--revision", default=None, help="pinned commit; resolved and recorded if omitted")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--device-map", default="auto", help="'auto' for GPUs, 'cpu' for the dry run")
    parser.add_argument("--max-length", type=int, default=None, help="default: the model's max_position_embeddings")
    parser.add_argument("--token-budget", type=int, default=16384, help="padded tokens per batch")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--only", type=Path, default=None, help="file of solution IDs to score (dry run)")
    parser.add_argument("--check-ids", type=Path, default=None, help="solution IDs scored first as a check")
    parser.add_argument("--check-reference", type=Path, default=None, help="dry-run scores to compare with")
    parser.add_argument("--check-tolerance", type=float, default=0.05)
    parser.add_argument("--resume", type=Path, nargs="*", default=[], help="earlier prm-scores.jsonl files")
    parser.add_argument("--deadline-seconds", type=float, default=11 * 3600)
    args = parser.parse_args(argv)
    started = time.time()

    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    scores_path = args.out / "prm-scores.jsonl"
    status_path = args.out / "status.json"
    revision = args.revision or HfApi().model_info(args.model).sha
    dtype = getattr(torch, args.dtype)
    environment = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
                   "transformers": transformers.__version__, "cuda": torch.version.cuda,
                   "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    print(json.dumps({"event": "start", "model": args.model, "revision": revision, "dtype": args.dtype,
                      **environment}), flush=True)

    rows = [json.loads(line) for line in gzip.open(args.inputs, "rt")]
    if args.only:
        only = set(args.only.read_text().split())
        rows = [r for r in rows if r["solution_id"] in only]
        if len(rows) != len(only):
            raise SystemExit(f"--only names {len(only)} IDs but {len(rows)} were found")
    done: set[str] = set()
    for path in [*args.resume, scores_path]:
        if path.exists():
            for line in path.open():
                record = json.loads(line)
                done.add(record["solution_id"])
                if path != scores_path:
                    with scores_path.open("a") as out:
                        out.write(line if line.endswith("\n") else line + "\n")
    todo = [r for r in rows if r["solution_id"] not in done]

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, revision=revision, torch_dtype=dtype, device_map=args.device_map,
                                      trust_remote_code=True).eval()
    max_length = args.max_length or int(model.config.max_position_embeddings)
    step_id = tokenizer.encode(STEP_TOKEN)
    if len(step_id) != 1:
        raise SystemExit(f"{STEP_TOKEN!r} is not a single token: {step_id}")
    step_id = step_id[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    first_device = next(model.parameters()).device
    print(json.dumps({"event": "loaded", "max_length": max_length, "step_token_id": step_id, "to_score": len(todo),
                      "already_scored": len(done), "load_seconds": round(time.time() - started, 1)}), flush=True)

    built = []
    for r in todo:
        steps = split_steps(r["solution"])
        ids, dropped = build(tokenizer, r["problem"], steps, max_length)
        n_marks = sum(1 for t in ids if t == step_id)
        built.append((r["solution_id"], ids, len(steps), dropped, n_marks))
    check = set(args.check_ids.read_text().split()) if args.check_ids else set()
    built.sort(key=lambda b: (b[0] not in check, -len(b[1]), b[0]))  # check IDs first, then longest first

    reference = {}
    if args.check_reference:
        for line in args.check_reference.open():
            record = json.loads(line)
            reference[record["solution_id"]] = record["min_reward"]

    def batches():
        i = 0
        while i < len(built):
            length = len(built[i][1])
            size = max(1, min(args.max_batch, args.token_budget // max(length, 1)))
            if built[i][0] in check:  # keep check candidates in their own batches
                size = min(size, sum(1 for b in built[i:i + size] if b[0] in check)) or 1
            yield built[i:i + size]
            i += size

    scored, tokens, last_report = 0, 0, time.time()
    stopped_for_deadline = False
    with scores_path.open("a") as out, torch.inference_mode():
        for batch in batches():
            if time.time() - started > args.deadline_seconds:
                stopped_for_deadline = True
                break
            width = max(len(b[1]) for b in batch)
            input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
            attention = torch.zeros((len(batch), width), dtype=torch.long)
            for j, b in enumerate(batch):
                input_ids[j, :len(b[1])] = torch.tensor(b[1])
                attention[j, :len(b[1])] = 1
            input_ids, attention = input_ids.to(first_device), attention.to(first_device)
            logits = model(input_ids=input_ids, attention_mask=attention, use_cache=False)[0]
            probabilities = torch.softmax(logits.float(), dim=-1)[..., 1]
            lines = []
            for j, (solution_id, ids, n_steps, dropped, n_marks) in enumerate(batch):
                mask = input_ids[j, :len(ids)] == step_id
                rewards = probabilities[j, :len(ids)][mask].tolist()
                if not rewards or not all(math.isfinite(x) for x in rewards):
                    status_path.write_text(json.dumps({"complete": False, "error": "non-finite or missing rewards",
                                                       "solution_id": solution_id, "rewards": rewards[:20]}))
                    print(json.dumps({"event": "abort", "solution_id": solution_id, "reason": "non-finite"}), flush=True)
                    return 2
                record = {"solution_id": solution_id, "step_rewards": [round(x, 6) for x in rewards],
                          "min_reward": round(min(rewards), 6), "steps": n_steps, "dropped_steps": dropped,
                          "tokens": len(ids)}
                if solution_id in reference and abs(record["min_reward"] - reference[solution_id]) > args.check_tolerance:
                    status_path.write_text(json.dumps({"complete": False, "error": "check mismatch",
                                                       "solution_id": solution_id, "got": record["min_reward"],
                                                       "reference": reference[solution_id]}))
                    print(json.dumps({"event": "abort", "solution_id": solution_id, "reason": "check mismatch",
                                      "got": record["min_reward"], "reference": reference[solution_id]}), flush=True)
                    return 3
                lines.append(json.dumps(record))
            out.write("\n".join(lines) + "\n")
            out.flush()
            scored += len(batch)
            tokens += sum(len(b[1]) for b in batch)
            if scored == len(check) and check:
                print(json.dumps({"event": "check-passed", "candidates": len(check)}), flush=True)
            if time.time() - last_report > 120 or scored == len(built):
                elapsed = time.time() - started
                print(json.dumps({"event": "progress", "scored": scored, "of": len(built), "tokens": tokens,
                                  "elapsed_s": round(elapsed), "batch_width": width}), flush=True)
                last_report = time.time()

    total = len(done) + scored
    status = {"complete": total == len(rows) and not stopped_for_deadline, "scored_this_session": scored,
              "scored_total": total, "of": len(rows), "stopped_for_deadline": stopped_for_deadline,
              "model": args.model, "revision": revision, "dtype": args.dtype, "max_length": max_length,
              "step_token_id": step_id, "inputs_sha256": sha256(args.inputs), "code_sha256": sha256(Path(__file__)),
              "tokens_this_session": tokens, "seconds": round(time.time() - started), **environment}
    status_path.write_text(json.dumps(status, indent=2))
    print(json.dumps({"event": "done", **{k: status[k] for k in ("complete", "scored_total", "of", "seconds")}}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
