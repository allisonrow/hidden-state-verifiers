"""T4 systems benchmark for Qwen3-4B: request latency, throughput by concurrency, and the hidden-state pass.

Exploratory follow-up (December 12, 2026). Runs in a Kaggle session on one T4 with vLLM 0.29.0,
fp16, and the study's prompts, seeds, and sampling settings (from prepare_bench.py). Each stage
runs in its own process so GPU memory is released between stages.

  bench.py vllm   --inputs F --out D [--dry-run]
      warm-up; latency of one thinking-mode request alone (concurrency 1), per problem;
      latency of a problem's eight non-thinking requests submitted together, per problem;
      throughput with all 96 non-thinking requests, then all 12 thinking requests, submitted at once.
  bench.py hidden --inputs F --out D [--dry-run]
      time of a Transformers forward pass with hidden states over each saved candidate
      (prompt plus generated tokens), one candidate at a time, summed per problem; peak memory.

Results are appended to D/bench-results.jsonl after every measurement. --dry-run checks the
installation and the code path on a CPU: a stand-in engine for vLLM, and one real forward pass
on a short candidate for the hidden stage.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def emit(out: Path, record: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "bench-results.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "per_request"}), flush=True)


def gpu_info() -> dict:
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.sm,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        text = "none"
    return {"nvidia_smi": text, "python": sys.version.split()[0], "platform": platform.platform()}


class FakeLLM:
    """Stand-in for vllm.LLM in the dry run: returns the saved lengths, capped, after a short sleep."""

    def __init__(self, saved_lengths: dict):
        self.saved = saved_lengths

    def generate(self, prompts, params, use_tqdm=False):
        class Completion:
            def __init__(self, n):
                self.token_ids = list(range(n))
                self.finish_reason = "length"

        class Output:
            def __init__(self, n):
                self.outputs = [Completion(n)]

        time.sleep(0.01 * len(prompts))
        return [Output(min(16, p.max_tokens)) for p in params]


def vllm_stage(args, data) -> None:
    import os
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    if vllm.__version__ != "0.29.0":
        raise SystemExit(f"vLLM {vllm.__version__} is installed, not 0.29.0")
    max_prompt = max(len(r["prompt_token_ids"]) for p in data["problems"]
                     for r in [p["thinking"], *p["nonthinking"]])
    common = {"stage": "vllm", "vllm": vllm.__version__, "dry_run": args.dry_run, **gpu_info(),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    started = time.perf_counter()
    if args.dry_run:
        llm = FakeLLM({})
    else:
        llm = LLM(model=data["model_id"], revision=data["model_revision"], dtype="float16",
                  gpu_memory_utilization=0.92, max_model_len=max_prompt + 16384, seed=0)
    emit(args.out, {**common, "measure": "engine_start", "seconds": round(time.perf_counter() - started, 2),
                    "max_model_len": max_prompt + 16384})

    def params(r, max_tokens=None):
        return SamplingParams(temperature=r["temperature"], top_p=r["top_p"], top_k=r["top_k"],
                              max_tokens=max_tokens or r["max_tokens"], seed=r["seed"])

    def run(name, requests, per_request_meta, max_tokens=None, **extra):
        t0 = time.perf_counter()
        outputs = llm.generate([TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in requests],
                               [params(r, max_tokens) for r in requests], use_tqdm=False)
        seconds = time.perf_counter() - t0
        tokens = [len(o.outputs[0].token_ids) for o in outputs]
        emit(args.out, {**common, "measure": name, "requests": len(requests), "seconds": round(seconds, 3),
                        "generated_tokens": sum(tokens), "tokens_per_second": round(sum(tokens) / seconds, 2),
                        "max_request_tokens": max(tokens), **extra,
                        "per_request": [{**m, "tokens": t, "finish": o.outputs[0].finish_reason}
                                        for m, t, o in zip(per_request_meta, tokens, outputs)]})
        return seconds

    problems = data["problems"][:1] if args.dry_run else data["problems"]
    first = problems[0]["nonthinking"][0]
    run("warmup", [first], [{"solution_id": first["solution_id"]}], max_tokens=32)
    for p in problems:  # one thinking-mode request alone
        r = p["thinking"]
        run("latency_thinking_single", [r], [{"solution_id": r["solution_id"]}], problem_id=p["problem_id"],
            domain=p["domain"], saved_tokens=r["saved_generated_tokens"])
    for p in problems:  # a problem's eight candidates together
        rs = p["nonthinking"]
        run("latency_nonthinking_eight", rs, [{"solution_id": r["solution_id"]} for r in rs],
            problem_id=p["problem_id"], domain=p["domain"], saved_tokens=sum(r["saved_generated_tokens"] for r in rs))
    all_non = [r for p in problems for r in p["nonthinking"]]
    run("throughput_nonthinking_all", all_non, [{"solution_id": r["solution_id"]} for r in all_non])
    all_think = [p["thinking"] for p in problems]
    run("throughput_thinking_all", all_think, [{"solution_id": r["solution_id"]} for r in all_think])
    emit(args.out, {**common, "measure": "vllm_stage_done", "seconds": round(time.perf_counter() - started, 1)})


def hidden_stage(args, data) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    device = "cpu" if args.dry_run else "cuda"
    dtype = torch.bfloat16 if args.dry_run else torch.float16
    common = {"stage": "hidden", "transformers": transformers.__version__, "torch": torch.__version__,
              "dry_run": args.dry_run, **gpu_info()}
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(data["model_id"], revision=data["model_revision"], torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()
    emit(args.out, {**common, "measure": "hidden_load", "seconds": round(time.perf_counter() - t0, 2)})
    problems = data["problems"][:1] if args.dry_run else data["problems"]

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    with torch.inference_mode():
        warm = problems[0]["nonthinking"][0]
        ids = torch.tensor([warm["prompt_token_ids"] + warm["generated_token_ids"][:64]], device=device)
        model(ids, output_hidden_states=True, use_cache=False)
        for p in problems:
            per = []
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for r in p["nonthinking"][:1] if args.dry_run else p["nonthinking"]:
                generated = r["generated_token_ids"][:64] if args.dry_run else r["generated_token_ids"]
                ids = torch.tensor([r["prompt_token_ids"] + generated], device=device)
                sync()
                t = time.perf_counter()
                out = model(ids, output_hidden_states=True, use_cache=False)
                summary = torch.stack([h[0, -1] for h in out.hidden_states]).float().cpu()  # touch every layer
                sync()
                per.append({"solution_id": r["solution_id"], "tokens": ids.shape[1],
                            "seconds": round(time.perf_counter() - t, 4), "layers": len(out.hidden_states),
                            "finite": bool(torch.isfinite(summary).all())})
                del out
            emit(args.out, {**common, "measure": "hidden_pass_eight", "problem_id": p["problem_id"],
                            "domain": p["domain"], "seconds": round(sum(x["seconds"] for x in per), 3),
                            "tokens": sum(x["tokens"] for x in per),
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
                            "per_request": per})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("vllm", "hidden"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    data = json.loads(gzip.open(args.inputs, "rt").read())
    (vllm_stage if args.stage == "vllm" else hidden_stage)(args, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
