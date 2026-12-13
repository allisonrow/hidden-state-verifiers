"""Summarize the T4 systems benchmark (exploratory, December 12, 2026).

Reports, on the 12 benchmark problems (6 MATH, 6 ZebraLogic):
  - median and total latency of one thinking-mode request run alone, and of a problem's eight
    non-thinking candidates run together, plus the hidden-state pass over those eight;
  - generation throughput (tokens per second) for each mode, alone and with every request at once,
    and the per-token cost ratio of thinking to non-thinking mode at each level of concurrency.

  python -B followups/systems/summarize_bench.py [outputs/bench-results.jsonl]
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "outputs" / "bench-results.jsonl"
    rows = [json.loads(line) for line in path.open()]
    by = {}
    for r in rows:
        by.setdefault(r["measure"], []).append(r)
    think = {r["problem_id"]: r for r in by.get("latency_thinking_single", [])}
    eight = {r["problem_id"]: r for r in by.get("latency_nonthinking_eight", [])}
    hidden = {r["problem_id"]: r for r in by.get("hidden_pass_eight", [])}
    problems = sorted(think)
    out = {"problems": len(problems), "per_problem": []}
    for p in problems:
        t, e, h = think[p], eight.get(p), hidden.get(p)
        out["per_problem"].append({
            "problem_id": p, "domain": t["domain"], "thinking_seconds": t["seconds"],
            "thinking_tokens": t["generated_tokens"], "eight_seconds": e and e["seconds"],
            "eight_tokens": e and e["generated_tokens"], "hidden_pass_seconds": h and h["seconds"],
            "eight_plus_hidden_seconds": e and h and round(e["seconds"] + h["seconds"], 3)})
    pp = out["per_problem"]

    def med(key, domain=None):
        values = [x[key] for x in pp if x[key] is not None and (domain is None or x["domain"] == domain)]
        return round(statistics.median(values), 1) if values else None

    for domain in (None, "math", "zebra"):
        label = domain or "all"
        out[f"median_{label}"] = {k: med(k, domain) for k in ("thinking_seconds", "eight_seconds", "hidden_pass_seconds",
                                                              "eight_plus_hidden_seconds", "thinking_tokens", "eight_tokens")}

    def tps(measures):
        rs = [r for m in measures for r in by.get(m, [])]
        tokens, seconds = sum(r["generated_tokens"] for r in rs), sum(r["seconds"] for r in rs)
        return round(tokens / seconds, 1) if seconds else None

    throughput = {"thinking_alone_c1": tps(["latency_thinking_single"]),
                  "thinking_all_c12": tps(["throughput_thinking_all"]),
                  "nonthinking_eight_c8": tps(["latency_nonthinking_eight"]),
                  "nonthinking_all_c96": tps(["throughput_nonthinking_all"])}
    out["tokens_per_second"] = throughput
    if all(throughput.values()):
        out["cost_ratio_thinking_to_nonthinking"] = {
            "thinking_c1_vs_nonthinking_c8": round(throughput["nonthinking_eight_c8"] / throughput["thinking_alone_c1"], 2),
            "thinking_c12_vs_nonthinking_c96": round(throughput["nonthinking_all_c96"] / throughput["thinking_all_c12"], 2)}
    out["engine_start_seconds"] = [r["seconds"] for r in by.get("engine_start", [])]
    out["hidden_peak_gpu_gib"] = max((r["peak_gpu_bytes"] or 0) / 2**30 for r in by.get("hidden_pass_eight", [{"peak_gpu_bytes": 0}]))
    out["gpu"] = next((r["nvidia_smi"] for r in rows if r.get("nvidia_smi")), None)
    target = path.parent / "bench-summary.json"
    target.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_problem"}, indent=2))


if __name__ == "__main__":
    main()
