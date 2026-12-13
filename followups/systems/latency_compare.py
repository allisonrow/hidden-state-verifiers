"""Per-problem latency: one thinking-mode response alone against eight non-thinking candidates
generated together plus their hidden-state pass (exploratory, December 12, 2026).

Generation times come from the benchmark (bench-1). The hidden-state pass time is the study's own
recorded pass for the same eight saved candidates (candidates.json.gz, state_pass_seconds), on the
same T4 and model; the benchmark's stand-in pass ran out of memory after two problems.
"""
import gzip, json, statistics
from pathlib import Path
RELEASE = Path(__file__).resolve().parents[2]  # the release root
HERE = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (HERE / "outputs/bench-results.jsonl").open()]
cands = json.load(gzip.open(RELEASE / "artifacts/analysis/evaluation/candidates.json.gz", "rt"))
bench = json.loads(gzip.open(HERE / "data/bench-inputs.json.gz", "rt").read())
recorded = {c["solution_id"]: c["state_pass_seconds"] for v in cands.values() for c in v}
think = {r["problem_id"]: r for r in rows if r["measure"] == "latency_thinking_single"}
eight = {r["problem_id"]: r for r in rows if r["measure"] == "latency_nonthinking_eight"}
per = []
for p in bench["problems"]:
    pid = p["problem_id"]
    hidden = sum(recorded[c["solution_id"]] for c in p["nonthinking"])
    per.append({"problem_id": pid, "domain": p["domain"], "thinking_s": think[pid]["seconds"],
                "thinking_tokens": think[pid]["generated_tokens"], "eight_s": eight[pid]["seconds"],
                "eight_tokens": eight[pid]["generated_tokens"], "hidden_pass_s": round(hidden, 2),
                "eight_plus_hidden_s": round(eight[pid]["seconds"] + hidden, 2)})
med = lambda k, d=None: round(statistics.median(x[k] for x in per if d in (None, x["domain"])), 1)
summary = {"problems": len(per),
           "median": {k: med(k) for k in ("thinking_s", "eight_s", "hidden_pass_s", "eight_plus_hidden_s")},
           "median_math": {k: med(k, "math") for k in ("thinking_s", "eight_plus_hidden_s")},
           "median_zebra": {k: med(k, "zebra") for k in ("thinking_s", "eight_plus_hidden_s")},
           "eight_plus_hidden_faster_on": sum(x["eight_plus_hidden_s"] < x["thinking_s"] for x in per),
           "hidden_share_of_eight_plus_hidden_median_pct": round(100 * statistics.median(x["hidden_pass_s"] / x["eight_plus_hidden_s"] for x in per), 1),
           "per_problem": per}
(HERE / "outputs/latency-compare.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "per_problem"}, indent=1))
for x in per:
    print(f"{x['problem_id'][:28]:28s} think {x['thinking_s']:7.1f}s ({x['thinking_tokens']:5d} tok)  eight {x['eight_s']:6.1f}s + hidden {x['hidden_pass_s']:5.1f}s = {x['eight_plus_hidden_s']:6.1f}s")
