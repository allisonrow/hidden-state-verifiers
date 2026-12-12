"""Stage 3 compute schedule from measured pilot throughput.

Throughput is the pilot's measured vLLM engine rate per T4, token-weighted
over its largest comparable jobs (generation summaries in
artifacts/kaggle/output/*/session-01/*/model-run/generation-summaries):

- Qwen3-4B non-thinking, MATH expansion: 110 tokens/s;
- Qwen3-1.7B thinking, screen and expansion: 65 tokens/s;
- Qwen3-4B thinking, screen: 35 tokens/s;
- Qwen3-1.7B non-thinking was not run on vLLM in the pilot. The vLLM probe
  measured 248 tokens/s for Qwen3-1.7B on one T4; 250 is used and is the
  least certain rate here.

State-pass time is the pilot's measured 0.5 s per 1,000 tokens for Qwen3-4B
and 0.28 for Qwen3-1.7B, applied to prompt plus generated tokens. Costs are
session-hours (wall clock of one dual-T4 session).

The "slow" scenario is 15 percent below measured throughput with every
non-thinking MATH output truncated in the pilot running to the 8,192-token cap.
It sets the cutoff, not the plan.
"""

import math

PROMPT_TOKENS = 300
RATE = {"4B-NT": 110, "1.7B-NT": 250, "1.7B-T": 65, "4B-T": 35}
STATE_PER_KTOK = {"4B-NT": 0.5, "1.7B-NT": 0.28, "1.7B-T": 0.28, "4B-T": 0.0}

# Mean generated tokens per solution: planning value and slow value. The
# pilot's non-thinking MATH means were censored at 4,096 tokens; the plan gives
# each output truncated in the pilot half of the new headroom, the slow case all.
TOKENS = {
    ("4B-NT", "math"): (1817 + 0.175 * 2048, 1817 + 0.175 * 4096),
    ("4B-NT", "zebra2"): (507, 507),
    ("4B-NT", "zebra3"): (1136, 1136),
    ("4B-NT", "zebra4"): (1521, 1521),
    ("4B-NT", "zebra5"): (2400, 4096),  # not piloted
    ("4B-NT", "matharena"): (4096, 6144),  # not piloted
    ("1.7B-NT", "math"): (1692 + 0.075 * 2048, 1692 + 0.075 * 4096),
    ("1.7B-NT", "zebra2"): (101, 101),
    ("1.7B-NT", "zebra4"): (178, 178),
    ("1.7B-T", "math"): (8134, 8134),
    ("1.7B-T", "zebra4"): (7392, 7392),
    ("4B-T", "math"): (7575, 7575),
    ("4B-T", "zebra4"): (5032, 5032),
}


def gpu_seconds(config: str, stratum: str, slow: bool = False) -> float:
    """Measured GPU-seconds for one candidate: generation plus state pass."""

    tokens = TOKENS[(config, stratum)][1 if slow else 0]
    rate = RATE[config] * (0.85 if slow else 1.0)
    return tokens / rate + STATE_PER_KTOK[config] * (tokens + PROMPT_TOKENS) / 1000


# Jobs in execution priority, each (name, [(config, stratum, problems, candidates)]).
JOBS = [
    ("4B-NT MATH train", [("4B-NT", "math", 210, 8)]),
    ("4B-NT MATH test", [("4B-NT", "math", 280, 8)]),
    ("4B-NT logic", [("4B-NT", "zebra2", 70, 8), ("4B-NT", "zebra3", 70, 8),
                     ("4B-NT", "zebra4", 70, 8), ("4B-NT", "zebra5", 30, 8)]),
    ("1.7B-NT MATH", [("1.7B-NT", "math", 420, 8)]),
    ("1.7B-NT logic", [("1.7B-NT", "zebra2", 190, 8), ("1.7B-NT", "zebra4", 70, 8)]),
    ("4B-T panel", [("4B-T", "math", 70, 1), ("4B-T", "zebra4", 70, 1)]),
    ("4B-NT panel candidates 9-16", [("4B-NT", "math", 70, 8), ("4B-NT", "zebra4", 70, 8)]),
    *[(f"1.7B-T block {b:02d}", [("1.7B-T", "math", 14, 8), ("1.7B-T", "zebra4", 7, 8)]) for b in range(10)],
    ("4B-NT MathArena", [("4B-NT", "matharena", 70, 8)]),
    ("1.7B-NT panel candidates 9-16 (optional)", [("1.7B-NT", "math", 70, 8), ("1.7B-NT", "zebra4", 70, 8)]),
]
JOB_START_HOURS = 4 / 60  # model loads and preflight, both GPUs
SESSION_HOURS = 0.2  # bundle, install, Drive probe, final sweep
SESSIONS = 5
AVAILABLE = 23.5 + 30.0  # Kaggle GPU hours: the rest of one weekly quota plus the next week's 30


def hours(parts, slow=False):
    return sum(problems * n * gpu_seconds(c, s, slow) for c, s, problems, n in parts) / 2 / 3600


def main() -> None:
    overhead = SESSIONS * SESSION_HOURS
    print(f"available {AVAILABLE} session-hours; fixed session overhead {overhead:.1f}\n")
    print(f"{'job':44s} {'hours':>6s} {'slow':>6s} {'cum':>6s} {'cum slow':>8s}")
    cumulative = cumulative_slow = overhead
    for name, parts in JOBS:
        h = hours(parts) + JOB_START_HOURS
        hs = hours(parts, True) + JOB_START_HOURS
        cumulative += h
        cumulative_slow += hs
        flag = "" if cumulative <= AVAILABLE else "  <- beyond quota"
        print(f"{name:44s} {h:6.2f} {hs:6.2f} {cumulative:6.1f} {cumulative_slow:8.1f}{flag}")

    print("\nper-candidate GPU-seconds (generation + state pass):")
    for key in [("4B-NT", "math"), ("4B-NT", "zebra4"), ("1.7B-NT", "math"), ("1.7B-NT", "zebra4"),
                ("1.7B-T", "math"), ("1.7B-T", "zebra4"), ("4B-T", "math"), ("4B-T", "zebra4")]:
        print(f"  {key[0]:8s} {key[1]:7s} {gpu_seconds(*key):7.1f}")

    print("\nequal compute: non-thinking candidates costing one Qwen3-4B thinking response")
    for config in ["4B-NT", "1.7B-NT", "1.7B-T"]:
        for thinking, stratum in [("math", "math"), ("zebra4", "zebra4")]:
            budget = gpu_seconds("4B-T", thinking)
            planned = budget / gpu_seconds(config, stratum)
            slow_nt = budget / gpu_seconds(config, stratum, slow=True)
            fast_nt = budget / (gpu_seconds(config, stratum) * 0.8)
            print(f"  {config:8s} {stratum:7s} matched N = {planned:5.1f} "
                  f"(range {min(slow_nt, fast_nt):.1f} to {max(slow_nt, fast_nt):.1f})")

    # Precision planning, N = 4 pilot mixed rates (conservative for N = 8).
    sd_rank, disagreement = 0.35, 0.30
    print("\nplanning precision (95% half-width), full allocation:")
    for label, mixed, total in [
        ("4B-NT MATH test", 168, 280), ("4B-NT logic 2-4h", 98, 210),
        ("1.7B-NT MATH test", 126, 210), ("1.7B-NT logic", 38, 260),
        ("1.7B-T MATH test, 10 blocks", 21, 70), ("1.7B-T logic, 10 blocks", 21, 70),
        ("1.7B-T MATH test, 9 blocks", 18.9, 63), ("1.7B-T MATH test, 8 blocks", 16.8, 56),
    ]:
        print(f"  {label:30s} mixed {mixed:5.1f}  ranking +/-{1.96 * sd_rank / math.sqrt(mixed):.3f}  "
              f"selection +/-{1.96 * math.sqrt(disagreement * mixed) / total:.3f}")


if __name__ == "__main__":
    main()
