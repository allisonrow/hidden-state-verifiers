"""Markdown tables from results/<config>/evaluation.json (exploratory). Prints to stdout."""

import json
import sys

from analysis.common import ANALYSIS
NAMES = {"math_held_out": "MATH, held-out subject", "math_familiar": "MATH, familiar subject",
         "zebra_math_trained": "ZebraLogic, MATH-trained"}
PAIRS = (("matched_minus_logprob", "Hidden states + log-prob minus log-prob control"),
         ("matched_minus_frozen_residual", "Hidden states + log-prob minus frozen hidden-state verifier"),
         ("frozen_residual_minus_frozen_control", "Frozen hidden-state minus frozen control (reference)"),
         ("logprob_minus_frozen_control", "Log-prob control minus frozen control (reference)"))


def fmt(d):
    return f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"


def main(config="qwen3-4b-nonthinking-pooled"):
    e = json.loads((ANALYSIS / "followup/matched" / config / "evaluation.json").read_text())
    print("| Evaluation | Problems | Mixed | " + " | ".join(label for _, label in PAIRS) + " |")
    print("| --- | ---: | ---: |" + " --- |" * len(PAIRS))
    for key, name in NAMES.items():
        r = e[key]
        print(f"| {name} | {r['problems']} | {r['mixed']} | "
              + " | ".join(fmt(r["ranking_differences"][p]) for p, _ in PAIRS) + " |")
    print()
    sel = (*PAIRS[:2], ("matched_minus_majority", "Hidden states + log-prob minus majority vote"),
           ("logprob_minus_majority", "Log-prob control minus majority vote"))
    print("| Evaluation | Problems | " + " | ".join(label for _, label in sel) + " |")
    print("| --- | ---: |" + " --- |" * len(sel))
    for key, name in NAMES.items():
        r = e[key]
        print(f"| {name} | {r['problems']} | " + " | ".join(fmt(r["selection_differences"][p]) for p, _ in sel) + " |")
    print()
    print("| Evaluation | Ranking: frozen control | frozen hidden-state | log-prob control | hidden states + log-prob |"
          " Selection: majority | frozen hidden-state | log-prob control | hidden states + log-prob |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, name in NAMES.items():
        r = e[key]
        rk, sl = r["ranking"], r["selection"]
        print(f"| {name} | {rk['frozen_control']:.3f} | {rk['frozen_residual']:.3f} | {rk['logprob']:.3f} | "
              f"{rk['matched']:.3f} | {sl['majority']:.3f} | {sl['frozen_residual']:.3f} | {sl['logprob']:.3f} | "
              f"{sl['matched']:.3f} |")
    print()
    for part, meta in sorted(e["fits"].items()):
        s = meta["settings"]["matched"]
        print(f"- {part}: PCA {s['k']}, C {s['c']:.4g}, training CV {meta['cv']:.3f}, "
              f"{meta['training_problems']} problems, frozen fold caches {meta['used_frozen_fold_caches']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
