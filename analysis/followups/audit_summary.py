"""Count the evaluation audit cases and the recorded scoring-rule corrections."""

import argparse
import json
from collections import Counter
from pathlib import Path

from analysis.common import ANALYSIS, write_json

AUDIT = ANALYSIS / "followup/audit"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((AUDIT / "evaluation-cases.json").read_bytes())
    groups = Counter()
    for case in cases:
        reasons = set(case["reasons"])
        if "invalid_values" in reasons:
            groups["invalid_values"] += 1
        elif reasons & {"truncated", "parse_failure"}:
            groups["truncated_or_unparsed"] += 1
        else:
            reason, = reasons
            groups[reason] += 1
    changes = json.loads((AUDIT / "label-changes.json").read_bytes())
    write_json(args.out, {
        "evaluation_cases": len(cases),
        "cases_by_reason": dict(groups),
        "labels_agreeing_with_original_rules": sum(case["automated_label"] == case["audit_label"] for case in cases),
        "false_to_true_corrections_by_rule": {
            name: sum(not row["before"] and row["after"] for row in rows) for name, rows in changes.items()
        },
    })


if __name__ == "__main__":
    main()
