"""Session wall times from Kaggle, Colab, and local run logs.

Read-only. For each log it finds the bracketed timestamps
("[HH:MM:SS]" or "[YYYY-MM-DD HH:MM:SS]"), and reports the first and last,
the elapsed time (time-only stamps are unwrapped across midnight), any
"SESSION_DONE after N s" line, and the hardware the log names. Writes
session-walltimes.json next to this script.
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from analysis.common import ANALYSIS, ROOT as PROJECT

ART = PROJECT / "artifacts"
OUT = ANALYSIS / "followup/compute" / "session-walltimes.json"
FULL = re.compile(r"\[(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):(\d{2})\]")
TIME = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\]")
DONE = re.compile(r"SESSION_DONE after (\d+) s")
HW = re.compile(r"Tesla T4 x\d|Tesla T4|NVIDIA [A-Z0-9-]+|cuda:\d|device[= ]\w+|accelerator[=: ]\S+|TPU|solver[=: ]\w+", re.I)


def scan(path: Path) -> dict:
    first = last = None
    elapsed = 0
    prev = None
    done = None
    hw = set()
    lines = 0
    with path.open(errors="replace") as f:
        for line in f:
            lines += 1
            m = FULL.search(line)
            if m:
                t = datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}", "%Y-%m-%d %H:%M:%S")
                first = first or t
                last = t
            else:
                m = TIME.match(line)
                if m:
                    s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                    if prev is not None:
                        d = s - prev
                        if d < 0:
                            d += 86400
                        elapsed += d
                    prev = s
            d = DONE.search(line)
            if d:
                done = int(d.group(1))
            for h in HW.findall(line[:400]):
                hw.add(h)
    if first is not None:
        elapsed = (last - first).total_seconds()
    return {"lines": lines, "first": first.isoformat() if first else None,
            "last": last.isoformat() if last else None,
            "elapsed_seconds_from_stamps": elapsed, "session_done_seconds": done,
            "hardware_mentions": sorted(hw)[:12]}


def main():
    dirs = [ART / "kaggle", ART / "colab" / "logs", ART / "analysis" / "training-cv", ART / "analysis",
            ART / "modal"]
    result = {}
    for d in dirs:
        for p in sorted(d.rglob("*.log")) if d.name == "kaggle" else sorted(d.glob("*.log")):
            if not p.is_file():
                continue
            key = str(p.relative_to(ART))
            if key in result:
                continue
            result[key] = scan(p)
            print(key, file=sys.stderr)
    OUT.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
