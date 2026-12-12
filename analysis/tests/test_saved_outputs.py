"""The shipped tables can be rebuilt exactly from the shipped summary.json."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis import main_eval  # noqa: E402

EVALUATION = ROOT / "artifacts/analysis/evaluation"


def test_tables_rebuild_byte_for_byte_from_the_saved_summary(tmp_path):
    summary = main_eval.load_summary(EVALUATION / "summary.json")
    tables = main_eval.tables(summary["arms"])
    for name, rows in tables.items():
        assert (EVALUATION / "tables" / f"{name}.tex").read_text() == main_eval._latex(rows), name
    markdown = [f"# Main evaluation tables\n\n{summary['note']}\n"]
    markdown += [f"## {name}\n\n{main_eval._markdown(rows)}" for name, rows in tables.items()]
    assert (EVALUATION / "tables" / "tables.md").read_text() == "\n".join(markdown)
