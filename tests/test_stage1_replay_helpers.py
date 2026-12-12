from pathlib import Path

import numpy as np

from dls_project.run.replay import (
    _block_reference,
    _logprob_comparison,
    _write_npz_atomic,
)


def test_npz_shard_is_written_atomically_and_readable(tmp_path: Path) -> None:
    path = tmp_path / "features" / "part-0000.npz"
    expected = np.arange(24, dtype=np.float32).reshape(2, 3, 4)

    _write_npz_atomic(path, {"solution_0000": expected})

    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["solution_0000"], expected)
    assert not list(path.parent.glob("*.tmp"))


def test_logprob_comparison_reports_exact_measured_error() -> None:
    comparison = _logprob_comparison([-1.0, -2.0], [-1.0, -2.25])

    assert comparison == {
        "token_count": 2,
        "max_absolute_error": 0.25,
        "mean_absolute_error": 0.125,
    }


def test_last_block_uses_final_norm_input_as_its_reference() -> None:
    hidden_states = ["embedding", "block-0", "normalized-final"]

    assert _block_reference(0, 2, hidden_states, "block-1") == (
        "block-0",
        "hidden_states[1]",
    )
    assert _block_reference(1, 2, hidden_states, "block-1") == (
        "block-1",
        "final_norm_input",
    )
