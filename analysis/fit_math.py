"""Save verifier fits made only from the locked MATH training labels.

By default, refit both verifiers at the saved all-subject CV settings. With
--held-out, fit both on the other six subjects at settings tuned on those
subjects alone (``analysis.train_cv --held-out``). No evaluation label is read.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from analysis import splits, train_cv, verifier
from analysis.common import ANALYSIS, sha256_file

OUT = ANALYSIS / "math-fits"
VERIFIERS = ("control", "residual")


def load_pair(path: Path) -> tuple[dict[str, verifier.FittedVerifier], dict]:
    """Read the folded verifiers and their training provenance without pickle."""

    models = {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        for name in VERIFIERS:
            setting = metadata["settings"][name]
            models[name] = verifier.FittedVerifier(
                setting["k"], setting["c"], float(archive[f"{name}_intercept"].item()),
                archive[f"{name}_control_mean"], archive[f"{name}_control_weights"],
                archive[f"{name}_residual_mean"] if name == "residual" else None,
                archive[f"{name}_residual_weights"] if name == "residual" else None,
            )
    return models, metadata


def save_pair(path: Path, models: dict[str, verifier.FittedVerifier], metadata: dict) -> None:
    arrays = {}
    for name, model in models.items():
        for key in ("intercept", "control_mean", "control_weights", "residual_mean", "residual_weights"):
            value = getattr(model, key)
            if value is not None:
                if not np.isfinite(value).all():
                    raise ValueError(f"{name} {key} contains non-finite values")
                arrays[f"{name}_{key}"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        temporary = Path(work) / path.name
        np.savez(temporary, metadata=np.array(json.dumps(metadata, sort_keys=True)), **arrays)
        load_pair(temporary)
        os.replace(temporary, path)


def fit_configuration(configuration: str, held_out: str | None, out: Path = OUT) -> Path:
    started = time.perf_counter()
    data, folds, provenance = train_cv.load(configuration, held_out=held_out)
    if held_out is not None:
        blocks = train_cv.THINKING_BLOCKS if configuration == "qwen3-1.7b-thinking" else None
        selected_ids = splits.training_problems(configuration, held_out_subject=held_out, blocks=blocks)
        if set(data.problems) != set(selected_ids) or held_out in set(data.strata):
            raise ValueError("held-out rows differ from the approved training split")
    # The settings come from analysis.train_cv, which saves every scored grid
    # point and can split a tuning across sessions.
    cv_path = train_cv.result_path(train_cv.result_key(configuration, held_out), "tuning")
    if not cv_path.exists():
        raise FileNotFoundError(f"{cv_path} is missing; run analysis.train_cv --parts prepare tuning"
                                + (f" --held-out {held_out}" if held_out else "") + " first")
    cv = json.loads(cv_path.read_text())
    if cv["configuration"] != configuration or not train_cv.same_training_pool(cv["data"], provenance):
        raise ValueError("the saved CV settings were selected using a different training pool or folds")
    settings = {name: cv["tuning"][name] for name in VERIFIERS}
    provenance["tuning_report_sha256"] = sha256_file(cv_path)
    models = {name: verifier.fit_final(data, settings[name]["k"], settings[name]["c"]) for name in VERIFIERS}
    path = out / configuration / (f"held-out-{held_out}.npz" if held_out else "all-subjects.npz")
    metadata = {
        "configuration": configuration,
        "held_out_subject": held_out,
        "training_problem_ids": sorted(set(data.problems)),
        "training_solutions": len(data.labels),
        "settings": settings,
        "source_pool": provenance,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    save_pair(path, models, metadata)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", choices=splits.CONFIGURATIONS, default=list(splits.CONFIGURATIONS))
    parser.add_argument("--held-out", help="MATH subject to exclude from both fitting and tuning")
    parser.add_argument("--out", type=Path, default=OUT, help="directory for this training pool's fit artifacts")
    args = parser.parse_args()
    for configuration in args.configs:
        print(f"Fitting {configuration} ({args.held_out or 'all subjects'})", flush=True)
        path = fit_configuration(configuration, args.held_out, args.out)
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
