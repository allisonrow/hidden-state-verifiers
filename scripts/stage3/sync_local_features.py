"""Copy main-study files that reached the local machine without a Drive receipt.

A session pauses when Drive copies keep failing. Its finished feature
archives then stay in Kaggle's output and are downloaded here with the rest.
The next session counts those shards as complete and does not regenerate
them, but they are not yet on Drive. This command copies every such file to
the same Drive path the session would have used, verifies size and MD5,
writes the receipt, and, with --delete-verified, removes the local archive.
A streamed run's archive is removed only once its shard has a passing
feature verdict, so an unchecked shard keeps its local copy and is not
counted as complete.

It uses the local rclone config; the config is passed to rclone by path and
never read here.

    .venv/bin/python scripts/stage3/sync_local_features.py --dry-run
    .venv/bin/python scripts/stage3/sync_local_features.py --delete-verified
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dls_project.run.feature_verdicts import shard_released  # noqa: E402
from dls_project.run.transfer import Mirror, Rclone, TransferError, mirror_run  # noqa: E402

RCLONE = PROJECT_ROOT / ".tools/rclone/rclone-v1.75.2-osx-arm64/rclone"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path.home() / ".config/dls-rclone/rclone.conf")
    parser.add_argument("--remote", default="dlsdrive:DLS-main-study")
    parser.add_argument("--runs", type=Path, default=PROJECT_ROOT / "artifacts/main")
    parser.add_argument("--delete-verified", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list what would be copied")
    args = parser.parse_args()

    mirror = Mirror(Rclone(str(RCLONE), str(args.config)), args.runs, args.remote)
    model_runs = sorted(path for path in args.runs.glob("*/model-run") if path.is_dir())
    pending = []
    for model_run in model_runs:
        for path in sorted(model_run.rglob("*")):
            if path.is_file() and "transfer-receipts" not in path.parts and mirror.receipt(path) is None:
                pending.append(path)
    print(f"{len(pending)} files without a Drive receipt")
    if args.dry_run:
        for path in pending[:50]:
            print(f"  {path.relative_to(args.runs)}")
        return
    failed = 0
    for model_run in model_runs:
        try:
            counts = mirror_run(mirror, model_run, delete_features=args.delete_verified, include_metadata=True,
                                workers=4, keep_archive=lambda name, run=model_run: not shard_released(run, name))
            print(f"{model_run.parent.name}: {counts['uploaded']} verified, {counts['deleted']} local archives deleted")
        except TransferError as error:
            failed += 1
            print(f"{model_run.parent.name}: FAILED {error}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
