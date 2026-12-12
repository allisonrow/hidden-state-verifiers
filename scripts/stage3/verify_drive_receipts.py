"""Check every local Drive receipt in artifacts/main against Drive's own listing:
size, MD5, duplicate files, duplicate folders, and local feature archives
without a receipt. Exits 1 on any problem. Never reads the config's contents."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RCLONE = str(ROOT_DIR / ".tools/rclone/rclone-v1.75.2-osx-arm64/rclone")
CONFIG = str(Path.home() / ".config/dls-rclone/rclone.conf")
ROOT = "dlsdrive:DLS-main-study"
MAIN = ROOT_DIR / "artifacts/main"


def lsjson(*args):
    out = subprocess.run([RCLONE, "--config", CONFIG, "lsjson", "--no-mimetype", *args],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out or "[]")


total_files = total_bytes = 0
bad = False
for run in sorted(MAIN.glob("main-*")):
    receipts = [json.loads(p.read_text()) for p in (run / "model-run/transfer-receipts").rglob("*.json")]
    tree = lsjson("--hash", "--files-only", "-R", f"{ROOT}/{run.name}")
    dirs = lsjson("--dirs-only", "-R", f"{ROOT}/{run.name}")
    counts = Counter(item["Path"] for item in tree)
    index = {item["Path"]: item for item in tree}
    prefix = f"{ROOT}/{run.name}/"
    mismatches = []
    for r in receipts:
        path = r["remote"].removeprefix(prefix)
        item = index.get(path)
        if (item is None or int(item["Size"]) != r["size"]
                or (item.get("Hashes") or {}).get("md5", "").lower() != r["md5"]):
            mismatches.append(path)
    dup_files = sorted(p for p, c in counts.items() if c > 1)
    dup_dirs = sorted(p for p, c in Counter(d["Path"] for d in dirs).items() if c > 1)
    local_npz = list((run / "model-run/features").glob("*.npz"))
    receipted_npz = {r["remote"].rsplit("/", 1)[-1] for r in receipts if r["remote"].endswith(".npz")}
    unreceipted = [p.name for p in local_npz if p.name not in receipted_npz]
    size = sum(int(i["Size"]) for i in tree)
    total_files += len(tree)
    total_bytes += size
    ok = not mismatches and not dup_files and not dup_dirs and not unreceipted
    bad |= not ok
    print(f"{run.name}: receipts {len(receipts)}, remote files {len(tree)}, {size / 2**30:.2f} GiB, "
          f"npz receipts {len(receipted_npz)}, mismatches {len(mismatches)}, duplicate files {len(dup_files)}, "
          f"duplicate dirs {len(dup_dirs)}, local archives without receipts {len(unreceipted)} -> "
          f"{'ok' if ok else 'PROBLEM'}")
    for name in (mismatches + dup_files + dup_dirs + unreceipted)[:10]:
        print("   ", name)
print(f"total remote files {total_files}, {total_bytes / 2**30:.2f} GiB")
sys.exit(1 if bad else 0)
