"""Download every package a Stage 2 session installs, once, as wheels.

The local driver pushes this file as a private notebook on a free CPU
session. Its output folder, ``wheels-vllm-<version>``, is attached to later
sessions, which then install from it instead of the network. That saves
installation time in every session and keeps exactly the same package
versions across sessions.
"""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

BUNDLE_SHA256 = "__BUNDLE_SHA256__"
VLLM_VERSION = "__VLLM_VERSION__"


def main():
    bundle = next(
        path for path in sorted(Path("/kaggle/input").rglob("dls-project-*.bundle"))
        if hashlib.sha256(path.read_bytes()).hexdigest() == BUNDLE_SHA256
    )
    extract = Path("/kaggle/temp/dls-project")
    extract.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        archive.extractall(extract)
    project = extract / "DLS_Project"
    target = Path("/kaggle/working") / f"wheels-vllm-{VLLM_VERSION}"
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "download", "-q", "--dest", str(target),
            f"vllm=={VLLM_VERSION}",
            "-r", str(project / "requirements-gpu.txt"),
            # The project's own dependencies; the project itself installs from the bundle.
            str(project),
        ],
        check=True,
    )
    # Drop the project's own archive so sessions always install the bundle's copy.
    for path in target.glob("dls_project-*"):
        path.unlink()
    files = sorted(target.iterdir())
    size = sum(path.stat().st_size for path in files)
    print(f"WHEELS_READY: {len(files)} files, {size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
