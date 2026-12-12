"""Build a small, deterministic project snapshot for upload to a GPU session."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from dls_project.io import write_json_atomic


SINGLE_FILES = (
    "pyproject.toml",
    "requirements-gpu.txt",
    "README.md",
    "docs/record-formats.md",
)
DIRECTORIES = (
    "src",
    "configs",
    "artifacts/pilot/frozen",
    "artifacts/main/frozen",
    # Included so a CPU dry run can test the code on the remote package versions.
    "tests",
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _included_files(project_root: Path) -> list[Path]:
    paths = [project_root / relative for relative in SINGLE_FILES]
    for relative in DIRECTORIES:
        root = project_root / relative
        paths.extend(
            path
            for path in root.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and not any(part.endswith(".egg-info") for part in path.parts)
            and path.suffix != ".pyc"
        )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"bundle input is missing: {missing}")
    return sorted(set(paths), key=lambda path: path.relative_to(project_root).as_posix())


def _zip_info(archive_path: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(archive_path, date_time=(2026, 11, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    return info


def build_bundle(project_root: Path, output_path: Path) -> dict[str, Any]:
    """Create one reproducible ZIP without caches, environments, or results."""

    project_root = project_root.resolve()
    included = _included_files(project_root)
    file_hashes = {
        path.relative_to(project_root).as_posix(): _sha256_file(path)
        for path in included
    }
    embedded_manifest = {
        "schema_version": 1,
        "purpose": "gpu_session_upload",
        "root_directory": "DLS_Project",
        "files": file_hashes,
    }
    manifest_bytes = (
        json.dumps(embedded_manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        with zipfile.ZipFile(temporary_path, mode="w") as archive:
            for path in included:
                relative = path.relative_to(project_root).as_posix()
                archive.writestr(
                    _zip_info(f"DLS_Project/{relative}"), path.read_bytes()
                )
            archive.writestr(
                _zip_info("DLS_Project/bundle-manifest.json"), manifest_bytes
            )
        os.replace(temporary_path, output_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    report = {
        **embedded_manifest,
        "archive": output_path.name,
        "archive_sha256": _sha256_file(output_path),
        "file_count": len(included),
        "embedded_manifest_sha256": _sha256_bytes(manifest_bytes),
    }
    write_json_atomic(output_path.with_suffix(".manifest.json"), report)
    return report
