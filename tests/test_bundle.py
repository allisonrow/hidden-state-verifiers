import zipfile
from pathlib import Path

from dls_project.run.bundle import build_bundle


ROOT = Path(__file__).resolve().parents[1]


def test_bundle_is_reproducible_and_excludes_local_state(tmp_path) -> None:
    output = tmp_path / "dls-project.zip"
    first = build_bundle(ROOT, output)
    second = build_bundle(ROOT, output)

    assert first["archive_sha256"] == second["archive_sha256"]
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
    assert "DLS_Project/pyproject.toml" in names
    assert "DLS_Project/requirements-gpu.txt" in names
    assert "DLS_Project/configs/pilot/stage1-smoke.yaml" in names
    assert "DLS_Project/artifacts/pilot/frozen/manifest.json" in names
    assert "DLS_Project/docs/record-formats.md" in names
    assert "DLS_Project/bundle-manifest.json" in names
    assert not any(".venv" in name for name in names)
    assert not any(".cache" in name for name in names)
    assert not any(".egg-info" in name for name in names)
    assert not any("__pycache__" in name for name in names)
