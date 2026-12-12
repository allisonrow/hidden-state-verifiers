"""Main-study preparation: frozen assignments, configs, transfer, and checks."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

import pytest

from dls_project.run.preflight import frozen_inputs_for, prepare_smoke_manifest
from dls_project.run.transfer import (
    Mirror,
    Rclone,
    file_hashes,
    mirror_run,
    scan_for_secrets,
    secret_strings,
    verified_archive,
)
from dls_project.run.transfer_gate import build_synthetic_run, run_transfer_gate

ROOT = Path(__file__).resolve().parents[1]
MAIN_CONFIGS = sorted((ROOT / "configs/main").glob("*.yaml"))


def _rclone_binary() -> str | None:
    candidates = [os.environ.get("RCLONE_BINARY"), shutil.which("rclone")]
    candidates += [str(path) for path in (ROOT / ".tools/rclone").glob("rclone-*/rclone")]
    for candidate in candidates:
        if candidate and Path(candidate).exists() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _manifest(name: str) -> dict:
    path = ROOT / "configs/main" / f"{name}.yaml"
    problems, frozen, _ = frozen_inputs_for(path)
    return prepare_smoke_manifest(path, problems, frozen)


def test_every_main_config_selects_its_frozen_problems():
    assert len(MAIN_CONFIGS) == 18
    sizes = {path.stem: len(_manifest(path.stem)["problems"]) for path in MAIN_CONFIGS}
    assert sizes["qwen3-4b-nonthinking-math-train"] == 210
    assert sizes["qwen3-4b-nonthinking-math-test"] == 280
    assert sizes["qwen3-4b-nonthinking-logic"] == 240
    assert sizes["qwen3-1.7b-nonthinking-math"] == 420
    assert sizes["qwen3-1.7b-nonthinking-logic"] == 260
    assert sizes["qwen3-4b-thinking-panel"] == 140
    assert all(sizes[f"qwen3-1.7b-thinking-block-{b:02d}"] == 21 for b in range(10))


def test_thinking_blocks_cover_every_subject_and_split():
    rows = {
        json.loads(line)["problem_id"]: json.loads(line)
        for line in (ROOT / "artifacts/main/frozen/assignments.jsonl").read_text().splitlines()
    }
    seen = set()
    for block in range(10):
        ids = [p["problem_id"] for p in _manifest(f"qwen3-1.7b-thinking-block-{block:02d}")["problems"]]
        assert not seen & set(ids)
        seen |= set(ids)
        math = Counter((rows[i]["subject"], rows[i]["official_split"]) for i in ids if rows[i]["domain"] == "math")
        assert len(math) == 14 and set(math.values()) == {1}
        assert sum(rows[i]["domain"] == "zebra" and rows[i]["houses"] == 4 for i in ids) == 7


def test_panel_extension_continues_the_same_seeds():
    main = _manifest("qwen3-4b-nonthinking-math-test")
    extension = _manifest("qwen3-4b-nonthinking-panel-extension")
    assert {s["sample_index"] for s in extension["solutions"]} == set(range(8, 16))
    assert {s["sample_index"] for s in main["solutions"]} == set(range(8))
    panel = {p["problem_id"] for p in extension["problems"] if p["domain"] == "math"}
    assert panel <= {p["problem_id"] for p in main["problems"]}
    assert not {s["seed"] for s in main["solutions"]} & {s["seed"] for s in extension["solutions"]}


def test_main_configs_refuse_the_pilot_problem_list():
    path = ROOT / "configs/main/qwen3-4b-nonthinking-math-train.yaml"
    pilot = ROOT / "artifacts/pilot/frozen"
    with pytest.raises(ValueError):
        prepare_smoke_manifest(path, pilot / "problem-list.jsonl", pilot / "manifest.json")


def _features_dir(tmp_path: Path) -> Path:
    model_run = tmp_path / "outputs" / "run-v1" / "model-run"
    build_synthetic_run(model_run, shards=2, solutions=2, layers=3, hidden=8)
    return model_run


@pytest.mark.skipif(_rclone_binary() is None, reason="rclone is not available")
def test_mirror_verifies_before_deleting_and_keeps_receipts(tmp_path):
    model_run = _features_dir(tmp_path)
    remote = tmp_path / "remote"
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    mirror = Mirror(Rclone(_rclone_binary(), str(conf)), tmp_path / "outputs", f"t:{remote}")
    archive = model_run / "features" / "part-0000.npz"
    sha = file_hashes(archive)[2]
    counts = mirror_run(mirror, model_run, delete_features=True)
    assert counts["deleted"] == 2 and not archive.exists()
    assert verified_archive(model_run, "part-0000", sha)
    assert not verified_archive(model_run, "part-0000", "0" * 64)
    assert file_hashes(remote / "run-v1/model-run/features/part-0000.npz")[2] == sha
    restored = mirror.restore("run-v1/model-run/features/part-0000.npz", tmp_path / "back.npz")
    assert file_hashes(restored)[2] == sha


@pytest.mark.skipif(_rclone_binary() is None, reason="rclone is not available")
def test_transfer_gate_passes_on_a_local_remote(tmp_path):
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    report = run_transfer_gate(
        Rclone(_rclone_binary(), str(conf)), f"t:{tmp_path / 'remote'}", tmp_path / "work",
        ["a-secret-value-for-testing"], large_file_mib=8,
    )
    assert report["passed"], report["checks"]
    assert report["remote_test_folder_removed"]


def test_secret_strings_and_scan(tmp_path):
    conf = tmp_path / "rclone.conf"
    conf.write_text(
        "[dlsdrive]\ntype = drive\nclient_id = abc.apps.googleusercontent.com\n"
        "client_secret = GOCSPX-secretsecret\nscope = drive.file\n"
        'token = {"access_token":"ya29.accessaccessaccess","refresh_token":"1//refreshrefreshrefresh"}\n'
    )
    secrets = secret_strings(conf)
    assert set(secrets) == {"GOCSPX-secretsecret", "ya29.accessaccessaccess", "1//refreshrefreshrefresh"}
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "clean.txt").write_text("nothing here")
    (saved / "leak.log").write_text("oops 1//refreshrefreshrefresh")
    assert scan_for_secrets(saved, secrets) == [saved / "leak.log"]


SIGNALS = ["block_output", "attention_output", "mlp_output"]
SUMMARIES = ["reasoning_endpoint", "answer_endpoint", "reasoning_mean", "prompt_to_reasoning_delta"]


