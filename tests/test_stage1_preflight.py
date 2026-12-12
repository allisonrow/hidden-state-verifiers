from pathlib import Path
from types import SimpleNamespace

import pytest

from dls_project.run.preflight import (
    _project_tree_sha256,
    _resolve_model_revision,
    prepare_smoke_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def test_real_smoke_manifest_has_four_problems_and_eight_unique_solutions() -> None:
    manifest = prepare_smoke_manifest(
        ROOT / "configs/pilot/stage1-smoke.yaml",
        ROOT / "artifacts/pilot/frozen/problem-list.jsonl",
        ROOT / "artifacts/pilot/frozen/manifest.json",
    )

    assert manifest["purpose"] == "engineering_smoke_test_not_hypothesis_test"
    assert [problem["domain"] for problem in manifest["problems"]].count("math") == 2
    assert [problem["domain"] for problem in manifest["problems"]].count("zebra") == 2
    assert len(manifest["solutions"]) == 8
    assert len({row["solution_id"] for row in manifest["solutions"]}) == 8
    assert len({row["seed"] for row in manifest["solutions"]}) == 8
    assert manifest["model"]["thinking"] is False
    assert manifest["replay"]["summary_names"] == [
        "reasoning_endpoint",
        "answer_endpoint",
        "reasoning_mean",
        "prompt_to_reasoning_delta",
    ]


def test_4b_smoke_manifest_changes_only_the_model_gate() -> None:
    manifest = prepare_smoke_manifest(
        ROOT / "configs/pilot/stage1-smoke-4b.yaml",
        ROOT / "artifacts/pilot/frozen/problem-list.jsonl",
        ROOT / "artifacts/pilot/frozen/manifest.json",
    )

    assert manifest["run_id"] == "stage1-qwen3-4b-nonthinking-smoke-v1"
    assert manifest["model"]["model_id"] == "Qwen/Qwen3-4B"
    assert manifest["model"]["expected_num_hidden_layers"] == 36
    assert manifest["model"]["expected_hidden_size"] == 2560
    assert manifest["model"]["thinking"] is False
    assert len(manifest["solutions"]) == 8


def test_thinking_smoke_manifest_enables_thinking_sampling() -> None:
    manifest = prepare_smoke_manifest(
        ROOT / "configs/pilot/stage1-smoke-thinking.yaml",
        ROOT / "artifacts/pilot/frozen/problem-list.jsonl",
        ROOT / "artifacts/pilot/frozen/manifest.json",
    )

    assert manifest["run_id"] == "stage1-qwen3-1.7b-thinking-smoke-v1"
    assert manifest["model"]["thinking"] is True
    assert manifest["generation"]["temperature"] == 0.6
    assert manifest["generation"]["top_p"] == 0.95
    assert len(manifest["solutions"]) == 8


def test_4b_thinking_smoke_combines_both_gates() -> None:
    manifest = prepare_smoke_manifest(
        ROOT / "configs/pilot/stage1-smoke-4b-thinking.yaml",
        ROOT / "artifacts/pilot/frozen/problem-list.jsonl",
        ROOT / "artifacts/pilot/frozen/manifest.json",
    )

    assert manifest["run_id"] == "stage1-qwen3-4b-thinking-smoke-v1"
    assert manifest["model"]["model_id"] == "Qwen/Qwen3-4B"
    assert manifest["model"]["thinking"] is True
    assert manifest["model"]["expected_num_hidden_layers"] == 36
    assert manifest["generation"]["temperature"] == 0.6
    assert len(manifest["solutions"]) == 8


def test_model_revision_must_resolve_to_the_pinned_commit(monkeypatch) -> None:
    def fake_resolve(repo_id: str, *, revision: str):
        assert repo_id == "Qwen/Qwen3-1.7B"
        assert revision == REVISION
        return SimpleNamespace(resolved=REVISION)

    monkeypatch.setattr("huggingface_hub.resolve_revision", fake_resolve)

    assert _resolve_model_revision("Qwen/Qwen3-1.7B", REVISION) == REVISION


def test_model_revision_mismatch_fails_preflight(monkeypatch) -> None:
    other_revision = "1" * 40
    monkeypatch.setattr(
        "huggingface_hub.resolve_revision",
        lambda *args, **kwargs: SimpleNamespace(resolved=other_revision),
    )

    with pytest.raises(ValueError, match="resolved the requested model revision"):
        _resolve_model_revision("Qwen/Qwen3-1.7B", REVISION)


def test_model_revision_must_be_a_full_commit_hash() -> None:
    with pytest.raises(ValueError, match="full 40-character commit hash"):
        _resolve_model_revision("Qwen/Qwen3-1.7B", "main")


def test_project_hash_ignores_generated_editable_install_metadata(tmp_path) -> None:
    source = tmp_path / "src" / "example"
    source.mkdir(parents=True)
    (source / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    metadata = tmp_path / "src" / "example.egg-info"
    metadata.mkdir()
    generated = metadata / "PKG-INFO"
    generated.write_text("first environment\n", encoding="utf-8")

    before = _project_tree_sha256(tmp_path)
    generated.write_text("different environment\n", encoding="utf-8")

    assert _project_tree_sha256(tmp_path) == before
