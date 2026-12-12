import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter

import pytest
import yaml

from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dls_project.run import transfer
from dls_project.run.transfer import Rclone
from modal_runner import runner
from modal_runner.runner import (
    INPUT_FILES, JOBS, ROOT, Launch, ModalMirror, ModalSession, Stalled, claim_runs, collect_all, drive_probe,
    live_claims, load_job, plan_schedule, release_claims, restore_light, run_watched, stage_inputs,
)


# Frozen inputs and configs ---------------------------------------------------

def test_modal_gets_the_same_matharena_plan_without_an_answer_key(tmp_path):
    payload, original = load_job("matharena")
    config, staged = stage_inputs(payload, tmp_path / "job")
    assert staged == original
    assert len(staged["problems"]) == 70
    assert len(staged["solutions"]) == 560 == len({row["seed"] for row in staged["solutions"]})
    assert staged["generation"]["max_new_tokens"] == 16384
    assert set(payload["inputs"]) == set(INPUT_FILES)
    assert not (config.parent / "answer-key.jsonl").exists()

    payload["inputs"]["assignments.jsonl"] += b"\n"
    with pytest.raises(ValueError, match="assignment file hash"):
        stage_inputs(payload, tmp_path / "corrupted")


def test_staged_expansion_matches_core_settings_and_is_disjoint():
    frozen = ROOT / "artifacts/main/frozen"
    seen = {row["problem_id"] for row in read_jsonl(frozen / "problem-list.jsonl")}
    _, matharena = load_job("matharena")
    seen.update(row["problem_id"] for row in matharena["problems"])
    counts = Counter()
    for job, config in JOBS.items():
        if not job.startswith(("math-train-", "math-test-")):
            continue
        _, split, block = job.split("-")
        _, plan = load_job(job)
        assignments = list(read_jsonl(config.parent / "assignments.jsonl"))
        per_subject = Counter(row["subject"] for row in assignments)
        per_subject_count = 23 if job == "math-test-3" else 30
        start = (30 if split == "train" else 40) + 30 * (int(block) - 1)
        assert len(per_subject) == 7 and set(per_subject.values()) == {per_subject_count}
        assert all(row["official_split"] == split and row["level"] == 5 for row in assignments)
        assert [row["order_position"] for row in assignments] == [
            position for position in range(start, start + per_subject_count) for _ in range(7)
        ]
        ids = {row["problem_id"] for row in plan["problems"]}
        assert ids.isdisjoint(seen)
        seen.update(ids)
        counts[split] += len(ids)
        assert len(plan["solutions"]) == 8 * len(ids)
        assert plan["model"] == matharena["model"]
        assert plan["capture"] == matharena["capture"]
        assert plan["generation"] == dict(matharena["generation"], seed_base=plan["generation"]["seed_base"])
    assert counts == {"train": 630, "test": 581}


def test_default_order_names_every_job_once():
    assert sorted(runner.DEFAULT_ORDER) == sorted(JOBS)


def test_budget_sets_both_stop_times():
    schedule = plan_schedule(25.0, 2.76, now=1000.0)
    total = 25.0 / 2.76 * 3600
    assert schedule["hard_stop_at"] == pytest.approx(1000.0 + total)
    assert schedule["stop_at"] == pytest.approx(schedule["hard_stop_at"] - runner.RESERVE_SECONDS)
    with pytest.raises(ValueError, match="too little"):
        plan_schedule(1.0, 2.76)
    with pytest.raises(ValueError, match="24 hours"):
        plan_schedule(100.0, 2.76)


def test_a_silent_gpu_step_is_stopped():
    started = time.monotonic()
    with pytest.raises(Stalled):
        run_watched([sys.executable, "-c", "import time; time.sleep(60)"], lambda: 0, stall_seconds=1, poll=0.2)
    assert time.monotonic() - started < 30


# Drive rehearsals on a local rclone remote --------------------------------------

@pytest.fixture
def mirror(tmp_path):
    candidates = [os.environ.get("RCLONE_BINARY"), shutil.which("rclone")]
    candidates.extend(str(path) for path in (ROOT / ".tools/rclone").glob("rclone-*/rclone"))
    binary = next((path for path in candidates if path and os.access(path, os.X_OK)), None)
    if not binary:
        pytest.skip("rclone is required for the local Drive rehearsal")
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    return ModalMirror(Rclone(binary, str(conf)), tmp_path / "work", f"t:{tmp_path}/remote")


@pytest.fixture
def small_job(tmp_path):
    """The first 12 problems of math-train-1, staged as the worker stages them."""

    payload, plan = load_job("math-train-1")
    config, _ = stage_inputs(payload, tmp_path / "inputs")
    problems = plan["problems"][:12]
    ids = {row["problem_id"] for row in problems}
    plan = dict(plan, problems=problems, solutions=[row for row in plan["solutions"] if row["problem_id"] in ids])
    return config, plan


def solutions_for(plan, index):
    problem_id = plan["problems"][index]["problem_id"]
    return [row for row in plan["solutions"] if row["problem_id"] == problem_id]


def write_raw(session, plan, index):
    rows = [{"solution_id": row["solution_id"], "run_id": plan["run_id"], "problem_id": row["problem_id"]}
            for row in solutions_for(plan, index)]
    write_jsonl_atomic(session.model_run / f"raw/part-{index:04d}.jsonl", rows)


def write_states(session, plan, index, archive_bytes=None):
    name = f"part-{index:04d}"
    archive = session.model_run / f"features/{name}.npz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(archive_bytes or f"archive {plan['run_id']} {name}".encode() * 100)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    rows = solutions_for(plan, index)
    write_jsonl_atomic(session.model_run / f"features/{name}.jsonl",
                       [{"solution_id": row["solution_id"], "shard_sha256": digest} for row in rows])
    write_jsonl_atomic(session.model_run / f"capture/{name}.jsonl", [{"solution_id": row["solution_id"]} for row in rows])


def session_for(mirror, plan, tmp_path, label):
    return ModalSession(mirror.base, mirror, label, [], tmp_path / f"pause-{label}", run_id=plan["run_id"], interval=0.2)


def test_probe_round_trip(tmp_path, mirror):
    drive_probe(mirror, "test", tmp_path)
    assert json.loads((tmp_path / "recovered-probe.json").read_text()) == {"session": "test"}


def test_restore_downloads_no_archives_and_redoes_only_affected_shards(tmp_path, mirror, small_job):
    _, plan = small_job
    prior = session_for(mirror, plan, tmp_path, "prior")
    for index in range(5):
        write_raw(prior, plan, index)
        write_states(prior, plan, index)
    write_raw(prior, plan, 5)  # generated, states not yet read
    write_json_atomic(prior.model_run / "first-chunk-check.json", {"passed": True})
    prior.sweep(include_metadata=True)
    remote_run = tmp_path / "remote" / plan["run_id"] / "model-run"
    assert (remote_run / "features/part-0004.npz").exists()

    def fresh_restore(label):
        shutil.rmtree(mirror.base)
        session = session_for(mirror, plan, tmp_path, label)
        return session, restore_light(session)

    session, report = fresh_restore("resume")
    assert report["raw_shards"] == 6 and report["archive_receipts"] == 5
    assert report["archives_downloaded"] == 0 and not list((session.model_run / "features").glob("*.npz"))
    assert report["needs_states"] == ["part-0005"]
    assert report["first_check_passed"]
    assert runner.session_tools.check_raw_against_plan(session.model_run, plan) == []
    assert session.unverified() == []  # nothing restored needs uploading again

    # A missing archive affects only its own shard.
    (remote_run / "features/part-0002.npz").unlink()
    _, report = fresh_restore("missing")
    assert report["needs_states"] == ["part-0002", "part-0005"]

    # So does an archive whose hash does not match its feature records.
    (remote_run / "features/part-0003.npz").write_bytes(b"different contents")
    session, report = fresh_restore("changed")
    assert report["needs_states"] == ["part-0002", "part-0003", "part-0005"]

    # Reading those states again replaces the archive and its records on
    # Drive together, so the repair holds after another restart.
    for name in report["needs_states"]:
        write_states(session, plan, int(name.split("-")[1]), archive_bytes=f"repaired {name}".encode() * 50)
    session.sweep(include_metadata=True)
    assert session.unverified() == []
    for name in report["needs_states"]:
        stored = hashlib.sha256((remote_run / f"features/{name}.npz").read_bytes()).hexdigest()
        records = list(read_jsonl(remote_run / f"features/{name}.jsonl"))
        assert {row["shard_sha256"] for row in records} == {stored}
    _, report = fresh_restore("repaired")
    assert report["needs_states"] == [] and report["archives_downloaded"] == 0

    # A raw shard that differs from Drive's listing stops the restore.
    listing = mirror.rclone.list_tree
    mirror.rclone.list_tree = lambda remote: [
        dict(item, Size=1) if item["Path"].endswith("raw/part-0001.jsonl") else item for item in listing(remote)
    ]
    shutil.rmtree(mirror.base)
    session = session_for(mirror, plan, tmp_path, "check")
    with pytest.raises(transfer.TransferError, match="differs from Drive"):
        restore_light(session)


class FakeLaunch(Launch):
    """The worker without a GPU: generation and the state pass write small
    files with the same names and fields the real steps write."""

    def __init__(self, schedule, pause_file, label, plan, crash_after=None):
        super().__init__(schedule, pause_file, label)
        self.plan = plan
        self.crash_after = crash_after
        self.calls = []

    def preflight(self, session, config):
        folder = session.session_dir / "preflight"
        folder.mkdir(exist_ok=True)
        return folder

    def generate(self, session, config, preflight, skip, tag):
        names = [f"part-{i:04d}" for i in range(len(self.plan["problems"]))]
        todo = [name for name in names if name not in skip and not session.raw_exists(name)]
        self.calls.append(("generate", tag, todo))
        for count, name in enumerate(todo, 1):
            write_raw(session, self.plan, int(name.split("-")[1]))
            if tag == "rest" and self.crash_after is not None and count >= self.crash_after:
                raise RuntimeError("worker preempted")
        return {"exit_code": 0}

    def read_states(self, session, config, preflight, shards, tag):
        self.calls.append(("states", tag, list(shards)))
        for name in shards:
            write_states(session, self.plan, int(name.split("-")[1]))
        return {"exit_code": 0}

    def check_first_batch(self, session, config, preflight, shards):
        # The real feature check opens each first-batch archive locally.
        self.calls.append(("check", shards))
        missing = [name for name in shards if not (session.model_run / f"features/{name}.npz").exists()]
        if missing:
            return {"passed": False, "reason": f"no local archive for {missing}", "shards": shards}
        return {"passed": True, "worst_mean_logprob_difference": 0.001, "shards": shards}


def schedule_for(launch_id, stop_in=3600.0):
    now = time.time()
    return {"launch_id": launch_id, "launched_at": now, "stop_at": now + stop_in,
            "hard_stop_at": now + stop_in + 1800, "dollars_per_hour": 2.76}


def test_launch_checks_first_then_resumes_after_an_interruption(tmp_path, mirror, small_job, monkeypatch):
    monkeypatch.setattr(runner, "SWEEP_SECONDS", 0.2)
    config, plan = small_job
    staged = [("math-train-1", config, plan)]
    names = [f"part-{i:04d}" for i in range(12)]

    first = FakeLaunch(schedule_for("launch1"), tmp_path / "pause1", "first", plan, crash_after=3)
    with pytest.raises(RuntimeError, match="worker preempted"):
        collect_all(first, staged, mirror, [])
    assert first.calls == [
        ("generate", "first", names[:5]),
        ("states", "first", names[:5]),
        ("check", names[:5]),
        ("generate", "rest", names[5:]),
    ]
    remote_raw = tmp_path / "remote" / plan["run_id"] / "model-run/raw"
    assert sorted(path.stem for path in remote_raw.glob("*.jsonl")) == names[:8]

    # Modal restarts the same launch on a fresh worker: nothing local survives.
    shutil.rmtree(mirror.base)
    second = FakeLaunch(schedule_for("launch1"), tmp_path / "pause2", "second", plan)
    summary = collect_all(second, staged, mirror, [])
    assert second.calls == [
        ("generate", "rest", names[8:]),
        ("states", "rest", names[5:]),
    ]
    report = summary["jobs"]["math-train-1"]
    assert report["status"] == "complete"
    assert report["restored"]["archives_downloaded"] == 0
    assert report["restored"]["archive_receipts"] == 5
    assert summary["uploads"][plan["run_id"]]["verified"]
    remote_run = tmp_path / "remote" / plan["run_id"] / "model-run"
    for folder, suffix in (("raw", "jsonl"), ("capture", "jsonl"), ("features", "jsonl"), ("features", "npz")):
        assert sorted(path.stem for path in (remote_run / folder).glob(f"*.{suffix}")) == names
    index = tmp_path / "remote/_modal-index" / plan["run_id"] / "features"
    assert len(list(index.glob("*.npz.json"))) == 12

    # A third worker finds the job complete and starts no GPU work.
    shutil.rmtree(mirror.base)
    third = FakeLaunch(schedule_for("launch1"), tmp_path / "pause3", "third", plan)
    summary = collect_all(third, staged, mirror, [])
    assert third.calls == []
    assert summary["jobs"]["math-train-1"]["status"] == "complete before this launch"


def test_no_new_work_after_the_stop_time(tmp_path, mirror, small_job, monkeypatch):
    monkeypatch.setattr(runner, "SWEEP_SECONDS", 0.2)
    config, plan = small_job
    late = FakeLaunch(schedule_for("late", stop_in=-1.0), tmp_path / "pause", "late", plan)
    summary = collect_all(late, [("math-train-1", config, plan), ("math-train-2", config, plan)], mirror, [])
    assert late.calls == []
    assert summary["jobs"]["math-train-1"]["status"] == "not started: stop time reached"
    assert "math-train-2" not in summary["jobs"]


def test_claims_block_other_launches_until_released_or_expired(tmp_path, mirror):
    claim_runs(mirror, ["run-a", "run-b"], "first")
    claim_runs(mirror, ["run-a"], "first")  # a restarted worker of the same launch
    with pytest.raises(RuntimeError, match="held by launch first"):
        claim_runs(mirror, ["run-b"], "second")
    release_claims(mirror, ["run-a", "run-b"], "first")
    assert live_claims(mirror, "run-b") == []
    claim_runs(mirror, ["run-b"], "second")

    # A claim nobody refreshes expires.
    stale = mirror.base / "_modal-locks/run-c--dead.json"
    write_json_atomic(stale, {"run_id": "run-c", "launch_id": "dead", "expires_at": time.time() - 1})
    mirror.upload(stale)
    claim_runs(mirror, ["run-c"], "third")


def test_simultaneous_claims_both_stop(tmp_path, mirror, monkeypatch):
    real_write = runner.write_claims

    def racing_write(mirror_, run_ids, launch_id):
        # Another launch writes its claim between this launch's check and write.
        real_write(mirror_, run_ids, "rival")
        real_write(mirror_, run_ids, launch_id)

    monkeypatch.setattr(runner, "write_claims", racing_write)
    with pytest.raises(RuntimeError, match="claimed at the same time by launch rival"):
        claim_runs(mirror, ["run-d"], "mine")
    assert [held["launch_id"] for held in live_claims(mirror, "run-d")] == ["rival"]


def test_the_gpu_watcher_enforces_the_hard_stop(tmp_path):
    ticks = iter(range(10**6))
    started = time.monotonic()
    with pytest.raises(Stalled, match="hard stop"):
        run_watched([sys.executable, "-c", "import time; time.sleep(60)"], lambda: next(ticks),
                    poll=0.2, kill_at=time.time() + 1)
    assert time.monotonic() - started < 30


def test_a_first_batch_interrupted_before_its_check_resumes(tmp_path, mirror, small_job, monkeypatch):
    monkeypatch.setattr(runner, "SWEEP_SECONDS", 0.2)
    config, plan = small_job
    names = [f"part-{i:04d}" for i in range(12)]
    prior = session_for(mirror, plan, tmp_path, "prior")
    for index in range(5):
        write_raw(prior, plan, index)
        write_states(prior, plan, index)
    prior.sweep(include_metadata=True)  # the first batch reached Drive; its check result did not
    shutil.rmtree(mirror.base)

    launch = FakeLaunch(schedule_for("resume"), tmp_path / "pause", "resume", plan)
    summary = collect_all(launch, [("math-train-1", config, plan)], mirror, [])
    assert launch.calls == [("check", names[:5]), ("generate", "rest", names[5:]), ("states", "rest", names[5:])]
    assert summary["jobs"]["math-train-1"]["status"] == "complete"
    assert summary["jobs"]["math-train-1"]["first_batch_check"]["passed"]


def test_unverified_uploads_fail_the_launch_and_are_named(tmp_path, mirror, small_job, monkeypatch):
    monkeypatch.setattr(runner, "SWEEP_SECONDS", 0.2)
    config, plan = small_job
    real_upload = ModalMirror.upload

    def failing_upload(self, path, **kwargs):
        if path.name == "part-0011.npz":
            raise transfer.TransferError("Drive refused the copy")
        return real_upload(self, path, **kwargs)

    monkeypatch.setattr(ModalMirror, "upload", failing_upload)
    mirror.rclone.deadline = time.time() + 15
    launch = FakeLaunch(schedule_for("unverified"), tmp_path / "pause", "unverified", plan)
    with pytest.raises(RuntimeError, match="uploads not verified on Drive for math-train-1") as caught:
        collect_all(launch, [("math-train-1", config, plan)], mirror, [])
    assert "features/part-0011.npz" in str(caught.value)


def test_the_cpu_dry_run_fails_on_any_mismatch(tmp_path, mirror, small_job, monkeypatch):
    from dls_project.run import vllm_run

    config, plan = small_job
    good = {"problems": 12, "solutions": 96, "unique_seeds": 96, "prompt_tokens_max": 500,
            "max_model_len": 500 + 16384}
    monkeypatch.setattr(vllm_run, "vllm_dry_run", lambda *args: dict(good))
    report = runner.dry_run([("math-train-1", config, plan)], mirror, [], tmp_path, "dry")
    assert report["passed"] and report["jobs"]["math-train-1"]["archives_downloaded"] == 0

    monkeypatch.setattr(vllm_run, "vllm_dry_run", lambda *args: dict(good, unique_seeds=95))
    with pytest.raises(RuntimeError, match="seeds or solution count"):
        runner.dry_run([("math-train-1", config, plan)], mirror, [], tmp_path, "dry")

    session = session_for(mirror, plan, tmp_path, "other-run")
    write_jsonl_atomic(session.model_run / "raw/part-0000.jsonl", [{"solution_id": "wrong", "run_id": "x"}])
    session.sweep(generation_only=True)
    shutil.rmtree(mirror.base)
    monkeypatch.setattr(vllm_run, "vllm_dry_run", lambda *args: dict(good))
    with pytest.raises(RuntimeError, match="planned solutions"):
        runner.dry_run([("math-train-1", config, plan)], mirror, [], tmp_path, "dry")


def test_modal_mirror_rehashes_an_archive_only_when_it_changes(tmp_path, mirror, monkeypatch):
    hashed = []
    real_hash = transfer.file_hashes

    def tracked_hash(path):
        hashed.append(path)
        return real_hash(path)

    monkeypatch.setattr(transfer, "file_hashes", tracked_hash)
    archive = mirror.base / "test-run/model-run/features/part-0000.npz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"archive contents")
    before = mirror.upload(archive)
    assert mirror.upload(archive) == before
    assert hashed == [archive]

    replacement = tmp_path / "replacement.npz"
    replacement.write_bytes(b"changed archive contents")
    replacement.replace(archive)
    after = mirror.upload(archive)
    assert after["sha256"] != before["sha256"]
    assert mirror.upload(archive) == after
    assert hashed == [archive, archive]
    assert (tmp_path / "remote/test-run/model-run/features/part-0000.npz").read_bytes() == archive.read_bytes()


def test_a_credential_in_a_saved_file_stops_the_launch(tmp_path, mirror, small_job, monkeypatch):
    monkeypatch.setattr(runner, "SWEEP_SECONDS", 0.2)
    config, plan = small_job
    secret = "not-a-real-token-but-long-enough"

    class LeakyLaunch(FakeLaunch):
        def generate(self, session, config, preflight, skip, tag):
            result = super().generate(session, config, preflight, skip, tag)
            (session.model_run / "raw/part-0001.jsonl").write_text(json.dumps({"note": secret}) + "\n")
            return result

    leaky = LeakyLaunch(schedule_for("leaky"), tmp_path / "pause", "leaky", plan)
    with pytest.raises(RuntimeError, match="credential"):
        collect_all(leaky, [("math-train-1", config, plan)], mirror, [secret])
    assert (tmp_path / "pause").exists()
    remote = tmp_path / "remote"
    assert not any(secret in path.read_text() for path in remote.rglob("*") if path.is_file() and path.suffix != ".npz")
    assert ("check", [f"part-{i:04d}" for i in range(5)]) not in leaky.calls


# Qwen3-1.7B panel extension, candidates 9-64 ---------------------------------------

def test_small_panel_job_plans_candidates_9_to_64_on_the_panel(tmp_path):
    from dls_project.run.preflight import frozen_inputs_for as inputs, prepare_smoke_manifest as prepare

    payload, plan = load_job("small-panel")
    config, staged = stage_inputs(payload, tmp_path / "job")
    assert staged == plan
    rows = list(read_jsonl(ROOT / "artifacts/main/frozen/assignments.jsonl"))
    panel = {row["problem_id"] for row in rows if row["shared_panel"]}
    assert {row["problem_id"] for row in plan["problems"]} == panel and len(panel) == 140
    assert {row["sample_index"] for row in plan["solutions"]} == set(range(8, 64))
    assert len(plan["solutions"]) == 140 * 56
    assert plan["generation"]["max_new_tokens"] == 8192
    assert not (config.parent / "answer-key.jsonl").exists()

    # Every other setting matches the frozen Kaggle 9-16 config; only the
    # run ID, note, candidate count, and vLLM's memory share differ.
    frozen = yaml.safe_load((ROOT / "configs/main/qwen3-1.7b-nonthinking-panel-extension.yaml").read_text())
    ours = yaml.safe_load(JOBS["small-panel"].read_text())
    assert ours["generation"] == dict(frozen["generation"], samples_per_problem=56)
    assert ours["capture"] == dict(frozen["capture"], vllm=dict(frozen["capture"]["vllm"], gpu_memory_utilization=0.8))
    untouched = {key: value for key, value in frozen.items() if key not in {"run_id", "note", "generation", "capture"}}
    assert {key: ours[key] for key in untouched} == untouched and set(ours) == set(frozen)

    # No seed or solution ID repeats one from the candidates 1-8 already collected.
    seeds = [row["seed"] for row in plan["solutions"]]
    ids = [row["solution_id"] for row in plan["solutions"]]
    for name in ("qwen3-1.7b-nonthinking-math", "qwen3-1.7b-nonthinking-logic"):
        path = ROOT / "configs/main" / f"{name}.yaml"
        problems, manifest, _ = inputs(path)
        earlier = prepare(path, problems, manifest)["solutions"]
        seeds += [row["seed"] for row in earlier]
        ids += [row["solution_id"] for row in earlier]
    assert len(set(seeds)) == len(seeds) and len(set(ids)) == len(ids)


class OverlapFakeLaunch(FakeLaunch):
    """Generation writes one shard at a time in its own thread and honours the
    pause file, as the real engine does; each state pass records whether
    generation was still running."""

    def __init__(self, *args, verdict=True, fail_after=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.verdict = verdict
        self.fail_after = fail_after
        self.generating = False

    def generate(self, session, config, preflight, skip, tag):
        names = [f"part-{i:04d}" for i in range(len(self.plan["problems"]))]
        todo = [name for name in names if name not in skip and not session.raw_exists(name)]
        self.calls.append(("generate", tag, todo))
        self.generating = True
        try:
            for count, name in enumerate(todo, 1):
                if self.pause_file.exists():
                    break
                time.sleep(0.3)
                write_raw(session, self.plan, int(name.split("-")[1]))
                if self.fail_after is not None and count >= self.fail_after:
                    return {"exit_code": 1}
            return {"exit_code": 0}
        finally:
            self.generating = False

    def read_states(self, session, config, preflight, shards, tag):
        self.calls.append(("states", tag, list(shards), self.generating))
        for name in shards:
            write_states(session, self.plan, int(name.split("-")[1]))
        return {"exit_code": 0}

    def check_first_batch(self, session, config, preflight, shards):
        verdict = super().check_first_batch(session, config, preflight, shards)
        return verdict if self.verdict else {"passed": False, "reason": "rehearsed failure", "shards": shards}


@pytest.fixture
def overlap(monkeypatch):
    monkeypatch.setattr(runner, "SWEEP_SECONDS", 0.2)
    monkeypatch.setattr(runner, "OVERLAP_POLL_SECONDS", 0.05)
    monkeypatch.setattr(runner, "OVERLAP_MIN_SHARDS", 2)
    monkeypatch.setattr(runner, "OVERLAPPED_JOBS", frozenset({"math-train-1"}))


def test_overlapped_job_reads_states_during_generation_after_the_first_check(tmp_path, mirror, small_job, overlap):
    config, plan = small_job
    names = [f"part-{i:04d}" for i in range(12)]
    launch = OverlapFakeLaunch(schedule_for("overlap"), tmp_path / "pause", "overlap", plan)
    summary = collect_all(launch, [("math-train-1", config, plan)], mirror, [])
    report = summary["jobs"]["math-train-1"]
    assert report["status"] == "complete" and report["overlapped"]
    assert summary["uploads"][plan["run_id"]]["verified"]

    # One generation process for the whole job.
    assert [call for call in launch.calls if call[0] == "generate"] == [("generate", "all", names)]
    states = [call for call in launch.calls if call[0] == "states"]
    check = launch.calls.index(("check", names[:5]))
    # The first batch is read and checked before any other shard's states.
    assert states[0][1].startswith("first") and states[0][2] == names[:5]
    assert all(launch.calls.index(call) > check for call in states[1:])
    # Later states were read while generation was still running.
    assert any(call[3] for call in states[1:])
    read = [name for call in states for name in call[2]]
    assert sorted(read) == names and len(read) == len(set(read))
    remote_run = tmp_path / "remote" / plan["run_id"] / "model-run"
    for folder, suffix in (("raw", "jsonl"), ("capture", "jsonl"), ("features", "jsonl"), ("features", "npz")):
        assert sorted(path.stem for path in (remote_run / folder).glob(f"*.{suffix}")) == names


def test_a_failed_first_check_stops_overlapped_generation(tmp_path, mirror, small_job, overlap):
    config, plan = small_job
    launch = OverlapFakeLaunch(schedule_for("bad-check"), tmp_path / "pause", "bad-check", plan, verdict=False)
    with pytest.raises(RuntimeError, match="first-batch check failed"):
        collect_all(launch, [("math-train-1", config, plan)], mirror, [])
    assert (tmp_path / "pause").exists()
    session = session_for(mirror, plan, tmp_path, "inspect")
    assert not session.first_check_passed()
    # Generation stopped early, and no state beyond the first batch was read.
    assert len(list(session.model_run.glob("raw/*.jsonl"))) < 12
    assert all(call[2] == [f"part-{i:04d}" for i in range(5)] for call in launch.calls if call[0] == "states")


def test_overlapped_job_resumes_without_regenerating(tmp_path, mirror, small_job, overlap):
    config, plan = small_job
    names = [f"part-{i:04d}" for i in range(12)]
    first = OverlapFakeLaunch(schedule_for("resume-1"), tmp_path / "pause1", "first", plan, fail_after=8)
    with pytest.raises(RuntimeError, match="generation failed"):
        collect_all(first, [("math-train-1", config, plan)], mirror, [])
    # Every shard generated before the failure has its states, on Drive.
    remote_run = tmp_path / "remote" / plan["run_id"] / "model-run"
    assert sorted(path.stem for path in (remote_run / "capture").glob("*.jsonl")) == names[:8]

    shutil.rmtree(mirror.base)
    second = OverlapFakeLaunch(schedule_for("resume-1"), tmp_path / "pause2", "second", plan)
    summary = collect_all(second, [("math-train-1", config, plan)], mirror, [])
    assert summary["jobs"]["math-train-1"]["status"] == "complete"
    assert [call for call in second.calls if call[0] == "generate"] == [("generate", "all", names[8:])]
    assert sorted(name for call in second.calls if call[0] == "states" for name in call[2]) == names[8:]
    assert not any(call[0] == "check" for call in second.calls)


def test_the_first_batch_check_counts_solutions_from_the_raw_shards(tmp_path, monkeypatch):
    """The count must not assume eight solutions per shard; the 9-64 job has 56.
    The feature check it then runs (stage3-check-features) compares raw,
    capture, and feature IDs itself and is stood in for here."""

    from dls_project.run.transfer_gate import SIGNALS, SUMMARIES, build_synthetic_run

    def feature_check(command, **kwargs):
        output = command[command.index("--output") + 1]
        write_json_atomic(output, {"passed": True, "reason": None})

    monkeypatch.setattr(runner.session_tools.subprocess, "run", feature_check)

    session = runner.session_tools.Session(tmp_path / "work", None, "check", [], tmp_path / "pause",
                                           run_id="gate-synthetic-v1")
    build_synthetic_run(session.model_run, shards=2, solutions=11, layers=3, hidden=8)
    for name in ("part-0000", "part-0001"):
        path = session.model_run / f"capture/{name}.jsonl"
        rows = [dict(row, state_logprob_comparison={"mean_absolute_error": 0.002},
                     state_pass_peak_gpu_memory_bytes=2**30) for row in read_jsonl(path)]
        write_jsonl_atomic(path, rows)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"expected_num_hidden_layers": 3, "expected_hidden_size": 8},
        "capture": {"signal_names": list(SIGNALS), "summary_names": list(SUMMARIES)},
    }))
    check = runner.session_tools.real_steps(session, config, tmp_path)["check_first_batch"]
    verdict = check(["part-0000", "part-0001"])
    assert verdict["passed"], verdict
    assert verdict["solutions"] == 22

    path = session.model_run / "capture/part-0001.jsonl"
    write_jsonl_atomic(path, list(read_jsonl(path))[:-1])
    verdict = check(["part-0000", "part-0001"])
    assert not verdict["passed"] and "expected 22" in verdict["reason"]


# Qwen3-1.7B on the Qwen3-4B MATH problems, and Qwen3-4B logic --------------------------

def _plan_for(path):
    from dls_project.run.preflight import frozen_inputs_for as inputs, prepare_smoke_manifest as prepare

    problems, manifest, _ = inputs(path)
    return prepare(path, problems, manifest)


def test_scale_and_logic_jobs_match_the_4b_problems_and_reuse_no_seed(tmp_path):
    frozen = list(read_jsonl(ROOT / "artifacts/main/frozen/assignments.jsonl"))
    plans = {job: load_job(job)[1] for job in ("small-math-train", "small-math-test", "large-logic")}
    for job, plan in plans.items():
        payload, _ = load_job(job)
        config, staged = stage_inputs(payload, tmp_path / job)
        assert staged == plan and not (config.parent / "answer-key.jsonl").exists()
        assert plan["generation"]["max_new_tokens"] == 8192
        assert {row["sample_index"] for row in plan["solutions"]} == set(range(8))
        assert len(plan["solutions"]) == 8 * len(plan["problems"])

    # Qwen3-1.7B has every Qwen3-4B MATH problem, and only those.
    def ids(rows, tag):
        return {row["problem_id"] for row in rows if tag in row["sets"]}

    expansion = {split: set() for split in ("train", "test")}
    for job in JOBS:
        if job.startswith(("math-train-", "math-test-")):
            expansion[job.split("-")[1]] |= {row["problem_id"] for row in load_job(job)[1]["problems"]}
    for split in ("train", "test"):
        small = ids(frozen, f"qwen3-1.7b-nonthinking:math-{split}")
        large = ids(frozen, f"qwen3-4b-nonthinking:math-{split}") | expansion[split]
        new = {row["problem_id"] for row in plans[f"small-math-{split}"]["problems"]}
        assert not new & small and new | small == large
    assert len(plans["small-math-train"]["problems"]) == 630 and len(plans["small-math-test"]["problems"]) == 651

    # The logic puzzles are new three- and four-house puzzles, 100 of each.
    logic = list(read_jsonl(JOBS["large-logic"].parent / "assignments.jsonl"))
    assert Counter(row["houses"] for row in logic) == {3: 100, 4: 100}
    assert {row["order_position"] for row in logic} == set(range(70, 170))
    pilot = {row["problem_id"] for row in read_jsonl(ROOT / "artifacts/pilot/frozen/problem-list.jsonl")}
    assert not {row["problem_id"] for row in logic} & ({row["problem_id"] for row in frozen} | pilot)

    # Settings match each configuration's original runs, apart from the
    # memory share the overlapped 1.7B jobs need.
    for job, base in (("small-math-train", "qwen3-1.7b-nonthinking-math"),
                      ("small-math-test", "qwen3-1.7b-nonthinking-math"),
                      ("large-logic", "qwen3-4b-nonthinking-logic")):
        ours = yaml.safe_load(JOBS[job].read_text())
        original = yaml.safe_load((ROOT / "configs/main" / f"{base}.yaml").read_text())
        share = 0.8 if job in runner.OVERLAPPED_JOBS else original["capture"]["vllm"]["gpu_memory_utilization"]
        assert ours["capture"] == dict(original["capture"], vllm=dict(original["capture"]["vllm"],
                                                                      gpu_memory_utilization=share))
        assert ours["model"] == original["model"] and ours["generation"] == original["generation"]
    assert "large-logic" not in runner.OVERLAPPED_JOBS

    # No seed or solution ID repeats within a configuration across all its runs.
    by_model = {"Qwen/Qwen3-1.7B": [], "Qwen/Qwen3-4B": []}
    # The Kaggle 9-16 panel config covers the same sample indices as the Modal
    # 9-64 run; it must never run, so it is left out.
    superseded = ROOT / "configs/main/qwen3-1.7b-nonthinking-panel-extension.yaml"
    for path in sorted((ROOT / "configs/main").glob("qwen3-*-nonthinking-*.yaml")):
        if path == superseded:
            continue
        plan = _plan_for(path)
        by_model[plan["model"]["model_id"]].append(plan)
    for job in JOBS:
        by_model[load_job(job)[1]["model"]["model_id"]].append(load_job(job)[1])
    for model, model_plans in by_model.items():
        seeds = [row["seed"] for plan in model_plans for row in plan["solutions"]]
        solution_ids = [row["solution_id"] for plan in model_plans for row in plan["solutions"]]
        assert len(set(solution_ids)) == len(solution_ids), model
        assert len(set(seeds)) == len(seeds), model


class SlowZeroLaunch(OverlapFakeLaunch):
    """Problem 0 finishes last, as it can in a real run."""

    def generate(self, session, config, preflight, skip, tag):
        names = [f"part-{i:04d}" for i in range(len(self.plan["problems"]))]
        todo = [name for name in names if name not in skip and not session.raw_exists(name)]
        todo = todo[1:] + todo[:1] if todo and todo[0] == "part-0000" else todo
        self.calls.append(("generate", tag, todo))
        self.generating = True
        try:
            for name in todo:
                if self.pause_file.exists():
                    break
                time.sleep(0.3)
                write_raw(session, self.plan, int(name.split("-")[1]))
            return {"exit_code": 0}
        finally:
            self.generating = False


def test_the_first_check_uses_the_first_problems_to_finish(tmp_path, mirror, small_job, overlap):
    config, plan = small_job
    names = [f"part-{i:04d}" for i in range(12)]
    launch = SlowZeroLaunch(schedule_for("slow-zero"), tmp_path / "pause", "slow-zero", plan)
    summary = collect_all(launch, [("math-train-1", config, plan)], mirror, [])
    assert summary["jobs"]["math-train-1"]["status"] == "complete"
    checks = [call for call in launch.calls if call[0] == "check"]
    assert checks == [("check", names[1:6])]
    states = [call for call in launch.calls if call[0] == "states"]
    # Later states are read while generation still runs, although problem 0
    # is the last to finish.
    assert any(call[3] for call in states[1:])
    assert sorted(name for call in states for name in call[2]) == names


def test_leaving_a_mirror_block_does_not_wait_for_a_sweep_in_progress(tmp_path, mirror, small_job, monkeypatch):
    _, plan = small_job
    session = session_for(mirror, plan, tmp_path, "no-wait")
    write_raw(session, plan, 0)
    real_mirror_run = runner.mirror_run
    started = []

    def slow_mirror_run(*args, **kwargs):
        # Runs inside the sweep's lock, as a long archive upload does.
        if not started:
            started.append(time.monotonic())
            time.sleep(3)
        return real_mirror_run(*args, **kwargs)

    monkeypatch.setattr(runner, "mirror_run", slow_mirror_run)
    with session.background_mirror(generation_only=True):
        while not started:
            time.sleep(0.05)
    assert time.monotonic() - started[0] < 1.5  # the sweep in progress needs 3 s
    # The next sweep waits for it through the lock, then finds nothing left.
    session.sweep(include_metadata=True)
    assert time.monotonic() - started[0] >= 3
    assert session.unverified() == []
