"""The Kaggle session template and driver helpers, checked locally so that a
rendering or job-parsing mistake never reaches a GPU session."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
# The session template and driver run only on the local machine and are not
# in the Kaggle bundle, so these tests skip there.
local_only = pytest.mark.skipif(
    not (ROOT / "kaggle/stage2_kernel_template.py").exists()
    or not (ROOT / "scripts/kaggle_driver.py").exists(),
    reason="local orchestration files are not in the bundle",
)
JOBS = [
    {"config": "configs/pilot/stage2-screen-4b.yaml", "run_id": "stage2-qwen3-4b-nonthinking-screen-v1",
     "tensor_parallel": 1, "skip_shards": ["part-0003"], "problems": 20, "solutions": 80},
    {"config": "configs/pilot/stage2-screen-1.7b-thinking.yaml", "run_id": "stage2-qwen3-1.7b-thinking-screen-v1",
     "tensor_parallel": 1, "skip_shards": [], "problems": 25, "solutions": 100},
]


def _render(dry_run: bool) -> str:
    text = (ROOT / "kaggle/stage2_kernel_template.py").read_text()
    for key, value in {
        "__JOBS__": json.dumps(JOBS),  # the driver fills it the same way
        "__BUNDLE_SHA256__": "a" * 64,
        "__CARRYOVER_SHA256__": "",
        "__VLLM_VERSION__": "0.29.0",
        "__SESSION_BUDGET_SECONDS__": "39600",
        "__DRY_RUN__": str(dry_run),
    }.items():
        text = text.replace(key, value)
    return text


@local_only
@pytest.mark.parametrize("dry_run", [False, True])
def test_template_renders_to_valid_python_with_no_placeholders(dry_run) -> None:
    text = _render(dry_run)
    ast.parse(text)
    namespace: dict = {}
    exec(compile(text.split('\nif __name__ == "__main__":')[0], "session", "exec"), namespace)
    assert namespace["JOBS"] == JOBS
    assert namespace["DRY_RUN"] is dry_run
    for name in ["BUNDLE_SHA256", "VLLM_VERSION"]:
        assert "__" not in namespace[name]


@local_only
def test_wheel_template_renders_to_valid_python() -> None:
    text = (ROOT / "kaggle/wheels_kernel_template.py").read_text()
    text = text.replace("__BUNDLE_SHA256__", "a" * 64).replace("__VLLM_VERSION__", "0.29.0")
    ast.parse(text)
    assert "__" not in text.replace("__name__", "").replace("__main__", "")


@local_only
def test_first_chunk_check_requires_every_solution_with_a_valid_comparison() -> None:
    namespace: dict = {}
    exec(compile(_render(False).split('\nif __name__ == "__main__":')[0], "session", "exec"), namespace)
    check = namespace["first_chunk_problem"]

    def record(name, error):
        comparison = None if error is None else {"mean_absolute_error": error, "token_count": 10}
        return {"solution_id": name, "state_logprob_comparison": comparison}

    good = [record(f"s{i}", 0.02) for i in range(8)]
    assert check(good, 8) is None
    assert "expected 8" in check(good[:7], 8)
    assert "no log-probability comparison" in check(good[:7] + [record("s7", None)], 8)
    assert "not a finite number" in check(good[:7] + [record("s7", float("nan"))], 8)
    assert "exceeds" in check(good[:7] + [record("s7", 1.5)], 8)


def _driver():
    spec = importlib.util.spec_from_file_location("kaggle_driver", ROOT / "scripts/kaggle_driver.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@local_only
def test_driver_parses_jobs_and_checks_run_ids() -> None:
    driver = _driver()
    job = driver._parse_job("configs/pilot/stage2-screen-4b.yaml:stage2-qwen3-4b-nonthinking-screen-v1")
    assert job["tensor_parallel"] == 1 and job["problems"] == 20 and job["solutions"] == 80
    with pytest.raises(ValueError, match="run_id"):
        driver._parse_job("configs/pilot/stage2-screen-4b.yaml:wrong")
    with pytest.raises(ValueError, match="CONFIG:RUN_ID"):
        driver._parse_job("configs/pilot/stage2-screen-4b.yaml:stage2-qwen3-4b-nonthinking-screen-v1:2")

def _manifest_from(config: dict, tmp_path: Path) -> dict:
    import yaml

    from dls_project.run.preflight import prepare_smoke_manifest

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    frozen = ROOT / "artifacts/pilot/frozen"
    return prepare_smoke_manifest(path, frozen / "problem-list.jsonl", frozen / "manifest.json")


def test_screen_and_expansion_groups_are_disjoint_and_in_frozen_order(tmp_path) -> None:
    import yaml

    config = yaml.safe_load((ROOT / "configs/pilot/stage2-screen-1.7b-thinking.yaml").read_text())
    screen = _manifest_from(config, tmp_path)
    for group in config["problem_groups"]:
        group["skip"] = 5 if group["domain"] == "math" else 1
    expansion = _manifest_from(config, tmp_path)

    frozen = [json.loads(line)["problem_id"] for line in (ROOT / "artifacts/pilot/frozen/problem-list.jsonl").read_text().splitlines() if line]
    for manifest in (screen, expansion):
        ids = [row["problem_id"] for row in manifest["problems"]]
        assert ids == sorted(ids, key=frozen.index)
        assert len(ids) == 25
    assert not {row["problem_id"] for row in screen["problems"]} & {row["problem_id"] for row in expansion["problems"]}
    zebra = [row for row in screen["problems"] if row["domain"] == "zebra"]
    assert sorted(row["group"] for row in zebra) == sorted(f"{h}*{a}" for h in (2, 3, 4) for a in range(2, 7))


def test_later_samples_reuse_the_seeds_of_a_larger_run(tmp_path) -> None:
    import yaml

    config = yaml.safe_load((ROOT / "configs/pilot/stage2-screen-4b.yaml").read_text())
    config["generation"]["samples_per_problem"] = 8
    eight = _manifest_from(config, tmp_path)
    config["generation"]["samples_per_problem"] = 4
    config["generation"]["sample_index_start"] = 4
    later = _manifest_from(config, tmp_path)
    seeds = {(row["problem_id"], row["sample_index"]): row["seed"] for row in eight["solutions"]}
    assert {row["sample_index"] for row in later["solutions"]} == {4, 5, 6, 7}
    assert all(seeds[(row["problem_id"], row["sample_index"])] == row["seed"] for row in later["solutions"])


def test_a_group_with_too_few_problems_is_an_error(tmp_path) -> None:
    import yaml

    config = yaml.safe_load((ROOT / "configs/pilot/stage2-screen-4b.yaml").read_text())
    config["problem_groups"][0]["skip"] = 8
    with pytest.raises(ValueError, match="too few"):
        _manifest_from(config, tmp_path)


@local_only
@pytest.mark.parametrize("dry_run", [False, True])
def test_driver_renders_a_session_that_python_can_execute(tmp_path, monkeypatch, dry_run) -> None:
    """Render a session exactly as the driver does, booleans included, and
    execute everything above main(). JSON false pasted in as Python source
    fails here instead of on a GPU."""

    import argparse

    driver = _driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    (tmp_path / "kaggle").mkdir()
    for name in ["stage2_kernel_template.py", "wheels_kernel_template.py"]:
        (tmp_path / "kaggle" / name).write_text((ROOT / "kaggle" / name).read_text())
    monkeypatch.setattr(driver, "TEMPLATE", tmp_path / "kaggle/stage2_kernel_template.py")
    jobs = [
        {**job, "first_chunk_passed": flag, "skip_shards": ["part-0001"] if flag else []}
        for job, flag in zip(JOBS, [False, True])
    ]
    args = argparse.Namespace(
        name="test", dry_run=dry_run, vllm_version="0.29.0", session_seconds=39600
    )
    folder, kernel = driver._kernel_folder(args, "user", "a" * 64, jobs, "user/wheels", "b" * 64)
    text = (folder / "session.py").read_text()
    namespace: dict = {}
    exec(compile(text.split('\nif __name__ == "__main__":')[0], "session", "exec"), namespace)
    assert namespace["JOBS"] == jobs
    assert namespace["DRY_RUN"] is dry_run
    assert namespace["CARRYOVER_SHA256"] == "b" * 64
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    assert metadata["is_private"] is True and metadata["enable_gpu"] is (not dry_run)
    assert metadata["kernel_sources"] == ["user/wheels"]


class _FakeProcess:
    def __init__(self, code=0, running=False):
        self.code = code
        self.running = running
        self.terminated = False

    def poll(self):
        return None if self.running else self.code

    def wait(self, timeout=None):
        self.running = False
        return self.code

    def terminate(self):
        self.terminated = True
        self.running = False
        self.code = -15

    def kill(self):
        self.terminate()


class _FakeSubprocess:
    """Stands in for the session's model processes. Every command line is
    parsed by the real CLI parser, so a wrong flag fails the test, and each
    command writes the files the real one would."""

    TimeoutExpired = TimeoutError

    def __init__(self, error: float, check_crashes: bool = False, pause_after_first_chunk: bool = False):
        from dls_project.cli import _parser

        self.parser = _parser()
        self.error = error
        self.check_crashes = check_crashes
        self.pause_after_first_chunk = pause_after_first_chunk
        self.calls: list[tuple[str, object, object]] = []
        self.processes: dict[str, _FakeProcess] = {}

    def _write(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, list):
            path.write_text("".join(json.dumps(row) + "\n" for row in value))
        else:
            path.write_text(json.dumps(value))

    def _act(self, command):
        if command[:1] == ["nvidia-smi"]:
            raise FileNotFoundError("no nvidia-smi in tests")
        assert command[1:3] == ["-m", "dls_project"], command
        args = self.parser.parse_args(command[3:])
        if args.command == "stage1-preflight":
            config = __import__("yaml").safe_load((ROOT / args.config).read_text())
            self._write(args.output_dir / "preflight.json", {
                "status": "passed", "warnings": [], "errors": [],
                "gpu": {"device_name": "Tesla T4", "device_count": 2},
            })
            self._write(args.output_dir / "run-manifest.json", {"run_id": config["run_id"]})
        elif args.command == "stage2-vllm-generate":
            out = args.output_dir
            if args.first_chunk_only:
                self._write(out / "generation-progress/first-chunk-shards.json", {"shards": ["part-0000"], "solutions": 4})
                self._write(out / "raw/part-0000.jsonl", [{"solution_id": f"a{i}"} for i in range(4)])
                self._write(out / "generation-progress/first-chunk.json", {
                    "shards": ["part-0000"], "generated_tokens": 100, "wall_seconds": 1.0, "tokens_per_second": 100.0})
                name = "first-chunk"
                if self.pause_after_first_chunk:
                    # Drive fails while the first chunk is being generated.
                    args.pause_file.write_text("test pause\n")
            else:
                member = int(args.group.split("/")[0])
                self._write(out / f"raw/part-000{member + 1}.jsonl", [{"solution_id": f"b{member}{i}"} for i in range(4)])
                name = f"group-{args.group.replace('/', '-of-')}"
            self._write(out / f"generation-summaries/{name}.json", {"generated_tokens": 100, "tokens_per_second": 50.0})
        elif args.command == "stage3-vllm-stream":
            member = int(args.group.split("/")[0])
            total = 0
            for item in json.loads(args.spec.read_text()):
                out = Path(item["output_dir"])
                self._write(out / f"raw/part-001{member}.jsonl", [{"solution_id": f"s{member}{i}"} for i in range(4)])
                self._write(out / f"generation-summaries/group-{args.group.replace('/', '-of-')}.json",
                            {"generated_tokens": 100, "tokens_per_second": 50.0})
                total += 100
            self._write(args.status_output, {"generated_tokens": total, "tokens_per_second": 50.0,
                                             "engine_seconds": 2.0, "wall_seconds": 3.0, "runs": []})
        elif args.command == "stage2-state-pass":
            if self.check_crashes and args.only_shards:
                return args  # the process "crashes" and writes nothing
            shards = args.only_shards.split(",") if args.only_shards else [
                path.stem for path in sorted((args.run_dir / "raw").glob("*.jsonl"))
            ]
            for shard in shards:
                rows = [json.loads(line) for line in (args.run_dir / "raw" / f"{shard}.jsonl").read_text().splitlines()]
                # Feature files come before capture, as in the real state pass.
                (args.run_dir / "features").mkdir(parents=True, exist_ok=True)
                (args.run_dir / f"features/{shard}.npz").write_bytes(b"x" * 4096)
                self._write(args.run_dir / f"features/{shard}.jsonl", [{"solution_id": r["solution_id"]} for r in rows])
                self._write(args.run_dir / f"capture/{shard}.jsonl", [
                    {"solution_id": row["solution_id"], "state_pass_peak_gpu_memory_bytes": 2**30,
                     "state_logprob_comparison": {"mean_absolute_error": self.error, "token_count": 25}}
                    for row in rows
                ])
        elif args.command == "stage3-check-features":
            self._write(args.output, {"passed": True, "reason": None})
        else:
            raise AssertionError(f"unexpected command {args.command}")
        return args

    def run(self, command, check=False, **kwargs):
        args = self._act(list(command))
        self.calls.append(("run", args.command, args))
        return _FakeProcess()

    def Popen(self, command, env=None, **kwargs):
        args = self._act(list(command))
        self.calls.append(("popen", args.command, args))
        # GPU 1's half keeps running until waited on or stopped.
        running = args.command in ("stage2-vllm-generate", "stage3-vllm-stream") and args.group == "1/2"
        crashed = self.check_crashes and args.command == "stage2-state-pass" and args.only_shards
        process = _FakeProcess(code=1 if crashed else 0, running=running)
        self.processes[f"{args.command} {getattr(args, 'group', '')} {getattr(args, 'first_chunk_only', '')}"] = process
        return process


def _session_namespace(tmp_path, fake):
    namespace: dict = {}
    exec(compile(_render(False).split('\nif __name__ == "__main__":')[0], "session", "exec"), namespace)
    namespace["OUTPUT"] = tmp_path
    namespace["LOG"] = tmp_path / "session-log.txt"
    namespace["PAUSE"] = tmp_path / "PAUSE-NEW-WORK"
    namespace["subprocess"] = fake
    namespace["memory_note"] = lambda: "RAM test"
    return namespace


@local_only
@pytest.mark.parametrize("scenario", ["passes", "fails", "resumed", "state pass crashes"])
def test_session_job_flow(tmp_path, scenario) -> None:
    fake = _FakeSubprocess(error=1.5 if scenario == "fails" else 0.02, check_crashes=scenario == "state pass crashes")
    namespace = _session_namespace(tmp_path, fake)
    job = {**JOBS[0], "first_chunk_passed": scenario == "resumed"}
    healthy = namespace["run_job"](job)
    steps = [
        (kind, name, getattr(args, "group", None), getattr(args, "first_chunk_only", False),
         getattr(args, "only_shards", None))
        for kind, name, args in fake.calls
    ]
    run_dir = tmp_path / job["run_id"] / "model-run"
    log = (tmp_path / "session-log.txt").read_text()
    other = fake.processes["stage2-vllm-generate 1/2 False"]

    # GPU 1's half starts before the first chunk in every case.
    assert steps[1][:3] == ("popen", "stage2-vllm-generate", "1/2")
    assert steps[2][:4] == ("popen", "stage2-vllm-generate", "0/1", True)
    if scenario == "passes":
        assert healthy
        assert ("popen", "stage2-state-pass", "0/1", False, "part-0000") in steps
        assert ("popen", "stage2-vllm-generate", "0/2", False, None) in steps
        assert {s[2] for s in steps if s[1] == "stage2-state-pass" and s[4] is None} == {"0/2", "1/2"}
        assert json.loads((run_dir / "first-chunk-check.json").read_text())["passed"] is True
        assert "FIRST_CHUNK_PASSED" in log and "JOB_DONE" in log
        assert not other.terminated
    elif scenario == "fails":
        assert not healthy
        assert other.terminated, "GPU 1 is stopped after a failed check"
        assert not any(s[1] == "stage2-vllm-generate" and s[2] == "0/2" for s in steps)
        assert not any(s[1] == "stage2-state-pass" and s[4] is None for s in steps)
        verdict = json.loads((run_dir / "first-chunk-check.json").read_text())
        assert verdict["passed"] is False and "exceeds" in verdict["reason"]
        assert verdict["kind"] == "disagreement"
        assert "FIRST_CHUNK_FAILED" in log
    elif scenario == "state pass crashes":
        assert not healthy, "the session stops after this job"
        assert not other.terminated, "generation on GPU 1 keeps going"
        assert ("popen", "stage2-vllm-generate", "0/2", False, None) in steps, "GPU 0 generates its half"
        assert not any(s[1] == "stage2-state-pass" and s[4] is None for s in steps), "no final state passes"
        verdict = json.loads((run_dir / "first-chunk-check.json").read_text())
        assert verdict["passed"] is False and verdict["kind"] == "state_pass_failed"
        assert "GENERATION_CONTINUES" in log
    else:
        assert healthy
        assert not any(s[1] == "stage2-state-pass" and s[4] for s in steps), "no re-check"
        assert "passed its check in an earlier session" in log
        assert not (run_dir / "first-chunk-check.json").exists()


@local_only
def test_session_restores_carried_over_shards(tmp_path) -> None:
    import hashlib
    import zipfile

    archive = tmp_path / "input/bundle/carryover-abc.carry"
    archive.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as opened:
        opened.writestr("run-a/model-run/raw/part-0003.jsonl", "{}\n")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    namespace = _session_namespace(tmp_path / "out", _FakeSubprocess(error=0.0))
    (tmp_path / "out").mkdir()
    namespace["INPUT"] = tmp_path / "input"
    namespace["CARRYOVER_SHA256"] = digest
    namespace["restore_carryover"]()
    assert (tmp_path / "out/run-a/model-run/raw/part-0003.jsonl").exists()
    namespace["CARRYOVER_SHA256"] = "0" * 64
    with pytest.raises(FileNotFoundError):
        namespace["restore_carryover"]()


@local_only
def test_dataset_listing_reads_every_page(monkeypatch) -> None:
    driver = _driver()
    pages = {
        None: "Next Page Token = second\nname,size,creationDate\nbundle.manifest.json,10,x\ncarryover-1/a.jsonl,5,x\n",
        "second": "name,size,creationDate\ndls-project-abc.bundle,20,x\ncarryover-abc.carry,30,x\n",
    }

    def fake(*args, check=True):
        token = args[args.index("--page-token") + 1] if "--page-token" in args else None
        return pages[token]

    monkeypatch.setattr(driver, "_kaggle", fake)
    assert driver._dataset_files("u/d") == {
        "bundle.manifest.json", "carryover-1/a.jsonl", "dls-project-abc.bundle", "carryover-abc.carry"
    }


def _rclone():
    import os
    import shutil

    for candidate in [os.environ.get("RCLONE_BINARY"), shutil.which("rclone"),
                      *map(str, (ROOT / ".tools/rclone").glob("rclone-*/rclone"))]:
        if candidate and Path(candidate).exists():
            return candidate
    return None


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_session_mirrors_finished_shards_and_deletes_only_verified_archives(tmp_path) -> None:
    """The GPU-session path with Drive mirroring, against a local remote."""

    import time

    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path / "out", fake)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    from dls_project.run.transfer import Mirror, Rclone

    namespace["MIRROR_INTERVAL_SECONDS"] = 0.05
    mirror = Mirror(Rclone(_rclone(), str(conf)), tmp_path / "out", f"t:{tmp_path / 'remote'}")
    job = {**JOBS[0], "first_chunk_passed": False, "main_study": True}
    drive = namespace["DriveMirror"](mirror, [job])
    drive.start()
    assert namespace["run_job"](job)
    drive.finish(time.time() + 60)
    run_dir = tmp_path / "out" / job["run_id"] / "model-run"
    remote = tmp_path / "remote" / job["run_id"] / "model-run"
    shards = sorted(path.stem for path in (run_dir / "raw").glob("*.jsonl"))
    assert shards == ["part-0000", "part-0001", "part-0002"]
    for shard in shards:
        assert not (run_dir / f"features/{shard}.npz").exists(), "verified archives are deleted"
        assert (run_dir / f"transfer-receipts/features/{shard}.npz.json").exists()
        for relative in [f"raw/{shard}.jsonl", f"features/{shard}.npz", f"features/{shard}.jsonl",
                         f"capture/{shard}.jsonl"]:
            assert (remote / relative).exists(), relative
    assert (remote / "first-chunk-check.json").exists(), "the final sweep copies metadata"
    assert drive.failures == 0


def _shard(model_run, name, size=4096):
    for folder in ["raw", "features", "capture"]:
        (model_run / folder).mkdir(parents=True, exist_ok=True)
    (model_run / f"raw/{name}.jsonl").write_text('{"solution_id": "x"}\n')
    (model_run / f"features/{name}.npz").write_bytes(b"x" * size)
    (model_run / f"features/{name}.jsonl").write_text('{"solution_id": "x"}\n')
    (model_run / f"capture/{name}.jsonl").write_text('{"solution_id": "x"}\n')


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_drive_failure_mid_session_pauses_new_work_and_keeps_archives(tmp_path) -> None:
    from dls_project.run.transfer import Mirror, Rclone

    out = tmp_path / "out"
    namespace = _session_namespace(out, _FakeSubprocess(error=0.02))
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    remote = tmp_path / "remote"
    job = {**JOBS[0], "first_chunk_passed": True, "main_study": True}
    model_run = out / job["run_id"] / "model-run"
    _shard(model_run, "part-0000")
    drive = namespace["DriveMirror"](
        Mirror(Rclone(_rclone(), str(conf)), out, f"t:{remote}", retry_seconds=0), [job]
    )
    drive.sweep()
    drive.check()
    assert not (model_run / "features/part-0000.npz").exists() and not namespace["paused"]()

    # Drive stops working: the remote becomes an unknown rclone remote.
    drive.mirror.remote_root = "broken-remote:DLS-main-study"
    _shard(model_run, "part-0001")
    drive.sweep()
    drive.check()
    assert not namespace["paused"](), "one failed sweep is retried, not yet a pause"
    drive.sweep()
    drive.check()
    assert namespace["paused"](), "two failed sweeps pause new work"
    assert (model_run / "features/part-0001.npz").exists(), "an unverified archive is kept"
    assert not (model_run / "transfer-receipts/features/part-0001.npz.json").exists()
    log = (out / "session-log.txt").read_text()
    assert "TRANSFER_RETRY" in log and "TRANSFER_PAUSED" in log

    # Output near Kaggle's limit also pauses, even while Drive works.
    namespace["PAUSE"].unlink()
    drive.mirror.remote_root = f"t:{remote}"
    drive.failures = 0
    namespace["OUTPUT_LIMIT_GIB"] = 0
    drive.check()
    assert namespace["paused"]()


@local_only
def test_a_pause_during_the_first_chunk_defers_the_check_without_failing_it(tmp_path) -> None:
    fake = _FakeSubprocess(error=0.02, pause_after_first_chunk=True)
    namespace = _session_namespace(tmp_path, fake)
    job = {**JOBS[0], "first_chunk_passed": False}
    assert not namespace["run_job"](job)
    steps = [(name, getattr(args, "group", None), getattr(args, "only_shards", None)) for _, name, args in fake.calls]
    run_dir = tmp_path / job["run_id"] / "model-run"
    log = (tmp_path / "session-log.txt").read_text()
    assert "FIRST_CHUNK_DEFERRED" in log
    assert not (run_dir / "first-chunk-check.json").exists(), "no verdict, so the next session checks it"
    assert ("stage2-vllm-generate", "0/2", None) not in steps, "GPU 0 starts nothing new"
    assert not any(name == "stage2-state-pass" for name, _, _ in steps), "no states are read while paused"
    assert not fake.processes["stage2-vllm-generate 1/2 False"].terminated, "GPU 1 finishes its work in progress"


@local_only
def test_main_study_launch_requires_a_passing_dry_run_with_the_drive_gate(tmp_path, monkeypatch) -> None:
    import argparse

    driver = _driver()
    monkeypatch.setattr(driver, "DRY_RUN_RECORDS", tmp_path)
    args = argparse.Namespace(drive_remote="dlsdrive:DLS-main-study", kernel_title="dls-main-study")
    jobs = [{"config": "configs/main/a.yaml", "run_id": "main-a-v1", "main_study": True}]
    with pytest.raises(RuntimeError, match="no passing dry run"):
        driver._require_passing_dry_run(args, "d" * 64, jobs)
    record = {"key": driver._launch_key(args, "d" * 64, jobs), "drive_gate_passed": False}
    (tmp_path / f"{'d' * 64}.json").write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="without the Drive gate"):
        driver._require_passing_dry_run(args, "d" * 64, jobs)
    record["drive_gate_passed"] = True
    record["session_end_source"] = "session-end.json"
    (tmp_path / f"{'d' * 64}.json").write_text(json.dumps(record))
    driver._require_passing_dry_run(args, "d" * 64, jobs)
    with pytest.raises(RuntimeError, match="different job list"):
        driver._require_passing_dry_run(args, "d" * 64, jobs + [{"config": "c", "run_id": "r", "main_study": True}])
    with pytest.raises(RuntimeError, match="no passing dry run"):
        driver._require_passing_dry_run(args, "e" * 64, jobs)


_GOOD_CONFIG = (
    "[dlsdrive]\ntype = drive\nclient_id = fake-id\nclient_secret = fake-secret\n"
    "scope = drive.file\ntoken = {\"access_token\":\"fake\",\"refresh_token\":\"fake-refresh\"}\n"
)


@local_only
def test_drive_config_comes_from_the_private_dataset_and_rejects_flattened_text(tmp_path) -> None:
    """The config is read from the attached dataset file and copied outside
    /kaggle/working. A config with its line breaks lost, as a Kaggle
    Secret stores it, is refused, and no reason repeats the file's text."""

    namespace: dict = {}
    exec(compile(_render(False).split('\nif __name__ == "__main__":')[0], "session", "exec"), namespace)
    namespace["INPUT"] = tmp_path / "input"
    namespace["CONFIG_DIR"] = tmp_path / "temp/rclone-config"
    drive_config = namespace["drive_config"]

    path, reason = drive_config()
    assert path is None and "found 0" in reason

    source = tmp_path / "input/dls-drive-config/dls-rclone.conf"
    source.parent.mkdir(parents=True)
    source.write_text(_GOOD_CONFIG.replace("\n", " "))
    path, reason = drive_config()
    assert path is None and "one setting per line" in reason and "fake-secret" not in reason

    source.write_text(_GOOD_CONFIG)
    path, reason = drive_config()
    assert reason is None and path.read_text() == _GOOD_CONFIG
    assert path.parent == tmp_path / "temp/rclone-config" and (path.stat().st_mode & 0o777) == 0o600

    extra = tmp_path / "input/other/dls-rclone.conf"
    extra.parent.mkdir(parents=True)
    extra.write_text(_GOOD_CONFIG)
    path, reason = drive_config()
    assert path is None and "found 2" in reason


@local_only
@pytest.mark.parametrize("drive_remote", ["", "dlsdrive:DLS-main-study"])
def test_only_main_study_sessions_attach_the_drive_config_dataset(tmp_path, monkeypatch, drive_remote) -> None:
    import argparse

    driver = _driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    args = argparse.Namespace(
        name="test", dry_run=True, vllm_version="0.29.0", session_seconds=39600,
        drive_remote=drive_remote, kernel_title="dls-main-study",
    )
    folder, _ = driver._kernel_folder(args, "user", "a" * 64, JOBS, None)
    sources = json.loads((folder / "kernel-metadata.json").read_text())["dataset_sources"]
    expected = ["user/dls-project-bundle"] + (["user/dls-drive-config"] if drive_remote else [])
    assert sources == expected
    assert driver._launch_key(args, "a" * 64, JOBS)["drive_config_dataset"] == (
        "dls-drive-config" if drive_remote else ""
    )


@local_only
@pytest.mark.parametrize(
    "status, message",
    [
        ({"exists": False, "private": False, "files": []}, "does not exist"),
        ({"exists": True, "private": False, "files": ["dls-rclone.conf"]}, "not private"),
        ({"exists": True, "private": True, "files": ["dls-rclone.conf", "notes.txt"]}, "only dls-rclone.conf"),
        ({"exists": True, "private": True, "files": ["dls-rclone.conf"]}, None),
    ],
)
def test_driver_refuses_a_drive_config_dataset_that_is_public_or_has_other_files(monkeypatch, status, message) -> None:
    import subprocess

    driver = _driver()
    monkeypatch.setattr(
        driver.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=json.dumps(status) + "\n", stderr=""),
    )
    if message is None:
        driver._check_drive_config_dataset("user")
    else:
        with pytest.raises(RuntimeError, match=message):
            driver._check_drive_config_dataset("user")


def _closing_namespace(tmp_path):
    namespace: dict = {}
    exec(compile(_render(False).split('\nif __name__ == "__main__":')[0], "session", "exec"), namespace)
    out = tmp_path / "out"
    out.mkdir()
    namespace.update(OUTPUT=out, LOG=out / "session-log.txt", PAUSE=out / "PAUSE-NEW-WORK")
    return namespace


def _stalling_rclone(tmp_path):
    """An rclone that hangs on every feature-archive copy, like a stalled
    Drive upload, and behaves normally otherwise."""

    wrapper = tmp_path / "stalling-rclone"
    wrapper.write_text(f'#!/bin/sh\ncase "$*" in *copyto*.npz*) exec sleep 600;; esac\nexec "{_rclone()}" "$@"\n')
    wrapper.chmod(0o755)
    return str(wrapper)


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_a_hung_copy_is_killed_at_the_session_deadline(tmp_path) -> None:
    import time

    from dls_project.run.transfer import Rclone, TransferError

    archive = tmp_path / "part-0000.npz"
    archive.write_bytes(b"x" * 1000)
    rclone = Rclone(_stalling_rclone(tmp_path), None, deadline=time.time() + 2)
    started = time.time()
    with pytest.raises(TransferError, match="session deadline"):
        rclone.copy_file(archive, f"{tmp_path}/remote/part-0000.npz")
    assert time.time() - started < 4
    with pytest.raises(TransferError, match="not started"):
        rclone.copy_file(archive, f"{tmp_path}/remote/part-0000.npz")


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_session_closes_inside_its_budget_when_drive_stalls_and_reports_recovery_disk(tmp_path) -> None:
    """The real closing code with a copy that never finishes: the session
    returns before the end of its budget, keeps every unverified archive
    intact, and records the disk the download needs."""

    import time

    from dls_project.run.transfer import Mirror, Rclone, file_hashes
    from dls_project.run.transfer_gate import build_synthetic_run

    namespace = _closing_namespace(tmp_path)
    out = namespace["OUTPUT"]
    model_run = out / "main-synthetic-v1" / "model-run"
    build_synthetic_run(model_run, shards=3, solutions=2, layers=4, hidden=64)
    before = {path.name: file_hashes(path) for path in (model_run / "features").glob("*.npz")}
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    remote = f"t:{tmp_path / 'remote'}"
    namespace.update(STARTED=time.time(), SESSION_BUDGET_SECONDS=20, FINAL_STEPS_SECONDS=6,
                     DRIVE_REMOTE=remote, SESSION_LABEL="test")
    mirror = Mirror(Rclone(_stalling_rclone(tmp_path), str(conf), retries=1), out, remote, retry_seconds=0)
    jobs = [{"run_id": "main-synthetic-v1", "first_chunk_passed": True}]
    drive = namespace["DriveMirror"](mirror, jobs, interval=1)
    drive.start()
    time.sleep(3)
    end_at = namespace["STARTED"] + 20
    report = namespace["close_session"](drive, jobs, None, end_at)
    assert time.time() <= end_at
    kept = {path.name: file_hashes(path) for path in (model_run / "features").glob("*.npz")}
    assert kept == before
    assert not list((model_run / "transfer-receipts" / "features").glob("*.npz.json"))
    assert report["unverified_feature_archives"] == 3
    assert report["download_needs_free_gib"] == round(report["saved_output_gib"] + 1.0, 1)
    assert json.loads((out / "session-end.json").read_text())["unverified_feature_archives"] == 3
    text = namespace["LOG"].read_text()
    assert "RECOVERY_DISK" in text and "SESSION_DONE" in text
    # Raw shards, which copy normally, were verified before the stall.
    assert namespace["storage_report"](jobs, mirror)["unverified_files"] < sum(
        1 for path in model_run.rglob("*") if path.is_file() and "transfer-receipts" not in path.parts
    )


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_output_guard_pauses_while_a_copy_is_stalled(tmp_path) -> None:
    import time

    from dls_project.run.transfer import Mirror, Rclone
    from dls_project.run.transfer_gate import build_synthetic_run

    namespace = _closing_namespace(tmp_path)
    out = namespace["OUTPUT"]
    build_synthetic_run(out / "main-synthetic-v1" / "model-run", shards=2, solutions=2, layers=4, hidden=64)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    namespace["OUTPUT_LIMIT_GIB"] = 1e-6
    mirror = Mirror(Rclone(_stalling_rclone(tmp_path), str(conf), retries=1), out, f"t:{tmp_path / 'r'}")
    drive = namespace["DriveMirror"](mirror, [{"run_id": "main-synthetic-v1", "first_chunk_passed": True}], interval=1)
    drive.start()
    time.sleep(4)
    assert drive.sweep_started is not None  # the sweep is still stuck in the copy
    assert namespace["PAUSE"].exists()
    drive.finish(time.time() + 2)


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_end_of_session_dry_run_check_passes_against_a_local_remote(tmp_path) -> None:
    namespace = _closing_namespace(tmp_path)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    report = namespace["end_of_session_check"](
        _rclone(), conf, f"t:{tmp_path / 'remote'}", "local", window_seconds=8, warmup_seconds=4,
        work_root=tmp_path / "work",
    )
    assert report["passed"], report


@local_only
def test_deadline_stop_ends_gpu_processes_and_blocks_new_ones(tmp_path) -> None:
    namespace = _closing_namespace(tmp_path)
    report = namespace["deadline_stop_check"]()
    assert report["passed"], report
    assert not namespace["HARD_STOPPED"].is_set() and not namespace["PAUSE"].exists()


@local_only
def test_driver_sizes_the_download_and_moves_archives_when_merging(tmp_path, monkeypatch) -> None:
    driver = _driver()
    monkeypatch.setattr(driver, "_session_end_report", lambda kernel, session: {"download_needs_free_gib": 2.6})
    assert driver._download_room_gib("u/k", "", "main-s2-session-01") == (2.6, "session-end.json")
    monkeypatch.setattr(driver, "_session_end_report", lambda kernel, session: None)
    line = "RECOVERY_DISK: saved output 4.20 GiB; 3 feature archives ... download needs 5.2 GiB free"
    assert driver._download_room_gib("u/k", line, "s") == (5.2, "RECOVERY_DISK log line")
    assert driver._download_room_gib("u/k", "", "s") == (driver.DOWNLOAD_ROOM_GIB, "default allowance")

    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    downloaded = tmp_path / "downloaded"
    archive = downloaded / "run-a" / "model-run" / "features" / "part-0000.npz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"npz")
    (archive.parent / "part-0000.jsonl").write_text("{}\n")
    job = {"run_id": "run-a", "main_study": True}
    assert driver._merge(downloaded, job, "session-01")
    local = tmp_path / "artifacts/main/run-a/model-run/features"
    assert (local / "part-0000.npz").read_bytes() == b"npz" and not archive.exists()
    assert (local / "part-0000.jsonl").exists() and (archive.parent / "part-0000.jsonl").exists()


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_parallel_copies_verify_each_file_and_keep_a_stalled_archive(tmp_path) -> None:
    import time

    from dls_project.run.transfer import Mirror, Rclone, TransferError, file_hashes, mirror_run

    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    out = tmp_path / "out"
    model_run = out / "run-a" / "model-run"
    for index in range(6):
        _shard(model_run, f"part-{index:04d}", size=4096 + index)
    remote = f"t:{tmp_path / 'remote'}"
    counts = mirror_run(Mirror(Rclone(_rclone(), str(conf)), out, remote), model_run,
                        delete_features=True, workers=4)
    assert counts == {"uploaded": 24, "deleted": 6}
    assert not list((model_run / "features").glob("*.npz"))
    assert len(list((model_run / "transfer-receipts" / "features").glob("*.npz.json"))) == 6

    # A stalled archive copy among parallel ones: it is killed at the
    # deadline and kept; the error is raised; nothing else is lost.
    _shard(model_run, "part-0006")
    kept = model_run / "features" / "part-0006.npz"
    before = file_hashes(kept)
    stalling = Rclone(_stalling_rclone(tmp_path), str(conf), deadline=time.time() + 3)
    with pytest.raises(TransferError):
        mirror_run(Mirror(stalling, out, remote, retry_seconds=0), model_run, delete_features=True, workers=4)
    assert kept.exists() and file_hashes(kept) == before
    assert not (model_run / "transfer-receipts" / "features" / "part-0006.npz.json").exists()


@local_only
def test_output_downloads_use_the_largest_page_and_wait_out_rate_limits(tmp_path, monkeypatch) -> None:
    driver = _driver()
    calls, waits = [], []
    answers = iter(["429 Client Error: Too Many Requests", "You have been rate limited.", "done"])
    monkeypatch.setattr(driver, "_kaggle", lambda *args, check=True: calls.append(args) or next(answers))
    monkeypatch.setattr(driver.time, "sleep", waits.append)
    assert driver._kaggle_output("u/k", tmp_path, "--file-pattern", "x") == "done"
    assert len(calls) == 3 and waits == list(driver.RATE_LIMIT_WAITS[:2])
    assert all(call[call.index("--page-size") + 1] == "200" for call in calls)
    answers = iter(["429"] * 4)
    with pytest.raises(RuntimeError, match="still rate limited"):
        driver._kaggle_output("u/k", tmp_path)


@local_only
def test_session_end_reports_are_kept_per_session(tmp_path, monkeypatch) -> None:
    driver = _driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)

    def fake_output(kernel, folder, *extra):
        assert extra[:2] == ("--file-pattern", r"^session-end\.json$")
        (folder / "session-end.json").write_text(json.dumps({"download_needs_free_gib": 2.6}))
        return ""

    monkeypatch.setattr(driver, "_kaggle_output", fake_output)
    assert driver._session_end_report("u/k", "main-s2-session-01") == {"download_needs_free_gib": 2.6}
    assert (tmp_path / "artifacts/kaggle/session-end/main-s2-session-01/session-end.json").exists()


@local_only
def test_carryover_takes_matching_drive_receipts_and_refuses_a_mismatch(tmp_path, monkeypatch) -> None:
    import hashlib
    import zipfile

    driver = _driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    model_run = tmp_path / "artifacts/main/run-a/model-run"
    raw = model_run / "raw/part-0004.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_text('{"solution_id": "s"}\n')
    receipt = model_run / "transfer-receipts/raw/part-0004.jsonl.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}))
    job = {"run_id": "run-a", "main_study": True}
    archive, digest = driver._build_carryover([job])
    with zipfile.ZipFile(archive) as opened:
        assert sorted(opened.namelist()) == [
            "run-a/model-run/raw/part-0004.jsonl", "run-a/model-run/transfer-receipts/raw/part-0004.jsonl.json"
        ]
    # The same shards give the same archive, so a dry run vouches for the session's carryover.
    assert driver._build_carryover([job])[1] == digest
    receipt.write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="does not match its Drive receipt"):
        driver._build_carryover([job])


@local_only
def test_launch_requires_the_dry_run_to_have_checked_the_same_carryover(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    driver = _driver()
    monkeypatch.setattr(driver, "DRY_RUN_RECORDS", tmp_path)
    args = SimpleNamespace(drive_remote="dlsdrive:DLS-main-study", kernel_title="dls-main-study")
    jobs = [{"config": "c", "run_id": "r", "main_study": True}]
    record = {"key": driver._launch_key(args, "d" * 64, jobs, "c" * 64), "drive_gate_passed": True,
              "carryover_passed": True, "session_end_source": "session-end.json"}
    (tmp_path / f"{'d' * 64}.json").write_text(json.dumps(record))
    driver._require_passing_dry_run(args, "d" * 64, jobs, "c" * 64)
    with pytest.raises(RuntimeError, match="carryover"):
        driver._require_passing_dry_run(args, "d" * 64, jobs, "e" * 64)
    record["session_end_source"] = "RECOVERY_DISK log line"
    (tmp_path / f"{'d' * 64}.json").write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="session-end.json"):
        driver._require_passing_dry_run(args, "d" * 64, jobs, "c" * 64)


@local_only
def test_generation_counts_restored_and_skipped_shards_as_done(tmp_path) -> None:
    from dls_project.run.vllm_run import shards_to_generate

    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/part-0001.jsonl").write_text("{}\n")
    assert shards_to_generate(tmp_path, 4, {"part-0000"}) == ["part-0002", "part-0003"]


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_upload_speed_check_verifies_serial_and_parallel_copies(tmp_path) -> None:
    from dls_project.run.transfer import Rclone
    from dls_project.run.transfer_gate import run_upload_speed_check

    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    report = run_upload_speed_check(Rclone(_rclone(), str(conf)), f"t:{tmp_path / 'remote'}",
                                    tmp_path / "work", archives=2, workers=2)
    assert report["passed"], report
    assert report["files_verified"] == 4 and report["duplicates"] == 0 and report["remote_test_folder_removed"]
    assert report["archive_mib"] == 33.8 and report["parallel_mib_per_second"] > 0


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_parallel_copies_create_each_remote_folder_once_before_copying(tmp_path) -> None:
    """Separate rclone processes copying at once into a missing Drive folder
    would each create it, leaving duplicate folders, so the folders are made
    once before any copy starts."""

    from dls_project.run.transfer import Mirror, Rclone, mirror_run
    from dls_project.run.transfer_gate import build_synthetic_run

    calls = tmp_path / "calls.txt"
    wrapper = tmp_path / "logging-rclone"
    wrapper.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\nexec "{_rclone()}" "$@"\n')
    wrapper.chmod(0o755)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    base = tmp_path / "outputs"
    model_run = base / "run-a" / "model-run"
    build_synthetic_run(model_run, shards=2, layers=2, hidden=8)
    rclone = Rclone(str(wrapper), str(conf))
    mirror = Mirror(rclone, base, f"t:{tmp_path / 'remote'}")
    mirror_run(mirror, model_run, delete_features=True, workers=4)
    lines = [line.split()[2] for line in calls.read_text().splitlines()]  # after --config PATH
    first_copy = lines.index("copyto")
    assert lines[:first_copy] == ["mkdir"] * 3 and "mkdir" not in lines[first_copy:]
    assert rclone.duplicate_dirs(f"t:{tmp_path / 'remote'}") == []
    # A later sweep into the same folders creates nothing again.
    calls.write_text("")
    (model_run / "raw" / "part-0002.jsonl").write_text("{}\n")
    mirror_run(mirror, model_run, delete_features=True, workers=4)
    assert "mkdir" not in calls.read_text()
    assert rclone.purge(f"t:{tmp_path / 'remote'}")


@local_only
def test_generation_stopped_by_the_deadline_is_not_reported_as_a_failure(tmp_path) -> None:
    """Generation stops itself before the deadline stop, so reaching the
    deadline does not log GENERATION_FAILED or 'a job failed its checks'.
    Engines the deadline stop does end are labelled as such."""

    namespace = _closing_namespace(tmp_path)
    check = namespace["generation_exited_cleanly"]
    assert check("run-a", [0, 0])
    assert not check("run-b", [1, 0])
    namespace["HARD_STOPPED"].set()
    assert not check("run-c", [-15, -15])
    log = namespace["LOG"].read_text()
    assert "GENERATION_FAILED run-b" in log
    assert "GENERATION_STOPPED_AT_DEADLINE run-c" in log and "GENERATION_FAILED run-c" not in log
    margin = namespace["GENERATION_ABORT_MARGIN_SECONDS"]
    assert margin > 0, "generation stops before the deadline stop fires"
    source = (ROOT / "kaggle/stage2_kernel_template.py").read_text()
    assert '"--abort-after-seconds"' in source


STREAM_JOBS = [{**job, "stream": True, "skip_shards": []} for job in JOBS]


def _steps(fake):
    return [
        (kind, name, getattr(args, "group", None), getattr(args, "first_chunk_only", False),
         getattr(args, "only_shards", None), str(getattr(args, "run_dir", "") or getattr(args, "output_dir", "")))
        for kind, name, args in fake.calls
    ]


@local_only
def test_session_units_group_consecutive_stream_jobs(tmp_path) -> None:
    namespace = _closing_namespace(tmp_path)
    plain = {**JOBS[0]}
    two_gpu = {**JOBS[0], "run_id": "tp2", "stream": True, "tensor_parallel": 2}
    units = namespace["session_units"]([STREAM_JOBS[0], STREAM_JOBS[1], plain, two_gpu, STREAM_JOBS[0]])
    assert units == [[STREAM_JOBS[0], STREAM_JOBS[1]], plain, two_gpu, [STREAM_JOBS[0]]]


@local_only
@pytest.mark.parametrize("scenario", ["passes", "first chunk fails", "resumed with carried shards",
                                      "streamed states fail their check"])
def test_stream_job_flow(tmp_path, scenario) -> None:
    """Blocks run as one stream: carried states first, the first block's first
    chunk checked on GPU 0 while GPU 1 streams, then both GPUs stream every
    block, then each block's states are read and checked."""

    error = 1.5 if scenario in ("first chunk fails", "streamed states fail their check") else 0.02
    fake = _FakeSubprocess(error=error)
    namespace = _session_namespace(tmp_path, fake)
    jobs = [dict(job) for job in STREAM_JOBS]
    if scenario in ("resumed with carried shards", "streamed states fail their check"):
        jobs[0]["first_chunk_passed"] = True
    if scenario == "resumed with carried shards":
        carried = tmp_path / jobs[0]["run_id"] / "model-run" / "raw" / "part-0005.jsonl"
        fake._write(carried, [{"solution_id": "carried0"}])
    healthy = namespace["run_stream"](jobs)
    steps = _steps(fake)
    log = (tmp_path / "session-log.txt").read_text()
    names = [step[1] for step in steps]
    other = fake.processes["stage3-vllm-stream 1/2 "]
    stream_specs = [args.spec for kind, name, args in fake.calls if name == "stage3-vllm-stream"]
    runs = [json.loads(spec.read_text()) for spec in stream_specs]
    assert all([item["output_dir"] for item in run] == [
        str(tmp_path / job["run_id"] / "model-run") for job in jobs] for run in runs), "every block, in order"
    assert names[:2] == ["stage1-preflight", "stage1-preflight"]
    if scenario == "passes":
        assert healthy
        assert names.index("stage3-vllm-stream") < [i for i, s in enumerate(steps) if s[3]][0], \
            "GPU 1 streams while GPU 0 generates the first chunk"
        assert [s[2] for s in steps if s[1] == "stage3-vllm-stream"] == ["1/2", "0/2"]
        finals = [s for s in steps if s[1] == "stage2-state-pass" and s[4] is None]
        assert [(s[2], Path(s[5]).parent.name) for s in finals] == [
            ("0/2", jobs[0]["run_id"]), ("1/2", jobs[0]["run_id"]), ("0/2", jobs[1]["run_id"]), ("1/2", jobs[1]["run_id"])]
        assert "STREAM_STARTED" in log and "STREAM_DONE" in log and log.count("JOB_DONE") == 2
        assert "FIRST_CHUNK_PASSED" in log and "STATE_CHECK_FAILED" not in log
    elif scenario == "first chunk fails":
        assert not healthy and other.terminated
        assert [s[2] for s in steps if s[1] == "stage3-vllm-stream"] == ["1/2"]
        assert not any(s[1] == "stage2-state-pass" and s[4] is None for s in steps)
    elif scenario == "resumed with carried shards":
        assert healthy
        first_read = next(i for i, s in enumerate(steps) if s[1] == "stage2-state-pass")
        assert first_read < names.index("stage3-vllm-stream"), "carried states are read before generation"
        assert not any(s[3] for s in steps), "no first chunk after an earlier pass"
        assert "passed its check in an earlier session" in log
    else:
        assert not healthy
        assert "STATE_CHECK_FAILED" in log and "exceeds" in log


@local_only
@pytest.mark.parametrize("final", [False, True])
def test_stream_timing_leaves_state_time_only_in_the_final_session(tmp_path, final) -> None:
    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path, fake)
    namespace["SESSION_BUDGET_SECONDS"] = 20000
    jobs = [{**job, "first_chunk_passed": True, "final_session": final,
             "state_pass_seconds_per_solution": 4.0} for job in STREAM_JOBS]
    assert namespace["run_stream"](jobs)
    args = next(args for kind, name, args in fake.calls if name == "stage3-vllm-stream")
    remaining = 20000
    reserve = namespace["RESERVE_SECONDS"]
    if final:
        states = 4.0 * (80 + 100) / 2 + 2 * (namespace["STATE_PASS_LOAD_SECONDS"] + namespace["MIN_STATE_PASS_SECONDS"])
        abort = remaining - reserve - states - namespace["CLOSING_CHECK_SECONDS"]
        assert args.abort_after_seconds == pytest.approx(abort, abs=30)
        assert args.time_budget_seconds == pytest.approx(abort - namespace["FINAL_DRAIN_SECONDS"], abs=30)
    else:
        assert args.time_budget_seconds == pytest.approx(remaining - reserve, abs=30)
        stop = namespace["FINAL_SWEEP_SECONDS"] + namespace["FINAL_STEPS_SECONDS"]
        assert args.abort_after_seconds == pytest.approx(
            remaining - stop - namespace["GENERATION_ABORT_MARGIN_SECONDS"], abs=30)


@local_only
def test_the_final_session_leaves_one_full_block_time_to_read_every_state(tmp_path) -> None:
    """One 21-problem block in the last session: when generation stops, the
    state pass must still be allowed to start and have its allowance."""

    namespace = _closing_namespace(tmp_path)
    namespace["SESSION_BUDGET_SECONDS"] = 20000
    namespace["STARTED"] = __import__("time").time()
    block = {"run_id": "block", "problems": 21, "solutions": 168, "skip_shards": []}
    tools = __import__("types").SimpleNamespace(run_dir=tmp_path / "block" / "model-run", job=block)
    budget, abort = namespace["final_session_timing"]([tools], 4.0)
    left_for_states = namespace["remaining_seconds"]() - abort - namespace["RESERVE_SECONDS"]
    assert left_for_states >= 4.0 * 168 / 2 + namespace["STATE_PASS_LOAD_SECONDS"] + namespace["MIN_STATE_PASS_SECONDS"]
    assert left_for_states - namespace["CLOSING_CHECK_SECONDS"] >= namespace["MIN_STATE_PASS_SECONDS"]
    assert budget < abort


@local_only
def test_saved_responses_without_features_are_named_and_fail_the_final_session(tmp_path) -> None:
    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path, fake)
    run_dir = tmp_path / "block" / "model-run"
    fake._write(run_dir / "raw/part-0007.jsonl", [{"solution_id": "x"}])
    tools = __import__("types").SimpleNamespace(run_dir=run_dir, run_id="block")
    assert namespace["report_missing_states"]([tools], final=False)
    assert "STATES_CARRIED block: 1 saved raw shards have no features yet: part-0007" in (
        tmp_path / "session-log.txt").read_text()
    assert not namespace["report_missing_states"]([tools], final=True)
    assert "FINAL_SESSION_INCOMPLETE block" in (tmp_path / "session-log.txt").read_text()


@local_only
def test_a_streamed_check_is_recorded_where_the_driver_reads_first_chunk_verdicts(tmp_path) -> None:
    """A block left partly generated by a stream resumes without a first-chunk
    check: its finished shards may be left out of the next bundle, so the
    check could not read them. A failed streamed check stops the block."""

    driver = _driver()
    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path, fake)
    jobs = [{**job, "first_chunk_passed": job is STREAM_JOBS[0]} for job in STREAM_JOBS]
    assert namespace["run_stream"](jobs)
    second = tmp_path / jobs[1]["run_id"] / "model-run"
    verdict = json.loads((second / "first-chunk-check.json").read_text())
    assert verdict["passed"] and verdict["kind"] == "streamed"
    assert driver._first_chunk_state(second)[0] is True

    # The next session: block 2 first, with its first chunk not marked in the job.
    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path, fake)
    resumed = [{**jobs[1], "first_chunk_passed": False}]
    (second / "capture").rename(second / "capture-old")  # its states are not here, as after a download
    assert namespace["run_stream"](resumed)
    assert not any(getattr(args, "first_chunk_only", False) for _, _, args in fake.calls)

    # A failed streamed check is recorded and stops the block in the driver.
    import shutil

    shutil.rmtree(second / "capture")  # states still to read
    fake = _FakeSubprocess(error=1.5)
    namespace = _session_namespace(tmp_path, fake)
    assert not namespace["run_stream"](resumed)
    assert json.loads((second / "first-chunk-check.json").read_text())["passed"] is False
    with pytest.raises(RuntimeError, match="first-chunk check failed"):
        driver._first_chunk_state(second)


def _captured(fake, run_dir, names, error=0.01, archive=True):
    for name in names:
        fake._write(run_dir / f"raw/{name}.jsonl", [{"solution_id": f"{name}-a"}])
        fake._write(run_dir / f"capture/{name}.jsonl", [
            {"solution_id": f"{name}-a", "state_pass_peak_gpu_memory_bytes": 2**30,
             "state_logprob_comparison": {"mean_absolute_error": error, "token_count": 5}}])
        fake._write(run_dir / f"features/{name}.jsonl", [{"solution_id": f"{name}-a"}])
        if archive:
            (run_dir / f"features/{name}.npz").write_bytes(b"x" * 64)


@local_only
def test_streamed_checks_record_each_shard_and_fail_on_an_archive_gone_before_its_check(tmp_path) -> None:
    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path, fake)
    run_dir = tmp_path / "run" / "model-run"
    _captured(fake, run_dir, ["part-0001", "part-0002"])
    tools = __import__("types").SimpleNamespace(run_dir=run_dir, work=tmp_path / "run", run_id="run",
                                                job={"config": "configs/pilot/stage2-screen-4b.yaml"})
    assert namespace["check_streamed_states"](tools, ["part-0001", "part-0002"]) is None
    assert [args.shards for kind, name, args in fake.calls if name == "stage3-check-features"] == [
        "part-0001,part-0002"]
    assert all(namespace["feature_check_passed"](run_dir, name) for name in ("part-0001", "part-0002"))

    _captured(fake, run_dir, ["part-0003"], archive=False)
    reason = namespace["check_streamed_states"](tools, ["part-0003"])
    assert reason is not None and "missing before their check" in reason


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_the_mirror_copies_a_streamed_archive_but_keeps_it_until_its_check_passes(tmp_path) -> None:
    from dls_project.run.transfer import Mirror, Rclone

    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path / "out", fake)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    mirror = Mirror(Rclone(_rclone(), str(conf)), tmp_path / "out", f"t:{tmp_path / 'remote'}")
    job = {**STREAM_JOBS[1], "first_chunk_passed": False, "main_study": True}
    run_dir = tmp_path / "out" / job["run_id"] / "model-run"
    _captured(fake, run_dir, ["part-0004"])
    drive = namespace["DriveMirror"](mirror, [job])
    drive.sweep()
    archive = run_dir / "features/part-0004.npz"
    assert archive.exists() and mirror.receipt(archive) is not None, "copied and verified, but kept"
    assert mirror.receipt(run_dir / "raw/part-0004.jsonl") is not None, "a streamed run mirrors from the start"
    namespace["record_feature_checks"](run_dir, ["part-0004"], None, "test")
    drive.sweep()
    assert not archive.exists(), "deleted once its check passed"


@local_only
def test_a_failed_check_on_carried_states_stops_the_stream_before_generation(tmp_path) -> None:
    driver = _driver()
    fake = _FakeSubprocess(error=1.5)
    namespace = _session_namespace(tmp_path, fake)
    jobs = [{**job, "first_chunk_passed": True} for job in STREAM_JOBS]
    run_dir = tmp_path / jobs[0]["run_id"] / "model-run"
    fake._write(run_dir / "raw/part-0005.jsonl", [{"solution_id": "carried0"}])
    assert not namespace["run_stream"](jobs)
    names = [name for _, name, _ in fake.calls]
    assert "stage3-vllm-stream" not in names and "stage2-vllm-generate" not in names
    log = (tmp_path / "session-log.txt").read_text()
    assert "STATE_CHECK_FAILED" in log and "carried states failed their check; nothing is generated" in log
    marker = json.loads((run_dir / "first-chunk-check.json").read_text())
    assert marker["passed"] is False

    # A later pass never replaces the failure, and the next stream refuses to run.
    tools = __import__("types").SimpleNamespace(run_dir=run_dir)
    namespace["record_streamed_check"](tools, ["part-0006"], None)
    assert json.loads((run_dir / "first-chunk-check.json").read_text())["passed"] is False
    fake = _FakeSubprocess(error=0.02)
    namespace = _session_namespace(tmp_path, fake)
    assert not namespace["run_stream"](jobs)
    assert "has a recorded failed check" in (tmp_path / "session-log.txt").read_text()

    # The driver reports it after the download.
    monkey = jobs[0]
    lines = driver._stream_check_problems(
        [{**monkey, "stream": True}], tmp_path / "session-log.txt")
    assert any(line.startswith("FAILED") and "STATE_CHECK_FAILED" in line for line in lines)


def test_the_stream_command_reads_each_runs_own_frozen_inputs(tmp_path) -> None:
    from dls_project.cli import _stream_jobs

    skip = tmp_path / "skip.json"
    skip.write_text(json.dumps(["part-0001"]))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps([
        {"config": f"configs/main/qwen3-1.7b-thinking-block-0{b}.yaml", "preflight_dir": str(tmp_path / f"p{b}"),
         "output_dir": str(tmp_path / f"o{b}"), "skip_shards": str(skip) if b == 0 else ""}
        for b in (0, 1)
    ]))
    jobs = _stream_jobs(spec)
    assert [job.problem_path for job in jobs] == [ROOT / "artifacts/main/frozen/problem-list.jsonl"] * 2
    assert jobs[0].skip_shards == frozenset({"part-0001"}) and jobs[1].skip_shards == frozenset()
    assert jobs[1].output_dir == tmp_path / "o1"


def test_an_unreadable_verdict_counts_as_not_passed_and_verdicts_are_written_whole(tmp_path) -> None:
    """The mirror reads verdicts while the checker writes them; a half-written
    or empty one must not raise in the mirror, and must not count as a pass."""

    from dls_project.run import feature_verdicts as fv

    run = tmp_path / "model-run"
    fv.mark_streamed(run, "s1")
    fv.verdict_path(run, "part-0001").parent.mkdir(parents=True)
    fv.verdict_path(run, "part-0001").write_text("")
    assert fv.features_checked(run, "part-0001") is False
    assert fv.shard_released(run, "part-0001") is False
    fv.record_verdicts(run, ["part-0001"], None, "test", "s1")
    assert fv.features_checked(run, "part-0001") is True
    assert not list(fv.verdict_path(run, "part-0001").parent.glob(".*.tmp")), "no temporary file left behind"

    import inspect

    assert "write_json_atomic" in inspect.getsource(fv.record_verdicts)


def test_streamed_shards_need_a_passing_verdict_and_session_3_first_chunk_shards_keep_counting(tmp_path) -> None:
    from dls_project.run import feature_verdicts as fv

    run = tmp_path / "model-run"
    run.mkdir()
    (run / "first-chunk-check.json").write_text(json.dumps({"passed": True, "shards": ["part-0000", "part-0015"]}))
    assert fv.shard_released(run, "part-0003"), "a run never streamed is unaffected"
    fv.mark_streamed(run, "main-s4-session-01")
    assert fv.shard_released(run, "part-0000") and fv.shard_released(run, "part-0015")
    assert not fv.shard_released(run, "part-0003")
    fv.record_verdicts(run, ["part-0003"], "bad shape", "test", "s")
    assert not fv.shard_released(run, "part-0003")
    fv.record_verdicts(run, ["part-0004"], None, "test", "s")
    assert fv.shard_released(run, "part-0004")
    # A streamed pass recorded in the first-chunk marker does not stand in for
    # a shard's own verdict.
    (run / "first-chunk-check.json").write_text(json.dumps(
        {"passed": True, "kind": "streamed", "shards": ["part-0005"]}))
    assert not fv.shard_released(run, "part-0005")


@local_only
def test_the_driver_waits_through_network_errors_and_only_ends_on_a_finished_status(tmp_path, monkeypatch) -> None:
    """Offline, `kaggle kernels status` prints an error. That error must not
    end the wait and download the notebook's previous output."""

    driver = _driver()
    real_kaggle = driver._kaggle
    assert driver._session_status('u/k has status "KernelWorkerStatus.RUNNING"') == "RUNNING"
    assert driver._session_status('u/k has status "COMPLETE"') == "COMPLETE"
    assert driver._session_status("ConnectionError: Max retries exceeded") is None
    replies = iter([
        "ConnectionError: Max retries exceeded with url",
        "",
        'u/k has status "KernelWorkerStatus.RUNNING"',
        "HTTPSConnectionPool: Read timed out",
        'u/k has status "KernelWorkerStatus.NEW_SCRIPT"',
        'u/k has status "KernelWorkerStatus.COMPLETE"',
    ])
    calls = []

    def kaggle(*args, check=True, timeout=None):
        assert timeout == driver.STATUS_TIMEOUT_SECONDS
        calls.append(args)
        return next(replies)

    class Follower:
        def poll(self):
            return None

        def terminate(self):
            pass

    monkeypatch.setattr(driver, "_kaggle", kaggle)
    monkeypatch.setattr(driver.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(driver.subprocess, "Popen", lambda *a, **k: Follower())
    final = driver._wait("u/k", 1, tmp_path / "live.log")
    assert "COMPLETE" in final and len(calls) == 6

    # A status call that hangs times out and counts as unavailable.
    def hang(*args, **kwargs):
        assert kwargs["timeout"] == 7
        raise driver.subprocess.TimeoutExpired(args[0], 7)

    monkeypatch.setattr(driver.subprocess, "run", hang)
    assert driver._session_status(real_kaggle("kernels", "status", "u/k", check=False, timeout=7)) is None
    with pytest.raises(RuntimeError, match="did not answer"):
        real_kaggle("kernels", "push", check=True, timeout=7)


@local_only
def test_the_driver_merges_only_output_from_the_bundle_it_ran(tmp_path, monkeypatch) -> None:
    driver = _driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(driver, "_wait", lambda kernel, poll, log: 'u/k has status "COMPLETE"')
    monkeypatch.setattr(driver, "_download_room_gib", lambda kernel, live, session: (0.0, "test"))

    def download(kernel, folder, log_line):
        (folder / "run-a/model-run/raw").mkdir(parents=True)
        (folder / "run-a/model-run/raw/part-0000.jsonl").write_text("{}\n")
        (folder / "session-log.txt").write_text(log_line)

    from types import SimpleNamespace

    args = SimpleNamespace(name="main-s9", poll_seconds=1)
    job = {"run_id": "run-a", "main_study": True, "problems": 1}
    monkeypatch.setattr(driver, "_complete_shards", lambda run, only=False: ["part-0000"])
    local = tmp_path / "artifacts/main/run-a/model-run/raw/part-0000.jsonl"

    def collect(line):
        monkeypatch.setattr(driver, "_download", lambda kernel, folder: download(kernel, folder, line))
        driver._collect(args, "u/k", "session-01", "aaaaaaaaaaaa" + "f" * 52, [job],
                        {"run-a": []}, {"run-a": 1}, tmp_path / "live.log")

    with pytest.raises(SystemExit):
        collect("[00:00:00] bundle 0123456789ab extracted; RAM")  # a dry run's or an older session's output
    assert not local.exists(), "nothing is merged from another bundle"
    import shutil

    shutil.rmtree(tmp_path / "artifacts/kaggle/output")
    collect("[00:00:00] bundle aaaaaaaaaaaa extracted; RAM")
    assert local.exists()


@local_only
def test_attach_needs_a_kernel_title_one_session_and_a_bundle_digest(monkeypatch) -> None:
    driver = _driver()
    base = ["kaggle_driver.py", "--name", "main-s5", "--job", "configs/main/qwen3-1.7b-thinking-block-00.yaml:"
            "main-qwen3-1.7b-thinking-block-00-v1"]
    for extra in (["--attach", "55df7ac8c905", "--max-sessions", "1"],
                  ["--attach", "55df7ac8c905", "--kernel-title", "k"],
                  ["--attach", "55df", "--kernel-title", "k", "--max-sessions", "1"],
                  ["--attach", "55df7ac8c905", "--kernel-title", "k", "--max-sessions", "1", "--dry-run"]):
        monkeypatch.setattr(driver.sys, "argv", base + extra)
        with pytest.raises(SystemExit) as stop:
            driver.main()
        assert stop.value.code == 2, extra
    seen = {}
    monkeypatch.setattr(driver, "_username", lambda: "u")
    monkeypatch.setattr(driver, "_attached", lambda args, user, jobs, totals: seen.update(args=args, jobs=jobs))
    monkeypatch.setattr(driver, "_upload_bundle", lambda *a: pytest.fail("attach must not upload"))
    # Record the run lock instead of taking one in the real artifacts folder.
    monkeypatch.setattr(driver, "_lock_runs", lambda jobs: seen.update(locked=[job["run_id"] for job in jobs]))
    monkeypatch.setattr(driver.sys, "argv",
                        base + ["--attach", "55df7ac8c905", "--kernel-title", "k", "--max-sessions", "1", "--stream"])
    driver.main()
    assert seen["args"].attach == "55df7ac8c905" and seen["jobs"][0]["stream"]
    assert seen["locked"] == ["main-qwen3-1.7b-thinking-block-00-v1"], "an attached run is locked too"


@local_only
def test_a_merged_streamed_marker_does_not_drop_the_original_first_chunk_shards(tmp_path, monkeypatch) -> None:
    """A later session writes its own streamed marker. Merging it must not
    uncount the shards an earlier session's marker checked."""

    from dls_project.run import feature_verdicts as fv

    driver = _driver()
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    job = {"run_id": "run-a", "main_study": True}
    local = tmp_path / "artifacts/main/run-a/model-run"
    local.mkdir(parents=True)
    original = {"passed": True, "shards": ["part-0000", "part-0015"], "worst_mean_logprob_difference": 0.0018}
    (local / "first-chunk-check.json").write_text(json.dumps(original))
    fv.mark_streamed(local, "s4")
    streamed = {"passed": True, "kind": "streamed", "shards": ["part-0001"]}
    downloaded = tmp_path / "downloaded"
    (downloaded / "run-a/model-run").mkdir(parents=True)
    (downloaded / "run-a/model-run/first-chunk-check.json").write_text(json.dumps(streamed))

    assert driver._merge(downloaded, job, "session-01")
    assert json.loads((local / "first-chunk-check.json").read_text()) == original, "a passing marker is kept"
    assert fv.shard_released(local, "part-0000") and fv.shard_released(local, "part-0015")
    assert json.loads(fv.verdict_path(local, "part-0000").read_text())["check"] == "first-chunk"

    # Even if the marker is later replaced, the shards keep their verdicts.
    (local / "first-chunk-check.json").write_text(json.dumps(streamed))
    assert fv.shard_released(local, "part-0000") and fv.shard_released(local, "part-0015")
    assert fv.adopt_first_chunk_marker(local) == [], "a streamed marker adopts nothing"

    # A failure the session recorded replaces a passing local marker.
    failed = {"passed": False, "kind": "streamed", "reason": "bad shape", "shards": ["part-0002"]}
    (local / "first-chunk-check.json").write_text(json.dumps(original))
    (downloaded / "run-a/model-run/first-chunk-check.json").write_text(json.dumps(failed))
    assert driver._merge(downloaded, job, "session-02")
    assert json.loads((local / "first-chunk-check.json").read_text()) == failed
    assert fv.shard_released(local, "part-0000"), "the original shards keep their own verdicts"


@local_only
@pytest.mark.skipif(_rclone() is None, reason="rclone is not available")
def test_recovery_keeps_an_unchecked_streamed_archive_after_verifying_its_copy(tmp_path) -> None:
    from dls_project.run import feature_verdicts as fv
    from dls_project.run.transfer import Mirror, Rclone, mirror_run

    fake = _FakeSubprocess(error=0.02)
    conf = tmp_path / "rclone.conf"
    conf.write_text("[t]\ntype = local\n")
    base = tmp_path / "runs"
    run = base / "block" / "model-run"
    _captured(fake, run, ["part-0002", "part-0003"])
    fv.mark_streamed(run, "s")
    fv.record_verdicts(run, ["part-0003"], None, "test", "s")
    mirror = Mirror(Rclone(_rclone(), str(conf)), base, f"t:{tmp_path / 'remote'}")
    source = (ROOT / "scripts/stage3/sync_local_features.py").read_text()
    assert "keep_archive=lambda name, run=model_run: not shard_released(run, name)" in source
    mirror_run(mirror, run, delete_features=True, include_metadata=True,
               keep_archive=lambda name: not fv.shard_released(run, name))
    assert (run / "features/part-0002.npz").exists(), "unchecked: copied but kept"
    assert mirror.receipt(run / "features/part-0002.npz") is not None
    assert not (run / "features/part-0003.npz").exists(), "checked: deleted after its verified copy"


def _account_driver(tmp_path, monkeypatch):
    """A driver whose accounts folder and project root are temporary, with
    KAGGLE_API_TOKEN restored after the test."""

    driver = _driver()
    monkeypatch.setattr(driver, "ACCOUNTS_DIR", tmp_path / "accounts")
    monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "placeholder")
    monkeypatch.delenv("KAGGLE_API_TOKEN")
    (tmp_path / "accounts").mkdir()
    return driver


@local_only
def test_driver_account_uses_its_own_token_and_local_folder(tmp_path, monkeypatch) -> None:
    import os

    driver = _account_driver(tmp_path, monkeypatch)
    assert driver._kaggle_dir() == tmp_path / "artifacts/kaggle", "the default account keeps the old folder"
    token = tmp_path / "accounts/second.token"
    token.write_text("token")
    token.chmod(0o600)
    assert driver._use_account("second") == token
    assert os.environ["KAGGLE_API_TOKEN"] == str(token)
    assert driver._kaggle_dir() == tmp_path / "artifacts/kaggle/accounts/second"
    assert driver.DRY_RUN_RECORDS == tmp_path / "artifacts/kaggle/accounts/second/dry-run-passed"


@local_only
def test_driver_account_refuses_bad_names_missing_tokens_and_open_permissions(tmp_path, monkeypatch) -> None:
    driver = _account_driver(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="not a Kaggle username"):
        driver._use_account("../second")
    with pytest.raises(RuntimeError, match="no token for second"):
        driver._use_account("second")
    token = tmp_path / "accounts/second.token"
    token.write_text("token")
    token.chmod(0o644)
    with pytest.raises(RuntimeError, match="chmod 600"):
        driver._use_account("second")
    assert driver.ACCOUNT == "", "a refused account changes nothing"


@local_only
@pytest.mark.parametrize(
    "token_user, default_user, message",
    [("second", "first", None), ("third", "first", "belongs to third"), ("second", "second", "default account")],
)
def test_driver_account_must_match_its_token_and_differ_from_the_default(
    tmp_path, monkeypatch, token_user, default_user, message
) -> None:
    import subprocess

    driver = _account_driver(tmp_path, monkeypatch)
    token = tmp_path / "accounts/second.token"
    token.write_text("token")
    token.chmod(0o600)
    driver._use_account("second")

    def fake_run(args, **kwargs):
        env = kwargs.get("env")
        user = default_user if env is not None and "KAGGLE_API_TOKEN" not in env else token_user
        return subprocess.CompletedProcess(args, 0, stdout=f"- username: {user}\n", stderr="")

    monkeypatch.setattr(driver.subprocess, "run", fake_run)
    if message is None:
        driver._check_account("second")
    else:
        with pytest.raises(RuntimeError, match=message):
            driver._check_account("second")


@local_only
def test_a_run_id_can_be_used_by_only_one_driver_at_a_time(tmp_path, monkeypatch) -> None:
    first, second = _driver(), _driver()
    for driver in (first, second):
        monkeypatch.setattr(driver, "PROJECT_ROOT", tmp_path)
    try:
        first._lock_runs([{"run_id": "run-a"}, {"run_id": "run-a"}])
        with pytest.raises(RuntimeError, match="run-a is in use by driver pid"):
            second._lock_runs([{"run_id": "run-a"}])
        second._lock_runs([{"run_id": "run-b"}])
    finally:
        for driver in (first, second):
            for handle in driver._RUN_LOCKS:
                handle.close()
    third = _driver()
    monkeypatch.setattr(third, "PROJECT_ROOT", tmp_path)
    third._lock_runs([{"run_id": "run-a"}])
    third._RUN_LOCKS[0].close()
