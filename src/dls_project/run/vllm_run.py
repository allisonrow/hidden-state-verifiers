"""Generate with vLLM, then read states in one hooked pass per solution.

This is the separate-pass state method. vLLM generates many sequences at once,
which a T4 needs for useful throughput, but it does not expose internal states.
States are therefore read afterward: one full-sequence forward pass of the
Hugging Face model over the prompt plus the generated tokens, with the same
hooks and summaries as the capture path.

In the Stage 1 smokes, features from one full-sequence pass differed from
states captured during generation by a median 0.2 percent relative and at most
1.1 percent, with cosine similarity of at least 0.99995. The two engines also
compute log probabilities with different kernels, so the state log-probability
check reports the size of the difference instead of requiring equality.

A config selects this method with ``capture.method: separate_pass`` and
``capture.generator: vllm``. Outputs use the capture path's formats:

- ``vllm_generate_run`` writes ``raw/part-NNNN.jsonl`` and one timing record
  per chunk in ``generation-chunks/``. A raw record's ``generation_seconds``
  is its share of its chunk's wall time, in proportion to its generated
  tokens, so sums over solutions give total GPU time.
- ``state_pass_run`` writes ``features/part-NNNN.npz``, ``features/part-NNNN.jsonl``,
  and ``capture/part-NNNN.jsonl``.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from dls_project.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dls_project.records import ProblemRecord
from dls_project.run.capture import (
    SIGNAL_NAMES,
    SUMMARY_NAMES,
    StateRecorder,
    SummaryRecorder,
    buffer_digests,
    summarize_buffer,
)
from dls_project.run.capture_run import _capture_settings, _render_prompts, _raw_record
from dls_project.run.generate import _environment, _eos_ids, validate_generation_gate
from dls_project.run.records import (
    CaptureRecord,
    FeatureRecord,
    RawGenerationRecord,
    record_sha256,
)
from dls_project.run.replay import _sha256, _token_positions, _write_npz_atomic


SEPARATE_PASS = "separate_pass"


def separate_pass_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    settings = _capture_settings(manifest)
    if settings.get("method") != SEPARATE_PASS or settings.get("generator") != "vllm":
        raise ValueError("this command requires capture.method separate_pass and generator vllm")
    if "batch_solutions" in settings:
        raise ValueError("batch_solutions applies only to capture during generation")
    return settings


def _shard_name(index: int) -> str:
    return f"part-{index:04d}"


class _GenerationConfigOnly:
    """Lets ``_eos_ids`` read stop tokens without loading model weights."""

    def __init__(self, generation_config: Any) -> None:
        self.generation_config = generation_config


def _load_tokenizer_and_stops(manifest: dict[str, Any]) -> tuple[Any, set[int]]:
    from transformers import AutoTokenizer, GenerationConfig

    model_settings = manifest["model"]
    revision = str(model_settings["revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_settings["model_id"], revision=revision, trust_remote_code=False, use_fast=True
    )
    generation_config = GenerationConfig.from_pretrained(model_settings["model_id"], revision=revision)
    return tokenizer, _eos_ids(tokenizer, _GenerationConfigOnly(generation_config))


def _engine_kwargs(manifest: dict[str, Any], settings: dict[str, Any], max_model_len: int) -> dict[str, Any]:
    engine = settings.get("vllm", {})
    model_settings = manifest["model"]
    return {
        "model": model_settings["model_id"],
        "revision": str(model_settings["revision"]),
        "tokenizer_revision": str(model_settings["revision"]),
        "dtype": str(model_settings["torch_dtype"]),
        "max_model_len": max_model_len,
        "gpu_memory_utilization": float(engine.get("gpu_memory_utilization", 0.88)),
        "tensor_parallel_size": int(engine.get("tensor_parallel_size", 1)),
        "seed": 0,
        # Sampling settings come only from the run manifest, not the model's
        # generation_config defaults.
        "generation_config": "vllm",
    }


def _default_engine(manifest: dict[str, Any], settings: dict[str, Any], max_model_len: int) -> Any:
    from vllm import LLM

    return LLM(**_engine_kwargs(manifest, settings, max_model_len))


def _sampling_params(generation: dict[str, Any], seed: int, stop_ids: set[int]) -> Any:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    return SamplingParams(
        n=1,
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        top_k=int(generation["top_k"]),
        max_tokens=int(generation["max_new_tokens"]),
        seed=int(seed),
        logprobs=0,
        stop_token_ids=sorted(stop_ids),
        detokenize=False,
        # Each engine step returns only the new tokens, which keeps the
        # driver loop cheap for long outputs.
        output_kind=RequestOutputKind.DELTA,
    )


def _delta_logprobs(completion: Any) -> list[float]:
    """Read each new token's log probability from a vLLM delta completion."""

    entries = completion.logprobs
    if entries is None or len(entries) != len(completion.token_ids):
        raise ValueError("vLLM did not return one log probability per generated token")
    values = []
    for token_id, entry in zip(completion.token_ids, entries, strict=True):
        item = entry[int(token_id)]
        values.append(float(getattr(item, "logprob", item)))
    return values


def _finish_reason(item: dict[str, Any], generated: tuple[int, ...], stop_ids: set[int], cap: int) -> str:
    """Translate vLLM's finish reason into the raw record's terms.

    vLLM reports "stop" for a stop token. It may or may not return that token
    among the generated IDs, so its stop reason decides; the decoded text and
    the summary positions do not depend on the trailing stop token.
    """

    if item["finish_reason"] == "stop":
        if (generated and generated[-1] in stop_ids) or item["stop_reason"] in stop_ids:
            return "eos_token"
        return "stopped_other"
    if item["finish_reason"] == "length" or len(generated) >= cap:
        return "max_new_tokens"
    return "stopped_other"


def _kv_cache_tokens(llm: Any) -> int | None:
    """The engine's cache capacity in tokens, when vLLM exposes it."""

    try:
        cache = llm.llm_engine.vllm_config.cache_config
        return int(cache.num_gpu_blocks) * int(cache.block_size)
    except Exception:
        return None


def expected_length_rank(problem: ProblemRecord) -> float:
    """A 0-to-1 guess at how long a problem's solutions run.

    Only the order of work depends on it, so the longest generations start
    first and overlap with short ones instead of trailing at the end. It
    never changes what a solution contains.
    """

    if problem.domain == "math":
        return ((problem.difficulty or 1) - 1) / 4
    houses = problem.num_houses or 2
    attributes = len(problem.answer_columns) or 2
    return ((houses - 2) * 5 + (attributes - 2)) / 24


def _first_chunk(
    order: list[int], manifest: dict[str, Any], problems: dict[str, ProblemRecord], count: int
) -> list[int]:
    """The problems generated and checked before the rest of a run.

    The shortest expected ZebraLogic problem and the longest expected MATH
    problem, so the check covers both domains and a long sequence, which is
    where the state pass is most likely to run out of GPU memory. Any further
    places go to the shortest remaining problems.
    """

    if count <= 0:
        return []
    domain = {index: problems[str(manifest["problems"][index]["problem_id"])].domain for index in order}
    picks = []
    shortest_zebra = [index for index in reversed(order) if domain[index] == "zebra"]
    longest_math = [index for index in order if domain[index] == "math"]
    if shortest_zebra:
        picks.append(shortest_zebra[0])
    if longest_math and len(picks) < count:
        picks.append(longest_math[0])
    for index in reversed(order):
        if len(picks) >= count:
            break
        if index not in picks:
            picks.append(index)
    return picks


def _work_order(manifest: dict[str, Any], problems: dict[str, ProblemRecord]) -> list[int]:
    """Problem indices, longest expected first, ties in frozen order."""

    indices = list(range(len(manifest["problems"])))
    return sorted(
        indices,
        key=lambda index: (-expected_length_rank(problems[str(manifest["problems"][index]["problem_id"])]), index),
    )


def shard_generated(output_dir: Path, name: str, skip_shards: frozenset[str] | set[str]) -> bool:
    """Whether generation treats a problem's shard as done: it is in the
    skip list, or its raw shard exists (restored from a carryover, or written
    earlier in this session). Done shards are never generated again."""

    return name in skip_shards or (output_dir / "raw" / f"{name}.jsonl").exists()


def shards_to_generate(output_dir: Path, problem_count: int, skip_shards: frozenset[str] | set[str]) -> list[str]:
    """Every shard generation would still write, across all groups and the
    first chunk, which together cover every problem."""

    names = (_shard_name(index) for index in range(problem_count))
    return [name for name in names if not shard_generated(output_dir, name, skip_shards)]


@dataclass
class StreamJob:
    """One run in a generation stream: its own config, gate, output folder,
    and finished shards."""

    config_path: Path
    problem_path: Path
    frozen_manifest_path: Path
    preflight_dir: Path
    output_dir: Path
    skip_shards: frozenset[str] = frozenset()


@dataclass
class _Plan:
    """A run's share of the work, with its prompts and running totals."""

    manifest: dict[str, Any]
    problems: dict[str, ProblemRecord]
    prompts: dict[str, Any]
    output_dir: Path
    queue: list[int]
    already: list[int]
    first_chunk: list[int]
    specs_by_problem: dict[int, list[dict[str, Any]]]
    written: list[str] = field(default_factory=list)
    tokens: int = 0
    engine_seconds: float = 0.0
    first_chunk_pending: set[int] = field(default_factory=set)
    first_chunk_tokens: int = 0
    stop_token_not_returned: int = 0

    @property
    def total(self) -> int:
        return len(self.manifest["problems"])

    def status(self, stopped: bool) -> dict[str, Any]:
        return _status(
            self.manifest, self.total, [_shard_name(i) for i in self.already] + self.written, self.written, stopped
        )


def _engine_identity(manifest: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """What must match for runs to share one engine: the model, the engine
    settings, and the sampling settings except the seed base."""

    kwargs = _engine_kwargs(manifest, settings, 0)
    kwargs.pop("max_model_len")
    engine = settings.get("vllm", {})
    generation = {key: value for key, value in manifest["generation"].items() if key != "seed_base"}
    return {
        "engine": kwargs,
        "max_in_flight": int(engine.get("max_in_flight", 256)),
        "finish_grace_seconds": float(engine.get("finish_grace_seconds", 1800)),
        "thinking": bool(manifest["model"]["thinking"]),
        "generation": generation,
    }


def _plan(
    job: StreamJob,
    manifest: dict[str, Any],
    tokenizer: Any,
    first_chunk_only: bool,
    group: tuple[int, int],
) -> _Plan:
    settings = separate_pass_settings(manifest)
    problems = {
        problem.problem_id: problem
        for problem in (ProblemRecord.from_dict(row) for row in read_jsonl(job.problem_path))
    }
    prompts = _render_prompts(tokenizer, manifest, problems, bool(manifest["model"]["thinking"]))
    first_count = int(settings.get("vllm", {}).get("first_chunk_problems", 0))
    order = _work_order(manifest, problems)
    first_chunk = _first_chunk(order, manifest, problems, first_count)
    if first_chunk_only:
        mine = first_chunk
    else:
        member, members = group
        rest = [index for index in order if index not in first_chunk]
        mine = rest[member::members] + (first_chunk if member == 0 else [])

    def done(index: int) -> bool:
        return shard_generated(job.output_dir, _shard_name(index), job.skip_shards)

    queue = [index for index in mine if not done(index)]
    already = [index for index in mine if done(index)]
    if first_chunk_only:
        # Always name the first chunk's shards, even when they already exist
        # from an earlier session, so the session can always check them.
        write_json_atomic(
            job.output_dir / "generation-progress" / "first-chunk-shards.json",
            {
                "shards": [_shard_name(i) for i in first_chunk],
                "solutions": sum(
                    1 for row in manifest["solutions"]
                    for i in first_chunk if row["problem_id"] == manifest["problems"][i]["problem_id"]
                ),
            },
        )
    specs_by_problem = {
        index: [
            row for row in manifest["solutions"]
            if row["problem_id"] == manifest["problems"][index]["problem_id"]
        ]
        for index in queue
    }
    return _Plan(
        manifest=manifest, problems=problems, prompts=prompts, output_dir=job.output_dir, queue=queue,
        already=already, first_chunk=first_chunk, specs_by_problem=specs_by_problem,
        first_chunk_pending={index for index in first_chunk if index in queue},
    )


def vllm_generate_run(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    output_dir: Path,
    *,
    time_budget_seconds: float | None = None,
    abort_after_seconds: float | None = None,
    skip_shards: frozenset[str] = frozenset(),
    first_chunk_only: bool = False,
    group: tuple[int, int] = (0, 1),
    pause_file: Path | None = None,
    engine_factory: Callable[..., Any] | None = None,
    sampling_factory: Callable[..., Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate planned solutions with vLLM, keeping the engine full.

    Requests are fed to the engine continuously, longest expected problems
    first, and each problem's raw shard is written as soon as its solutions
    finish. ``first_chunk_only`` generates only the first chunk (see
    ``_first_chunk``), so a session can check it before the rest. ``group=(k, n)`` takes every n-th problem
    of the work order starting at k, so n engines on n GPUs split a run
    without overlap; the split depends only on the manifest. When the time
    budget runs out, or ``pause_file`` exists, no new problems start and the
    ones in progress finish, so every written shard is complete. Unfinished
    solutions are dropped ``finish_grace_seconds`` after the budget, or at
    ``abort_after_seconds`` if that is sooner, and the process exits normally;
    their problems are generated in a later session.

    All of a problem's candidates are submitted to the engine together, each
    with its own seed, and run in continuous batches with other problems'.
    Batch composition can change floating-point rounding, so the same seed
    does not guarantee the same tokens in a different job; candidates are
    generated once and never regenerated.

    Each solution's ``generation_seconds`` is its share of engine time: every
    engine step's wall time is divided among the requests by the tokens each
    produced in that step. The factories let tests supply a stand-in engine.
    """

    result = _generate(
        [StreamJob(config_path, problem_path, frozen_manifest_path, preflight_dir, output_dir, skip_shards)],
        time_budget_seconds=time_budget_seconds, abort_after_seconds=abort_after_seconds,
        first_chunk_only=first_chunk_only, group=group, pause_file=pause_file,
        engine_factory=engine_factory, sampling_factory=sampling_factory, environment=environment,
    )
    return result["runs"][0]


def vllm_generate_stream(
    jobs: Sequence[StreamJob],
    *,
    time_budget_seconds: float | None = None,
    abort_after_seconds: float | None = None,
    group: tuple[int, int] = (0, 1),
    pause_file: Path | None = None,
    engine_factory: Callable[..., Any] | None = None,
    sampling_factory: Callable[..., Any] | None = None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate several runs in order on one engine, as if they were one run.

    Each run keeps its own manifest, seeds, solution IDs, gate, and output
    folder, and its raw shards are written exactly as ``vllm_generate_run``
    writes them. The runs share an engine, so a run's last long solutions run
    alongside the next run's first ones instead of alone, and the engine
    starts once. Problems are queued run by run, each run in its own work
    order and with its own ``group`` share, so runs finish in order. The runs
    must use the same model, engine settings, and sampling settings apart
    from the seed base. There is no first chunk: a session checks the first
    run's first chunk with ``vllm_generate_run`` before the stream starts.
    """

    return _generate(
        list(jobs), time_budget_seconds=time_budget_seconds, abort_after_seconds=abort_after_seconds,
        first_chunk_only=False, group=group, pause_file=pause_file, engine_factory=engine_factory,
        sampling_factory=sampling_factory, environment=environment,
    )


def _generate(
    jobs: list[StreamJob],
    *,
    time_budget_seconds: float | None,
    abort_after_seconds: float | None,
    first_chunk_only: bool,
    group: tuple[int, int],
    pause_file: Path | None,
    engine_factory: Callable[..., Any] | None,
    sampling_factory: Callable[..., Any] | None,
    environment: dict[str, Any] | None,
) -> dict[str, Any]:
    if not jobs:
        raise ValueError("a stream needs at least one run")
    run_started = time.perf_counter()
    manifests = [
        validate_generation_gate(job.config_path, job.problem_path, job.frozen_manifest_path, job.preflight_dir)
        for job in jobs
    ]
    run_ids = [manifest["run_id"] for manifest in manifests]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError(f"a stream lists a run twice: {run_ids}")
    settings_list = [separate_pass_settings(manifest) for manifest in manifests]
    identity = _engine_identity(manifests[0], settings_list[0])
    for manifest, settings in zip(manifests[1:], settings_list[1:]):
        if _engine_identity(manifest, settings) != identity:
            raise ValueError(f"{manifest['run_id']} cannot share an engine with {run_ids[0]}: its model, "
                             "engine, or sampling settings differ")
    tokenizer, stop_ids = _load_tokenizer_and_stops(manifests[0])
    plans = [_plan(job, manifest, tokenizer, first_chunk_only, group) for job, manifest in zip(jobs, manifests)]
    solution_ids = [str(row["solution_id"]) for plan in plans for rows in plan.specs_by_problem.values() for row in rows]
    if len(set(solution_ids)) != len(solution_ids):
        raise ValueError("solution IDs repeat across the stream's runs")
    if not any(plan.queue for plan in plans):
        return {"runs": [plan.status(False) for plan in plans], "stopped_for_time_budget": False,
                "stopped_for_pause": False, "generated_tokens": 0}

    max_model_len = max(
        max(len(ids) for _, _, ids in plan.prompts.values()) + int(plan.manifest["generation"]["max_new_tokens"])
        for plan in plans
    )
    llm = (engine_factory or _default_engine)(manifests[0], settings_list[0], max_model_len)
    engine = getattr(llm, "llm_engine", llm)
    make_params = sampling_factory or _sampling_params
    if environment is None:
        import torch

        environment = _environment(torch)
        try:
            import vllm

            environment = {**environment, "vllm": vllm.__version__}
        except ImportError:
            pass

    engine_settings = settings_list[0].get("vllm", {})
    max_in_flight = identity["max_in_flight"]
    grace = identity["finish_grace_seconds"]
    abort_at = None if time_budget_seconds is None else time_budget_seconds + grace
    if abort_after_seconds is not None:
        abort_at = abort_after_seconds if abort_at is None else min(abort_at, abort_after_seconds)
    state: dict[str, dict[str, Any]] = {}
    remaining_by_problem: dict[tuple[int, int], int] = {}
    stopped_for_budget = False
    stopped_for_pause = False
    unattributed = 0.0
    engine_seconds = 0.0
    tokens_total = 0
    loop_started = time.perf_counter()

    def add_problem(number: int, index: int) -> None:
        plan = plans[number]
        prompt_ids = plan.prompts[str(plan.manifest["problems"][index]["problem_id"])][2]
        remaining_by_problem[(number, index)] = len(plan.specs_by_problem[index])
        for spec in plan.specs_by_problem[index]:
            request_id = str(spec["solution_id"])
            engine.add_request(
                request_id, {"prompt_token_ids": list(prompt_ids)},
                make_params(plan.manifest["generation"], int(spec["seed"]), stop_ids),
            )
            state[request_id] = {
                "plan": number, "index": index, "tokens": [], "logprobs": [], "seconds": 0.0,
                "finish_reason": None, "stop_reason": None,
            }

    def write_problem(number: int, index: int) -> None:
        plan = plans[number]
        manifest = plan.manifest
        generation = manifest["generation"]
        problem = plan.problems[str(manifest["problems"][index]["problem_id"])]
        user_prompt, formatted_prompt, prompt_ids = plan.prompts[problem.problem_id]
        records = []
        for spec in plan.specs_by_problem[index]:
            item = state.pop(str(spec["solution_id"]))
            generated = tuple(item["tokens"])
            result = {
                "generated_token_ids": generated,
                "generation_token_logprobs": tuple(item["logprobs"]),
                "generation_seconds": item["seconds"],
                "peak_gpu_memory_bytes": None,
                "finish_reason": _finish_reason(item, generated, stop_ids, int(generation["max_new_tokens"])),
            }
            if (
                item["finish_reason"] == "stop"
                and (not generated or generated[-1] not in stop_ids)
                and item["stop_reason"] in stop_ids
            ):
                plan.stop_token_not_returned += 1
            raw, _ = _raw_record(
                spec, result, manifest, problem, user_prompt, formatted_prompt,
                prompt_ids, stop_ids, environment, tokenizer,
            )
            records.append(raw)
        write_jsonl_atomic(plan.output_dir / "raw" / f"{_shard_name(index)}.jsonl", (r.to_dict() for r in records))
        plan.written.append(_shard_name(index))
        label = f"{manifest['run_id']} " if len(plans) > 1 else ""
        print(
            f"Generated {label}{_shard_name(index)}: {sum(len(r.generated_token_ids) for r in records)} tokens "
            f"for {len(records)} solutions",
            flush=True,
        )
        if index in plan.first_chunk_pending:
            plan.first_chunk_tokens += sum(len(r.generated_token_ids) for r in records)
            plan.first_chunk_pending.discard(index)
            if not plan.first_chunk_pending:
                seconds = time.perf_counter() - loop_started
                write_json_atomic(
                    plan.output_dir / "generation-progress" / "first-chunk.json",
                    {
                        "shards": [_shard_name(i) for i in plan.first_chunk],
                        "generated_tokens": plan.first_chunk_tokens,
                        "wall_seconds": seconds,
                        "tokens_per_second": plan.first_chunk_tokens / seconds if seconds > 0 else None,
                    },
                )

    pending = [(number, index) for number, plan in enumerate(plans) for index in plan.queue]
    while pending or state:
        elapsed = time.perf_counter() - run_started
        if pending and (
            (time_budget_seconds is not None and elapsed >= time_budget_seconds)
            or (abort_at is not None and elapsed >= abort_at)
        ):
            stopped_for_budget = True
            pending = []
        if pause_file is not None and pending and pause_file.exists():
            # A session-level pause (Drive failing or output near Kaggle's
            # limit): finish what is in flight, start nothing new.
            stopped_for_pause = True
            pending = []
        while pending and len(state) < max_in_flight:
            add_problem(*pending.pop(0))
        if not state:
            break
        if abort_at is not None and elapsed >= abort_at:
            # Past the grace period or the hard stop: drop unfinished solutions
            # rather than overrun the session. Their problems are generated
            # next time.
            engine.abort_request(list(state))
            stopped_for_budget = True
            break
        step_started = time.perf_counter()
        outputs = engine.step()
        step_seconds = time.perf_counter() - step_started
        engine_seconds += step_seconds
        unattributed += step_seconds
        new_tokens: dict[str, int] = {}
        finished: list[str] = []
        for output in outputs:
            item = state.get(output.request_id)
            if item is None:
                continue
            completion = output.outputs[0]
            item["tokens"].extend(int(value) for value in completion.token_ids)
            item["logprobs"].extend(_delta_logprobs(completion))
            new_tokens[output.request_id] = new_tokens.get(output.request_id, 0) + len(completion.token_ids)
            if output.finished:
                item["finish_reason"] = completion.finish_reason
                item["stop_reason"] = getattr(completion, "stop_reason", None)
                finished.append(output.request_id)
        produced = sum(new_tokens.values())
        if produced:
            for request_id, count in new_tokens.items():
                share = unattributed * count / produced
                item = state[request_id]
                item["seconds"] += share
                plans[item["plan"]].tokens += count
                plans[item["plan"]].engine_seconds += share
            tokens_total += produced
            unattributed = 0.0
        for request_id in finished:
            number, index = state[request_id]["plan"], state[request_id]["index"]
            remaining_by_problem[(number, index)] -= 1
            if remaining_by_problem[(number, index)] == 0:
                write_problem(number, index)
    summary_name = "first-chunk" if first_chunk_only else f"group-{group[0]}-of-{group[1]}"
    wall_seconds = time.perf_counter() - run_started
    for plan in plans:
        if not plan.queue:
            continue
        summary = {
            "schema_version": 1,
            "run_id": plan.manifest["run_id"],
            "group": list(group),
            "first_chunk_only": first_chunk_only,
            "written_shards": plan.written,
            "generated_tokens": plan.tokens if len(plans) > 1 else tokens_total,
            "engine_seconds": plan.engine_seconds if len(plans) > 1 else engine_seconds,
            "wall_seconds": wall_seconds,
            "stopped_for_time_budget": stopped_for_budget,
            "stopped_for_pause": stopped_for_pause,
            "stop_token_not_returned": plan.stop_token_not_returned,
            "kv_cache_tokens": _kv_cache_tokens(llm),
            "engine_settings": dict(engine_settings),
            "environment": environment,
        }
        seconds = summary["engine_seconds"]
        summary["tokens_per_second"] = summary["generated_tokens"] / seconds if seconds > 0 else None
        if len(plans) > 1:
            # In a stream, a run's tokens and engine seconds are its share of
            # the shared engine's steps; the stream's totals are kept alongside.
            summary["stream"] = {
                "runs": run_ids, "generated_tokens": tokens_total, "engine_seconds": engine_seconds,
                "tokens_per_second": tokens_total / engine_seconds if engine_seconds > 0 else None,
            }
        write_json_atomic(plan.output_dir / "generation-summaries" / f"{summary_name}.json", summary)
    runs = []
    for plan in plans:
        status = plan.status(stopped_for_budget)
        status["stopped_for_pause"] = stopped_for_pause
        runs.append(status)
    return {
        "runs": runs,
        "stopped_for_time_budget": stopped_for_budget,
        "stopped_for_pause": stopped_for_pause,
        "generated_tokens": tokens_total,
        "engine_seconds": engine_seconds,
        "wall_seconds": wall_seconds,
        "tokens_per_second": tokens_total / engine_seconds if engine_seconds > 0 else None,
    }


def stream_check(config_paths: Sequence[Path]) -> dict[str, Any]:
    """Without a GPU: whether these runs can share one engine in a stream,
    and that no solution ID repeats across them."""

    from dls_project.run.preflight import frozen_inputs_for, prepare_smoke_manifest

    runs = []
    identities = []
    solution_ids: list[str] = []
    for config in config_paths:
        inputs = frozen_inputs_for(Path(config))
        if inputs is None:
            raise ValueError(f"{config} names no frozen inputs")
        manifest = prepare_smoke_manifest(Path(config), inputs[0], inputs[1])
        identities.append(_engine_identity(manifest, separate_pass_settings(manifest)))
        solution_ids.extend(str(row["solution_id"]) for row in manifest["solutions"])
        runs.append({"config": str(config), "run_id": manifest["run_id"], "solutions": len(manifest["solutions"])})
    problems = []
    if any(identity != identities[0] for identity in identities[1:]):
        problems.append("the runs differ in model, engine, or sampling settings")
    if len(set(solution_ids)) != len(solution_ids):
        problems.append("solution IDs repeat across the runs")
    if len({run["run_id"] for run in runs}) != len(runs):
        problems.append("a run is listed twice")
    return {"runs": runs, "engine": identities[0] if identities else None, "problems": problems,
            "passed": bool(runs) and not problems}


def _status(
    manifest: dict[str, Any], total: int, completed: list[str], written: list[str], stopped: bool
) -> dict[str, Any]:
    return {
        "run_id": manifest["run_id"],
        "total_problems": total,
        "completed_problems": len(set(completed)),
        "remaining_problems": total - len(set(completed)),
        "written_shards": written,
        "stopped_for_time_budget": stopped,
    }


def logprob_difference(reference: Sequence[float], actual: Sequence[float]) -> dict[str, Any]:
    if len(reference) != len(actual):
        raise ValueError("log-probability sequences have different lengths")
    if not reference:
        return {"token_count": 0, "exact": True, "max_absolute_error": 0.0, "mean_absolute_error": 0.0}
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(actual, dtype=np.float64)
    difference = np.abs(left - right)
    return {
        "token_count": len(reference),
        "exact": bool(np.array_equal(left, right)),
        "max_absolute_error": float(difference.max()),
        "mean_absolute_error": float(difference.mean()),
    }


def chosen_logprobs_from_final_states(
    torch: Any,
    model: Any,
    final_states: Any,
    generated_token_ids: Sequence[int],
    device: Any,
    chunk_tokens: int = 256,
) -> tuple[float, ...]:
    """Project final-block states, one per generated token's preceding
    position, to that token's log probability."""

    count = len(generated_token_ids)
    if int(final_states.shape[0]) != count:
        raise ValueError("final-state count differs from the generated token count")
    tokens = torch.tensor(list(generated_token_ids), dtype=torch.long, device=device)
    values = []
    with torch.inference_mode():
        for offset in range(0, count, chunk_tokens):
            end = min(offset + chunk_tokens, count)
            states = final_states[offset:end].to(device)[None]
            logits = model.lm_head(model.model.norm(states))[0].float()
            rows = torch.log_softmax(logits, dim=-1)
            values.append(rows.gather(1, tokens[offset:end, None])[:, 0])
    if not values:
        return ()
    return tuple(float(value) for value in torch.cat(values).tolist())


def chosen_logprobs_from_states_chunked(
    torch: Any,
    model: Any,
    buffer: Any,
    prompt_token_count: int,
    generated_token_ids: Sequence[int],
    device: Any,
    chunk_tokens: int = 256,
) -> tuple[float, ...]:
    """Project recorded final-block states to each generated token's log probability."""

    last_layer = buffer.shape[1] - 1
    start = prompt_token_count - 1
    states = buffer[0, last_layer, start : start + len(generated_token_ids)]
    return chosen_logprobs_from_final_states(
        torch, model, states, generated_token_ids, device, chunk_tokens
    )


def _state_pass_complete(run_dir: Path, name: str, expected_ids: list[str]) -> bool:
    paths = [
        run_dir / "features" / f"{name}.npz",
        run_dir / "features" / f"{name}.jsonl",
        run_dir / "capture" / f"{name}.jsonl",
    ]
    if not all(path.exists() for path in paths[1:]):
        return False
    if not paths[0].exists():
        # A main-study session deletes an archive only after its remote copy
        # is verified; the receipt then stands in for the local file.
        from dls_project.run.transfer import verified_archive

        hashes = {row["shard_sha256"] for row in read_jsonl(paths[1])}
        if len(hashes) != 1 or not verified_archive(run_dir, name, hashes.pop()):
            return False
    capture_ids = [row["solution_id"] for row in read_jsonl(paths[2])]
    if capture_ids != expected_ids:
        raise ValueError(f"existing capture shard has unexpected solution IDs: {paths[2]}")
    return True


def state_pass_run(
    config_path: Path,
    problem_path: Path,
    frozen_manifest_path: Path,
    preflight_dir: Path,
    run_dir: Path,
    *,
    time_budget_seconds: float | None = None,
    follow_until: Path | None = None,
    poll_seconds: float = 30.0,
    group: tuple[int, int] = (0, 1),
    only_shards: frozenset[str] | None = None,
    pause_file: Path | None = None,
    model_loader: Callable[[dict[str, Any]], tuple[Any, Any, Any]] | None = None,
) -> dict[str, Any]:
    """Read states for every raw shard that has no features yet.

    Each solution gets one forward pass over its prompt plus generated tokens,
    with no cache. With ``follow_until``, the command keeps watching for new
    raw shards while generation runs, and stops once that file exists and
    every raw shard has been read. ``group=(k, n)`` reads only shards whose
    number leaves remainder k when divided by n, so n GPUs can split the
    work without overlap. ``only_shards`` restricts the pass to named shards,
    such as the first chunk while other shards are still being written.
    """

    run_started = time.perf_counter()
    manifest = validate_generation_gate(config_path, problem_path, frozen_manifest_path, preflight_dir)
    settings = separate_pass_settings(manifest)
    if model_loader is None:
        from dls_project.run.capture_run import _load_model as model_loader
    torch, tokenizer, model = model_loader(manifest)
    eos_ids = _eos_ids(tokenizer, model)
    device = next(model.parameters()).device
    model_settings = manifest["model"]
    problems = {
        problem.problem_id: problem
        for problem in (ProblemRecord.from_dict(row) for row in read_jsonl(problem_path))
    }
    prompts = _render_prompts(tokenizer, manifest, problems, bool(model_settings["thinking"]))
    capacity = max(len(ids) for _, _, ids in prompts.values()) + int(
        manifest["generation"]["max_new_tokens"]
    )
    if settings.get("record_state_digests"):
        # Digests hash every per-token state, so they need the full buffer.
        recorder: Any = StateRecorder(
            torch,
            model,
            capacity,
            staging_tokens=int(settings.get("staging_tokens", 128)),
            check_reconstruction=bool(settings.get("check_reconstruction", False)),
        )
    else:
        recorder = SummaryRecorder(
            torch, model, check_reconstruction=bool(settings.get("check_reconstruction", False))
        )
    layer_count = recorder.layer_count
    source_dtype = str(recorder.dtype).removeprefix("torch.")
    written: list[str] = []
    stopped_for_budget = False
    seen_shards = 0
    try:
        while True:
            finished = follow_until is None or follow_until.exists()
            todo = []
            loaded = {
                path: [RawGenerationRecord.from_dict(row) for row in read_jsonl(path)]
                for path in sorted((run_dir / "raw").glob("part-*.jsonl"))
                if only_shards is None or path.stem in only_shards
            }
            if follow_until is None:
                mine = _balanced_share(loaded, group)
            else:
                mine = [path for path in loaded if int(path.stem.split("-")[1]) % group[1] == group[0]]
            seen_shards = len(mine)
            for raw_path in mine:
                raw_records = loaded[raw_path]
                if not _state_pass_complete(run_dir, raw_path.stem, [raw.solution_id for raw in raw_records]):
                    todo.append((raw_path, raw_records))
            if not todo:
                if finished:
                    break
                time.sleep(poll_seconds)
                continue
            if _read_shards(
                todo, torch, tokenizer, model, recorder, settings, model_settings, eos_ids,
                device, layer_count, source_dtype, run_dir, written,
                run_started, time_budget_seconds, pause_file,
            ):
                stopped_for_budget = True
                break
            if follow_until is None:
                break
    finally:
        recorder.remove()
    return {
        "run_id": manifest["run_id"],
        "raw_shards": seen_shards,
        "written_shards": written,
        "stopped_for_time_budget": stopped_for_budget,
    }


@contextlib.contextmanager
def linear_memory_attention(torch: Any, device: Any) -> Any:
    """Keep attention memory linear in sequence length on a T4.

    With grouped-query attention and no padding mask, Transformers asks
    PyTorch for its ``enable_gqa`` mode, which a T4 can run only with the math
    kernel. That kernel builds the full token-by-token attention matrix, so
    memory grows with the square of the length: about 7 GiB for one 1.7B
    layer at 15,000 tokens, enough to exhaust a T4. Here the key and value
    heads are repeated instead, and PyTorch
    is restricted to its memory-efficient kernel, which supports a T4 and
    causal attention. If that kernel cannot run, the forward pass raises
    instead of falling back to the quadratic one. Outside CUDA this does
    nothing.
    """

    if getattr(device, "type", None) != "cuda":
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import transformers.integrations.sdpa_attention as sdpa

    original = sdpa.use_gqa_in_sdpa
    sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False
    try:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            yield
    finally:
        sdpa.use_gqa_in_sdpa = original


def _shard_tokens(records: list[RawGenerationRecord]) -> int:
    return sum(len(raw.prompt_token_ids) + len(raw.generated_token_ids) for raw in records)


def _balanced_share(loaded: dict[Path, list[RawGenerationRecord]], group: tuple[int, int]) -> list[Path]:
    """This worker's shards, longest first, with all shards split by tokens.

    Every shard present is assigned, finished or not, so workers that start
    a few seconds apart still compute the same split. Shards go, longest
    first, to whichever worker has the fewest tokens so far.
    """

    member, members = group
    ranked = sorted(loaded, key=lambda path: (-_shard_tokens(loaded[path]), path.name))
    loads = [0] * members
    shares: list[list[Path]] = [[] for _ in range(members)]
    for path in ranked:
        target = min(range(members), key=lambda index: (loads[index], index))
        shares[target].append(path)
        loads[target] += _shard_tokens(loaded[path])
    return shares[member]


def _read_shards(
    todo: list[tuple[Path, list[RawGenerationRecord]]],
    torch: Any,
    tokenizer: Any,
    model: Any,
    recorder: Any,
    settings: dict[str, Any],
    model_settings: dict[str, Any],
    eos_ids: set[int],
    device: Any,
    layer_count: int,
    source_dtype: str,
    run_dir: Path,
    written: list[str],
    run_started: float,
    time_budget_seconds: float | None,
    pause_file: Path | None = None,
) -> bool:
    """Read states for the given shards. Returns True if the budget ran out
    or a pause was requested; a shard is never left half written."""

    for raw_path, raw_records in todo:
        name = raw_path.stem
        if time_budget_seconds is not None and time.perf_counter() - run_started >= time_budget_seconds:
            return True
        if pause_file is not None and pause_file.exists():
            return True
        arrays: dict[str, np.ndarray] = {}
        pending: list[tuple[RawGenerationRecord, str, Any]] = []
        capture_records: list[CaptureRecord] = []
        for raw in raw_records:
            sequence = list(raw.prompt_token_ids) + list(raw.generated_token_ids)
            positions = _token_positions(tokenizer, raw, eos_ids)
            prompt_count = len(raw.prompt_token_ids)
            in_forward = isinstance(recorder, SummaryRecorder)
            if in_forward:
                recorder.prepare(
                    positions, len(sequence), prompt_count - 1,
                    prompt_count - 1 + len(raw.generated_token_ids),
                )
            else:
                recorder.reset()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode(), linear_memory_attention(torch, device):
                model(
                    input_ids=torch.tensor([sequence], device=device, dtype=torch.long),
                    use_cache=False,
                    logits_to_keep=1,
                    return_dict=True,
                )
            length = len(sequence) if in_forward else recorder.finish()
            if device.type == "cuda":
                torch.cuda.synchronize()
            pass_seconds = time.perf_counter() - started
            if length != len(sequence):
                raise ValueError(f"state pass recorded {length} positions, expected {len(sequence)}")
            started = time.perf_counter()
            if in_forward:
                features = recorder.result()
            else:
                features = summarize_buffer(torch, recorder.buffer, length, positions, device)
            summary_seconds = time.perf_counter() - started
            expected_shape = (
                len(SIGNAL_NAMES),
                layer_count,
                len(SUMMARY_NAMES),
                int(model_settings["expected_hidden_size"]),
            )
            if features.shape != expected_shape:
                raise ValueError(f"feature shape {features.shape} differs from {expected_shape}")
            state_logprobs = state_seconds = None
            if settings.get("check_state_logprobs"):
                started = time.perf_counter()
                if in_forward:
                    values = chosen_logprobs_from_final_states(
                        torch, model, recorder.final_states, raw.generated_token_ids, device
                    )
                else:
                    values = chosen_logprobs_from_states_chunked(
                        torch, model, recorder.buffer, prompt_count, raw.generated_token_ids, device,
                    )
                state_seconds = time.perf_counter() - started
                state_logprobs = logprob_difference(raw.generation_token_logprobs, values)
            digests = digest_seconds = None
            if settings.get("record_state_digests"):
                started = time.perf_counter()
                digests = buffer_digests(torch, recorder.buffer, length)
                digest_seconds = time.perf_counter() - started
            shard_key = f"solution_{len(pending):04d}"
            arrays[shard_key] = features
            pending.append((raw, shard_key, positions))
            capture_records.append(
                CaptureRecord(
                    schema_version=1,
                    run_id=raw.run_id,
                    solution_id=raw.solution_id,
                    problem_id=raw.problem_id,
                    raw_record_sha256=record_sha256(raw.to_dict()),
                    token_positions=positions.to_dict(),
                    captured_length=length,
                    forward_calls=1,
                    state_logprob_comparison=state_logprobs,
                    reconstruction_check=recorder.reconstruction_summary(),
                    state_digests=digests,
                    summary_seconds=summary_seconds,
                    state_logprob_seconds=state_seconds,
                    digest_seconds=digest_seconds,
                    state_pass_seconds=pass_seconds,
                    state_pass_peak_gpu_memory_bytes=(
                        int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
                    ),
                )
            )
        feature_path = run_dir / "features" / f"{name}.npz"
        # Uncompressed: compression stalls the GPU worker about a second per
        # shard and saves only about a quarter of a small file.
        _write_npz_atomic(feature_path, arrays, compress=False)
        shard_hash = _sha256(feature_path)
        write_jsonl_atomic(
            run_dir / "features" / f"{name}.jsonl",
            (
                FeatureRecord(
                    schema_version=1,
                    run_id=raw.run_id,
                    solution_id=raw.solution_id,
                    problem_id=raw.problem_id,
                    raw_record_sha256=record_sha256(raw.to_dict()),
                    signal_names=SIGNAL_NAMES,
                    layer_numbers=tuple(range(layer_count)),
                    summary_names=SUMMARY_NAMES,
                    token_positions=positions.to_dict(),
                    source_dtype=source_dtype,
                    saved_dtype="float32",
                    array_shape=tuple(arrays[shard_key].shape),
                    shard_path=feature_path.relative_to(run_dir).as_posix(),
                    shard_key=shard_key,
                    shard_sha256=shard_hash,
                ).to_dict()
                for raw, shard_key, positions in pending
            ),
        )
        write_jsonl_atomic(
            run_dir / "capture" / f"{name}.jsonl", (record.to_dict() for record in capture_records)
        )
        written.append(name)
        # No cache clearing between shards: PyTorch reuses its cached blocks,
        # and releasing them only forces fresh allocations.
        print(f"State pass wrote {len(capture_records)} solutions: {name}", flush=True)
    return False



def vllm_dry_run(config_path: Path, problem_path: Path, frozen_manifest_path: Path) -> dict[str, Any]:
    """Check everything before the GPU that a vLLM run depends on.

    Needs no GPU. It builds the run manifest, loads the real tokenizer and stop
    tokens, renders every prompt, and asks vLLM to accept the exact engine and
    sampling settings a run would pass. It raises on the first problem.
    """

    from dls_project.run.preflight import prepare_smoke_manifest

    manifest = prepare_smoke_manifest(config_path, problem_path, frozen_manifest_path)
    settings = separate_pass_settings(manifest)
    tokenizer, stop_ids = _load_tokenizer_and_stops(manifest)
    problems = {
        problem.problem_id: problem
        for problem in (ProblemRecord.from_dict(row) for row in read_jsonl(problem_path))
    }
    prompts = _render_prompts(tokenizer, manifest, problems, bool(manifest["model"]["thinking"]))
    prompt_lengths = [len(ids) for _, _, ids in prompts.values()]
    max_model_len = max(prompt_lengths) + int(manifest["generation"]["max_new_tokens"])

    import vllm

    kwargs = _engine_kwargs(manifest, settings, max_model_len)
    vllm.EngineArgs(**kwargs)  # rejects unknown or invalid argument names
    seeds = [int(row["seed"]) for row in manifest["solutions"]]
    _sampling_params(manifest["generation"], seeds[0], stop_ids)
    engine_api = check_engine_api(vllm)
    thinking_marker = "<think>" in next(iter(prompts.values()))[1]
    return {
        "run_id": manifest["run_id"],
        "vllm": vllm.__version__,
        "problems": len(manifest["problems"]),
        "solutions": len(manifest["solutions"]),
        "unique_seeds": len(set(seeds)),
        "prompt_tokens_max": max(prompt_lengths),
        "prompt_tokens_min": min(prompt_lengths),
        "max_model_len": max_model_len,
        "stop_token_ids": sorted(stop_ids),
        "engine_kwargs": kwargs,
        "prompt_has_think_tag": thinking_marker,
        "engine_api": engine_api,
    }


def check_engine_api(vllm: Any) -> dict[str, list[str]]:
    """Confirm the engine calls the continuous feed uses exist, by name and
    argument, without starting an engine. Raises if any is missing."""

    import inspect

    engine_class = getattr(vllm, "LLMEngine", None)
    if engine_class is None:
        from vllm.engine.llm_engine import LLMEngine as engine_class
    llm_class = vllm.LLM
    found: dict[str, list[str]] = {}
    required = {
        "add_request": ["request_id", "prompt", "params"],
        "step": [],
        "abort_request": [],
    }
    for name, arguments in required.items():
        method = getattr(engine_class, name, None)
        if method is None:
            raise ValueError(f"vLLM LLMEngine has no {name}()")
        parameters = list(inspect.signature(method).parameters)
        # The feed passes these by position, right after self.
        if parameters[1 : 1 + len(arguments)] != arguments:
            raise ValueError(f"vLLM LLMEngine.{name}() arguments are {parameters}, expected {arguments} first")
        found[name] = parameters
    init_source = inspect.getsource(llm_class.__init__)
    if "self.llm_engine" not in init_source:
        raise ValueError("vLLM LLM does not set self.llm_engine")
    from vllm.sampling_params import RequestOutputKind

    found["output_kinds"] = [kind.name for kind in RequestOutputKind]
    if "DELTA" not in found["output_kinds"]:
        raise ValueError("vLLM has no DELTA output kind")
    return found
