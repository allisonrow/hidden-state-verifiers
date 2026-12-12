"""Capture Qwen3 internal states while generating, then summarize them.

Generation already computes every state the verifier needs. The recorder keeps
those states instead of recomputing them in a later replay. Each decoding step
writes the new token's states into a small GPU staging block. Full blocks are
copied to a CPU buffer, so GPU memory does not grow with output length. After
the solution is finished and its answer span is known, the four summaries are
computed from that buffer.

The same recorder also runs during the one-token cached replay that checks the
capture path. Both paths summarize states with ``summarize_buffer`` so that any
difference comes from the states themselves, not from the summary code.

The recorder can hold several sequences that share one prompt. The batched
functions generate all of a problem's solutions together. Each solution still
draws its tokens from its own seeded random generator, so its seed keeps its
meaning. GPU kernels can round differently for different batch sizes, so a
batched solution is checked against replays and state checks that use the
same batch shape, never against a batch-of-one run.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from dls_project.run.token_positions import SummaryTokenPositions


SIGNAL_NAMES = ("block_output", "attention_output", "mlp_output")
SUMMARY_NAMES = (
    "reasoning_endpoint",
    "answer_endpoint",
    "reasoning_mean",
    "prompt_to_reasoning_delta",
)


def _first_tensor(value: Any) -> Any:
    return value[0] if isinstance(value, tuple) else value


class StateRecorder:
    """Record per-token block, attention, and MLP outputs for every layer.

    The CPU buffer ``rows`` has shape ``[row, signal, layer, token, hidden]``
    and uses the model's dtype, so recorded values are exact copies of what the
    model computed. ``buffer`` is row 0, the whole state for batch size one.
    Positions index the combined prompt-plus-output sequence.
    """

    def __init__(
        self,
        torch: Any,
        model: Any,
        capacity: int,
        *,
        staging_tokens: int = 128,
        check_reconstruction: bool = False,
        storage_path: Path | None = None,
        batch_size: int = 1,
    ) -> None:
        if capacity <= 0 or staging_tokens <= 0 or batch_size <= 0:
            raise ValueError("capacity, staging_tokens, and batch_size must be positive")
        self.torch = torch
        self.model = model
        self.layers = list(model.model.layers)
        self.layer_count = len(self.layers)
        parameter = next(model.parameters())
        self.device = parameter.device
        self.dtype = parameter.dtype
        self.hidden_size = int(model.config.hidden_size)
        self.capacity = int(capacity)
        self.staging_tokens = int(staging_tokens)
        self.check_reconstruction = check_reconstruction
        self.batch_size = int(batch_size)
        shape = (
            self.batch_size,
            len(SIGNAL_NAMES),
            self.layer_count,
            self.capacity,
            self.hidden_size,
        )
        if storage_path is None:
            self.rows = torch.empty(shape, dtype=self.dtype)
        else:
            if self.dtype != torch.float16:
                raise ValueError("disk-backed state buffers support float16 only")
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            array = np.lib.format.open_memmap(
                storage_path, mode="w+", dtype=np.float16, shape=shape
            )
            self.rows = torch.from_numpy(array)
        self.buffer = self.rows[0]
        self.staging = torch.empty(
            (
                self.batch_size,
                len(SIGNAL_NAMES),
                self.layer_count,
                self.staging_tokens,
                self.hidden_size,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        self.current: list[list[Any]] = [
            [None] * self.layer_count for _ in SIGNAL_NAMES
        ]
        self._block_input: list[Any] = [None] * self.layer_count
        self._handles: list[Any] = []
        self.reset()
        self._register()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.cursor = 0
        self.staged = 0
        self.step_tokens: int | None = None
        self.forward_calls = 0
        self.reconstruction_exact = self.torch.ones(
            (), dtype=self.torch.bool, device=self.device
        )
        self.reconstruction_max_error = self.torch.zeros(
            (), dtype=self.torch.float32, device=self.device
        )

    @property
    def length(self) -> int:
        return self.cursor + self.staged

    def finish(self) -> int:
        self._flush()
        return self.cursor

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def reconstruction_summary(self) -> dict[str, Any] | None:
        if not self.check_reconstruction:
            return None
        return {
            "exact_all_layers_and_tokens": bool(self.reconstruction_exact.item()),
            "max_absolute_error": float(self.reconstruction_max_error.item()),
        }

    # ------------------------------------------------------------------ hooks
    def _register(self) -> None:
        base = self.model.model
        self._handles.append(
            base.register_forward_pre_hook(self._base_pre_hook, with_kwargs=True)
        )
        self._handles.append(base.register_forward_hook(self._base_hook))
        for index, layer in enumerate(self.layers):
            self._handles.extend(
                [
                    layer.register_forward_pre_hook(
                        self._make_block_pre_hook(index), with_kwargs=True
                    ),
                    layer.self_attn.register_forward_hook(
                        self._make_signal_hook(1, index)
                    ),
                    layer.mlp.register_forward_hook(self._make_signal_hook(2, index)),
                    layer.register_forward_hook(self._make_block_hook(index)),
                ]
            )

    def _base_pre_hook(self, module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        tokens = kwargs.get("input_ids")
        if tokens is None and args:
            tokens = args[0]
        if tokens is None:
            tokens = kwargs.get("inputs_embeds")
        if tokens is None:
            raise ValueError("could not determine the forward-pass token count")
        if tokens.shape[0] != self.batch_size:
            raise ValueError(
                f"forward pass has batch size {tokens.shape[0]}, recorder expects {self.batch_size}"
            )
        step_tokens = int(tokens.shape[1])
        if step_tokens > 1:
            self._flush()
        if self.length + step_tokens > self.capacity:
            raise ValueError("state buffer capacity exceeded")
        self.step_tokens = step_tokens

    def _base_hook(self, module: Any, args: tuple[Any, ...], output: Any) -> None:
        if self.step_tokens == 1:
            self.staged += 1
            if self.staged == self.staging_tokens:
                self._flush()
        else:
            self.cursor += int(self.step_tokens or 0)
        self.forward_calls += 1
        self.step_tokens = None

    def _make_block_pre_hook(self, index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            value = args[0] if args else kwargs["hidden_states"]
            self._block_input[index] = value.detach()

        return hook

    def _make_signal_hook(self, signal: int, index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], output: Any) -> None:
            self.current[signal][index] = _first_tensor(output).detach()

        return hook

    def _make_block_hook(self, index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], output: Any) -> None:
            block = _first_tensor(output).detach()
            self.current[0][index] = block
            attention = self.current[1][index]
            mlp = self.current[2][index]
            if self.check_reconstruction:
                rebuilt = (self._block_input[index] + attention) + mlp
                error = (rebuilt.float() - block.float()).abs().max()
                self.reconstruction_max_error = self.torch.maximum(
                    self.reconstruction_max_error, error
                )
                self.reconstruction_exact = self.torch.logical_and(
                    self.reconstruction_exact, (rebuilt == block).all()
                )
            for signal, value in enumerate((block, attention, mlp)):
                self._record(signal, index, value)

        return hook

    def _record(self, signal: int, layer: int, value: Any) -> None:
        tokens = int(value.shape[1])
        if tokens == 1:
            self.staging[:, signal, layer, self.staged].copy_(value[:, 0])
        else:
            self.rows[:, signal, layer, self.cursor : self.cursor + tokens].copy_(value)

    def _flush(self) -> None:
        if self.staged == 0:
            return
        end = self.cursor + self.staged
        self.rows[:, :, :, self.cursor : end].copy_(self.staging[:, :, :, : self.staged])
        self.cursor = end
        self.staged = 0


def _check_positions(positions: SummaryTokenPositions, length: int) -> None:
    selected = [
        positions.reasoning_endpoint,
        positions.answer_endpoint,
        positions.prompt_last_token,
        *positions.reasoning_tokens,
    ]
    if not positions.reasoning_tokens:
        raise ValueError("reasoning_tokens cannot be empty")
    if min(selected) < 0 or max(selected) >= length:
        raise ValueError("a summary position is outside the captured sequence")


def summarize_buffer(
    torch: Any,
    buffer: Any,
    length: int,
    positions: SummaryTokenPositions,
    device: Any,
) -> np.ndarray:
    """Reduce recorded states to ``[signal, layer, summary, hidden]`` float32."""

    _check_positions(positions, length)
    signals, layers, _, hidden = buffer.shape
    index = torch.tensor(list(positions.reasoning_tokens), device=device, dtype=torch.long)
    result = np.empty((signals, layers, len(SUMMARY_NAMES), hidden), dtype=np.float32)
    for signal in range(signals):
        for layer in range(layers):
            states = buffer[signal, layer, :length].to(device)
            reasoning = states[positions.reasoning_endpoint].float()
            answer = states[positions.answer_endpoint].float()
            mean = states.index_select(0, index).float().mean(dim=0)
            delta = reasoning - states[positions.prompt_last_token].float()
            result[signal, layer] = (
                torch.stack([reasoning, answer, mean, delta], dim=0).cpu().numpy()
            )
    if not np.isfinite(result).all():
        raise ValueError("captured feature summaries contain NaN or infinity")
    return result


def buffer_digests(torch: Any, buffer: Any, length: int) -> dict[str, str]:
    """Hash the exact bits of every recorded state, one digest per signal."""

    digests = {}
    for signal, name in enumerate(SIGNAL_NAMES):
        digest = hashlib.sha256()
        for layer in range(buffer.shape[1]):
            rows = buffer[signal, layer, :length].contiguous().view(torch.int16)
            digest.update(rows.numpy().tobytes())
        digests[name] = digest.hexdigest()
    return digests


def chosen_logprobs_from_states(
    torch: Any,
    model: Any,
    buffer: Any,
    prompt_token_count: int,
    generated_token_ids: Sequence[int],
    device: Any,
) -> tuple[float, ...]:
    """Recompute each generated token's log probability from recorded states.

    Token ``i`` was chosen from the final block's state at the previous
    position. Each state is normalized and projected one token at a time, the
    same shape generation used for decoding steps.
    """

    last_layer = buffer.shape[1] - 1
    values = []
    with torch.inference_mode():
        for offset, token_id in enumerate(generated_token_ids):
            position = prompt_token_count - 1 + offset
            state = buffer[0, last_layer, position].to(device).view(1, 1, -1)
            logits = model.lm_head(model.model.norm(state))
            row = torch.log_softmax(logits[0, -1].float(), dim=-1)
            values.append(float(row[int(token_id)].item()))
    return tuple(values)


def logprob_comparison(reference: Sequence[float], actual: Sequence[float]) -> dict[str, Any]:
    if len(reference) != len(actual):
        raise ValueError("log-probability sequences have different lengths")
    if not reference:
        return {"token_count": 0, "exact": True, "max_absolute_error": 0.0}
    difference = np.abs(
        np.asarray(reference, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    )
    return {
        "token_count": len(reference),
        "exact": bool(np.array_equal(np.asarray(reference), np.asarray(actual))),
        "max_absolute_error": float(difference.max()),
    }


def generate_with_capture(
    torch: Any,
    model: Any,
    recorder: StateRecorder,
    prompt_token_ids: Sequence[int],
    generation: Mapping[str, Any],
    seed: int,
    set_seed: Any,
) -> dict[str, Any]:
    """Sample one solution while recording the state of every token.

    ``generate`` never feeds its last sampled token back into the model, so one
    extra cached forward step records the state at that final position.
    """

    device = recorder.device
    recorder.reset()
    prompt = torch.tensor([list(prompt_token_ids)], device=device, dtype=torch.long)
    attention_mask = torch.ones_like(prompt)
    set_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=prompt,
            attention_mask=attention_mask,
            do_sample=bool(generation["do_sample"]),
            temperature=float(generation["temperature"]),
            top_p=float(generation["top_p"]),
            top_k=int(generation["top_k"]),
            max_new_tokens=int(generation["max_new_tokens"]),
            return_dict_in_generate=True,
            output_logits=True,
            use_cache=True,
        )
        generated = [int(value) for value in output.sequences[0, prompt.shape[1] :].tolist()]
        if generated:
            final = torch.tensor([[generated[-1]]], device=device, dtype=torch.long)
            model(
                input_ids=final,
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
    length = recorder.finish()
    if device.type == "cuda":
        torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - started
    if len(output.logits) != len(generated):
        raise ValueError("generation did not return one raw-logit tensor per token")
    logprobs = tuple(
        float(torch.log_softmax(step[0].float(), dim=-1)[token_id].item())
        for step, token_id in zip(output.logits, generated, strict=True)
    )
    expected_length = len(prompt_token_ids) + len(generated)
    if length != expected_length:
        raise ValueError(
            f"captured {length} positions but expected {expected_length}"
        )
    peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
    del output
    return {
        "generated_token_ids": tuple(generated),
        "generation_token_logprobs": logprobs,
        "captured_length": length,
        "forward_calls": recorder.forward_calls,
        "generation_seconds": generation_seconds,
        "peak_gpu_memory_bytes": peak,
    }


def replay_with_capture(
    torch: Any,
    model: Any,
    recorder: StateRecorder,
    prompt_token_ids: Sequence[int],
    generated_token_ids: Sequence[int],
) -> dict[str, Any]:
    """Replay saved tokens one at a time with the cache, recording states.

    This repeats the computation generation performed. It also compares each
    hooked block output with Transformers' built-in hidden states.
    """

    device = recorder.device
    recorder.reset()
    layer_count = recorder.layer_count
    block_exact = torch.ones((), dtype=torch.bool, device=device)
    block_max = torch.zeros((), dtype=torch.float32, device=device)

    def compare(hidden_states: Sequence[Any]) -> None:
        nonlocal block_exact, block_max
        if hidden_states is None or len(hidden_states) != layer_count + 1:
            raise ValueError("output_hidden_states did not return embedding plus every layer")
        for index in range(layer_count):
            hooked = recorder.current[0][index]
            if index < layer_count - 1:
                hooked_reference = hooked
                built_in = hidden_states[index + 1]
            else:
                hooked_reference = model.model.norm(hooked)
                built_in = hidden_states[-1]
            error = (hooked_reference.float() - built_in.float()).abs().max()
            block_max = torch.maximum(block_max, error)
            block_exact = torch.logical_and(block_exact, (hooked_reference == built_in).all())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    logprobs: list[float] = []
    with torch.inference_mode():
        prompt = torch.tensor([list(prompt_token_ids)], device=device, dtype=torch.long)
        output = model(
            input_ids=prompt,
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
            return_dict=True,
        )
        compare(output.hidden_states)
        past = output.past_key_values
        for offset, token_id in enumerate(generated_token_ids):
            row = torch.log_softmax(output.logits[0, -1].float(), dim=-1)
            logprobs.append(float(row[int(token_id)].item()))
            del output
            step = torch.tensor([[int(token_id)]], device=device, dtype=torch.long)
            output = model(
                input_ids=step,
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
                return_dict=True,
            )
            compare(output.hidden_states)
            past = output.past_key_values
        del output, past
    length = recorder.finish()
    if device.type == "cuda":
        torch.cuda.synchronize()
    replay_seconds = time.perf_counter() - started
    expected_length = len(prompt_token_ids) + len(generated_token_ids)
    if length != expected_length:
        raise ValueError(f"replayed {length} positions but expected {expected_length}")
    peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
    return {
        "replay_token_logprobs": tuple(logprobs),
        "captured_length": length,
        "block_hook_comparison": {
            "exact_all_layers_and_tokens": bool(block_exact.item()),
            "max_absolute_error": float(block_max.item()),
        },
        "replay_seconds": replay_seconds,
        "peak_gpu_memory_bytes": peak,
    }


# --------------------------------------------------------------------- batched


class PerSolutionSampler:
    """Sample each batch row from its own seeded generator.

    Transformers applies custom logits processors before its own temperature,
    top-k, and top-p steps, so this processor applies those steps itself, in
    the same order and with the same classes, and then draws one token per row.
    It returns scores that allow only the drawn token, and generation runs in
    greedy mode, so ``generate`` keeps exactly the drawn token. It also keeps
    each drawn token's log probability under the raw model logits, which
    avoids storing a full vocabulary of logits for every step.
    """

    def __init__(self, torch: Any, generators: Sequence[Any], generation: Mapping[str, Any]) -> None:
        from transformers.generation.logits_process import (
            LogitsProcessorList,
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        if not bool(generation["do_sample"]):
            raise ValueError("the per-solution sampler requires do_sample: true")
        self.torch = torch
        self.generators = list(generators)
        warpers = []
        temperature = float(generation["temperature"])
        if temperature != 1.0:
            warpers.append(TemperatureLogitsWarper(temperature))
        top_k = int(generation["top_k"])
        if top_k != 0:
            warpers.append(TopKLogitsWarper(top_k=top_k, min_tokens_to_keep=1))
        top_p = float(generation["top_p"])
        if top_p < 1.0:
            warpers.append(TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=1))
        self.warpers = LogitsProcessorList(warpers)
        self.tokens: list[Any] = []
        self.logprobs: list[Any] = []

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        torch = self.torch
        if scores.shape[0] != len(self.generators):
            raise ValueError("sampler batch size differs from its generator count")
        raw = scores.float()
        logprobs = torch.log_softmax(raw, dim=-1)
        probs = torch.softmax(self.warpers(input_ids, raw.clone()), dim=-1)
        chosen = torch.cat(
            [
                torch.multinomial(probs[row], 1, generator=generator)
                for row, generator in enumerate(self.generators)
            ]
        )
        self.tokens.append(chosen)
        self.logprobs.append(logprobs.gather(1, chosen[:, None])[:, 0])
        allowed = torch.full_like(scores, float("-inf"))
        allowed.scatter_(1, chosen[:, None], 0.0)
        return allowed


def _row_lengths(sequences: Any, prompt_length: int, eos_ids: set[int]) -> list[int]:
    steps = int(sequences.shape[1]) - prompt_length
    lengths = []
    for row in sequences[:, prompt_length:].tolist():
        end = next((index + 1 for index, token in enumerate(row) if token in eos_ids), steps)
        lengths.append(end)
    return lengths


def generate_batch_with_capture(
    torch: Any,
    model: Any,
    recorder: StateRecorder | None,
    prompt_token_ids: Sequence[int],
    generation: Mapping[str, Any],
    seeds: Sequence[int],
    eos_ids: set[int],
) -> dict[str, Any]:
    """Sample one solution per seed for a shared prompt in one batch.

    With ``recorder`` set, states are recorded for every row, and one extra
    cached step records the final position, as in ``generate_with_capture``.
    With ``recorder`` set to ``None``, no hooks run, which gives the
    no-capture timing baseline for the same batch shape.

    Rows that finish early keep being computed, fed the pad token, until every
    row finishes. Those extra positions are recorded but are outside the row's
    length and are never summarized.
    """

    from transformers import GenerationConfig

    batch_size = len(seeds)
    if recorder is not None and recorder.batch_size != batch_size:
        raise ValueError("recorder batch size differs from the number of seeds")
    device = next(model.parameters()).device
    pad_token_id = model.generation_config.pad_token_id
    if pad_token_id is None:
        pad_token_id = min(eos_ids)
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=int(generation["max_new_tokens"]),
        eos_token_id=sorted(eos_ids),
        pad_token_id=int(pad_token_id),
        bos_token_id=model.generation_config.bos_token_id,
        return_dict_in_generate=True,
        use_cache=True,
    )
    generators = [
        torch.Generator(device=device).manual_seed(int(seed)) for seed in seeds
    ]
    sampler = PerSolutionSampler(torch, generators, generation)
    prompt = torch.tensor([list(prompt_token_ids)] * batch_size, device=device, dtype=torch.long)
    if recorder is not None:
        recorder.reset()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            generation_config=config,
            logits_processor=[sampler],
        )
        sequences = output.sequences
        if recorder is not None:
            model(
                input_ids=sequences[:, -1:],
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
    length = recorder.finish() if recorder is not None else None
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    prompt_length = len(prompt_token_ids)
    steps = int(sequences.shape[1]) - prompt_length
    if len(sampler.tokens) != steps:
        raise ValueError("the sampler did not run once per generated position")
    if recorder is not None and length != prompt_length + steps:
        raise ValueError(f"captured {length} positions but expected {prompt_length + steps}")
    drawn = torch.stack(sampler.tokens, dim=1).tolist()
    logprobs = torch.stack(sampler.logprobs, dim=1).tolist()
    generated = sequences[:, prompt_length:].tolist()
    lengths = _row_lengths(sequences, prompt_length, eos_ids)
    rows = []
    for row in range(batch_size):
        tokens = generated[row][: lengths[row]]
        if tokens != drawn[row][: lengths[row]]:
            raise ValueError("generate kept a token the sampler did not draw")
        rows.append(
            {
                "generated_token_ids": tuple(int(value) for value in tokens),
                "generation_token_logprobs": tuple(float(value) for value in logprobs[row][: lengths[row]]),
                "captured_length": prompt_length + lengths[row],
            }
        )
    peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
    del output
    return {
        "rows": rows,
        "padded_token_ids": tuple(tuple(int(value) for value in row) for row in generated),
        "pad_token_id": int(pad_token_id),
        "batch_steps": steps,
        "forward_calls": recorder.forward_calls if recorder is not None else None,
        "batch_generation_seconds": seconds,
        "peak_gpu_memory_bytes": peak,
    }


def chosen_logprobs_from_states_batch(
    torch: Any,
    model: Any,
    rows: Any,
    prompt_token_count: int,
    padded_token_ids: Sequence[Sequence[int]],
    lengths: Sequence[int],
    device: Any,
) -> list[tuple[float, ...]]:
    """Recompute generation log probabilities from a batch's recorded states.

    Each step projects all rows together as a ``[batch, 1, hidden]`` tensor,
    the shape generation used, because a different shape can round
    differently.
    """

    batch_size = len(padded_token_ids)
    steps = len(padded_token_ids[0])
    last_layer = rows.shape[2] - 1
    start = prompt_token_count - 1
    with torch.inference_mode():
        states = rows[:batch_size, 0, last_layer, start : start + steps].to(device)
        tokens = torch.tensor([list(row) for row in padded_token_ids], device=device, dtype=torch.long)
        values = []
        for step in range(steps):
            state = states[:, step : step + 1].contiguous()
            logits = model.lm_head(model.model.norm(state))
            row = torch.log_softmax(logits[:, -1].float(), dim=-1)
            values.append(row.gather(1, tokens[:, step : step + 1])[:, 0])
        table = torch.stack(values, dim=1).tolist()
    return [tuple(float(value) for value in table[row][: lengths[row]]) for row in range(batch_size)]


def replay_batch_with_capture(
    torch: Any,
    model: Any,
    recorder: StateRecorder,
    prompt_token_ids: Sequence[int],
    padded_token_ids: Sequence[Sequence[int]],
    lengths: Sequence[int],
) -> dict[str, Any]:
    """Replay a batch one token at a time with the cache, recording states.

    Every row is fed exactly what generation fed it, including pad tokens
    after it finished, so the batch has the shape generation had.
    """

    device = recorder.device
    batch_size = len(padded_token_ids)
    if recorder.batch_size != batch_size:
        raise ValueError("recorder batch size differs from the replayed batch")
    recorder.reset()
    layer_count = recorder.layer_count
    block_exact = torch.ones((), dtype=torch.bool, device=device)
    block_max = torch.zeros((), dtype=torch.float32, device=device)

    def compare(hidden_states: Sequence[Any]) -> None:
        nonlocal block_exact, block_max
        if hidden_states is None or len(hidden_states) != layer_count + 1:
            raise ValueError("output_hidden_states did not return embedding plus every layer")
        for index in range(layer_count):
            hooked = recorder.current[0][index]
            if index < layer_count - 1:
                hooked_reference = hooked
                built_in = hidden_states[index + 1]
            else:
                hooked_reference = model.model.norm(hooked)
                built_in = hidden_states[-1]
            error = (hooked_reference.float() - built_in.float()).abs().max()
            block_max = torch.maximum(block_max, error)
            block_exact = torch.logical_and(block_exact, (hooked_reference == built_in).all())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    tokens = torch.tensor([list(row) for row in padded_token_ids], device=device, dtype=torch.long)
    steps = int(tokens.shape[1])
    values = []
    with torch.inference_mode():
        prompt = torch.tensor([list(prompt_token_ids)] * batch_size, device=device, dtype=torch.long)
        output = model(
            input_ids=prompt,
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
            return_dict=True,
        )
        compare(output.hidden_states)
        past = output.past_key_values
        for step in range(steps):
            row = torch.log_softmax(output.logits[:, -1].float(), dim=-1)
            values.append(row.gather(1, tokens[:, step : step + 1])[:, 0])
            del output
            output = model(
                input_ids=tokens[:, step : step + 1],
                past_key_values=past,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
                return_dict=True,
            )
            compare(output.hidden_states)
            past = output.past_key_values
        del output, past
    length = recorder.finish()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    if length != len(prompt_token_ids) + steps:
        raise ValueError(f"replayed {length} positions but expected {len(prompt_token_ids) + steps}")
    table = torch.stack(values, dim=1).tolist()
    peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
    return {
        "replay_token_logprobs": [
            tuple(float(value) for value in table[row][: lengths[row]]) for row in range(batch_size)
        ],
        "block_hook_comparison": {
            "exact_all_layers_and_tokens": bool(block_exact.item()),
            "max_absolute_error": float(block_max.item()),
        },
        "replay_seconds": seconds,
        "peak_gpu_memory_bytes": peak,
    }


# ------------------------------------------------------------- summaries only


class SummaryRecorder:
    """Compute the four summaries inside the hooks of one full-sequence pass.

    For the separate state pass, the summary positions are known before the
    forward pass, so each layer's states can be reduced on the GPU as soon as
    they are computed. Nothing per-token is copied to the CPU, which keeps
    long sequences within RAM. The arithmetic is the same as in
    ``summarize_buffer``, applied to the same model-dtype values, so the
    results are identical. It also keeps the final block's states at the
    generated positions for the log-probability check.
    """

    def __init__(self, torch: Any, model: Any, *, check_reconstruction: bool = False) -> None:
        self.torch = torch
        self.model = model
        self.layers = list(model.model.layers)
        self.layer_count = len(self.layers)
        parameter = next(model.parameters())
        self.device = parameter.device
        self.dtype = parameter.dtype
        self.hidden_size = int(model.config.hidden_size)
        self.check_reconstruction = check_reconstruction
        self.current: list[list[Any]] = [[None] * self.layer_count for _ in SIGNAL_NAMES]
        self._block_input: list[Any] = [None] * self.layer_count
        self._handles: list[Any] = []
        self.positions: SummaryTokenPositions | None = None
        self._register()

    def prepare(self, positions: SummaryTokenPositions, length: int, final_start: int, final_end: int) -> None:
        torch = self.torch
        _check_positions(positions, length)
        self.positions = positions
        self.length = length
        self._index = torch.tensor(list(positions.reasoning_tokens), device=self.device, dtype=torch.long)
        self.summaries = torch.empty(
            (len(SIGNAL_NAMES), self.layer_count, len(SUMMARY_NAMES), self.hidden_size),
            dtype=torch.float32,
            device=self.device,
        )
        self._final_range = (final_start, final_end)
        self.final_states = None
        self.reconstruction_exact = torch.ones((), dtype=torch.bool, device=self.device)
        self.reconstruction_max_error = torch.zeros((), dtype=torch.float32, device=self.device)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def reconstruction_summary(self) -> dict[str, Any] | None:
        if not self.check_reconstruction:
            return None
        return {
            "exact_all_layers_and_tokens": bool(self.reconstruction_exact.item()),
            "max_absolute_error": float(self.reconstruction_max_error.item()),
        }

    def result(self) -> np.ndarray:
        values = self.summaries.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("feature summaries contain NaN or infinity")
        return values

    def _register(self) -> None:
        for index, layer in enumerate(self.layers):
            self._handles.extend(
                [
                    layer.register_forward_pre_hook(self._make_block_pre_hook(index), with_kwargs=True),
                    layer.self_attn.register_forward_hook(self._make_signal_hook(1, index)),
                    layer.mlp.register_forward_hook(self._make_signal_hook(2, index)),
                    layer.register_forward_hook(self._make_block_hook(index)),
                ]
            )

    def _make_block_pre_hook(self, index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if self.check_reconstruction:
                value = args[0] if args else kwargs["hidden_states"]
                self._block_input[index] = value.detach()

        return hook

    def _make_signal_hook(self, signal: int, index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], output: Any) -> None:
            self.current[signal][index] = _first_tensor(output).detach()

        return hook

    def _make_block_hook(self, index: int) -> Any:
        def hook(module: Any, args: tuple[Any, ...], output: Any) -> None:
            if self.positions is None:
                raise ValueError("prepare() must be called before the forward pass")
            block = _first_tensor(output).detach()
            attention = self.current[1][index]
            mlp = self.current[2][index]
            if block.shape[0] != 1 or block.shape[1] != self.length:
                raise ValueError("the summary pass expects one full sequence")
            if self.check_reconstruction:
                rebuilt = (self._block_input[index] + attention) + mlp
                error = (rebuilt.float() - block.float()).abs().max()
                self.reconstruction_max_error = self.torch.maximum(self.reconstruction_max_error, error)
                self.reconstruction_exact = self.torch.logical_and(
                    self.reconstruction_exact, (rebuilt == block).all()
                )
                self._block_input[index] = None
            positions = self.positions
            for signal, value in enumerate((block, attention, mlp)):
                states = value[0]
                reasoning = states[positions.reasoning_endpoint].float()
                answer = states[positions.answer_endpoint].float()
                mean = states.index_select(0, self._index).float().mean(dim=0)
                delta = reasoning - states[positions.prompt_last_token].float()
                self.summaries[signal, index] = self.torch.stack([reasoning, answer, mean, delta], dim=0)
            if index == self.layer_count - 1:
                start, end = self._final_range
                self.final_states = block[0, start:end].clone()
            self.current[1][index] = None
            self.current[2][index] = None

        return hook
