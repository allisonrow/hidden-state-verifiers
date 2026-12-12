"""Control-verifier text features for every main-study solution.

Per solution (``docs/analysis-plan.md``):

- ``length``: generated-token count;
- ``mean_logprob``: mean generated-token log probability from generation;
- ``minilm_problem`` and ``minilm_response``: all-MiniLM-L6-v2 at a pinned
  revision, applied to the problem statement and to the full response
  (thinking included). The text is tokenized once without truncation and split
  into 254-wordpiece pieces; each piece gets ``[CLS]`` and ``[SEP]``, so every
  encoder input is at most 256 tokens and no text is dropped. Each chunk is
  mean-pooled over its tokens and L2-normalized, as the model card specifies,
  and the chunks are averaged with equal weight;
- ``qwen_prompt`` and ``qwen_generated``: the mean input-embedding row of the
  configuration's pinned Qwen checkpoint over the prompt tokens and over the
  generated tokens, excluding every ID in ``tokenizer.all_special_ids``.

Only the ``model.embed_tokens.weight`` bytes are downloaded, by HTTP range
request from the pinned safetensors shard, and they are held in memory only.
No label is read. Outputs go to ``artifacts/analysis/features/text/<run>.npz``
with a JSON sidecar of provenance. A run whose raw shards have not changed is
skipped. Usage::

    .venv/bin/python -m analysis.text_features [--runs <run-id> ...]
"""

from __future__ import annotations

import argparse
import json
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

from analysis.common import (
    ANALYSIS,
    MAIN,
    ROOT,
    check_disk_reserve,
    frozen_paths,
    read_jsonl,
    sha256_file,
    write_json,
)

MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
MINILM_INPUT_LIMIT = 256
MINILM_BATCH = 64
OUT = ANALYSIS / "features" / "text"
PILOT_ROOT = ROOT / "artifacts" / "stage2"
PILOT_PROBLEMS = ROOT / "artifacts" / "pilot" / "frozen" / "problem-list.jsonl"


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "dls-analysis"})
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def qwen_embedding_table(model_id: str, revision: str):
    """The input-embedding table, read by byte range from the pinned shard."""

    import torch

    base = f"https://huggingface.co/{model_id}/resolve/{revision}/"
    index = json.loads(_get(base + "model.safetensors.index.json"))
    shard = index["weight_map"]["model.embed_tokens.weight"]
    header_size = struct.unpack("<Q", _get(base + shard, 0, 7))[0]
    header = json.loads(_get(base + shard, 8, 8 + header_size - 1))
    info = header["model.embed_tokens.weight"]
    if info["dtype"] != "BF16":
        raise ValueError(f"unexpected embedding dtype {info['dtype']}")
    first, last = info["data_offsets"]
    start = 8 + header_size + first
    payload = _get(base + shard, start, 8 + header_size + last - 1)
    rows, width = info["shape"]
    if len(payload) != rows * width * 2:
        raise ValueError("embedding download has the wrong size")
    table = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(rows, width)
    return table, {"model_id": model_id, "revision": revision, "shard": shard, "shape": [rows, width]}


class MiniLM:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MINILM[0], revision=MINILM[1])
        self.model = AutoModel.from_pretrained(MINILM[0], revision=MINILM[1]).eval()
        self.cls, self.sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        self.pad = self.tokenizer.pad_token_id

    def chunks(self, text: str) -> list[list[int]]:
        ids = self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        size = MINILM_INPUT_LIMIT - 2
        pieces = [ids[i : i + size] for i in range(0, len(ids), size)] or [[]]
        return [[self.cls, *piece, self.sep] for piece in pieces]

    def embed(self, texts: list[str]) -> np.ndarray:
        """Equal-weight mean of normalized chunk embeddings, one row per text."""

        torch = self.torch
        owners, chunks = [], []
        for owner, text in enumerate(texts):
            for chunk in self.chunks(text):
                owners.append(owner)
                chunks.append(chunk)
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
        vectors = np.zeros((len(chunks), self.model.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(order), MINILM_BATCH):
                batch = [chunks[i] for i in order[start : start + MINILM_BATCH]]
                width = max(map(len, batch))
                ids = torch.tensor([c + [self.pad] * (width - len(c)) for c in batch])
                mask = torch.tensor([[1] * len(c) + [0] * (width - len(c)) for c in batch])
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors[order[start : start + MINILM_BATCH]] = pooled.numpy()
        result = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        counts = np.zeros(len(texts))
        for owner, vector in zip(owners, vectors):
            result[owner] += vector
            counts[owner] += 1
        return result / counts[:, None]


def _problem_texts(pilot: bool = False) -> dict[str, str]:
    texts = {}
    paths = (PILOT_PROBLEMS,) if pilot else tuple(frozen_paths("problem-list.jsonl"))
    for path in paths:
        if path.exists():
            texts.update({row["problem_id"]: row["problem_text"] for row in read_jsonl(path)})
    return texts


def _pool(table, ids: list[int], excluded: set[int]):
    import torch

    kept = [i for i in ids if i not in excluded]
    if not kept:
        return np.zeros(table.shape[1], dtype=np.float32), True
    rows = table[torch.tensor(kept)].float()
    return rows.mean(0).numpy().astype(np.float32), False


def build_run(run_dir: Path, minilm: MiniLM, tables: dict, problems: dict[str, str], out: Path) -> dict:
    raw_paths = sorted((run_dir / "model-run" / "raw").glob("part-*.jsonl"))
    raw_hashes = {path.name: sha256_file(path) for path in raw_paths}
    sidecar = out / f"{run_dir.name}.json"
    if sidecar.exists() and json.loads(sidecar.read_text()).get("raw_sha256") == raw_hashes:
        return {"run_id": run_dir.name, "skipped": True}
    started = time.perf_counter()
    rows = [row for path in raw_paths for row in read_jsonl(path)]
    width = tables[(rows[0]["model_id"], rows[0]["model_revision"])][0].shape[1]
    check_disk_reserve(len(rows) * (2 * 384 + 2 * width + 8) * 4 * 2)
    model_key = (rows[0]["model_id"], rows[0]["model_revision"])
    if any((row["model_id"], row["model_revision"]) != model_key for row in rows):
        raise ValueError(f"{run_dir.name} mixes checkpoints")
    table, table_info, excluded = tables[model_key]
    prompt, generated, empty = [], [], 0
    for row in rows:
        vector, _ = _pool(table, row["prompt_token_ids"], excluded)
        prompt.append(vector)
        vector, was_empty = _pool(table, row["generated_token_ids"], excluded)
        generated.append(vector)
        empty += was_empty
    minilm_started = time.perf_counter()
    unique_problems = sorted({row["problem_id"] for row in rows})
    problem_vectors = dict(zip(unique_problems, minilm.embed([problems[p] for p in unique_problems])))
    response_vectors = minilm.embed([row["generated_text"] for row in rows])
    minilm_seconds = time.perf_counter() - minilm_started
    arrays = {
        "solution_ids": np.array([row["solution_id"] for row in rows]),
        "problem_ids": np.array([row["problem_id"] for row in rows]),
        "sample_index": np.array([row["sample_index"] for row in rows], dtype=np.int32),
        "length": np.array([len(row["generated_token_ids"]) for row in rows], dtype=np.float32),
        "mean_logprob": np.array([float(np.mean(row["generation_token_logprobs"])) for row in rows], dtype=np.float32),
        "minilm_problem": np.stack([problem_vectors[row["problem_id"]] for row in rows]),
        "minilm_response": response_vectors,
        "qwen_prompt": np.stack(prompt),
        "qwen_generated": np.stack(generated),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{run_dir.name}.npz", **arrays)
    write_json(sidecar, {
        "run_id": run_dir.name, "solutions": len(rows), "raw_sha256": raw_hashes,
        "features_sha256": sha256_file(out / f"{run_dir.name}.npz"),
        "minilm": {"model_id": MINILM[0], "revision": MINILM[1], "input_limit": MINILM_INPUT_LIMIT},
        "qwen_embeddings": table_info, "excluded_special_ids": sorted(excluded),
        "solutions_with_no_generated_tokens_after_exclusion": empty,
        "seconds": time.perf_counter() - started, "minilm_seconds": minilm_seconds,
    })
    return {"run_id": run_dir.name, "solutions": len(rows), "seconds": round(time.perf_counter() - started, 1)}


def main(argv: list[str] | None = None) -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pilot", action="store_true",
                        help="build features for the pilot runs in artifacts/stage2 (rehearsal only)")
    args = parser.parse_args(argv)
    root, pattern = (PILOT_ROOT, "stage2-*") if args.pilot else (MAIN, "main-*")
    run_dirs = sorted(p for p in root.glob(pattern) if (p / "model-run" / "raw").is_dir())
    if args.runs:
        run_dirs = [p for p in run_dirs if p.name in set(args.runs)]
    problems = _problem_texts(pilot=args.pilot)
    minilm = MiniLM()
    keys = set()
    for run_dir in run_dirs:
        first = read_jsonl(sorted((run_dir / "model-run" / "raw").glob("part-*.jsonl"))[0])[0]
        keys.add((first["model_id"], first["model_revision"]))
    # One checkpoint's table at a time keeps memory to about 1.6 GB.
    for key in sorted(keys):
        table, info = qwen_embedding_table(*key)
        excluded = set(AutoTokenizer.from_pretrained(key[0], revision=key[1]).all_special_ids)
        tables = {key: (table, info, excluded)}
        for run_dir in run_dirs:
            first = read_jsonl(sorted((run_dir / "model-run" / "raw").glob("part-*.jsonl"))[0])[0]
            if (first["model_id"], first["model_revision"]) == key:
                print(json.dumps(build_run(run_dir, minilm, tables, problems, args.out)), flush=True)
        del table, tables


if __name__ == "__main__":
    main()


CONTROL_BLOCKS = ("length", "mean_logprob", "minilm_problem", "minilm_response", "qwen_prompt", "qwen_generated")


def control_matrix(path: Path, solution_ids: list[str]) -> np.ndarray:
    """Control features for ``solution_ids``, in that order: length, mean log
    probability, MiniLM problem and response, Qwen prompt and generated means."""

    with np.load(path) as data:
        position = {sid: i for i, sid in enumerate(data["solution_ids"].tolist())}
        rows = [position[sid] for sid in solution_ids]
        blocks = [np.asarray(data[name])[rows].reshape(len(rows), -1) for name in CONTROL_BLOCKS]
    return np.hstack(blocks).astype(np.float64)
