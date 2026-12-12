"""Build the predeclared ordered MiniLM features from existing responses."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from analysis.common import ANALYSIS, MAIN, read_jsonl, sha256_file
from analysis.text_features import MINILM, MINILM_BATCH, MiniLM, OUT as POOLED

OUT = ANALYSIS / "followup" / "ordered-text"
SLOTS = 8


def ordered_embeddings(encoder: MiniLM, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    torch = encoder.torch
    chunks, locations = [], []
    counts = np.zeros((len(texts), SLOTS), dtype=np.int32)
    for owner, response in enumerate(texts):
        for index, chunk in enumerate(encoder.chunks(response)):
            slot = min(index, SLOTS - 1)
            chunks.append(chunk)
            locations.append((owner, slot))
            counts[owner, slot] += 1

    width = encoder.model.config.hidden_size
    vectors = np.zeros((len(texts), SLOTS, width), dtype=np.float32)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    with torch.inference_mode():
        for start in range(0, len(order), MINILM_BATCH):
            indices = order[start : start + MINILM_BATCH]
            batch = [chunks[i] for i in indices]
            batch_width = max(map(len, batch))
            ids = torch.tensor([chunk + [encoder.pad] * (batch_width - len(chunk)) for chunk in batch])
            mask = torch.tensor([[1] * len(chunk) + [0] * (batch_width - len(chunk)) for chunk in batch])
            hidden = encoder.model(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            for index, vector in zip(indices, torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()):
                vectors[locations[index]] += vector

    np.divide(vectors, counts[..., None], out=vectors, where=counts[..., None] != 0)
    return vectors, counts


def build_run(run: str, encoder: MiniLM, out: Path) -> None:
    paths = sorted((MAIN / run / "model-run" / "raw").glob("part-*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"{run} has no response records")
    raw_hash = sha256_file(Path(__file__))
    inputs = {"code_sha256": raw_hash, "minilm": list(MINILM),
              "raw_sha256": {p.name: sha256_file(p) for p in paths}}
    target = out / f"{run}.npz"
    if target.exists():
        with np.load(target) as saved:
            if json.loads(str(saved["inputs"])) == inputs:
                print(json.dumps({"run": run, "cached": True}), flush=True)
                return
    started = time.perf_counter()
    rows = [row for path in paths for row in read_jsonl(path)]
    solution_ids = np.array([row["solution_id"] for row in rows])
    vectors, counts = ordered_embeddings(encoder, [row["generated_text"] for row in rows])

    difference = None
    pooled_path = POOLED / f"{run}.npz"
    if pooled_path.exists():
        with np.load(pooled_path) as pooled:
            if not np.array_equal(solution_ids, pooled["solution_ids"]):
                raise ValueError(f"{run}: solution order disagrees with the original text features")
            original = pooled["minilm_response"]
        reconstructed = (vectors * counts[..., None]).sum(1) / counts.sum(1)[:, None]
        difference = float(np.max(np.abs(reconstructed - original)))
        if difference > 1e-5:
            raise ValueError(f"{run}: ordered chunks disagree with the original pooled features ({difference:g})")

    out.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as handle:
        np.savez(handle, solution_ids=solution_ids, vectors=vectors, presence=counts > 0,
                 chunk_counts=counts, inputs=json.dumps(inputs, sort_keys=True))
    os.replace(temporary, target)
    print(json.dumps({"run": run, "solutions": len(rows), "chunks": int(counts.sum()),
                      "max_pooled_error": difference, "seconds": round(time.perf_counter() - started, 1)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    encoder = MiniLM()
    for run in args.runs:
        build_run(run, encoder, args.out)


if __name__ == "__main__":
    main()
