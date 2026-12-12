# Saved record formats

Every record is JSON (one object per line in `.jsonl` files) with a `schema_version`. Readers reject unknown versions and, for run records, unknown fields. Raw generations, scores, and features are kept in separate files, so a parser or scorer can be fixed and rerun without regenerating anything. Every derived record carries the SHA-256 of the raw record it used.

Code hashes inside provenance fields record the code as it ran. Some files were edited afterward for the release (comments, imports, and paths), so a recorded hash can differ from the shipped file. For example, the hashes of `main_eval.py`, `selection_pairwise.py`, and `voting.py` in `selection-pairwise-intervals.json` predate those edits. No reader checks these hashes, and `python -m analysis.selection_pairwise` rewrites the record with current ones.

## Frozen inputs

`artifacts/main/frozen/`, `artifacts/main/frozen-matharena/`, and `artifacts/pilot/frozen/` each hold:

| File | Contents |
| --- | --- |
| `problem-list.jsonl` | Everything needed to select and prompt a problem, and no reference answer: `problem_id`, `domain` (`math` or `zebra`), source dataset, pinned revision, config, split, and row, `content_sha256` of the problem text, `problem_text`, MATH `subject` and `difficulty`, ZebraLogic `puzzle_size`, `num_houses`, and `answer_columns` |
| `answer-key.jsonl` | `problem_id`, `domain`, and `reference`: the full MATH solution or the ZebraLogic answer table. Joined by `problem_id` only during scoring |
| `assignments.jsonl` | For each problem: its assignment sets (for example `qwen3-4b-nonthinking:math-test`), official split, level, frozen order position, subject or house and attribute counts, related-puzzle group, thinking block, and shared-panel membership |
| `manifest.json` | Source revisions, the selection rule and seed, counts, and the SHA-256 of each file above |

Problem IDs have the form `math:<subject>:<split>:<row>:<hash>`, `zebra:<puzzle id>`, or `matharena:<competition>:<item>:<hash>`.

## A run (`artifacts/main/<run-id>/model-run/`)

Each problem is one shard, `part-NNNN`, holding all of its candidates.

| Path | Contents |
| --- | --- |
| `raw/part-NNNN.jsonl` | One raw generation record per candidate |
| `capture/part-NNNN.jsonl` | One state-pass record per candidate |
| `features/part-NNNN.jsonl` | One feature record per candidate |
| `features/part-NNNN.npz` | The feature arrays (kept on Drive, not locally) |
| `transfer-receipts/` | For each uploaded file, its remote path, size, MD5, and SHA-256 as verified on Drive |
| `first-chunk-check.json` | The first-chunk or first-batch check that gated the rest of the run |

**Raw generation record.** `run_id`, `solution_id`, `problem_id`, model ID and exact revision, thinking mode, sample index, seed and all sampling settings, the exact rendered prompt and its token IDs, generated token IDs and decoded text, finish reason, truncation flag, token count, generation time, the log probability of every generated token, and the GPU, precision, and package versions. It holds no label and no feature path.

**State-pass record.** The token positions used for each summary (last prompt token, reasoning tokens, last reasoning token, answer span), how the answer span was found, the comparison between the state pass's and generation's log probabilities (exact match, maximum and mean absolute error), state-pass time, and peak GPU memory.

**Feature record.** `array_shape` `[signal, layer, summary, hidden]`, for example `[3, 36, 4, 2560]` for Qwen3-4B; `signal_names` (`block_output`, `attention_output`, `mlp_output`); `layer_numbers`; `summary_names` (`reasoning_endpoint`, `answer_endpoint`, `reasoning_mean`, `prompt_to_reasoning_delta`); saved and source dtypes (float32 from float16); and the archive path, key, and SHA-256. The analysis uses only the `block_output` signal.

## Labels

| Path | Contents |
| --- | --- |
| `artifacts/analysis/labels/train/<run-id>/part-NNNN.jsonl` | Training labels: per candidate, the extracted answer, parse status, `correct`, diagnostics, and the scoring-rules ID |
| `artifacts/analysis/sealed/<run-id>/part-NNNN.jsonl` and `manifest.json` | The same for every non-training problem, with the SHA-256 of every shard |
| `artifacts/analysis/frozen/train-labels.json` | The training-label lock: for each run, every shard's hash and record count, the scoring rules, and the audit verdict files |
| `artifacts/analysis/frozen/sealed-labels.json` | The pinned sealed-manifest hash; no code reads a sealed label before it exists |
| `artifacts/analysis/frozen/eval-labels.json` | The evaluation-label lock under that manifest, with the audit plan and verdict hashes |

## Analysis outputs

| Path | Contents |
| --- | --- |
| `artifacts/analysis/frozen/folds-*.json` | Fold per problem and the rule that assigned it |
| `artifacts/analysis/training-cv/<configuration>[-held-out-<subject>].json` | Training-data provenance (problem and label hashes, fold file hash), every scored grid point, and the chosen settings for both verifiers |
| `artifacts/analysis/math-fits/<configuration>/*.npz` | Each fit folded into one weight vector over the raw features, with training means and an intercept |
| `artifacts/analysis/evaluation/summary.json` | Every arm's results |
| `artifacts/analysis/evaluation/predictions.jsonl` | One row per arm, fit (`all`, `held_out`, or `diagnostic`), verifier, and candidate, with the verifier's score; labels stay in the locked label files |
| `artifacts/analysis/evaluation/candidates.json.gz` | Audited evaluation inputs for CPU replay, grouped by run. Each candidate includes its problem ID and sample index, extracted final-answer payload, correctness, truncation and parse flags, mean token log probability, and generation and hidden-state timings. The payload is parsed by the same voting code used on the raw records. |
