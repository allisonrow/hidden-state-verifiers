# Modal runner

`modal_runner/` runs main-study generation and state-pass jobs on one Modal A100. A launch runs its jobs in order with the same model revisions, FP16 weights, sampling settings, and separate state pass as the Kaggle runs. Each finished file goes to the study's Google Drive folder and counts only after it is checked there by size and MD5. Workers receive problem statements and assignments; answer keys stay local.

## Jobs

| Job | Run ID | Problems | Config |
| --- | --- | ---: | --- |
| `matharena` | `main-qwen3-4b-nonthinking-matharena-v2` | 70 | `artifacts/modal/matharena-v2/config.yaml` |
| `math-train-1` to `-3` | `main-qwen3-4b-nonthinking-math-train-{1,2,3}-extension-v1` | 210 each | `artifacts/modal/math-expansion-v1/math-train-*/config.yaml` |
| `math-test-1` to `-3` | `main-qwen3-4b-nonthinking-math-test-{1,2,3}-extension-v1` | 210, 210, 161 | `artifacts/modal/math-expansion-v1/math-test-*/config.yaml` |
| `small-panel` | `main-qwen3-1.7b-nonthinking-panel-extension-9-64-v1` | 140 (candidates 9–64) | `artifacts/modal/small-panel-extension-v1/config.yaml` |
| `large-logic` | `main-qwen3-4b-nonthinking-logic-extension-v1` | 200 | `artifacts/modal/scale-logic-v1/large-logic/config.yaml` |
| `small-math-train` | `main-qwen3-1.7b-nonthinking-math-train-extension-v1` | 630 | `artifacts/modal/scale-logic-v1/small-math-train/config.yaml` |
| `small-math-test` | `main-qwen3-1.7b-nonthinking-math-test-extension-v1` | 651 | `artifacts/modal/scale-logic-v1/small-math-test/config.yaml` |

The Qwen3-4B MATH jobs add Level 5 training positions 30–119 and test positions 40–122 per subject, with a 16,384-token cap; `python -m modal_runner.prepare_expansion` stages them and first reproduces the original per-subject order. `python -m modal_runner.prepare_scale_logic` stages the last three jobs, at N = 8 and an 8,192-token cap, and stops unless it reproduces the frozen orders and the Qwen3-4B expansion's problem records exactly. `small-panel` uses `configs/main/qwen3-1.7b-nonthinking-panel-extension.yaml` as its base, changing only the run ID, note, candidate count, and vLLM's memory share (0.80), so all 64 candidates come from one sampling setup.

## How a launch works

For each job, the worker:

1. restores the run from Drive. It downloads raw, capture, and feature records but no feature archives; each archive is checked against Drive's size, MD5, and SHA-256 and against the hash in its feature record. A shard that fails has its states read again;
2. for a job without a passed first-batch check, generates the first five problems, reads their states, runs the log-probability and feature checks, and confirms those files on Drive. A failed check stops the launch;
3. generates the rest of the job in frozen order and reads the remaining states.

Qwen3-1.7B jobs run overlapped: one generation process covers all problems, and the state pass runs beside it on the same GPU, starting once the first five problems to finish pass their check. Qwen3-4B jobs alternate, because a Qwen3-4B state pass does not fit beside its engine. Files upload while the GPU works.

`--budget-dollars` sets the launch's stop times from Modal's list prices plus 10 percent. After the first time, no new problem starts; answers in progress get 10 minutes. The worker returns by the second time. A GPU step still running 5 minutes past its own budget, or writing no shard for 25 minutes, is stopped. Modal's execution timeout, 10 minutes after the second time, is the backstop.

A launch claims its runs on Drive (`_modal-locks/`), refreshes the claims every five minutes, and deletes them when it finishes; a claim expires 15 minutes after its last refresh. A launch that ends with any file not verified on Drive names the files and exits with an error.

## Setup

The Modal SDK is installed into `.tools/modal-sdk`, and rclone 1.75.2 for Linux into `.tools/rclone/` (the image checks the archive's SHA-256).

```bash
python -m pip install --target .tools/modal-sdk 'modal==1.7.0'
dls_modal() { PYTHONPATH="$PWD/.tools/modal-sdk" python -m modal "$@"; }
dls_modal setup
```

The worker reads the Drive credential from a Modal secret named `dls-project-drive` with one key, `DLS_RCLONE_CONFIG_B64`: the base64 of an rclone config that defines a remote named `dlsdrive`. Create it from a temporary file with restricted permissions:

```bash
(
  umask 077
  secret_file=$(mktemp) || exit
  trap 'rm -f "$secret_file"' EXIT
  python -c 'import base64, json, pathlib, sys; c = pathlib.Path.home() / ".config/dls-rclone/rclone.conf"; pathlib.Path(sys.argv[1]).write_text(json.dumps({"DLS_RCLONE_CONFIG_B64": base64.b64encode(c.read_bytes()).decode()}))' "$secret_file"
  dls_modal secret create dls-project-drive --from-json "$secret_file"
)
```

## Check and run

These use no Modal time:

```bash
python -m pytest -q modal_runner/tests
python -m modal_runner.runner plan matharena
python -m modal_runner.runner restore-check matharena
```

The CPU dry run builds the image, checks the pinned stack, renders every job's prompts and vLLM settings, restores each run from Drive, and round-trips a Drive probe. It costs a few cents. Then launch:

```bash
dls_modal run -m modal_runner.app::main --jobs matharena,math-train-1,math-train-2,math-train-3,math-test-1,math-test-2,math-test-3 --dry-run
dls_modal run --detach -m modal_runner.app::main --jobs matharena,math-train-1,math-train-2,math-train-3,math-test-1,math-test-2,math-test-3 --budget-dollars 25

dls_modal run -m modal_runner.app::main --jobs small-panel --dry-run
dls_modal run --detach -m modal_runner.app::main --jobs small-panel --budget-dollars 10

dls_modal run -m modal_runner.app::main --jobs large-logic,small-math-train,small-math-test --dry-run
dls_modal run --detach -m modal_runner.app::main --jobs large-logic,small-math-train,small-math-test --budget-dollars 12
```

These are the three launches that produced the study's Modal data. Re-running a command continues after any stop; finished work is restored and skipped. The log prints `JOB`, `FIRST_BATCH_PASSED`, `GENERATING`, `READING STATES`, `JOB_DONE`, and `UPLOADS_VERIFIED` lines, a `HEARTBEAT` every five minutes with estimated spend, and `LAUNCH_DONE`.

## Retrieve records for analysis

Each run's raw, capture, and feature records are under `dlsdrive:DLS-main-study/<run_id>/model-run`, and the feature-archive receipts under `dlsdrive:DLS-main-study/_modal-index/<run_id>/features`.

```bash
run_id=main-qwen3-4b-nonthinking-matharena-v2
local="artifacts/main/$run_id/model-run"
rclone copy "dlsdrive:DLS-main-study/$run_id/model-run" "$local" \
  --include '/first-chunk-check.json' --include '/raw/part-*.jsonl' \
  --include '/capture/part-*.jsonl' --include '/features/part-*.jsonl'
rclone copy "dlsdrive:DLS-main-study/_modal-index/$run_id/features" "$local/transfer-receipts/features"
python scripts/stage3/verify_drive_receipts.py
```

The archives themselves stay on Drive; the analysis streams them when it needs them.
