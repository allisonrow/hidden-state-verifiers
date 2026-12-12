# Dry runs and gates

Every GPU or remote session in this project is preceded by a cheap check that runs the same code on a CPU. A configuration error, a missing package, a wrong seed count, or a broken storage connection then fails in minutes on a free machine, not hours into a paid or rate-limited GPU session. Where possible the check is enforced by the code: the real launch refuses to start until a matching dry run has passed.

The study ran 29 Kaggle CPU dry runs, about 9 hours in total, before its GPU sessions. The GPU sessions themselves used about 130 T4 GPU-hours of free Kaggle and Colab quota and 7.3 Modal GPU-hours (about $19).

## Generation on Kaggle (enforced)

```bash
python scripts/kaggle_driver.py --name main --kernel-title dls-main-study \
    --drive-remote dlsdrive:DLS-main-study \
    --job configs/main/qwen3-4b-nonthinking-math-train.yaml:main-qwen3-4b-nonthinking-math-train-v1 \
    --dry-run
```

`--dry-run` pushes the same notebook to a free Kaggle CPU session. It:

1. installs the pinned environment from the bundle and, where present, the cached vLLM wheels;
2. runs the bundle's test suite (`pytest tests`) on the remote package versions;
3. runs `dls-project stage2-vllm-dry-run` for every job: tokenizer, chat template, prompts, engine arguments, sampling settings, and one seed per planned solution;
4. runs `dls-project stage1-preflight --allow-cpu` for every job: frozen inputs, model metadata at the pinned revision, and prompt token counts;
5. for streamed jobs, checks the stream plan (`stage3-check-stream`);
6. when results go to Google Drive: checks that shards from earlier sessions restore correctly, round-trips files through Drive with size and MD5 checks, measures upload speed, rehearses the end-of-session and deadline stops, and scans every file it would upload for credential strings.

On a pass, the driver writes `artifacts/kaggle/dry-run-passed/<bundle-sha256>.json`. Its key holds the bundle hash, the job list, any carried-over shards, the Drive remote, the notebook title, the stream flags, and the notebook template's hash. Running the same command without `--dry-run` refuses to push a main-study GPU session unless a record with exactly that key exists and shows the Drive checks passed (`_require_passing_dry_run` in `scripts/kaggle_driver.py`). Any change to the code, configs, or job list changes the key and requires a new dry run.

Inside the GPU session, the first chunk of each job (two problems) is generated, its states are read, and its log probabilities and features are checked before anything else runs. A failed check stops the session with `FIRST_CHUNK_FAILED` in the log.

## Generation on Modal (by convention)

```bash
dls_modal run -m modal_runner.app::main --jobs small-panel --dry-run
```

The dry run uses a CPU worker with the same image. It checks the installed package versions, round-trips a file through Drive, runs `vllm_dry_run` for every job, restores each run from Drive without downloading any feature archive, and compares the saved raw shards with the job's plan. It fails if seeds or solution counts are off, if the engine length is not the longest prompt plus the token cap, or if the restore would download an archive.

Modal writes no pass record, so run the dry run first by hand. The GPU launch is bounded instead by `--budget-dollars`, which the entry point turns into two clock times: no new problem starts after the first, and the worker returns by the second. In the GPU run, the first five finished problems have their states read and checked before any other state is read; a failed check pauses generation and stops the launch.

`python -m modal_runner.runner plan` and `pytest modal_runner/tests` run locally without any cloud call.

## Follow-up fits on Kaggle (enforced)

```bash
python -B -m scripts.stage3.kaggle_followup prepare
python -B -m scripts.stage3.kaggle_followup dry-run
python -B -m scripts.stage3.kaggle_followup dry-collect
python -B -m scripts.stage3.kaggle_followup launch
```

`dry-run` pushes each fitting session on a small grid (one PCA size, two C values, one shuffle seed) with `followup_fit --dry-run`. `dry-collect` downloads every output, checks it, and rescores a few problems per run locally from the dry-run fits. It writes `artifacts/analysis/followup/kaggle/dry-run-passed.json`, and `launch` refuses a bundle without that record. Real scoring refuses fits and scores marked as dry runs.

## Analysis before reading evaluation labels

- `python -m analysis.rehearse_main` (about two minutes) runs the whole evaluation on a pilot run laid out as a miniature main study and on synthetic data: label gating, fits, the label audit and lock, streamed scoring, the logic diagnostic, cost, and export. Its checks include that the sealed-label guard refuses a missing or mismatched pin, that held-out fits contain none of their subject's problems, and that streamed scores equal direct scores.
- `python -m analysis.main_eval --preflight` checks every main-study input for every arm (fits, feature records, receipts, text features, sealed shards, candidate counts, and timing) without reading a label.
- `dls-project stage1-preflight --allow-cpu` checks a run config locally, and `scripts/stage3/sync_local_features.py --dry-run` lists what a Drive sync would copy.

## A checklist before spending GPU time

1. `pytest` passes locally.
2. The platform dry run passes for the exact job list you will launch.
3. The first-chunk or first-batch check in the GPU session passes before you leave it running.
4. For Modal, set `--budget-dollars` to the most you are willing to spend.
