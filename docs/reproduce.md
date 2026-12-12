# Reproducing the results

There are three levels, from cheapest to most expensive. Run every command from the repository root after installing the package (see the README).

| Level | What it reproduces | Needs | Time |
| --- | --- | --- | --- |
| 1 | Rebuild the figures and evaluation tables from saved summaries, or recompute the statistics from saved candidate records and scores | This repository, CPU, and the fonts below | Seconds for rendering, about 15 minutes on a laptop for recomputation |
| 2 | Labels, tuning, fits, the evaluation, and the follow-up analyses, from the collected candidates and hidden states | The run records (2.2 GB) and residual archives (about 150 GB), not hosted | hours on CPU |
| 3 | Data collection: candidate generation and the state pass | GPUs (Kaggle T4 × 2 and a Modal A100), a Google Drive remote | about 105 T4 GPU-hours and 6 A100-hours |

## Level 1: manuscript results on a CPU

Install TeX Live's `libertine` package. The figure script uses `kpsewhich` to locate the regular and bold Linux Biolinum fonts. You can verify the installation with `kpsewhich LinBiolinum_R.otf` and `kpsewhich LinBiolinum_RB.otf`.

```bash
python -m analysis.main_eval --from-summary artifacts/analysis/evaluation/summary.json --out results/evaluation
python paper/make_figures.py --out results/paper-figures
python -m paper.reproduce --out results/replayed
python -m analysis.followups.ablation.summarize_ablation --out results/ablation
python -m analysis.followups.compute.totals --out results/compute.json
python -m analysis.followups.audit_summary --out results/audit.json
```

The first command rebuilds the evaluation tables and four diagnostic figures from `summary.json`. The second redraws the five figures included in the manuscript. The third recomputes the statistics and checks them against the frozen results. It uses the audited candidate records in `candidates.json.gz` and each fit's saved scores. Use `--sections core`, `--sections intervals`, `--sections controls`, or `--sections followups` to run one part. Model refits require the archived features described in Level 2.

| Manuscript item | Data and reproduction output |
| --- | --- |
| Method diagram, ranking effects, selection by number correct, thinking compute budget, training size | `paper/make_figures.py` renders the five PDFs from the frozen evaluation, selection and compute diagnostics, and pooled training learning curves |
| Candidate counts, ranking, transfer, selection, MathArena, descriptive metrics, cost, and per-subject results | `paper.reproduce --sections core intervals` writes the main summary, tables, and `selection-pairwise-intervals.json`, which supplies selection bolding |
| Test-size precision, breakdown by number correct, and the equal thinking budget | `paper.reproduce --sections followups` writes `saved-predictions.json` |
| Ordered-text comparison | `paper.reproduce --sections followups` joins `ordered-text-scores.json` to the audited evaluation records |
| Log-probability and boosted-tree controls, and the 4B matched refit | `paper.reproduce --sections controls` produces the test summaries from the saved candidate scores in `artifacts/analysis/followup/{text-control,matched}/` |
| Layer and summary ablation | `analysis.followups.ablation.summarize_ablation` produces one row per variant from the archived training-fold results |
| Within-problem and global label shuffles | The per-repeat CV records are in `artifacts/analysis/training-cv/`, and the global shuffle is in `artifacts/analysis/followup/global-shuffle.json` |
| Total compute and annotation counts | The compute and audit commands aggregate the normalized records under `artifacts/analysis/followup/`. `compute/compute-totals.json` was summarized from the Kaggle, Modal, Colab, and laptop session logs, which are not released; `analysis.followups.compute.totals` adds the three late follow-ups (`compute/late-session-seconds.json`) to it |

The saved outputs behind every number in the paper:

| File | Contents |
| --- | --- |
| `artifacts/analysis/evaluation/summary.json` | Every arm's ranking, selection, cost, panel, and secondary results with intervals and verdicts |
| `artifacts/analysis/evaluation/predictions.jsonl` and `candidates.json.gz` | Per-fit scores and their audited candidate inputs, including the extracted final answer, correctness, sample index, and timing |
| `artifacts/analysis/evaluation/tables/`, `figures/` | The exported tables and figures |
| `artifacts/analysis/evaluation/selection-pairwise-intervals.json` | Paired intervals among all selection rules (bold entries of the selection table) |
| `artifacts/analysis/training-cv/*.json` | Every tuning record: grids, scores, chosen settings, shuffled-label repeats, learning curves |
| `artifacts/analysis/followup/*.json` | Saved-prediction reporting (precision, breakdown by number correct, equal thinking budget), the ordered-text control, the global label shuffle, and the recorded training-vote comparison |
| `artifacts/analysis/followup/text-control/` | Settings and saved evaluation scores of the log-probability and boosted-tree controls |
| `artifacts/analysis/followup/matched/` | Settings and saved evaluation scores of the Qwen3-4B matched refit |
| `artifacts/analysis/followup/ablation/` | One training-fold record per ablation variant, with the summary and CSVs |
| `artifacts/analysis/followup/compute/` | The compute summary and the late follow-ups' session seconds |
| `artifacts/analysis/followup/audit/` | Normalized label-audit case and label-change records |
| `artifacts/analysis/frozen/` | Folds, near-duplicate verdicts, label locks, and the sealed-manifest pin |
| `artifacts/main/frozen*/`, `artifacts/pilot/frozen/`, `artifacts/modal/` | Frozen problem lists, answer keys, assignments, and the Modal job inputs |

## Level 2: analysis from collected data

This level needs each run's records under `artifacts/main/<run-id>/model-run/` (raw generations, state-pass records, feature records, and Drive receipts) and the residual feature archives in a Google Drive folder reached through an rclone remote named `dlsdrive` (`dlsdrive:DLS-main-study`). Archives are downloaded one at a time, checked against their receipts and feature records, used, and deleted. Set `DLS_RCLONE_BINARY` and `DLS_RCLONE_CONFIG` to point at rclone and its config, `DLS_FETCH_WORKERS` to download several archives at once, and `DLS_DISK_RESERVE_GIB` to change the free-disk reserve (18 GiB by default).

The steps, in the order they ran:

1. **Score every run.** `python -m analysis.score_main` writes training labels under `artifacts/analysis/labels/train/` with rule version `2026-12-03` and evaluation labels under `artifacts/analysis/sealed/` with rule version `2026-12-05`. Each folder has a manifest of shard checksums.
2. **Audit and lock the training labels.** `python -m analysis.audit_train` writes one case file per audited response to `artifacts/audit/main-train-labels/`. Run `python -m analysis.lock_labels --runs <training run IDs> --verdicts artifacts/audit/main-train-labels/verdicts/*.jsonl` to write the lock. The shipped verdict files retain case IDs and decisions. They match the original candidate set and audit sampling.
3. **Near-duplicates.** `python -m analysis.near_duplicates` (and `--expansion`) nominates MATH training–test pairs for review; the verdict files are in `artifacts/analysis/frozen/`.
4. **Folds.** `python -m analysis.folds`, then `--pooled` and `--logic-extended`. To compare against the shipped files, give all three commands the same separate `--out` directory. Tuning records check the problem-to-fold assignments and the label shard checksums. Paths recorded inside the fold files and audit notes can be edited independently.
5. **Text features.** `python -m analysis.text_features` builds MiniLM and Qwen-embedding features for every run (`artifacts/analysis/features/text/`).
6. **Tune.** For each configuration (`qwen3-4b-nonthinking`, `qwen3-1.7b-nonthinking`, `qwen3-1.7b-thinking`, `qwen3-4b-nonthinking-pooled`, `qwen3-1.7b-nonthinking-pooled`):

   ```bash
   python -m analysis.train_cv --configs <configuration> --parts prepare tuning curve shuffles --shuffles 5
   python -m analysis.train_cv --configs <configuration> --parts prepare tuning --held-out <subject>   # each of the 7 subjects
   ```

   If you imported fold caches or partial tuning grids made with whole-file checksums, move those caches and grids aside before running these commands.

   The three 209-problem pools ran on a laptop (Apple M4, 24 GiB). The pooled configurations need about 31 GiB of memory, so they and the subject holdouts ran on Kaggle CPU sessions: `python -m analysis.kaggle_analysis bundle` uploads the code, the locked training labels, and the training records (no sealed label), and `python -m analysis.kaggle_analysis push <session>` or `push-steps <session> --step "<command>"` runs these same commands in a private notebook. The five pooled Qwen3-1.7B shuffled-label repeats ran on Kaggle T4s with `DLS_SOLVER=torch`.
7. **Fit.** `python -m analysis.fit_math --configs <configuration>` and `--held-out <subject>` refit at the tuned settings and write `artifacts/analysis/math-fits/`.
8. **Rehearse and preflight.** `python -m analysis.rehearse_main` (about two minutes) and `python -m analysis.main_eval --preflight`. Neither reads an evaluation label.
9. **Pin the sealed labels.** `python -m analysis.lock_labels --pin-sealed`.
10. **Audit and lock the evaluation labels.** `python -m analysis.audit_train --evaluation`, then `python -m analysis.lock_labels --evaluation --runs <evaluation run IDs> --verdicts artifacts/audit/main-eval-labels/verdicts/evaluation-2026-12-05-r2.jsonl`. The training and evaluation run IDs are the keys under `runs` in `artifacts/analysis/frozen/train-labels.json` and `eval-labels.json`, respectively.
11. **Evaluate.** `python -m analysis.main_eval --out artifacts/analysis/evaluation` runs every arm once: 3 h 25 min on the laptop, most of it streaming test archives.
12. **Selection intervals.** `python -m analysis.selection_pairwise --out results/selection-pairwise-intervals.json` checks the recomputed comparisons against `summary.json`.
13. **Follow-ups.**

    ```bash
    python -m scripts.stage3.followup_saved
    python -m scripts.stage3.ordered_text <pooled Qwen3-4B run IDs>
    python -B -m scripts.stage3.kaggle_followup prepare
    python -B -m scripts.stage3.kaggle_followup dry-run
    python -B -m scripts.stage3.kaggle_followup dry-collect
    python -B -m scripts.stage3.kaggle_followup launch
    python -B -m scripts.stage3.kaggle_followup score
    python -B -m scripts.stage3.kaggle_followup collect
    ```

    The ordered-text fits ran as five Kaggle CPU sessions (about 3 hours per subject holdout); the evaluation of their label-free scores runs locally.
14. **Paper exhibits.** Use the Level 1 commands with the recomputed summaries and scores. `python -m paper.candidate_sets` also computes the full candidate-set table from raw records and locked labels.

### Refitting the additional manuscript analyses

- **Log-probability and boosted-tree controls.** Build base text features with `python -m analysis.text_features`. For each pooled configuration, run `DLS_SOLVER=batched python -m analysis.followups.text_control fit --config CONFIG`, then `python -m analysis.followups.text_control evaluate --config CONFIG`. Evaluation writes the per-candidate scores as well as the summary. The fits use the five frozen folds. The boosted-tree grid uses seed 20261210.
- **Layer and summary ablation.** Run `DLS_SOLVER=batched python -m analysis.followups.ablation.ablation_fit --out results/ablation-fits --variants all top-4-layers layer-3 layer-7 layer-11 layer-15 layer-19 layer-23 layer-27 layer-31 layer-35 summary-0 summary-1 summary-2 summary-3`. Add `--records results/ablation-fits` to the Level 1 ablation summary command to read those results. The original Kaggle split and its CPU dry run are in `analysis.followups.ablation.ablation_kaggle`. Its `prepare`, `dry-run`, `dry-collect`, `launch`, and `collect` commands use the same variants.
- **4B matched refit.** After running the text controls, use `DLS_SOLVER=batched python -m analysis.followups.matched.matched_fit --config qwen3-4b-nonthinking-pooled --out results/matched-fits --stats artifacts/analysis/followup/text-control/logprob-stats --partitions all-subjects held-out-algebra held-out-counting_and_probability held-out-geometry held-out-intermediate_algebra held-out-number_theory held-out-prealgebra held-out-precalculus`. Use `analysis.followups.matched.matched_score` with the same configuration and stats directory, `--fits results/matched-fits --text artifacts/analysis/features/text --out results/matched-scores.json`. Then run `python -m analysis.followups.matched.matched_eval --config qwen3-4b-nonthinking-pooled --fits results/matched-fits --scores results/matched-scores.json --out results/matched-evaluation.json`. The original Kaggle split, label-free scoring job, and their dry runs are in `analysis.followups.matched.matched_kaggle`.
- **Pre-freeze training selection comparison.** `python -m analysis.followups.training_vote --out results/training-vote.json` uses the chosen settings to score the pooled training candidates out of fold. This requires the original candidates, training labels, and residual features. The rounded accuracies were recorded in the analysis plan and are included in `artifacts/analysis/followup/training-vote-recorded.json`.

## Level 3: data collection

### Frozen inputs

```bash
python scripts/stage3/build_main_manifest.py
python scripts/stage3/build_matharena_manifest.py
python scripts/stage3/check_matharena_keys.py
python scripts/stage3/write_main_configs.py
python -m modal_runner.prepare_expansion
python -m modal_runner.prepare_scale_logic
```

These rebuild `artifacts/main/frozen/`, `artifacts/main/frozen-matharena/`, `configs/main/`, and the Modal job inputs from the pinned Hugging Face revisions, and refuse to overwrite a frozen file with different contents.

### Kaggle runs (T4 × 2)

Install the pinned Kaggle CLI where the launchers look for it:

```bash
python -m venv .tools/kaggle-cli
.tools/kaggle-cli/bin/pip install 'kaggle==2.2.5'
```

Authenticate the CLI with your account's token. Configure an rclone Google Drive remote named `dlsdrive` and place the Linux AMD64 rclone 1.75.2 ZIP at `.tools/rclone/rclone-v1.75.2-linux-amd64.zip`. The launcher checks its SHA-256. It also expects a private Kaggle dataset named `dls-drive-config` containing only your rclone config, named `dls-rclone.conf`.

The driver uploads a deterministic bundle of the code, configs, and frozen inputs as a private dataset, fills in `kaggle/stage2_kernel_template.py`, runs the notebook, streams its log to `artifacts/kaggle/logs/`, and merges finished shards into `artifacts/main/<run-id>/`. Shards already complete locally or on Drive are skipped. Each session was first run with `--dry-run` (see [dry-runs.md](dry-runs.md)), then with the same arguments without it.

```bash
K="python scripts/kaggle_driver.py --kernel-title dls-main-study --drive-remote dlsdrive:DLS-main-study"

$K --name main \
  --job configs/main/qwen3-4b-nonthinking-logic.yaml:main-qwen3-4b-nonthinking-logic-v1 \
  --job configs/main/qwen3-4b-nonthinking-math-test.yaml:main-qwen3-4b-nonthinking-math-test-v1 \
  --job configs/main/qwen3-4b-nonthinking-math-train.yaml:main-qwen3-4b-nonthinking-math-train-v1

$K --name main-s2 \
  --job configs/main/qwen3-1.7b-nonthinking-logic.yaml:main-qwen3-1.7b-nonthinking-logic-v1 \
  --job configs/main/qwen3-1.7b-nonthinking-math.yaml:main-qwen3-1.7b-nonthinking-math-v1 \
  --job configs/main/qwen3-4b-nonthinking-logic.yaml:main-qwen3-4b-nonthinking-logic-v1 \
  --job configs/main/qwen3-4b-nonthinking-panel-extension.yaml:main-qwen3-4b-nonthinking-panel-extension-v1 \
  --job configs/main/qwen3-4b-thinking-panel.yaml:main-qwen3-4b-thinking-panel-v1

$K --name main-s3 --job configs/main/qwen3-1.7b-thinking-block-00.yaml:main-qwen3-1.7b-thinking-block-00-v1

# Qwen3-1.7B thinking blocks 00–06, then 00–09, then unfinished blocks 04–09.
thinking_stream() {
  local name=$1 first=$2 last=$3 index block
  shift 3
  local -a jobs=()
  for ((index=first; index<=last; index++)); do
    printf -v block '%02d' "$index"
    jobs+=(--job "configs/main/qwen3-1.7b-thinking-block-$block.yaml:main-qwen3-1.7b-thinking-block-$block-v1")
  done
  $K --name "$name" --stream "$@" "${jobs[@]}"
}
thinking_stream main-s4 0 6
thinking_stream main-s5 0 9
thinking_stream main-s6 4 9 --final-session
```

`--stream` runs consecutive one-GPU jobs through one engine per GPU, in order; `--final-session` leaves time at the end to read the states of everything generated. Repeating a session continues where the previous one stopped.

### Modal runs (A100)

The Qwen3-4B MATH expansion and MathArena, the Qwen3-1.7B panel extension to 64 candidates, and the Qwen3-1.7B MATH extension with the extra Qwen3-4B ZebraLogic puzzles ran as three launches. The commands, setup, and record retrieval are in [modal_runner/README.md](../modal_runner/README.md).

### Configurations

`configs/README.md` lists every config with its run ID, platform, and role. Every main config pins the model revision (`Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`, `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), FP16 weights, the sampling settings, N, the token cap, and `seed_base`.

## Random seeds

| What | Where | Value |
| --- | --- | --- |
| Problem order (MATH, ZebraLogic, MathArena) | `scripts/stage3/build_main_manifest.py`, `build_matharena_manifest.py` | rank of `sha256("20261124\|...")` |
| Generation, one seed per solution | `seed_base` in each config; `_stable_seed` in `src/dls_project/run/preflight.py` | First four bytes of SHA-256 of `<seed_base>\|<problem ID>\|<sample index>`, reduced modulo 2³¹. Main seeds run from 41000 to 44000, and MathArena uses 45000 |
| Bootstrap intervals (10,000 resamples) | `analysis/metrics.py` | 20261129 |
| Within-problem label shuffles | `analysis/train_cv.py` | 20261129 plus the repeat |
| Learning-curve subsamples | `analysis/learning_curve.py` | `[20261129, fold, fraction, repeat]` |
| Audit sample | `analysis/audit_train.py` | rank of `sha256("20261129\|<solution ID>")` |
| Global label shuffle | `scripts/stage3/followup_fit.py` | 20261129 to 20261133 |
| Rehearsal synthetic data | `analysis/rehearse_main.py` | 20261205 |
| Boosted-tree control and its PCA | `analysis/followups/text_control.py` | 20261210 |

The lbfgs fits use no random state. Exact PCA is deterministic.

## Software and hardware

| Component | Version |
| --- | --- |
| Generation (Kaggle and Modal) | Python 3.13, torch 2.13.0, vLLM 0.29.0, Transformers 5.22.1 (`requirements-gpu.txt`) |
| Analysis (laptop) | Python 3.12, torch 2.15.0 (CPU), scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5, Math-Verify 0.9.0 |
| Data and storage | Hugging Face `datasets` 4.8.5, rclone 1.75.2, Kaggle CLI, Modal 1.7.0 |

The manuscript's compute totals are based on measured session time, including installation and model loading. The cost comparison uses the per-solution engine time recorded inside those sessions. See the Level 1 compute command for the totals, including pilots and follow-ups.
