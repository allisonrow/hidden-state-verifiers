# Hidden-State Verifiers for Best-of-N Ranking and Selection

This repository contains the code, configurations, and saved results for a study of best-of-N answer selection with verifiers trained on a language model's hidden states. Qwen3-4B and Qwen3-1.7B generate eight candidate solutions to each problem from MATH, ZebraLogic, and MathArena. A separate forward pass saves summaries of the residual stream at every layer. Two L2-regularized logistic-regression verifiers then score the candidates. The control verifier sees two embeddings of the problem and of the written solution (the `all-MiniLM-L6-v2` sentence encoder averaged over chunks, and the mean of Qwen3's token embeddings), the response length, and the mean token log probability. The hidden-state verifier, called `residual` in the code and records, sees the same inputs plus the hidden-state summaries. Both are tuned by cross-validation on MATH training problems only and evaluated once on held-out data.

## Main results

Paired differences with 95% bootstrap intervals: the hidden-state verifier minus the control verifier for H1 and H2, and minus majority vote for H3. A difference is a *practical gain* when its whole interval lies above one percentage point (0.01), *falls short* when its whole interval lies below it, and is *inconclusive* otherwise; the code and the analysis plan call a practical gain *beats*. H3 needs a practical gain over all four selection baselines and is *refuted* if it falls short against any of them.

| Configuration | H1: ranking, held-out MATH subjects | H2: ranking, ZebraLogic (MATH-trained) | H3: best-of-8 selection vs. majority vote, MATH |
| --- | --- | --- | --- |
| Qwen3-4B non-thinking | +0.064 [+0.037, +0.090], practical gain | +0.066 [+0.027, +0.104], practical gain | −0.043 [−0.066, −0.021], refuted |
| Qwen3-1.7B non-thinking | +0.063 [+0.035, +0.091], practical gain | −0.100 [−0.252, +0.017], inconclusive | −0.057 [−0.085, −0.030], refuted |
| Qwen3-1.7B thinking (underpowered; no conclusion, see paper Appendix B.4) | +0.099 [+0.062, +0.140], practical gain | +0.006 [+0.000, +0.014], inconclusive | −0.029 [−0.100, +0.043], inconclusive |

The hidden states improved how well the verifier ranked correct above incorrect candidates, but with eight candidates, plain majority vote still selected a correct answer more often than either verifier. All tables are in [`artifacts/analysis/evaluation/tables/tables.md`](artifacts/analysis/evaluation/tables/tables.md), and the analysis is specified in [`docs/analysis-plan.md`](docs/analysis-plan.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/dls_project/` | Installable package and `dls-project` command: dataset loading and problem selection, prompts, answer scoring, vLLM generation, the hidden-state pass, record validation, and Drive transfer |
| `analysis/` | Label scoring, audit and locking, folds, text features, PCA and logistic-regression verifiers, cross-validation, fits, voting, and the evaluation |
| `scripts/kaggle_driver.py`, `kaggle/` | Runs generation jobs on Kaggle T4 × 2 notebooks |
| `modal_runner/` | Runs generation jobs on a Modal A100 ([README](modal_runner/README.md)) |
| `analysis/followups/` | Follow-up analyses: the log-probability and boosted-tree text controls, the layer and summary ablation, the matched refit, the training-vote comparison, and the compute and audit summaries |
| `scripts/stage3/` | Builds the frozen problem sets and configs; the ordered-text control, the global label shuffle, and the saved-prediction follow-ups |
| `scripts/audit/` | Builds the pilot scoring audit |
| `configs/` | Run configurations for the main study and the pilot ([README](configs/README.md)) |
| `paper/` | Scripts that draw the paper's figures and the candidate-set table |
| `artifacts/` | Frozen inputs and saved results (below) |
| `tests/`, `analysis/tests/`, `modal_runner/tests/` | Tests, all runnable on a CPU |
| `docs/` | Reproduction guide, analysis plan, dry runs, pilot, and record formats |

## Installation

Tested on Python 3.12; `pyproject.toml` allows 3.11 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[analysis,dev]'
```

Generation runs on Kaggle or Modal, which install `requirements-gpu.txt` and vLLM 0.29.0 on the platform's own CUDA build of PyTorch. The manuscript figures also use the Linux Biolinum fonts from the TeX Live `libertine` package.

## Reproducing the results

The following six commands reproduce the paper's results on a CPU from the released data:

```bash
python -m analysis.main_eval --from-summary artifacts/analysis/evaluation/summary.json --out results/evaluation
python paper/make_figures.py --out results/paper-figures
python -m paper.reproduce --out results/replayed
python -m analysis.followups.ablation.summarize_ablation --out results/ablation
python -m analysis.followups.compute.totals --out results/compute.json
python -m analysis.followups.audit_summary --out results/audit.json
```

The first two rebuild the evaluation tables and the five manuscript figures from saved summaries in seconds. The third recomputes the main evaluation, the pairwise selection intervals, and the held-out follow-ups from the released candidate records and verifier scores, and checks them against the saved results (about 15 minutes on a laptop). The last three summarize the ablation, compute, and label-audit records. [`docs/reproduce.md`](docs/reproduce.md) maps the manuscript exhibits to their inputs and gives the commands, seeds, and software for refitting and recollecting the data.

## Dry runs

Every GPU or remote session is preceded by a CPU dry run of the same code, and the Kaggle and follow-up launchers refuse to start a GPU session without a matching passing record. Each GPU run also checks its first chunk of problems before generating the rest. This catches configuration, environment, seed, and storage errors on free machines before any GPU time is spent. See [`docs/dry-runs.md`](docs/dry-runs.md).

## Data

`artifacts/` contains:

- the frozen problem lists, answer keys, and assignments (`artifacts/main/frozen/`, `artifacts/main/frozen-matharena/`, `artifacts/pilot/frozen/`, and the Modal job inputs in `artifacts/modal/`);
- the folds, near-duplicate verdicts, label locks, and the sealed-manifest pin (`artifacts/analysis/frozen/`);
- every tuning record (`artifacts/analysis/training-cv/`);
- the evaluation's audited candidate labels, extracted final answers, timings, verifier scores, and saved exhibits (`artifacts/analysis/evaluation/`);
- the follow-up fits' settings, evaluation scores and summaries, ablation results, and normalized audit and compute records (`artifacts/analysis/followup/`).

Recomputing statistics from saved scores takes only the released data. Rebuilding the original verifier fits requires the full run records (about 2.2 GB) and hidden-state archives (about 150 GB). The guide explains how to collect these inputs.

Problems come from MATH (`EleutherAI/hendrycks_math`, MIT license), ZebraLogic (`WildEval/ZebraLogic`; Lin et al., 2025), and MathArena's HMMT November 2025, AIME 2026, and HMMT February 2026 sets (CC BY-NC-SA 4.0; the original problems belong to HMMT and the MAA), each at a pinned revision; [`DATA-LICENSES.md`](DATA-LICENSES.md) gives each dataset's license and the files that contain its text. The models are `Qwen/Qwen3-4B` (revision `1cfa9a72`) and `Qwen/Qwen3-1.7B` (revision `70d244cc`).

## Tests

```bash
pytest
```

The suite covers answer scoring, prompts, the state pass on a tiny model on CPU, record validation, the leakage guards, verifier fitting, voting, the evaluation code, the label gate, and the Kaggle and Modal runners' local logic. The Drive-transfer tests use rclone's local backend; they skip unless rclone is on `PATH` or `RCLONE_BINARY` points to it.
