# Post-submission follow-ups

Two exploratory, post hoc follow-ups, added on December 12, 2026, after the paper's first submission. Both ran on Kaggle, with a CPU dry run that had to pass before any GPU session. The paper reports them in Appendices B.3 and B.5 and in Sections 4.4 and 4.6.

## `prm/`: a trained process reward model as a strong text verifier

`Qwen/Qwen2.5-Math-PRM-7B`, at revision `0610740060112df12585d00a1c5f4624d2f59051`, scores the first eight test candidates of each problem: 19,376 candidates from both non-thinking models, on MATH and ZebraLogic. It runs in fp16 on two T4s.

**Input format.** It follows the model card. The problem is the user turn, and the solution is split into steps at blank lines, with `<extra_0>` after each step. Candidates longer than the 4,096-token context drop their earliest steps.

**Score.** A candidate's score is its minimum step reward, fixed before any score was seen. The last step, product and mean are reported too.

| File | What it is |
| --- | --- |
| `prepare_inputs.py` | Builds `data/prm-inputs.jsonl.gz`, the label-free candidate texts, from the run records. Those records are not hosted with this repository, so the built file is shipped. |
| `prm_score.py` | The scorer that ran on Kaggle. The longest candidates go first; a first-chunk check against the CPU dry run stops on any non-finite score or a gap above 0.05; output is incremental and can resume. |
| `prm_kaggle.py` | Prepares the bundle, runs the CPU dry run, refuses the GPU launch without a passing dry run, and collects the results. |
| `analyze_prm.py` | Selection and ranking against majority vote and the verifiers, with the paper's own evaluation code and paired bootstrap. Its plan is in the docstring. |
| `outputs/prm-scores.jsonl` | Every candidate's step rewards. |
| `outputs/prm-status.json`, `outputs/dry-run-passed.json` | Provenance: model revision, code and input hashes, versions, and the dry run's reference scores. |
| `outputs/prm-analysis.json` | The numbers behind Table 12 (`tab:prm`) and Appendix B.5. |

Recompute the analysis on a CPU from the shipped scores, from the repository root (under two minutes on a laptop):

```bash
PYTHONPATH=src:. python -B followups/prm/analyze_prm.py
```

The output is byte-identical to the shipped `outputs/prm-analysis.json`.

To rescore on Kaggle, run `python -B followups/prm/prm_kaggle.py` with `prepare`, `dry-run`, `dry-collect`, `launch`, `status` and `collect`, in that order. This needs a Kaggle API token. One 2x T4 session took 5.7 hours. The CPU dry run, in bf16, took about 2.5 hours.

## `systems/`: T4 latency and throughput benchmark

Qwen3-4B on one T4 with vLLM 0.29.0. It uses the study's prompts, seeds and sampling settings, on the first six MATH problems and six ZebraLogic puzzles of the 70-problem equal-budget set. The benchmark measures:
- the latency of one thinking-mode request alone;
- the latency of a problem's eight non-thinking candidates generated together;
- throughput with all requests submitted at once.

| File | What it is |
| --- | --- |
| `prepare_bench.py` | Builds `data/bench-inputs.json.gz` from the run records, which are not hosted, so the built file is shipped. |
| `bench.py` | The benchmark stages, `vllm` and `hidden`. The `hidden` stage ran out of memory after two problems, because it ran the full language model, logits included. The paper therefore uses the hidden-state pass times recorded in the main runs (`state_pass_seconds` in `artifacts/analysis/evaluation/candidates.json.gz`). |
| `bench_kaggle.py` | Dry run, gated GPU launch and collection, as for `prm/`. It installs vLLM from a wheel cache when one is attached, otherwise from the network. |
| `summarize_bench.py`, `latency_compare.py` | Throughput by mode and load, and per-problem latency of one thinking response against eight candidates plus the hidden-state pass. |
| `outputs/` | Raw measurements (`bench-results.jsonl`), the session record, and the two summaries behind Appendix B.3. |

Recompute the summaries from the shipped measurements:

```bash
python -B followups/systems/summarize_bench.py
```

```bash
python -B followups/systems/latency_compare.py
```

## Data

`prm/data/prm-inputs.jsonl.gz` and `systems/data/bench-inputs.json.gz` contain problem text from MATH and ZebraLogic, and the models' solutions to it. The licenses and notices in [`DATA-LICENSES.md`](../DATA-LICENSES.md) apply to that text, as to the frozen problem files listed there. Neither file contains answer keys or correctness labels.
