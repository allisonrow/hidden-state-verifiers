# Analysis plan

This document describes how the verifiers are built, tuned, and evaluated, and which evaluation decides each hypothesis. `analysis/` implements it. The last section records what was fixed before the held-out labels were read and what was added afterward.

## What the comparison tests

Both verifiers score the same saved candidates for the same problems. The control verifier sees the problem statement, the written solution, the response length, and the mean generated-token log probability. The residual verifier sees the same inputs plus summaries of the model's residual states. A positive paired difference therefore means the residual states improved this verifier beyond these control features on these candidates. It does not show that correctness information is absent from the text, or that the states cause the answer to be correct.

## Data

The frozen inputs are in `artifacts/main/frozen/` (MATH and ZebraLogic) and `artifacts/main/frozen-matharena/` (MathArena). Each has a problem list, a separate answer key, assignments that place every problem in its configuration's training, test, logic, or panel set, and a manifest of hashes. Problem order within each subject and puzzle cell is the rank of `sha256("20261124|<problem ID>")`, so every smaller set is a prefix of a larger one.

| Configuration | MATH training | MATH test | ZebraLogic | Shared panel | MathArena |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B non-thinking | 839 | 861 | 440 | 70 MATH and 70 logic, candidates 1–16 | 70 |
| Qwen3-1.7B non-thinking | 839 (the same problems) | 861 (the same problems) | 260 | 70 and 70, candidates 1–64 | none |
| Qwen3-1.7B thinking | 69 | 70 | 70 | none beyond its 8 candidates | none |

All MATH problems are official Level 5 problems. The 839 training problems are positions 0–119 in each subject's order, minus one training problem confirmed as a near-duplicate of a test problem. The 861 test problems are positions 0–122 of each subject's test order. Qwen3-4B thinking supplies one response per shared-panel problem for the compute comparison only.

Token caps: 8,192 for the original Qwen3-4B non-thinking runs (209 training and 280 test problems) and for every Qwen3-1.7B non-thinking run; 16,384 for the added Qwen3-4B non-thinking MATH problems (630 training, 581 test), MathArena, and Qwen3-1.7B thinking. Fits use full responses; nothing is cut back to a shorter cap.

The MathArena set is the first 70 problems, in seeded round-robin order, from MathArena's final-answer competitions held after Qwen3's weights were fixed: HMMT November 2025, AIME 2026 I and II, and HMMT February 2026, each at a pinned dataset revision. Proof problems, figures not given in the text, keys that do not score correct against themselves, and exact duplicates of any MATH or pilot problem are excluded. The selection rule and the source check are recorded in `artifacts/main/frozen-matharena/manifest.json`. `scripts/stage3/build_matharena_manifest.py` rebuilds the set and `scripts/stage3/check_matharena_keys.py` checks the keys.

## Labels

`analysis/score_main.py` scores every run. MATH answers are checked with Math-Verify against the reference's final boxed answer; ZebraLogic grids must be complete and match the answer key cell by cell. Scoring rules have version IDs:

- `2026-11-24`: the scorer fixed after the pilot scoring audit.
- `2026-12-03`: adds the respacing of boxed sums such as `a + b + c`, answers that match a restated reference box, and multiple-choice letter answers. Training labels are locked under this version.
- `2026-12-05`: changes ZebraLogic only. An unlisted written value counts as the listed value of its column when exactly one listed value matches: a listed value of at least three characters that begins the written value ("September" for `sept`), equality once punctuation and spaces are ignored, a nationality alias ("Swedish" for `swede`), or, in the Name, Children, and Mother columns, a name one character away from exactly one listed name. Evaluation labels are scored under this version. MATH labels are identical under both versions.

Training labels are audited and locked before any fitting (`analysis.audit_train`, `analysis.lock_labels`). The audit covers every parse failure, every `invalid_values` answer, every truncated response, and every non-thinking response that ended on its own after 8,192 tokens, plus a fixed sample: the 40 responses per non-thinking run and 4 per Qwen3-1.7B thinking block with the smallest `sha256("20261129|<solution ID>")`. The sample depends only on solution IDs. The lock records each score shard's hash, and fitting code refuses any run that is not locked or any shard that changed.

Scores for MATH test, ZebraLogic, panel, and MathArena problems are written to a sealed folder (`artifacts/analysis/sealed/`) with a hash manifest. No code reads them until `artifacts/analysis/frozen/sealed-labels.json` pins that manifest (`python -m analysis.lock_labels --pin-sealed`), which is done only once tuning, fits, and settings are final. After the pin, the same audit rule is applied to the sealed labels without showing any verifier score. A verdict that disagrees with a label is resolved only by a scorer rule change, rescoring, a new pin, and a rebuilt checklist, never by locking over it. The evaluation reads only labels locked in `eval-labels.json` under the pinned manifest, each shard checked against its hash.

A text-similarity audit of MATH training against test problems nominates near-duplicate pairs (`analysis.near_duplicates`). A confirmed duplicate removes the training problem from fitting; the test set never changes.

## Features

- Generated-token count and mean generated-token log probability.
- MiniLM (`all-MiniLM-L6-v2`, pinned revision) embeddings of the problem statement and, separately, the full response. The text is tokenized once, split into 254-token pieces, and each piece is encoded with its two special tokens. Each chunk uses mean pooling and L2 normalization, and the chunks are averaged with equal weight.
- Pooled Qwen input embeddings: the mean embedding row over the prompt tokens and, separately, over the generated tokens, excluding special tokens.
- Residual-state summaries, read in a separate forward pass after generation (the state pass): the complete-block output at every layer, summarized four ways (the hidden state at the last reasoning token, at the last answer token, the mean over reasoning tokens, and the change from the last prompt token to the last reasoning token), concatenated. Qwen3-4B has 36 layers of width 2,560 and Qwen3-1.7B 28 layers of width 2,048, so a solution has 368,640 or 229,376 residual coordinates.

The control verifier uses the first three groups; the residual verifier uses all four. The problem-statement features are identical across a problem's candidates, so they cannot change within-problem ranking or selection.

## Fitting and tuning

Control columns are standardized identically in both verifiers. Residual coordinates are standardized, reduced by exact PCA (through the row Gram matrix in float64), and each retained component is scaled to unit training variance before it is joined with the control columns. A column whose training standard deviation is at most max(1e-6, 1e-6 × |mean|) is dropped. PCA never sees labels and is fitted once per training fold.

The classifier is L2-regularized logistic regression with an unpenalized intercept, solved by lbfgs (scikit-learn, `max_iter` 5,000, `tol` 1e-6, one retry at 20,000 iterations). Some runs on Kaggle GPUs use `analysis.torch_lbfgs`, which minimizes the same objective in float64 with the same stopping rules; every tuning record names its solver. On saved scikit-learn tunings it chose the same settings, with scores differing by at most 0.007 at weak penalties.

Tuning is five-fold cross-validation over whole training problems. The MATH fold is a problem's rank in its subject's seeded order modulo 5 (`folds-math.json`, extended without moving any problem to `folds-math-pooled.json` for the 839-problem pools). C takes 13 log-spaced values from 1e-4 to 1e2, extended by half-decade steps when an edge value wins. The residual verifier also chooses the PCA size from every power of two from 16 up to the smallest numerical rank among the folds. The tuning score is the within-problem ranking score below, computed out of fold, with MATH subjects weighted equally. Ties go to the smaller PCA size, then the stronger penalty.

Each configuration gets one all-subject MATH fit, applied unchanged to ZebraLogic, MathArena, and the panel, and seven held-out-subject fits, each tuned and fitted without one subject. Each final fit is folded into one linear weight vector over the raw residual coordinates plus control weights, so test archives are scored while they stream from storage. A logic-trained diagnostic uses five grouped folds over ZebraLogic (`folds-logic-extended.json`; related puzzles share a fold).

Shuffled-label checks permute labels within each training problem five times, with full re-tuning, and should give ranking near 0.5.

## Metrics

**Ranking.** Only mixed problems count: at least one correct and one incorrect candidate. For each, compare every correct candidate with every incorrect one, scoring 1 when the correct one has the higher score, 0.5 for a tie, and 0 otherwise; the average is the problem's within-problem AUC. MATH averages problems within subject, then the seven subjects equally. ZebraLogic averages puzzles equally.

**Selection.** Selected-answer accuracy at N = 8 over every test problem. The residual verifier is compared with four baselines on the same candidates: the average accuracy of one random candidate, majority vote, highest mean log probability, and the control verifier. Verifier selection takes the highest score, with ties to the lower sample index. Majority vote never uses the answer key: MATH answers are grouped by the scorer's equivalence check, ZebraLogic grids by the scorer's own value normalization, invalid answers abstain, the largest group wins, and ties go to the higher average mean log probability and then the earlier sample (`analysis/voting.py`).

**Uncertainty.** Every comparison is a paired difference with a 95% percentile bootstrap interval, 10,000 resamples, seed 20261129. MATH resamples problems within subject; ZebraLogic resamples related-puzzle groups. Nothing is refit.

**Verdicts.** The practical threshold is 0.01 for both metrics. A comparison *beats* when the whole interval lies above 0.01, *falls short* when it lies below 0.01, and is *inconclusive* otherwise.

## Which evaluation decides each hypothesis

Each configuration is judged separately.

| Hypothesis | Evaluation | Scores |
| --- | --- | --- |
| H1 | Within-problem ranking on all MATH test problems, each scored by the held-out-subject fit that never saw its subject | Residual against control |
| H2 | Within-problem ranking on the configuration's ZebraLogic puzzles | The all-subject MATH fits, applied unchanged |
| H3, MATH | Selection accuracy at N = 8 on the H1 evaluation against all four baselines; supported only if the residual verifier beats all four, refuted if it falls short of any | Same scores as H1 |
| H3, ZebraLogic | The same test on the H2 evaluation | Same scores as H2 |

MathArena is judged by the same rule with the all-subject Qwen3-4B fits and reported apart from H1.

Reported alongside, without deciding a hypothesis: the familiar-subject comparison (all-subject fits on the same test problems), the original allocation (209-problem fits on the original test problems), results by collection block and token cap, H1 without truncated or unparsable outputs, per-subject differences, contested problems, the logic-trained diagnostic, panel curves at N = 1 to 64, solution-level AUROC, AUPRC, and Brier score, a learning curve on training cross-validation, and a secondary verifier-weighted vote (each answer group weighted by the sum of sigmoid(score) over its members).

## Cost

Cost is throughput in T4 GPU-seconds per problem: generation engine time split among solutions by generated tokens, plus each solution's state-pass seconds. The Qwen3-1.7B panel candidates 9–64, generated on an A100, are converted at the T4 seconds per token measured for candidates 1–8 on the same problems. CPU time for text features and verifier inference is reported separately. The compute comparison sets one Qwen3-4B thinking response against the longest non-thinking candidate prefix with the same average cost on the shared panel.

## Timeline

Fixed before any evaluation label was read:

1. The ranking and selection metrics, the paired bootstrap, and the 0.01 threshold.
2. The features, preprocessing, tuning grids, fold rules, and selection rules above.
3. Scoring rules `2026-12-03` and the training-label audit and lock.
4. All training cross-validation, the all-subject and held-out-subject fits for every configuration, the shuffled-label checks, and the learning curves.
5. The final data and reporting rules (which data each hypothesis uses, the original-allocation comparison, the weighted vote). No more data was collected after this point.
6. A full rehearsal of the evaluation on pilot and synthetic data (`analysis.rehearse_main`) and a label-free preflight of every input (`analysis.main_eval --preflight`).

Then the sealed manifest was pinned and the evaluation labels were audited. The audit found 28 ZebraLogic grids marked wrong whose written values were valid forms of listed values. Scoring rules `2026-12-05` were added for them, every run was rescored, exactly those 28 labels changed (all to correct), and no MATH or training label changed. The rescored manifest was pinned, the audit checklist was rebuilt, and the labels were locked. `analysis.main_eval` then ran once.

Run after the evaluation. These use the saved predictions or the training data and change no primary result:

- an ordered-text control, planned before the evaluation, which keeps MiniLM chunk embeddings in eight ordered slots (chunks 1–7 and the mean of the rest) instead of averaging them, tuned on the training folds and compared with both the pooled control and residual states plus ordered text (`scripts/stage3/followup_fit.py`, `followup_ordered_eval.py`);
- a global label shuffle on the pooled Qwen3-4B training data with the frozen settings (`scripts/stage3/followup_fit.py global-shuffle`);
- precision and compute reporting and exploratory slices by the number of correct candidates (`scripts/stage3/followup_saved.py`);
- descriptive pairwise intervals among the selection rules, used to decide which entries of the paper's selection table are bold (`analysis/selection_pairwise.py`).
