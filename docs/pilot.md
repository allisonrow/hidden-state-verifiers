# Pilot

The pilot checked that the pipeline records the intended data correctly and measured the task difficulty, output lengths, memory, and runtime that the main study had to be planned around. It was not a test of the hypotheses: its problems are excluded from the main study, and its residual-versus-control results were not used to choose features, thresholds, or allocations.

The code calls the steps Stage 0 to Stage 3. Their configs are in `configs/pilot/`.

## Stage 0: problem list and scoring (CPU)

`configs/pilot/pilot.yaml` pins the MATH (`EleutherAI/hendrycks_math`) and ZebraLogic (`WildEval/ZebraLogic`, `grid_mode`) revisions and selects a fixed pilot list: 50 MATH training problems, ten per difficulty level and balanced across subjects, and 50 ZebraLogic puzzles, two at each of the 25 house-and-attribute sizes. The frozen list and its separate answer key are in `artifacts/pilot/frozen/`.

```bash
dls-project build-pilot-list
dls-project validate-pilot-list
dls-project freeze-pilot-list
dls-project show-prompt PROBLEM_ID
```

This stage also fixed the prompt wrapper and final-answer formats (`src/dls_project/prompts/`), MATH scoring with Math-Verify, and strict ZebraLogic grid validation that rejects missing houses or columns, duplicate values, and extra fields (`src/dls_project/score/`).

## Stage 1: engineering smokes (one T4)

Four problems with two solutions each were run for Qwen3-1.7B and Qwen3-4B, in non-thinking and thinking mode (`configs/pilot/stage1-smoke*.yaml`, then `stage1-capture*.yaml`). These ran on a single Colab T4. Each smoke checked that:

- every output traces from problem to raw text, token IDs, score, and feature record;
- teacher-forced replay reproduces the generation log probabilities;
- hooked complete-block outputs equal the model's built-in hidden states, layer by layer and token by token;
- attention and MLP outputs reconstruct the block output;
- feature shapes match the model configuration and contain no NaN or infinite values;
- a rerun skips completed records.

All four passed. The commands are `dls-project stage1-preflight`, `stage1-generate`, `stage1-score`, `stage1-replay`, and, for capture during generation, `stage1-capture` and `stage1-check-capture`.

## Stage 2: difficulty and resource screens (N = 4)

Qwen3-1.7B non-thinking ran on all 100 pilot problems with states captured during generation (`configs/pilot/stage2-1.7b.yaml`, a Colab T4). MATH gave 10 mixed problems of 50, mostly at level 5, and ZebraLogic 2 of 50.

The other configurations ran on Kaggle T4 × 2 sessions with vLLM generation and a separate state pass, the method the main study uses, as screens on fixed subsets of the same list (`stage2-screen-*.yaml`, `stage2-expand-*.yaml`). The screening rules were fixed before any screen ran:

1. Select problems in frozen order. For a MATH level, the screen is the first five problems at that level and the expansion the other five. For a ZebraLogic house count, the screen is the first puzzle at each attribute count from 2 to 6 and the expansion the second.
2. If all 20 screen solutions in a group are correct, move to the next harder group; if all are wrong, move to the next easier group.
3. Otherwise, expand the group to all ten problems.

A 4-house ZebraLogic screen was added for Qwen3-4B non-thinking because MATH stops at level 5 and harder puzzles were the only way to widen its range.

## Stage 3: audit and main-study design

A manual audit of pilot scoring led to the scoring rules `2026-11-24` (`scripts/audit/build_scoring_audit.py` builds the audit set). The screens then set the main study:

- **Configurations.** Qwen3-4B non-thinking is the core configuration, and Qwen3-1.7B non-thinking a smaller generator. Qwen3-1.7B thinking is the thinking-mode configuration. Qwen3-4B thinking had no mixed MATH problems at level 5 and about 7,200 tokens per solution, so it supplies one response per shared-panel problem for the compute comparison only.
- **Problems.** MATH Level 5 and the ZebraLogic house counts with mixed screens.
- **Sampling.** N = 8 candidates per problem, as two fixed batches of four seeds. Thinking mode uses temperature 0.6 and top-p 0.95, non-thinking 0.7 and 0.8, both with top-k 20.
- **Collection method.** vLLM generation with a separate state pass.

`scripts/stage3/project_main_study.py` projects throughput and mixed-problem counts from the pilot runs, and `scripts/stage3/build_main_manifest.py` builds the main-study problem lists with every pilot problem excluded.

The analysis rehearsal (`python -m analysis.rehearse_main`) still uses the Stage 2 Qwen3-1.7B non-thinking run as a miniature main study, so its inputs are needed to rerun the rehearsal.
