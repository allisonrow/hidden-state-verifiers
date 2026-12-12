# Run configurations

Each YAML file defines one run: the model and its pinned revision, thinking mode, FP16 weights, sampling settings, candidates per problem, token cap, `seed_base`, the problems (by frozen assignment set), and how hidden states are read. A run's ID names its output folder, `artifacts/main/<run-id>/` or `artifacts/stage2/<run-id>/`.

Sampling follows Qwen's recommendations: temperature 0.7 and top-p 0.8 without thinking, 0.6 and 0.95 with thinking, top-k 20 in both. Main-study runs generate with vLLM and read states in a separate pass (`capture.method: separate_pass`).

## Main study (`configs/main/`)

| Config | Run ID | Model, mode | Cap | N | Platform |
| --- | --- | --- | ---: | ---: | --- |
| `qwen3-4b-nonthinking-math-train.yaml` | `main-qwen3-4b-nonthinking-math-train-v1` | 4B, non-thinking | 8,192 | 8 | Kaggle T4 × 2 |
| `qwen3-4b-nonthinking-math-test.yaml` | `main-qwen3-4b-nonthinking-math-test-v1` | 4B, non-thinking | 8,192 | 8 | Kaggle |
| `qwen3-4b-nonthinking-logic.yaml` | `main-qwen3-4b-nonthinking-logic-v1` | 4B, non-thinking | 8,192 | 8 | Kaggle |
| `qwen3-4b-nonthinking-panel-extension.yaml` | `main-qwen3-4b-nonthinking-panel-extension-v1` | 4B, non-thinking, candidates 9–16 | 8,192 | 8 | Kaggle |
| `qwen3-4b-thinking-panel.yaml` | `main-qwen3-4b-thinking-panel-v1` | 4B, thinking, shared panel | 16,384 | 1 | Kaggle |
| `qwen3-1.7b-nonthinking-math.yaml` | `main-qwen3-1.7b-nonthinking-math-v1` | 1.7B, non-thinking | 8,192 | 8 | Kaggle |
| `qwen3-1.7b-nonthinking-logic.yaml` | `main-qwen3-1.7b-nonthinking-logic-v1` | 1.7B, non-thinking | 8,192 | 8 | Kaggle |
| `qwen3-1.7b-thinking-block-00.yaml` to `-09.yaml` | `main-qwen3-1.7b-thinking-block-NN-v1` | 1.7B, thinking, ten blocks | 16,384 | 8 | Kaggle |
| `qwen3-1.7b-nonthinking-panel-extension.yaml` | none | 1.7B, non-thinking | 8,192 | | base of the Modal `small-panel` job; not run itself |

`seed_base` is 41000 for Qwen3-4B non-thinking, 42000 for Qwen3-1.7B non-thinking, 43000 for Qwen3-1.7B thinking, and 44000 for Qwen3-4B thinking. The Modal configs in `artifacts/modal/` reuse the base of their configuration (41000 for the Qwen3-4B MATH expansion and extra ZebraLogic puzzles, 42000 for the Qwen3-1.7B jobs), and MathArena uses 45000. The panel extensions start at sample index 8, so their seeds continue the first eight candidates' without repeating them. `scripts/stage3/write_main_configs.py` writes these files.

The Modal runs (the Qwen3-4B MATH expansion, MathArena, the Qwen3-1.7B panel to 64 candidates, the Qwen3-1.7B MATH extension, and the extra Qwen3-4B ZebraLogic puzzles) have their configs next to their staged inputs in `artifacts/modal/`; see `modal_runner/README.md`.

## Pilot (`configs/pilot/`)

| Config | Purpose | Saved run |
| --- | --- | --- |
| `pilot.yaml` | Dataset revisions and selection of the 100-problem pilot list | `artifacts/pilot/frozen/` |
| `stage1-smoke*.yaml` | Engineering smokes, replay after generation, 4 problems × 2 | yes (one T4) |
| `stage1-capture*.yaml` | The same smokes with states captured during generation | yes, except `-batched` |
| `stage1-vllm-4b-thinking.yaml` | vLLM generation with a separate state pass, engineering check | no |
| `stage2-1.7b.yaml` | Qwen3-1.7B non-thinking on all 100 pilot problems, N = 4, capture during generation | yes (one T4) |
| `stage2-screen-*.yaml`, `stage2-expand-*.yaml` | Difficulty screens and expansions, N = 4 | yes (Kaggle T4 × 2) |
| `stage2-4b.yaml`, `stage2-4b-vllm.yaml`, `stage2-1.7b-thinking*.yaml`, `stage2-4b-thinking*.yaml` | Full-list pilot configs replaced by the screens | no; used as test fixtures |

`docs/pilot.md` describes what the pilot measured and decided.
